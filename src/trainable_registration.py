"""Trainable fixed-reference image registration in PyTorch.

Modules: CNNFeatureExtractor, SoftCorrespondence,
DifferentiableHomographyEstimator, HomographyWarper.

Input frames: float tensor [N,3,H,W], normally in [0,1].
H maps source normalized coordinates to reference normalized coordinates.
A single homography is suitable for planar scenes / near-pure camera rotation;
translation through scenes with depth variation creates parallax.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

TensorDict = Dict[str, torch.Tensor]


class CNNFeatureExtractor(nn.Module):
    """Shared CNN; returns L2-normalized features [B,D,h,w]."""
    def __init__(self, feature_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, 2, 1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.Conv2d(96, feature_dim, 3, 1, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB images [B,3,H,W]")
        return F.normalize(self.encoder(images), dim=1, eps=1e-6)


class SoftCorrespondence(nn.Module):
    """All-pairs feature correlation and differentiable soft-argmax matching."""
    def __init__(self, grid_size: Tuple[int, int] = (24, 32), temperature: float = 0.07):
        super().__init__()
        self.grid_size = grid_size
        self.temperature = temperature

    @staticmethod
    def coordinate_grid(h: int, w: int, device, dtype) -> torch.Tensor:
        y = torch.linspace(-1, 1, h, device=device, dtype=dtype)
        x = torch.linspace(-1, 1, w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((xx, yy), -1).reshape(1, h*w, 2)

    def forward(self, source_features: torch.Tensor, reference_features: torch.Tensor) -> TensorDict:
        if source_features.shape != reference_features.shape:
            raise ValueError("Source/reference feature shapes must match")
        gh, gw = self.grid_size
        src = F.adaptive_avg_pool2d(source_features, (gh, gw))
        ref = F.adaptive_avg_pool2d(reference_features, (gh, gw))
        b = src.shape[0]
        src = F.normalize(src.flatten(2).transpose(1, 2), dim=-1, eps=1e-6)
        ref = F.normalize(ref.flatten(2).transpose(1, 2), dim=-1, eps=1e-6)
        logits = torch.bmm(src, ref.transpose(1, 2)) / self.temperature
        probs = torch.softmax(logits, dim=-1)
        coords = self.coordinate_grid(gh, gw, src.device, src.dtype).expand(b, -1, -1)
        target = torch.bmm(probs, coords)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(-1)
        max_entropy = torch.log(torch.tensor(float(gh*gw), device=src.device, dtype=src.dtype))
        confidence = (1.0 - entropy / max_entropy).clamp(0, 1)
        return {"source_points": coords, "reference_points": target,
                "confidence": confidence, "probabilities": probs}


class DifferentiableHomographyEstimator(nn.Module):
    """Batched weighted DLT with smooth robust reweighting; input coords in [-1,1]."""
    def __init__(self, robust_iterations: int = 3, robust_scale: float = 0.04):
        super().__init__()
        self.robust_iterations = robust_iterations
        self.robust_scale = robust_scale

    @staticmethod
    def _system(src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        x, y = src[..., 0], src[..., 1]
        u, v = dst[..., 0], dst[..., 1]
        z, o = torch.zeros_like(x), torch.ones_like(x)
        r1 = torch.stack((-x, -y, -o, z, z, z, u*x, u*y, u), -1)
        r2 = torch.stack((z, z, z, -x, -y, -o, v*x, v*y, v), -1)
        a = torch.stack((r1, r2), dim=-2).flatten(-3, -2)
        sw = weights.clamp_min(1e-7).sqrt().repeat_interleave(2, dim=-1)
        return a * sw.unsqueeze(-1)

    @staticmethod
    def _solve(src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        a = DifferentiableHomographyEstimator._system(src, dst, weights)
        # full_matrices=True ensures Vh is 9x9, including the null-space vector.
        _, _, vh = torch.linalg.svd(a, full_matrices=True)
        h = vh[:, -1, :].reshape(-1, 3, 3)
        scale = h[:, 2, 2]
        safe_scale = torch.where(scale.abs() > 1e-7, scale, torch.ones_like(scale))
        return h / safe_scale[:, None, None]

    @staticmethod
    def _project(points: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        p = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
        q = torch.bmm(p, h.transpose(1, 2))
        z = q[..., 2:3]
        z = torch.where(z.abs() > 1e-7, z, torch.ones_like(z))
        return q[..., :2] / z

    def forward(self, corr: TensorDict) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = corr["source_points"], corr["reference_points"]
        base = corr["confidence"].clamp_min(1e-5)
        if src.shape[1] < 4:
            raise ValueError("At least four correspondences are required")
        weights = base
        for _ in range(self.robust_iterations):
            h = self._solve(src, dst, weights)
            residual = torch.linalg.vector_norm(self._project(src, h) - dst, dim=-1)
            robust = 1.0 / (1.0 + (residual / self.robust_scale).square())
            weights = base * robust
        return self._solve(src, dst, weights), weights


class HomographyWarper(nn.Module):
    """Warp source into reference coordinates using inverse H and grid_sample."""
    def __init__(self, padding_mode: str = "zeros"):
        super().__init__()
        self.padding_mode = padding_mode

    def forward(self, images: torch.Tensor, source_to_reference: torch.Tensor,
                output_size: Optional[Tuple[int, int]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, ih, iw = images.shape
        oh, ow = output_size or (ih, iw)
        y = torch.linspace(-1, 1, oh, device=images.device, dtype=images.dtype)
        x = torch.linspace(-1, 1, ow, device=images.device, dtype=images.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        out = torch.stack((xx, yy, torch.ones_like(xx)), -1).reshape(1, oh*ow, 3).expand(b, -1, -1)
        ref_to_src = torch.linalg.inv(source_to_reference)
        q = torch.bmm(out, ref_to_src.transpose(1, 2))
        z = q[..., 2:3]
        z = torch.where(z.abs() > 1e-7, z, torch.ones_like(z))
        grid = (q[..., :2] / z).reshape(b, oh, ow, 2)
        finite = torch.isfinite(grid).all(-1, keepdim=True)
        inside = ((grid[..., :1] >= -1) & (grid[..., :1] <= 1) &
                  (grid[..., 1:2] >= -1) & (grid[..., 1:2] <= 1))
        mask = (finite & inside).permute(0, 3, 1, 2).to(images.dtype)
        grid = torch.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=-2.0)
        warped = F.grid_sample(images, grid, mode="bilinear", padding_mode=self.padding_mode,
                               align_corners=True)
        return warped, mask


class TrainableRegistrationNetwork(nn.Module):
    """End-to-end trainable fixed-reference registration network."""
    def __init__(self, feature_dim: int = 128, correlation_grid: Tuple[int, int] = (24, 32),
                 temperature: float = 0.07):
        super().__init__()
        self.feature_extractor = CNNFeatureExtractor(feature_dim)
        self.correspondence = SoftCorrespondence(correlation_grid, temperature)
        self.geometric_estimator = DifferentiableHomographyEstimator()
        self.warper = HomographyWarper()

    def forward(self, frames: torch.Tensor, reference_index: int = 0) -> TensorDict:
        if frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError("frames must be [N,3,H,W]")
        n = frames.shape[0]
        if not 0 <= reference_index < n:
            raise ValueError("reference_index out of range")
        frames = frames.float()
        ref_feat = self.feature_extractor(frames[reference_index:reference_index+1])
        src_feat = self.feature_extractor(frames)
        ref_feat = ref_feat.expand(n, -1, -1, -1)
        corr = self.correspondence(src_feat, ref_feat)
        homographies, robust_weights = self.geometric_estimator(corr)
        identity = torch.eye(3, device=frames.device, dtype=homographies.dtype).expand(n, -1, -1)
        is_ref = torch.arange(n, device=frames.device) == reference_index
        homographies = torch.where(is_ref[:, None, None], identity, homographies)
        aligned, masks = self.warper(frames, homographies)
        masks = torch.where(is_ref[:, None, None, None], torch.ones_like(masks), masks)
        return {"aligned": aligned, "valid_masks": masks, "homographies": homographies,
                "correspondences": corr, "robust_weights": robust_weights}


def masked_average(aligned: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return (aligned * masks).sum(0, keepdim=True) / masks.sum(0, keepdim=True).clamp_min(1e-6)


def registration_loss(result: TensorDict, frames: torch.Tensor, reference_index: int = 0,
                      identity_regularization: float = 0.0) -> Tuple[torch.Tensor, TensorDict]:
    """Unsupervised masked Charbonnier photometric loss plus optional identity prior."""
    aligned, masks = result["aligned"], result["valid_masks"]
    reference = frames[reference_index:reference_index+1].detach()
    include = torch.ones((aligned.shape[0], 1, 1, 1), device=aligned.device, dtype=aligned.dtype)
    include[reference_index] = 0
    valid = masks * include
    photo = torch.sqrt((aligned - reference).square() + 1e-6)
    photo_loss = (photo * valid).sum() / (valid.sum() * aligned.shape[1] + 1e-6)
    eye = torch.eye(3, device=aligned.device, dtype=result["homographies"].dtype).unsqueeze(0)
    prior = (result["homographies"] - eye).square().mean()
    total = photo_loss + identity_regularization * prior
    return total, {"photometric": photo_loss.detach(), "identity_prior": prior.detach()}


def load_image_sequence(directory: Path, max_frames: Optional[int] = None,
                        image_size: Tuple[int, int] = (384, 512)) -> torch.Tensor:
    """Decode sorted images with PIL; return RGB float tensor [N,3,H,W]."""
    from PIL import Image
    import numpy as np
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in exts)
    if max_frames is not None:
        paths = paths[:max_frames]
    if not paths:
        raise FileNotFoundError(f"No supported images in {directory}")
    tensors = []
    for path in paths:
        im = Image.open(path).convert("RGB").resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32).copy() / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(tensors)


def train_on_sequence(frames: torch.Tensor, model: TrainableRegistrationNetwork, epochs: int = 30,
                      learning_rate: float = 1e-4, reference_index: int = 0,
                      device: str = "cuda") -> TrainableRegistrationNetwork:
    model = model.to(device)
    frames = frames.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        result = model(frames, reference_index)
        loss, metrics = registration_loss(result, frames, reference_index)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss; inspect images / reduce learning rate")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(f"epoch {epoch+1:03d}/{epochs} loss={loss.item():.6f} photo={metrics['photometric'].item():.6f}")
    return model


def save_results(result: TensorDict, output_dir: Path) -> None:
    from PIL import Image
    import numpy as np
    output_dir.mkdir(parents=True, exist_ok=True)
    aligned = result["aligned"].detach().cpu().clamp(0, 1)
    avg = masked_average(result["aligned"], result["valid_masks"]).detach().cpu().clamp(0, 1)[0]
    for i, img in enumerate(aligned):
        arr = (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        Image.fromarray(arr).save(output_dir / f"aligned_{i:04d}.png")
    arr = (avg.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(output_dir / "stack_average.png")
    torch.save({k: result[k].detach().cpu() for k in ("homographies", "valid_masks", "robust_weights")},
               output_dir / "registration_data.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("./registration_output"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--reference-index", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    frames = load_image_sequence(args.images, args.max_frames, (args.height, args.width))
    if frames.shape[0] < 2:
        raise ValueError("Need at least two images")
    model = TrainableRegistrationNetwork()
    model = train_on_sequence(frames, model, args.epochs, args.learning_rate,
                              args.reference_index, device)
    model.eval()
    with torch.no_grad():
        result = model(frames.to(device), args.reference_index)
    save_results(result, args.output_dir)
    torch.save(model.state_dict(), args.output_dir / "model_state.pt")
    print(f"Saved outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
"""python trainable_registration.py     --images /home/octavian/Octavian/DigitalToOpticalZoom/data/frames --output-dir ./registration_output     --epochs 30     --max-frames 8     --device cuda

python - <<'PY'
import torch

print("CUDA:", torch.version.cuda)
print("Available:", torch.cuda.is_available())

x = torch.randn(1000, 1000, device="cuda")
torch.cuda.synchronize()

print("GPU:", torch.cuda.get_device_name(0))
print("Test:", (x @ x).mean().item())
PY

"""