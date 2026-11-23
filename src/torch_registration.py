"""Pure-PyTorch fixed-reference image registration baseline.

Modules:
  FeatureExtractor       Harris corners + normalized grayscale patch descriptors
  CorrespondenceModule   mutual nearest-neighbor descriptor matching + ratio test
  GeometricEstimator     robust weighted DLT homography estimation
  WarpingModule          inverse homography warp via torch.nn.functional.grid_sample
  RegistrationPipeline   aligns every input frame independently to one reference

Input tensor: [N, C, H, W], floating point, preferably in [0, 1].
Homographies map source pixel/normalized coordinates to reference coordinates.
All registration computation is PyTorch. File decoding is intentionally separate.
"""

from typing import Dict, Tuple, Optional
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

FeatureSet = Dict[str, torch.Tensor]


class FeatureExtractor(nn.Module):
    """Harris keypoints and normalized local-patch descriptors.

    Output contract, also suitable for a future CNN replacement:
      keypoints:    [B, K, 2] pixel (x,y)
      descriptors: [B, K, D] L2-normalized
      scores:       [B, K]
      valid:        [B, K] bool
    """

    def __init__(self, max_features: int = 1200, patch_size: int = 11,
                 harris_k: float = 0.04, nms_size: int = 7):
        super().__init__()
        if patch_size % 2 != 1 or nms_size % 2 != 1:
            raise ValueError("patch_size and nms_size must be odd")
        self.max_features = max_features
        self.patch_size = patch_size
        self.harris_k = harris_k
        self.nms_size = nms_size
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        sx = (sx / 8.0).view(1, 1, 3, 3)
        sy = sx.transpose(-1, -2).contiguous()
        self.register_buffer("sobel_x", sx)
        self.register_buffer("sobel_y", sy)

    @staticmethod
    def to_gray(images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError("images must have shape [B,C,H,W]")
        if images.shape[1] == 1:
            return images
        if images.shape[1] >= 3:
            return (0.299 * images[:, 0:1] + 0.587 * images[:, 1:2]
                    + 0.114 * images[:, 2:3])
        return images.mean(dim=1, keepdim=True)

    def forward(self, images: torch.Tensor) -> FeatureSet:
        gray = self.to_gray(images).float()
        b, _, h, w = gray.shape
        r = self.patch_size // 2
        if h <= 2 * r or w <= 2 * r:
            raise ValueError("Image is too small for the selected patch_size")

        ix = F.conv2d(gray, self.sobel_x.to(dtype=gray.dtype), padding=1)
        iy = F.conv2d(gray, self.sobel_y.to(dtype=gray.dtype), padding=1)
        a = F.avg_pool2d(ix * ix, 5, stride=1, padding=2)
        c = F.avg_pool2d(iy * iy, 5, stride=1, padding=2)
        d = F.avg_pool2d(ix * iy, 5, stride=1, padding=2)
        response = a * c - d.square() - self.harris_k * (a + c).square()
        response = response.clamp_min(0)
        maxima = F.max_pool2d(response, self.nms_size, stride=1,
                              padding=self.nms_size // 2)
        peaks = response >= (maxima - 1e-12)
        border = torch.zeros_like(peaks)
        border[:, :, r:h-r, r:w-r] = True
        candidates = torch.where(peaks & border, response,
                                 torch.full_like(response, float("-inf")))
        k = min(self.max_features, h * w)
        scores, indices = torch.topk(candidates.flatten(1), k=k, dim=1)
        valid = torch.isfinite(scores) & (scores > 1e-12)
        indices = indices.clamp(0, h * w - 1)
        ys = torch.div(indices, w, rounding_mode="floor")
        xs = indices % w
        keypoints = torch.stack((xs, ys), dim=-1).to(gray.dtype)

        # unfold layout: [B, patch_area, H*W] -> [B, H*W, patch_area]
        patches = F.unfold(gray, kernel_size=self.patch_size, padding=r).transpose(1, 2)
        gather_idx = indices.unsqueeze(-1).expand(-1, -1, self.patch_size ** 2)
        desc = torch.gather(patches, 1, gather_idx)
        desc = desc - desc.mean(dim=-1, keepdim=True)
        desc = F.normalize(desc, p=2, dim=-1, eps=1e-8)
        desc = desc * valid.unsqueeze(-1)
        scores = torch.where(valid, scores, torch.zeros_like(scores))
        return {"keypoints": keypoints, "descriptors": desc,
                "scores": scores, "valid": valid}


class CorrespondenceModule(nn.Module):
    """Mutual nearest-neighbor matching with Lowe-style ratio filtering."""

    def __init__(self, ratio_threshold: float = 0.90):
        super().__init__()
        self.ratio_threshold = ratio_threshold

    def forward(self, source: FeatureSet, reference: FeatureSet) -> Dict[str, torch.Tensor]:
        sd = F.normalize(source["descriptors"], dim=-1, eps=1e-8)
        rd = F.normalize(reference["descriptors"], dim=-1, eps=1e-8)
        similarity = torch.bmm(sd, rd.transpose(1, 2))
        distance = (1.0 - similarity).clamp_min(0.0)
        if distance.shape[-1] < 2:
            raise ValueError("Need at least two reference descriptors")
        best2, idx2 = torch.topk(distance, k=2, dim=-1, largest=False)
        ref_idx = idx2[..., 0]
        ratio_ok = best2[..., 0] < self.ratio_threshold * best2[..., 1].clamp_min(1e-8)
        reverse_best = similarity.argmax(dim=1)  # [B,K_reference]
        src_idx = torch.arange(similarity.shape[1], device=similarity.device)
        src_idx = src_idx.unsqueeze(0).expand(similarity.shape[0], -1)
        mutual = torch.gather(reverse_best, 1, ref_idx) == src_idx
        ref_valid = torch.gather(reference["valid"], 1, ref_idx)
        valid = source["valid"] & ref_valid & ratio_ok & mutual
        src_pts = source["keypoints"]
        ref_pts = torch.gather(reference["keypoints"], 1,
                               ref_idx.unsqueeze(-1).expand(-1, -1, 2))
        best_sim = torch.gather(similarity, 2, ref_idx.unsqueeze(-1)).squeeze(-1)
        confidence = (0.25 + 0.75 * (best_sim + 1.0) * 0.5).clamp(0.05, 1.0)
        confidence = confidence * valid.to(confidence.dtype)
        return {"source_points": src_pts, "reference_points": ref_pts,
                "confidence": confidence, "valid": valid,
                "match_similarity": best_sim}


class GeometricEstimator(nn.Module):
    """Robust weighted-DLT estimate of source->reference homographies.

    Uses soft robust reweighting, not RANSAC. The SVD/DLT calculation is
    differentiable in normal non-degenerate cases, though hard feature selection
    and descriptor matching are not differentiable through their indices.
    """

    def __init__(self, robust_iterations: int = 4, robust_scale: float = 0.03):
        super().__init__()
        self.robust_iterations = robust_iterations
        self.robust_scale = robust_scale

    @staticmethod
    def normalize_points(p: torch.Tensor, h: int, w: int) -> torch.Tensor:
        center = p.new_tensor([(w - 1) / 2.0, (h - 1) / 2.0])
        scale = p.new_tensor([max(w - 1, 1) / 2.0, max(h - 1, 1) / 2.0])
        return (p - center) / scale

    @staticmethod
    def dlt(src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        x, y = src[:, 0], src[:, 1]
        u, v = dst[:, 0], dst[:, 1]
        z = torch.zeros_like(x)
        o = torch.ones_like(x)
        r1 = torch.stack((-x, -y, -o, z, z, z, u*x, u*y, u), dim=-1)
        r2 = torch.stack((z, z, z, -x, -y, -o, v*x, v*y, v), dim=-1)
        A = torch.stack((r1, r2), dim=1).reshape(-1, 9)
        A = A * weights.clamp_min(1e-8).sqrt().repeat_interleave(2).unsqueeze(-1)
        # full_matrices=True is needed for exactly four correspondence pairs (8x9).
        _, _, vh = torch.linalg.svd(A, full_matrices=True)
        H = vh[-1].reshape(3, 3)
        denom = H[2, 2]
        return H / torch.where(denom.abs() > 1e-8, denom, torch.ones_like(denom))

    @staticmethod
    def project(points: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        p = torch.cat((points, torch.ones_like(points[:, :1])), dim=-1)
        q = p @ H.transpose(0, 1)
        z = q[:, 2:3]
        return q[:, :2] / torch.where(z.abs() > 1e-8, z, torch.ones_like(z))

    def forward(self, matches: Dict[str, torch.Tensor],
                image_size: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        h, w = image_size
        batch = matches["source_points"].shape[0]
        homographies, robust_weights = [], []
        for b in range(batch):
            mask = matches["valid"][b]
            src = self.normalize_points(matches["source_points"][b, mask], h, w)
            dst = self.normalize_points(matches["reference_points"][b, mask], h, w)
            base_w = matches["confidence"][b, mask].clamp_min(1e-4)
            if src.shape[0] < 4:
                homographies.append(torch.eye(3, device=src.device, dtype=src.dtype))
                robust_weights.append(torch.zeros_like(matches["confidence"][b]))
                continue
            weights = base_w
            try:
                for _ in range(self.robust_iterations):
                    H = self.dlt(src, dst, weights)
                    residual = torch.linalg.vector_norm(self.project(src, H) - dst, dim=-1)
                    # Robust scale is detached to avoid unstable gradients through median.
                    scale = residual.detach().median().clamp_min(self.robust_scale)
                    robust = 1.0 / (1.0 + (residual / (2.5 * scale)).square())
                    weights = base_w * robust
                H = self.dlt(src, dst, weights)
                if not torch.isfinite(H).all():
                    raise RuntimeError("Non-finite homography")
                full_w = torch.zeros_like(matches["confidence"][b])
                full_w[mask] = weights
                homographies.append(H)
                robust_weights.append(full_w)
            except RuntimeError:
                homographies.append(torch.eye(3, device=src.device, dtype=src.dtype))
                robust_weights.append(torch.zeros_like(matches["confidence"][b]))
        return torch.stack(homographies), torch.stack(robust_weights)


class WarpingModule(nn.Module):
    """Warp source images into reference coordinates using grid_sample."""

    def __init__(self, mode: str = "bilinear", padding_mode: str = "zeros"):
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode

    def forward(self, source_images: torch.Tensor, source_to_reference: torch.Tensor,
                output_size: Optional[Tuple[int, int]] = None):
        b, _, in_h, in_w = source_images.shape
        out_h, out_w = output_size or (in_h, in_w)
        ys = torch.linspace(-1, 1, out_h, device=source_images.device,
                            dtype=source_images.dtype)
        xs = torch.linspace(-1, 1, out_w, device=source_images.device,
                            dtype=source_images.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        out = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
        out = out.reshape(1, out_h * out_w, 3).expand(b, -1, -1)
        # H maps source->reference; grid_sample needs reference->source.
        ref_to_src = torch.linalg.inv(source_to_reference)
        src_h = torch.bmm(out, ref_to_src.transpose(1, 2))
        z = src_h[..., 2:3]
        grid = src_h[..., :2] / torch.where(z.abs() > 1e-8, z, torch.ones_like(z))
        grid = grid.reshape(b, out_h, out_w, 2)
        finite = torch.isfinite(grid).all(dim=-1, keepdim=True)
        inside = ((grid[..., 0:1] >= -1) & (grid[..., 0:1] <= 1) &
                  (grid[..., 1:2] >= -1) & (grid[..., 1:2] <= 1))
        mask = (finite & inside).permute(0, 3, 1, 2).to(source_images.dtype)
        safe_grid = torch.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=-2.0)
        warped = F.grid_sample(source_images, safe_grid, mode=self.mode,
                               padding_mode=self.padding_mode, align_corners=True)
        return warped, mask


class RegistrationPipeline(nn.Module):
    """Align all frames independently to one fixed reference frame."""

    def __init__(self, feature_extractor: Optional[nn.Module] = None,
                 correspondence: Optional[nn.Module] = None,
                 geometric_estimator: Optional[nn.Module] = None,
                 warper: Optional[nn.Module] = None):
        super().__init__()
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.correspondence = correspondence or CorrespondenceModule()
        self.geometric_estimator = geometric_estimator or GeometricEstimator()
        self.warper = warper or WarpingModule()

    def forward(self, frames: torch.Tensor, reference_index: int = 0):
        if frames.ndim != 4:
            raise ValueError("frames must have shape [N,C,H,W]")
        n, _, h, w = frames.shape
        if not 0 <= reference_index < n:
            raise ValueError("reference_index is out of range")
        frames = frames.float()
        ref_features = self.feature_extractor(frames[reference_index:reference_index + 1])
        src_features = self.feature_extractor(frames)
        ref_batch = {k: v.expand(n, *v.shape[1:]) for k, v in ref_features.items()}
        matches = self.correspondence(src_features, ref_batch)
        H, weights = self.geometric_estimator(matches, (h, w))
        H = H.clone()
        H[reference_index] = torch.eye(3, device=H.device, dtype=H.dtype)
        aligned, masks = self.warper(frames, H)
        masks = masks.clone()
        masks[reference_index] = 1.0
        return {"aligned": aligned, "valid_masks": masks,
                "homographies": H, "matches": matches,
                "robust_weights": weights}


def masked_average(aligned_frames: torch.Tensor, valid_masks: torch.Tensor,
                   eps: float = 1e-6) -> torch.Tensor:
    """Average without counting zero-padding outside each warped frame."""
    numerator = (aligned_frames * valid_masks).sum(dim=0, keepdim=True)
    denominator = valid_masks.sum(dim=0, keepdim=True).clamp_min(eps)
    return numerator / denominator


def load_image_tensor(path: Path, device: torch.device) -> torch.Tensor:
    """Load one image using Pillow, return [1,C,H,W] float tensor in [0,1].

    Pillow is used only for file decoding. Registration itself is all PyTorch.
    """
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Install Pillow with: pip install pillow") from exc
    import numpy as np
    image = Image.open(path).convert("RGB")
    array = np.asarray(image).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)
    return tensor.unsqueeze(0).to(device)


def run_folder(input_dir: Path, output_dir: Path, max_frames: Optional[int],
               reference_index: int, max_features: int):
    files = sorted(p for p in input_dir.iterdir()
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
    if max_frames is not None:
        files = files[:max_frames]
    if len(files) < 1:
        raise RuntimeError(f"No supported images found in {input_dir}")
    if not 0 <= reference_index < len(files):
        raise ValueError("reference_index is outside the selected image list")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensors = [load_image_tensor(p, device) for p in files]
    sizes = {tuple(t.shape[-2:]) for t in tensors}
    if len(sizes) != 1:
        raise ValueError("All input images must have the same dimensions in this first version")
    frames = torch.cat(tensors, dim=0)

    model = RegistrationPipeline(
        feature_extractor=FeatureExtractor(max_features=max_features)
    ).to(device).eval()
    with torch.no_grad():
        result = model(frames, reference_index=reference_index)
        average = masked_average(result["aligned"], result["valid_masks"])

    output_dir.mkdir(parents=True, exist_ok=True)
    # Save outputs using Pillow. Conversion/export is not part of registration math.
    from PIL import Image
    import numpy as np

    def save_tensor(t: torch.Tensor, path: Path):
        t = t.detach().squeeze(0).clamp(0, 1).cpu()
        arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(arr).save(path)

    for i, (src_path, aligned) in enumerate(zip(files, result["aligned"])):
        save_tensor(aligned.unsqueeze(0), output_dir / f"aligned_{i:04d}_{src_path.stem}.png")
    save_tensor(average, output_dir / "stack_average.png")
    torch.save({"homographies": result["homographies"].cpu(),
                "valid_masks": result["valid_masks"].cpu(),
                "matches": {k: v.cpu() for k, v in result["matches"].items()},
                "files": [str(p) for p in files]}, output_dir / "registration_data.pt")

    print(f"Device: {device}")
    print(f"Frames processed: {len(files)}")
    print("Valid matches per frame:", result["matches"]["valid"].sum(dim=1).cpu().tolist())
    print(f"Saved aligned frames and stack to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Folder containing input images")
    parser.add_argument("--output-dir", type=Path, default=Path("registration_output"))
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--reference-index", type=int, default=0)
    parser.add_argument("--max-features", type=int, default=1200)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run a random-tensor shape test instead of reading images")
    args = parser.parse_args()

    if args.smoke_test:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sample = torch.rand(3, 3, 256, 256, device=device)
        model = RegistrationPipeline().to(device)
        with torch.no_grad():
            result = model(sample)
            avg = masked_average(result["aligned"], result["valid_masks"])
        print("aligned:", tuple(result["aligned"].shape))
        print("valid_masks:", tuple(result["valid_masks"].shape))
        print("homographies:", tuple(result["homographies"].shape))
        print("average:", tuple(avg.shape))
        print("valid matches:", result["matches"]["valid"].sum(dim=1).tolist())
    else:
        run_folder(args.input_dir, args.output_dir, args.max_frames,
                   args.reference_index, args.max_features)


if __name__ == "__main__":
    main()
