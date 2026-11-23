import cv2
from pathlib import Path

# Path to the project models directory
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def super_resolve(
    input_path,
    output_path,
    model_path=None,
    scale=3,
    use_gpu=True,
):
    """
    Super-resolve an image using OpenCV DNN Super Resolution.

    Args:
        input_path: Path to input image.
        output_path: Path where the super-resolved image will be saved.
        model_path: Optional path to a .pb model.
                    If None, uses src/models/EDSR_x{scale}.pb.
        scale: Upscaling factor.
        use_gpu: Use CUDA GPU if available.

    Returns:
        output_path
    """

    if model_path is None:
        model_path = MODELS_DIR / f"EDSR_x{scale}.pb"

    input_path = Path(input_path)
    output_path = Path(output_path)
    model_path = Path(model_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found:\n{input_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found:\n{model_path}")

    image = cv2.imread(str(input_path))

    if image is None:
        raise RuntimeError(f"Failed to load image: {input_path}")

    # Create super resolution model
    sr = cv2.dnn_superres.DnnSuperResImpl_create()

    # Load EDSR model
    sr.readModel(str(model_path))

    # Configure CUDA execution
    if use_gpu:
        try:
            sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            print("Using CUDA GPU backend")
        except Exception as e:
            print("CUDA backend unavailable, falling back to CPU")
            print(e)

            sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    else:
        sr.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        sr.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    # Set model
    sr.setModel("edsr", scale)

    # Run super resolution
    result = sr.upsample(image)

    # Save result
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), result)

    return str(output_path)