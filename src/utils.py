"""small shared utilities"""
from pathlib import Path
from typing import Tuple, Union

import torch


def save_image_grid(
    samples: torch.Tensor,
    path: Union[str, Path],
    nrow: int = 4,
) -> Path:
    """save a batch of [-1, 1] images as a single png grid."""
    import torchvision.utils as vutils

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    grid = vutils.make_grid(samples, nrow=nrow, normalize=True, value_range=(-1, 1))
    arr = (grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()

    from PIL import Image

    Image.fromarray(arr).save(path)
    return path


def describe_device(device: str) -> str:
    """human readable device summary (name + memory for cuda)."""
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return f"cuda ({props.name}, {props.total_memory / 1e9:.1f} GB)"
    if device == "mps":
        return "mps (apple silicon)"
    return "cpu"


def get_device(default: Union[str, None] = None) -> str:
    """pick the best available device, unless one is given."""
    if default:
        return default
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
