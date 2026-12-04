"""test dataset + augmentations"""
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data import DiffusionDataset, SmartTransform, get_dataloader


def _make_dataset(root: Path, n=6, size=40):
    for cls in ("alpha", "beta"):
        d = root / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            arr = (torch.rand(size, size, 3) * 255).byte().numpy()
            Image.fromarray(arr).save(d / f"{i}.png")


def test_smart_transform_shapes():
    img = Image.fromarray((torch.rand(40, 40, 3) * 255).byte().numpy())
    t = SmartTransform(image_size=32, augment=True)
    for _ in range(20):  # exercise every random branch
        x = t(img)
        assert x.shape == (3, 32, 32)
        assert torch.isfinite(x).all()


def test_diffusion_dataset_loads(tmp_path):
    _make_dataset(tmp_path / "imgs")
    ds = DiffusionDataset(str(tmp_path / "imgs"), image_size=32, augment=True)
    assert len(ds) == 12
    assert sorted(ds.class_names) == ["alpha", "beta"]

    x, meta = ds[0]
    assert x.shape == (3, 32, 32)
    assert "label" in meta and "path" in meta


def test_dataloader_batch(tmp_path):
    _make_dataset(tmp_path / "imgs")

    class Cfg:
        class model:
            image_size = 32
            channels = 3

        class training:
            batch_size = 3

        class data:
            path = str(tmp_path / "imgs")
            num_workers = 0
            max_size = None
            extensions = (".png",)
            name = "test"

    loader = get_dataloader(Cfg, augment=True, num_workers=0)
    batch = next(iter(loader))
    assert batch[0].shape == (3, 3, 32, 32)
