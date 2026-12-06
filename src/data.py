"""dataset + dataloader with smart augmentations"""
import json
import random
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import WeightedRandomSampler
import torchvision.transforms as T


class SmartTransform:
    """augmentation pipeline for diffusion training."""

    def __init__(self, image_size: int = 64, augment: bool = True):
        self.image_size = image_size
        self.augment = augment

        self.base_transform = T.Compose(
            [
                # preserve aspect ratio, then center crop to a square
                T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize([0.5], [0.5]),  # -> [-1, 1]
            ]
        )
        self.aug_transforms = (
            [
                self._random_hflip,
                self._random_vflip,
                self._random_rotate90,
                self._color_jitter,
                self._gaussian_noise,
                self._cutout,
            ]
            if augment
            else []
        )

    def _random_hflip(self, x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
        return torch.flip(x, dims=[2]) if random.random() < p else x

    def _random_vflip(self, x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
        return torch.flip(x, dims=[1]) if random.random() < p else x

    def _random_rotate90(self, x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
        if random.random() < p:
            return torch.rot90(x, k=random.randint(0, 3), dims=[1, 2])
        return x

    def _color_jitter(self, x: torch.Tensor, p: float = 0.3) -> torch.Tensor:
        return x * random.uniform(0.9, 1.1) if random.random() < p else x

    def _gaussian_noise(self, x: torch.Tensor, p: float = 0.3) -> torch.Tensor:
        if random.random() < p:
            return x + torch.randn_like(x) * 0.05
        return x

    def _cutout(self, x: torch.Tensor, p: float = 0.3) -> torch.Tensor:
        if random.random() < p:
            _, h, w = x.shape
            cut_h = random.randint(h // 4, h // 2)
            cut_w = random.randint(w // 4, w // 2)
            y1 = random.randint(0, h - cut_h)
            x1 = random.randint(0, w - cut_w)
            x[:, y1 : y1 + cut_h, x1 : x1 + cut_w] = 0
        return x

    def __call__(self, x: Image.Image) -> torch.Tensor:
        x = self.base_transform(x)
        for aug in self.aug_transforms:
            x = aug(x)
        return x


class DiffusionDataset(Dataset):
    """dataset for diffusion training with optional class conditioning."""

    def __init__(
        self,
        data_path: str,
        image_size: int = 64,
        augment: bool = True,
        max_size: Optional[int] = None,
        extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp"),
        cache: bool = False,
    ):
        self.data_path = Path(data_path)
        self.image_size = image_size
        self.augment = augment
        self.cache = cache

        self.paths: List[Path] = []
        for ext in extensions:
            self.paths.extend(self.data_path.rglob(f"*{ext}"))
        self.paths = sorted(self.paths)

        if max_size is not None:
            self.paths = self.paths[:max_size]

        if not self.paths:
            raise FileNotFoundError(
                f"no images found under {self.data_path}. "
                "add a dataset or use config.data.name='synthetic'."
            )

        self.class_names = self._load_classes()
        self.labels = self._get_labels()
        self.transform = SmartTransform(image_size, augment)
        self._cache = {}

    def _load_classes(self) -> List[str]:
        classes_json = self.data_path / "classes.json"
        if classes_json.exists():
            with open(classes_json) as f:
                data = json.load(f)
            return list(data.keys()) if isinstance(data, dict) else list(data)

        classes = sorted(p.name for p in self.data_path.iterdir() if p.is_dir())
        return classes if classes else ["default"]

    def _get_labels(self) -> dict:
        labels = {}
        for path in self.paths:
            parent = path.parent.name
            labels[path] = self.class_names.index(parent) if parent in self.class_names else 0
        return labels

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        path = self.paths[idx]

        if self.cache and path in self._cache:
            x, label = self._cache[path]
        else:
            x = self.transform(Image.open(path).convert("RGB"))
            label = self.labels[path]
            if self.cache:
                self._cache[path] = (x, label)

        return x, {"label": label, "path": str(path)}


class SyntheticDataset(Dataset):
    """random (smooth-ish) images so training can be smoke-tested without data."""

    def __init__(self, size: int = 256, image_size: int = 64, channels: int = 3):
        self.size = size
        self.image_size = image_size
        self.channels = channels

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        g = torch.randn(1, 4, 4, self.channels)
        g = torch.nn.functional.interpolate(
            g.permute(0, 3, 1, 2), size=(self.image_size, self.image_size), mode="bicubic"
        ).permute(0, 2, 3, 1)
        x = torch.tanh(2.0 * g)[0].permute(2, 0, 1).contiguous()
        return x, {"label": 0, "path": f"synthetic/{idx}"}


def get_dataloader(
    config,
    augment: bool = True,
    num_workers: Optional[int] = None,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
) -> DataLoader:
    """create a dataloader from config."""
    if getattr(config.data, "name", "") == "synthetic":
        dataset = SyntheticDataset(
            size=getattr(config.data, "max_size", None) or 512,
            image_size=config.model.image_size,
            channels=config.model.channels,
        )
        num_workers = 0 if num_workers is None else num_workers
        return DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            drop_last=len(dataset) >= config.training.batch_size,
        )

    dataset = DiffusionDataset(
        data_path=config.data.path,
        image_size=config.model.image_size,
        augment=augment,
        max_size=getattr(config.data, "max_size", None),
        extensions=tuple(getattr(config.data, "extensions", (".png", ".jpg", ".jpeg"))),
    )

    sampler = None
    if len(dataset.class_names) > 1:
        class_counts = [0] * len(dataset.class_names)
        for label in dataset.labels.values():
            class_counts[label] += 1
        weights = [1.0 / class_counts[dataset.labels[p]] for p in dataset.paths]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    if num_workers is None:
        num_workers = config.data.num_workers

    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=len(dataset) >= config.training.batch_size,
        persistent_workers=num_workers > 0,
    )
