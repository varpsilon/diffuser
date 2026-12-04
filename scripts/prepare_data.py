#!/usr/bin/env python3
"""download a small standard dataset and export it as image folders.

folders = classes, which is exactly what DiffusionDataset expects:

    python scripts/prepare_data.py --out /content/dataset --per_class 500
    python scripts/train_colab.py --data /content/dataset ...

supported: cifar10 (rgb), mnist (grayscale, exported as rgb)
"""
import argparse
import shutil
from pathlib import Path

from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(description="prepare a dataset as image folders")
    p.add_argument("--out", type=str, default="data/dataset", help="output root (folders per class)")
    p.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "mnist"])
    p.add_argument("--per_class", type=int, default=500, help="max images per class")
    p.add_argument("--raw", type=str, default=None, help="download cache dir (default: <out>/../raw)")
    p.add_argument("--keep_raw", action="store_true", help="keep the downloaded archive")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    from PIL import Image
    from torchvision import datasets

    torch.manual_seed(args.seed)

    out = Path(args.out)
    raw = Path(args.raw) if args.raw else out.parent / "raw"
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    print(f"downloading {args.dataset} to {raw} ...")
    if args.dataset == "cifar10":
        ds = datasets.CIFAR10(root=str(raw), train=True, download=True)
    elif args.dataset == "mnist":
        ds = datasets.MNIST(root=str(raw), train=True, download=True)
    else:  # pragma: no cover
        raise ValueError(args.dataset)

    class_names = ds.classes
    if hasattr(ds, "targets"):
        targets = ds.targets
    else:  # pragma: no cover
        targets = [y for _, y in ds]

    counts = {i: 0 for i in range(len(class_names))}
    for name in class_names:
        (out / name).mkdir(parents=True, exist_ok=True)

    print(f"exporting up to {args.per_class} images per class -> {out}")
    for idx, (img, label) in enumerate(tqdm(ds)):
        if counts[label] >= args.per_class:
            continue
        img = img.convert("RGB")
        path = out / class_names[label] / f"{counts[label]:05d}.png"
        img.save(path)
        counts[label] += 1
        if all(c >= args.per_class for c in counts.values()):
            break

    total = sum(counts.values())
    print("done:", {class_names[k]: v for k, v in counts.items()})
    print(f"{total} images written to {out}")

    if not args.keep_raw:
        shutil.rmtree(raw, ignore_errors=True)
        print(f"removed raw cache {raw}")


if __name__ == "__main__":
    main()
