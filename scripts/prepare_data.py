#!/usr/bin/env python3
"""download a dataset and export it as image folders (class-organized).

folders = classes, which is exactly what DiffusionDataset expects.

quick start with torchvision datasets:
    python scripts/prepare_data.py --out data/butterflies --dataset hf \
        --repo huggan/smithsonian_butterflies_subset
    python scripts/prepare_data.py --out data/cifar100 --dataset cifar100
    python scripts/prepare_data.py --out data/flowers102 --dataset flowers102
    python scripts/prepare_data.py --out data/cifar10 --dataset cifar10
    python scripts/prepare_data.py --out data/mnist --dataset mnist

for large datasets (ImageNet-style 1000 classes), use --per_class to limit.

hf datasets are pulled as parquet straight from the huggingface cdn.
"""
import argparse
import json
import shutil
import urllib.request
from pathlib import Path

from tqdm import tqdm

HF_API = "https://huggingface.co/api/datasets/{repo}"
HF_FILE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def parse_args():
    p = argparse.ArgumentParser(description="prepare a dataset as image folders")
    p.add_argument("--out", type=str, default="data/butterflies", help="output root (folders per class)")
    p.add_argument("--dataset", type=str, default="hf", choices=["hf", "imagenette", "flowers102", "cifar10", "cifar100", "mnist"])
    p.add_argument("--repo", type=str, default="huggan/smithsonian_butterflies_subset",
                   help="huggingface dataset repo (for --dataset hf)")
    p.add_argument("--per_class", type=int, default=None, help="max images per class (default: all)")
    p.add_argument("--raw", type=str, default=None, help="download cache dir (default: <out>/../raw)")
    p.add_argument("--ext", type=str, default="jpg", choices=["jpg", "png"], help="output image format")
    p.add_argument("--quality", type=int, default=92, help="jpeg quality")
    p.add_argument("--keep_raw", action="store_true", help="keep the downloaded archive")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _hf_parquet_files(repo):
    with urllib.request.urlopen(HF_API.format(repo=repo), timeout=30) as f:
        meta = json.load(f)
    files = [s["rfilename"] for s in meta.get("siblings", []) if s["rfilename"].endswith(".parquet")]
    if not files:
        raise SystemExit(f"no parquet files found for {repo}")
    return files


def _as_pil(value):
    """turn a parquet cell into a PIL image, or None."""
    from PIL import Image
    import io

    if value is None:
        return None
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"]))
        if value.get("path"):
            return Image.open(value["path"])
        return None
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    return None


def export_hf(args, out, raw):
    import pandas as pd

    files = _hf_parquet_files(args.repo)
    print(f"{args.repo}: {len(files)} parquet file(s)")
    limit = args.per_class if args.per_class else 10 ** 18
    counts = {}
    total = 0

    for rel in files:
        local = raw / Path(rel).name
        if not local.exists():
            url = HF_FILE.format(repo=args.repo, path=rel)
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, local)

        df = pd.read_parquet(local)
        imgcol = "image" if "image" in df.columns else df.columns[0]
        labcol = next((c for c in ("label", "labels", "class", "category") if c in df.columns), None)

        for _, row in tqdm(df.iterrows(), total=len(df), desc=Path(rel).name):
            label = int(row[labcol]) if labcol is not None else 0
            cname = f"class_{label + 1:03d}"
            counts.setdefault(cname, 0)
            if counts[cname] >= limit:
                continue
            img = _as_pil(row[imgcol])
            if img is None:
                continue
            folder = out / cname
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{counts[cname]:05d}.{args.ext}"
            img = img.convert("RGB")
            if args.ext == "jpg":
                img.save(path, quality=args.quality)
            else:
                img.save(path)
            counts[cname] += 1
            total += 1
        del df

    return counts, total


IMAGENETTE_CLASSES = {
    "n01440764": "tench",
    "n02102040": "english_springer",
    "n02979186": "cassette_player",
    "n03000684": "chain_saw",
    "n03028079": "church",
    "n03394916": "french_horn",
    "n03417042": "garbage_truck",
    "n03425413": "gas_pump",
    "n03445777": "golf_ball",
    "n03888257": "parachute",
}
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"


def export_imagenette(args, out, raw):
    """imagenette2-160: 10 diverse real classes, ~13k images."""
    import tarfile
    from PIL import Image

    tgz = raw / "imagenette2-160.tgz"
    if not tgz.exists():
        print(f"downloading {IMAGENETTE_URL}")
        urllib.request.urlretrieve(IMAGENETTE_URL, tgz)

    extract = raw / "imagenette"
    root = extract / "imagenette2-160"
    if not root.exists():
        print("extracting ...")
        with tarfile.open(tgz) as t:
            t.extractall(extract)

    limit = args.per_class if args.per_class else 10 ** 18
    counts, total_ = {}, 0
    for split in ("train", "val"):
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            name = IMAGENETTE_CLASSES.get(cls_dir.name, cls_dir.name)
            folder = out / name
            folder.mkdir(parents=True, exist_ok=True)
            counts.setdefault(name, 0)
            for img_path in tqdm(sorted(cls_dir.iterdir()), desc=f"{split}/{name}"):
                if counts[name] >= limit:
                    break
                if img_path.suffix.lower() not in (".jpeg", ".jpg", ".png"):
                    continue
                img = Image.open(img_path).convert("RGB")
                path = folder / f"{counts[name]:05d}.{args.ext}"
                if args.ext == "jpg":
                    img.save(path, quality=args.quality)
                else:
                    img.save(path)
                counts[name] += 1
                total_ += 1
    return counts, total_


def export_torchvision(args, out, raw):
    from torchvision import datasets

    if args.dataset == "flowers102":
        sets = [("train", datasets.Flowers102(root=str(raw), split=s, download=True))
                for s in ("train", "val", "test")]
        class_names = None
    elif args.dataset == "cifar10":
        ds = datasets.CIFAR10(root=str(raw), train=True, download=True)
        sets, class_names = [("train", ds)], ds.classes
    elif args.dataset == "cifar100":
        ds = datasets.CIFAR100(root=str(raw), train=True, download=True)
        sets, class_names = [("train", ds)], ds.classes
    else:  # mnist
        ds = datasets.MNIST(root=str(raw), train=True, download=True)
        sets, class_names = [("train", ds)], ds.classes

    if class_names is None:
        labels = set()
        for _, ds in sets:
            labels.update(int(y) for _, y in ds)
        labels = sorted(labels)
        idx = {lab: i for i, lab in enumerate(labels)}
        class_names = [f"class_{i + 1:03d}" for i in range(len(labels))]
    else:
        idx = {i: i for i in range(len(class_names))}

    limit = args.per_class if args.per_class else 10 ** 18
    counts = {i: 0 for i in range(len(class_names))}
    total = 0
    for tag, ds in sets:
        for img, label in tqdm(ds, desc=tag):
            ci = idx[int(label)]
            if counts[ci] >= limit:
                continue
            folder = out / class_names[ci]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{counts[ci]:05d}.{args.ext}"
            img = img.convert("RGB")
            if args.ext == "jpg":
                img.save(path, quality=args.quality)
            else:
                img.save(path)
            counts[ci] += 1
            total += 1
    counts = {class_names[i]: v for i, v in counts.items()}
    return counts, total


def main():
    args = parse_args()
    import torch

    torch.manual_seed(args.seed)

    out = Path(args.out)
    raw = Path(args.raw) if args.raw else out.parent / "raw"
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    if args.dataset == "hf":
        counts, total = export_hf(args, out, raw)
    elif args.dataset == "imagenette":
        counts, total = export_imagenette(args, out, raw)
    else:
        counts, total = export_torchvision(args, out, raw)

    print(f"done: {len(counts)} classes, {total} images -> {out}")
    print({k: v for k, v in list(counts.items())[:5]}, "..." if len(counts) > 5 else "")

    if not args.keep_raw:
        shutil.rmtree(raw, ignore_errors=True)
        print(f"removed raw cache {raw}")


if __name__ == "__main__":
    main()
