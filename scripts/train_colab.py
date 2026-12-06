#!/usr/bin/env python3
"""
Google Colab Training Script for ~59M diffusion model
Training time: ~10-15 hours on a T4 GPU at 256x256 (resume-friendly).

Quick start (inside Colab):
    ========================================
    🎬 59M Class-Conditional Diffusion Model
    ========================================
    
    Step 1: Check GPU
        import torch
        print('CUDA:', torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f'GPU: {p.name}, {p.total_memory/1e9:.1f} GB')
    
    Step 2: Get dataset (Imagenette - 10 classes)
        !python scripts/prepare_data.py --out /content/imagenette --dataset imagenette
    
    Step 3: Smoke test (quick 5 steps)
        !python scripts/train_colab.py --synthetic --steps 5
    
    Step 4: Full training (~59M parameters)
        !python scripts/train_colab.py --config configs/train.yaml \
            --data /content/imagenette \
            --checkpoint_dir /content/drive/MyDrive/diffuser/checkpoints \
            --output_dir /content/drive/MyDrive/diffuser/outputs

Notes:
    - Uses mixed precision (AMP) for faster training
    - EMA weights for better sample quality
    - Classifier-free guidance for class conditioning
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch

from config import load_config
from data import get_dataloader
from factory import build_loss_fn, build_model, build_scheduler
from trainer import Trainer
from utils import describe_device, get_device, save_image_grid


def parse_args():
    p = argparse.ArgumentParser(description="Train diffusion model on Colab")
    p.add_argument("--config", type=str, default="configs/train.yaml")
    p.add_argument("--data", type=str, default=None, help="dataset root (overrides config)")
    p.add_argument("--synthetic", action="store_true", help="use synthetic data (smoke test)")
    p.add_argument("--steps", type=int, default=None, help="override training steps")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--image_size", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--num_layers", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--checkpoint_dir", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None, help="'auto', 'latest', or a ckpt path")
    p.add_argument("--sample_every", type=int, default=None, help="save a sample grid every N steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision")
    return p.parse_args()


def apply_overrides(config, args):
    if args.data:
        config.data.path = args.data
        config.data.name = "colab"
    if args.synthetic:
        config.data.name = "synthetic"
    if args.steps:
        config.training.num_steps = args.steps
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.lr:
        config.training.learning_rate = args.lr
    if args.image_size:
        config.model.image_size = args.image_size
    if args.hidden_dim:
        config.model.hidden_dim = args.hidden_dim
    if args.num_layers:
        config.model.num_layers = args.num_layers
    if args.num_workers is not None:
        config.data.num_workers = args.num_workers
    if args.checkpoint_dir:
        config.logging.checkpoint_dir = args.checkpoint_dir
    if args.output_dir:
        config.logging.output_dir = args.output_dir
    if args.no_amp:
        config.training.amp = False
    return config


def resolve_resume(config, resume):
    if not resume:
        return None
    if resume in ("auto", "latest"):
        candidate = Path(config.logging.checkpoint_dir) / "latest.pt"
        return str(candidate) if candidate.exists() else None
    return resume if Path(resume).exists() else None


def train_colab(args):
    config = apply_overrides(load_config(args.config), args)
    device = get_device(args.device)
    print(f"loaded config from {args.config}")
    print(f"training on {describe_device(device)}")

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    Path(config.logging.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.logging.output_dir).mkdir(parents=True, exist_ok=True)

    model = build_model(config).to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    noise_scheduler = build_scheduler(config)
    loss_fn = build_loss_fn(config)
    train_loader = get_dataloader(config, augment=True)
    print(f"batches per epoch: {len(train_loader)}")

    trainer = Trainer(model, noise_scheduler, loss_fn, config, device=device)

    resume_path = resolve_resume(config, args.resume)
    if resume_path:
        print(f"resuming from {resume_path}...")
        trainer.load_checkpoint(resume_path)
        print(f"resumed at step {trainer.step}")

    sample_every = args.sample_every or getattr(config.logging, "sample_every", None)
    target = config.training.num_steps

    trainer.fit(
        train_loader,
        num_steps=target,
        sample_every=sample_every,
    )

    path = trainer.save_checkpoint("final")
    print(f"saved final checkpoint: {path}")

    print("generating final samples...")
    samples = trainer.sample(16)
    out = save_image_grid(
        samples, Path(config.logging.output_dir) / "final_samples.png", nrow=4
    )
    print(f"samples saved to {out}")

    trainer.close()


def main():
    train_colab(parse_args())


if __name__ == "__main__":
    main()
