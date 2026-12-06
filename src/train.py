#!/usr/bin/env python3
"""main training script - the entry point"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from config import load_config
from data import get_dataloader
from factory import build_loss_fn, build_model, build_scheduler
from trainer import Trainer
from utils import describe_device, get_device, save_image_grid


def main():
    parser = argparse.ArgumentParser(description="train diffuser")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--data", type=str, default=None, help="dataset root (overrides config)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--steps", type=int, default=None, help="override max training steps")
    parser.add_argument("--batch-size", type=int, default=None, help="override batch size")
    parser.add_argument("--lr", type=float, default=None, help="override learning rate")
    parser.add_argument(
        "--synthetic", action="store_true", help="use synthetic data (smoke test, no dataset)"
    )
    args = parser.parse_args()

    print(f"loading config from {args.config}...")
    config = load_config(args.config)

    if args.steps:
        config.training.num_steps = args.steps
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.lr:
        config.training.learning_rate = args.lr
    if args.data:
        config.data.path = args.data
        config.data.name = "custom"
    if args.synthetic:
        config.data.name = "synthetic"

    device = get_device(args.device)
    print(f"training on {describe_device(device)}")

    torch.manual_seed(0)

    model = build_model(config).to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    noise_scheduler = build_scheduler(config)
    loss_fn = build_loss_fn(config)

    train_loader = get_dataloader(config, augment=True)
    print(f"train batches per epoch: {len(train_loader)}")

    Path(config.logging.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.logging.output_dir).mkdir(parents=True, exist_ok=True)

    trainer = Trainer(model, noise_scheduler, loss_fn, config, device=device)
    trainer.fit(train_loader, num_steps=config.training.num_steps)

    path = trainer.save_checkpoint("final")
    print(f"final checkpoint saved: {path}")

    print("generating final samples...")
    samples = trainer.sample(16)
    out = Path(config.logging.output_dir) / f"samples_step_{trainer.step}.png"
    save_image_grid(samples, out)
    print(f"samples saved to {out}")

    trainer.close()


if __name__ == "__main__":
    main()
