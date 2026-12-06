#!/usr/bin/env python3
"""sample script - generate images from trained model"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import load_config
from factory import build_model
from sampler import sample_with_confidence
from schedule import NoiseScheduler
from utils import describe_device, get_device, save_image_grid


def load_model(config, checkpoint_path, device):
    model = build_model(config)
    print(f"loading checkpoint from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description="sample from diffuser")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--output", type=str, default="samples.png")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--class_id", type=int, default=None, help="class to generate (conditional models)")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--sampler", type=str, default="ddpm", choices=["ddpm", "ddim"])
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    config = load_config(args.config)
    device = get_device()
    print(f"sampling on {describe_device(device)}")

    model = load_model(config, args.checkpoint, device)

    scheduler = NoiseScheduler(
        timesteps=config.training.num_timesteps,
        noise_type=config.training.noise_type,
        beta_start=config.training.beta_start,
        beta_end=config.training.beta_end,
    )

    num_steps = args.steps or config.sampling.num_steps
    size = config.model.image_size
    n = args.n

    y = None
    if getattr(model, "num_classes", 0) > 0:
        if args.class_id is not None:
            y = torch.full((n,), args.class_id, dtype=torch.long, device=device)
        else:
            y = (torch.arange(n, device=device) % model.num_classes).long()

    guidance = args.guidance
    if guidance is None:
        guidance = config.sampling.guidance_scale if y is not None else 1.0

    print(f"generating {n} samples ({args.sampler}, {num_steps} steps, guidance={guidance})...")

    samples = sample_with_confidence(
        model,
        scheduler,
        (n, config.model.channels, size, size),
        num_steps=num_steps,
        guidance_scale=guidance,
        y=y,
        sampler_type=args.sampler,
        eta=args.eta,
        progress=True,
    )

    out = save_image_grid(samples, args.output, nrow=4)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
