#!/usr/bin/env python3
"""latent space exploration - for the curious mind"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import load_config
from factory import build_model
from schedule import NoiseScheduler


def _load_image(path: str, image_size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((image_size, image_size))
    arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _save_grid(samples, path: str):
    import torchvision.utils as vutils

    grid = vutils.make_grid(samples, nrow=4, normalize=True, value_range=(-1, 1))
    grid = (grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path)


class LatentExplorer:
    """encode images into noise latents, interpolate, and decode back."""

    def __init__(self, model, noise_scheduler, device="cuda", t_level: int = 500):
        self.model = model
        self.scheduler = noise_scheduler
        self.device = device
        self.t_level = t_level

    @torch.no_grad()
    def encode(self, img: torch.Tensor, seed: int = 0) -> torch.Tensor:
        """map an image to a deterministic noise latent at t_level."""
        img = img.to(self.device)
        t = torch.full((img.shape[0],), self.t_level, device=self.device, dtype=torch.long)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(img.shape, generator=gen).to(self.device)
        return self.scheduler.q_sample(img, t, noise)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor, steps: int = 50) -> torch.Tensor:
        """deterministic ddim reverse from t_level to 0."""
        self.model.eval()
        x = latent.to(self.device)
        ts = torch.linspace(self.t_level, 0, steps).round().long().to(self.device)
        ts = torch.unique_consecutive(ts)

        for i in range(len(ts)):
            t = ts[i].repeat(x.shape[0])
            t_prev = ts[i + 1].repeat(x.shape[0]) if i + 1 < len(ts) else torch.full_like(t, -1)

            pred_noise = self.model(x, t)["noise"]
            x0 = self.scheduler.predict_start_from_noise(x, t, pred_noise).clamp(-1, 1)

            alpha_prev = self.scheduler.alphas_cumprod[t_prev.clamp(min=0)]
            alpha_prev = torch.where(t_prev < 0, torch.ones_like(alpha_prev), alpha_prev)
            alpha_t = self.scheduler.alphas_cumprod[t]

            dir_xt = torch.sqrt((1 - alpha_prev).clamp(min=0)) * pred_noise
            x = alpha_prev.sqrt().view(-1, 1, 1, 1) * x0 + dir_xt

        return x

    def interpolate(self, img1: torch.Tensor, img2: torch.Tensor, n_steps: int = 8):
        l1 = self.encode(img1, seed=0)
        l2 = self.encode(img2, seed=1)

        results = []
        for t in torch.linspace(0, 1, n_steps):
            latent = (1 - t) * l1 + t * l2
            results.append(self.decode(latent).cpu())
        return results

    def analogy(self, a1, a2, b1, n_steps: int = 1):
        vec = self.encode(a2, seed=1) - self.encode(a1, seed=0)
        latent = self.encode(b1, seed=2) + vec
        return [self.decode(latent).cpu()]


def main():
    parser = argparse.ArgumentParser(description="explore latent space")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument("--img1", type=str)
    parser.add_argument("--img2", type=str)
    parser.add_argument("--output", type=str, default="outputs/latent_grid.png")
    parser.add_argument("--t-level", type=int, default=500)
    args = parser.parse_args()

    config = load_config(args.config)
    model = build_model(config)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt.get("ema_state_dict", ckpt.get("model_state_dict", ckpt)))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    scheduler = NoiseScheduler(timesteps=config.training.num_timesteps, noise_type=config.training.noise_type)
    explorer = LatentExplorer(model, scheduler, device, t_level=args.t_level)

    if args.img1 and args.img2:
        img1 = _load_image(args.img1, config.model.image_size)
        img2 = _load_image(args.img2, config.model.image_size)
        results = explorer.interpolate(img1, img2, n_steps=8)
        _save_grid(torch.cat(results, dim=0), args.output)
        print(f"saved interpolation grid to {args.output}")
    else:
        print("provide --img1 and --img2 to interpolate")


if __name__ == "__main__":
    main()
