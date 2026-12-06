#!/usr/bin/env python3
"""Quick improved bus image generation"""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import load_config
from factory import build_model
from schedule import NoiseScheduler
from sampler import sample_with_confidence
from utils import save_image_grid

print("🚍 Generating improved bus image...")
print("   Steps: 50 | Guidance: 5.0 | Classes: 1001 (ImageNet)")

# Load model
config = load_config("configs/imagenet_correct.yaml")
model = build_model(config).eval()
ckpt = torch.load("./final.pt", map_location="cpu")
model.load_state_dict(ckpt["model_state_dict"])

print(f"✅ Model loaded! ({sum(p.numel() for p in model.parameters()):,} params)")

# Generate with improved settings
scheduler = NoiseScheduler(timesteps=1000, noise_type="linear")
samples = sample_with_confidence(
    model, scheduler, (4, 3, 64, 64), 
    num_steps=50, guidance_scale=5.0, 
    y=torch.tensor([408]),  # bus class
    progress=True
)

# Save
out = "downloads/bus_better.png"
save_image_grid(samples, out, nrow=2)
print(f"💾 Saved to: {out}")
print("✅ Done!")