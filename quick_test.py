#!/usr/bin/env python3
import torch
import sys
from pathlib import Path
import torchvision.utils as vutils
from PIL import Image
import time
import warnings

src_dir = Path('src')
sys.path.insert(0, str(src_dir))

from config import load_config
from factory import build_model
from schedule import NoiseScheduler
from sampler import sample_with_confidence

OUTPUT_DIR = Path('downloads')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading model...")
cfg = load_config('configs/imagenet_1000.yaml')
model = build_model(cfg).eval()

print("Loading checkpoint...")
ckpt = torch.load('final.pt', map_location='cpu', weights_only=False)
step_count = ckpt.get('step', 'N/A')
state = ckpt.get('ema_state_dict') or ckpt.get('model_state_dict')
model.load_state_dict(state)
print(f"Loaded checkpoint step: {step_count}")

scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
model, scheduler = model.to(device), scheduler.to(device)

print("Generating 4 samples with steps=20, guidance=3.0...")
start = time.time()
y = torch.tensor([408, 408, 408, 408], device=device, dtype=torch.long)
samples = sample_with_confidence(model, scheduler, (4, 3, 64, 64), num_steps=20, guidance_scale=3.0, y=y, progress=True)
elapsed = time.time() - start
print(f"Generated in {elapsed:.2f}s")

# Save all 4 images
for i in range(4):
    img = samples[i].clamp(-1, 1)
    grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
    arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(OUTPUT_DIR / f'bus_default_{i+1}.png')
print("Saved images")

print("Done!")