#!/usr/bin/env python3
import torch
import sys
from pathlib import Path
import torchvision.utils as vutils
from PIL import Image
import numpy as np
import time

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
config_info = ckpt.get('config', {})
train_config = config_info.get('training', {}) if isinstance(config_info, dict) else {}
loss_value = train_config.get('num_steps', 'N/A') if isinstance(train_config, dict) else 'N/A'

state = ckpt.get('ema_state_dict') or ckpt.get('model_state_dict')
model.load_state_dict(state)
print(f"Loaded checkpoint step: {step_count}, training steps: {loss_value}")

scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
model, scheduler = model.to(device), scheduler.to(device)

class_id = 408

# Quick test
print("Generating 4 samples with steps=10, guidance=3.0...")
start = time.time()
y = torch.tensor([class_id, class_id, class_id, class_id], device=device, dtype=torch.long)
samples = sample_with_confidence(model, scheduler, (4, 3, 64, 64), num_steps=10, guidance_scale=3.0, y=y, progress=True)
elapsed = time.time() - start
print(f"Generated in {elapsed:.2f}s")

# Save
for i in range(4):
    img = samples[i].clamp(-1, 1)
    grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
    arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
    path = OUTPUT_DIR / f'bus_quick_{i+1}.png'
    Image.fromarray(arr).save(path)
    arr_f = arr.astype(np.float32) / 255.0
    var = np.var(arr_f)
    mean_val = np.mean(arr_f)
    size_kb = path.stat().st_size / 1024
    print(f"  {path.name}: mean={mean_val:.4f}, variance={var:.6f}, size={size_kb:.2f} KB")

print(f"\nEstimated time for 50 steps: {elapsed * 5:.2f}s")
print(f"Estimated time for 100 steps: {elapsed * 10:.2f}s")
print(f"Estimated time for 200 steps: {elapsed * 20:.2f}s")