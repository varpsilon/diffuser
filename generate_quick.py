#!/usr/bin/env python3
"""Quick generation of sample images with class_id 3"""
import torch
import sys
from pathlib import Path
import torchvision.utils as vutils
from PIL import Image

src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

from config import load_config
from factory import build_model
from schedule import NoiseScheduler
from sampler import sample_with_confidence

print('Loading model...')
cfg = load_config('configs/imagenet_1000.yaml')
model = build_model(cfg).eval()

print('Loading checkpoint...')
ckpt = torch.load('final.pt', map_location='cpu', weights_only=False)
state = ckpt.get('ema_state_dict') or ckpt.get('model_state_dict')
model.load_state_dict(state)

scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
device = 'cpu'
model, scheduler = model.to(device), scheduler.to(device)

print('Generating 4 samples with class_id 3...')
samples = sample_with_confidence(
    model, scheduler, (4, 3, 64, 64),
    num_steps=10, 
    guidance_scale=3.0,
    y=torch.tensor([3, 3, 3, 3], device=device, dtype=torch.long),
    progress=True
)

for i in range(4):
    img = samples[i].clamp(-1, 1)
    grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
    arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
    output_path = f'cat_sample_{i+1}.png'
    Image.fromarray(arr).save(output_path)
    print(f'Saved: {output_path}')

print('Done!')

# Report file sizes
import os
print('\nGenerated files:')
for i in range(1, 5):
    path = f'cat_sample_{i}.png'
    size = os.path.getsize(path)
    print(f'  {path}: {size/1024:.2f} KB ({size} bytes)')