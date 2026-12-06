#!/usr/bin/env python3
"""Generate individual sample images from trained model with class_id 3 (typical cat class in ImageNet)"""
import torch
import sys
from pathlib import Path
import torchvision.utils as vutils
from PIL import Image
import numpy as np

# Add src directory to path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

from config import load_config
from factory import build_model
from schedule import NoiseScheduler
from sampler import sample_with_confidence

def save_single_image(samples, idx, path):
    """Save a single image from samples tensor"""
    img = samples[idx].clamp(-1, 1)
    grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
    arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)
    return path

def main():
    print('🔧 Loading model...')
    cfg = load_config('configs/imagenet_1000.yaml')
    model = build_model(cfg).eval()
    
    print('📦 Loading checkpoint...')
    ckpt_path = Path('final.pt')
    print(f'📂 Found checkpoint: {ckpt_path}')
    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
        print(f'✅ Loaded from model_state_dict')
    elif 'ema_state_dict' in ckpt:
        model.load_state_dict(ckpt['ema_state_dict'])
        print(f'✅ Loaded EMA weights (better quality)')
    else:
        model.load_state_dict(ckpt)
        print(f'✅ Loaded checkpoint directly')
    
    print(f'✅ Model loaded! Params: {sum(p.numel() for p in model.parameters()):,}')
    print(f'   Model num_classes: {model.num_classes}')
    
    scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'   Using device: {device}')
    model, scheduler = model.to(device), scheduler.to(device)
    
    print('🎨 Generating 4 samples with class_id 3 (typical cat class in ImageNet)...')
    
    # Generate 4 samples in a single batch for efficiency
    samples = sample_with_confidence(
        model, scheduler, (4, 3, 64, 64),
        num_steps=25, guidance_scale=3.0,  # Reduced steps for faster generation
        y=torch.tensor([3, 3, 3, 3], device=device, dtype=torch.long),
        progress=True
    )
    
    # Save each image individually with clear names
    output_paths = []
    for i in range(4):
        img = samples[i].clamp(-1, 1)
        grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
        arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
        output_path = f'cat_sample_{i+1}.png'
        Image.fromarray(arr).save(output_path)
        output_paths.append(output_path)
        print(f'  💾 Saved: {output_path}')
    
    print('✅ All 4 sample images generated successfully!')
    
    # Report file sizes and paths
    print('\n📊 Generated Files:')
    total_size = 0
    for path in output_paths:
        p = Path(path)
        size_kb = p.stat().st_size / 1024
        total_size += p.stat().st_size
        print(f'  {p.name}: {size_kb:.2f} KB ({p.stat().st_size:,} bytes)')
    print(f'  Total: {total_size/1024:.2f} KB')

if __name__ == '__main__':
    main()