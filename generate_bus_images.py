#!/usr/bin/env python3
"""Generate individual sample images from trained model with class_id 408 (bus in ImageNet)"""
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

OUTPUT_DIR = Path(__file__).parent / "downloads"

def save_single_image(samples, idx, path):
    """Save a single image from samples tensor"""
    img = samples[idx].clamp(-1, 1)
    grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
    arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)
    return path

def main():
    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print('🔧 Loading model with ImageNet config...')
    cfg = load_config('configs/imagenet_1000.yaml')
    model = build_model(cfg).eval()
    
    print('📦 Loading ImageNet checkpoint (final.pt)...')
    ckpt_path = Path('final.pt')
    print(f'📂 Found checkpoint: {ckpt_path}')
    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    
    # Use EMA weights for better quality
    state = ckpt.get('ema_state_dict') or ckpt.get('model_state_dict')
    model.load_state_dict(state)
    print(f'✅ Loaded checkpoint (EMA weights)')
    
    print(f'✅ Model loaded! Architecture: hidden_dim={cfg.model.hidden_dim}, num_classes={model.num_classes}')
    print(f'   Total params: {sum(p.numel() for p in model.parameters()):,}')
    
    scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'   Using device: {device}')
    model, scheduler = model.to(device), scheduler.to(device)
    
    # ImageNet class 408 = bus
    class_id = 408
    print(f'🎨 Generating 4 samples with class_id {class_id} (bus class from ImageNet)...')
    
    # Generate 4 samples in a single batch
    samples = sample_with_confidence(
        model, scheduler, (4, 3, 64, 64),
        num_steps=50, guidance_scale=3.0,
        y=torch.tensor([class_id, class_id, class_id, class_id], device=device, dtype=torch.long),
        progress=True
    )
    
    # Save each image individually with clear names to downloads folder
    output_paths = []
    for i in range(4):
        img = samples[i].clamp(-1, 1)
        grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
        arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
        output_path = OUTPUT_DIR / f'bus_sample_{i+1}.png'
        Image.fromarray(arr).save(output_path)
        output_paths.append(output_path)
        print(f'  💾 Saved: {output_path}')
    
    print('✅ All 4 sample images generated successfully!')
    
    # Report file sizes and paths
    print('\n📊 Generated Files:')
    total_size = 0
    for path in output_paths:
        size_kb = path.stat().st_size / 1024
        total_size += path.stat().st_size
        print(f'  {path}: {size_kb:.2f} KB ({path.stat().st_size:,} bytes)')
    print(f'  Total: {total_size/1024:.2f} KB')

if __name__ == '__main__':
    main()