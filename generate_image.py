#!/usr/bin/env python3
"""Generate images from trained model"""
import torch
import sys
from pathlib import Path

# Add src directory to path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

from config import load_config
from factory import build_model
from schedule import NoiseScheduler
from sampler import sample_with_confidence
from utils import save_image_grid

def main():
    print('🔧 Loading model...')
    cfg = load_config('configs/imagenet_80m.yaml')
    model = build_model(cfg).eval()
    
    print('📦 Loading checkpoint...')
    import glob
    # Find checkpoint files in common locations
    candidates = glob.glob('**/final.pt', recursive=True) + \
                 glob.glob('**/step_*.pt', recursive=True)
    
    if not candidates:
        print('❌ No checkpoint files found!')
        print('Current directory contents:')
        for item in Path('.').iterdir():
            print(f'  {item.name}')
        return
    
    ckpt_path = Path(candidates[0])
    print(f'📂 Found checkpoint: {ckpt_path}')
    ckpt = torch.load(str(ckpt_path), map_location='cpu')
    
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
    
    scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, scheduler = model.to(device), scheduler.to(device)
    
    print('🎨 Generating samples...')
    samples = sample_with_confidence(
        model, scheduler, (4, 3, 64, 64),
        num_steps=50, guidance_scale=3.0,
        y=torch.tensor([3]),  # Cat class
        progress=True
    )
    
    save_image_grid(samples, 'cat_results.png', nrow=2)
    print('💾 Saved to: cat_results.png')

if __name__ == '__main__':
    main()