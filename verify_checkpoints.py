#!/usr/bin/env python3
"""Verify checkpoint files and generate images"""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

def verify_checkpoints():
    """Find and verify all .pt checkpoint files"""
    import glob
    
    print("🔍 Searching for checkpoint files...")
    
    # Search in multiple locations
    locations = [
        "/kaggle/working/checkpoints/",
        "./checkpoints/",
        "/kaggle/working/",
        "."
    ]
    
    all_checkpoints = []
    for loc in locations:
        if Path(loc).exists():
            checkpoints = list(Path(loc).glob("*.pt"))
            all_checkpoints.extend(checkpoints)
    
    if not all_checkpoints:
        print("❌ No checkpoint files found!")
        print("\n📂 Checking current directory...")
        for item in Path('.').iterdir():
            if item.is_file():
                print(f"  {item.name} ({item.stat().st_size / 1e6:.2f} MB)")
        return None
    
    print(f"\n✅ Found {len(all_checkpoints)} checkpoint(s):\n")
    
    for ckpt_path in sorted(all_checkpoints, key=lambda x: x.name):
        try:
            print(f"📂 {ckpt_path}")
            print(f"   Size: {ckpt_path.stat().st_size / 1e6:.2f} MB")
            
            ckpt = torch.load(str(ckpt_path), map_location='cpu')
            
            # Extract info
            if 'step' in ckpt:
                print(f"   Step: {ckpt['step']}")
            if 'loss' in ckpt:
                print(f"   Loss: {ckpt['loss']:.4f}")
            if 'model_state_dict' in ckpt:
                print(f"   Keys: model_state_dict")
            if 'ema_state_dict' in ckpt:
                print(f"   Keys: ema_state_dict (better quality)")
            if 'state_dict' in ckpt:
                print(f"   Keys: state_dict")
            
            print()
        except Exception as e:
            print(f"   ⚠️ Error loading: {e}\n")
    
    # Return best checkpoint (highest step)
    valid_checkpoints = []
    for ckpt_path in all_checkpoints:
        try:
            ckpt = torch.load(str(ckpt_path), map_location='cpu')
            step = ckpt.get('step', 0)
            valid_checkpoints.append((step, ckpt_path))
        except:
            pass
    
    if valid_checkpoints:
        best = max(valid_checkpoints, key=lambda x: x[0])
        print(f"🏆 Best checkpoint: {best[1]} ({best[0]} steps)")
        return best[1]
    
    return None

def generate_image(ckpt_path):
    """Generate image using the checkpoint"""
    from config import load_config
    from factory import build_model
    from schedule import NoiseScheduler
    from sampler import sample_with_confidence
    from utils import save_image_grid
    
    print(f"\n🔧 Loading model from {ckpt_path}...")
    cfg = load_config('configs/imagenet_80m.yaml')
    model = build_model(cfg).eval()
    
    ckpt = torch.load(str(ckpt_path), map_location='cpu')
    
    # Try different loading strategies
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
        print("✅ Loaded model_state_dict")
    elif 'ema_state_dict' in ckpt:
        model.load_state_dict(ckpt['ema_state_dict'])
        print("✅ Loaded EMA weights (better quality)")
    elif 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
        print("✅ Loaded state_dict")
    else:
        model.load_state_dict(ckpt)
        print("✅ Loaded checkpoint directly")
    
    print(f"✅ Model loaded! Params: {sum(p.numel() for p in model.parameters()):,}")
    
    scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, scheduler = model.to(device), scheduler.to(device)
    
    print('🎨 Generating samples (4 images, num_steps=50, guidance=3.0)...')
    samples = sample_with_confidence(
        model, scheduler, (4, 3, 64, 64),
        num_steps=50, guidance_scale=3.0,
        y=torch.tensor([3]),  # Cat class
        progress=True
    )
    
    output_path = 'generated_cat.png'
    save_image_grid(samples, output_path, nrow=2)
    print(f'💾 Saved to: {output_path}')
    
    return output_path

if __name__ == '__main__':
    ckpt_path = verify_checkpoints()
    if ckpt_path:
        generate_image(ckpt_path)