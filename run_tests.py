#!/usr/bin/env python3
import torch
import sys
from pathlib import Path
import torchvision.utils as vutils
from PIL import Image
import numpy as np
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

# Load once
print('Loading model...')
cfg = load_config('configs/imagenet_1000.yaml')
model = build_model(cfg).eval()

print('Loading checkpoint...')
ckpt = torch.load('final.pt', map_location='cpu', weights_only=False)
step_count = ckpt.get('step', 'N/A')
config_info = ckpt.get('config', {})
train_config = config_info.get('training', {}) if isinstance(config_info, dict) else {}
loss_value = train_config.get('num_steps', 'N/A') if isinstance(train_config, dict) else 'N/A'

state = ckpt.get('ema_state_dict') or ckpt.get('model_state_dict')
model.load_state_dict(state)
print(f'Loaded checkpoint step: {step_count}, training steps (loss proxy): {loss_value}')

scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')
model, scheduler = model.to(device), scheduler.to(device)

class_id = 408  # bus class
print(f'Model: hidden_dim={cfg.model.hidden_dim}, num_classes={model.num_classes}')
print(f'Total params: {sum(p.numel() for p in model.parameters()):,}')

def generate_test(name, num_steps, guidance_scale, output_name):
    print(f'\n--- Test: {name} (steps={num_steps}, guidance={guidance_scale}) ---')
    start = time.time()
    y = torch.tensor([class_id, class_id, class_id, class_id], device=device, dtype=torch.long)
    
    samples = sample_with_confidence(
        model, scheduler, (4, 3, 64, 64),
        num_steps=num_steps, guidance_scale=guidance_scale,
        y=y, progress=True
    )
    
    elapsed = time.time() - start
    
    # Save all 4 images
    paths = []
    for i in range(4):
        img = samples[i].clamp(-1, 1)
        grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
        arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
        if i == 0:
            path = OUTPUT_DIR / f'{output_name}.png'
        else:
            path = OUTPUT_DIR / f'{output_name}_{i+1}.png'
        Image.fromarray(arr).save(path)
        paths.append(path)
        # Calculate metrics
        arr_f = arr.astype(np.float32) / 255.0
        var = np.var(arr_f)
        mean_val = np.mean(arr_f)
        size_kb = path.stat().st_size / 1024
        print(f'  {path.name}: mean={mean_val:.4f}, variance={var:.6f}, size={size_kb:.2f} KB')
    
    return {
        'name': name,
        'steps': num_steps,
        'guidance': guidance_scale,
        'elapsed': elapsed,
        'checkpoint_step': step_count,
        'loss_value': loss_value,
        'paths': paths
    }

# Run tests
results = []

# Test 1: Default (steps=50, guidance=3.0)
results.append(generate_test('default', 50, 3.0, 'bus_default'))

# Test 2: High Quality (steps=100, guidance=5.0)  
results.append(generate_test('high_quality', 100, 5.0, 'bus_high_quality'))

# Test 3: Very High (steps=200, guidance=7.0)
results.append(generate_test('very_high', 200, 7.0, 'bus_very_high'))

# Summary
print('\n' + '='*80)
print('DIAGNOSTIC SUMMARY')
print('='*80)
for r in results:
    print(f"\nTest: {r['name']}")
    print(f"  Parameters: steps={r['steps']}, guidance={r['guidance']}")
    print(f"  Checkpoint Step: {r['checkpoint_step']}")
    print(f"  Loss Value (training steps): {r['loss_value']}")
    print(f"  Elapsed Time: {r['elapsed']:.2f}s")
    print(f"  Files: {[p.name for p in r['paths']]}")

print('\n✅ All tests completed!')