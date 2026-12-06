#!/usr/bin/env python3
"""Diagnostic tests for noisy images - test different sampling parameters"""
import torch
import sys
from pathlib import Path
import torchvision.utils as vutils
from PIL import Image
import numpy as np
import time
import warnings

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

def calculate_metrics(image_path):
    """Calculate image quality metrics"""
    img = Image.open(image_path)
    arr = np.array(img).astype(np.float32) / 255.0
    variance = np.var(arr)
    mean_val = np.mean(arr)
    return {'size': img.size, 'mode': img.mode, 'mean': mean_val, 'variance': variance}

def run_diagnostic_test(test_name, num_steps, guidance_scale, model, scheduler, cfg, ckpt, output_file=None, class_id=408):
    """Run a single diagnostic test with specified parameters"""
    print(f"\n{'='*60}")
    print(f"Test: {test_name}")
    print(f"Parameters: steps={num_steps}, guidance={guidance_scale}")
    print('='*60)
    
    start_time = time.time()
    warnings_list = []
    loss_value = None
    
    # Extract checkpoint info
    step_count = ckpt.get('step', 'N/A')
    config_info = ckpt.get('config', {})
    if isinstance(config_info, dict):
        train_config = config_info.get('training', {})
        if isinstance(train_config, dict):
            loss_value = train_config.get('num_steps', 'N/A')
    
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f'   Using device: {device}')
            
            print(f'✅ Model loaded! hidden_dim={cfg.model.hidden_dim}, num_classes={model.num_classes}')
            print(f'   Total params: {sum(p.numel() for p in model.parameters()):,}')
            print(f'   Checkpoint step: {step_count}')
            
            print(f'🎨 Generating 4 samples with class_id {class_id} (bus class from ImageNet)...')
            
            y = torch.tensor([class_id, class_id, class_id, class_id], device=device, dtype=torch.long)
            
            samples = sample_with_confidence(
                model, scheduler, (4, 3, 64, 64),
                num_steps=num_steps, guidance_scale=guidance_scale,
                y=y, progress=True
            )
            
            output_paths = []
            base_name = output_file or f'bus_{test_name}'
            for i in range(4):
                img = samples[i].clamp(-1, 1)
                grid = vutils.make_grid(img.unsqueeze(0), nrow=1, normalize=True, value_range=(-1, 1))
                arr = (grid * 255).byte().permute(1, 2, 0).cpu().numpy()
                if i == 0:
                    output_path = OUTPUT_DIR / f'{base_name}.png'
                else:
                    output_path = OUTPUT_DIR / f'{base_name}_{i+1}.png'
                Image.fromarray(arr).save(output_path)
                output_paths.append(output_path)
                print(f'  💾 Saved: {output_path}')
            
            elapsed_time = time.time() - start_time
            print(f'✅ Test {test_name} completed in {elapsed_time:.2f}s')
            
            for warning in w:
                warnings_list.append(str(warning.message))
            
            metrics = {}
            total_size = 0
            for path in output_paths:
                size_kb = path.stat().st_size / 1024
                total_size += path.stat().st_size
                file_metrics = calculate_metrics(path)
                metrics[path.name] = file_metrics
            
            return {
                'test_name': test_name, 'num_steps': num_steps, 'guidance_scale': guidance_scale,
                'checkpoint_step': step_count, 'loss_value': loss_value,
                'elapsed_time': elapsed_time, 'warnings': warnings_list,
                'files': output_paths, 'metrics': metrics, 'total_size_kb': total_size / 1024
            }
            
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f'❌ Error in test {test_name}: {e}')
        import traceback
        traceback.print_exc()
        return {
            'test_name': test_name, 'num_steps': num_steps, 'guidance_scale': guidance_scale,
            'checkpoint_step': step_count, 'loss_value': loss_value,
            'elapsed_time': elapsed_time, 'warnings': [str(e)],
            'files': [], 'metrics': {}, 'error': str(e)
        }

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load model and checkpoint once
    print("🔧 Loading model with ImageNet config...")
    cfg = load_config('configs/imagenet_1000.yaml')
    model = build_model(cfg).eval()
    
    print("📦 Loading ImageNet checkpoint (final.pt)...")
    ckpt_path = Path('final.pt')
    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    
    step_count = ckpt.get('step', 'N/A')
    print(f"   Checkpoint step: {step_count}")
    
    state = ckpt.get('ema_state_dict') or ckpt.get('model_state_dict')
    model.load_state_dict(state)
    print(f"✅ Loaded checkpoint (EMA weights)")
    
    print(f"✅ Model loaded! hidden_dim={cfg.model.hidden_dim}, num_classes={model.num_classes}")
    print(f"   Total params: {sum(p.numel() for p in model.parameters()):,}")
    
    scheduler = NoiseScheduler(timesteps=1000, noise_type='linear')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   Using device: {device}")
    model, scheduler = model.to(device), scheduler.to(device)
    
    tests = [
        {'name': 'default', 'steps': 50, 'guidance': 3.0, 'output_file': 'bus_default'},
        {'name': 'high_quality', 'steps': 100, 'guidance': 5.0, 'output_file': 'bus_high_quality'},
        {'name': 'very_high', 'steps': 200, 'guidance': 7.0, 'output_file': 'bus_very_high'},
    ]
    
    results = []
    for test in tests:
        result = run_diagnostic_test(
            test['name'], test['steps'], test['guidance'],
            model, scheduler, cfg, ckpt, output_file=test['output_file']
        )
        results.append(result)
    
    # Get loss value from first result (same checkpoint for all)
    loss_value = results[0]['loss_value'] if results else 'N/A'
    
    print('\n' + '='*80)
    print('DIAGNOSTIC SUMMARY')
    print('='*80)
    
    for result in results:
        print(f"\nTest: {result['test_name']}")
        print(f"  Parameters: steps={result['num_steps']}, guidance={result['guidance_scale']}")
        print(f"  Checkpoint Step: {result['checkpoint_step']}")
        print(f"  Loss Value (training steps): {result['loss_value']}")
        print(f"  Elapsed Time: {result['elapsed_time']:.2f}s")
        if result.get('warnings'):
            print(f"  Warnings/Errors: {result['warnings']}")
        if result.get('error'):
            print(f"  Error: {result['error']}")
        if result.get('metrics'):
            for fname, metrics in result['metrics'].items():
                print(f"  {fname}: mean={metrics['mean']:.4f}, variance={metrics['variance']:.6f}, size={metrics['size']}")
        print(f"  Total Size: {result['total_size_kb']:.2f} KB")
    
    print('\n' + '='*80)
    print('IMAGE QUALITY COMPARISON')
    print('='*80)
    
    print('\n📊 Generated Files:')
    for result in results:
        for fname, metrics in result['metrics'].items():
            print(f'  {fname}: mean={metrics["mean"]:.4f}, variance={metrics["variance"]:.6f}')
    
    print('\n✅ All diagnostic tests completed!')

if __name__ == '__main__':
    main()