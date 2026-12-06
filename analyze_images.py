#!/usr/bin/env python3
import torch
from PIL import Image
import numpy as np
from pathlib import Path

# Analyze existing bus samples
print('Analyzing existing bus_sample images...')
for i in range(1, 5):
    path = Path(f'downloads/bus_sample_{i}.png')
    if path.exists():
        img = Image.open(path)
        arr = np.array(img).astype(np.float32) / 255.0
        variance = np.var(arr)
        mean_val = np.mean(arr)
        size_kb = path.stat().st_size / 1024
        print(f'{path.name}: size={img.size}, mean={mean_val:.4f}, variance={variance:.6f}, size={size_kb:.2f} KB')