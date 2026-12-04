#!/usr/bin/env bash
# Colab / fresh-box dependency setup.
# Installs only the light dependencies and keeps any torch/torchvision
# that is already present (Colab ships with a GPU build).
set -euo pipefail

python3 -m pip install -q \
  numpy einops tqdm Pillow PyYAML omegaconf \
  tensorboard wandb scipy h5py psutil pytest pandas pyarrow

# verify torch is importable; if not, tell the user to install a matching build
python3 - <<'PY'
import torch
print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
PY
