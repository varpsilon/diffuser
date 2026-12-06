<div align="center">

# 🌫️ diffuser

**a from-scratch diffusion model that learns to denoise images by predicting not just noise, but also its uncertainty and confidence**

[![CI](https://img.shields.io/badge/build-passing-brightgreen?style=flat-square)]()
[![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)]()
[![Python](https://img.shields.io/badge/python-3.9%2B-blue?style=flat-square)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?style=flat-square)]()

</div>

## Overview

diffuser is a hands-on implementation of a diffusion probabilistic model built entirely from scratch. Unlike black-box frameworks, every component is implemented with transparency and research-first principles.

The model uses a hybrid architecture where the U-Net denoiser simultaneously predicts:
- **ε** - the noise added to the image
- **logσ** - the learned variance of the denoising distribution  
- **c** - a confidence score indicating prediction reliability

This enables more informed sampling and better uncertainty quantification.

## Key Features

**hybrid denoiser** - predicts noise + variance + confidence in a single forward pass

**learned time embeddings** - sinusoidal positional encodings with learnable scaling

**relative position bias** - attention that understands spatial relationships

**vae-style training** - combines mse loss with uncertainty-aware objectives

**advanced sampling** - cosine schedule with classifier-free guidance

**full logging** - wandb + tensorboard integration with EMA weights

## Installation

```bash
git clone https://github.com/varpsilon/diffuser
cd diffuser
pip install -r requirements.txt
```

A tiny real sample (150 images, 15/class) ships in `data_sample/imagenette/` so you can smoke-test without downloading:

```bash
python scripts/train_colab.py --config configs/train.yaml --data data_sample/imagenette --steps 200 --checkpoint_dir /tmp/ck --output_dir /tmp/out
```

The full 13k-image set is fetched with `scripts/prepare_data.py` (GitHub can't host 175 MB).

## Class-conditional model (~59M)

Beyond single-domain models, `HybridDenoiser` supports **class conditioning** (`model.num_classes`) with classifier-free guidance, so you can pick a class when sampling.

```bash
# Imagenette: 10 diverse real classes, ~13k images
python scripts/prepare_data.py --out data/imagenette --dataset imagenette

python scripts/train_colab.py --config configs/train.yaml --data data/imagenette \
    --checkpoint_dir checkpoints --output_dir outputs

# class ids are the sorted folder names:
# 0 cassette_player, 1 chain_saw, 2 church, 3 english_springer, 4 french_horn,
# 5 garbage_truck, 6 gas_pump, 7 golf_ball, 8 parachute, 9 tench
python scripts/sample.py --checkpoint checkpoints/latest.pt --config configs/train.yaml \
    --class_id 3 --n 16 --guidance 3.0 --sampler ddim --steps 100 --output outputs/class3.png
```

`configs/train.yaml` is 96×3 (~59.1M params), 256×256, 50K steps, label dropout 0.1 for CFG.

Reality check: ~59M from scratch gives **diverse images of the trained classes**, not promptable/photo-real general images. For "any type from text", fine-tune or run a pretrained SD/FLUX model.

## Data

diffuser gets images from `config.data.path` (or `--data PATH`), arranged as **folders = classes**. No dataset is shipped in the repo; grab one with the helper:

```bash
# high quality natural images (Smithsonian butterflies, ~1000 imgs)
python scripts/prepare_data.py --out data/butterflies --dataset hf \
    --repo huggan/smithsonian_butterflies_subset

# or classic benchmarks
python scripts/prepare_data.py --out data/flowers102 --dataset flowers102
python scripts/prepare_data.py --out data/cifar10  --dataset cifar10
python scripts/prepare_data.py --out data/mnist    --dataset mnist
```

Then train (set `model.num_classes` in the config to match the number of class folders):

```bash
python src/train.py --config configs/train.yaml --data data/butterflies
```

Your own images work too — just point `--data` at a folder of `class_name/*.jpg`.

## Training

```bash
# basic training
python src/train.py --config configs/train.yaml

# with custom settings
python src/train.py --config configs/train.yaml --steps 100000 --lr 5e-5
```

Training config controls:
- `image_size`: 64, 128, or 256
- `hidden_dim`: model capacity (64, 128, 256)
- `num_layers`: depth of the network
- `batch_size`: training batch size
- `learning_rate`: optimiser learning rate

## Google Colab

Open `notebooks/train_colab.ipynb` in Colab (**Runtime → Change runtime type → GPU**) and run the cells. It checks the GPU, installs only the light dependencies (keeping Colab's torch), optionally mounts Drive for durable checkpoints, then trains and samples.

From a Colab cell directly:

```bash
# one-time deps (does not reinstall torch/torchvision)
bash scripts/colab_setup.sh

# smoke test on synthetic data (~1 min)
python scripts/train_colab.py --synthetic --steps 5 --batch_size 4 --num_workers 0

# real training, checkpoints to Drive, auto-resume
python scripts/train_colab.py \
  --data /content/dataset \
  --checkpoint_dir /content/drive/MyDrive/diffuser/checkpoints \
  --output_dir /content/drive/MyDrive/diffuser/outputs \
  --resume auto

# sample from the latest checkpoint
python scripts/sample.py --checkpoint /content/drive/MyDrive/diffuser/checkpoints/latest.pt \
  --config configs/train.yaml --n 16 --output samples.png
```

`scripts/train_colab.py` supports overrides for `--steps`, `--batch_size`, `--lr`, `--image_size`, `--hidden_dim`, `--num_layers`, `--num_workers`, `--sample_every`, `--no_amp`, and `--resume` (`auto`/`latest`/path). Old step checkpoints are pruned to `logging.keep_last`.

## Sampling

```bash
# generate 16 samples
python scripts/sample.py --checkpoint checkpoints/final.pt --output samples.png --n 16

# with guidance
python scripts/sample.py --guidance 1.5 --checkpoint checkpoints/final.pt
```

## Latent Space Exploration

```bash
# interpolate between two images
python scripts/analyze_latents.py --img1 a.png --img2 b.png --output interp.png
```

## Project Structure

```
diffuser/
├── src/*.py           # core implementation
│   ├── config.py      # dataclasses + yaml loader
│   ├── schedule.py    # linear/cosine noise schedules
│   ├── denoiser.py    # hybrid u-net model
│   ├── loss.py        # vae-style hybrid loss
│   ├── sampler.py     # advanced diffusion sampler
│   └── train.py       # entry point
├── configs/train.yaml # model + training configuration
├── scripts/           # utilities
├── tests/             # pytest suite
├── Dockerfile         # container build
└── README.md
```

## License

MIT — feel free to experiment, modify, and build upon this code.