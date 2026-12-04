"""end-to-end training + sampling smoke test on synthetic data"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import (
    Config,
    DataConfig,
    LoggingConfig,
    ModelConfig,
    OptimizerConfig,
    SamplingConfig,
    TrainingConfig,
)
from data import get_dataloader
from denoiser import HybridDenoiser
from loss import DiffusionLoss
from schedule import NoiseScheduler
from trainer import Trainer


def _config(tmp_path, num_steps=2):
    return Config(
        model=ModelConfig(
            image_size=16,
            hidden_dim=32,
            num_layers=2,
            num_heads=2,
            dim_head=32,
            time_emb_dim=64,
            dropout=0.0,
        ),
        training=TrainingConfig(
            batch_size=2,
            num_steps=num_steps,
            num_timesteps=50,
            amp=False,
            ema=True,
            grad_clip=1.0,
        ),
        optimizer=OptimizerConfig(),
        sampling=SamplingConfig(num_steps=3),
        data=DataConfig(name="synthetic", max_size=16),
        logging=LoggingConfig(
            checkpoint_dir=str(tmp_path / "ckpt"),
            output_dir=str(tmp_path / "out"),
            log_every=1,
            save_every=2,
            val_every=100,
        ),
    )


def test_training_and_sampling(tmp_path):
    cfg = _config(tmp_path)
    model = HybridDenoiser(
        in_channels=3,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        dim_head=cfg.model.dim_head,
        time_emb_dim=cfg.model.time_emb_dim,
        dropout=cfg.model.dropout,
    )

    scheduler = NoiseScheduler(cfg.training.num_timesteps, noise_type="linear")
    loss_fn = DiffusionLoss(timesteps=cfg.training.num_timesteps)
    loader = get_dataloader(cfg)

    trainer = Trainer(model, scheduler, loss_fn, cfg, device="cpu", use_amp=False)
    trainer.fit(loader, num_steps=2)

    assert trainer.step == 2
    ckpt = Path(cfg.logging.checkpoint_dir) / "latest.pt"
    assert ckpt.exists()

    samples = trainer.sample(2)
    assert samples.shape == (2, 3, 16, 16)
    assert torch.isfinite(samples).all()
    trainer.close()


def test_conditional_training_and_sampling(tmp_path):
    cfg = _config(tmp_path)
    cfg.model.num_classes = 10
    cfg.training.label_dropout = 0.1
    cfg.sampling.guidance_scale = 3.0

    model = HybridDenoiser(
        in_channels=3,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        dim_head=cfg.model.dim_head,
        time_emb_dim=cfg.model.time_emb_dim,
        dropout=cfg.model.dropout,
        norm_groups=cfg.model.norm_groups,
        num_classes=cfg.model.num_classes,
    )
    assert model.label_emb is not None

    scheduler = NoiseScheduler(cfg.training.num_timesteps)
    trainer = Trainer(
        model, scheduler, DiffusionLoss(), cfg, device="cpu", use_amp=False, use_ema=False
    )
    trainer.fit(get_dataloader(cfg), num_steps=2)
    assert trainer.step == 2

    samples = trainer.sample(4, class_ids=[0, 1, 2, 3], guidance_scale=3.0)
    assert samples.shape == (4, 3, 16, 16)
    assert torch.isfinite(samples).all()
    trainer.close()


def test_loss_decreases_step_runs():
    x0 = torch.randn(2, 3, 8, 8)
    noise = torch.randn_like(x0)
    scheduler = NoiseScheduler(20)
    t = torch.tensor([5, 10])
    x_t = scheduler.q_sample(x0, t, noise)

    pred = {
        "noise": noise.clone(),
        "variance": torch.zeros(2, 1, 8, 8),
        "confidence": torch.ones(2, 1, 8, 8),
    }
    loss_fn = DiffusionLoss(confidence_weight=0.1, variance_weight=0.1)
    loss, metrics = loss_fn(pred, noise, x0, x_t, t, scheduler)

    # perfect noise prediction -> mse ~ 0
    assert metrics["mse"] < 1e-6
    assert torch.isfinite(loss)
