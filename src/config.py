"""config loader"""
from dataclasses import dataclass, field, fields
from typing import List, Tuple

import yaml
from omegaconf import OmegaConf


@dataclass
class ModelConfig:
    channels: int = 3
    image_size: int = 64
    hidden_dim: int = 128
    num_layers: int = 4
    attention_from: int = 1
    num_heads: int = 4
    dim_head: int = 64
    ff_mult: int = 4
    time_emb_dim: int = 256
    dropout: float = 0.1
    stochastic_depth: float = 0.2
    norm_groups: int = 32
    num_classes: int = 0
    use_variance_prediction: bool = True
    use_confidence: bool = True


@dataclass
class TrainingConfig:
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_steps: int = 1000000
    lr_schedule: str = "cosine"
    noise_type: str = "linear"
    num_timesteps: int = 1000
    beta_start: float = 0.0001
    beta_end: float = 0.02
    grad_clip: float = 1.0
    amp: bool = True
    ema: bool = True
    ema_decay: float = 0.999
    label_dropout: float = 0.1


@dataclass
class OptimizerConfig:
    type: str = "adamw"
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8


@dataclass
class SamplingConfig:
    num_steps: int = 50
    noise_schedule: str = "cosine"
    sampler_type: str = "ddpm"
    guidance_scale: float = 0.0
    eta: float = 0.0


@dataclass
class DataConfig:
    name: str = "lavender"
    path: str = "data/lavender"
    num_workers: int = 4
    max_size: int = None
    extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")


@dataclass
class LoggingConfig:
    log_every: int = 100
    val_every: int = 1000
    save_every: int = 5000
    checkpoint_dir: str = "checkpoints/"
    output_dir: str = "outputs/"
    wandb_project: str = "diffuser"
    keep_last: int = 3
    sample_every: int = None


@dataclass
class Config:
    model: ModelConfig
    training: TrainingConfig
    optimizer: OptimizerConfig
    sampling: SamplingConfig
    data: DataConfig
    logging: LoggingConfig


def _coerce(value, annotation):
    """coerce yaml scalars (e.g. '1e-4' read as a string) to the field type."""
    if not isinstance(value, str):
        return value
    if annotation in (int, float, bool):
        try:
            if annotation is bool:
                return value.strip().lower() in ("1", "true", "yes", "on")
            return annotation(value)
        except (TypeError, ValueError):
            return value
    return value


def _from_dict(cls, raw: dict):
    """build a dataclass from a dict, ignoring unknown keys."""
    if raw is None:
        raw = {}
    if OmegaConf.is_config(raw):
        raw = OmegaConf.to_container(raw, resolve=True)
    kwargs = {}
    for f in fields(cls):
        if f.name in raw:
            kwargs[f.name] = _coerce(raw[f.name], f.type)
    return cls(**kwargs)


def load_config(path: str) -> Config:
    """load and validate config from yaml file."""
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    cfg = OmegaConf.create(raw)

    return Config(
        model=_from_dict(ModelConfig, cfg.get("model")),
        training=_from_dict(TrainingConfig, cfg.get("training")),
        optimizer=_from_dict(OptimizerConfig, cfg.get("optimizer")),
        sampling=_from_dict(SamplingConfig, cfg.get("sampling")),
        data=_from_dict(DataConfig, cfg.get("data")),
        logging=_from_dict(LoggingConfig, cfg.get("logging")),
    )
