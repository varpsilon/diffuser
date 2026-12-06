"""builders shared by the training and sampling entry points"""
from denoiser import HybridDenoiser
from loss import DiffusionLoss
from schedule import NoiseScheduler


def build_model(config) -> HybridDenoiser:
    m = config.model
    return HybridDenoiser(
        in_channels=m.channels,
        hidden_dim=m.hidden_dim,
        num_layers=m.num_layers,
        attention_from=m.attention_from,
        num_heads=m.num_heads,
        dim_head=m.dim_head,
        time_emb_dim=m.time_emb_dim,
        dropout=m.dropout,
        stochastic_depth=m.stochastic_depth,
        norm_groups=m.norm_groups,
        num_classes=m.num_classes,
        use_variance_prediction=m.use_variance_prediction,
        use_confidence=m.use_confidence,
    )


def build_scheduler(config) -> NoiseScheduler:
    t = config.training
    return NoiseScheduler(
        timesteps=t.num_timesteps,
        noise_type=t.noise_type,
        beta_start=t.beta_start,
        beta_end=t.beta_end,
    )


def build_loss_fn(config) -> DiffusionLoss:
    return DiffusionLoss(
        confidence_weight=0.1,
        variance_weight=0.1,
        timesteps=config.training.num_timesteps,
    )
