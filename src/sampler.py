"""advanced sampling with learned variance and (optional) class guidance"""
from typing import Callable, Optional, Tuple

import torch
from tqdm import tqdm


def _time_steps(num_steps: int, total: int, device) -> torch.Tensor:
    steps = torch.linspace(total - 1, 0, num_steps).round().long()
    return torch.unique_consecutive(steps).to(device)


def _bcast(coef: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return coef.view(-1, *([1] * (like.dim() - 1)))


def _predict_noise(model, x, t, y=None):
    out = model(x, t, y=y) if y is not None else model(x, t)
    return out["noise"]


class Sampler:
    """ancestral (ddpm) and deterministic (ddim) samplers."""

    def __init__(self, noise_scheduler, num_steps: int = 50, sampler_type: str = "ddpm", eta: float = 0.0):
        self.noise_scheduler = noise_scheduler
        self.num_steps = num_steps
        self.sampler_type = sampler_type
        self.eta = eta

    def _alpha_cumprod(self, idx: torch.Tensor) -> torch.Tensor:
        vals = self.noise_scheduler.alphas_cumprod[idx.clamp(min=0)]
        return torch.where(idx < 0, torch.ones_like(vals), vals)

    @torch.no_grad()
    def _step(self, pred_noise, x, t, t_prev):
        sched = self.noise_scheduler
        alpha_t = self._alpha_cumprod(t)
        alpha_prev = self._alpha_cumprod(t_prev)
        x0 = sched.predict_start_from_noise(x, t, pred_noise).clamp(-1, 1)

        if self.sampler_type == "ddim":
            sigma = self.eta * torch.sqrt(
                ((1 - alpha_prev) / (1 - alpha_t)).clamp(min=0) * (1 - alpha_t / alpha_prev).clamp(min=0)
            )
            dir_xt = _bcast(torch.sqrt((1 - alpha_prev - sigma ** 2).clamp(min=0)), x) * pred_noise
            x_prev = _bcast(alpha_prev.sqrt(), x) * x0 + dir_xt
            if self.eta > 0:
                x_prev = x_prev + _bcast(sigma, x) * torch.randn_like(x)
            return x_prev

        mean, variance = sched.q_posterior(x0, x, t)
        mean = torch.where((t_prev < 0).view(-1, 1, 1, 1), x0, mean)
        nonzero_mask = (t_prev >= 0).float().view(-1, 1, 1, 1)
        return mean + nonzero_mask * torch.sqrt(variance.clamp(min=0)) * torch.randn_like(x)

    @torch.no_grad()
    def sample(
        self,
        model,
        shape: Tuple[int, ...],
        y: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        y_null: Optional[torch.Tensor] = None,
        progress: bool = True,
        callback: Optional[Callable] = None,
    ) -> torch.Tensor:
        device = next(model.parameters()).device
        self.noise_scheduler.to(device)
        x = torch.randn(shape, device=device)
        steps = _time_steps(self.num_steps, self.noise_scheduler.timesteps, device)

        apply_cfg = y is not None and y_null is not None and guidance_scale != 1.0

        iterator = range(len(steps))
        if progress:
            iterator = tqdm(iterator, desc="sampling")

        for i in iterator:
            t = steps[i].repeat(shape[0])
            t_prev = steps[i + 1].repeat(shape[0]) if i + 1 < len(steps) else torch.full_like(t, -1)

            if apply_cfg:
                pred_cond = _predict_noise(model, x, t, y)
                pred_uncond = _predict_noise(model, x, t, y_null)
                pred_noise = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                pred_noise = _predict_noise(model, x, t, y)

            x = self._step(pred_noise, x, t, t_prev)
            if callback is not None:
                callback(i, x)
        return x


@torch.no_grad()
def sample_with_confidence(
    model,
    noise_scheduler,
    shape: Tuple[int, ...],
    num_steps: int = 50,
    guidance_scale: float = 1.0,
    y: Optional[torch.Tensor] = None,
    progress: bool = True,
    sampler_type: str = "ddpm",
    eta: float = 0.0,
) -> torch.Tensor:
    """sample with optional class conditioning and classifier-free guidance."""
    sampler = Sampler(noise_scheduler, num_steps=num_steps, sampler_type=sampler_type, eta=eta)
    y_null = None
    if y is not None and getattr(model, "num_classes", 0) > 0:
        y_null = torch.full_like(y, model.num_classes)
    return sampler.sample(
        model, shape, y=y, guidance_scale=guidance_scale, y_null=y_null, progress=progress
    )
