"""advanced sampling with learned variance"""
from typing import Callable, Optional, Tuple

import torch
from tqdm import tqdm


def _time_steps(num_steps: int, total: int, device) -> torch.Tensor:
    """descending sampling schedule over [0, total-1]."""
    steps = torch.linspace(total - 1, 0, num_steps).round().long()
    uniq = torch.unique_consecutive(steps)
    return uniq.to(device)


def _bcast(coef: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return coef.view(-1, *([1] * (like.dim() - 1)))


class Sampler:
    """ancestral (ddpm) and deterministic (ddim) samplers."""

    def __init__(
        self,
        noise_scheduler,
        num_steps: int = 50,
        sampler_type: str = "ddpm",
        eta: float = 0.0,
    ):
        self.noise_scheduler = noise_scheduler
        self.num_steps = num_steps
        self.sampler_type = sampler_type
        self.eta = eta

    def _alpha_cumprod(self, idx: torch.Tensor) -> torch.Tensor:
        """alpha_cumprod for an index; index < 0 means the clean image (1.0)."""
        vals = self.noise_scheduler.alphas_cumprod[idx.clamp(min=0)]
        return torch.where(idx < 0, torch.ones_like(vals), vals)

    @torch.no_grad()
    def step(
        self,
        model,
        x: torch.Tensor,
        t: torch.Tensor,
        t_prev: torch.Tensor,
    ) -> torch.Tensor:
        """single reverse diffusion step from t -> t_prev."""
        pred_noise = model(x, t)["noise"]

        sched = self.noise_scheduler
        alpha_t = self._alpha_cumprod(t)
        alpha_prev = self._alpha_cumprod(t_prev)

        x0 = sched.predict_start_from_noise(x, t, pred_noise).clamp(-1, 1)

        if self.sampler_type == "ddim":
            sigma = self.eta * torch.sqrt(
                ((1 - alpha_prev) / (1 - alpha_t)).clamp(min=0)
                * (1 - alpha_t / alpha_prev).clamp(min=0)
            )
            dir_xt = _bcast(torch.sqrt((1 - alpha_prev - sigma ** 2).clamp(min=0)), x) * pred_noise
            x_prev = _bcast(alpha_prev.sqrt(), x) * x0 + dir_xt
            if self.eta > 0:
                x_prev = x_prev + _bcast(sigma, x) * torch.randn_like(x)
            return x_prev

        # ddpm ancestral sampling
        mean, variance = sched.q_posterior(x0, x, t)
        mean = torch.where((t_prev < 0).view(-1, 1, 1, 1), x0, mean)
        nonzero_mask = (t_prev >= 0).float().view(-1, 1, 1, 1)
        return mean + nonzero_mask * torch.sqrt(variance.clamp(min=0)) * torch.randn_like(x)

    @torch.no_grad()
    def sample(
        self,
        model,
        shape: Tuple[int, ...],
        progress: bool = True,
        callback: Optional[Callable] = None,
    ) -> torch.Tensor:
        """generate a batch of samples."""
        device = next(model.parameters()).device
        self.noise_scheduler.to(device)

        x = torch.randn(shape, device=device)
        steps = _time_steps(self.num_steps, self.noise_scheduler.timesteps, device)

        iterator = range(len(steps))
        if progress:
            iterator = tqdm(iterator, desc="sampling")

        for i in iterator:
            t = steps[i].repeat(shape[0])
            if i + 1 < len(steps):
                t_prev = steps[i + 1].repeat(shape[0])
            else:
                t_prev = torch.full_like(t, -1)
            x = self.step(model, x, t, t_prev)
            if callback is not None:
                callback(i, x)

        return x


@torch.no_grad()
def sample_with_confidence(
    model,
    noise_scheduler,
    shape: Tuple[int, ...],
    num_steps: int = 50,
    guidance_scale: float = 0.0,
    cond: Optional[dict] = None,
    progress: bool = True,
    sampler_type: str = "ddpm",
    eta: float = 0.0,
) -> torch.Tensor:
    """classifier-free guidance sampling (guidance_scale <= 1 disables it)."""
    device = next(model.parameters()).device
    noise_scheduler.to(device)

    x = torch.randn(shape, device=device)
    steps = _time_steps(num_steps, noise_scheduler.timesteps, device)

    iterator = range(len(steps))
    if progress:
        iterator = tqdm(iterator, desc="guidance sampling")

    for i in iterator:
        t = steps[i].repeat(shape[0])
        if i + 1 < len(steps):
            t_prev = steps[i + 1].repeat(shape[0])
        else:
            t_prev = torch.full_like(t, -1)

        out_cond = model(x, t, **cond) if cond is not None else model(x, t)
        pred_noise = out_cond["noise"]

        if cond is not None and guidance_scale != 1.0:
            out_uncond = model(x, t)
            pred_noise = out_uncond["noise"] + guidance_scale * (
                pred_noise - out_uncond["noise"]
            )

        alpha_t = noise_scheduler.alphas_cumprod[t]
        alpha_prev = noise_scheduler.alphas_cumprod[t_prev.clamp(min=0)]
        alpha_prev = torch.where(t_prev < 0, torch.ones_like(alpha_prev), alpha_prev)

        x0 = noise_scheduler.predict_start_from_noise(x, t, pred_noise).clamp(-1, 1)

        if sampler_type == "ddim":
            sigma = eta * torch.sqrt(
                ((1 - alpha_prev) / (1 - alpha_t)).clamp(min=0)
                * (1 - alpha_t / alpha_prev).clamp(min=0)
            )
            dir_xt = _bcast(torch.sqrt((1 - alpha_prev - sigma ** 2).clamp(min=0)), x) * pred_noise
            x = _bcast(alpha_prev.sqrt(), x) * x0 + dir_xt
            if eta > 0:
                x = x + _bcast(sigma, x) * torch.randn_like(x)
        else:
            mean, variance = noise_scheduler.q_posterior(x0, x, t)
            mean = torch.where((t_prev < 0).view(-1, 1, 1, 1), x0, mean)
            nonzero_mask = (t_prev >= 0).float().view(-1, 1, 1, 1)
            x = mean + nonzero_mask * torch.sqrt(variance.clamp(min=0)) * torch.randn_like(x)

    return x
