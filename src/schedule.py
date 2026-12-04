"""noise schedule utilities"""
import math
from typing import Optional, Tuple

import torch


def linear_schedule(
    timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02
) -> Tuple[torch.Tensor, torch.Tensor]:
    """linear noise schedule."""
    betas = torch.linspace(beta_start, beta_end, timesteps)
    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas_cumprod


def cosine_schedule(timesteps: int, s: float = 0.008) -> Tuple[torch.Tensor, torch.Tensor]:
    """cosine noise schedule from improved ddpm."""
    steps = torch.arange(0, timesteps + 1, dtype=torch.float32)
    f = torch.cos((steps / timesteps + s) / (1 + s) * math.pi / 2) ** 2

    alphas_cumprod = f / f[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = torch.clamp(betas, min=1e-8, max=0.999)

    alphas_cumprod = alphas_cumprod[1:]
    return betas, alphas_cumprod


def get_noise_schedule(
    timesteps: int, noise_type: str = "linear", **kwargs
) -> Tuple[torch.Tensor, torch.Tensor]:
    """dispatch to the appropriate schedule."""
    if noise_type == "linear":
        return linear_schedule(
            timesteps,
            beta_start=kwargs.get("beta_start", 0.0001),
            beta_end=kwargs.get("beta_end", 0.02),
        )
    if noise_type == "cosine":
        return cosine_schedule(timesteps, s=kwargs.get("s", 0.008))
    raise ValueError(f"unknown noise schedule: {noise_type}")


class NoiseScheduler:
    """handles the forward and reverse diffusion process."""

    def __init__(self, timesteps: int, noise_type: str = "linear", **kwargs):
        self.timesteps = timesteps
        self.noise_type = noise_type
        self.betas, self.alphas_cumprod = get_noise_schedule(timesteps, noise_type, **kwargs)

        self.alphas = 1 - self.betas
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])

        # precomputed coefficients for the forward process
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)

        # coefficients for the reverse posterior q(x_{t-1} | x_t, x0)
        self.posterior_variance = (
            self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1 - self.alphas_cumprod_prev)
            * torch.sqrt(self.alphas)
            / (1 - self.alphas_cumprod)
        )

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """forward diffusion: x_t = sqrt(a_t) x0 + sqrt(1 - a_t) noise."""
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self._reshape(self.sqrt_alphas_cumprod[t], x_start)
        sqrt_one_minus_alphas_cumprod_t = self._reshape(
            self.sqrt_one_minus_alphas_cumprod[t], x_start
        )
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def predict_start_from_noise(self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """recover an estimate of x0 from x_t and predicted noise."""
        return (
            self._reshape(1 / self.sqrt_alphas_cumprod[t], x_t) * x_t
            - self._reshape(
                self.sqrt_one_minus_alphas_cumprod[t] / self.sqrt_alphas_cumprod[t], x_t
            )
            * noise
        )

    def q_posterior(
        self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """mean and variance of q(x_{t-1} | x_t, x0)."""
        mean = (
            self._reshape(self.posterior_mean_coef1[t], x_t) * x_start
            + self._reshape(self.posterior_mean_coef2[t], x_t) * x_t
        )
        variance = self._reshape(self.posterior_variance[t], x_t)
        return mean, variance

    @staticmethod
    def _reshape(coef: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """broadcast a per-batch coefficient to (b, 1, 1, 1)."""
        return coef.view(-1, *([1] * (like.dim() - 1)))

    def to(self, device):
        """move all schedule tensors to ``device`` in place."""
        for name, value in vars(self).items():
            if torch.is_tensor(value):
                setattr(self, name, value.to(device))
        return self
