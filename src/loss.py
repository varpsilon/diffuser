"""loss functions for diffusion training"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def normal_kl(mean0: torch.Tensor, std0: torch.Tensor, mean1: torch.Tensor, std1: torch.Tensor) -> torch.Tensor:
    """kl divergence between two diagonal normals."""
    kl = torch.log(std1 / std0) + (std0 ** 2 + (mean0 - mean1) ** 2) / (2 * std1 ** 2) - 0.5
    return kl.sum(dim=[1, 2, 3]).mean()


def _broadcast(coef: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return coef.view(-1, *([1] * (like.dim() - 1)))


class DiffusionLoss(nn.Module):
    """hybrid loss: noise mse + variance + confidence supervision."""

    def __init__(
        self,
        confidence_weight: float = 0.1,
        variance_weight: float = 0.1,
        timesteps: int = 1000,
    ):
        super().__init__()
        self.confidence_weight = confidence_weight
        self.variance_weight = variance_weight
        self.timesteps = timesteps

    def forward(
        self,
        pred_dict: Dict[str, torch.Tensor],
        noise: torch.Tensor,
        x0: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        noise_scheduler,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        compute training loss.

        args:
            pred_dict: model output with 'noise' (+ optional 'variance', 'confidence')
            noise: the noise that was actually added to x0
            x0: clean images
            x_t: noised images fed to the model
            t: timesteps
            noise_scheduler: NoiseScheduler providing the posterior target
        """
        pred_noise = pred_dict["noise"]
        mse = F.mse_loss(pred_noise, noise)

        total = mse
        metrics = {"mse": mse.item()}

        # variance supervision: match log posterior variance of q(x_{t-1}|x_t,x0)
        if "variance" in pred_dict and self.variance_weight > 0:
            target = _broadcast(
                noise_scheduler.posterior_log_variance_clipped[t], pred_dict["variance"]
            )
            var_loss = F.mse_loss(pred_dict["variance"], target.expand_as(pred_dict["variance"]))
            total = total + self.variance_weight * var_loss
            metrics["variance"] = var_loss.item()

        # confidence supervision: predict exp(-per-sample residual variance)
        if "confidence" in pred_dict and self.confidence_weight > 0:
            per_elem_err = ((pred_noise - noise) ** 2).mean(dim=1, keepdim=True)
            target = torch.exp(-per_elem_err.detach())
            conf_loss = F.mse_loss(pred_dict["confidence"], target.expand_as(pred_dict["confidence"]))
            total = total + self.confidence_weight * conf_loss
            metrics["confidence"] = conf_loss.item()

        metrics["total"] = total.item()
        return total, metrics


def vae_loss(
    pred_noise: torch.Tensor,
    noise: torch.Tensor,
    pred_variance: Optional[torch.Tensor] = None,
    pred_confidence: Optional[torch.Tensor] = None,
    confidence_weight: float = 0.1,
    variance_weight: float = 0.1,
) -> torch.Tensor:
    """simple noise-prediction loss (used as a standalone helper)."""
    loss = F.mse_loss(pred_noise, noise)

    if pred_variance is not None:
        loss = loss + variance_weight * pred_variance.pow(2).mean()

    if pred_confidence is not None:
        err = ((pred_noise - noise) ** 2).mean(dim=1, keepdim=True)
        target = torch.exp(-err.detach())
        loss = loss + confidence_weight * F.mse_loss(pred_confidence, target)

    return loss
