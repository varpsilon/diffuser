"""test noise schedule"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from schedule import NoiseScheduler, cosine_schedule, linear_schedule


def test_linear_schedule():
    betas, alphas_cumprod = linear_schedule(100)
    assert len(betas) == 100
    assert len(alphas_cumprod) == 100
    assert betas[0] < betas[-1]
    assert torch.all(alphas_cumprod >= 0)
    assert torch.all(alphas_cumprod <= 1)


def test_cosine_schedule():
    betas, alphas_cumprod = cosine_schedule(100)
    assert len(betas) == 100
    assert len(alphas_cumprod) == 100
    assert torch.all(betas >= 0) and torch.all(betas <= 1)
    # cosine schedule stays monotonic in alphas_cumprod
    assert torch.all(alphas_cumprod[1:] <= alphas_cumprod[:-1])


def test_noise_scheduler_q_sample():
    scheduler = NoiseScheduler(100)
    x0 = torch.randn(4, 3, 32, 32)
    t = torch.tensor([50] * 4)
    xt = scheduler.q_sample(x0, t)
    assert xt.shape == x0.shape
    assert not torch.allclose(xt, x0)


def test_noise_scheduler_q_posterior():
    scheduler = NoiseScheduler(100)
    x0 = torch.randn(2, 3, 16, 16)
    xt = torch.randn(2, 3, 16, 16)
    t = torch.tensor([50] * 2)
    mean, var = scheduler.q_posterior(x0, xt, t)
    assert mean.shape == x0.shape
    assert var.shape[0] == 2
    assert torch.all(var >= 0)


def test_predict_start_roundtrip():
    scheduler = NoiseScheduler(100)
    x0 = torch.randn(2, 3, 8, 8)
    t = torch.tensor([10] * 2)
    noise = torch.randn_like(x0)
    xt = scheduler.q_sample(x0, t, noise)
    x0_hat = scheduler.predict_start_from_noise(xt, t, noise)
    assert torch.allclose(x0, x0_hat, atol=1e-4)


@pytest.mark.parametrize("noise_type", ["linear", "cosine"])
def test_scheduler_to_device(noise_type):
    scheduler = NoiseScheduler(50, noise_type=noise_type).to("cpu")
    assert scheduler.alphas_cumprod.device.type == "cpu"
