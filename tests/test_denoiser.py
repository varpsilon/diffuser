"""test denoiser model"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from denoiser import HybridDenoiser


@pytest.mark.parametrize("hidden_dim", [64, 128])
@pytest.mark.parametrize("num_layers", [2, 3])
def test_denoiser_forward(hidden_dim, num_layers):
    model = HybridDenoiser(
        in_channels=3,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=4,
        time_emb_dim=128,
        use_variance_prediction=True,
        use_confidence=True,
    )

    x = torch.randn(2, 3, 32, 32)
    t = torch.tensor([50] * 2)

    out = model(x, t)

    assert "noise" in out
    assert out["noise"].shape == x.shape
    assert "variance" in out
    assert out["variance"].shape == (2, 1, 32, 32)
    assert "confidence" in out
    assert out["confidence"].shape == (2, 1, 32, 32)


def test_denoiser_different_timesteps():
    model = HybridDenoiser(
        in_channels=3,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        time_emb_dim=128,
    )

    x = torch.randn(2, 3, 32, 32)
    out1 = model(x, torch.tensor([0] * 2))
    out2 = model(x, torch.tensor([100] * 2))

    assert not torch.allclose(out1["noise"], out2["noise"])


def test_denoiser_no_aux_heads():
    model = HybridDenoiser(
        hidden_dim=32,
        num_layers=2,
        time_emb_dim=64,
        use_variance_prediction=False,
        use_confidence=False,
    )
    out = model(torch.randn(1, 3, 16, 16), torch.tensor([5]))
    assert set(out.keys()) == {"noise"}


def test_denoiser_class_conditional():
    model = HybridDenoiser(
        hidden_dim=32,
        num_layers=2,
        time_emb_dim=64,
        num_classes=10,
    )
    x = torch.randn(4, 3, 16, 16)
    t = torch.randint(0, 100, (4,))
    y = torch.tensor([0, 3, 9, 10])  # 10 is the null token
    out = model(x, t, y=y)
    assert out["noise"].shape == x.shape
    # null token must also work (used for classifier-free guidance)
    out_null = model(x, t, y=torch.full((4,), 10))
    assert out_null["noise"].shape == x.shape
