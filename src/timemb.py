"""sinusoidal time embeddings with learned scaling"""
import math

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    """classic sinusoidal positional embedding.

    dim must be even; returns a (b, dim) tensor of [sin | cos].
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (b,)
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class LearnedSinusoidalPosEmb(nn.Module):
    """sinusoidal embedding with a learned per-frequency scale."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.weights = nn.Parameter(torch.randn(dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (b,)
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb * self.weights


class TimeEmbedding(nn.Module):
    """maps a scalar timestep to a vector of dimension ``dim``.

    the output dimension always equals ``dim`` so it can be injected
    directly into residual blocks.
    """

    def __init__(self, dim: int, hidden_dim: int = None):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.dim = dim

        self.sinemb = SinusoidalPosEmb(dim)
        self.proj1 = nn.Linear(dim, hidden_dim)
        self.proj2 = nn.Linear(hidden_dim, hidden_dim)
        self.to_dim = nn.Linear(hidden_dim, dim)
        self.act = nn.SiLU()

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (b,) -> (b, dim)
        emb = self.sinemb(t)
        emb = self.act(self.proj1(emb))
        emb = self.act(self.proj2(emb))
        return self.to_dim(emb)
