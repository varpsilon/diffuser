"""multihead attention with relative positional encoding"""
from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange


class RelativePositionBias(nn.Module):
    """relative position bias table for attention."""

    def __init__(self, num_heads: int, max_distance: int = 512):
        super().__init__()
        self.num_heads = num_heads
        self.max_distance = max_distance

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(2 * max_distance - 1, num_heads)
        )
        nn.init.normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, sequence_length: int) -> torch.Tensor:
        """return bias of shape (heads, seq, seq) for a flat sequence."""
        idx = torch.arange(sequence_length, device=self.relative_position_bias_table.device)
        idx = idx[:, None] - idx[None, :]
        idx = torch.clamp(idx, -self.max_distance + 1, self.max_distance - 1)
        idx = idx + self.max_distance - 1

        bias = self.relative_position_bias_table[idx]  # (seq, seq, heads)
        return bias.permute(2, 0, 1)


class MultiHeadAttention(nn.Module):
    """multihead self-attention with relative position bias."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.1,
        use_relative_pos: bool = True,
    ):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = dim_head * heads
        self.use_relative_pos = use_relative_pos
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, self.inner_dim * 3, bias=False)
        self.to_out = nn.Linear(self.inner_dim, dim)
        self.dropout = nn.Dropout(dropout)

        if use_relative_pos:
            self.rel_pos_bias = RelativePositionBias(heads)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x: (b, n, c) or (b, c, h, w)
        is_image = x.dim() == 4
        if is_image:
            b, c, h, w = x.shape
            x = rearrange(x, "b c h w -> b (h w) c")

        b, n, _ = x.shape

        qkv = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)

        attn = torch.einsum("b h n d, b h m d -> b h n m", q, k) * self.scale

        if self.use_relative_pos:
            rel_bias = self.rel_pos_bias(n).unsqueeze(0)  # (1, heads, n, n)
            attn = attn + rel_bias

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("b h n m, b h m d -> b h n d", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.to_out(out)

        if is_image:
            out = rearrange(out, "b (h w) c -> b c h w", h=h, w=w)

        return out
