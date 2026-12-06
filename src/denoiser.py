"""hybrid denoiser: stochastic depth resnet + attention pyramid, optionally class-conditional"""
from typing import Optional

import torch
import torch.nn as nn

from timemb import TimeEmbedding
from resnet import ResBlockWithAttention, Downsample, Upsample
from layernorm import LayerNorm


class HybridDenoiser(nn.Module):
    """
    hybrid denoiser: predicts (noise, log_variance, confidence).

    optionally class-conditional: pass ``num_classes > 0`` and feed labels ``y``.
    label index ``num_classes`` is reserved as the null/unconditional token so
    classifier-free guidance can be used at sampling time.
    """

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 128,
        num_layers: int = 4,
        attention_from: int = 1,
        num_heads: int = 4,
        dim_head: int = 64,
        time_emb_dim: int = 256,
        dropout: float = 0.1,
        stochastic_depth: float = 0.2,
        norm_groups: int = 32,
        num_classes: int = 0,
        use_variance_prediction: bool = True,
        use_confidence: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.attention_from = attention_from
        self.num_heads = num_heads
        self.dim_head = dim_head
        self.time_emb_dim = time_emb_dim
        self.dropout = dropout
        self.stochastic_depth = stochastic_depth
        self.norm_groups = norm_groups
        self.num_classes = num_classes
        self.use_variance_prediction = use_variance_prediction
        self.use_confidence = use_confidence

        self.time_emb = TimeEmbedding(time_emb_dim, hidden_dim=time_emb_dim)

        # class conditioning (null token = num_classes)
        if num_classes > 0:
            self.label_emb = nn.Embedding(num_classes + 1, time_emb_dim)
            nn.init.normal_(self.label_emb.weight, std=0.02)
        else:
            self.label_emb = None

        self.input_proj = nn.Conv2d(in_channels, hidden_dim, 1)
        self._build_pyramid()

        self.to_noise = nn.Conv2d(hidden_dim, in_channels, 1)
        if use_variance_prediction:
            self.to_variance = nn.Conv2d(hidden_dim, 1, 1)
        if use_confidence:
            self.to_confidence = nn.Conv2d(hidden_dim, 1, 1)

        self.norm = LayerNorm(hidden_dim)

    def _res(self, dim_in: int, dim_out: int, use_attention: bool) -> ResBlockWithAttention:
        return ResBlockWithAttention(
            dim_in,
            dim_out,
            time_emb_dim=self.time_emb_dim,
            dropout=self.dropout,
            groups=self.norm_groups,
            use_attention=use_attention,
            heads=self.num_heads,
            dim_head=self.dim_head,
        )

    def _build_pyramid(self):
        dims = [self.hidden_dim * (2 ** i) for i in range(self.num_layers)]
        self.dims = dims

        self.encoder_blocks = nn.ModuleList()
        self.encoder_downs = nn.ModuleList()
        for i in range(self.num_layers):
            self.encoder_blocks.append(
                nn.ModuleList(
                    [
                        self._res(dims[i], dims[i], use_attention=(i >= self.attention_from)),
                        self._res(dims[i], dims[i], use_attention=(i >= self.attention_from)),
                    ]
                )
            )
            if i < self.num_layers - 1:
                self.encoder_downs.append(Downsample(dims[i], dims[i + 1]))

        self.mid_block = self._res(dims[-1], dims[-1], use_attention=True)

        self.decoder_blocks = nn.ModuleList()
        self.decoder_ups = nn.ModuleList()
        for i in range(self.num_layers - 1):
            self.decoder_blocks.append(
                nn.ModuleList(
                    [
                        self._res(dims[i] * 2, dims[i], use_attention=(i >= self.attention_from)),
                        self._res(dims[i], dims[i], use_attention=(i >= self.attention_from)),
                    ]
                )
            )
            self.decoder_ups.append(Upsample(dims[i + 1], dims[i]))

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> dict:
        t_emb = self.time_emb(t)
        if self.label_emb is not None and y is not None:
            t_emb = t_emb + self.label_emb(y)

        skips = []
        x = self.input_proj(x)
        for i in range(self.num_layers):
            x = self.encoder_blocks[i][0](x, t_emb)
            x = self.encoder_blocks[i][1](x, t_emb)
            skips.append(x)
            if i < self.num_layers - 1:
                x = self.encoder_downs[i](x)

        x = self.mid_block(x, t_emb)

        decoded_features = []
        for i in reversed(range(self.num_layers - 1)):
            x = self.decoder_ups[i](x)
            x = torch.cat([x, skips[i]], dim=1)
            x = self.decoder_blocks[i][0](x, t_emb)
            x = self.decoder_blocks[i][1](x, t_emb)
            decoded_features.append(x)

        x = self.norm(x)

        out = {"noise": self.to_noise(x)}
        if self.use_variance_prediction:
            out["variance"] = self.to_variance(x)
        if self.use_confidence:
            out["confidence"] = self.to_confidence(x)
        if return_features:
            out["features"] = decoded_features
        return out
