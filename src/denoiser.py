"""hybrid denoiser: stochastic depth resnet + attention pyramid"""
import torch
import torch.nn as nn

from timemb import TimeEmbedding
from resnet import ResBlockWithAttention, Downsample, Upsample
from layernorm import LayerNorm


class HybridDenoiser(nn.Module):
    """
    hybrid denoiser: learns both noise prediction and variance.

    key insight: instead of predicting x0 or epsilon directly,
    we predict (noise, log_variance, confidence) tuple.
    this enables better stochastic sampling.
    """

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dim_head: int = 64,
        time_emb_dim: int = 256,
        dropout: float = 0.1,
        stochastic_depth: float = 0.2,
        use_variance_prediction: bool = True,
        use_confidence: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dim_head = dim_head
        self.time_emb_dim = time_emb_dim
        self.dropout = dropout
        self.stochastic_depth = stochastic_depth
        self.use_variance_prediction = use_variance_prediction
        self.use_confidence = use_confidence

        # time embedding projects straight into the model width
        self.time_emb = TimeEmbedding(time_emb_dim, hidden_dim=time_emb_dim)

        # input projection
        self.input_proj = nn.Conv2d(in_channels, hidden_dim, 1)

        # build encoder-decoder pyramid
        self._build_pyramid()

        # output heads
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
            use_attention=use_attention,
            heads=self.num_heads,
            dim_head=self.dim_head,
        )

    def _build_pyramid(self):
        """build a symmetric u-net encoder/decoder with skip connections."""
        dims = [self.hidden_dim * (2 ** i) for i in range(self.num_layers)]
        self.dims = dims

        # encoder
        self.encoder_blocks = nn.ModuleList()
        self.encoder_downs = nn.ModuleList()
        for i in range(self.num_layers):
            self.encoder_blocks.append(
                nn.ModuleList(
                    [
                        self._res(dims[i], dims[i], use_attention=(i > 0)),
                        self._res(dims[i], dims[i], use_attention=(i > 0)),
                    ]
                )
            )
            if i < self.num_layers - 1:
                self.encoder_downs.append(Downsample(dims[i], dims[i + 1]))

        # bottleneck
        self.mid_block = self._res(dims[-1], dims[-1], use_attention=True)

        # decoder (index i maps dims[i+1] -> dims[i])
        self.decoder_blocks = nn.ModuleList()
        self.decoder_ups = nn.ModuleList()
        for i in range(self.num_layers - 1):
            self.decoder_blocks.append(
                nn.ModuleList(
                    [
                        self._res(dims[i] * 2, dims[i], use_attention=(i > 0)),
                        self._res(dims[i], dims[i], use_attention=(i > 0)),
                    ]
                )
            )
            self.decoder_ups.append(Upsample(dims[i + 1], dims[i]))

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor = None,
        return_features: bool = False,
    ) -> dict:
        """
        forward pass.

        returns dict with:
        - noise: predicted noise epsilon
        - variance: predicted log variance (if enabled)
        - confidence: prediction confidence (if enabled)
        - features: intermediate features (if requested)
        """
        # time embedding
        t_emb = self.time_emb(t)

        # encode
        skips = []
        x = self.input_proj(x)
        for i in range(self.num_layers):
            x = self.encoder_blocks[i][0](x, t_emb)
            x = self.encoder_blocks[i][1](x, t_emb)
            skips.append(x)
            if i < self.num_layers - 1:
                x = self.encoder_downs[i](x)

        # bottleneck
        x = self.mid_block(x, t_emb)

        # decode
        decoded_features = []
        for i in reversed(range(self.num_layers - 1)):
            x = self.decoder_ups[i](x)
            x = torch.cat([x, skips[i]], dim=1)
            x = self.decoder_blocks[i][0](x, t_emb)
            x = self.decoder_blocks[i][1](x, t_emb)
            decoded_features.append(x)

        # final processing
        x = self.norm(x)

        # output heads
        out = {"noise": self.to_noise(x)}

        if self.use_variance_prediction:
            out["variance"] = self.to_variance(x)

        if self.use_confidence:
            out["confidence"] = self.to_confidence(x)

        if return_features:
            out["features"] = decoded_features

        return out
