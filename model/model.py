"""Encoder-Decoder LSTM with attention and residual forecasting."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from config import (
    MODEL_ATTN_DIM,
    MODEL_BIDIRECTIONAL,
    MODEL_DROPOUT,
    MODEL_HIDDEN,
    MODEL_LAYERS,
    MODEL_TYPES,
)


class PowerForecastLSTM(nn.Module):
    """BiLSTM encoder + LSTM decoder; predict residual over seasonal baseline."""

    def __init__(
        self,
        n_features: int,
        n_cov: int,
        horizon: int,
        hidden_size: int = MODEL_HIDDEN,
        num_layers: int = MODEL_LAYERS,
        dropout: float = MODEL_DROPOUT,
        bidirectional: bool = MODEL_BIDIRECTIONAL,
        attn_dim: int = MODEL_ATTN_DIM,
    ) -> None:
        super().__init__()
        self.model_type = "lstm"
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.n_cov = n_cov
        self.n_directions = 2 if bidirectional else 1

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        enc_dim = hidden_size * self.n_directions

        self.query_proj = nn.Linear(n_cov, attn_dim)
        self.key_proj = nn.Linear(enc_dim, attn_dim)
        self.value_proj = nn.Linear(enc_dim, enc_dim)
        self.horizon_embed = nn.Embedding(horizon, 32)
        self.global_attn = nn.Linear(enc_dim, 1)

        # Map bidirectional encoder states into unidirectional decoder states.
        self.h_proj = nn.Linear(enc_dim, hidden_size)
        self.c_proj = nn.Linear(enc_dim, hidden_size)

        # Decoder consumes attention context + covariates + horizon emb + baseline.
        dec_in = enc_dim + enc_dim + n_cov + 32 + 1
        self.decoder = nn.LSTM(
            input_size=dec_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.residual_head = nn.Sequential(
            nn.Linear(hidden_size + n_cov + 1, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def _init_decoder_state(
        self, h_n: torch.Tensor, c_n: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # h_n/c_n: (num_layers * n_directions, B, H)
        bsz = h_n.size(1)
        h = h_n.view(self.num_layers, self.n_directions, bsz, self.hidden_size)
        c = c_n.view(self.num_layers, self.n_directions, bsz, self.hidden_size)
        if self.bidirectional:
            h = torch.cat([h[:, 0], h[:, 1]], dim=-1)  # (L, B, 2H)
            c = torch.cat([c[:, 0], c[:, 1]], dim=-1)
        else:
            h = h[:, 0]
            c = c[:, 0]
        return self.h_proj(h), self.c_proj(c)

    def forward(
        self,
        x: torch.Tensor,
        y_cov: torch.Tensor,
        y_base: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, lookback, n_features)
            y_cov: (B, horizon, n_cov) future known covariates
            y_base: (B, horizon, 1) leakage-free seasonal baseline
        Returns:
            (B, horizon, 1) = baseline + residual
        """
        enc_out, (h_n, c_n) = self.encoder(x)  # (B, L, enc_dim)

        # Global context over history
        g_scores = self.global_attn(enc_out).squeeze(-1)
        g_weights = torch.softmax(g_scores, dim=1)
        context = torch.bmm(g_weights.unsqueeze(1), enc_out).squeeze(1)  # (B, enc_dim)

        # Step-wise attention: query from future covariates
        query = self.query_proj(y_cov)  # (B, H, attn_dim)
        keys = self.key_proj(enc_out)  # (B, L, attn_dim)
        values = self.value_proj(enc_out)  # (B, L, enc_dim)

        scale = math.sqrt(query.size(-1))
        scores = torch.bmm(query, keys.transpose(1, 2)) / scale  # (B, H, L)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.bmm(weights, values)  # (B, H, enc_dim)

        bsz, horizon, _ = y_cov.shape
        ctx = context.unsqueeze(1).expand(-1, horizon, -1)
        h_ids = torch.arange(horizon, device=x.device).unsqueeze(0).expand(bsz, -1)
        h_emb = self.horizon_embed(h_ids)

        if y_base.dim() == 2:
            y_base = y_base.unsqueeze(-1)

        dec_in = torch.cat([ctx, attended, y_cov, h_emb, y_base], dim=-1)
        h0, c0 = self._init_decoder_state(h_n, c_n)
        dec_out, _ = self.decoder(dec_in, (h0, c0))  # (B, H, hidden)

        residual = self.residual_head(torch.cat([dec_out, y_cov, y_base], dim=-1))
        return y_base + residual


# Backward-compatible alias for older scripts/checkpoints code paths.
PowerForecastModel = PowerForecastLSTM


def build_model(model_type: str, **kwargs: Any) -> nn.Module:
    """Factory for forecast models: lstm | transformer | mstfn."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unknown model_type={model_type}; expected one of {MODEL_TYPES}")
    if model_type == "lstm":
        return PowerForecastLSTM(**kwargs)
    if model_type == "transformer":
        from model_transformer import PowerForecastTransformer

        return PowerForecastTransformer(**kwargs)
    from model_mstfn import PowerForecastMSTFN

    return PowerForecastMSTFN(**kwargs)
