"""Encoder-Decoder time-series Transformer with residual forecasting."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from config import (
    CALENDAR_COLS,
    TF_D_MODEL,
    TF_DEC_LAYERS,
    TF_DROPOUT,
    TF_ENC_LAYERS,
    TF_FFN,
    TF_NHEAD,
    TF_STEP_DIM,
    WEATHER_COLS,
)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (batch_first)."""

    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class PowerForecastTransformer(nn.Module):
    """Transformer encoder-decoder residual forecaster over seasonal baseline.

    Design notes (short vs long):
    - Parallel (non-AR) decoder: future calendar/weather/baseline are known.
    - Calendar and weather are encoded separately, then fused with y_base.
    - Local Conv refine captures short-range patterns; long uses stronger smoothing
      and amp clamp, and does not chase high-frequency spikes.
    """

    def __init__(
        self,
        n_features: int,
        n_cov: int,
        horizon: int,
        n_calendar: int | None = None,
        n_weather: int | None = None,
        d_model: int = TF_D_MODEL,
        nhead: int = TF_NHEAD,
        num_encoder_layers: int = TF_ENC_LAYERS,
        num_decoder_layers: int = TF_DEC_LAYERS,
        dim_feedforward: int = TF_FFN,
        dropout: float = TF_DROPOUT,
        step_dim: int = TF_STEP_DIM,
        residual_scale: float = 1.0,
        amp_ratio: float = 0.75,
        local_kernel: int = 3,
        local_scale: float = 1.0,
        weather_scale: float = 1.0,
        clamp_mode: str = "full",
        # Accept unused LSTM-compatible kwargs so factories can share call sites.
        hidden_size: int | None = None,
        num_layers: int | None = None,
        bidirectional: bool | None = None,
        attn_dim: int | None = None,
        **unused,
    ) -> None:
        super().__init__()
        del hidden_size, num_layers, bidirectional, attn_dim, unused
        self.model_type = "transformer"
        self.horizon = horizon
        self.d_model = d_model
        self.n_cov = n_cov
        self.n_calendar = n_calendar if n_calendar is not None else len(CALENDAR_COLS)
        self.n_weather = n_weather if n_weather is not None else len(WEATHER_COLS)
        if n_cov != self.n_calendar + self.n_weather:
            raise ValueError(
                f"n_cov={n_cov} != calendar+weather={self.n_calendar + self.n_weather}; "
                "COV_COLS order must be CALENDAR|WEATHER"
            )
        self.residual_scale = float(residual_scale)
        self.amp_ratio = float(amp_ratio)
        self.clamp_mode = str(clamp_mode)
        self.local_scale = float(local_scale)
        self.weather_scale = float(weather_scale)

        self.enc_proj = nn.Linear(n_features, d_model)
        self.step_embed = nn.Embedding(horizon, step_dim)
        self.enc_pos = SinusoidalPositionalEncoding(d_model, max_len=2048, dropout=dropout)
        self.dec_pos = SinusoidalPositionalEncoding(d_model, max_len=2048, dropout=dropout)

        # Separate future covariate branches (avoid flattening calendar+weather).
        self.fut_cal = nn.Sequential(
            nn.Linear(self.n_calendar, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.fut_weather = nn.Sequential(
            nn.Linear(self.n_weather, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model),
        )
        self.query_fuse = nn.Sequential(
            nn.Linear(d_model * 2 + 1 + step_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_encoder_layers,
            enable_nested_tensor=False,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)

        # Local pattern branch (multi-kernel residual).
        k = max(1, int(local_kernel))
        pad = k // 2
        self.local_refine = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=k, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=k, padding=pad),
            nn.GELU(),
        )
        # Pointwise path preserves day-level detail that k>1 would smear.
        self.local_pointwise = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )
        self.residual_head = nn.Sequential(
            nn.Linear(d_model + self.n_calendar + 1, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def _soft_amp_clamp(self, residual: torch.Tensor, y_base: torch.Tensor) -> torch.Tensor:
        scale = self.amp_ratio * y_base.abs().clamp(min=1e-3)
        return scale * torch.tanh(residual / scale)

    def _maybe_clamp(self, residual: torch.Tensor, y_base: torch.Tensor) -> torch.Tensor:
        if self.clamp_mode == "none":
            return residual
        return self._soft_amp_clamp(residual, y_base)

    def _split_cov(self, y_cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return y_cov[..., : self.n_calendar], y_cov[..., self.n_calendar :]

    def forward(
        self,
        x: torch.Tensor,
        y_cov: torch.Tensor,
        y_base: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, lookback, n_features)
            y_cov: (B, horizon, n_cov) = calendar | weather
            y_base: (B, horizon, 1)
        Returns:
            (B, horizon, 1) = baseline + residual
        """
        if y_base.dim() == 2:
            y_base = y_base.unsqueeze(-1)

        bsz, horizon, _ = y_cov.shape
        fut_cal, fut_weather = self._split_cov(y_cov)
        memory = self.encoder(self.enc_pos(self.enc_proj(x)))

        step_ids = torch.arange(horizon, device=x.device).unsqueeze(0).expand(bsz, -1)
        step_emb = self.step_embed(step_ids)
        cal_h = self.fut_cal(fut_cal)
        weather_h = self.fut_weather(fut_weather) * self.weather_scale
        queries = self.query_fuse(torch.cat([cal_h, weather_h, y_base, step_emb], dim=-1))
        # Parallel decoder: future covariates/baseline are known (no AR error accumulation).
        dec_out = self.decoder(self.dec_pos(queries), memory)

        local = self.local_refine(dec_out.transpose(1, 2))
        point = self.local_pointwise(dec_out.transpose(1, 2))
        dec_out = dec_out + self.local_scale * (local + point).transpose(1, 2)

        # Residual head leans on calendar (weekly) + baseline, not raw weather dump.
        residual = self.residual_head(torch.cat([dec_out, fut_cal, y_base], dim=-1))
        residual = self._maybe_clamp(self.residual_scale * residual, y_base)
        return y_base + residual
