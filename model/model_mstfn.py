"""Multi-Scale Temporal Fusion Network (MSTFN) for power forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import (
    CALENDAR_COLS,
    MSTFN_D_MODEL,
    MSTFN_DROPOUT,
    MSTFN_FFN,
    MSTFN_NHEAD,
    MSTFN_POWER_LAYERS,
    MSTFN_RES_HIDDEN,
    MSTFN_TREND_LAYERS,
    POWER_COLS,
    WEATHER_COLS,
)
from model_transformer import SinusoidalPositionalEncoding


class WeatherConvEncoder(nn.Module):
    """1D conv stack for slow / stepwise weather signals."""

    def __init__(self, n_weather: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_weather, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, d_model, kernel_size=7, padding=3),
            nn.GELU(),
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, weather: torch.Tensor) -> torch.Tensor:
        # weather: (B, L, C) -> (B, L, d)
        h = self.net(weather.transpose(1, 2)).transpose(1, 2)
        return self.proj(h)


class CalendarMLPEncoder(nn.Module):
    """MLP over calendar features; pools history to one vector."""

    def __init__(self, n_cal: int, d_model: int, dropout: float, pool: str = "mean") -> None:
        super().__init__()
        self.pool = pool
        self.mlp = nn.Sequential(
            nn.Linear(n_cal, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )

    def forward(self, calendar: torch.Tensor) -> torch.Tensor:
        # calendar: (B, L, C) -> (B, d)
        h = self.mlp(calendar)
        if self.pool == "last":
            return h[:, -1]
        return h.mean(dim=1)


class FeatureFusionGate(nn.Module):
    """Gated fusion of power / weather / calendar modality embeddings."""

    def __init__(self, d_model: int, weather_scale: float = 1.0) -> None:
        super().__init__()
        self.weather_scale = weather_scale
        self.wp = nn.Linear(d_model, d_model, bias=False)
        self.ww = nn.Linear(d_model, d_model, bias=False)
        self.wc = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.Sigmoid(),
        )

    def forward(
        self,
        power: torch.Tensor,
        weather: torch.Tensor,
        calendar: torch.Tensor,
    ) -> torch.Tensor:
        # power/weather: (B, L, d); calendar: (B, d)
        weather = weather * self.weather_scale
        cal = calendar.unsqueeze(1).expand_as(power)
        mixed = self.wp(power) + self.ww(weather) + self.wc(cal)
        g = self.gate(torch.cat([power, weather, cal], dim=-1))
        return g * mixed


class PowerForecastMSTFN(nn.Module):
    """Multi-branch temporal fusion: power Transformer, weather CNN, calendar MLP.

    Trend + residual deviations over a leakage-free baseline:
        short: emphasize trend/level (recent power context + stronger trend_alpha);
               weaker residual/direct so autumn ramp is not drowned by HF loss
        long:  pred = y_base + soft_clamp(alpha*trend + beta*residual)
    """

    def __init__(
        self,
        n_features: int,
        n_cov: int,
        horizon: int,
        n_power: int | None = None,
        n_calendar: int | None = None,
        n_weather: int | None = None,
        d_model: int = MSTFN_D_MODEL,
        nhead: int = MSTFN_NHEAD,
        power_layers: int = MSTFN_POWER_LAYERS,
        trend_layers: int = MSTFN_TREND_LAYERS,
        dim_feedforward: int = MSTFN_FFN,
        res_hidden: int = MSTFN_RES_HIDDEN,
        dropout: float = MSTFN_DROPOUT,
        trend_alpha: float = 1.0,
        residual_beta: float = 1.0,
        amp_ratio: float = 0.75,
        weather_scale: float = 1.0,
        clamp_mode: str = "full",
        zero_init_residual: bool = True,
        res_kernel: int = 3,
        res_direct_scale: float = 0.0,
        calendar_pool: str = "mean",
        use_recent_level: bool = False,
        # Ignore incompatible kwargs from shared factory call sites.
        **unused,
    ) -> None:
        super().__init__()
        del unused
        self.model_type = "mstfn"
        self.horizon = horizon
        self.d_model = d_model
        self.trend_alpha = float(trend_alpha)
        self.residual_beta = float(residual_beta)
        self.amp_ratio = float(amp_ratio)
        self.clamp_mode = str(clamp_mode)
        self.res_direct_scale = float(res_direct_scale)
        self.use_recent_level = bool(use_recent_level)

        self.n_power = n_power if n_power is not None else len(POWER_COLS)
        self.n_calendar = n_calendar if n_calendar is not None else len(CALENDAR_COLS)
        self.n_weather = n_weather if n_weather is not None else len(WEATHER_COLS)
        expected = self.n_power + self.n_calendar + self.n_weather
        if n_features != expected:
            raise ValueError(
                f"n_features={n_features} != power+cal+weather={expected}; "
                "FEATURE_COLS order must be POWER|CALENDAR|WEATHER"
            )
        if n_cov != self.n_calendar + self.n_weather:
            raise ValueError(
                f"n_cov={n_cov} != calendar+weather={self.n_calendar + self.n_weather}; "
                "COV_COLS order must be CALENDAR|WEATHER"
            )

        # Historical modality encoders
        self.power_proj = nn.Linear(self.n_power, d_model)
        self.power_pos = SinusoidalPositionalEncoding(d_model, max_len=2048, dropout=dropout)
        power_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.power_encoder = nn.TransformerEncoder(
            power_layer, num_layers=power_layers, enable_nested_tensor=False
        )
        self.weather_encoder = WeatherConvEncoder(self.n_weather, d_model, dropout)
        self.calendar_encoder = CalendarMLPEncoder(
            self.n_calendar, d_model, dropout, pool=calendar_pool
        )
        self.fusion = FeatureFusionGate(d_model, weather_scale=weather_scale)

        # Future covariates -> horizon queries (+ optional recent power level context)
        self.fut_cal_mlp = nn.Sequential(
            nn.Linear(self.n_calendar, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fut_weather_conv = nn.Sequential(
            nn.Conv1d(self.n_weather, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fut_weather_scale = float(weather_scale)
        self.level_proj = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        query_in = d_model * (3 if self.use_recent_level else 2) + 1
        self.query_fuse = nn.Sequential(
            nn.Linear(query_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.query_pos = SinusoidalPositionalEncoding(d_model, max_len=2048, dropout=dropout)

        # Trend branch: Transformer decoder with cross-attn over fused history memory
        trend_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.trend_decoder = nn.TransformerDecoder(trend_layer, num_layers=trend_layers)
        self.trend_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        # Residual branch attends history memory, then CNN + LSTM for HF deviations.
        self.res_q = nn.Linear(d_model, d_model)
        self.res_k = nn.Linear(d_model, d_model)
        self.res_v = nn.Linear(d_model, d_model)
        k = max(1, int(res_kernel))
        pad = k // 2
        self.res_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=k, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=k, padding=pad),
            nn.GELU(),
        )
        self.res_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=res_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.res_head = nn.Sequential(
            nn.Linear(res_hidden + d_model, res_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(res_hidden, 1),
        )
        self.res_direct = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        if zero_init_residual:
            # Long tasks: start residual near zero so baseline/trend dominate early.
            nn.init.zeros_(self.res_head[-1].weight)
            nn.init.zeros_(self.res_head[-1].bias)
            nn.init.zeros_(self.res_direct[-1].weight)
            nn.init.zeros_(self.res_direct[-1].bias)

    def _split_history(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p0 = 0
        p1 = self.n_power
        c1 = p1 + self.n_calendar
        return x[..., p0:p1], x[..., p1:c1], x[..., c1:]

    def _split_future(self, y_cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return y_cov[..., : self.n_calendar], y_cov[..., self.n_calendar :]

    def _soft_amp_clamp(self, delta: torch.Tensor, y_base: torch.Tensor) -> torch.Tensor:
        """Limit |delta| softly to amp_ratio * |y_base| to prevent collapse/explosion."""
        scale = self.amp_ratio * y_base.abs().clamp(min=1e-3)
        return scale * torch.tanh(delta / scale)

    def _maybe_clamp(self, delta: torch.Tensor, y_base: torch.Tensor) -> torch.Tensor:
        if self.clamp_mode == "none":
            return delta
        return self._soft_amp_clamp(delta, y_base)

    def _recent_level_embed(self, power_x: torch.Tensor, horizon: int) -> torch.Tensor:
        """Embed lookback end-level and short slope into a horizon-broadcast vector."""
        # power_x: (B, L, n_power); channel 0 is global_active_power (normalized).
        tgt = power_x[..., 0]
        k = min(14, tgt.size(1))
        recent = tgt[:, -k:]
        recent_mean = recent.mean(dim=1, keepdim=True)
        recent_slope = recent[:, -1:] - recent[:, :1]
        level = self.level_proj(torch.cat([recent_mean, recent_slope], dim=-1))  # (B, d)
        return level.unsqueeze(1).expand(-1, horizon, -1)

    def forward(
        self,
        x: torch.Tensor,
        y_cov: torch.Tensor,
        y_base: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, n_features) = power | calendar | weather
            y_cov: (B, H, n_cov) = calendar | weather
            y_base: (B, H, 1)
        Returns:
            (B, H, 1) = y_base + alpha*trend + beta*residual
        """
        if y_base.dim() == 2:
            y_base = y_base.unsqueeze(-1)

        power_x, cal_x, weather_x = self._split_history(x)
        fut_cal, fut_weather = self._split_future(y_cov)

        power_h = self.power_encoder(self.power_pos(self.power_proj(power_x)))
        weather_h = self.weather_encoder(weather_x)
        cal_h = self.calendar_encoder(cal_x)
        memory = self.fusion(power_h, weather_h, cal_h)  # (B, L, d)

        fut_cal_h = self.fut_cal_mlp(fut_cal)  # (B, H, d)
        fut_weather_h = self.fut_weather_conv(fut_weather.transpose(1, 2)).transpose(1, 2)
        fut_weather_h = fut_weather_h * self.fut_weather_scale
        parts = [fut_cal_h, fut_weather_h, y_base]
        if self.use_recent_level:
            parts.insert(2, self._recent_level_embed(power_x, y_base.size(1)))
        queries = self.query_pos(self.query_fuse(torch.cat(parts, dim=-1)))

        trend_h = self.trend_decoder(queries, memory)
        trend = self.trend_head(trend_h)

        # Residual pulls history power patterns via light cross-attention.
        q = self.res_q(queries)
        k = self.res_k(memory)
        v = self.res_v(memory)
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (self.d_model ** 0.5), dim=-1)
        attended = torch.bmm(attn, v)
        res_feat = queries + attended
        res_in = self.res_conv(res_feat.transpose(1, 2)).transpose(1, 2)
        res_lstm_out, _ = self.res_lstm(res_in)
        residual = self.res_head(torch.cat([res_lstm_out, res_feat], dim=-1))
        if self.res_direct_scale != 0.0:
            residual = residual + self.res_direct_scale * self.res_direct(res_feat)

        if self.clamp_mode == "trend_only":
            trend = self._soft_amp_clamp(self.trend_alpha * trend, y_base)
            delta = trend + self.residual_beta * residual
        else:
            delta = self.trend_alpha * trend + self.residual_beta * residual
            delta = self._maybe_clamp(delta, y_base)
        return y_base + delta
