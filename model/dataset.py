"""Dataset with train/val/test splits, X imputation, Y masking, and future covariates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import (
    COV_COLS,
    FEATURE_COLS,
    H_LONG,
    H_SHORT,
    LOOKBACK,
    TARGET_COL,
    VAL_WINDOW,
)
from features import build_feature_table, get_split_boundaries


def is_train_anchor(anchor: int, horizon: int, test_start: int, min_anchor: int = LOOKBACK) -> bool:
    return min_anchor <= anchor and anchor + horizon - 1 < test_start


def get_valid_anchors(
    horizon: int,
    test_start: int,
    min_anchor: int = LOOKBACK,
    step: int = 1,
) -> list[int]:
    max_anchor = test_start - horizon
    return list(range(min_anchor, max_anchor + 1, step))


def split_train_val_anchors(
    horizon: int,
    test_start: int,
    val_window: int = VAL_WINDOW,
    min_anchor: int = LOOKBACK,
    step: int = 1,
) -> tuple[list[int], list[int]]:
    all_anchors = get_valid_anchors(horizon, test_start, min_anchor, step)
    if not all_anchors:
        return [], []

    val_start = all_anchors[-1] - val_window + 1
    train_anchors = [a for a in all_anchors if a < val_start]
    val_anchors = [a for a in all_anchors if a >= val_start]
    return train_anchors, val_anchors


def get_test_anchor(n_days: int, horizon: int) -> int:
    return n_days - horizon


def is_day_missing(df: pd.DataFrame, idx: int) -> bool:
    status = df.at[idx, "day_status"]
    target = df.at[idx, TARGET_COL]
    return str(status) == "missing" or bool(pd.isna(target))


def build_missing_mask(df: pd.DataFrame) -> np.ndarray:
    return np.array([is_day_missing(df, i) for i in range(len(df))], dtype=bool)


def preimpute_feature_matrix(
    feature_matrix: np.ndarray,
    missing_mask: np.ndarray,
) -> np.ndarray:
    """Vectorized weekly fill once for the full series (CPU-friendly)."""
    out = feature_matrix.astype(np.float64, copy=True)
    n = len(out)
    miss_idx = np.where(missing_mask)[0]
    for d in miss_idx:
        vals = []
        if d - 7 >= 0 and not missing_mask[d - 7]:
            vals.append(out[d - 7])
        if d + 7 < n and not missing_mask[d + 7]:
            vals.append(out[d + 7])
        if vals:
            out[d] = np.nanmean(np.stack(vals, axis=0), axis=0)

    col_means = np.nanmean(out, axis=0)
    nan_rows, nan_cols = np.where(np.isnan(out))
    out[nan_rows, nan_cols] = col_means[nan_cols]
    return out


def build_y_mask(df: pd.DataFrame, anchor: int, horizon: int) -> np.ndarray:
    mask = np.ones(horizon, dtype=np.float32)
    for offset in range(horizon):
        idx = anchor + offset
        if is_day_missing(df, idx):
            mask[offset] = 0.0
    return mask


def build_y_mask_matrix(missing_mask: np.ndarray, anchors: list[int], horizon: int) -> np.ndarray:
    """(n_anchors, horizon) mask matrix."""
    out = np.ones((len(anchors), horizon), dtype=np.float32)
    for i, anchor in enumerate(anchors):
        for offset in range(horizon):
            if missing_mask[anchor + offset]:
                out[i, offset] = 0.0
    return out


def build_seasonal_baseline(
    target: np.ndarray,
    dates: np.ndarray,
    day_of_week: np.ndarray,
    missing_mask: np.ndarray,
    anchor: int,
    horizon: int,
    lookback: int = LOOKBACK,
) -> np.ndarray:
    """Leakage-free seasonal baseline from history before the forecast anchor.

    Blends nearby values from the same date in previous years, same-weekday
    lookback values, and the recent mean. This preserves seasonal level without
    letting future target values leak into the baseline.
    """
    hist_start = anchor - lookback
    hist_target = target[hist_start:anchor]
    hist_dow = day_of_week[hist_start:anchor]
    hist_miss = missing_mask[hist_start:anchor]
    valid_hist = hist_target[~hist_miss]
    recent_mean = float(np.nanmean(valid_hist)) if valid_hist.size else 0.0

    def same_weekday_mean(future_idx: int) -> float:
        dow = int(day_of_week[future_idx])
        same = (~hist_miss) & (hist_dow == dow)
        if np.any(same):
            return float(np.nanmean(hist_target[same]))
        return recent_mean

    def yearly_analog_mean(future_idx: int, window: int = 3) -> float | None:
        vals: list[float] = []
        future_date = dates[future_idx]
        for lag_days in (365, 730):
            center = future_date - np.timedelta64(lag_days, "D")
            lo_date = center - np.timedelta64(window, "D")
            hi_date = center + np.timedelta64(window, "D")
            lo = int(np.searchsorted(dates, lo_date, side="left"))
            hi = int(np.searchsorted(dates, hi_date, side="right"))
            for idx in range(lo, min(hi, anchor)):
                if not missing_mask[idx] and not np.isnan(target[idx]):
                    vals.append(float(target[idx]))
        if vals:
            return float(np.mean(vals))
        return None

    baseline = np.empty(horizon, dtype=np.float32)
    end_vals = hist_target[~hist_miss][-7:] if (~hist_miss).any() else valid_hist
    end_mean = float(np.nanmean(end_vals)) if getattr(end_vals, "size", 0) else recent_mean
    for offset in range(horizon):
        future_idx = anchor + offset
        weekday = same_weekday_mean(future_idx)
        analog = yearly_analog_mean(future_idx)
        # Short: stronger yearly analog + recent-end level so autumn ramp is not too flat/low.
        # Long: keep analog-dominant seasonal shape.
        if analog is not None:
            if horizon >= H_LONG:
                baseline[offset] = 0.70 * analog + 0.20 * weekday + 0.10 * recent_mean
            else:
                baseline[offset] = (
                    0.55 * analog + 0.20 * weekday + 0.15 * recent_mean + 0.10 * end_mean
                )
        else:
            if horizon >= H_LONG:
                baseline[offset] = 0.75 * weekday + 0.25 * recent_mean
            else:
                baseline[offset] = 0.55 * weekday + 0.25 * recent_mean + 0.20 * end_mean
    return baseline


@dataclass
class NormalizationStats:
    feature_mean: np.ndarray
    feature_std: np.ndarray
    cov_mean: np.ndarray
    cov_std: np.ndarray
    target_mean: float
    target_std: float

    def normalize_x(self, x: np.ndarray) -> np.ndarray:
        return (x - self.feature_mean) / self.feature_std

    def normalize_cov(self, cov: np.ndarray) -> np.ndarray:
        return (cov - self.cov_mean) / self.cov_std

    def normalize_y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.target_mean) / self.target_std

    def denormalize_y(self, y: np.ndarray) -> np.ndarray:
        return y * self.target_std + self.target_mean


def compute_normalization_stats(
    imputed_features: np.ndarray,
    cov_matrix: np.ndarray,
    target: np.ndarray,
    missing_mask: np.ndarray,
    train_anchors: list[int],
    horizon: int,
    lookback: int = LOOKBACK,
) -> NormalizationStats:
    """Fast stats using pre-imputed features (no per-anchor imputation)."""
    x_lo = train_anchors[0] - lookback
    x_hi = train_anchors[-1]  # last X ends at last train anchor
    all_x = imputed_features[x_lo:x_hi]
    feature_mean = np.nanmean(all_x, axis=0)
    feature_std = np.nanstd(all_x, axis=0)
    feature_std[feature_std < 1e-8] = 1.0

    cov_chunks = [cov_matrix[a : a + horizon] for a in train_anchors]
    all_cov = np.concatenate(cov_chunks, axis=0)
    cov_mean = np.nanmean(all_cov, axis=0)
    cov_std = np.nanstd(all_cov, axis=0)
    cov_std[np.isnan(cov_std) | (cov_std < 1e-8)] = 1.0
    cov_mean = np.nan_to_num(cov_mean, nan=0.0)

    y_mask = build_y_mask_matrix(missing_mask, train_anchors, horizon)
    target_values: list[float] = []
    for i, anchor in enumerate(train_anchors):
        y = target[anchor : anchor + horizon]
        m = y_mask[i] > 0
        target_values.extend(y[m].tolist())

    target_arr = np.asarray(target_values, dtype=np.float64)
    target_mean = float(np.nanmean(target_arr))
    target_std = float(np.nanstd(target_arr))
    if target_std < 1e-8:
        target_std = 1.0

    return NormalizationStats(
        feature_mean, feature_std, cov_mean, cov_std, target_mean, target_std
    )


class PowerForecastDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        anchors: list[int],
        horizon: int,
        lookback: int = LOOKBACK,
        stats: NormalizationStats | None = None,
        feature_matrix: np.ndarray | None = None,
        cov_matrix: np.ndarray | None = None,
        missing_mask: np.ndarray | None = None,
    ) -> None:
        self.df = df
        self.anchors = anchors
        self.horizon = horizon
        self.lookback = lookback
        self.stats = stats

        if feature_matrix is None:
            raw = df[FEATURE_COLS].to_numpy(dtype=np.float64)
            miss = build_missing_mask(df) if missing_mask is None else missing_mask
            feature_matrix = preimpute_feature_matrix(raw, miss)
        if cov_matrix is None:
            cov_matrix = df[COV_COLS].to_numpy(dtype=np.float32)
        if missing_mask is None:
            missing_mask = build_missing_mask(df)

        self._feature_matrix = feature_matrix.astype(np.float32, copy=False)
        self._cov_matrix = cov_matrix.astype(np.float32, copy=False)
        self._target = df[TARGET_COL].to_numpy(dtype=np.float32)
        self._dates = df["date"].to_numpy(dtype="datetime64[D]")
        self._day_of_week = df["day_of_week"].to_numpy(dtype=np.int64)
        self._missing_mask = missing_mask

        # Precompute masks for all anchors
        self._y_masks = build_y_mask_matrix(missing_mask, anchors, horizon)

    def __len__(self) -> int:
        return len(self.anchors)

    def _extract_sample(
        self, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        anchor = self.anchors[idx]
        x_start = anchor - self.lookback
        x = self._feature_matrix[x_start:anchor].copy()
        y = self._target[anchor : anchor + self.horizon].copy()
        y_cov = self._cov_matrix[anchor : anchor + self.horizon].copy()
        y_mask = self._y_masks[idx].copy()
        y_base = build_seasonal_baseline(
            self._target,
            self._dates,
            self._day_of_week,
            self._missing_mask,
            anchor,
            self.horizon,
            self.lookback,
        )

        if np.isnan(y_cov).any():
            col_means = np.nanmean(y_cov, axis=0)
            inds = np.where(np.isnan(y_cov))
            y_cov[inds] = np.take(col_means, inds[1])
            y_cov = np.nan_to_num(y_cov, nan=0.0)

        if self.stats is not None:
            x = self.stats.normalize_x(x)
            y_cov = self.stats.normalize_cov(y_cov)
            valid = y_mask > 0
            y_norm = y.copy()
            y_norm[valid] = self.stats.normalize_y(y[valid])
            y = y_norm
            y_base = self.stats.normalize_y(y_base)

        return x, y, y_mask, y_cov, y_base

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x, y, y_mask, y_cov, y_base = self._extract_sample(idx)
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)).float(),
            "y": torch.from_numpy(np.ascontiguousarray(y)).float().unsqueeze(-1),
            "y_mask": torch.from_numpy(np.ascontiguousarray(y_mask)).float(),
            "y_cov": torch.from_numpy(np.ascontiguousarray(y_cov)).float(),
            "y_base": torch.from_numpy(np.ascontiguousarray(y_base)).float().unsqueeze(-1),
            "anchor": torch.tensor(self.anchors[idx], dtype=torch.long),
        }


def build_datasets(
    task: str,
    step: int = 1,
) -> tuple[PowerForecastDataset, PowerForecastDataset, PowerForecastDataset, NormalizationStats, dict]:
    if task not in ("short", "long"):
        raise ValueError("task must be 'short' or 'long'")

    horizon = H_SHORT if task == "short" else H_LONG
    df = build_feature_table()
    bounds = get_split_boundaries(len(df), horizon)
    test_start = bounds["test_start"]

    train_anchors, val_anchors = split_train_val_anchors(
        horizon, test_start, VAL_WINDOW, LOOKBACK, step
    )
    test_anchors = [get_test_anchor(len(df), horizon)]

    missing_mask = build_missing_mask(df)
    raw_features = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    imputed = preimpute_feature_matrix(raw_features, missing_mask)
    cov_matrix = df[COV_COLS].to_numpy(dtype=np.float32)
    target = df[TARGET_COL].to_numpy(dtype=np.float64)

    stats = compute_normalization_stats(
        imputed, cov_matrix, target, missing_mask, train_anchors, horizon
    )

    common = dict(
        horizon=horizon,
        stats=stats,
        feature_matrix=imputed,
        cov_matrix=cov_matrix,
        missing_mask=missing_mask,
    )
    train_ds = PowerForecastDataset(df, train_anchors, **common)
    val_ds = PowerForecastDataset(df, val_anchors, **common)
    test_ds = PowerForecastDataset(df, test_anchors, **common)

    meta = {
        **bounds,
        "horizon": horizon,
        "task": task,
        "train_count": len(train_anchors),
        "val_count": len(val_anchors),
        "test_count": len(test_anchors),
        "train_range": (train_anchors[0], train_anchors[-1]) if train_anchors else None,
        "val_range": (val_anchors[0], val_anchors[-1]) if val_anchors else None,
        "test_anchor": test_anchors[0],
        "n_features": len(FEATURE_COLS),
        "n_cov": len(COV_COLS),
    }
    return train_ds, val_ds, test_ds, stats, meta


def verify_no_test_overlap(
    anchors: list[int], horizon: int, test_start: int, lookback: int = LOOKBACK
) -> bool:
    for anchor in anchors:
        if not is_train_anchor(anchor, horizon, test_start, lookback):
            return False
    return True
