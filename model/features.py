"""Build daily feature table from power and weather data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    CALENDAR_COLS,
    DAILY_POWER_PATH,
    FEATURE_COLS,
    H_LONG,
    H_SHORT,
    LOOKBACK,
    POWER_COLS,
    TARGET_COL,
    WEATHER_COLS,
    WEATHER_PATH,
)


def load_weather(path=WEATHER_PATH) -> pd.DataFrame:
    rows: list[str] = []
    header: str | None = None
    with path.open(encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#") or not stripped:
                continue
            if stripped.startswith("AAAAMM,"):
                header = stripped
                continue
            rows.append(stripped)

    if header is None:
        raise ValueError(f"Missing header in {path}")

    weather = pd.read_csv(pd.io.common.StringIO(header + "\n" + "\n".join(rows)))
    weather["AAAAMM"] = weather["AAAAMM"].astype(str)
    for col in WEATHER_COLS:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
    return weather


def load_daily_power(path=DAILY_POWER_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["day_of_year"] = out["date"].dt.dayofyear
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # Cyclical encodings help LSTM capture weekly / annual seasonality
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * (out["month"] - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (out["month"] - 1) / 12)
    out["doy_sin"] = np.sin(2 * np.pi * (out["day_of_year"] - 1) / 365)
    out["doy_cos"] = np.cos(2 * np.pi * (out["day_of_year"] - 1) / 365)
    return out


def merge_weather(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["AAAAMM"] = out["date"].dt.strftime("%Y%m")
    weather_sub = weather[["AAAAMM", *WEATHER_COLS]]
    out = out.merge(weather_sub, on="AAAAMM", how="left")
    return out.drop(columns=["AAAAMM"])


def build_feature_table(
    power_path=DAILY_POWER_PATH,
    weather_path=WEATHER_PATH,
) -> pd.DataFrame:
    power = load_daily_power(power_path)
    weather = load_weather(weather_path)
    df = add_calendar_features(power)
    df = merge_weather(df, weather)

    keep_cols = ["date", "day_status", *FEATURE_COLS]
    return df[keep_cols].sort_values("date").reset_index(drop=True)


def get_split_boundaries(n_days: int, horizon: int) -> dict[str, int]:
    """Return task-specific index boundaries for train/val/test splits.

    Short (H=90): hold out last LOOKBACK+H = 180 days.
    Long  (H=365): hold out last LOOKBACK+H = 455 days.
    """
    if horizon not in (H_SHORT, H_LONG):
        raise ValueError(f"Unsupported horizon: {horizon}")
    test_block = LOOKBACK + horizon
    test_start = n_days - test_block
    return {
        "n_days": n_days,
        "horizon": horizon,
        "test_block_days": test_block,
        "test_start": test_start,
        "test_anchor": n_days - horizon,
        "min_anchor": LOOKBACK,
    }

