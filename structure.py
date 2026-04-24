from __future__ import annotations

import pandas as pd

from .indicators import slope_pct
from .scan_types import SwingPoint, TrendRegime


def find_swing_low(df: pd.DataFrame, window: int = 2) -> SwingPoint | None:
    lows = df["low"].to_numpy()
    for i in range(len(df) - window - 1, window - 1, -1):
        center = lows[i]
        left = lows[i - window:i]
        right = lows[i + 1:i + 1 + window]
        if len(right) < window:
            continue
        if center <= left.min() and center <= right.min():
            row = df.iloc[i]
            return SwingPoint(index=i, date=str(row["date"]), price=float(row["low"]))
    return None


def recent_high(df: pd.DataFrame, lookback: int = 60) -> float:
    window = df.tail(lookback)
    return float(window["high"].max())


def recent_low(df: pd.DataFrame, lookback: int = 60) -> float:
    window = df.tail(lookback)
    return float(window["low"].min())


def detect_regime(df: pd.DataFrame, ma_slope_lookback: int = 5) -> TrendRegime:
    row = df.iloc[-1]
    ma20_slope = slope_pct(df["ma20"], ma_slope_lookback).iloc[-1]

    if pd.notna(row["close"]) and pd.notna(row["ma20"]) and row["close"] > row["ma20"] and ma20_slope > 0:
        return "Uptrend"
    if pd.notna(row["close"]) and pd.notna(row["ma20"]) and row["close"] < row["ma20"] and ma20_slope < 0:
        return "Downtrend"
    return "Range"
