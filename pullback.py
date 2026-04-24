from __future__ import annotations

import pandas as pd

from .config import ScannerConfig
from .indicators import anchored_vwap
from .scan_types import PullbackAnalysis, SwingPoint


def fibonacci_retracement(recent_high: float, swing_low: float, close: float) -> float | None:
    move = recent_high - swing_low
    if move <= 0:
        return None
    return (recent_high - close) / move


def pct_distance(a: float, b: float) -> float | None:
    if b == 0:
        return None
    return abs(a - b) / abs(b)


def analyze_pullback(df: pd.DataFrame, swing_low: SwingPoint | None, cfg: ScannerConfig) -> PullbackAnalysis:
    last = df.iloc[-1]
    recent_window = df.tail(cfg.pullback_lookback)
    recent_high = float(recent_window["high"].max())

    if swing_low is None:
        return PullbackAnalysis(
            recent_high=recent_high,
            recent_swing_low=float("nan"),
            pullback_pct_from_high=float("nan"),
            fib_retracement=None,
            near_ma20=False,
            near_avwap=False,
            above_swing_low=False,
            valid_pullback=False,
            avwap_distance_pct=None,
            ma20_distance_pct=None,
        )

    avwap = anchored_vwap(df, swing_low.index)
    avwap_value = float(avwap.iloc[-1]) if pd.notna(avwap.iloc[-1]) else None

    pullback_pct_from_high = (recent_high - float(last["close"])) / recent_high if recent_high > 0 else float("nan")
    fib_ret = fibonacci_retracement(recent_high, swing_low.price, float(last["close"]))

    ma20_distance = pct_distance(float(last["close"]), float(last["ma20"])) if pd.notna(last["ma20"]) else None
    avwap_distance = pct_distance(float(last["close"]), avwap_value) if avwap_value is not None else None

    near_ma20 = ma20_distance is not None and ma20_distance <= cfg.max_ma20_distance_pct
    near_avwap = avwap_distance is not None and avwap_distance <= cfg.max_avwap_distance_pct
    above_swing_low = float(last["low"]) > swing_low.price

    pct_ok = cfg.min_pullback_pct_from_high <= pullback_pct_from_high <= cfg.max_pullback_pct_from_high
    fib_ok = fib_ret is not None and cfg.fib_min <= fib_ret <= cfg.fib_max

    valid_pullback = pct_ok and above_swing_low and (near_ma20 or near_avwap or fib_ok)

    return PullbackAnalysis(
        recent_high=recent_high,
        recent_swing_low=swing_low.price,
        pullback_pct_from_high=pullback_pct_from_high,
        fib_retracement=fib_ret,
        near_ma20=near_ma20,
        near_avwap=near_avwap,
        above_swing_low=above_swing_low,
        valid_pullback=valid_pullback,
        avwap_distance_pct=avwap_distance,
        ma20_distance_pct=ma20_distance,
    )
