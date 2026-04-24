"""Trend filter used after loose universe construction and before setup detection."""

from __future__ import annotations

import pandas as pd

from .config import TrendConfig


class TrendFilter:
    """Apply a trend-structure gate without mixing setup-specific rules into the universe stage."""

    def __init__(self, config: TrendConfig):
        self.config = config

    def apply(self, df: pd.DataFrame) -> bool:
        """Return True when the symbol still sits in a healthy or early-improving trend structure."""
        return bool(self.evaluate(df)["trend_pass"])

    def evaluate(self, df: pd.DataFrame) -> dict[str, float | bool | str | None]:
        """Return trend diagnostics for the latest bar."""
        if df.empty or len(df) < self.config.ma_mid:
            return {
                "trend_pass": False,
                "trend_state": "insufficient_history",
                "close": None,
                "ma20": None,
                "ma60": None,
                "ma200": None,
                "ma20_slope": None,
                "ma60_slope": None,
            }

        working = df.copy()
        if "ma20" not in working.columns:
            working["ma20"] = working["close"].rolling(self.config.ma_short).mean()
        if "ma60" not in working.columns:
            working["ma60"] = working["close"].rolling(self.config.ma_mid).mean()
        if "ma200" not in working.columns:
            working["ma200"] = working["close"].rolling(self.config.ma_long).mean()

        last = working.iloc[-1]
        ma20 = pd.to_numeric(last.get("ma20"), errors="coerce")
        ma60 = pd.to_numeric(last.get("ma60"), errors="coerce")
        ma200 = pd.to_numeric(last.get("ma200"), errors="coerce")
        close = pd.to_numeric(last.get("close"), errors="coerce")

        ma20_prev_idx = max(0, len(working) - 1 - self.config.ma_slope_lookback)
        ma60_prev_idx = max(0, len(working) - 1 - self.config.ma_slope_lookback)
        ma20_prev = pd.to_numeric(working.iloc[ma20_prev_idx].get("ma20"), errors="coerce")
        ma60_prev = pd.to_numeric(working.iloc[ma60_prev_idx].get("ma60"), errors="coerce")

        ma20_slope = ((ma20 - ma20_prev) / ma20_prev) if pd.notna(ma20) and pd.notna(ma20_prev) and ma20_prev else None
        ma60_slope = ((ma60 - ma60_prev) / ma60_prev) if pd.notna(ma60) and pd.notna(ma60_prev) and ma60_prev else None

        aligned_uptrend = bool(
            pd.notna(close)
            and pd.notna(ma20)
            and pd.notna(ma60)
            and close >= ma20
            and ma20 >= ma60
            and (ma20_slope is None or ma20_slope >= 0)
        )
        early_turn = bool(
            pd.notna(close)
            and pd.notna(ma20)
            and pd.notna(ma60)
            and close >= ma20
            and ma20 >= ma60 * 0.98
            and (ma20_slope is not None and ma20_slope > 0)
            and (ma60_slope is None or ma60_slope > -0.01)
        )
        long_term_ok = bool(pd.isna(ma200) or (pd.notna(close) and close >= ma200 * 0.95) or (pd.notna(ma60) and ma60 >= ma200))

        trend_pass = (aligned_uptrend or early_turn) and long_term_ok
        trend_state = "aligned_uptrend" if aligned_uptrend else "early_turn" if early_turn else "weak_trend"

        return {
            "trend_pass": trend_pass,
            "trend_state": trend_state,
            "close": float(close) if pd.notna(close) else None,
            "ma20": float(ma20) if pd.notna(ma20) else None,
            "ma60": float(ma60) if pd.notna(ma60) else None,
            "ma200": float(ma200) if pd.notna(ma200) else None,
            "ma20_slope": float(ma20_slope) if ma20_slope is not None else None,
            "ma60_slope": float(ma60_slope) if ma60_slope is not None else None,
        }
