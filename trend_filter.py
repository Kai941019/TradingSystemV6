"""Trend filter used after loose universe construction and before setup detection."""

from __future__ import annotations

from enum import Enum

import pandas as pd

from .config import TrendConfig
from .indicators import adx


def safe_slope(current: object, previous: object) -> float | None:
    """Return pct slope only when both values are finite and previous is positive."""
    current_value = pd.to_numeric(current, errors="coerce")
    previous_value = pd.to_numeric(previous, errors="coerce")
    if pd.isna(current_value) or pd.isna(previous_value) or previous_value <= 0:
        return None
    return float((current_value - previous_value) / previous_value)


class TrendState(Enum):
    STRONG_UPTREND = "strong_uptrend"
    EARLY_BREAKOUT = "early_breakout"
    PULLBACK = "pullback"
    BASE_BUILDING = "base_building"
    WEAK = "weak"
    UNKNOWN = "unknown"


def classify_trend(history: pd.DataFrame, config: TrendConfig | None = None) -> dict[str, float | str | None]:
    config = config or TrendConfig()
    if history.empty:
        return {"trend_state": TrendState.UNKNOWN.value, "reason": "empty_history"}

    working = history.copy().sort_values("date").reset_index(drop=True) if "date" in history.columns else history.copy().reset_index(drop=True)
    for column in ("close", "high", "low", "ma20", "ma60"):
        if column in working.columns:
            working[column] = pd.to_numeric(working[column], errors="coerce")
    if "ma20" not in working.columns:
        working["ma20"] = working["close"].rolling(config.ma_short, min_periods=config.ma_short).mean()
    if "ma60" not in working.columns:
        working["ma60"] = working["close"].rolling(config.ma_mid, min_periods=config.ma_mid).mean()

    last = working.iloc[-1]
    close = pd.to_numeric(last.get("close"), errors="coerce")
    ma20 = pd.to_numeric(last.get("ma20"), errors="coerce")
    ma60 = pd.to_numeric(last.get("ma60"), errors="coerce")
    ma20_slope = pd.to_numeric(last.get("ma20_slope"), errors="coerce")
    ma60_slope = pd.to_numeric(last.get("ma60_slope"), errors="coerce")

    lookback_idx = len(working) - 1 - config.ma_slope_lookback
    if pd.isna(ma20_slope) and lookback_idx >= 0:
        ma20_slope = safe_slope(ma20, working.iloc[lookback_idx].get("ma20"))
    if pd.isna(ma60_slope) and lookback_idx >= 0:
        ma60_slope = safe_slope(ma60, working.iloc[lookback_idx].get("ma60"))

    if pd.isna(close) or pd.isna(ma20) or pd.isna(ma60):
        return {
            "trend_state": TrendState.UNKNOWN.value if len(working) < config.ma_mid else TrendState.BASE_BUILDING.value,
            "close": float(close) if pd.notna(close) else None,
            "ma20": float(ma20) if pd.notna(ma20) else None,
            "ma60": float(ma60) if pd.notna(ma60) else None,
            "ma20_slope": None if pd.isna(ma20_slope) else float(ma20_slope),
            "ma60_slope": None if pd.isna(ma60_slope) else float(ma60_slope),
            "reason": "insufficient_trend_inputs",
        }

    high60 = pd.to_numeric(working["high"], errors="coerce").tail(60).max() if "high" in working.columns else pd.NA
    low60 = pd.to_numeric(working["low"], errors="coerce").tail(60).min() if "low" in working.columns else pd.NA
    recent_high = high60 if pd.notna(high60) else pd.to_numeric(working["close"], errors="coerce").tail(60).max()
    drawdown = (recent_high - close) / recent_high if pd.notna(recent_high) and recent_high > 0 else None
    range_60d = (high60 - low60) / high60 if pd.notna(high60) and pd.notna(low60) and high60 > 0 else None

    ma20_up = pd.notna(ma20_slope) and ma20_slope > 0
    ma60_non_negative = pd.notna(ma60_slope) and ma60_slope >= 0
    state = TrendState.WEAK
    if close > ma20 and ma20 > ma60 and ma20_up and ma60_non_negative:
        state = TrendState.STRONG_UPTREND
    elif (
        close > ma20
        and ma20_up
        and abs(ma20 / ma60 - 1) <= 0.05
        and pd.notna(high60)
        and close >= high60 * 0.95
    ):
        state = TrendState.EARLY_BREAKOUT
    elif (
        close < ma20
        and close >= ma60 * 0.95
        and ma60_non_negative
        and drawdown is not None
        and 0.02 <= drawdown <= 0.18
    ):
        state = TrendState.PULLBACK
    elif (
        close >= ma60 * 0.92
        and pd.notna(ma60_slope)
        and ma60_slope >= -0.002
        and range_60d is not None
        and range_60d <= 0.30
    ):
        state = TrendState.BASE_BUILDING

    return {
        "trend_state": state.value,
        "close": float(close),
        "ma20": float(ma20),
        "ma60": float(ma60),
        "ma20_slope": None if pd.isna(ma20_slope) else float(ma20_slope),
        "ma60_slope": None if pd.isna(ma60_slope) else float(ma60_slope),
        "rolling_high_60d": None if pd.isna(high60) else float(high60),
        "drawdown_from_recent_high": None if drawdown is None else float(drawdown),
        "range_60d": None if range_60d is None else float(range_60d),
    }


class TrendFilter:
    """Apply a trend-structure gate without mixing setup-specific rules into the universe stage."""

    def __init__(self, config: TrendConfig):
        self.config = config

    def apply(self, df: pd.DataFrame) -> bool:
        """Backward-compatible boolean gate; use classify() for the non-gating state."""
        return bool(self.evaluate(df)["trend_pass"])

    def classify(self, df: pd.DataFrame) -> dict[str, float | str | None]:
        return classify_trend(df, self.config)

    def evaluate(self, df: pd.DataFrame) -> dict[str, float | bool | str | None]:
        """Return trend diagnostics for the latest bar."""
        classification = self.classify(df)
        if df.empty or len(df) < self.config.ma_mid or len(df) <= self.config.ma_slope_lookback:
            return {
                "trend_pass": False,
                "trend_state": classification.get("trend_state", "insufficient_history"),
                "close": None,
                "ma20": None,
                "ma60": None,
                "ma200": None,
                "ma20_slope": None,
                "ma60_slope": None,
                "adx": None,
                "plus_di": None,
                "minus_di": None,
                "adx_pass": False,
                "kama_pass": None,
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

        ma20_slope = safe_slope(ma20, ma20_prev)
        ma60_slope = safe_slope(ma60, ma60_prev)
        missing_ma_inputs = any(pd.isna(value) for value in (close, ma20, ma60))
        missing_slope_inputs = ma20_slope is None or ma60_slope is None
        if missing_ma_inputs or missing_slope_inputs:
            return {
                "trend_pass": classification.get("trend_state") in {TrendState.PULLBACK.value, TrendState.BASE_BUILDING.value},
                "trend_state": classification.get("trend_state", "insufficient_trend_inputs"),
                "close": float(close) if pd.notna(close) else None,
                "ma20": float(ma20) if pd.notna(ma20) else None,
                "ma60": float(ma60) if pd.notna(ma60) else None,
                "ma200": float(ma200) if pd.notna(ma200) else None,
                "ma20_slope": float(ma20_slope) if ma20_slope is not None else None,
                "ma60_slope": float(ma60_slope) if ma60_slope is not None else None,
                "adx": None,
                "plus_di": None,
                "minus_di": None,
                "adx_pass": False,
                "kama_pass": None,
            }

        adx_value, plus_di_value, minus_di_value, adx_pass = self._evaluate_adx(working)

        aligned_uptrend = bool(
            pd.notna(close)
            and pd.notna(ma20)
            and pd.notna(ma60)
            and close >= ma20
            and ma20 >= ma60
            and ma20_slope >= 0
        )
        early_turn = bool(
            pd.notna(close)
            and pd.notna(ma20)
            and pd.notna(ma60)
            and close >= ma20
            and ma20 >= ma60 * 0.98
            and ma20_slope > 0
            and ma60_slope > -0.01
        )
        long_term_ok = bool(pd.isna(ma200) or (pd.notna(close) and close >= ma200 * 0.95) or (pd.notna(ma60) and ma60 >= ma200))

        # TODO: wire enable_kama_filter to a real KAMA confirmation once indicator support is added.
        kama_pass = True
        classifier_state = str(classification.get("trend_state") or TrendState.WEAK.value)
        trend_pass = classifier_state in {
            TrendState.STRONG_UPTREND.value,
            TrendState.EARLY_BREAKOUT.value,
            TrendState.PULLBACK.value,
            TrendState.BASE_BUILDING.value,
        } and long_term_ok and adx_pass and kama_pass
        trend_state = classifier_state
        if not adx_pass:
            trend_state = "adx_filter_failed"

        return {
            "trend_pass": trend_pass,
            "trend_state": trend_state,
            "close": float(close) if pd.notna(close) else None,
            "ma20": float(ma20) if pd.notna(ma20) else None,
            "ma60": float(ma60) if pd.notna(ma60) else None,
            "ma200": float(ma200) if pd.notna(ma200) else None,
            "ma20_slope": float(ma20_slope) if ma20_slope is not None else None,
            "ma60_slope": float(ma60_slope) if ma60_slope is not None else None,
            "adx": adx_value,
            "plus_di": plus_di_value,
            "minus_di": minus_di_value,
            "adx_pass": adx_pass,
            "kama_pass": kama_pass,
        }

    def _evaluate_adx(self, working: pd.DataFrame) -> tuple[float | None, float | None, float | None, bool]:
        if not self.config.enable_adx_filter:
            return None, None, None, True

        adx_col = f"adx{self.config.adx_period}"
        plus_col = f"plus_di{self.config.adx_period}"
        minus_col = f"minus_di{self.config.adx_period}"
        if adx_col not in working.columns or plus_col not in working.columns or minus_col not in working.columns:
            required = {"date", "open", "high", "low", "close", "volume"}
            if not required.issubset(working.columns):
                return None, None, None, False
            adx_line, plus_di, minus_di = adx(working, self.config.adx_period)
            working[adx_col] = adx_line
            working[plus_col] = plus_di
            working[minus_col] = minus_di

        last = working.iloc[-1]
        adx_value = pd.to_numeric(last.get(adx_col), errors="coerce")
        plus_di_value = pd.to_numeric(last.get(plus_col), errors="coerce")
        minus_di_value = pd.to_numeric(last.get(minus_col), errors="coerce")
        if pd.isna(adx_value) or pd.isna(plus_di_value) or pd.isna(minus_di_value):
            return None, None, None, False

        passes = bool(adx_value >= self.config.min_adx)
        if self.config.require_di_positive:
            passes = passes and bool(plus_di_value > minus_di_value)
        return float(adx_value), float(plus_di_value), float(minus_di_value), passes
