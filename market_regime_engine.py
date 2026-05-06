"""Market regime engine and risk throttle."""

from __future__ import annotations

import pandas as pd

from .config import MarketRegimeConfig, TrendConfig
from .indicators import adx, sma, validate_ohlcv_columns


class MarketRegimeEngine:
    def __init__(self, market_config: MarketRegimeConfig, trend_config: TrendConfig):
        self.market_config = market_config
        self.trend_config = trend_config

    def evaluate(self, market_df: pd.DataFrame | None) -> dict:
        if market_df is None or market_df.empty or len(market_df) < max(self.market_config.market_ma_mid, self.market_config.market_return_lookback + 1):
            return {
                "market_state": "neutral",
                "confidence": 0.55,
                "allow_breakout": True,
                "prefer_pullback": True,
                "risk_multiplier": self.market_config.neutral_risk_multiplier,
                "watchlist_size_multiplier": self.market_config.neutral_watchlist_size_multiplier,
                "score_weight_pullback": 1.0,
                "score_weight_breakout": 0.8,
                "debug": {"reason": "missing_market_history"},
            }

        validate_ohlcv_columns(market_df)
        working = market_df.copy().reset_index(drop=True)
        if "ma_market_short" not in working.columns:
            working["ma_market_short"] = sma(working["close"], self.market_config.market_ma_short)
        if "ma_market_mid" not in working.columns:
            working["ma_market_mid"] = sma(working["close"], self.market_config.market_ma_mid)
        if "market_adx" not in working.columns:
            adx_line, _, _ = adx(working, self.market_config.market_adx_period)
            working["market_adx"] = adx_line

        last = working.iloc[-1]
        prev_close = float(working.iloc[-(self.market_config.market_return_lookback + 1)]["close"])
        close = float(last["close"])
        ma_short = float(last["ma_market_short"]) if pd.notna(last["ma_market_short"]) else None
        ma_mid = float(last["ma_market_mid"]) if pd.notna(last["ma_market_mid"]) else None
        adx_value = float(last["market_adx"]) if pd.notna(last["market_adx"]) else 0.0
        market_return = (close - prev_close) / prev_close if prev_close else 0.0

        bullish = bool(ma_short and ma_mid and close >= ma_short >= ma_mid and market_return >= 0)
        bearish = bool(ma_short and ma_mid and close < ma_short and ma_short < ma_mid and market_return <= self.market_config.market_max_drawdown_5d)
        choppy = bool(adx_value < self.trend_config.adx_hard_floor or (ma_short and ma_mid and abs(ma_short - ma_mid) / max(ma_mid, 1e-6) < 0.01))
        # Flat: very low ADX AND price below MA60 → no edge detected, stay cash
        flat = bool(
            adx_value < self.market_config.flat_mode_adx_floor
            and ma_mid is not None
            and close < ma_mid
        )

        if bullish and adx_value >= self.trend_config.adx_trend_threshold:
            market_state = "bullish"
            confidence = 0.8
            allow_breakout = True
            prefer_pullback = False
            risk_multiplier = self.market_config.bullish_risk_multiplier
            size_multiplier = self.market_config.bullish_watchlist_size_multiplier
            pullback_weight = 1.0
            breakout_weight = 1.05
        elif bearish:
            market_state = "bearish"
            confidence = 0.8
            allow_breakout = False
            prefer_pullback = True
            risk_multiplier = self.market_config.bearish_risk_multiplier
            size_multiplier = self.market_config.bearish_watchlist_size_multiplier
            pullback_weight = 0.7
            breakout_weight = 0.2
        elif flat:
            market_state = "flat"
            confidence = 0.3
            allow_breakout = False
            prefer_pullback = False
            risk_multiplier = self.market_config.flat_mode_risk_multiplier
            size_multiplier = self.market_config.flat_mode_watchlist_size_multiplier
            pullback_weight = 0.0
            breakout_weight = 0.0
        elif choppy:
            market_state = "choppy"
            confidence = 0.55
            allow_breakout = False
            prefer_pullback = True
            risk_multiplier = self.market_config.choppy_risk_multiplier
            size_multiplier = self.market_config.choppy_watchlist_size_multiplier
            pullback_weight = 0.9
            breakout_weight = 0.4
        else:
            market_state = "neutral"
            confidence = 0.6
            allow_breakout = True
            prefer_pullback = True
            risk_multiplier = self.market_config.neutral_risk_multiplier
            size_multiplier = self.market_config.neutral_watchlist_size_multiplier
            pullback_weight = 1.0
            breakout_weight = 0.75

        if confidence < self.market_config.breakout_disable_below_confidence:
            allow_breakout = False

        return {
            "market_state": market_state,
            "confidence": confidence,
            "allow_breakout": allow_breakout,
            "prefer_pullback": prefer_pullback,
            "risk_multiplier": risk_multiplier,
            "watchlist_size_multiplier": size_multiplier,
            "score_weight_pullback": pullback_weight,
            "score_weight_breakout": breakout_weight,
            "debug": {
                "market_return": round(market_return, 4),
                "ma_short": ma_short,
                "ma_mid": ma_mid,
                "market_adx": round(adx_value, 2),
            },
        }
