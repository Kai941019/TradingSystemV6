"""Exit engine for initial stop, partial take profit, and trailing defense."""

from __future__ import annotations

import pandas as pd

from .config import RiskConfig
from .risk_lifecycle import (
    build_profit_target_plan,
    build_risk_lifecycle_snapshot,
    choose_initial_stop,
    transition_risk_lifecycle,
)


class ExitEngine:
    def __init__(self, risk_config: RiskConfig):
        self.risk_config = risk_config

    def initial_stop(self, entry_price: float, structure_low: float | None = None, reversal_low: float | None = None, atr: float | None = None) -> dict:
        initial_plan = choose_initial_stop(
            entry_price=entry_price,
            stop_mode=self.risk_config.stop_mode,
            hard_stop_pct=self.risk_config.hard_stop_pct,
            atr_stop_k=self.risk_config.atr_stop_k,
            atr_buffer_k=self.risk_config.atr_buffer_k,
            structure_low=structure_low,
            reversal_low=reversal_low,
            atr_value=atr,
        )
        final_primary = initial_plan.stop_price
        risk_pct = max((entry_price - final_primary) / max(entry_price, 1e-6), 0.0)

        # Belt-and-suspenders: primary fix is in choose_initial_stop(), but
        # downstream consumers read risk_pct directly so it must never exceed
        # hard_stop_pct regardless of floating-point edge cases.
        if self.risk_config.hard_stop_pct and risk_pct > self.risk_config.hard_stop_pct:
            risk_pct = self.risk_config.hard_stop_pct

        stop_quality = "good"
        risk_note = initial_plan.stop_source
        if risk_pct > self.risk_config.wide_stop_pct_threshold:
            stop_quality = "wide"
            risk_note = "stop_too_wide_reduce_size_or_skip"
        elif self.risk_config.hard_stop_pct and risk_pct > self.risk_config.hard_stop_pct * 0.8:
            stop_quality = "tight_max"
            risk_note = "near_hard_stop_limit"
        elif atr is not None and atr / max(entry_price, 1e-6) > self.risk_config.atr_large_pct_threshold:
            stop_quality = "volatile"
            risk_note = "atr_too_large_use_smaller_size"

        return {
            "primary_stop": round(final_primary, 4),
            "hard_stop": round(initial_plan.hard_stop_price, 4) if initial_plan.hard_stop_price is not None else None,
            "stop_quality": stop_quality,
            "risk_note": risk_note,
            "risk_pct": round(risk_pct, 4),
            "structure_stop": round(initial_plan.structure_stop_price, 4) if initial_plan.structure_stop_price is not None else None,
            "reversal_stop": round(initial_plan.structure_stop_price, 4) if initial_plan.structure_stop_price is not None else None,
            "atr_stop": round(initial_plan.atr_stop_price, 4) if initial_plan.atr_stop_price is not None else None,
            "stop_mode": self.risk_config.stop_mode.value,
        }

    def take_profit_plan(self, entry_price: float, stop_price: float, prior_high: float | None = None) -> dict:
        target_plan = build_profit_target_plan(
            entry_price=entry_price,
            stop_price=stop_price,
            partial_take_profit_at_r=self.risk_config.partial_take_profit_at_r,
            profit_target_r_multiple=self.risk_config.profit_target_r_multiple,
            partial_exit_position_pct=self.risk_config.partial_exit_position_pct,
            runner_position_pct=self.risk_config.runner_position_pct,
            prior_high=prior_high,
        )
        return {
            "tp1": round(target_plan.tp1_price, 4) if target_plan.tp1_price is not None else None,
            "tp2": round(target_plan.tp2_price, 4) if target_plan.tp2_price is not None else None,
            "runner_enabled": bool(self.risk_config.enable_partial_take_profit),
            "partial_exit_position_pct": self.risk_config.partial_exit_position_pct,
            "runner_position_pct": target_plan.runner_position_pct,
            "trailing_method": self.risk_config.trailing_method.value,
        }

    def trailing_exit_state(self, df: pd.DataFrame, idx: int) -> dict:
        if df.empty or idx <= 0 or idx >= len(df):
            return {"trailing_method": self.risk_config.trailing_method.value, "trail_level": None, "exit_triggered": False}
        close = float(df.iloc[idx]["close"])
        atr_value = float(df.iloc[idx].get("atr14", 0.0) or 0.0)
        highest_high = float(df["high"].iloc[max(0, idx - 20) : idx + 1].max())
        chandelier = highest_high - self.risk_config.chandelier_exit_factor * atr_value if atr_value > 0 else None
        ma_trail = None
        ma_col = f"ma{self.risk_config.ma_trailing_period}"
        if ma_col in df.columns and pd.notna(df.iloc[idx].get(ma_col)):
            ma_trail = float(df.iloc[idx][ma_col])
        elif "ma10" in df.columns and pd.notna(df.iloc[idx].get("ma10")):
            ma_trail = float(df.iloc[idx]["ma10"])

        if self.risk_config.trailing_method.value == "ma":
            trail_level = ma_trail
        elif self.risk_config.trailing_method.value == "structure":
            trail_level = float(df["low"].iloc[max(0, idx - 5) : idx].min()) if idx >= 2 else None
        elif self.risk_config.trailing_method.value == "atr":
            trail_level = close - self.risk_config.trailing_stop_atr_k * atr_value if atr_value > 0 else None
        else:
            trail_level = chandelier

        initial_plan = choose_initial_stop(
            entry_price=close,
            stop_mode=self.risk_config.stop_mode,
            hard_stop_pct=self.risk_config.hard_stop_pct,
            atr_stop_k=self.risk_config.atr_stop_k,
            atr_buffer_k=self.risk_config.atr_buffer_k,
            structure_low=float(df["low"].iloc[max(0, idx - 5) : idx + 1].min()),
            reversal_low=float(df.iloc[idx]["low"]),
            atr_value=atr_value if atr_value > 0 else None,
        )
        target_plan = build_profit_target_plan(
            entry_price=close,
            stop_price=initial_plan.stop_price,
            partial_take_profit_at_r=self.risk_config.partial_take_profit_at_r,
            profit_target_r_multiple=self.risk_config.profit_target_r_multiple,
            partial_exit_position_pct=self.risk_config.partial_exit_position_pct,
            runner_position_pct=self.risk_config.runner_position_pct,
            prior_high=highest_high,
        )
        snapshot = build_risk_lifecycle_snapshot(
            entry_price=close,
            initial_plan=initial_plan,
            target_plan=target_plan,
            trailing_method=self.risk_config.trailing_method,
        )
        snapshot = transition_risk_lifecycle(
            snapshot,
            high_price=float(df.iloc[idx]["high"]),
            low_price=float(df.iloc[idx]["low"]),
            close_price=close,
            trail_level=trail_level,
        )
        exit_triggered = snapshot.state.value == "closed"
        return {
            "trailing_method": self.risk_config.trailing_method.value,
            "trail_level": round(trail_level, 4) if trail_level is not None else None,
            "exit_triggered": exit_triggered,
            "lifecycle_state": snapshot.state.value,
            "chandelier_exit": round(chandelier, 4) if chandelier is not None else None,
            "ma_trail": round(ma_trail, 4) if ma_trail is not None else None,
        }
