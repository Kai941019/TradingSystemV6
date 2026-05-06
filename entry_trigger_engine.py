"""Entry trigger engine for pullback and breakout setups."""

from __future__ import annotations

import pandas as pd

from .config import BreakoutConfig, ExecutionConfig, PullbackConfig, SMCConfig


class EntryTriggerEngine:
    def __init__(
        self,
        pullback_config: PullbackConfig,
        breakout_config: BreakoutConfig,
        smc_config: SMCConfig,
        execution_config: ExecutionConfig,
    ):
        self.pullback_config = pullback_config
        self.breakout_config = breakout_config
        self.smc_config = smc_config
        self.execution_config = execution_config

    def evaluate_pullback_trigger(self, df_daily: pd.DataFrame, df_intraday: pd.DataFrame | None = None) -> dict:
        if len(df_daily) < 3:
            return self._base_pullback("candidate", ["insufficient_history"])

        reversal = self._pullback_reversal(df_daily)
        trigger_volume = self._trigger_volume_ok(df_daily, self.pullback_config.trigger_volume_ratio_min)
        micro_bos = self._micro_bos(df_daily, lookback=4)
        choch = self._micro_choch(df_daily, lookback=5)
        fvg_bonus = self._bullish_fvg(df_daily)
        breaker_bonus = micro_bos and choch

        trigger_score = 0.0
        flags = {
            "reversal_candle": reversal["pass"],
            "trigger_volume": trigger_volume["pass"],
            "micro_bos": micro_bos,
            "choch": choch,
            "bullish_fvg": fvg_bonus,
            "breaker_bonus": breaker_bonus,
            "intraday_used": df_intraday is not None,
        }
        if reversal["pass"]:
            trigger_score += reversal["score"]
        if trigger_volume["pass"]:
            trigger_score += 8.0
        if micro_bos:
            trigger_score += 3.0
        if choch:
            trigger_score += 2.5
        if fvg_bonus:
            trigger_score += 2.0
        if breaker_bonus:
            trigger_score += 1.5

        state = "candidate"
        failed_conditions: list[str] = []
        if reversal["pass"] and trigger_volume["pass"] and (micro_bos or choch):
            state = "triggered"
        elif reversal["pass"] or trigger_volume["pass"] or micro_bos or choch:
            state = "near_trigger"
        else:
            failed_conditions.extend(["reversal_missing", "trigger_volume_missing", "micro_structure_missing"])

        action_state = state
        return {
            "state": state,
            "action_state": action_state,
            "trigger_pass": state == "triggered",
            "trigger_score": round(trigger_score, 2),
            "flags": flags,
            "failed_conditions": failed_conditions,
            "component_scores": {
                "reversal_candle": reversal["score"],
                "trigger_volume": 8.0 if trigger_volume["pass"] else 0.0,
                "micro_bos": 3.0 if micro_bos else 0.0,
                "choch": 2.5 if choch else 0.0,
                "fvg_bonus": 2.0 if fvg_bonus else 0.0,
                "breaker_bonus": 1.5 if breaker_bonus else 0.0,
            },
            "patterns": reversal["patterns"],
        }

    def evaluate_breakout_trigger(self, df_daily: pd.DataFrame, df_intraday: pd.DataFrame | None = None, breakout_level: float | None = None) -> dict:
        if len(df_daily) < 3:
            return self._base_breakout("candidate", ["insufficient_history"])

        last = df_daily.iloc[-1]
        prev = df_daily.iloc[-2]
        box_level = float(breakout_level) if breakout_level is not None else float(df_daily["high"].iloc[-6:-1].max())
        volume = self._trigger_volume_ok(df_daily, self.breakout_config.breakout_volume_ratio_min)
        upper_shadow_ok = self._upper_shadow_ratio(last) <= self.breakout_config.upper_shadow_max_ratio
        confirmed = bool(
            float(last["close"]) >= box_level * (1 + self.execution_config.breakout_confirm_close_buffer_pct)
            and volume["pass"]
            and upper_shadow_ok
        )
        retest = self._breakout_retest(df_daily, box_level)
        micro_bos = self._micro_bos(df_daily, lookback=self.breakout_config.micro_breakout_lookback)
        fvg_bonus = self._bullish_fvg(df_daily)

        confirmation_score = 0.0
        if confirmed:
            confirmation_score += 12.0
        if volume["pass"]:
            confirmation_score += 8.0
        if upper_shadow_ok:
            confirmation_score += 3.0
        if micro_bos:
            confirmation_score += 2.0
        if fvg_bonus:
            confirmation_score += 2.0
        trigger_score = confirmation_score + retest["score"]

        state = "candidate"
        if retest["pass"]:
            state = "retest_ready"
        elif confirmed:
            state = "confirmed"

        return {
            "state": state,
            "action_state": state,
            "confirmed_pass": confirmed,
            "retest_pass": retest["pass"],
            "trigger_pass": confirmed or retest["pass"],
            "trigger_score": round(trigger_score, 2),
            "confirmation_score": round(confirmation_score, 2),
            "retest_score": round(retest["score"], 2),
            "flags": {
                "breakout_volume": volume["pass"],
                "upper_shadow_ok": upper_shadow_ok,
                "micro_bos": micro_bos,
                "bullish_fvg": fvg_bonus,
                "intraday_used": df_intraday is not None,
            },
            "failed_conditions": retest["failed_conditions"] if state == "candidate" else [],
            "component_scores": {
                "breakout_confirmation": 12.0 if confirmed else 0.0,
                "breakout_volume": 8.0 if volume["pass"] else 0.0,
                "upper_shadow_quality": 3.0 if upper_shadow_ok else 0.0,
                "micro_bos": 2.0 if micro_bos else 0.0,
                "fvg_bonus": 2.0 if fvg_bonus else 0.0,
                "retest_quality": retest["score"],
            },
        }

    def _base_pullback(self, state: str, failed_conditions: list[str]) -> dict:
        return {
            "state": state,
            "action_state": state,
            "trigger_pass": False,
            "trigger_score": 0.0,
            "flags": {},
            "failed_conditions": failed_conditions,
            "component_scores": {},
            "patterns": [],
        }

    def _base_breakout(self, state: str, failed_conditions: list[str]) -> dict:
        return {
            "state": state,
            "action_state": state,
            "confirmed_pass": False,
            "retest_pass": False,
            "trigger_pass": False,
            "trigger_score": 0.0,
            "confirmation_score": 0.0,
            "retest_score": 0.0,
            "flags": {},
            "failed_conditions": failed_conditions,
            "component_scores": {},
        }

    def _pullback_reversal(self, df: pd.DataFrame) -> dict:
        patterns: list[str] = []
        score = 0.0
        if self.pullback_config.allow_bullish_engulfing and self._is_bullish_engulfing(df):
            patterns.append("bullish_engulfing")
            score += 7.0
        if self.pullback_config.allow_hammer and self._is_hammer(df):
            patterns.append("hammer")
            score += 5.0
        return {"pass": bool(patterns), "score": round(score, 2), "patterns": patterns}

    @staticmethod
    def _trigger_volume_ok(df: pd.DataFrame, threshold: float) -> dict:
        baseline = float(df.iloc[max(0, len(df) - 11) : -1]["volume"].mean()) if len(df) > 1 else 0.0
        if baseline <= 0:
            return {"pass": False, "ratio": 0.0}
        ratio = float(df.iloc[-1]["volume"]) / baseline
        return {"pass": ratio >= threshold, "ratio": round(ratio, 4)}

    @staticmethod
    def _micro_bos(df: pd.DataFrame, lookback: int) -> bool:
        if len(df) < lookback + 1:
            return False
        prior_high = float(df["high"].iloc[-lookback - 1 : -1].max())
        return bool(float(df.iloc[-1]["close"]) > prior_high)

    @staticmethod
    def _micro_choch(df: pd.DataFrame, lookback: int) -> bool:
        if len(df) < lookback + 2:
            return False
        recent_lows = df["low"].iloc[-lookback - 1 : -1]
        last_close = float(df.iloc[-1]["close"])
        return bool(last_close > float(recent_lows.max()))

    def _breakout_retest(self, df: pd.DataFrame, level: float) -> dict:
        if not self.breakout_config.breakout_retest_enabled or len(df) < 3:
            return {"pass": False, "score": 0.0, "failed_conditions": ["retest_disabled"]}
        last = df.iloc[-1]
        prev = df.iloc[-2]
        prev_breakout = float(prev["close"]) >= level
        hold_band = self.breakout_config.breakout_retest_band_pct
        low_ok = float(last["low"]) >= level * (1 - hold_band)
        close_ok = float(last["close"]) >= level * (1 - hold_band)
        touch_ok = float(last["low"]) <= level * (1 + hold_band)
        baseline = float(df.iloc[max(0, len(df) - 11) : -1]["volume"].mean()) if len(df) > 1 else 0.0
        ratio = float(last["volume"]) / baseline if baseline > 0 else 99.0
        light_volume = ratio <= self.breakout_config.breakout_retest_volume_ratio_max
        passed = bool(prev_breakout and low_ok and close_ok and touch_ok and light_volume)
        failed = []
        if not prev_breakout:
            failed.append("no_prior_breakout")
        if not touch_ok:
            failed.append("retest_not_touched")
        if not low_ok or not close_ok:
            failed.append("retest_level_lost")
        if not light_volume:
            failed.append("retest_volume_too_high")
        return {"pass": passed, "score": 12.0 if passed else 0.0, "failed_conditions": failed}

    def _bullish_fvg(self, df: pd.DataFrame) -> bool:
        if len(df) < 3 or not self.smc_config.check_fvg_confluence:
            return False
        first = df.iloc[-3]
        second = df.iloc[-2]
        last = df.iloc[-1]
        body_ratio = abs(float(second["close"]) - float(second["open"])) / max(float(second["high"]) - float(second["low"]), 1e-6)
        return bool(float(last["low"]) > float(first["high"]) and body_ratio >= self.smc_config.fvg_min_body_ratio)

    @staticmethod
    def _upper_shadow_ratio(row: pd.Series) -> float:
        candle_range = float(row["high"]) - float(row["low"])
        if candle_range <= 0:
            return 0.0
        return (float(row["high"]) - float(row["close"])) / candle_range

    @staticmethod
    def _is_bullish_engulfing(df: pd.DataFrame) -> bool:
        if len(df) < 2:
            return False
        prev = df.iloc[-2]
        last = df.iloc[-1]
        return bool(
            float(prev["close"]) < float(prev["open"])
            and float(last["close"]) > float(last["open"])
            and float(last["open"]) <= float(prev["close"])
            and float(last["close"]) >= float(prev["open"])
        )

    @staticmethod
    def _is_hammer(df: pd.DataFrame) -> bool:
        last = df.iloc[-1]
        body = abs(float(last["close"]) - float(last["open"]))
        total_range = float(last["high"]) - float(last["low"])
        lower_shadow = min(float(last["open"]), float(last["close"])) - float(last["low"])
        upper_shadow = float(last["high"]) - max(float(last["open"]), float(last["close"]))
        if total_range <= 0:
            return False
        return bool(lower_shadow >= body * 2 and upper_shadow <= total_range * 0.25)
