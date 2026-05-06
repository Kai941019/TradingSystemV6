"""Layered scanner scoring with wide hard filters, tiered score boosts, and separate triggers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .config import BreakoutConfig, ExecutionConfig, PullbackConfig, RankingConfig, RiskConfig, SMCConfig, TrendConfig
from .entry_trigger_engine import EntryTriggerEngine
from .exit_engine import ExitEngine
from .indicators import adx, anchored_vwap, atr, sma, slope_pct, validate_ohlcv_columns
from .trend_filter import TrendState, classify_trend


@dataclass(slots=True)
class WaveLevels:
    swing_low_idx: int | None
    swing_high_idx: int | None
    swing_low: float | None
    swing_high: float | None
    fib_050: float | None
    fib_0618: float | None
    fib_0786: float | None
    avwap: float | None
    poc: float | None
    breakout_support: float | None


class StrategyScorer:
    def __init__(
        self,
        trend_config: TrendConfig,
        pullback_config: PullbackConfig,
        breakout_config: BreakoutConfig,
        ranking_config: RankingConfig,
        execution_config: ExecutionConfig,
        smc_config: SMCConfig,
        risk_config: RiskConfig,
    ):
        self.trend_config = trend_config
        self.pullback_config = pullback_config
        self.breakout_config = breakout_config
        self.ranking_config = ranking_config
        self.execution_config = execution_config
        self.smc_config = smc_config
        self.risk_config = risk_config
        self.trigger_engine = EntryTriggerEngine(pullback_config, breakout_config, smc_config, execution_config)
        self.exit_engine = ExitEngine(risk_config)
        self._pullback_funnel: Counter[str] = Counter()
        self._breakout_funnel: Counter[str] = Counter()

    def reset_debug_state(self) -> None:
        self._pullback_funnel = Counter()
        self._breakout_funnel = Counter()

    def get_pullback_funnel_debug(self) -> dict[str, int]:
        return {
            "after_trend_filter_count": int(self._pullback_funnel.get("after_trend_filter_count", 0)),
            "after_pullback_depth_count": int(self._pullback_funnel.get("after_pullback_depth_count", 0)),
            "after_support_count": int(self._pullback_funnel.get("after_support_count", 0)),
            "after_volume_contracting_count": int(self._pullback_funnel.get("after_volume_contracting_count", 0)),
            "after_candidate_layer_count": int(self._pullback_funnel.get("after_candidate_layer_count", 0)),
            "after_reversal_count": int(self._pullback_funnel.get("after_reversal_count", 0)),
            "after_trigger_volume_count": int(self._pullback_funnel.get("after_trigger_volume_count", 0)),
            "after_trigger_layer_count": int(self._pullback_funnel.get("after_trigger_layer_count", 0)),
            "after_score_threshold_count": int(self._pullback_funnel.get("after_score_threshold_count", 0)),
        }

    def get_breakout_funnel_debug(self) -> dict[str, int]:
        return {
            "after_box_detection_count": int(self._breakout_funnel.get("after_box_detection_count", 0)),
            "after_close_near_top_count": int(self._breakout_funnel.get("after_close_near_top_count", 0)),
            "after_breakout_volume_count": int(self._breakout_funnel.get("after_breakout_volume_count", 0)),
            "after_upper_shadow_filter_count": int(self._breakout_funnel.get("after_upper_shadow_filter_count", 0)),
            "after_confirmed_count": int(self._breakout_funnel.get("after_confirmed_count", 0)),
            "after_retest_ready_count": int(self._breakout_funnel.get("after_retest_ready_count", 0)),
            "after_score_threshold_count": int(self._breakout_funnel.get("after_score_threshold_count", 0)),
        }

    def explain_pullback_failure(self, df: pd.DataFrame, symbol: str, market_regime: dict | None = None) -> dict:
        return self.analyze_pullback(df, symbol, market_regime=market_regime)

    def explain_breakout_failure(self, df: pd.DataFrame, symbol: str, market_regime: dict | None = None) -> dict:
        return self.analyze_breakout(df, symbol, market_regime=market_regime)

    def explain_pullback_scoring(self, df: pd.DataFrame, symbol: str, market_regime: dict | None = None) -> dict:
        return self.analyze_pullback(df, symbol, market_regime=market_regime)

    def explain_breakout_scoring(self, df: pd.DataFrame, symbol: str, market_regime: dict | None = None) -> dict:
        return self.analyze_breakout(df, symbol, market_regime=market_regime)

    def analyze_pullback(self, df: pd.DataFrame, symbol: str, market_regime: dict | None = None) -> dict:
        working = self._prepare_dataframe(df)
        market_regime = market_regime or self._default_market_regime()
        result = self._base_payload(symbol, "pullback", "candidate")
        if len(working) < max(self.trend_config.ma_mid, self.pullback_config.pullback_lookback, self.trend_config.adx_period + 5):
            result["failed_conditions"] = ["insufficient_history"]
            return result

        wave = self._compute_wave_levels(working)
        hard = self._evaluate_pullback_hard_filter(working, wave)
        result["partial_scores"]["hard_filter"] = hard["score"]
        if not hard["pass"]:
            result["failed_conditions"] = hard["failed_conditions"]
            result["flags"] = hard["flags"]
            return result
        self._pullback_funnel["after_trend_filter_count"] += 1

        depth = self._evaluate_pullback_depth(working, wave)
        if not depth["pass"]:
            result["failed_conditions"] = depth["failed_conditions"]
            result["flags"] = {"pullback_mode": depth["mode"]}
            return result
        self._pullback_funnel["after_pullback_depth_count"] += 1

        support = self._evaluate_support(working, wave)
        if not support["pass"]:
            result["failed_conditions"] = support["failed_conditions"]
            result["flags"] = {"support_hits": support["hits"]}
            return result
        self._pullback_funnel["after_support_count"] += 1

        volume = self._evaluate_pullback_volume(working)
        if volume["pass"]:
            self._pullback_funnel["after_volume_contracting_count"] += 1
        self._pullback_funnel["after_candidate_layer_count"] += 1

        tiers = self._score_pullback_tiers(working, wave, support, volume)
        trigger = self.trigger_engine.evaluate_pullback_trigger(working)
        self._update_pullback_trigger_funnel(trigger)
        total_score = self._combine_tier_scores(tiers["tier_scores"])
        if total_score >= self.ranking_config.score_threshold:
            self._pullback_funnel["after_score_threshold_count"] += 1

        entry_price = float(working.iloc[-1]["close"])
        stop_plan = self.exit_engine.initial_stop(
            entry_price,
            structure_low=wave.swing_low,
            reversal_low=float(working.iloc[-1]["low"]),
            atr=self._safe_float(working.iloc[-1].get("atr14")),
        )
        tp_plan = self.exit_engine.take_profit_plan(entry_price, float(stop_plan["primary_stop"]), prior_high=wave.swing_high)
        trailing = self.exit_engine.trailing_exit_state(working, len(working) - 1)

        action_state = trigger["action_state"]
        state = action_state
        trigger_state = {
            "triggered": trigger["trigger_pass"],
            "action_state": action_state,
        }
        display_priority = total_score + (self.ranking_config.display_priority_trigger_bonus if trigger["trigger_pass"] else 0.0)

        component_scores = {
            "hard_filter": hard["score"],
            **tiers["component_scores"],
            **self._prefixed_trigger_scores(trigger["component_scores"]),
        }
        return {
            "symbol": symbol,
            "setup_type": "pullback",
            "state": state,
            "hard_filter_pass": True,
            "candidate_pass": True,
            "trigger_pass": trigger["trigger_pass"],
            "total_score": total_score,
            "candidate_score": total_score,
            "trigger_score": trigger["trigger_score"],
            "tier_scores": tiers["tier_scores"],
            "component_scores": component_scores,
            "partial_scores": component_scores,
            "tier_hits": tiers["tier_hits"],
            "trigger_state": trigger_state,
            "trigger_flags": trigger["flags"],
            "action_state": action_state,
            "display_priority": round(display_priority, 2),
            "failed_conditions": [] if trigger["trigger_pass"] else trigger["failed_conditions"],
            "flags": {
                **hard["flags"],
                "pullback_mode": depth["mode"],
                "support_hits": support["hits"],
                **tiers["flags"],
            },
            "entry_zone_hint": self._pullback_entry_hint(wave, support["hits"]),
            "stop_hint": f"{float(stop_plan['primary_stop']):.2f}",
            "risk_note": stop_plan["risk_note"],
            "stop_quality": stop_plan["stop_quality"],
            "risk": stop_plan,
            "exit_plan": tp_plan | trailing,
            "pullback_pct": depth["pullback_pct"],
            "retracement": depth["retracement"],
            "metadata": {
                "market_state": market_regime["market_state"],
                "support_hits": ",".join(support["hits"]),
                "missing_trigger_conditions": ",".join(trigger["failed_conditions"]),
            },
        }

    def analyze_breakout(self, df: pd.DataFrame, symbol: str, market_regime: dict | None = None) -> dict:
        working = self._prepare_dataframe(df)
        market_regime = market_regime or self._default_market_regime()
        result = self._base_payload(symbol, "breakout", "candidate")
        if len(working) < max(self.trend_config.ma_mid, self.breakout_config.breakout_box_max_days + 5, self.trend_config.adx_period + 5):
            result["failed_conditions"] = ["insufficient_history"]
            return result

        box = self._detect_breakout_box(working)
        hard = self._evaluate_breakout_hard_filter(working, box)
        result["partial_scores"]["hard_filter"] = hard["score"]
        if not hard["pass"]:
            result["failed_conditions"] = hard["failed_conditions"]
            result["flags"] = hard["flags"]
            return result
        if box["box_start_idx"] is None and hard["flags"].get("momentum_expansion"):
            rolling_high = float(pd.to_numeric(working["high"], errors="coerce").shift(1).tail(60).max())
            rolling_low = float(pd.to_numeric(working["low"], errors="coerce").shift(1).tail(60).min())
            box = {
                "box_start_idx": max(0, len(working) - 61),
                "box_end_idx": len(working) - 2,
                "box_days": min(60, len(working) - 1),
                "box_high": rolling_high,
                "box_low": rolling_low,
                "box_width_pct": round((rolling_high - rolling_low) / max(rolling_high, 1e-6), 4),
            }
        self._breakout_funnel["after_box_detection_count"] += 1
        self._breakout_funnel["after_close_near_top_count"] += 1

        pre_tension = self._evaluate_breakout_pre_tension(working, box)
        if pre_tension["pass"]:
            self._breakout_funnel["after_breakout_volume_count"] += 1

        tiers = self._score_breakout_tiers(working, box, pre_tension)
        trigger = self.trigger_engine.evaluate_breakout_trigger(working, breakout_level=float(box["box_high"]))
        self._update_breakout_trigger_funnel(trigger)
        total_score = round(self._combine_tier_scores(tiers["tier_scores"]) * market_regime["score_weight_breakout"], 2)
        if total_score >= self.ranking_config.score_threshold:
            self._breakout_funnel["after_score_threshold_count"] += 1

        entry_price = max(float(working.iloc[-1]["close"]), float(box["box_high"]))
        stop_plan = self.exit_engine.initial_stop(
            entry_price,
            structure_low=float(box["box_low"]),
            reversal_low=float(working.iloc[-1]["low"]),
            atr=self._safe_float(working.iloc[-1].get("atr14")),
        )
        tp_plan = self.exit_engine.take_profit_plan(entry_price, float(stop_plan["primary_stop"]), prior_high=None)
        trailing = self.exit_engine.trailing_exit_state(working, len(working) - 1)

        state = trigger["state"]
        trigger_state = {
            "triggered": trigger["trigger_pass"],
            "action_state": trigger["action_state"],
            "confirmed": trigger["confirmed_pass"],
            "retest_ready": trigger["retest_pass"],
        }
        display_priority = total_score + (self.ranking_config.display_priority_trigger_bonus if trigger["trigger_pass"] else 0.0)
        component_scores = {
            "hard_filter": hard["score"],
            **tiers["component_scores"],
            **self._prefixed_trigger_scores(trigger["component_scores"]),
        }
        return {
            "symbol": symbol,
            "setup_type": "breakout",
            "state": state,
            "hard_filter_pass": True,
            "candidate_pass": True,
            "trigger_pass": trigger["trigger_pass"],
            "confirmed_pass": trigger["confirmed_pass"],
            "retest_pass": trigger["retest_pass"],
            "total_score": total_score,
            "candidate_score": total_score,
            "trigger_score": trigger["trigger_score"],
            "confirmation_score": trigger["confirmation_score"],
            "retest_score": trigger["retest_score"],
            "tier_scores": tiers["tier_scores"],
            "component_scores": component_scores,
            "partial_scores": component_scores,
            "tier_hits": tiers["tier_hits"],
            "trigger_state": trigger_state,
            "trigger_flags": trigger["flags"],
            "action_state": trigger["action_state"],
            "display_priority": round(display_priority, 2),
            "failed_conditions": [] if trigger["trigger_pass"] else trigger["failed_conditions"],
            "flags": {
                **hard["flags"],
                **tiers["flags"],
            },
            "entry_zone_hint": f"box_top={float(box['box_high']):.2f}",
            "stop_hint": f"{float(stop_plan['primary_stop']):.2f}",
            "risk_note": stop_plan["risk_note"],
            "stop_quality": stop_plan["stop_quality"],
            "risk": stop_plan,
            "exit_plan": tp_plan | trailing,
            "box_high": box["box_high"],
            "box_low": box["box_low"],
            "box_days": box["box_days"],
            "metadata": {
                "market_state": market_regime["market_state"],
                "box_width_pct": box["box_width_pct"],
                "missing_trigger_conditions": ",".join(trigger["failed_conditions"]),
            },
        }

    def build_watchlists(
        self,
        pullback_results: list[dict],
        breakout_results: list[dict],
        market_regime: dict,
        top_n: int | None = None,
    ) -> dict:
        top_n = top_n or self.ranking_config.watchlist_top_n
        effective_top_n = max(1, math.ceil(top_n * market_regime["watchlist_size_multiplier"]))
        pullback_threshold_debug = self._build_threshold_debug(pullback_results)
        breakout_threshold_debug = self._build_threshold_debug(breakout_results)

        eligible_pullback = [item for item in pullback_results if item["total_score"] >= pullback_threshold_debug["effective_threshold"]]
        eligible_breakout = [item for item in breakout_results if item["total_score"] >= breakout_threshold_debug["effective_threshold"]]
        if not market_regime["allow_breakout"]:
            eligible_breakout = []
        if not eligible_pullback:
            eligible_pullback = sorted(pullback_results, key=lambda item: (-float(item.get("total_score", 0.0)), str(item.get("symbol", ""))))[:effective_top_n]
        if not eligible_breakout and market_regime["allow_breakout"]:
            eligible_breakout = sorted(breakout_results, key=lambda item: (-float(item.get("total_score", 0.0)), str(item.get("symbol", ""))))[:effective_top_n]

        pullback_watchlist = self._build_diversified_watchlist(eligible_pullback, effective_top_n)
        breakout_watchlist = self._build_diversified_watchlist(eligible_breakout, effective_top_n)
        pullback_triggered_today = [item for item in pullback_watchlist if item.get("trigger_state", {}).get("triggered")]
        breakout_triggered_today = [item for item in breakout_watchlist if item.get("trigger_state", {}).get("triggered")]
        both = sorted({str(item["symbol"]) for item in pullback_watchlist} & {str(item["symbol"]) for item in breakout_watchlist})
        return {
            "pullback_watchlist": pullback_watchlist,
            "breakout_watchlist": breakout_watchlist,
            "pullback_triggered_today": pullback_triggered_today,
            "breakout_triggered_today": breakout_triggered_today,
            "summary": {
                "market_state": market_regime["market_state"],
                "risk_multiplier": market_regime["risk_multiplier"],
                "watchlist_size_multiplier": market_regime["watchlist_size_multiplier"],
                "effective_watchlist_size": effective_top_n,
                "breakout_enabled": market_regime["allow_breakout"],
                "symbols_appearing_in_both_lists": both,
                "pullback_watchlist_vs_triggered_gap": len(pullback_watchlist) - len(pullback_triggered_today),
                "breakout_watchlist_vs_triggered_gap": len(breakout_watchlist) - len(breakout_triggered_today),
                "pullback_threshold_debug": pullback_threshold_debug,
                "breakout_threshold_debug": breakout_threshold_debug,
            },
        }

    def summarize_scoring_debug(self, pullback_results: list[dict], breakout_results: list[dict]) -> dict:
        return {
            "pullback_score_distribution": self._score_distribution(pullback_results),
            "breakout_score_distribution": self._score_distribution(breakout_results),
            "pullback_score_stats": self._score_stats(pullback_results),
            "breakout_score_stats": self._score_stats(breakout_results),
            "trigger_hit_counts": {
                "pullback_triggered": sum(1 for item in pullback_results if item.get("trigger_state", {}).get("triggered")),
                "breakout_triggered": sum(1 for item in breakout_results if item.get("trigger_state", {}).get("triggered")),
            },
        }

    def _base_payload(self, symbol: str, setup_type: str, state: str) -> dict:
        return {
            "symbol": symbol,
            "setup_type": setup_type,
            "state": state,
            "hard_filter_pass": False,
            "candidate_pass": False,
            "trigger_pass": False,
            "total_score": 0.0,
            "component_scores": {},
            "partial_scores": {},
            "tier_scores": {"tier1": 0.0, "tier2": 0.0, "tier3": 0.0},
            "tier_hits": {"tier1": [], "tier2": [], "tier3": []},
            "trigger_state": {"triggered": False, "action_state": state},
            "trigger_flags": {},
            "failed_conditions": [],
            "flags": {},
            "entry_zone_hint": None,
            "stop_hint": None,
            "risk_note": None,
            "display_priority": 0.0,
        }

    @staticmethod
    def _prefixed_trigger_scores(component_scores: dict[str, float]) -> dict[str, float]:
        return {f"trigger_{name}": score for name, score in component_scores.items()}

    def _default_market_regime(self) -> dict:
        return {
            "market_state": "neutral",
            "score_weight_breakout": 1.0,
            "allow_breakout": True,
            "risk_multiplier": 1.0,
            "watchlist_size_multiplier": 1.0,
        }

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        validate_ohlcv_columns(df)
        working = df.copy().reset_index(drop=True)
        if "ma10" not in working.columns:
            working["ma10"] = sma(working["close"], self.trend_config.ma_fast)
        if "ma20" not in working.columns:
            working["ma20"] = sma(working["close"], self.trend_config.ma_short)
        if "ma60" not in working.columns:
            working["ma60"] = sma(working["close"], self.trend_config.ma_mid)
        if "ma200" not in working.columns:
            working["ma200"] = sma(working["close"], self.trend_config.ma_long)
        if "ma20_slope" not in working.columns:
            working["ma20_slope"] = slope_pct(working["ma20"], self.trend_config.ma_slope_lookback)
        if "ma60_slope" not in working.columns:
            working["ma60_slope"] = slope_pct(working["ma60"], self.trend_config.ma_slope_lookback)
        if "atr14" not in working.columns:
            working["atr14"] = atr(working, self.risk_config.atr_period)
        if "adx14" not in working.columns or "plus_di14" not in working.columns or "minus_di14" not in working.columns:
            adx_line, plus_di, minus_di = adx(working, self.trend_config.adx_period)
            working["adx14"] = adx_line
            working["plus_di14"] = plus_di
            working["minus_di14"] = minus_di
        if "turnover" not in working.columns:
            working["turnover"] = working["close"] * working["volume"]
        if "avg_turnover_20" not in working.columns:
            working["avg_turnover_20"] = working["turnover"].rolling(20, min_periods=1).mean()
        if "avg_turnover_5" not in working.columns:
            working["avg_turnover_5"] = working["turnover"].rolling(5, min_periods=1).mean()
        return working

    def _evaluate_pullback_hard_filter(self, df: pd.DataFrame, wave: WaveLevels) -> dict:
        last = df.iloc[-1]
        close = float(last["close"])
        ma20 = self._safe_float(last.get("ma20"))
        ma60 = self._safe_float(last.get("ma60"))
        adx_value = self._safe_float(last.get("adx14")) or 0.0
        slope = self._safe_float(last.get("ma20_slope"))
        flags = {
            "above_swing_low": bool(wave.swing_low is not None and close >= wave.swing_low * 0.98),
            "ma_stack_loose": bool(ma20 is not None and ma60 is not None and ma20 >= ma60 * 0.96),
            "ma20_not_broken": bool(ma20 is not None and close >= ma20 * 0.93),
            "adx_background_ok": (not self.trend_config.require_adx_for_pullback) or adx_value >= self.trend_config.adx_hard_floor,
        }
        trend_class = classify_trend(df, self.trend_config)
        ma60_slope_value = self._safe_float(last.get("ma60_slope"))
        pullback_structure_ok = (
            trend_class.get("trend_state") == TrendState.PULLBACK.value
            and ma60 is not None
            and close >= ma60 * 0.95
            and ma60_slope_value is not None
            and ma60_slope_value >= 0
        )
        failed = []
        if not flags["above_swing_low"]:
            failed.append("swing_low_broken")
        if not (flags["ma_stack_loose"] or flags["ma20_not_broken"] or pullback_structure_ok):
            failed.append("trend_structure_damaged")
        if not flags["adx_background_ok"]:
            failed.append("adx_extremely_weak")
        if slope is not None and slope < -0.03:
            failed.append("ma20_slope_collapsing")
        score = 12.0 + (2.0 if adx_value >= self.trend_config.adx_trend_threshold else 0.0)
        return {"pass": not failed, "failed_conditions": failed, "score": round(score, 2), "flags": flags}

    def _evaluate_breakout_hard_filter(self, df: pd.DataFrame, box: dict[str, int | float | None]) -> dict:
        if box["box_start_idx"] is None:
            momentum = self._detect_momentum_expansion(df)
            if momentum["pass"]:
                return {
                    "pass": True,
                    "failed_conditions": [],
                    "score": 10.0,
                    "flags": {"momentum_expansion": True, **momentum["flags"]},
                }
            return {"pass": False, "failed_conditions": ["box_not_detected", *momentum["failed_conditions"]], "score": 0.0, "flags": momentum["flags"]}
        last = df.iloc[-1]
        close = float(last["close"])
        ma20 = self._safe_float(last.get("ma20"))
        ma60 = self._safe_float(last.get("ma60"))
        adx_value = self._safe_float(last.get("adx14")) or 0.0
        close_near_top = self._near_pct(close, float(box["box_high"])) <= self.breakout_config.breakout_close_to_top_max * 1.5
        width_ok = float(box["box_width_pct"]) <= self.breakout_config.candidate_tight_range_threshold
        flags = {
            "box_detected": True,
            "close_near_top": close_near_top,
            "width_ok": width_ok,
            "trend_background_ok": bool(ma20 is not None and ma60 is not None and ma20 >= ma60 * 0.95 and close >= ma20 * 0.95),
            "adx_background_ok": (not self.trend_config.require_adx_for_breakout) or adx_value >= self.trend_config.adx_hard_floor,
        }
        failed = []
        if not flags["close_near_top"]:
            failed.append("close_not_near_box_top")
        if not flags["width_ok"]:
            failed.append("box_too_wide")
        if not flags["trend_background_ok"]:
            failed.append("breakout_trend_background_weak")
        if not flags["adx_background_ok"]:
            failed.append("adx_extremely_weak")
        score = 12.0 + (2.0 if close_near_top else 0.0)
        return {"pass": not failed, "failed_conditions": failed, "score": round(score, 2), "flags": flags}

    def _evaluate_pullback_depth(self, df: pd.DataFrame, wave: WaveLevels) -> dict:
        close = float(df.iloc[-1]["close"])
        pullback_pct = (float(wave.swing_high) - close) / max(float(wave.swing_high), 1e-6)
        retracement = self._fib_retracement(df, wave)
        shallow_ok = self.pullback_config.shallow_pullback_min_pct <= pullback_pct <= self.pullback_config.shallow_pullback_max_pct
        retracement_ok = retracement is not None and self.pullback_config.retracement_pullback_min <= retracement <= self.pullback_config.retracement_pullback_deep_max
        if retracement is not None and retracement > self.pullback_config.retracement_pullback_deep_max and retracement <= 1.0:
            return {
                "pass": True,
                "score": 0.0,
                "failed_conditions": [],
                "mode": "deep_retracement",
                "pullback_pct": round(pullback_pct, 4),
                "retracement": round(retracement, 4),
            }
        if not shallow_ok and not retracement_ok:
            return {
                "pass": False,
                "score": 0.0,
                "failed_conditions": ["pullback_depth_out_of_range"],
                "mode": "none",
                "pullback_pct": round(pullback_pct, 4),
                "retracement": round(retracement, 4) if retracement is not None else None,
            }
        mode = "shallow" if shallow_ok else "retracement"
        return {
            "pass": True,
            "score": 0.0,
            "failed_conditions": [],
            "mode": mode,
            "pullback_pct": round(pullback_pct, 4),
            "retracement": round(retracement, 4) if retracement is not None else None,
        }

    def _evaluate_support(self, df: pd.DataFrame, wave: WaveLevels) -> dict:
        close = float(df.iloc[-1]["close"])
        ma10 = self._safe_float(df.iloc[-1].get("ma10"))
        ma20 = self._safe_float(df.iloc[-1].get("ma20"))
        support_checks = {
            "ma": min(filter(lambda x: x is not None, [self._near_pct(close, ma10) if ma10 else None, self._near_pct(close, ma20) if ma20 else None]), default=float("inf")),
            "avwap": self._near_pct(close, wave.avwap),
            "breakout_support": self._near_pct(close, wave.breakout_support),
            "fib": min([self._near_pct(close, level) for level in [wave.fib_050, wave.fib_0618, wave.fib_0786] if level is not None] or [float("inf")]),
            "poc": self._near_pct(close, wave.poc),
        }
        thresholds = {
            "ma": self.pullback_config.support_band_pct_ma,
            "avwap": self.pullback_config.support_band_pct_avwap,
            "breakout_support": self.pullback_config.support_band_pct_breakout,
            "fib": self.pullback_config.support_band_pct_fib,
            "poc": self.pullback_config.support_band_pct_poc,
        }
        hits = [name for name, distance in support_checks.items() if distance <= thresholds[name]]
        return {
            "pass": bool(hits) if self.pullback_config.candidate_require_any_support else True,
            "failed_conditions": [] if hits or not self.pullback_config.candidate_require_any_support else ["no_primary_support"],
            "hits": hits,
            "distances": support_checks,
        }

    def _evaluate_pullback_volume(self, df: pd.DataFrame) -> dict:
        baseline = float(df.iloc[max(0, len(df) - 11) : -1]["volume"].mean()) if len(df) > 1 else 0.0
        if baseline <= 0:
            return {"pass": False, "ratio": None}
        ratio = float(df.iloc[-1]["volume"]) / baseline
        return {"pass": ratio <= self.pullback_config.pullback_volume_ratio_max, "ratio": round(ratio, 4)}

    def _detect_breakout_box(self, df: pd.DataFrame) -> dict[str, int | float | None]:
        last_idx = len(df) - 1
        for box_days in range(self.breakout_config.breakout_box_max_days, self.breakout_config.breakout_box_min_days - 1, -1):
            box_start = last_idx - box_days
            box_end = last_idx - 1
            if box_start < 0 or box_start >= box_end:
                continue
            box_slice = df.iloc[box_start : box_end + 1]
            box_high = float(box_slice["high"].max())
            box_low = float(box_slice["low"].min())
            width_pct = (box_high - box_low) / max(box_high, 1e-6)
            if width_pct <= self.breakout_config.candidate_tight_range_threshold:
                return {
                    "box_start_idx": box_start,
                    "box_end_idx": box_end,
                    "box_days": box_days,
                    "box_high": box_high,
                    "box_low": box_low,
                    "box_width_pct": round(width_pct, 4),
                }
        return {"box_start_idx": None, "box_end_idx": None, "box_days": None, "box_high": None, "box_low": None, "box_width_pct": None}

    def _detect_momentum_expansion(self, df: pd.DataFrame) -> dict:
        if len(df) < max(60, self.trend_config.ma_short + self.trend_config.ma_slope_lookback + 1):
            return {"pass": False, "failed_conditions": ["insufficient_momentum_history"], "flags": {}}
        last = df.iloc[-1]
        close = self._safe_float(last.get("close"))
        ma20 = self._safe_float(last.get("ma20"))
        ma20_slope = self._safe_float(last.get("ma20_slope"))
        rolling_high_60d = float(pd.to_numeric(df["high"], errors="coerce").tail(60).max())
        avg_turnover_5 = self._safe_float(last.get("avg_turnover_5"))
        avg_turnover_20 = self._safe_float(last.get("avg_turnover_20"))
        flags = {
            "near_60d_high": bool(close is not None and close >= rolling_high_60d * 0.97),
            "turnover_expanding": bool(avg_turnover_5 is not None and avg_turnover_20 is not None and avg_turnover_5 >= avg_turnover_20 * 1.2),
            "above_ma20": bool(close is not None and ma20 is not None and close > ma20),
            "ma20_slope_positive": bool(ma20_slope is not None and ma20_slope > 0),
        }
        failed = [name for name, passed in flags.items() if not passed]
        return {"pass": not failed, "failed_conditions": failed, "flags": flags}

    def _evaluate_breakout_pre_tension(self, df: pd.DataFrame, box: dict) -> dict:
        box_start = int(box["box_start_idx"])
        box_end = int(box["box_end_idx"])
        box_slice = df.iloc[box_start : box_end + 1]
        pre_slice = df.iloc[max(0, box_start - 10) : box_start]
        if pre_slice.empty:
            return {"pass": False, "volume_ratio": None, "tight_structure": False}
        ratio = float(box_slice["volume"].mean()) / max(float(pre_slice["volume"].mean()), 1e-6)
        return {
            "pass": ratio <= self.breakout_config.breakout_pre_volume_ratio_max,
            "volume_ratio": round(ratio, 4),
            "tight_structure": float(box["box_width_pct"]) <= self.breakout_config.ideal_tight_range_threshold,
        }

    def _score_pullback_tiers(self, df: pd.DataFrame, wave: WaveLevels, support: dict, volume: dict) -> dict:
        retracement = self._fib_retracement(df, wave)
        close = float(df.iloc[-1]["close"])
        tier_hits = {"tier1": [], "tier2": [], "tier3": []}
        component_scores: dict[str, float] = {}
        flags: dict[str, bool] = {}

        near_avwap = self._near_pct(close, wave.avwap) <= self.pullback_config.support_band_pct_avwap if wave.avwap else False
        near_breakout = self._near_pct(close, wave.breakout_support) <= self.pullback_config.support_band_pct_breakout if wave.breakout_support else False
        near_poc = self._near_pct(close, wave.poc) <= self.pullback_config.support_band_pct_poc if wave.poc else False
        in_golden = retracement is not None and self.pullback_config.fib_golden_min <= retracement <= self.pullback_config.fib_golden_max
        in_ote = retracement is not None and self.pullback_config.fib_golden_max < retracement <= self.pullback_config.retracement_pullback_deep_max

        if in_golden and near_avwap:
            tier_hits["tier1"].append("fib_golden_plus_avwap")
            component_scores["fib_golden_plus_avwap"] = 10.0
        if in_golden and near_breakout:
            tier_hits["tier1"].append("fib_golden_plus_breakout_support")
            component_scores["fib_golden_plus_breakout_support"] = 9.0
        if sum([near_avwap, near_poc, near_breakout]) >= 2:
            tier_hits["tier1"].append("multi_support_confluence")
            component_scores["multi_support_confluence"] = 8.0

        if in_ote:
            tier_hits["tier2"].append("ote_zone")
            component_scores["ote_zone"] = 6.0
        if self._has_bullish_fvg(df):
            tier_hits["tier2"].append("bullish_fvg")
            component_scores["bullish_fvg"] = 5.0
        if near_poc:
            tier_hits["tier2"].append("poc_support")
            component_scores["poc_support"] = 4.0

        if volume["pass"]:
            tier_hits["tier3"].append("volume_contraction")
            component_scores["volume_contraction"] = 3.0
        if self._safe_float(df.iloc[-1].get("adx14")) and float(df.iloc[-1]["adx14"]) >= self.trend_config.adx_strong_trend_threshold:
            tier_hits["tier3"].append("adx_strong_bonus")
            component_scores["adx_strong_bonus"] = 2.0
        if len(support["hits"]) >= 1:
            tier_hits["tier3"].append("primary_support_present")
            component_scores["primary_support_present"] = 2.0

        tier_scores = self._weighted_tier_scores(tier_hits, component_scores)
        flags["tier1_hit"] = bool(tier_hits["tier1"])
        flags["tier2_hit"] = bool(tier_hits["tier2"])
        flags["tier3_hit"] = bool(tier_hits["tier3"])
        return {"tier_scores": tier_scores, "tier_hits": tier_hits, "component_scores": component_scores, "flags": flags}

    def _score_breakout_tiers(self, df: pd.DataFrame, box: dict, pre_tension: dict) -> dict:
        tier_hits = {"tier1": [], "tier2": [], "tier3": []}
        component_scores: dict[str, float] = {}
        flags: dict[str, bool] = {}

        if float(box["box_width_pct"]) <= self.breakout_config.ideal_tight_range_threshold and pre_tension["pass"]:
            tier_hits["tier1"].append("tight_box_plus_pre_tension")
            component_scores["tight_box_plus_pre_tension"] = 10.0
        if pre_tension["tight_structure"]:
            tier_hits["tier1"].append("tight_structure")
            component_scores["tight_structure"] = 7.0

        if self._has_bullish_fvg(df):
            tier_hits["tier2"].append("bullish_fvg")
            component_scores["bullish_fvg"] = 5.0
        if pre_tension["pass"]:
            tier_hits["tier2"].append("pre_tension")
            component_scores["pre_tension"] = 5.0

        if pre_tension["tight_structure"]:
            tier_hits["tier3"].append("tight_box_quality")
            component_scores["tight_box_quality"] = 3.0
        if self._upper_shadow_ratio(df.iloc[-1]) <= self.breakout_config.upper_shadow_max_ratio:
            tier_hits["tier3"].append("upper_shadow_quality")
            component_scores["upper_shadow_quality"] = 2.0
        if self._micro_bos(df):
            tier_hits["tier3"].append("micro_bos_bonus")
            component_scores["micro_bos_bonus"] = 2.0

        tier_scores = self._weighted_tier_scores(tier_hits, component_scores)
        flags["tier1_hit"] = bool(tier_hits["tier1"])
        flags["tier2_hit"] = bool(tier_hits["tier2"])
        flags["tier3_hit"] = bool(tier_hits["tier3"])
        return {"tier_scores": tier_scores, "tier_hits": tier_hits, "component_scores": component_scores, "flags": flags}

    def _weighted_tier_scores(self, tier_hits: dict[str, list[str]], component_scores: dict[str, float]) -> dict[str, float]:
        tier1_raw = sum(component_scores[name] for name in tier_hits["tier1"])
        tier2_raw = sum(component_scores[name] for name in tier_hits["tier2"])
        tier3_raw = sum(component_scores[name] for name in tier_hits["tier3"])
        return {
            "tier1": round(tier1_raw * self.ranking_config.tier1_weight, 2),
            "tier2": round(tier2_raw * self.ranking_config.tier2_weight, 2),
            "tier3": round(tier3_raw * self.ranking_config.tier3_weight, 2),
        }

    def _combine_tier_scores(self, tier_scores: dict[str, float]) -> float:
        return round(tier_scores["tier1"] + tier_scores["tier2"] + tier_scores["tier3"], 2)

    def _update_pullback_trigger_funnel(self, trigger: dict) -> None:
        if trigger["flags"].get("reversal_candle"):
            self._pullback_funnel["after_reversal_count"] += 1
        if trigger["flags"].get("trigger_volume"):
            self._pullback_funnel["after_trigger_volume_count"] += 1
        if trigger["trigger_pass"]:
            self._pullback_funnel["after_trigger_layer_count"] += 1

    def _update_breakout_trigger_funnel(self, trigger: dict) -> None:
        if trigger["flags"].get("upper_shadow_ok"):
            self._breakout_funnel["after_upper_shadow_filter_count"] += 1
        if trigger["confirmed_pass"]:
            self._breakout_funnel["after_confirmed_count"] += 1
        if trigger["retest_pass"]:
            self._breakout_funnel["after_retest_ready_count"] += 1

    def _build_diversified_watchlist(self, results: list[dict], top_n: int) -> list[dict]:
        sorted_results = sorted(
            results,
            key=lambda item: (-float(item.get("total_score", 0.0)), -float(item.get("display_priority", 0.0)), str(item.get("symbol", ""))),
        )
        sectors: Counter[str] = Counter()
        watchlist: list[dict] = []
        for item in sorted_results:
            sector = str(item.get("industry") or "Unknown")
            if sectors[sector] >= self.ranking_config.max_sector_names_in_watchlist:
                continue
            watchlist.append(item)
            sectors[sector] += 1
            if len(watchlist) >= top_n:
                break
        return watchlist

    def _score_distribution(self, results: list[dict]) -> dict[str, int]:
        buckets = {"80_plus": 0, "60_79": 0, "40_59": 0, "under_40": 0}
        for item in results:
            score = float(item.get("total_score", 0.0))
            if score >= 80:
                buckets["80_plus"] += 1
            elif score >= 60:
                buckets["60_79"] += 1
            elif score >= 40:
                buckets["40_59"] += 1
            else:
                buckets["under_40"] += 1
        return buckets

    def _score_stats(self, results: list[dict]) -> dict[str, float | int | None]:
        scores = [float(item.get("total_score", 0.0)) for item in results]
        if not scores:
            return {"count": 0, "min": None, "max": None, "mean": None}
        return {
            "count": len(scores),
            "min": round(min(scores), 2),
            "max": round(max(scores), 2),
            "mean": round(sum(scores) / len(scores), 2),
        }

    def _build_threshold_debug(self, results: list[dict]) -> dict[str, float | int | str | bool | None]:
        stats = self._score_stats(results)
        configured = float(self.ranking_config.score_threshold)
        if not stats["count"]:
            return {
                "configured_threshold": configured,
                "effective_threshold": configured,
                "threshold_mode": "configured",
                "rows_before_threshold": 0,
                "rows_after_configured_threshold": 0,
                "rows_after_effective_threshold": 0,
                "fallback_used": False,
                "min_score": None,
                "max_score": None,
                "mean_score": None,
            }
        min_score = float(stats["min"])
        max_score = float(stats["max"])
        mean_score = float(stats["mean"])
        effective = configured
        mode = "configured"
        fallback_used = False
        if configured > max_score:
            effective = round(max(1.0, max(mean_score, max_score * 0.6)), 2)
            mode = "adaptive_scale_fallback"
            fallback_used = True
        after_configured = sum(1 for item in results if float(item.get("total_score", 0.0)) >= configured)
        after_effective = sum(1 for item in results if float(item.get("total_score", 0.0)) >= effective)
        return {
            "configured_threshold": configured,
            "effective_threshold": effective,
            "threshold_mode": mode,
            "rows_before_threshold": len(results),
            "rows_after_configured_threshold": after_configured,
            "rows_after_effective_threshold": after_effective,
            "fallback_used": fallback_used,
            "min_score": min_score,
            "max_score": max_score,
            "mean_score": mean_score,
        }

    def _compute_wave_levels(self, df: pd.DataFrame) -> WaveLevels:
        swing_low_idx, swing_high_idx = self._find_swing_low_high(df)
        if swing_low_idx is None or swing_high_idx is None:
            return WaveLevels(None, None, None, None, None, None, None, None, None, None)
        swing_low = float(df.iloc[swing_low_idx]["low"])
        swing_high = float(df.iloc[swing_high_idx]["high"])
        if swing_high <= swing_low:
            return WaveLevels(None, None, None, None, None, None, None, None, None, None)
        fib_050 = swing_high - 0.5 * (swing_high - swing_low)
        fib_0618 = swing_high - 0.618 * (swing_high - swing_low)
        fib_0786 = swing_high - 0.786 * (swing_high - swing_low)
        avwap = self._safe_float(anchored_vwap(df, swing_low_idx).iloc[-1])
        poc = self._volume_profile_poc(df.iloc[swing_low_idx : swing_high_idx + 1])
        breakout_support = self._recent_swing_high(df.iloc[: len(df) - 1], self.pullback_config.pullback_lookback)
        return WaveLevels(swing_low_idx, swing_high_idx, swing_low, swing_high, fib_050, fib_0618, fib_0786, avwap, poc, breakout_support)

    def _find_swing_low_high(self, df: pd.DataFrame) -> tuple[int | None, int | None]:
        window = self.pullback_config.swing_window
        start_idx = max(window, len(df) - self.pullback_config.pullback_lookback - window)
        swing_low_idx: int | None = None
        swing_high_idx: int | None = None
        for idx in range(start_idx, len(df) - window):
            high_window = df["high"].iloc[idx - window : idx + window + 1]
            low_window = df["low"].iloc[idx - window : idx + window + 1]
            if float(df["low"].iloc[idx]) <= float(low_window.min()):
                swing_low_idx = idx
            if float(df["high"].iloc[idx]) >= float(high_window.max()):
                swing_high_idx = idx
        if swing_low_idx is not None and swing_high_idx is not None and swing_low_idx < swing_high_idx:
            return swing_low_idx, swing_high_idx
        return None, None

    def _fib_retracement(self, df: pd.DataFrame, wave: WaveLevels) -> float | None:
        if wave.swing_low is None or wave.swing_high is None or wave.swing_high <= wave.swing_low:
            return None
        close = float(df.iloc[-1]["close"])
        return float((wave.swing_high - close) / (wave.swing_high - wave.swing_low))

    def _pullback_entry_hint(self, wave: WaveLevels, support_hits: list[str]) -> str:
        levels = [value for value in [wave.fib_050, wave.fib_0618, wave.avwap, wave.poc] if value is not None]
        if not levels:
            return f"support_hits={','.join(support_hits) or 'none'}"
        return f"support_cluster={min(levels):.2f}-{max(levels):.2f}"

    def _has_bullish_fvg(self, df: pd.DataFrame) -> bool:
        if len(df) < 3 or not self.smc_config.enabled:
            return False
        first = df.iloc[-3]
        second = df.iloc[-2]
        last = df.iloc[-1]
        body_ratio = abs(float(second["close"]) - float(second["open"])) / max(float(second["high"]) - float(second["low"]), 1e-6)
        return bool(float(last["low"]) > float(first["high"]) and body_ratio >= self.smc_config.fvg_min_body_ratio)

    @staticmethod
    def _micro_bos(df: pd.DataFrame, lookback: int = 4) -> bool:
        if len(df) < lookback:
            return False
        prior_high = float(df["high"].iloc[-lookback:-1].max())
        return bool(float(df.iloc[-1]["close"]) > prior_high)

    @staticmethod
    def _upper_shadow_ratio(row: pd.Series) -> float:
        candle_range = float(row["high"]) - float(row["low"])
        if candle_range <= 0:
            return 0.0
        return (float(row["high"]) - float(row["close"])) / candle_range

    @staticmethod
    def _recent_swing_high(df: pd.DataFrame, lookback: int) -> float | None:
        if df.empty:
            return None
        return float(df["high"].iloc[max(0, len(df) - lookback) :].max())

    @staticmethod
    def _volume_profile_poc(wave: pd.DataFrame, bins: int = 24) -> float | None:
        if wave.empty:
            return None
        low = float(wave["low"].min())
        high = float(wave["high"].max())
        if high <= low:
            return float(wave.iloc[-1]["close"])
        typical = ((wave["high"] + wave["low"] + wave["close"]) / 3).to_numpy()
        volume = wave["volume"].to_numpy()
        edges = np.linspace(low, high, bins + 1)
        bucket_ids = np.clip(np.digitize(typical, edges) - 1, 0, bins - 1)
        bucket_volume = np.zeros(bins)
        for bucket, vol in zip(bucket_ids, volume):
            bucket_volume[bucket] += vol
        poc_bucket = int(bucket_volume.argmax())
        return float((edges[poc_bucket] + edges[poc_bucket + 1]) / 2)

    @staticmethod
    def _safe_float(value: object) -> float | None:
        if value is None or pd.isna(value):
            return None
        return float(value)

    @staticmethod
    def _near_pct(value: float, reference: float | None) -> float:
        if reference in (None, 0):
            return float("inf")
        return abs(value - float(reference)) / abs(float(reference))
