from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import ScannerConfig
from .exporter import export_csv, export_markdown, export_stage_csvs
from .indicators import add_indicators, slope_pct, validate_ohlcv_columns
from .position_sizing import build_trade_plan
from .signal_engine import evaluate_market_regime, evaluate_signal_state
from .scan_types import ScanResult


def prepare_symbol_dataframe(df: pd.DataFrame, cfg: ScannerConfig) -> pd.DataFrame:
    validate_ohlcv_columns(df)
    out = df.copy()
    out = out.sort_values("date").reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out = out.tail(cfg.history_days).reset_index(drop=True)
    if "turnover" not in out.columns:
        out["turnover"] = out["close"] * out["volume"]
    out = add_indicators(
        out,
        ma_fast=cfg.ma_fast,
        ma_short=cfg.ma_short,
        ma_mid=cfg.ma_mid,
        ma_long=cfg.ma_long,
        atr_period=cfg.atr_period,
    )
    out["avg_volume_5"] = out["volume"].rolling(5).mean()
    out["avg_volume_10"] = out["volume"].rolling(10).mean()
    out["avg_volume_20"] = out["volume"].rolling(20).mean()
    out["avg_turnover_20"] = out["turnover"].rolling(20).mean()
    out["ma20_slope_5"] = slope_pct(out["ma20"], cfg.ma_slope_lookback)
    return out


def _safe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _build_base_result(item: dict, df: pd.DataFrame, signal_state: dict) -> ScanResult:
    last = df.iloc[-1]
    swing_low = signal_state["swing_low"]
    market_state = signal_state["market_state"]

    return ScanResult(
        date=str(last["date"]),
        symbol=item["symbol"],
        name=item.get("name", item["symbol"]),
        market=item.get("market", "Unknown"),
        industry=item.get("industry", "Unknown"),
        theme_tags=tuple(item.get("theme_tags", ())),
        close=float(last["close"]),
        avg_volume_20=float(last["avg_volume_20"]),
        avg_turnover_20=float(last["avg_turnover_20"]),
        ma10=_safe_float(last["ma10"]),
        ma20=_safe_float(last["ma20"]),
        ma20_slope_5=_safe_float(last["ma20_slope_5"]),
        ma60=_safe_float(last["ma60"]),
        swing_low=swing_low.price if swing_low is not None else None,
        swing_high=signal_state["high60"],
        pullback_pct=None,
        distance_to_ma20_pct=None,
        is_red_k=signal_state["setup_type"] == "Pullback",
        breaks_prev_high=signal_state["trigger_pass"],
        volume_vs_avg10=signal_state["volume_vs_avg10"],
        atr14=_safe_float(last["atr14"]),
        entry=signal_state["entry"],
        stop=signal_state["stop"],
        risk_pct_to_stop=None,
        position_size=None,
        position_value=None,
        stage="universe_pass",
        notes="Passes industry and liquidity filters.",
        volume=_safe_float(last["volume"]),
        turnover=_safe_float(last["turnover"]),
        regime=signal_state["regime"],
        setup_type=signal_state["setup_type"],
        score=signal_state["score"],
        trend_score=signal_state["trend_score"],
        pullback_quality_score=signal_state["pullback_quality_score"],
        trigger_score=signal_state["trigger_score"],
        risk_reward_score=signal_state["risk_reward_score"],
        liquidity_score=signal_state["liquidity_score"],
        context_score=signal_state["context_score"],
        fib_retracement=None,
        avwap_distance_pct=None,
        history_rows=len(df),
        signal_date=signal_state["signal_date"],
        confirmation_date=signal_state["confirmation_date"],
        signal_low=signal_state["signal_low"],
        prev_low=signal_state["prev_low"],
        high60=signal_state["high60"],
        close_to_high60=signal_state["close_to_high60"],
        atr_ratio=signal_state["atr_ratio"],
        hard_stop=signal_state["hard_stop"],
        trailing_stop=signal_state["trailing_stop"],
        target_2r=signal_state["target_2r"],
        position_scale=0.0,
        market_regime=market_state["market_regime"],
        market_ma50=market_state["market_ma50"],
        market_ma200=market_state["market_ma200"],
        market_return_5d=market_state["market_return_5d"],
        sweep_pass=signal_state["setup_type"] == "Pullback",
        absorption_pass=signal_state["setup_type"] == "Breakout",
        trend_filter_pass=signal_state["trend_filter_pass"],
        failure_filter_pass=signal_state["trigger_pass"],
        low_position_pass=signal_state["low_position_pass"],
        volatility_pass=signal_state["volatility_pass"],
        trend_strength_pass=signal_state["trend_strength_pass"],
        setup_pass=signal_state["setup_pass"],
        trigger_pass=signal_state["trigger_pass"],
        metadata=signal_state["metadata"],
    )


def _position_scale_for_market(market_regime: str) -> float:
    if market_regime == "Bull":
        return 1.0
    if market_regime == "Unknown":
        return 0.5
    return 0.0


def evaluate_symbol(item: dict, cfg: ScannerConfig, market_state: dict | None = None) -> ScanResult | None:
    raw_df: pd.DataFrame = item["bars"]
    prepared = prepare_symbol_dataframe(raw_df, cfg)
    if len(prepared) < max(cfg.ma_long, cfg.breakout_box_max_days + cfg.volume_ratio_window):
        return None

    last = prepared.iloc[-1]
    avg_volume_20 = float(last["avg_volume_20"])
    avg_turnover_20 = float(last["avg_turnover_20"])
    if pd.isna(avg_volume_20) or pd.isna(avg_turnover_20):
        return None
    if avg_volume_20 < cfg.min_avg_volume_shares or avg_turnover_20 < cfg.min_avg_turnover:
        return None

    signal_state = evaluate_signal_state(prepared, cfg, market_state=market_state)
    result = _build_base_result(item, prepared, signal_state)
    result.position_scale = _position_scale_for_market(result.market_regime)

    if not signal_state["setup_pass"]:
        result.notes = "Filtered out: does not match the pullback or breakout setup rules."
        return result

    result.stage = "setup_ready"
    result.notes = "Passes setup filter. Waiting for trigger/entry conditions."

    if not signal_state["trigger_pass"]:
        return result

    if signal_state["veto_market"]:
        result.stage = "rejected_market_regime"
        result.notes = "Trigger passed, but the market regime filter is bearish."
        return result

    if result.score < cfg.score_threshold:
        result.notes = "Trigger passed, but the composite score is below threshold."
        return result

    if result.entry is None or result.stop is None:
        result.stage = "rejected_risk_too_wide"
        result.notes = "Trigger passed, but entry/stop could not be derived."
        return result

    trade_plan = build_trade_plan(result.entry, result.stop, cfg)
    if trade_plan is None:
        result.stage = "rejected_risk_too_wide"
        result.notes = "Trigger passed, but stop distance is wider than allowed risk."
        return result

    result.stage = "ready_to_trade"
    result.risk_pct_to_stop = trade_plan.risk_pct
    scaled_shares = int(trade_plan.shares * result.position_scale)
    result.position_size = (scaled_shares // cfg.lot_size) * cfg.lot_size
    result.position_value = (result.position_size or 0) * result.entry
    if not result.position_size:
        result.stage = "rejected_risk_too_wide"
        result.notes = "Trigger passed, but scaled position size rounds down to zero lots."
        return result
    result.notes = "Ready to trade: setup, trigger, entry, stop, and position sizing all pass."
    return result


def run_scan(universe_data: Iterable[dict], cfg: ScannerConfig | None = None, market_bars: pd.DataFrame | None = None) -> list[ScanResult]:
    cfg = cfg or ScannerConfig()
    results: list[ScanResult] = []
    prepared_market = prepare_symbol_dataframe(market_bars, cfg) if market_bars is not None and not market_bars.empty else None
    market_state = evaluate_market_regime(prepared_market, cfg)

    for item in universe_data:
        result = evaluate_symbol(item, cfg, market_state=market_state)
        if result is not None:
            results.append(result)

    stage_rank = {
        "ready_to_trade": 4,
        "rejected_risk_too_wide": 3,
        "rejected_market_regime": 2,
        "setup_ready": 1,
        "universe_pass": 0,
    }
    results.sort(key=lambda x: (stage_rank.get(x.stage, -1), x.score), reverse=True)
    return results


def save_watchlist(results: list[ScanResult], date_str: str, output_dir: str = "output/watchlists") -> None:
    base = Path(output_dir)
    export_csv(results, base / f"watchlist_{date_str}.csv")
    export_stage_csvs(results, base, date_str)
    export_markdown(results, base / f"watchlist_{date_str}.md", title=f"Post-Close Watchlist - {date_str}")
