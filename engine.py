from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import ScannerConfig
from .exporter import export_csv, export_markdown, export_stage_csvs
from .indicators import add_indicators, slope_pct, validate_ohlcv_columns
from .local_history_pipeline import (
    FeatureBuilder,
    FeatureReadinessCheck,
    HistoryCoverageChecker,
    HistoryDataLoader,
    build_local_history_scanner_input,
    scanner_input_to_candidates,
)
from .market_regime_engine import MarketRegimeEngine
from .position_sizing import build_trade_plan
from .signal_engine import evaluate_market_regime, evaluate_signal_state
from .scan_types import ScanResult
from .strategy_scoring import StrategyScorer
from .trend_filter import TrendFilter
from .universe_filter import UniverseFilter, debug_symbol_paths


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


def _json_ready(value):
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, pd.Series):
        return {str(key): _json_ready(item) for key, item in value.to_dict().items()}
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _latest_date_from_history_files(history_dir: str | Path) -> pd.Timestamp | None:
    latest: pd.Timestamp | None = None
    for path in sorted(Path(history_dir).glob("*.csv")):
        try:
            last_line = ""
            with path.open("r", encoding="utf-8-sig") as handle:
                for line in handle:
                    if line.strip():
                        last_line = line.strip()
            if not last_line or last_line.lower().startswith("date,"):
                continue
            date_text = last_line.split(",", 1)[0]
            date_value = pd.to_datetime(date_text, errors="coerce")
            if pd.isna(date_value):
                continue
            date_value = date_value.normalize()
            if latest is None or date_value > latest:
                latest = date_value
        except Exception:
            continue
    return latest


def build_debug_trace(symbol: str, cfg: ScannerConfig, history_dir: str | Path = "data/history") -> dict:
    normalized_symbol = str(symbol).strip()
    loader = HistoryDataLoader(history_dir)
    symbol_path = Path(history_dir) / f"{normalized_symbol}.csv"
    if not symbol_path.exists():
        symbol_path = Path(history_dir) / f"{normalized_symbol.upper()}.csv"
    raw_history = loader.load_symbol_history(symbol_path) if symbol_path.exists() else pd.DataFrame()
    latest_date = _latest_date_from_history_files(history_dir)
    if latest_date is None and not raw_history.empty:
        latest_date = pd.to_datetime(raw_history["date"], errors="coerce").max().normalize()

    if raw_history.empty or latest_date is None:
        return {
            "symbol": normalized_symbol,
            "history_days": 0,
            "first_history_date": None,
            "last_history_date": None,
            "has_latest_date": False,
            "history_pass": False,
            "latest_row_date": None,
            "missing_feature_fields": ["symbol_not_found"],
            "feature_readiness_pass": False,
            "universe_result": {"fail_reasons": ["symbol_not_found"]},
            "trend_result": {"trend_pass": False, "trend_state": "symbol_not_found"},
            "strategy_permission_result": {"final_strategy_permission": "none", "strategy_eligible": False, "reasons": ["symbol_not_found"]},
        }

    feature_history = FeatureBuilder().build(raw_history)
    coverage = HistoryCoverageChecker(cfg.universe.min_holding_history_days).check(feature_history, latest_date)
    latest_rows = feature_history.tail(1).reset_index(drop=True)
    latest_rows = latest_rows.drop(columns=[column for column in coverage.columns if column in latest_rows.columns and column != "symbol"])
    latest_rows = latest_rows.merge(coverage, on="symbol", how="left")
    latest_rows["industry"] = latest_rows.get("industry", "Unknown")
    latest_rows["market"] = latest_rows.get("market", "TW")
    latest_rows["name"] = latest_rows.get("name", latest_rows["symbol"])
    latest_rows = FeatureReadinessCheck().apply(latest_rows)
    latest_rows["latest_row_date"] = pd.to_datetime(latest_rows["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    latest = latest_rows[latest_rows["symbol"].astype(str).eq(normalized_symbol)]
    history = feature_history.sort_values("date")
    latest_row = latest.iloc[-1]
    universe_result = debug_symbol_paths(latest_row, cfg.universe)
    trend_result = TrendFilter(cfg.trend).evaluate(history)
    strategy_reasons: list[str] = []
    if not bool(latest_row.get("history_pass")):
        strategy_reasons.append(str(latest_row.get("history_fail_reason") or "history_not_ready"))
    if not bool(latest_row.get("feature_readiness_pass")):
        strategy_reasons.extend(list(latest_row.get("missing_feature_fields") or ["feature_not_ready"]))
    if not universe_result.get("pass_active_volume_path") and not universe_result.get("pass_quality_swing_path"):
        strategy_reasons.extend(universe_result.get("fail_reasons") or ["universe_failed"])
    if not bool(trend_result.get("trend_pass")):
        strategy_reasons.append(str(trend_result.get("trend_state") or "trend_failed"))

    if not strategy_reasons and not history.empty:
        scorer = StrategyScorer(cfg.trend, cfg.pullback, cfg.breakout, cfg.ranking, cfg.execution, cfg.smc, cfg.risk)
        regime = MarketRegimeEngine(cfg.market, cfg.trend).evaluate(None)
        pullback = scorer.explain_pullback_failure(history, normalized_symbol, market_regime=regime)
        breakout = scorer.explain_breakout_failure(history, normalized_symbol, market_regime=regime)
        strategy_reasons = list(pullback.get("failed_conditions") or []) + list(breakout.get("failed_conditions") or [])
        if not strategy_reasons:
            strategy_reasons = ["strategy_precheck_passed"]

    final_permission = "pullback_breakout" if not strategy_reasons or strategy_reasons == ["strategy_precheck_passed"] else "none"
    return _json_ready(
        {
            "symbol": normalized_symbol,
            "history_days": latest_row.get("history_days"),
            "first_history_date": latest_row.get("first_history_date"),
            "last_history_date": latest_row.get("last_history_date"),
            "has_latest_date": latest_row.get("has_latest_date"),
            "history_pass": latest_row.get("history_pass"),
            "latest_row_date": latest_row.get("latest_row_date"),
            "missing_feature_fields": latest_row.get("missing_feature_fields"),
            "feature_readiness_pass": latest_row.get("feature_readiness_pass"),
            "universe_result": universe_result,
            "trend_result": trend_result,
            "strategy_permission_result": {
                "final_strategy_permission": final_permission,
                "strategy_eligible": final_permission != "none",
                "reasons": strategy_reasons,
            },
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Local history scanner using data/history/*.csv only")
    parser.add_argument("--history-dir", default="data/history")
    parser.add_argument("--debug-symbol", default=None)
    args = parser.parse_args()

    cfg = ScannerConfig()
    if args.debug_symbol:
        print(json.dumps(build_debug_trace(args.debug_symbol, cfg, args.history_dir), ensure_ascii=False, indent=2))
        return

    pipeline = build_local_history_scanner_input(history_dir=args.history_dir, cfg=cfg)
    candidates = scanner_input_to_candidates(pipeline.scanner_input_df, pipeline.feature_history_df)
    results = run_scan(candidates, cfg)
    print(json.dumps(_json_ready({"latest_date": pipeline.latest_date, "scanner_input_rows": len(candidates), "result_rows": len(results)}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
