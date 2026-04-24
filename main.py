from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from scanner import (
    BreakoutConfig,
    ExecutionConfig,
    MarketRegimeEngine,
    MarketRegimeConfig,
    PullbackConfig,
    RankingConfig,
    RiskConfig,
    SMCConfig,
    ScannerConfig,
    StrategyScorer,
    TrendConfig,
    TrendFilter,
    UniverseConfig,
    UniverseFilter,
    prepare_scan_candidates,
    save_universe,
)
from scanner.data_fetcher import (
    fetch_tw_market_snapshot,
    fetch_tw_market_snapshot_historical,
    is_tw_etf_symbol,
    is_tw_stock_or_etf_symbol,
)

from scanner.history_fetcher import fetch_symbol_history
from scanner.intraday_watchlist import build_intraday_watchlist, export_intraday_watchlist
from scanner.position_management import (
    analyze_holdings,
    export_holding_advice,
    load_holding_symbols,
    prompt_holding_symbols,
)
from scanner.universe import load_price_history, merge_snapshot_into_history, save_price_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-close TW scanner runner using only end-of-day data")
    parser.add_argument("--date", default=date.today().isoformat(), help="Trade date in YYYY-MM-DD format. Defaults to today.")
    parser.add_argument("--history-dir", default="data/history", help="Directory containing per-symbol history CSV files")
    parser.add_argument("--output-dir", default="output/watchlists", help="Directory to write watchlist outputs")
    parser.add_argument("--account-size", type=float, default=1_000_000.0, help="Account size used for position sizing")
    parser.add_argument("--risk-per-trade", type=float, default=0.01, help="Risk per trade as a decimal")
    parser.add_argument("--held-symbols", default=None, help="Comma or space separated held symbols. If omitted, the program prompts before scanning.")
    parser.add_argument("--held-symbols-file", default=None, help="Optional file containing held symbols separated by comma, whitespace, or newlines.")
    parser.add_argument("--industries", nargs="*", default=None, help="Override industries, e.g. AI Semiconductor")
    parser.add_argument("--include-non-equities", action="store_true", help="Include non-equity symbols beyond stocks and ETFs in market snapshot output.")
    parser.add_argument("--include-etfs", action="store_true", help="Include ETFs in the scanned universe.")
    parser.add_argument("--include-all-symbols", action="store_true", help="Include all symbols from snapshot in the universe, not only the defined theme/industry list.")
    parser.add_argument("--include-local-history-holdings", action="store_true", help="Include symbols from local history files into holding advice analysis.")
    parser.add_argument("--minimum-stock-price", type=float, default=60.0, help="Minimum latest close price for local stock symbols to be included in holdings advice.")
    parser.add_argument("--min-local-history-days", type=int, default=250, help="Number of days of history to fetch for local holdings; symbols are not excluded when data is shorter.")
    parser.add_argument("--universe-size", type=int, default=200, help="Number of top symbols by turnover rank to include in the loose universe. Use 0 for no limit.")
    parser.add_argument("--backfill-date", default=None, help="Backfill one missing trading date into local history, e.g. 2026-04-21.")
    parser.add_argument("--backfill-only", action="store_true", help="Run only the local history backfill step and exit.")
    return parser.parse_args()


def _previous_business_day(value: str | pd.Timestamp) -> str:
    target = pd.Timestamp(value)
    previous = pd.bdate_range(end=target, periods=2)[0]
    return previous.strftime("%Y-%m-%d")


def resolve_effective_trade_date(
    requested_date: str,
    now: datetime | None = None,
    market_close_hour: int = 15,
) -> str:
    current_time = now or datetime.now()
    requested = pd.Timestamp(requested_date)
    today = pd.Timestamp(current_time.date())

    if requested < today:
        return requested.strftime("%Y-%m-%d")

    if requested > today:
        if requested.weekday() >= 5:
            return _previous_business_day(requested)
        return requested.strftime("%Y-%m-%d")

    if today.weekday() >= 5:
        return _previous_business_day(today)

    market_close = current_time.replace(hour=market_close_hour, minute=0, second=0, microsecond=0)
    if current_time < market_close:
        return _previous_business_day(today)
    return today.strftime("%Y-%m-%d")


def fetch_market_snapshot_for_scan(
    trade_date: str,
    only_stocks_and_etfs: bool = True,
    now: datetime | None = None,
) -> pd.DataFrame:
    current_time = now or datetime.now()
    today_str = current_time.date().isoformat()
    if trade_date == today_str and current_time.hour < 15 and current_time.weekday() < 5:
        return fetch_tw_market_snapshot(trade_date, only_stocks_and_etfs=only_stocks_and_etfs)

    try:
        historical = fetch_tw_market_snapshot_historical(trade_date, only_stocks_and_etfs=only_stocks_and_etfs)
        if not historical.empty:
            return historical
    except Exception:
        cached_path = Path("output/watchlists") / f"market_snapshot_{trade_date}.csv"
        if cached_path.exists():
            cached = pd.read_csv(cached_path, dtype={"symbol": str})
            if not cached.empty and "date" in cached.columns:
                cached_dates = set(pd.to_datetime(cached["date"], errors="coerce").dt.strftime("%Y-%m-%d").dropna())
                if cached_dates == {pd.Timestamp(trade_date).strftime("%Y-%m-%d")}:
                    if only_stocks_and_etfs:
                        cached = cached[cached["symbol"].map(is_tw_stock_or_etf_symbol)].reset_index(drop=True)
                    return cached
        if trade_date <= today_str:
            raise
    return fetch_tw_market_snapshot(trade_date, only_stocks_and_etfs=only_stocks_and_etfs)


def load_local_history_symbols(history_dir: str | Path = "data/history") -> list[str]:
    base = Path(history_dir)
    if not base.exists() or not base.is_dir():
        return []
    return sorted({path.stem.upper() for path in base.glob("*.csv") if path.is_file()})


def filter_local_history_symbols(
    symbols: list[str],
    history_dir: str | Path = "data/history",
    min_stock_price: float = 60.0,
) -> list[str]:
    filtered: list[str] = []
    for symbol in symbols:
        history = load_price_history(symbol, data_dir=history_dir)
        if history is None or history.empty:
            continue
        try:
            last_close = float(history["close"].iloc[-1])
        except Exception:
            continue
        if is_tw_etf_symbol(symbol) or last_close >= min_stock_price:
            filtered.append(symbol)
    return filtered


def refresh_local_history_symbol(
    symbol: str,
    history_dir: str | Path,
    trade_date: str,
    days: int = 250,
    market: str = "TWSE",
) -> None:
    existing = load_price_history(symbol, data_dir=history_dir)
    try:
        fetched = fetch_symbol_history(symbol, market, end_date=trade_date, days=days)
    except Exception:
        return
    if fetched is None or fetched.empty:
        return

    fetched["date"] = pd.to_datetime(fetched["date"]).dt.strftime("%Y-%m-%d")
    if existing is None or existing.empty:
        save_price_history(fetched, symbol, data_dir=history_dir)
        return

    existing["date"] = pd.to_datetime(existing["date"]).dt.strftime("%Y-%m-%d")
    merged = pd.concat([existing, fetched], ignore_index=True)
    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    merged = merged.tail(days).reset_index(drop=True)
    save_price_history(merged, symbol, data_dir=history_dir)


def _normalize_history_dates(history: pd.DataFrame | None) -> pd.DataFrame | None:
    if history is None or history.empty:
        return history
    out = history.copy()
    if "date" not in out.columns:
        return out
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out


def backfill_local_history_date(
    backfill_date: str,
    history_dir: str | Path = "data/history",
    history_days: int = 250,
    include_non_equities: bool = False,
) -> dict[str, int | str]:
    normalized_backfill_date = pd.Timestamp(backfill_date).strftime("%Y-%m-%d")
    previous_weekday = _previous_business_day(normalized_backfill_date)
    snapshot = fetch_tw_market_snapshot_historical(normalized_backfill_date, only_stocks_and_etfs=not include_non_equities)
    snapshot_by_symbol = {
        str(row["symbol"]).strip(): row.copy()
        for _, row in snapshot.iterrows()
    }

    updated = 0
    already_present = 0
    skipped_no_previous = 0
    skipped_missing_snapshot = 0
    files_checked = 0

    for symbol in load_local_history_symbols(history_dir):
        files_checked += 1
        history = _normalize_history_dates(load_price_history(symbol, data_dir=history_dir))
        if history is None or history.empty or "date" not in history.columns:
            continue

        existing_dates = set(history["date"].astype(str))
        if previous_weekday not in existing_dates:
            skipped_no_previous += 1
            continue

        snapshot_row = snapshot_by_symbol.get(symbol)
        if snapshot_row is None:
            skipped_missing_snapshot += 1
            continue

        merged = merge_snapshot_into_history(history, snapshot_row, history_days=history_days)
        save_price_history(merged, symbol, data_dir=history_dir)
        updated += 1
        if normalized_backfill_date in existing_dates:
            already_present += 1

    return {
        "backfill_date": normalized_backfill_date,
        "previous_weekday": previous_weekday,
        "files_checked": files_checked,
        "updated": updated,
        "already_present": already_present,
        "skipped_no_previous": skipped_no_previous,
        "skipped_missing_snapshot": skipped_missing_snapshot,
    }


def repair_recent_local_history(
    trade_date: str,
    history_dir: str | Path = "data/history",
    history_days: int = 250,
    include_non_equities: bool = False,
    lookback_business_days: int = 5,
    symbols: list[str] | None = None,
) -> dict[str, int | str]:
    normalized_trade_date = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    if symbols is not None:
        target_symbols = sorted({symbol.strip().upper() for symbol in symbols if symbol.strip()})
        repaired = 0
        already_current = 0
        failed = 0
        for symbol in target_symbols:
            existing = _normalize_history_dates(load_price_history(symbol, data_dir=history_dir))
            if existing is not None and not existing.empty and "date" in existing.columns:
                if normalized_trade_date in set(existing["date"].astype(str)):
                    already_current += 1
                    continue

            fetched = None
            for market in ("TWSE", "TPEX"):
                try:
                    candidate = fetch_symbol_history(symbol, market, normalized_trade_date, days=history_days)
                except Exception:
                    continue
                if candidate is not None and not candidate.empty:
                    fetched = candidate.copy()
                    fetched["symbol"] = symbol
                    break
            if fetched is None or fetched.empty:
                failed += 1
                continue
            save_price_history(fetched.tail(history_days).reset_index(drop=True), symbol, data_dir=history_dir)
            repaired += 1

        return {
            "trade_date": normalized_trade_date,
            "business_days": "symbol_history_fetch",
            "files_checked": len(target_symbols),
            "files_repaired": repaired,
            "rows_removed": 0,
            "rows_merged": 0,
            "already_current": already_current,
            "failed": failed,
        }

    business_days = [
        day.strftime("%Y-%m-%d")
        for day in pd.bdate_range(end=normalized_trade_date, periods=lookback_business_days)
    ]
    local_symbols = (
        sorted({symbol.strip().upper() for symbol in symbols if symbol.strip()})
        if symbols is not None
        else load_local_history_symbols(history_dir)
    )
    if not local_symbols:
        return {
            "trade_date": normalized_trade_date,
            "business_days": ",".join(business_days),
            "files_checked": 0,
            "files_repaired": 0,
            "rows_removed": 0,
            "rows_merged": 0,
        }

    snapshots_by_date: dict[str, dict[str, pd.Series]] = {}
    for day in business_days:
        snapshot = fetch_tw_market_snapshot_historical(day, only_stocks_and_etfs=not include_non_equities)
        snapshots_by_date[day] = {
            str(row["symbol"]).strip().upper(): row.copy()
            for _, row in snapshot.iterrows()
        }

    files_repaired = 0
    rows_removed = 0
    rows_merged = 0
    for symbol in local_symbols:
        history = _normalize_history_dates(load_price_history(symbol, data_dir=history_dir))
        if history is None or history.empty or "date" not in history.columns:
            continue

        before_len = len(history)
        dates = pd.to_datetime(history["date"], errors="coerce")
        history = history.loc[dates.dt.weekday < 5].reset_index(drop=True)
        removed = before_len - len(history)

        changed = removed > 0
        for day in business_days:
            snapshot_row = snapshots_by_date.get(day, {}).get(symbol)
            if snapshot_row is None:
                continue
            history = merge_snapshot_into_history(history, snapshot_row, history_days=history_days)
            rows_merged += 1
            changed = True

        if changed:
            save_price_history(history.tail(history_days).reset_index(drop=True), symbol, data_dir=history_dir)
            files_repaired += 1
            rows_removed += removed

    return {
        "trade_date": normalized_trade_date,
        "business_days": ",".join(business_days),
        "files_checked": len(local_symbols),
        "files_repaired": files_repaired,
        "rows_removed": rows_removed,
        "rows_merged": rows_merged,
    }


def build_config(args: argparse.Namespace, industries: tuple[str, ...]) -> ScannerConfig:
    return ScannerConfig(
        universe=UniverseConfig(
            industries=industries,
            min_avg_volume_shares=1_000_000,
            min_avg_turnover=80_000_000.0,
            history_days=250,
            min_holding_history_days=250,
            history_minimum_close=20.0,
            universe_top_n_by_daily_volume=args.universe_size,
            universe_drop_bottom_pct=0.10,
        ),
        trend=TrendConfig(),
        pullback=PullbackConfig(),
        breakout=BreakoutConfig(),
        ranking=RankingConfig(),
        execution=ExecutionConfig(),
        risk=RiskConfig(account_size=args.account_size, risk_per_trade=args.risk_per_trade),
        smc=SMCConfig(),
        market=MarketRegimeConfig(),
    )


def build_universe_dataframe(candidates: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "symbol": item["symbol"],
            "name": item["name"],
            "market": item["market"],
            "industry": item["industry"],
            "close": item["close"],
            "avg_volume_20": item["avg_volume_20"],
            "avg_turnover_20": item["avg_turnover_20"],
            "market_cap": item["market_cap"],
            "listing_days": item["listing_days"],
            "ma20": item.get("ma20"),
            "ma60": item.get("ma60"),
            "ma20_slope": item.get("ma20_slope"),
        }
        for item in candidates
    ]
    return pd.DataFrame(rows)


def run_strategy_scoring(candidates: list[dict], cfg: ScannerConfig) -> tuple[dict[str, list[dict]], dict, list[dict], list[dict]]:
    universe_filter = UniverseFilter(cfg.universe)
    trend_filter = TrendFilter(cfg.trend)
    scorer = StrategyScorer(cfg.trend, cfg.pullback, cfg.breakout, cfg.ranking, cfg.execution, cfg.smc, cfg.risk)
    regime_engine = MarketRegimeEngine(cfg.market, cfg.trend)
    scorer.reset_debug_state()
    regime_state = regime_engine.evaluate(None)

    universe_df = build_universe_dataframe(candidates)
    ranked_df = universe_filter.apply(universe_df)
    filter_summary = universe_filter.debug_summary()

    summary = {
        "universe_count": filter_summary.get("union_count", len(ranked_df)),
        "raw_count": filter_summary.get("raw_count", len(universe_df)),
        "after_base_filters": filter_summary.get("after_base_filters", 0),
        "active_volume_count": filter_summary.get("active_volume_count", 0),
        "quality_swing_count": filter_summary.get("quality_swing_count", 0),
        "union_count": filter_summary.get("union_count", len(ranked_df)),
        "active_only_count": filter_summary.get("active_only_count", 0),
        "quality_only_count": filter_summary.get("quality_only_count", 0),
        "both_count": filter_summary.get("both_count", 0),
        "after_trend_filter_count": 0,
        "pullback_scored_count": 0,
        "breakout_scored_count": 0,
        "pullback_watchlist_count": 0,
        "breakout_watchlist_count": 0,
        "avg_pullback_score": 0.0,
        "avg_breakout_score": 0.0,
        "top_10_pullback_symbols": [],
        "top_10_breakout_symbols": [],
        "regime_summary": regime_state,
        "watchlist_summary": {},
        "scoring_debug": {},
    }

    results: dict[str, list[dict]] = {"pullback_candidates": [], "breakout_candidates": []}
    trend_pass_rows: list[dict] = []

    candidate_by_symbol = {item["symbol"]: item for item in candidates}
    for symbol in ranked_df["symbol"].astype(str):
        candidate = candidate_by_symbol[symbol]
        bars = candidate["bars"]
        trend_info = trend_filter.evaluate(bars)
        if not trend_info["trend_pass"]:
            continue

        summary["after_trend_filter_count"] += 1
        trend_pass_rows.append(
            {
                "symbol": symbol,
                "name": candidate["name"],
                "industry": candidate["industry"],
                "trend_state": trend_info["trend_state"],
                "close": trend_info["close"],
                "ma20": trend_info["ma20"],
                "ma60": trend_info["ma60"],
                "ma200": trend_info["ma200"],
                "avg_turnover_20": candidate["avg_turnover_20"],
            }
        )

        pullback_score = scorer.explain_pullback_failure(bars, symbol, market_regime=regime_state)
        pullback_score.update(
            {
                "name": candidate["name"],
                "industry": candidate["industry"],
                "market": candidate["market"],
                "close": candidate["close"],
                "avg_turnover_20": candidate["avg_turnover_20"],
                "universe_entry_path": candidate.get("universe_entry_path"),
            }
        )
        if pullback_score.get("candidate_pass"):
            results["pullback_candidates"].append(pullback_score)

        breakout_score = scorer.explain_breakout_failure(bars, symbol, market_regime=regime_state)
        breakout_score.update(
            {
                "name": candidate["name"],
                "industry": candidate["industry"],
                "market": candidate["market"],
                "close": candidate["close"],
                "avg_turnover_20": candidate["avg_turnover_20"],
                "universe_entry_path": candidate.get("universe_entry_path"),
            }
        )
        if breakout_score.get("candidate_pass"):
            results["breakout_candidates"].append(breakout_score)

    watchlists = scorer.build_watchlists(
        results["pullback_candidates"],
        results["breakout_candidates"],
        market_regime=regime_state,
        top_n=cfg.ranking.watchlist_top_n,
    )
    results.update(watchlists)

    results["pullback_candidates"].sort(key=lambda row: (-float(row["total_score"]), row["symbol"]))
    results["breakout_candidates"].sort(key=lambda row: (-float(row["total_score"]), row["symbol"]))
    summary["pullback_scored_count"] = len(results["pullback_candidates"])
    summary["breakout_scored_count"] = len(results["breakout_candidates"])
    summary["pullback_watchlist_count"] = len(results["pullback_watchlist"])
    summary["breakout_watchlist_count"] = len(results["breakout_watchlist"])
    summary["avg_pullback_score"] = round(
        sum(float(item["total_score"]) for item in results["pullback_candidates"]) / len(results["pullback_candidates"]),
        2,
    ) if results["pullback_candidates"] else 0.0
    summary["avg_breakout_score"] = round(
        sum(float(item["total_score"]) for item in results["breakout_candidates"]) / len(results["breakout_candidates"]),
        2,
    ) if results["breakout_candidates"] else 0.0
    summary["top_10_pullback_symbols"] = [item["symbol"] for item in results["pullback_watchlist"]]
    summary["top_10_breakout_symbols"] = [item["symbol"] for item in results["breakout_watchlist"]]
    summary["watchlist_summary"] = results.get("summary", {})
    summary["scoring_debug"] = scorer.summarize_scoring_debug(results["pullback_candidates"], results["breakout_candidates"])

    filtered_candidates = [candidate_by_symbol[symbol] for symbol in ranked_df["symbol"].astype(str)]
    path_by_symbol = dict(zip(ranked_df["symbol"].astype(str), ranked_df["universe_entry_path"]))
    for candidate in filtered_candidates:
        candidate["universe_entry_path"] = path_by_symbol.get(candidate["symbol"], "unknown")
    filtered_candidates.sort(key=lambda item: (-float(item["avg_turnover_20"]), item["symbol"]))
    return results, summary, trend_pass_rows, filtered_candidates


def save_setup_outputs(
    setup_results: dict[str, list[dict]],
    summary: dict[str, int],
    trend_pass_rows: list[dict],
    trade_date: str,
    output_dir: str | Path,
) -> dict[str, Path]:
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)

    pullback_path = base / f"pullback_candidates_{trade_date}.csv"
    breakout_path = base / f"breakout_candidates_{trade_date}.csv"
    pullback_watchlist_path = base / f"pullback_watchlist_{trade_date}.csv"
    breakout_watchlist_path = base / f"breakout_watchlist_{trade_date}.csv"
    pullback_triggered_path = base / f"pullback_triggered_today_{trade_date}.csv"
    breakout_triggered_path = base / f"breakout_triggered_today_{trade_date}.csv"
    trend_path = base / f"trend_pass_{trade_date}.csv"
    summary_path = base / f"scan_summary_{trade_date}.json"
    intraday_json_path = base / f"intraday_watchlist_{trade_date}.json"
    intraday_table_path = base / f"intraday_watchlist_{trade_date}.csv"

    pd.DataFrame(setup_results["pullback_candidates"]).to_csv(pullback_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(setup_results["breakout_candidates"]).to_csv(breakout_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(setup_results["pullback_watchlist"]).to_csv(pullback_watchlist_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(setup_results["breakout_watchlist"]).to_csv(breakout_watchlist_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(setup_results.get("pullback_triggered_today", [])).to_csv(pullback_triggered_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(setup_results.get("breakout_triggered_today", [])).to_csv(breakout_triggered_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(trend_pass_rows).to_csv(trend_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    intraday_payload = build_intraday_watchlist(
        [*setup_results["pullback_candidates"], *setup_results["breakout_candidates"]],
        strategy_name="post_close_intraday_watchlist",
    )
    export_intraday_watchlist(intraday_payload, intraday_json_path, intraday_table_path)

    return {
        "pullback": pullback_path,
        "breakout": breakout_path,
        "pullback_watchlist": pullback_watchlist_path,
        "breakout_watchlist": breakout_watchlist_path,
        "pullback_triggered_today": pullback_triggered_path,
        "breakout_triggered_today": breakout_triggered_path,
        "trend": trend_path,
        "summary": summary_path,
        "intraday_watchlist_json": intraday_json_path,
        "intraday_watchlist_table": intraday_table_path,
    }


def main() -> None:
    args = parse_args()
    effective_trade_date = resolve_effective_trade_date(args.date)

    if args.backfill_date:
        backfill_report = backfill_local_history_date(
            args.backfill_date,
            history_dir=args.history_dir,
            history_days=args.min_local_history_days,
            include_non_equities=args.include_non_equities,
        )
        print(json.dumps(backfill_report, ensure_ascii=False, indent=2))
        if args.backfill_only:
            return

    held_symbols = load_holding_symbols(args.held_symbols, args.held_symbols_file)

    if args.include_local_history_holdings:
        local_symbols = load_local_history_symbols(args.history_dir)
        local_symbols = filter_local_history_symbols(local_symbols, history_dir=args.history_dir, min_stock_price=args.minimum_stock_price)
        for symbol in local_symbols:
            refresh_local_history_symbol(symbol, args.history_dir, effective_trade_date, days=args.min_local_history_days)
        held_symbols = local_symbols if held_symbols is None else [*held_symbols, *local_symbols]

    if held_symbols is None:
        held_symbols = prompt_holding_symbols()

    held_symbols = list(dict.fromkeys(symbol.upper() for symbol in held_symbols))
    repair_report = repair_recent_local_history(
        effective_trade_date,
        history_dir=args.history_dir,
        history_days=args.min_local_history_days,
        include_non_equities=args.include_non_equities,
        symbols=held_symbols,
    )
    print(json.dumps(repair_report, ensure_ascii=False, indent=2))

    industries = tuple(args.industries) if args.industries else ("All",)
    if args.include_etfs and "ETF" not in industries and "All" not in industries:
        industries = (*industries, "ETF")

    cfg = build_config(args, industries)

    snapshot = fetch_market_snapshot_for_scan(
        effective_trade_date,
        only_stocks_and_etfs=not args.include_non_equities,
    )

    holding_advice = analyze_holdings(held_symbols, cfg, history_dir=args.history_dir)
    holding_advice_path = export_holding_advice(holding_advice, effective_trade_date, output_dir=args.output_dir)

    if not args.include_etfs:
        snapshot = snapshot[~snapshot["symbol"].astype(str).map(is_tw_etf_symbol)].reset_index(drop=True)
    snapshot_output = Path(args.output_dir) / f"market_snapshot_{effective_trade_date}.csv"
    snapshot_output.parent.mkdir(parents=True, exist_ok=True)
    snapshot.to_csv(snapshot_output, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    if effective_trade_date != pd.Timestamp(args.date).strftime("%Y-%m-%d"):
        print(f"Requested date: {pd.Timestamp(args.date).strftime('%Y-%m-%d')}")
        print(f"Effective trade date: {effective_trade_date}")
    print(f"STAGE 1: PREPARE UNIVERSE INPUT ({effective_trade_date})")
    print("=" * 70)
    prepared_candidates = prepare_scan_candidates(
        snapshot,
        cfg,
        data_dir=args.history_dir,
        persist_history=True,
        history_days=cfg.universe.history_days,
        include_all_symbols=args.include_all_symbols,
    )
    print(f"Raw prepared symbols: {len(prepared_candidates)}")

    print("\n" + "=" * 70)
    print("STAGE 2: UNIVERSE -> TREND -> STRATEGY SCORING")
    print("=" * 70)
    setup_results, summary, trend_pass_rows, filtered_universe_candidates = run_strategy_scoring(prepared_candidates, cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    universe_entries = [candidate["entry"] for candidate in filtered_universe_candidates]
    universe_entries.sort(key=lambda item: (item.industry, item.symbol))
    universe_path = save_universe(universe_entries, effective_trade_date)

    output_paths = save_setup_outputs(setup_results, summary, trend_pass_rows, effective_trade_date, args.output_dir)

    print("\n" + "=" * 70)
    print("STAGE 3: OUTPUT SUMMARY")
    print("=" * 70)
    print(f"Holding advice saved to: {holding_advice_path}")
    print(f"Snapshot saved to: {snapshot_output}")
    print(f"Universe saved to: {universe_path}")
    print(f"Pullback candidates saved to: {output_paths['pullback']}")
    print(f"Breakout candidates saved to: {output_paths['breakout']}")
    print(f"Pullback watchlist saved to: {output_paths['pullback_watchlist']}")
    print(f"Breakout watchlist saved to: {output_paths['breakout_watchlist']}")
    print(f"Pullback triggered list saved to: {output_paths['pullback_triggered_today']}")
    print(f"Breakout triggered list saved to: {output_paths['breakout_triggered_today']}")
    print(f"Trend pass list saved to: {output_paths['trend']}")
    print(f"Debug summary saved to: {output_paths['summary']}")
    print(f"Intraday watchlist JSON saved to: {output_paths['intraday_watchlist_json']}")
    print(f"Intraday watchlist table saved to: {output_paths['intraday_watchlist_table']}")
    print(f"Pullback scored: {summary['pullback_scored_count']}")
    print(f"Breakout scored: {summary['breakout_scored_count']}")


if __name__ == "__main__":
    main()
