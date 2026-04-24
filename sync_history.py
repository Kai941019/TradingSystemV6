from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from scanner.data_fetcher import fetch_tw_market_snapshot, is_tw_etf_symbol
from scanner.history_fetcher import fetch_symbol_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill local TW stock history")
    parser.add_argument("--date", required=True, help="End date in YYYY-MM-DD format")
    parser.add_argument("--days", type=int, default=250, help="Number of trading rows to keep per symbol")
    parser.add_argument(
        "--universe-file",
        default=None,
        help="Optional universe CSV path. If omitted, snapshot filtering is used.",
    )
    parser.add_argument("--history-dir", default="data/history", help="History output directory")
    parser.add_argument(
        "--min-close",
        type=float,
        default=60.0,
        help="Minimum latest close price for stock symbols to import from snapshot.",
    )
    parser.add_argument(
        "--include-etfs",
        action="store_true",
        default=True,
        help="Include ETFs regardless of close price when importing from snapshot.",
    )
    parser.add_argument(
        "--repair-short-files",
        action="store_true",
        help="Refetch symbols whose local history has fewer rows than --days.",
    )
    parser.add_argument(
        "--symbol-prefix",
        default=None,
        help="Optional symbol prefix filter, e.g. 3 to repair only 3xxx names.",
    )
    return parser.parse_args()


def load_universe_symbols(universe_file: str) -> list[tuple[str, str]]:
    df = pd.read_csv(universe_file, dtype={"symbol": str, "market": str})
    symbols: list[tuple[str, str]] = []
    for _, row in df.iterrows():
        symbol = str(row["symbol"]).strip()
        market = str(row.get("market", "TWSE")).strip() or "TWSE"
        if symbol:
            symbols.append((symbol, market))
    return symbols


def load_snapshot_symbols(date: str, min_close: float, include_etfs: bool) -> list[tuple[str, str]]:
    snapshot = fetch_tw_market_snapshot(date, only_stocks_and_etfs=True)
    symbols: list[tuple[str, str]] = []
    for _, row in snapshot.iterrows():
        symbol = str(row["symbol"]).strip()
        market = str(row["market"]).strip()
        close = pd.to_numeric(row.get("close"), errors="coerce")
        if is_tw_etf_symbol(symbol):
            symbols.append((symbol, market or "TWSE"))
        else:
            if pd.notna(close) and float(close) >= min_close:
                symbols.append((symbol, market or "TWSE"))
    return symbols


def load_short_history_symbols(
    history_dir: str | Path,
    days: int,
    symbol_prefix: str | None = None,
    trade_date: str | None = None,
) -> list[tuple[str, str]]:
    snapshot_market_map: dict[str, str] = {}
    if trade_date:
        snapshot = fetch_tw_market_snapshot(trade_date, only_stocks_and_etfs=True)
        snapshot_market_map = {
            str(row["symbol"]).strip(): str(row.get("market", "TWSE")).strip() or "TWSE"
            for _, row in snapshot.iterrows()
        }

    symbols: list[tuple[str, str]] = []
    for path in sorted(Path(history_dir).glob("*.csv")):
        symbol = path.stem.strip()
        if symbol_prefix and not symbol.startswith(symbol_prefix):
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if len(df) >= days:
            continue
        market = snapshot_market_map.get(symbol, "TPEX" if symbol.startswith("3") else "TWSE")
        symbols.append((symbol, market))
    return symbols


def inspect_history_result(
    history: pd.DataFrame,
    symbol: str,
    target_date: str,
    output_path: Path | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "symbol": symbol,
        "target_date": target_date,
        "row_count": 0,
        "last_date": None,
        "last_close": None,
        "has_target_date": False,
        "file_updated_at": None,
        "feedback": None,
    }
    if history is None or history.empty:
        info["feedback"] = f"{symbol}: no history rows returned for target date {target_date}."
        return info

    normalized = history.copy()
    normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    normalized = normalized.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if normalized.empty:
        info["feedback"] = f"{symbol}: history rows were returned but dates could not be parsed."
        return info

    last_row = normalized.iloc[-1]
    info["row_count"] = len(normalized)
    info["last_date"] = str(last_row["date"])
    close_value = pd.to_numeric(pd.Series([last_row.get("close")]), errors="coerce").iloc[0]
    info["last_close"] = float(close_value) if pd.notna(close_value) else None
    info["has_target_date"] = bool((normalized["date"] == target_date).any())
    if output_path is not None and output_path.exists():
        info["file_updated_at"] = pd.Timestamp(output_path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M:%S")

    if not info["has_target_date"]:
        info["feedback"] = (
            f"{symbol}: target close for {target_date} is missing. "
            f"Latest available row is {info['last_date']} (close={info['last_close']})."
        )
    return info


def main() -> None:
    args = parse_args()
    history_dir = Path(args.history_dir)
    history_dir.mkdir(parents=True, exist_ok=True)

    if args.repair_short_files:
        symbols = load_short_history_symbols(
            history_dir=args.history_dir,
            days=args.days,
            symbol_prefix=args.symbol_prefix,
            trade_date=args.date,
        )
    elif args.universe_file and Path(args.universe_file).exists():
        symbols = load_universe_symbols(args.universe_file)
    else:
        symbols = load_snapshot_symbols(args.date, args.min_close, args.include_etfs)

    success = 0
    failed: list[str] = []
    freshness_feedback: list[str] = []
    updated_statuses: list[dict[str, Any]] = []

    for symbol, market in symbols:
        try:
            history = fetch_symbol_history(symbol, market, args.date, days=args.days)
            if history.empty:
                failed.append(symbol)
                freshness_feedback.append(f"{symbol}: fetch succeeded but returned no rows for target date {args.date}.")
                continue
            if len(history) < args.days:
                print(
                    f"Warning: {symbol} only has {len(history)} rows of data, less than requested {args.days}. Saving available data."
                )
            output_path = history_dir / f"{symbol}.csv"
            history.to_csv(output_path, index=False, encoding="utf-8-sig")
            status = inspect_history_result(history, symbol, args.date, output_path=output_path)
            updated_statuses.append(status)
            if status["feedback"]:
                freshness_feedback.append(status["feedback"])
            success += 1
        except Exception as exc:
            failed.append(symbol)
            freshness_feedback.append(f"{symbol}: fetch failed with {exc.__class__.__name__}: {exc}")

    print(f"Symbols processed: {len(symbols)}")
    print(f"History updated: {success}")
    print(f"Failed: {failed}")
    if updated_statuses:
        print("Updated file status:")
        for status in updated_statuses:
            print(
                f"- {status['symbol']}: last_date={status['last_date']}, "
                f"last_close={status['last_close']}, file_updated_at={status['file_updated_at']}"
            )
    if freshness_feedback:
        print("Feedback:")
        for message in freshness_feedback:
            print(f"- {message}")
    else:
        print(f"Feedback:\n- All updated files include target close data for {args.date}.")


if __name__ == "__main__":
    main()
