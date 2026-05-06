#!/usr/bin/env python3
"""Backfill historical OHLCV from FinMind into data/history_finmind/ (staging only).

Output goes to data/history_finmind/<SYMBOL>.csv — a separate directory that does NOT
touch the production data/history/. Wire it into the pipeline only after eyeballing
data quality against data/history/.

Usage:
  python scripts/backfill_history_finmind.py \\
      --start 2019-01-01 --end 2024-12-31

  python scripts/backfill_history_finmind.py \\
      --start 2024-01-01 --end 2024-01-31 --limit 5

  python scripts/backfill_history_finmind.py \\
      --start 2020-01-01 --end 2024-12-31 \\
      --symbols-file my_watchlist.txt

Set FINMIND_API_TOKEN env var for higher rate limits (free tier: ~600 req/hour).
The script sleeps 0.5s between requests; do not reduce this on the free tier.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from scanner.finmind_fetcher import FinMindFetcher


_OUTPUT_DIR = Path("data/history_finmind")
_HISTORY_DIR = Path("data/history")


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid date '{value}'; expected YYYY-MM-DD")


def _discover_symbols(history_dir: Path) -> list[str]:
    return sorted(p.stem for p in history_dir.glob("*.csv"))


def _is_covered(output_path: Path, start_date: date, end_date: date) -> bool:
    """Return True if the existing file already spans [start_date, end_date]."""
    if not output_path.exists():
        return False
    try:
        df = pd.read_csv(output_path, usecols=["date"])
        if df.empty:
            return False
        dates = pd.to_datetime(df["date"], errors="coerce").dropna()
        if dates.empty:
            return False
        return dates.min().date() <= start_date and dates.max().date() >= end_date
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Backfill FinMind OHLCV to data/history_finmind/ (staging only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--start", required=True, type=_parse_date, metavar="YYYY-MM-DD",
                        help="Start date (inclusive)")
    parser.add_argument("--end", required=True, type=_parse_date, metavar="YYYY-MM-DD",
                        help="End date (inclusive)")
    parser.add_argument("--symbols-file", metavar="PATH",
                        help="Text file with one symbol per line; default: read from data/history/*.csv filenames")
    parser.add_argument("--limit", type=int, metavar="N",
                        help="Process at most N symbols (useful for smoke tests)")
    args = parser.parse_args()

    if args.start > args.end:
        parser.error(f"--start {args.start} is after --end {args.end}")

    if args.symbols_file:
        symbols_path = Path(args.symbols_file)
        if not symbols_path.exists():
            parser.error(f"--symbols-file not found: {symbols_path}")
        symbols = [s.strip() for s in symbols_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    else:
        if not _HISTORY_DIR.exists():
            parser.error(f"data/history/ not found; pass --symbols-file explicitly")
        symbols = _discover_symbols(_HISTORY_DIR)

    if not symbols:
        print("No symbols found — nothing to do.")
        return 0

    if args.limit and args.limit > 0:
        symbols = symbols[: args.limit]

    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fetcher = FinMindFetcher()
    total = len(symbols)
    succeeded = skipped = failed = 0

    print(f"Backfilling {total} symbol(s) [{args.start} → {args.end}] → {_OUTPUT_DIR}/")
    print(f"Token: {'set' if fetcher.api_token else 'not set (free tier)'}")
    print()

    for i, symbol in enumerate(symbols, 1):
        out_path = _OUTPUT_DIR / f"{symbol}.csv"

        if _is_covered(out_path, args.start, args.end):
            skipped += 1
            print(f"[{i:>{len(str(total))}}/{total}] {symbol}: skip (date range already covered)")
            continue

        df = fetcher.fetch_symbol_history(symbol, args.start, args.end)

        if df.empty:
            failed += 1
            print(f"[{i:>{len(str(total))}}/{total}] {symbol}: FAILED (empty response)")
        else:
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            succeeded += 1
            print(f"[{i:>{len(str(total))}}/{total}] {symbol}: OK ({len(df)} rows → {out_path})")

        if i < total:
            time.sleep(0.5)

    print()
    print(f"Done.  total={total}  succeeded={succeeded}  skipped={skipped}  failed={failed}")

    if failed > 0:
        print(f"\nWARNING: {failed} symbol(s) failed. Re-run to retry (idempotent).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
