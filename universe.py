from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .config import ScannerConfig, UniverseConfig
from .data_fetcher import is_tw_etf_symbol
from .data_quality import MarketDataDoubleChecker
from .history_fetcher import fetch_symbol_history
from .indicators import atr, rsi
from .scan_types import UniverseEntry

logger = logging.getLogger(__name__)

THEME_UNIVERSE: dict[str, tuple[str, ...]] = {
    "AI": ("2308", "2317", "2356", "2376", "2382", "2383", "3231", "3443", "6669"),
    "Semiconductor": ("2303", "2330", "2344", "3034", "3105", "3711", "4966", "6415", "6488"),
    "EV": ("2207", "2227", "3037", "6488"),
    "Server": ("2324", "2356", "3231", "3443", "6669"),
    "ABF_PCB": ("2383", "3037", "6269", "8046"),
}

# ---------------------------------------------------------------------------
# Industry map — loaded once from data/industry_map.csv on first call.
# The scanner works without it (falls back to "Unknown"), but running
# scripts/build_industry_map.py first gives every symbol a real label.
# ---------------------------------------------------------------------------
_INDUSTRY_MAP: dict[str, dict] | None = None


def _load_industry_map(path: Path | None = None) -> dict[str, dict]:
    """Return symbol → {industry, sector} mapping. Cached after first call."""
    global _INDUSTRY_MAP
    if _INDUSTRY_MAP is not None:
        return _INDUSTRY_MAP
    map_path = path or Path("data/industry_map.csv")
    if not map_path.exists():
        logger.warning(
            "Industry map not found at %s. "
            "Run: python scripts/build_industry_map.py",
            map_path,
        )
        _INDUSTRY_MAP = {}
        return _INDUSTRY_MAP
    try:
        df = pd.read_csv(map_path, dtype=str, encoding="utf-8-sig")
        _INDUSTRY_MAP = {
            str(row["symbol"]).strip(): {
                "industry": str(row.get("industry", "Unknown")).strip(),
                "sector": str(row.get("sector", "Unknown")).strip(),
            }
            for _, row in df.iterrows()
            if pd.notna(row.get("symbol"))
        }
        logger.debug("Loaded industry map: %d symbols from %s", len(_INDUSTRY_MAP), map_path)
    except Exception as exc:
        logger.warning("Failed to load industry map from %s: %s", map_path, exc)
        _INDUSTRY_MAP = {}
    return _INDUSTRY_MAP


def _reset_industry_map_cache() -> None:
    """Clear the in-process cache. Used in tests to inject a fixture map."""
    global _INDUSTRY_MAP
    _INDUSTRY_MAP = None


def _symbol_theme_map() -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for theme, symbols in THEME_UNIVERSE.items():
        for symbol in symbols:
            mapping.setdefault(symbol, set()).add(theme)
    return mapping


def build_daily_universe(
    snapshot: pd.DataFrame,
    industries: tuple[str, ...],
    top_n_by_daily_volume: int | None = None,
    include_all_symbols: bool = False,
) -> list[UniverseEntry]:
    theme_map = _symbol_theme_map()
    industry_map = _load_industry_map()
    allowed = set(industries)
    include_all = include_all_symbols or not industries or "All" in allowed
    ranked_rows: list[tuple[float, UniverseEntry]] = []

    for _, row in snapshot.iterrows():
        symbol = str(row["symbol"]).strip()
        row_industry = str(row.get("industry", "")).strip()

        # Inject real industry from the static map when snapshot has no industry
        mapped = industry_map.get(symbol, {})
        if not row_industry or row_industry in ("", "Unknown"):
            row_industry = mapped.get("industry", "")

        if include_all:
            if is_tw_etf_symbol(symbol):
                tags = ("ETF",)
                industry = "ETF"
            else:
                tags = tuple(sorted(theme_map.get(symbol, ())))
                # Prefer mapped industry; fall back to theme tag; last resort: "" → "Unknown"
                industry = row_industry or (tags[0] if tags else "")
        else:
            if is_tw_etf_symbol(symbol) and "ETF" in allowed:
                tags = ("ETF",)
                industry = "ETF"
            else:
                tags = tuple(sorted(theme_map.get(symbol, set()) & allowed))
                industry = row_industry or (tags[0] if tags else "")
        if not include_all and not tags and industry not in allowed:
            continue

        volume_value = pd.to_numeric(row.get("volume"), errors="coerce")
        ranked_rows.append(
            (
                float(volume_value) if pd.notna(volume_value) else 0.0,
                UniverseEntry(
                    symbol=symbol,
                    name=str(row.get("name", symbol)),
                    market=str(row.get("market", "Unknown")),
                    industry=industry or "Unknown",
                    theme_tags=tags,
                    is_active=True,
                ),
            )
        )

    ranked_rows.sort(key=lambda item: (-item[0], item[1].symbol))
    if top_n_by_daily_volume is not None and top_n_by_daily_volume > 0:
        ranked_rows = ranked_rows[:top_n_by_daily_volume]

    entries = [entry for _, entry in ranked_rows]
    entries.sort(key=lambda item: (item.industry, item.symbol))
    return entries


def universe_to_dataframe(entries: list[UniverseEntry]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(entry) for entry in entries])
    if df.empty:
        return pd.DataFrame(columns=["symbol", "name", "market", "industry", "theme_tags", "is_active"])
    df["theme_tags"] = df["theme_tags"].map(lambda tags: ",".join(tags))
    return df


def save_universe(entries: list[UniverseEntry], trade_date: str, output_dir: str | Path = "output/universe") -> Path:
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"universe_{trade_date}.csv"
    universe_to_dataframe(entries).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_price_history(history: pd.DataFrame, symbol: str, data_dir: str | Path = "data/history") -> Path:
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{symbol}.csv"
    history.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_price_history(symbol: str, data_dir: str | Path = "data/history") -> pd.DataFrame | None:
    path = Path(data_dir) / f"{symbol}.csv"
    if not path.exists():
        return None
    history = pd.read_csv(path)
    if "symbol" in history.columns:
        history["symbol"] = history["symbol"].astype(str).str.strip()
    return history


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


def _merge_history_frames(history: pd.DataFrame | None, fetched: pd.DataFrame | None) -> pd.DataFrame | None:
    if fetched is None or fetched.empty:
        return _normalize_history_dates(history)
    normalized_fetched = _normalize_history_dates(fetched)
    if history is None or history.empty:
        return normalized_fetched
    normalized_history = _normalize_history_dates(history)
    merged = pd.concat([normalized_history, normalized_fetched], ignore_index=True)
    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    if "symbol" in merged.columns:
        merged["symbol"] = merged["symbol"].astype(str).str.strip()
    if "turnover" in merged.columns and {"close", "volume"}.issubset(merged.columns):
        merged["turnover"] = merged["turnover"].fillna(merged["close"] * merged["volume"])
    return merged


def _recent_missing_weekdays(history: pd.DataFrame | None, trade_date: str, window_days: int = 7) -> list[str]:
    normalized = _normalize_history_dates(history)
    if normalized is None or normalized.empty or "date" not in normalized.columns:
        return []
    target = pd.to_datetime(trade_date, errors="coerce")
    if pd.isna(target):
        return []
    target = target.normalize()
    history_dates = pd.to_datetime(normalized["date"], errors="coerce").dropna().dt.normalize()
    if history_dates.empty:
        return []
    window_start = max(history_dates.min(), target - pd.Timedelta(days=window_days))
    expected = pd.bdate_range(window_start, target)
    existing = set(history_dates[history_dates >= window_start].dt.strftime("%Y-%m-%d"))
    return [day.strftime("%Y-%m-%d") for day in expected if day.strftime("%Y-%m-%d") not in existing]


def merge_snapshot_into_history(
    history: pd.DataFrame | None,
    snapshot_row: pd.Series,
    history_days: int = 250,
) -> pd.DataFrame:
    symbol = str(snapshot_row["symbol"]).strip()
    daily_bar = pd.DataFrame(
        [
            {
                "date": snapshot_row["date"],
                "symbol": symbol,
                "open": snapshot_row["open"],
                "high": snapshot_row["high"],
                "low": snapshot_row["low"],
                "close": snapshot_row["close"],
                "volume": snapshot_row["volume"],
                "turnover": snapshot_row.get("turnover"),
            }
        ]
    )

    if history is None or history.empty:
        out = daily_bar
    else:
        out = history.copy()
        if "date" not in out.columns:
            raise ValueError("History data must contain a 'date' column")
        if "symbol" not in out.columns:
            out["symbol"] = symbol
        else:
            out["symbol"] = out["symbol"].astype(str).str.strip()
        if "turnover" not in out.columns:
            out["turnover"] = out["close"] * out["volume"]

        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        daily_bar["date"] = pd.to_datetime(daily_bar["date"]).dt.strftime("%Y-%m-%d")

        same_day = out["date"] == daily_bar.iloc[0]["date"]
        if same_day.any():
            out.loc[same_day, "symbol"] = symbol
            value_columns = ["open", "high", "low", "close", "volume", "turnover"]
            out.loc[same_day, value_columns] = daily_bar.iloc[0][value_columns].to_list()
        else:
            out = pd.concat([out, daily_bar], ignore_index=True)

    out = out.sort_values("date").reset_index(drop=True)
    out["symbol"] = out["symbol"].astype(str).str.strip()
    out["turnover"] = out["turnover"].fillna(out["close"] * out["volume"])
    return out.tail(history_days).reset_index(drop=True)


def ensure_history_coverage(
    history: pd.DataFrame | None,
    symbol: str,
    market: str,
    trade_date: str,
    history_days: int,
) -> pd.DataFrame | None:
    normalized_history = _normalize_history_dates(history)
    missing_recent_weekdays = _recent_missing_weekdays(normalized_history, trade_date)
    if normalized_history is not None and not normalized_history.empty:
        return normalized_history.tail(history_days).reset_index(drop=True)

    fetch_start_date = missing_recent_weekdays[0] if missing_recent_weekdays else None
    fetch_days = history_days if fetch_start_date is None else 10
    try:
        fetched = fetch_symbol_history(
            symbol,
            market,
            end_date=trade_date,
            days=fetch_days,
            start_date=fetch_start_date,
        )
    except Exception:
        return normalized_history.tail(history_days).reset_index(drop=True) if normalized_history is not None and not normalized_history.empty else normalized_history
    if fetched is None or fetched.empty:
        return normalized_history.tail(history_days).reset_index(drop=True) if normalized_history is not None and not normalized_history.empty else normalized_history
    merged = _merge_history_frames(normalized_history, fetched)
    return merged.tail(history_days).reset_index(drop=True) if merged is not None else merged


def prepare_scan_candidates(
    snapshot: pd.DataFrame,
    cfg: ScannerConfig | UniverseConfig,
    data_dir: str | Path = "data/history",
    persist_history: bool = True,
    history_days: int = 250,
    include_all_symbols: bool = False,
    double_checker: MarketDataDoubleChecker | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """Prepare enriched symbol records using post-close data and the latest 250 history rows."""
    universe_cfg = cfg.universe if hasattr(cfg, "universe") else cfg
    snapshot = snapshot.copy()

    entries = build_daily_universe(
        snapshot,
        universe_cfg.industries,
        top_n_by_daily_volume=universe_cfg.universe_top_n_by_daily_volume,
        include_all_symbols=include_all_symbols,
    )
    snapshot_by_symbol = {str(row["symbol"]).strip(): row for _, row in snapshot.iterrows()}

    candidates: list[dict] = []
    total_entries = len(entries)
    if progress_callback is not None:
        progress_callback(0, total_entries)

    for index, entry in enumerate(entries, start=1):
        snapshot_row = snapshot_by_symbol.get(entry.symbol)
        if snapshot_row is None:
            if progress_callback is not None:
                progress_callback(index, total_entries)
            continue
        snapshot_row = snapshot_row.copy()

        if double_checker is not None:
            verified_bar = double_checker.get_verified_daily_bar(entry.symbol, entry.market)
            if verified_bar is None:
                if progress_callback is not None:
                    progress_callback(index, total_entries)
                continue
            for column in ["date", "open", "high", "low", "close", "volume", "turnover"]:
                snapshot_row[column] = verified_bar[column]

        history = load_price_history(entry.symbol, data_dir=data_dir)
        history = ensure_history_coverage(
            history,
            symbol=entry.symbol,
            market=entry.market,
            trade_date=str(snapshot_row["date"]),
            history_days=history_days,
        )
        if history is None or history.empty:
            if progress_callback is not None:
                progress_callback(index, total_entries)
            continue
        merged = merge_snapshot_into_history(history, snapshot_row, history_days=history_days)
        merged["symbol"] = entry.symbol
        merged["turnover"] = merged["turnover"].fillna(merged["close"] * merged["volume"])
        merged["avg_volume_20"] = merged["volume"].rolling(20, min_periods=1).mean()
        merged["avg_turnover_20"] = merged["turnover"].rolling(20, min_periods=1).mean()
        merged["ma10"] = merged["close"].rolling(10, min_periods=10).mean()
        merged["ma20"] = merged["close"].rolling(20, min_periods=20).mean()
        merged["ma60"] = merged["close"].rolling(60, min_periods=60).mean()
        merged["ma120"] = merged["close"].rolling(120, min_periods=120).mean()
        merged["ma200"] = merged["close"].rolling(200, min_periods=200).mean()
        merged["ma20_slope"] = merged["ma20"].pct_change(5, fill_method=None)
        try:
            merged["atr14"] = atr(merged, 14)
            merged["rsi14"] = rsi(merged["close"], 14)
        except Exception:
            merged["atr14"] = pd.NA
            merged["rsi14"] = pd.NA

        if persist_history:
            save_price_history(merged, entry.symbol, data_dir=data_dir)

        last = merged.iloc[-1]
        candidates.append(
            {
                "symbol": entry.symbol,
                "name": entry.name,
                "market": entry.market,
                "industry": entry.industry,
                "theme_tags": entry.theme_tags,
                "close": float(last["close"]),
                "avg_volume_20": float(last["avg_volume_20"]),
                "avg_turnover_20": float(last["avg_turnover_20"]),
                "market_cap": pd.to_numeric(snapshot_row.get("market_cap"), errors="coerce"),
                "listing_days": len(merged),
                "ma20": float(last["ma20"]) if pd.notna(last["ma20"]) else None,
                "ma60": float(last["ma60"]) if pd.notna(last["ma60"]) else None,
                "ma20_slope": float(last["ma20_slope"]) if pd.notna(last["ma20_slope"]) else None,
                "bars": merged,
                "entry": entry,
            }
        )
        if progress_callback is not None:
            progress_callback(index, total_entries)

    return candidates


def build_scan_universe(
    snapshot: pd.DataFrame,
    cfg: ScannerConfig | UniverseConfig,
    data_dir: str | Path = "data/history",
    persist_history: bool = True,
    history_days: int = 250,
    top_n_by_daily_volume: int | None = None,
    include_all_symbols: bool = False,
) -> tuple[list[UniverseEntry], list[dict]]:
    """Backward-compatible wrapper that returns enriched rows and their entries."""
    candidates = prepare_scan_candidates(
        snapshot,
        cfg,
        data_dir=data_dir,
        persist_history=persist_history,
        history_days=history_days,
        include_all_symbols=include_all_symbols,
    )
    if top_n_by_daily_volume and top_n_by_daily_volume > 0:
        candidates = sorted(candidates, key=lambda row: (-row["avg_turnover_20"], row["symbol"]))[:top_n_by_daily_volume]
    entries = [row["entry"] for row in candidates]
    return entries, candidates
