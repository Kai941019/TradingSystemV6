from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import ScannerConfig, UniverseConfig
from .scan_types import UniverseEntry


RAW_NUMERIC_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "turnover",
    "avg_volume_20",
    "avg_turnover_20",
    "ma10",
    "ma20",
    "ma60",
    "ma200",
    "ma20_slope",
)

PRICE_NUMERIC_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "turnover",
)

FEATURE_READINESS_FIELDS = (
    "avg_volume_20",
    "avg_turnover_20",
    "ma20",
    "ma60",
    "ma200",
    "ma20_slope",
    "ma60_slope",
    "atr14",
    "atr_pct",
    "swing_high_20",
    "swing_low_20",
    "swing_high_60",
    "swing_low_60",
)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


def _normalize_symbol(value: object) -> str:
    return str(value).strip()


def recompute_history_base_features(history: pd.DataFrame) -> pd.DataFrame:
    out = history.copy()
    if out.empty:
        return out
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out = out.dropna(subset=["date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    for column in PRICE_NUMERIC_COLUMNS:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    if "turnover" not in out.columns and {"close", "volume"}.issubset(out.columns):
        out["turnover"] = out["close"] * out["volume"]
    elif {"close", "volume", "turnover"}.issubset(out.columns):
        out["turnover"] = out["turnover"].fillna(out["close"] * out["volume"])
    if "volume" in out.columns:
        out["avg_volume_20"] = out.groupby("symbol", sort=False)["volume"].transform(lambda s: s.rolling(20, min_periods=1).mean())
    if "turnover" in out.columns:
        out["avg_turnover_20"] = out.groupby("symbol", sort=False)["turnover"].transform(lambda s: s.rolling(20, min_periods=1).mean())
    if "close" in out.columns:
        grouped_close = out.groupby("symbol", sort=False)["close"]
        out["ma10"] = grouped_close.transform(lambda s: s.rolling(10, min_periods=10).mean())
        out["ma20"] = grouped_close.transform(lambda s: s.rolling(20, min_periods=20).mean())
        out["ma60"] = grouped_close.transform(lambda s: s.rolling(60, min_periods=60).mean())
        out["ma200"] = grouped_close.transform(lambda s: s.rolling(200, min_periods=200).mean())
        out["ma20_slope"] = out.groupby("symbol", sort=False)["ma20"].transform(lambda s: s.pct_change(5, fill_method=None))
    return out


class HistoryDataLoader:
    """Load local per-symbol CSV history from data/history/*.csv."""

    def __init__(self, history_dir: str | Path = "data/history"):
        self.history_dir = Path(history_dir)

    def load_symbol_history(self, path: str | Path) -> pd.DataFrame:
        csv_path = Path(path)
        df = pd.read_csv(csv_path, dtype={"symbol": str})
        df.columns = [str(column).strip().lower() for column in df.columns]
        if "symbol" not in df.columns:
            df["symbol"] = csv_path.stem
        df["symbol"] = df["symbol"].map(_normalize_symbol).astype("string")
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        for column in RAW_NUMERIC_COLUMNS:
            if column in df.columns:
                df[column] = (
                    df[column]
                    .astype("string")
                    .str.strip()
                    .str.replace(",", "", regex=False)
                    .replace({"": pd.NA, "--": pd.NA})
                )
                df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")
        df = df.dropna(subset=["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)
        return df

    def load_full_history(self) -> pd.DataFrame:
        frames = [self.load_symbol_history(path) for path in sorted(self.history_dir.glob("*.csv"))]
        if not frames:
            return pd.DataFrame(columns=["date", "symbol", *RAW_NUMERIC_COLUMNS])
        return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)

    def append_latest_close(self, latest_close: pd.DataFrame | None) -> dict[str, int | str]:
        if latest_close is None or latest_close.empty:
            return {"appended_rows": 0, "updated_existing_rows": 0, "updated_files": 0, "latest_date": ""}

        latest = latest_close.copy()
        latest.columns = [str(column).strip().lower() for column in latest.columns]
        if "symbol" not in latest.columns or "date" not in latest.columns:
            raise ValueError("latest close data must contain symbol and date columns")
        latest["symbol"] = latest["symbol"].map(_normalize_symbol)
        latest["date"] = pd.to_datetime(latest["date"], errors="coerce").dt.normalize()
        latest = latest.dropna(subset=["date", "symbol"])
        for column in RAW_NUMERIC_COLUMNS:
            if column in latest.columns:
                latest[column] = pd.to_numeric(latest[column].astype("string").str.replace(",", "", regex=False), errors="coerce")

        appended_rows = 0
        updated_existing_rows = 0
        updated_files = 0
        for symbol, rows in latest.groupby("symbol", sort=True):
            path = self.history_dir / f"{symbol}.csv"
            existing = self.load_symbol_history(path) if path.exists() else pd.DataFrame(columns=latest.columns)
            combined = existing.copy()
            before = len(combined)
            file_changed = False
            for _, row in rows.iterrows():
                same_key = (
                    combined["symbol"].astype(str).eq(symbol)
                    & pd.to_datetime(combined["date"], errors="coerce").dt.normalize().eq(row["date"])
                    if not combined.empty and {"symbol", "date"}.issubset(combined.columns)
                    else pd.Series(False, index=combined.index)
                )
                if same_key.any():
                    row_index = combined.index[same_key][0]
                    row_changed = False
                    for column, value in row.items():
                        if column not in combined.columns:
                            combined[column] = pd.NA
                        existing_value = combined.at[row_index, column]
                        if pd.notna(value) and (pd.isna(existing_value) or existing_value != value):
                            combined.at[row_index, column] = value
                            row_changed = True
                    for column in ("avg_volume_20", "avg_turnover_20", "ma10", "ma20", "ma60", "ma200", "ma20_slope"):
                        if column not in combined.columns or pd.isna(combined.at[row_index, column]):
                            row_changed = True
                            break
                    if row_changed:
                        updated_existing_rows += 1
                        file_changed = True
                    continue
                combined = pd.concat([combined, pd.DataFrame([row.to_dict()])], ignore_index=True)
                file_changed = True
            if not file_changed and len(combined) == before:
                continue
            combined["symbol"] = combined["symbol"].map(_normalize_symbol)
            combined = recompute_history_base_features(combined)
            combined["date"] = pd.to_datetime(combined["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            leading_columns = [column for column in ("date", "open", "high", "low", "close", "volume", "turnover", "symbol", *RAW_NUMERIC_COLUMNS[6:]) if column in combined.columns]
            extra_columns = [column for column in combined.columns if column not in leading_columns]
            combined = combined[leading_columns + extra_columns].sort_values(["symbol", "date"]).reset_index(drop=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            combined.to_csv(path, index=False, encoding="utf-8-sig")
            appended_rows += len(combined) - before
            updated_files += 1

        latest_date = latest["date"].max()
        return {
            "appended_rows": appended_rows,
            "updated_existing_rows": updated_existing_rows,
            "updated_files": updated_files,
            "latest_date": latest_date.strftime("%Y-%m-%d") if pd.notna(latest_date) else "",
        }


class HistoryCoverageChecker:
    def __init__(self, minimum_required_trading_days: int = 250):
        self.minimum_required_trading_days = minimum_required_trading_days

    def check(self, full_history_df: pd.DataFrame, latest_date: object) -> pd.DataFrame:
        target = pd.Timestamp(latest_date).normalize()
        rows: list[dict] = []
        working = full_history_df.copy()
        working["date"] = pd.to_datetime(working["date"], errors="coerce").dt.normalize()
        working["symbol"] = working["symbol"].map(_normalize_symbol)
        for symbol, group in working.dropna(subset=["date"]).groupby("symbol", sort=True):
            dates = group["date"].dropna().drop_duplicates().sort_values()
            history_days = int(len(dates))
            first_date = dates.min() if history_days else pd.NaT
            last_date = dates.max() if history_days else pd.NaT
            has_latest_date = bool((dates == target).any())
            history_pass = history_days >= self.minimum_required_trading_days and has_latest_date
            fail_reasons: list[str] = []
            if history_days < self.minimum_required_trading_days:
                fail_reasons.append("insufficient_holding_history_days")
            if not has_latest_date:
                fail_reasons.append("missing_latest_date")
            rows.append(
                {
                    "symbol": symbol,
                    "history_days": history_days,
                    "first_history_date": first_date.strftime("%Y-%m-%d") if pd.notna(first_date) else None,
                    "last_history_date": last_date.strftime("%Y-%m-%d") if pd.notna(last_date) else None,
                    "has_latest_date": has_latest_date,
                    "history_pass": history_pass,
                    "history_fail_reason": ",".join(fail_reasons),
                }
            )
        return pd.DataFrame(rows)


class FeatureBuilder:
    """Build point-in-time features on full history, grouped by symbol."""

    def build(self, full_history_df: pd.DataFrame) -> pd.DataFrame:
        if full_history_df.empty:
            return full_history_df.copy()
        frames = [self._build_symbol(group) for _, group in full_history_df.groupby("symbol", sort=True)]
        return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)

    def _build_symbol(self, group: pd.DataFrame) -> pd.DataFrame:
        out = group.sort_values("date").copy().reset_index(drop=True)
        for column in ("open", "high", "low", "close", "volume", "turnover", "avg_volume_20", "avg_turnover_20", "ma10", "ma20", "ma60", "ma200", "ma20_slope"):
            if column in out.columns:
                out[column] = pd.to_numeric(out[column], errors="coerce").astype("float64")
        out["turnover"] = out["turnover"].fillna(out["close"] * out["volume"]) if "turnover" in out.columns else out["close"] * out["volume"]
        out["avg_volume_20"] = out.get("avg_volume_20", pd.Series(index=out.index, dtype="float64")).fillna(out["volume"].rolling(20, min_periods=1).mean())
        out["avg_turnover_20"] = out.get("avg_turnover_20", pd.Series(index=out.index, dtype="float64")).fillna(out["turnover"].rolling(20, min_periods=1).mean())
        out["ma20"] = out.get("ma20", pd.Series(index=out.index, dtype="float64")).fillna(out["close"].rolling(20, min_periods=20).mean())
        out["ma60"] = out.get("ma60", pd.Series(index=out.index, dtype="float64")).fillna(out["close"].rolling(60, min_periods=60).mean())
        out["ma200"] = out.get("ma200", pd.Series(index=out.index, dtype="float64")).fillna(out["close"].rolling(200, min_periods=200).mean())
        out["ma20_slope"] = out.get("ma20_slope", pd.Series(index=out.index, dtype="float64")).fillna(out["ma20"].pct_change(5, fill_method=None))
        out["ma60_slope"] = out["ma60"].pct_change(5, fill_method=None)
        out["volume_ratio_20"] = _safe_divide(out["volume"], out["avg_volume_20"])
        out["turnover_ratio_20"] = _safe_divide(out["turnover"], out["avg_turnover_20"])
        previous_close = out["close"].shift(1)
        out["true_range"] = pd.concat(
            [
                out["high"] - out["low"],
                (out["high"] - previous_close).abs(),
                (out["low"] - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        out["atr14"] = out["true_range"].rolling(14, min_periods=14).mean()
        out["atr_pct"] = _safe_divide(out["atr14"], out["close"])
        out["swing_high_20"] = out["high"].rolling(20, min_periods=1).max()
        out["swing_low_20"] = out["low"].rolling(20, min_periods=1).min()
        out["swing_high_60"] = out["high"].rolling(60, min_periods=1).max()
        out["swing_low_60"] = out["low"].rolling(60, min_periods=1).min()
        out["previous_20d_high"] = out["high"].shift(1).rolling(20, min_periods=1).max()
        out["previous_60d_high"] = out["high"].shift(1).rolling(60, min_periods=1).max()
        candle_range = (out["high"] - out["low"]).replace(0, np.nan)
        out["upper_shadow_ratio"] = (out["high"] - out[["open", "close"]].max(axis=1)) / candle_range
        out["lower_shadow_ratio"] = (out[["open", "close"]].min(axis=1) - out["low"]) / candle_range
        out["history_days"] = np.arange(1, len(out) + 1)
        return out


class FeatureReadinessCheck:
    def apply(self, latest_rows: pd.DataFrame) -> pd.DataFrame:
        working = latest_rows.copy()
        missing_fields: list[list[str]] = []
        scores: list[float] = []
        for _, row in working.iterrows():
            row_missing = [
                f"missing_{field}"
                for field in FEATURE_READINESS_FIELDS
                if field not in working.columns or pd.isna(row.get(field))
            ]
            missing_fields.append(row_missing)
            scores.append(round((len(FEATURE_READINESS_FIELDS) - len(row_missing)) / len(FEATURE_READINESS_FIELDS), 4))
        working["missing_feature_fields"] = missing_fields
        working["feature_readiness_pass"] = working["missing_feature_fields"].map(lambda items: len(items) == 0)
        working["feature_readiness_score"] = scores
        return working


@dataclass(frozen=True)
class LocalHistoryPipelineResult:
    full_history_df: pd.DataFrame
    feature_history_df: pd.DataFrame
    scanner_input_df: pd.DataFrame
    coverage_df: pd.DataFrame
    latest_date: str | None
    append_report: dict[str, int | str]


def build_local_history_scanner_input(
    history_dir: str | Path = "data/history",
    cfg: ScannerConfig | UniverseConfig | None = None,
    latest_close_df: pd.DataFrame | None = None,
) -> LocalHistoryPipelineResult:
    universe_cfg = cfg.universe if hasattr(cfg, "universe") else cfg or UniverseConfig()
    loader = HistoryDataLoader(history_dir)
    append_report = loader.append_latest_close(latest_close_df)
    full_history = loader.load_full_history()
    if full_history.empty:
        return LocalHistoryPipelineResult(full_history, full_history.copy(), full_history.copy(), pd.DataFrame(), None, append_report)

    feature_history = FeatureBuilder().build(full_history)
    latest_ts = pd.to_datetime(feature_history["date"], errors="coerce").max().normalize()
    coverage = HistoryCoverageChecker(universe_cfg.min_holding_history_days).check(feature_history, latest_ts)
    latest_rows = (
        feature_history.sort_values(["symbol", "date"])
        .groupby("symbol", as_index=False, sort=True)
        .tail(1)
        .reset_index(drop=True)
    )
    latest_rows = latest_rows.drop(columns=[column for column in coverage.columns if column in latest_rows.columns and column != "symbol"])
    scanner_input = latest_rows.merge(coverage, on="symbol", how="left")
    if "industry" not in scanner_input.columns:
        scanner_input["industry"] = "Unknown"
    else:
        scanner_input["industry"] = scanner_input["industry"].fillna("Unknown").replace("", "Unknown")
    if "market" not in scanner_input.columns:
        scanner_input["market"] = "TW"
    else:
        scanner_input["market"] = scanner_input["market"].fillna("TW").replace("", "TW")
    if "name" not in scanner_input.columns:
        scanner_input["name"] = scanner_input["symbol"]
    else:
        scanner_input["name"] = scanner_input["name"].fillna(scanner_input["symbol"])
    scanner_input = FeatureReadinessCheck().apply(scanner_input)
    scanner_input["latest_row_date"] = pd.to_datetime(scanner_input["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    scanner_input["daily_data_quality_score"] = 1.0
    scanner_input["history_readiness_score"] = pd.to_numeric(scanner_input["history_days"], errors="coerce").clip(upper=universe_cfg.min_holding_history_days) / universe_cfg.min_holding_history_days
    scanner_input["strategy_readiness_score"] = (
        scanner_input["daily_data_quality_score"] + scanner_input["history_readiness_score"] + scanner_input["feature_readiness_score"]
    ) / 3.0
    return LocalHistoryPipelineResult(
        full_history_df=full_history,
        feature_history_df=feature_history,
        scanner_input_df=scanner_input,
        coverage_df=coverage,
        latest_date=latest_ts.strftime("%Y-%m-%d") if pd.notna(latest_ts) else None,
        append_report=append_report,
    )


def scanner_input_to_candidates(scanner_input_df: pd.DataFrame, feature_history_df: pd.DataFrame) -> list[dict]:
    history_by_symbol = {
        str(symbol): group.sort_values("date").reset_index(drop=True)
        for symbol, group in feature_history_df.groupby("symbol", sort=True)
    }
    candidates: list[dict] = []
    for _, row in scanner_input_df.iterrows():
        symbol = str(row["symbol"])
        bars = history_by_symbol.get(symbol, pd.DataFrame([row.to_dict()]))
        name = str(row.get("name") or symbol)
        market = str(row.get("market") or "TW")
        industry = str(row.get("industry") or "Unknown")
        latest_row = row.to_dict()
        entry = UniverseEntry(symbol=symbol, name=name, market=market, industry=industry, theme_tags=tuple(), is_active=True)
        candidates.append(
            {
                "symbol": symbol,
                "name": name,
                "market": market,
                "industry": industry,
                "theme_tags": tuple(),
                "close": float(row["close"]) if pd.notna(row.get("close")) else None,
                "avg_volume_20": float(row["avg_volume_20"]) if pd.notna(row.get("avg_volume_20")) else None,
                "avg_turnover_20": float(row["avg_turnover_20"]) if pd.notna(row.get("avg_turnover_20")) else None,
                "market_cap": pd.to_numeric(row.get("market_cap"), errors="coerce"),
                "listing_days": int(row.get("history_days", len(bars))) if pd.notna(row.get("history_days")) else len(bars),
                "ma20": float(row["ma20"]) if pd.notna(row.get("ma20")) else None,
                "ma60": float(row["ma60"]) if pd.notna(row.get("ma60")) else None,
                "ma20_slope": float(row["ma20_slope"]) if pd.notna(row.get("ma20_slope")) else None,
                "latest_row": latest_row,
                "bars": bars,
                "entry": entry,
            }
        )
    return candidates
