"""Universe filtering logic for building a broad but tradable stock pool."""

from __future__ import annotations

import pandas as pd

from .config import UniverseConfig


def debug_symbol_paths(row: pd.Series, config: UniverseConfig) -> dict:
    """Debug whether a single row passes base filters and each universe path."""
    filter_engine = UniverseFilter(config)
    fail_reasons: list[str] = []

    pass_base_filters = filter_engine._row_passes_base_filters(row, fail_reasons)
    pass_active_volume_path = False
    pass_quality_swing_path = False

    if pass_base_filters:
        active_reasons: list[str] = []
        quality_reasons: list[str] = []
        pass_active_volume_path = filter_engine._row_passes_active_volume_path(row, active_reasons)
        pass_quality_swing_path = filter_engine._row_passes_quality_swing_path(row, quality_reasons)
        fail_reasons.extend([f"active:{reason}" for reason in active_reasons])
        fail_reasons.extend([f"quality:{reason}" for reason in quality_reasons])

    return {
        "symbol": str(row.get("symbol", "UNKNOWN")),
        "pass_base_filters": pass_base_filters,
        "pass_active_volume_path": pass_active_volume_path,
        "pass_quality_swing_path": pass_quality_swing_path,
        "fail_reasons": fail_reasons,
    }


class UniverseFilter:
    """Filter a snapshot dataframe into a loose tradable universe with multiple inclusion paths."""

    REQUIRED_BASE_COLUMNS = ("symbol", "industry", "close")
    REQUIRED_ACTIVE_COLUMNS = ("symbol", "avg_volume_20", "avg_turnover_20", "market_cap")
    REQUIRED_QUALITY_COLUMNS = ("symbol", "close", "avg_volume_20", "avg_turnover_20", "market_cap")
    HISTORY_COLUMN_CANDIDATES = ("listing_days", "history_rows", "available_history_days")
    TREND_COLUMN_CANDIDATES = ("ma20", "ma60", "ma20_slope")

    def __init__(self, config: UniverseConfig):
        self.config = config
        self.last_summary: dict[str, int] = {}

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build final universe from multiple inclusion paths."""
        raw_count = len(df)
        base = self.apply_base_filters(df)
        active_df = self.build_active_volume_universe(base)
        quality_df = self.build_quality_swing_universe(base)
        final = self._union_paths(active_df, quality_df)

        active_symbols = set(active_df["symbol"].astype(str)) if not active_df.empty else set()
        quality_symbols = set(quality_df["symbol"].astype(str)) if not quality_df.empty else set()
        both_symbols = active_symbols & quality_symbols

        self.last_summary = {
            "raw_count": raw_count,
            "after_base_filters": len(base),
            "active_volume_count": len(active_df),
            "quality_swing_count": len(quality_df),
            "union_count": len(final),
            "active_only_count": len(active_symbols - quality_symbols),
            "quality_only_count": len(quality_symbols - active_symbols),
            "both_count": len(both_symbols),
        }
        return final.reset_index(drop=True)

    def apply_base_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Common baseline filters shared by all paths."""
        self._require_columns(df, self.REQUIRED_BASE_COLUMNS, "base filters")
        history_col = self._resolve_history_column(df)

        working = df.copy()
        working["close"] = pd.to_numeric(working["close"], errors="coerce")
        working[history_col] = pd.to_numeric(working[history_col], errors="coerce")

        working = working.dropna(subset=["symbol", "industry", "close", history_col]).copy()
        working = working[working["close"] >= self.config.history_minimum_close]
        working = working[working[history_col] >= self.config.min_holding_history_days]

        if self.config.industries and "All" not in self.config.industries:
            working = working[working["industry"].isin(self.config.industries)]

        return working.reset_index(drop=True)

    def build_active_volume_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Universe path A: active / high-share-volume names."""
        self._require_columns(df, self.REQUIRED_ACTIVE_COLUMNS, "active volume universe")
        working = df.copy()
        working["avg_volume_20"] = pd.to_numeric(working["avg_volume_20"], errors="coerce")
        working["avg_turnover_20"] = pd.to_numeric(working["avg_turnover_20"], errors="coerce")
        working["market_cap"] = pd.to_numeric(working["market_cap"], errors="coerce")
        working = working.dropna(subset=["avg_volume_20", "avg_turnover_20"]).copy()
        working["market_cap_bucket"] = working.apply(self.assign_market_cap_bucket, axis=1)
        working["required_turnover"] = working["market_cap_bucket"].map(self.required_turnover_by_bucket)
        working["required_turnover"] = working["required_turnover"].clip(lower=self.config.min_avg_turnover)

        active = working[
            (working["avg_volume_20"] >= self.config.min_avg_volume_shares)
            & (working["avg_turnover_20"] >= working["required_turnover"])
        ].copy()
        active["universe_entry_path"] = "active_volume"
        return self._apply_relative_rank_filter(active)

    def build_quality_swing_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Universe path B: high-turnover, large/mid cap, structurally strong swing candidates."""
        if not self.config.quality_path_enabled:
            return df.head(0).copy()

        self._require_columns(df, self.REQUIRED_QUALITY_COLUMNS, "quality swing universe")
        working = df.copy()
        numeric_columns = ["close", "avg_turnover_20", "market_cap", "avg_volume_20"]
        for column in numeric_columns:
            working[column] = pd.to_numeric(working[column], errors="coerce")
        working = working.dropna(subset=numeric_columns).copy()

        quality = working[
            (working["close"] >= self.config.quality_path_min_close)
            & (working["avg_turnover_20"] >= self.config.quality_path_min_avg_turnover)
            & (working["market_cap"] >= self.config.quality_path_min_market_cap)
            & (working["avg_volume_20"] >= self.config.quality_path_min_avg_volume_shares)
        ].copy()

        if self.config.quality_path_require_trend:
            self._ensure_quality_trend_columns(quality)
            quality["ma20"] = pd.to_numeric(quality["ma20"], errors="coerce")
            quality["ma60"] = pd.to_numeric(quality["ma60"], errors="coerce")
            quality["ma20_slope"] = pd.to_numeric(quality["ma20_slope"], errors="coerce")
            quality = quality.dropna(subset=["ma20"]).copy()
            quality = quality[
                (quality["close"] > quality["ma20"])
                & (
                    (quality["ma20"] > quality["ma60"])
                    | (quality["ma20_slope"] > 0)
                )
            ].copy()

        quality["universe_entry_path"] = "quality_swing"
        quality = quality.sort_values(["avg_turnover_20", "symbol"], ascending=[False, True]).reset_index(drop=True)
        return quality

    def assign_market_cap_bucket(self, row: pd.Series) -> str:
        """Return large_cap / mid_cap / small_cap / default."""
        market_cap = pd.to_numeric(row.get("market_cap"), errors="coerce")
        if pd.isna(market_cap):
            return "default"
        if market_cap >= 500_000_000_000:
            return "large_cap"
        if market_cap >= 100_000_000_000:
            return "mid_cap"
        if market_cap >= 30_000_000_000:
            return "small_cap"
        return "default"

    def required_turnover_by_bucket(self, market_cap_bucket: str) -> float:
        """Return minimum required turnover for active volume path by cap bucket."""
        thresholds = {
            "large_cap": self.config.history_min_avg_turnover_large_cap,
            "mid_cap": self.config.history_min_avg_turnover_mid_cap,
            "small_cap": self.config.history_min_avg_turnover_small_cap,
            "default": self.config.history_min_avg_turnover_default,
        }
        return thresholds.get(market_cap_bucket, self.config.history_min_avg_turnover_default)

    def debug_summary(self) -> dict[str, int]:
        """Return latest apply() summary."""
        return dict(self.last_summary)

    def _apply_relative_rank_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        working = df.sort_values(["avg_turnover_20", "symbol"], ascending=[False, True]).reset_index(drop=True)
        if self.config.universe_top_n_by_daily_volume > 0:
            working = working.head(self.config.universe_top_n_by_daily_volume).reset_index(drop=True)
        if self.config.universe_drop_bottom_pct > 0:
            drop_count = int(len(working) * self.config.universe_drop_bottom_pct)
            if drop_count > 0 and len(working) - drop_count > 0:
                working = working.iloc[: len(working) - drop_count]
        return working.reset_index(drop=True)

    def _union_paths(self, active_df: pd.DataFrame, quality_df: pd.DataFrame) -> pd.DataFrame:
        if active_df.empty and quality_df.empty:
            return pd.DataFrame(columns=list(set(active_df.columns) | set(quality_df.columns)) + ["universe_entry_path"])

        active_map = {str(row["symbol"]): row for _, row in active_df.iterrows()}
        quality_map = {str(row["symbol"]): row for _, row in quality_df.iterrows()}
        all_symbols = sorted(set(active_map) | set(quality_map))
        union_rows: list[dict] = []

        for symbol in all_symbols:
            active_row = active_map.get(symbol)
            quality_row = quality_map.get(symbol)
            source_row = active_row if active_row is not None else quality_row
            if source_row is None:
                continue
            row_dict = source_row.to_dict()
            if active_row is not None and quality_row is not None:
                row_dict["universe_entry_path"] = "both"
            elif active_row is not None:
                row_dict["universe_entry_path"] = "active_volume"
            else:
                row_dict["universe_entry_path"] = "quality_swing"
            union_rows.append(row_dict)

        final = pd.DataFrame(union_rows)
        if "avg_turnover_20" in final.columns:
            final = final.sort_values(["avg_turnover_20", "symbol"], ascending=[False, True]).reset_index(drop=True)
        return final

    def _ensure_quality_trend_columns(self, df: pd.DataFrame) -> None:
        missing = [column for column in self.TREND_COLUMN_CANDIDATES if column not in df.columns]
        if missing:
            raise ValueError(
                "Missing required trend columns for quality swing universe: "
                + ", ".join(missing)
                + ". Upstream should provide ma20 / ma60 / ma20_slope."
            )

    @classmethod
    def _require_columns(cls, df: pd.DataFrame, columns: tuple[str, ...], stage: str) -> None:
        missing = [column for column in columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for {stage}: {', '.join(missing)}")

    @classmethod
    def _resolve_history_column(cls, df: pd.DataFrame) -> str:
        for candidate in cls.HISTORY_COLUMN_CANDIDATES:
            if candidate in df.columns:
                return candidate
        raise ValueError(
            "Missing required history column for base filters: expected one of "
            + ", ".join(cls.HISTORY_COLUMN_CANDIDATES)
        )

    def _row_passes_base_filters(self, row: pd.Series, fail_reasons: list[str]) -> bool:
        history_column = None
        for candidate in self.HISTORY_COLUMN_CANDIDATES:
            if candidate in row.index:
                history_column = candidate
                break
        if history_column is None:
            fail_reasons.append("missing_history_column")
            return False

        close = pd.to_numeric(row.get("close"), errors="coerce")
        history_days = pd.to_numeric(row.get(history_column), errors="coerce")
        industry = row.get("industry")

        if pd.isna(close):
            fail_reasons.append("missing_close")
        elif close < self.config.history_minimum_close:
            fail_reasons.append("close_below_minimum")

        if pd.isna(history_days):
            fail_reasons.append("missing_history_days")
        elif history_days < self.config.min_holding_history_days:
            fail_reasons.append("insufficient_history_days")

        if self.config.industries and "All" not in self.config.industries and industry not in self.config.industries:
            fail_reasons.append("industry_not_allowed")

        return not fail_reasons

    def _row_passes_active_volume_path(self, row: pd.Series, fail_reasons: list[str]) -> bool:
        avg_volume_20 = pd.to_numeric(row.get("avg_volume_20"), errors="coerce")
        avg_turnover_20 = pd.to_numeric(row.get("avg_turnover_20"), errors="coerce")
        if pd.isna(avg_volume_20):
            fail_reasons.append("missing_avg_volume_20")
        elif avg_volume_20 < self.config.min_avg_volume_shares:
            fail_reasons.append("avg_volume_below_active_threshold")

        if pd.isna(avg_turnover_20):
            fail_reasons.append("missing_avg_turnover_20")
        else:
            required_turnover = max(
                self.config.min_avg_turnover,
                self.required_turnover_by_bucket(self.assign_market_cap_bucket(row)),
            )
            if avg_turnover_20 < required_turnover:
                fail_reasons.append("avg_turnover_below_active_threshold")

        return not fail_reasons

    def _row_passes_quality_swing_path(self, row: pd.Series, fail_reasons: list[str]) -> bool:
        if not self.config.quality_path_enabled:
            fail_reasons.append("quality_path_disabled")
            return False

        close = pd.to_numeric(row.get("close"), errors="coerce")
        avg_turnover_20 = pd.to_numeric(row.get("avg_turnover_20"), errors="coerce")
        market_cap = pd.to_numeric(row.get("market_cap"), errors="coerce")
        avg_volume_20 = pd.to_numeric(row.get("avg_volume_20"), errors="coerce")

        if pd.isna(close):
            fail_reasons.append("missing_close")
        elif close < self.config.quality_path_min_close:
            fail_reasons.append("close_below_quality_threshold")

        if pd.isna(avg_turnover_20):
            fail_reasons.append("missing_avg_turnover_20")
        elif avg_turnover_20 < self.config.quality_path_min_avg_turnover:
            fail_reasons.append("avg_turnover_below_quality_threshold")

        if pd.isna(market_cap):
            fail_reasons.append("missing_market_cap")
        elif market_cap < self.config.quality_path_min_market_cap:
            fail_reasons.append("market_cap_below_quality_threshold")

        if pd.isna(avg_volume_20):
            fail_reasons.append("missing_avg_volume_20")
        elif avg_volume_20 < self.config.quality_path_min_avg_volume_shares:
            fail_reasons.append("avg_volume_below_quality_threshold")

        if self.config.quality_path_require_trend:
            ma20 = pd.to_numeric(row.get("ma20"), errors="coerce")
            ma60 = pd.to_numeric(row.get("ma60"), errors="coerce")
            ma20_slope = pd.to_numeric(row.get("ma20_slope"), errors="coerce")
            if pd.isna(ma20):
                fail_reasons.append("missing_ma20")
            elif pd.notna(close) and close <= ma20:
                fail_reasons.append("close_not_above_ma20")

            trend_ok = False
            if pd.notna(ma20) and pd.notna(ma60) and ma20 > ma60:
                trend_ok = True
            if pd.notna(ma20_slope) and ma20_slope > 0:
                trend_ok = True
            if not trend_ok:
                fail_reasons.append("trend_structure_not_quality")

        return not fail_reasons
