"""Universe filtering logic for building a broad but tradable stock pool."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from .config import UniverseConfig


def diagnose_filter_funnel(df: pd.DataFrame, config: UniverseConfig) -> dict:
    """Apply progressive filters on the flat universe df and return per-stage survival counts.

    Stages 0-5 are computed directly on the input df (cheap, no per-symbol bars needed).
    Callers should append stage 6 (universe_filter union), 7 (trend pass), and 8/9
    (pullback/breakout scored) from the pipeline summary after run_strategy_scoring().

    Stage 5 (MA alignment) is a diagnostic proxy — the real UniverseFilter has a
    dual-path logic that is more lenient than requiring strict close >= ma20 >= ma60.
    """

    funnel: dict[str, object] = {}

    def _add(key: str, n: int, prev_key: str | None) -> None:
        funnel[key] = n
        prev = funnel.get(prev_key, 0) if prev_key else 0
        funnel[f"{key}_kill_pct"] = round((prev - n) / prev * 100, 1) if prev and prev > 0 else 0.0

    work = df.copy()
    _add("0_initial", len(work), None)

    close = pd.to_numeric(work["close"], errors="coerce")
    work = work[close.notna() & (close >= config.history_minimum_close)]
    _add("1_price_floor", len(work), "0_initial")

    if "avg_volume_20" in work.columns:
        avg_vol = pd.to_numeric(work["avg_volume_20"], errors="coerce")
        work = work[avg_vol.notna() & (avg_vol >= config.min_avg_volume_shares)]
    _add("2_volume_basic", len(work), "1_price_floor")

    if "history_pass" in work.columns:
        work = work[work["history_pass"].fillna(False).astype(bool)]
    elif "history_days" in work.columns:
        hist = pd.to_numeric(work["history_days"], errors="coerce")
        work = work[hist >= config.min_holding_history_days]
    _add("3_history_days", len(work), "2_volume_basic")

    missing = pd.Series(False, index=work.index)
    for col in ("avg_turnover_20", "ma60"):
        if col in work.columns:
            missing |= pd.to_numeric(work[col], errors="coerce").isna()
    work = work[~missing]
    _add("4_feature_readiness", len(work), "3_history_days")

    if "ma20" in work.columns and "ma60" in work.columns:
        c = pd.to_numeric(work["close"], errors="coerce")
        m20 = pd.to_numeric(work["ma20"], errors="coerce")
        m60 = pd.to_numeric(work["ma60"], errors="coerce")
        work = work[m20.notna() & m60.notna() & (c >= m20) & (m20 >= m60)]
    _add("5_ma_trend_alignment", len(work), "4_feature_readiness")

    stage_keys = [k for k in funnel if not k.endswith("_kill_pct")]
    max_kill_stage: str | None = None
    max_kill_pct = 0.0
    for k in stage_keys[1:]:
        pct = float(funnel.get(f"{k}_kill_pct", 0))
        if pct > max_kill_pct:
            max_kill_pct = pct
            max_kill_stage = k
    funnel["worst_killer_stage"] = max_kill_stage
    funnel["worst_killer_kill_pct"] = max_kill_pct
    return funnel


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
    REQUIRED_ACTIVE_COLUMNS = ("symbol", "close", "avg_volume_20", "avg_turnover_20")
    REQUIRED_QUALITY_COLUMNS = ("symbol", "close", "avg_turnover_20", "ma60", "ma60_slope", "trend_score")
    HISTORY_COLUMN_CANDIDATES = ("history_days", "listing_days", "history_rows", "available_history_days")
    TREND_COLUMN_CANDIDATES = ("ma60", "ma60_slope", "trend_score")
    FIELD_COVERAGE_COLUMNS = (
        "close",
        "volume",
        "turnover",
        "avg_volume_20",
        "avg_turnover_20",
        "ma20",
        "ma60",
        "ma120",
        "ma200",
        "ma60_slope",
        "trend_score",
        "market_cap",
        "industry",
        "history_days",
    )
    NUMERIC_DISTRIBUTION_COLUMNS = (
        "close",
        "volume",
        "turnover",
        "avg_volume_20",
        "avg_turnover_20",
        "market_cap",
        "history_days",
    )

    def __init__(self, config: UniverseConfig):
        self.config = config
        self.last_summary: dict[str, int] = {}
        self.last_debug_report: dict = {}
        self.last_rank_filter_report: dict[str, float | int | str] = {}
        self.last_industry_concentration: dict[str, float] = {}
        self.rejected_reason_report: list[dict] = []
        self._run_counts: dict[str, int] = {}

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build final universe from multiple inclusion paths."""
        self._run_counts = {
            "missing_market_cap_dropped_count": 0,
            "trend_filter_failed_count": 0,
            "adx_filter_failed_count": 0,
            "fundamental_guardrail_failed_count": 0,
        }
        raw_count = len(df)
        prepared = self._annotate_history_and_feature_readiness(self._prepare_diagnostics(df))
        base = self.apply_base_filters(prepared)
        active_df = self.build_active_volume_universe(base)
        quality_df = self.build_quality_swing_universe(base)
        final = self._union_paths(active_df, quality_df)
        final = self._apply_industry_concentration_control(final)

        active_symbols = set(active_df["symbol"].astype(str)) if not active_df.empty else set()
        quality_symbols = set(quality_df["symbol"].astype(str)) if not quality_df.empty else set()
        both_symbols = active_symbols & quality_symbols

        self.last_summary = {
            "raw_count": raw_count,
            "base_filter_pass_count": len(base),
            "after_base_filters": len(base),
            "active_volume_path_count": len(active_df),
            "quality_path_count": len(quality_df),
            "active_volume_count": len(active_df),
            "quality_swing_count": len(quality_df),
            "union_count": len(final),
            "active_only_count": len(active_symbols - quality_symbols),
            "quality_only_count": len(quality_symbols - active_symbols),
            "both_count": len(both_symbols),
            "missing_market_cap_dropped_count": self._run_counts["missing_market_cap_dropped_count"],
            "trend_filter_failed_count": self._run_counts["trend_filter_failed_count"],
            "adx_filter_failed_count": self._run_counts["adx_filter_failed_count"],
            "fundamental_guardrail_failed_count": self._run_counts["fundamental_guardrail_failed_count"],
            "final_universe_count": len(final),
        }
        self.last_debug_report = self._build_debug_report(prepared, base, active_df, quality_df, final)
        self.rejected_reason_report = self.last_debug_report.get("rejected_reason_report", [])
        return final.reset_index(drop=True)

    def apply_base_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Common baseline filters shared by all paths."""
        self._require_columns(df, self.REQUIRED_BASE_COLUMNS, "base filters")
        working = self._annotate_history_and_feature_readiness(self._prepare_diagnostics(df))
        working["close"] = pd.to_numeric(working["close"], errors="coerce")
        if "volume" in working.columns:
            working["volume"] = pd.to_numeric(working["volume"], errors="coerce")
        if "turnover" in working.columns:
            working["turnover"] = pd.to_numeric(working["turnover"], errors="coerce")

        missing_symbol = working["symbol"].isna() | working["symbol"].astype(str).str.strip().eq("")
        missing_close = working["close"].isna()
        invalid_close = working["close"].notna() & (working["close"] <= 0)
        price_below_min = working["close"].notna() & (working["close"] < self.config.history_minimum_close)
        missing_industry = working["industry"].isna() | working["industry"].astype(str).str.strip().eq("")
        non_common_stock = (
            working["is_common_stock"].eq(False)
            if "is_common_stock" in working.columns
            else pd.Series(False, index=working.index)
        )
        invalid_ohlcv = invalid_close.copy()
        if "volume" in working.columns:
            invalid_ohlcv |= working["volume"].notna() & (working["volume"] < 0)
        if "turnover" in working.columns:
            invalid_ohlcv |= working["turnover"].notna() & (working["turnover"] < 0)
        for high_low_col in ("open", "high", "low"):
            if high_low_col not in working.columns:
                working[high_low_col] = pd.NA
        high = pd.to_numeric(working["high"], errors="coerce")
        low = pd.to_numeric(working["low"], errors="coerce")
        open_ = pd.to_numeric(working["open"], errors="coerce")
        close = working["close"]
        has_ohlc = high.notna() & low.notna() & open_.notna() & close.notna()
        invalid_ohlcv |= has_ohlc & ((high < low) | (high < open_) | (high < close) | (low > open_) | (low > close))

        self._append_condition_mask(working, missing_close, "missing_close")
        self._append_condition_mask(working, invalid_ohlcv, "invalid_ohlcv")
        self._append_condition_mask(working, price_below_min, "price_below_min")
        self._append_condition_mask(working, ~working["history_pass"], "history_days_too_short")
        self._append_condition_mask(working, missing_industry, "missing_industry")
        self._append_condition_mask(working, non_common_stock, "non_common_stock")

        if self.config.industries and "All" not in self.config.industries:
            self._append_condition_mask(working, ~working["industry"].isin(self.config.industries), "industry_not_allowed")

        pass_mask = (
            ~missing_symbol
            & ~missing_close
            & ~invalid_ohlcv
            & ~price_below_min
            & working["history_pass"]
            & ~missing_industry
            & ~non_common_stock
        )
        if self.config.industries and "All" not in self.config.industries:
            pass_mask &= working["industry"].isin(self.config.industries)

        return working[pass_mask].reset_index(drop=True)

    def build_active_volume_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Universe path A: active / high-share-volume names."""
        self._require_columns(df, self.REQUIRED_ACTIVE_COLUMNS, "active volume universe")
        working = self._annotate_history_and_feature_readiness(self._prepare_diagnostics(df))
        if working.empty:
            return working.copy()
        working["close"] = pd.to_numeric(working["close"], errors="coerce")
        working["avg_volume_20"] = pd.to_numeric(working["avg_volume_20"], errors="coerce")
        working["avg_turnover_20"] = pd.to_numeric(working["avg_turnover_20"], errors="coerce")
        if "market_cap" not in working.columns:
            working["market_cap"] = pd.NA
        working["market_cap"] = pd.to_numeric(working["market_cap"], errors="coerce")
        if "adx_pass" in working.columns:
            self._run_counts["adx_filter_failed_count"] = self._run_counts.get(
                "adx_filter_failed_count", 0
            ) + int(working["adx_pass"].eq(False).sum())

        working["market_cap_bucket"] = working.apply(self.assign_market_cap_bucket, axis=1)
        working["required_turnover"] = working["market_cap_bucket"].map(self.required_turnover_by_bucket)
        missing_bucket = working["required_turnover"].isna()
        self._append_condition_mask(working, missing_bucket, "required_turnover_not_found")
        working["required_turnover"] = working["required_turnover"].fillna(self.config.history_min_avg_turnover_default)
        working["required_turnover"] = working["required_turnover"].clip(lower=self.config.min_avg_turnover)
        missing_market_cap = working["market_cap"].isna()
        self._append_warning_mask(working, missing_market_cap, "missing_market_cap_used_default_bucket")
        if self.config.drop_missing_market_cap:
            self._append_condition_mask(working, missing_market_cap, "missing_market_cap")
        working.loc[missing_market_cap, "market_cap_bucket"] = "missing"
        working.loc[missing_market_cap, "required_turnover"] = self.config.fallback_turnover_threshold

        working = self._add_liquidity_metrics(working)

        pass_mask = []
        for idx, row in working.iterrows():
            reasons: list[str] = []
            row_pass = self._row_passes_active_volume_path(row, reasons)
            current = self._normalize_reason_list(working.at[idx, "failed_conditions"])
            for reason in reasons:
                if reason not in current:
                    current.append(reason)
            working.at[idx, "failed_conditions"] = current
            pass_mask.append(row_pass)
        active = working[pd.Series(pass_mask, index=working.index)].copy()
        active = self._apply_liquidity_percentile_filter(active)
        active["universe_entry_path"] = "active_volume"
        active["trend_pass"] = active.get("trend_pass", True)
        active["adx_pass"] = active.get("adx_pass", True)
        active["fundamental_guardrail_pass"] = active.get("fundamental_guardrail_pass", True)
        return self._apply_relative_rank_filter(active)

    def build_quality_swing_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Universe path B: high-turnover, large/mid cap, structurally strong swing candidates."""
        if not self.config.quality_path_enabled:
            return df.head(0).copy()

        self._require_columns(df, self.REQUIRED_QUALITY_COLUMNS, "quality swing universe")
        working = self._annotate_history_and_feature_readiness(self._prepare_diagnostics(df))
        if working.empty:
            return working.copy()
        numeric_columns = ["close", "avg_turnover_20", "avg_volume_20", "ma60", "ma60_slope", "trend_score"]
        if "market_cap" not in working.columns:
            working["market_cap"] = pd.NA
        numeric_columns.append("market_cap")
        for column in numeric_columns:
            working[column] = pd.to_numeric(working[column], errors="coerce")
        if "adx_pass" in working.columns:
            self._run_counts["adx_filter_failed_count"] = self._run_counts.get(
                "adx_filter_failed_count", 0
            ) + int(working["adx_pass"].eq(False).sum())
        self._append_warning_mask(working, working["market_cap"].isna(), "missing_market_cap")

        pass_mask = []
        for idx, row in working.iterrows():
            reasons: list[str] = []
            row_pass = self._row_passes_quality_swing_path(row, reasons)
            current = self._normalize_reason_list(working.at[idx, "failed_conditions"])
            for reason in reasons:
                if reason not in current:
                    current.append(reason)
            working.at[idx, "failed_conditions"] = current
            pass_mask.append(row_pass)

        quality = working[pd.Series(pass_mask, index=working.index)].copy()
        quality = self._apply_fundamental_guardrails(quality)

        quality["universe_entry_path"] = "quality_swing"
        quality["trend_pass"] = True
        quality["adx_pass"] = quality.get("adx_pass", True)
        quality["fundamental_guardrail_pass"] = quality.get("fundamental_guardrail_pass", True)
        quality = self._add_liquidity_metrics(quality)
        quality = quality.sort_values(["avg_turnover_20", "symbol"], ascending=[False, True]).reset_index(drop=True)
        return quality

    def assign_market_cap_bucket(self, row: pd.Series) -> str:
        """Return large_cap / mid_cap / small_cap / default."""
        market_cap = pd.to_numeric(row.get("market_cap"), errors="coerce")
        if pd.isna(market_cap):
            return "missing"
        if market_cap >= self.config.market_cap_large_threshold:
            return "large_cap"
        if market_cap >= self.config.market_cap_mid_threshold:
            return "mid_cap"
        if market_cap >= self.config.market_cap_small_threshold:
            return "small_cap"
        return "default"

    def required_turnover_by_bucket(self, market_cap_bucket: str) -> float:
        """Return minimum required turnover for active volume path by cap bucket."""
        thresholds = {
            "large_cap": self.config.history_min_avg_turnover_large_cap,
            "mid_cap": self.config.history_min_avg_turnover_mid_cap,
            "small_cap": self.config.history_min_avg_turnover_small_cap,
            "default": self.config.history_min_avg_turnover_default,
            "missing": self.config.fallback_turnover_threshold,
        }
        return thresholds.get(market_cap_bucket, self.config.history_min_avg_turnover_default)

    def debug_summary(self) -> dict[str, int]:
        """Return latest apply() summary."""
        return dict(self.last_summary)

    def debug_report(self) -> dict:
        """Return latest detailed universe debug report."""
        return dict(self.last_debug_report)

    def _apply_relative_rank_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self.last_rank_filter_report = {"original_count": 0, "kept_count": 0, "dropped_count": 0, "drop_ratio": 0.0}
            return df.copy()
        original_count = len(df)
        sort_column = "liquidity_capacity_score" if "liquidity_capacity_score" in df.columns else "avg_turnover_20"
        working = df.sort_values([sort_column, "avg_turnover_20", "symbol"], ascending=[False, False, True]).reset_index(drop=True)
        reason = "kept_all"

        if original_count < self.config.universe_target_min:
            kept = working
            reason = "below_target_min_no_bottom_drop"
        elif original_count <= self.config.universe_target_max:
            kept = working
            reason = "within_target_range"
        else:
            limit = self.config.max_active_volume_universe or self.config.universe_top_n_by_daily_volume
            if limit > 0:
                working = working.head(limit).reset_index(drop=True)
            target = self.config.universe_target_max or len(working)
            kept = working.head(target).copy()
            reason = "ranked_to_target_max"
            if self.config.drop_bottom_percentile > 0 and len(kept) > self.config.universe_target_min:
                drop_count = int(len(kept) * self.config.drop_bottom_percentile)
                if drop_count > 0 and len(kept) - drop_count >= self.config.universe_target_min:
                    kept = kept.iloc[: len(kept) - drop_count].copy()
                    reason = "ranked_to_target_max_drop_bottom"

        dropped_count = original_count - len(kept)
        self.last_rank_filter_report = {
            "original_count": original_count,
            "kept_count": len(kept),
            "dropped_count": dropped_count,
            "drop_ratio": dropped_count / original_count if original_count else 0.0,
            "reason": reason,
        }
        kept.attrs["rank_filter_report"] = dict(self.last_rank_filter_report)
        return kept.reset_index(drop=True)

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

    def _prepare_diagnostics(self, df: pd.DataFrame) -> pd.DataFrame:
        working = df.copy()
        if "failed_conditions" not in working.columns:
            working["failed_conditions"] = [[] for _ in range(len(working))]
        else:
            working["failed_conditions"] = working["failed_conditions"].apply(self._normalize_reason_list)
        if "warning_flags" not in working.columns:
            working["warning_flags"] = [[] for _ in range(len(working))]
        else:
            working["warning_flags"] = working["warning_flags"].apply(self._normalize_reason_list)
        if "trend_pass" not in working.columns:
            working["trend_pass"] = True
        if "adx_pass" not in working.columns:
            working["adx_pass"] = True
        if "fundamental_guardrail_pass" not in working.columns:
            working["fundamental_guardrail_pass"] = True
        return working

    def _annotate_history_and_feature_readiness(self, df: pd.DataFrame) -> pd.DataFrame:
        working = self._prepare_diagnostics(df)
        history_col = None
        for candidate in self.HISTORY_COLUMN_CANDIDATES:
            if candidate in working.columns:
                history_col = candidate
                break
        if history_col is None:
            working["history_days"] = pd.NA
        else:
            working["history_days"] = pd.to_numeric(working[history_col], errors="coerce")
        computed_history_pass = working["history_days"] >= self.config.min_holding_history_days
        if "history_pass" in working.columns:
            working["history_pass"] = computed_history_pass & working["history_pass"].fillna(False).astype(bool)
        else:
            working["history_pass"] = computed_history_pass
        if "history_fail_reason" not in working.columns:
            working["history_fail_reason"] = ""
        else:
            working["history_fail_reason"] = working["history_fail_reason"].fillna("").astype(str)
        missing_history = working["history_days"].isna()
        short_history = working["history_days"].notna() & ~working["history_pass"]
        working.loc[missing_history & working["history_fail_reason"].eq(""), "history_fail_reason"] = "missing_history_days"
        working.loc[short_history & working["history_fail_reason"].eq(""), "history_fail_reason"] = "history_days_too_short"
        self._append_condition_mask(working, missing_history | short_history, "history_days_too_short")

        readiness_columns = {
            "avg_volume_20": "missing_avg_volume_20",
            "avg_turnover_20": "missing_avg_turnover_20",
            "ma60": "missing_ma60",
            "ma200": "missing_ma200",
            "atr14": "missing_atr14",
            "rsi14": "missing_rsi14",
        }
        for column, reason in readiness_columns.items():
            if column not in working.columns:
                working[column] = pd.NA
            missing = pd.to_numeric(working[column], errors="coerce").isna()
            self._append_condition_mask(working, missing, reason)
        if "missing_feature_fields" not in working.columns:
            working["missing_feature_fields"] = [[] for _ in range(len(working))]
        else:
            working["missing_feature_fields"] = working["missing_feature_fields"].apply(self._normalize_reason_list)
        if "feature_readiness_pass" not in working.columns:
            working["feature_readiness_pass"] = working["missing_feature_fields"].map(lambda fields: len(fields) == 0)
        else:
            working["feature_readiness_pass"] = working["feature_readiness_pass"].fillna(False).astype(bool)
        if "feature_readiness_score" not in working.columns:
            working["feature_readiness_score"] = working["feature_readiness_pass"].astype(float)
        self._append_condition_mask(working, ~working["feature_readiness_pass"], "feature_readiness_failed")
        return working

    @staticmethod
    def _normalize_reason_list(value: object) -> list[str]:
        if isinstance(value, list):
            return [str(item) for item in value]
        if isinstance(value, tuple) or isinstance(value, set):
            return [str(item) for item in value]
        if value is None:
            return []
        try:
            if pd.isna(value):
                return []
        except TypeError:
            pass
        return [str(value)]

    def _count_condition(self, df: pd.DataFrame, reason: str) -> int:
        if "failed_conditions" not in df.columns:
            return 0
        return int(df["failed_conditions"].apply(lambda items: reason in self._normalize_reason_list(items)).sum())

    def _build_debug_report(
        self,
        source_df: pd.DataFrame,
        base_df: pd.DataFrame,
        active_df: pd.DataFrame,
        quality_df: pd.DataFrame,
        final_df: pd.DataFrame,
    ) -> dict:
        annotated = self._annotate_history_and_feature_readiness(self._prepare_diagnostics(source_df))
        base_reasons: Counter[str] = Counter()
        active_reasons: Counter[str] = Counter()
        quality_reasons: Counter[str] = Counter()
        rejected_rows: list[dict] = []

        for _, row in annotated.iterrows():
            symbol_reasons: list[str] = []
            base_failures: list[str] = []
            base_pass = self._row_passes_base_filters(row, base_failures)
            base_reasons.update(base_failures)
            symbol_reasons.extend(base_failures)
            if base_pass:
                active_failures: list[str] = []
                quality_failures: list[str] = []
                self._row_passes_active_volume_path(row, active_failures)
                self._row_passes_quality_swing_path(row, quality_failures)
                active_reasons.update(active_failures)
                quality_reasons.update(quality_failures)
                if active_failures and quality_failures:
                    symbol_reasons.extend([f"active:{reason}" for reason in active_failures])
                    symbol_reasons.extend([f"quality:{reason}" for reason in quality_failures])
            if symbol_reasons and len(rejected_rows) < 20:
                rejected_rows.append(self._rejected_sample(row, symbol_reasons))

        turnover_series = pd.to_numeric(annotated.get("avg_turnover_20"), errors="coerce")
        turnover_unit_suspect = bool(turnover_series.notna().any() and turnover_series.median() < 100_000)
        if turnover_unit_suspect:
            active_reasons["turnover_unit_suspect"] += int(len(annotated))

        suggested_fix = self._suggest_fix(base_reasons, active_reasons, quality_reasons, turnover_unit_suspect)
        return {
            "field_coverage": self._field_coverage(annotated),
            "numeric_distribution": self._numeric_distribution(annotated),
            "base_filter_fail_reasons": dict(base_reasons),
            "active_volume_fail_reasons": dict(active_reasons),
            "quality_path_fail_reasons": dict(quality_reasons),
            "trend_filter_fail_reasons": {},
            "turnover_unit_suspect": turnover_unit_suspect,
            "rejected_samples": rejected_rows,
            "rejected_reason_report": [
                self._rejected_reason_record(row, self._symbol_rejection_reasons(row, final_df))
                for _, row in annotated.iterrows()
                if self._symbol_rejection_reasons(row, final_df)
            ],
            "stage_counts": {
                "raw_count": len(source_df),
                "after_base_filters": len(base_df),
                "active_volume_count": len(active_df),
                "quality_swing_count": len(quality_df),
                "union_count": len(final_df),
            },
            "suggested_fix": suggested_fix,
        }

    def _symbol_rejection_reasons(self, row: pd.Series, final_df: pd.DataFrame) -> list[str]:
        symbol = str(row.get("symbol", ""))
        if not final_df.empty and symbol in set(final_df["symbol"].astype(str)):
            return []
        reasons: list[str] = []
        base_failures: list[str] = []
        if not self._row_passes_base_filters(row, base_failures):
            reasons.extend(base_failures)
            return reasons
        active_failures: list[str] = []
        quality_failures: list[str] = []
        self._row_passes_active_volume_path(row, active_failures)
        self._row_passes_quality_swing_path(row, quality_failures)
        reasons.extend([f"active:{reason}" for reason in active_failures])
        reasons.extend([f"quality:{reason}" for reason in quality_failures])
        return reasons

    def _rejected_reason_record(self, row: pd.Series, reasons: list[str]) -> dict:
        avg_turnover_60 = row.get("avg_turnover_60")
        if pd.isna(pd.to_numeric(avg_turnover_60, errors="coerce")) and "turnover" in row:
            avg_turnover_60 = row.get("turnover")
        return {
            "symbol": str(row.get("symbol", "UNKNOWN")),
            "rejected_stage": "universe",
            "rejected_reason": reasons[0] if reasons else "unknown",
            "close": self._json_scalar(row.get("close")),
            "avg_volume_shares": self._json_scalar(row.get("avg_volume_20")),
            "avg_turnover_20d": self._json_scalar(row.get("avg_turnover_20")),
            "avg_turnover_60d": self._json_scalar(avg_turnover_60),
            "market_cap": self._json_scalar(row.get("market_cap")),
            "history_days": self._json_scalar(row.get("history_days")),
            "failed_conditions": reasons,
        }

    def _field_coverage(self, df: pd.DataFrame) -> dict[str, float]:
        coverage: dict[str, float] = {}
        total = len(df)
        for column in self.FIELD_COVERAGE_COLUMNS:
            if column not in df.columns or total == 0:
                coverage[column] = 0.0
                continue
            if column == "industry":
                valid = df[column].notna() & ~df[column].astype(str).str.strip().eq("")
            else:
                valid = pd.to_numeric(df[column], errors="coerce").notna()
            coverage[column] = round(float(valid.sum() / total), 4)
        return coverage

    def _numeric_distribution(self, df: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
        result: dict[str, dict[str, float | int | None]] = {}
        for column in self.NUMERIC_DISTRIBUTION_COLUMNS:
            series = pd.to_numeric(df[column], errors="coerce").dropna() if column in df.columns else pd.Series(dtype="float64")
            if series.empty:
                result[column] = {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None, "mean": None}
                continue
            result[column] = {
                "count": int(series.count()),
                "min": float(series.min()),
                "p25": float(series.quantile(0.25)),
                "median": float(series.median()),
                "p75": float(series.quantile(0.75)),
                "max": float(series.max()),
                "mean": float(series.mean()),
            }
        return result

    def _rejected_sample(self, row: pd.Series, reasons: list[str]) -> dict:
        columns = [
            "symbol",
            "close",
            "volume",
            "turnover",
            "avg_volume_20",
            "avg_turnover_20",
            "market_cap",
            "history_days",
            "ma60",
            "ma200",
            "trend_score",
        ]
        sample = {column: self._json_scalar(row.get(column)) for column in columns}
        sample["failed_conditions"] = reasons
        return sample

    @staticmethod
    def _json_scalar(value: object) -> object:
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except TypeError:
            pass
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                return value
        return value

    @staticmethod
    def _suggest_fix(
        base_reasons: Counter[str],
        active_reasons: Counter[str],
        quality_reasons: Counter[str],
        turnover_unit_suspect: bool,
    ) -> list[str]:
        suggestions: list[str] = []
        if base_reasons.get("history_days_too_short", 0) > 0:
            suggestions.append("Backfill clean EOD history to at least 250 valid trading bars before universe filtering.")
        if active_reasons.get("missing_avg_turnover_20", 0) > 0 or active_reasons.get("missing_avg_volume_20", 0) > 0:
            suggestions.append("Compute rolling volume and turnover features before UniverseFilter.")
        if active_reasons.get("avg_turnover_20_below_threshold", 0) > 0:
            suggestions.append("Inspect avg_turnover_20 distribution and required turnover by market-cap bucket.")
        if turnover_unit_suspect:
            suggestions.append("avg_turnover_20 median is below 100,000; verify turnover units in normalize layer before changing thresholds.")
        if quality_reasons.get("missing_ma60", 0) > 0 or quality_reasons.get("missing_ma60_slope", 0) > 0:
            suggestions.append("Compute ma60 and ma60_slope from valid history before quality path.")
        if not suggestions:
            suggestions.append("Universe data fields look populated; inspect threshold distributions before changing strategy score gates.")
        return suggestions

    def _append_condition_mask(self, df: pd.DataFrame, mask: pd.Series, reason: str) -> None:
        if "failed_conditions" not in df.columns:
            df["failed_conditions"] = [[] for _ in range(len(df))]
        for idx in df.index[mask.fillna(False)]:
            current = list(df.at[idx, "failed_conditions"])
            if reason not in current:
                current.append(reason)
            df.at[idx, "failed_conditions"] = current

    def _append_warning_mask(self, df: pd.DataFrame, mask: pd.Series, reason: str) -> None:
        if "warning_flags" not in df.columns:
            df["warning_flags"] = [[] for _ in range(len(df))]
        for idx in df.index[mask.fillna(False)]:
            current = list(df.at[idx, "warning_flags"])
            if reason not in current:
                current.append(reason)
            df.at[idx, "warning_flags"] = current

    def _add_liquidity_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            working = df.copy()
            working["liquidity_rank_pct"] = pd.Series(dtype="float64")
            working["liquidity_capacity_score"] = pd.Series(dtype="float64")
            return working
        working = df.copy()
        working["avg_turnover_20"] = pd.to_numeric(working["avg_turnover_20"], errors="coerce")
        working["liquidity_rank_pct"] = working["avg_turnover_20"].rank(method="first", pct=True)
        atr_pct = self._resolve_atr_pct(working)
        missing_atr = atr_pct.isna()
        self._append_condition_mask(working, missing_atr, "missing_atr_pct_20")
        denominator = atr_pct.clip(lower=self.config.liquidity_capacity_epsilon)
        working["liquidity_capacity_score"] = working["avg_turnover_20"] / denominator
        working.loc[missing_atr, "liquidity_capacity_score"] = pd.NA
        return working

    def _resolve_atr_pct(self, df: pd.DataFrame) -> pd.Series:
        if "atr_pct_20" in df.columns:
            return pd.to_numeric(df["atr_pct_20"], errors="coerce")
        if "atr_20" in df.columns and "close" in df.columns:
            atr_20 = pd.to_numeric(df["atr_20"], errors="coerce")
            close = pd.to_numeric(df["close"], errors="coerce")
            return atr_20 / close.replace(0, pd.NA)
        if "atr_pct" in df.columns:
            return pd.to_numeric(df["atr_pct"], errors="coerce")
        return pd.Series(pd.NA, index=df.index, dtype="Float64")

    def _apply_liquidity_percentile_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or not self.config.use_liquidity_percentile_filter:
            return df.copy()
        working = df.copy()
        if "liquidity_rank_pct" not in working.columns:
            working = self._add_liquidity_metrics(working)
        kept = working[working["liquidity_rank_pct"] >= self.config.liquidity_percentile_keep].copy()
        if len(kept) < self.config.minimum_universe_size:
            relaxed = working[working["liquidity_rank_pct"] >= self.config.active_volume_keep_percentile].copy()
            if len(relaxed) >= self.config.minimum_universe_size:
                kept = relaxed
            else:
                kept = working[working["avg_turnover_20"] >= working["required_turnover"]].copy()
                if len(kept) < self.config.minimum_universe_size and len(working) >= self.config.minimum_universe_size:
                    kept = working.sort_values(["avg_turnover_20", "symbol"], ascending=[False, True]).head(self.config.minimum_universe_size).copy()
        return kept.reset_index(drop=True)

    def _apply_fundamental_guardrails(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        working = df.copy()
        working["fundamental_guardrail_pass"] = True
        if not self.config.enable_fundamental_guardrails:
            return working

        checks: list[tuple[str, str, str, float | None]] = []
        if self.config.require_positive_operating_cash_flow:
            checks.append(("operating_cash_flow", "missing_operating_cash_flow", "negative_operating_cash_flow", 0.0))
        if self.config.require_positive_free_cash_flow:
            checks.append(("free_cash_flow", "missing_free_cash_flow", "negative_free_cash_flow", 0.0))
        if self.config.min_revenue_yoy_growth is not None:
            checks.append(("revenue_yoy_growth", "missing_revenue_yoy_growth", "weak_revenue_growth", self.config.min_revenue_yoy_growth))
        if self.config.min_ebit_margin is not None:
            checks.append(("ebit_margin", "missing_ebit_margin", "weak_ebit_margin", self.config.min_ebit_margin))

        pass_mask = pd.Series(True, index=working.index)
        for column, missing_reason, fail_reason, threshold in checks:
            values = pd.to_numeric(working[column], errors="coerce") if column in working.columns else pd.Series(pd.NA, index=working.index)
            missing = values.isna()
            if self.config.strict_fundamental_data:
                self._append_condition_mask(working, missing, missing_reason)
                pass_mask &= ~missing
            else:
                self._append_warning_mask(working, missing, missing_reason)
            if threshold is not None:
                failed = values < threshold
                self._append_condition_mask(working, failed, fail_reason)
                pass_mask &= ~failed.fillna(False)

        if self.config.max_debt_to_equity is not None:
            values = pd.to_numeric(working["debt_to_equity"], errors="coerce") if "debt_to_equity" in working.columns else pd.Series(pd.NA, index=working.index)
            missing = values.isna()
            if self.config.strict_fundamental_data:
                self._append_condition_mask(working, missing, "missing_debt_to_equity")
                pass_mask &= ~missing
            else:
                self._append_warning_mask(working, missing, "missing_debt_to_equity")
            failed = values > self.config.max_debt_to_equity
            self._append_condition_mask(working, failed, "high_debt_to_equity")
            pass_mask &= ~failed.fillna(False)

        self._append_condition_mask(working, ~pass_mask, "fundamental_guardrail_failed")
        self._run_counts["fundamental_guardrail_failed_count"] = self._run_counts.get(
            "fundamental_guardrail_failed_count", 0
        ) + int((~pass_mask).sum())
        working["fundamental_guardrail_pass"] = pass_mask
        return working[pass_mask].copy()

    def _apply_industry_concentration_control(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self.last_industry_concentration = {}
            return df.copy()
        working = df.copy()
        counts = working["industry"].fillna("UNKNOWN").astype(str).value_counts()
        self.last_industry_concentration = (counts / len(working)).round(4).to_dict()
        if len(working) <= self.config.universe_target_max:
            return working
        if self.config.max_industry_weight is None and self.config.max_symbols_per_industry is None:
            return working

        target_max = self.config.universe_target_max or len(working)
        per_industry_limit = self.config.max_symbols_per_industry
        if per_industry_limit is None and self.config.max_industry_weight is not None:
            per_industry_limit = max(1, int(target_max * self.config.max_industry_weight))
        if per_industry_limit is None:
            return working.head(target_max).copy()

        sort_column = "liquidity_capacity_score" if "liquidity_capacity_score" in working.columns else "avg_turnover_20"
        ranked = working.sort_values([sort_column, "avg_turnover_20", "symbol"], ascending=[False, False, True])
        kept_rows: list[pd.Series] = []
        industry_counts: dict[str, int] = {}
        for _, row in ranked.iterrows():
            industry = str(row.get("industry", "UNKNOWN"))
            if industry_counts.get(industry, 0) >= per_industry_limit:
                continue
            kept_rows.append(row)
            industry_counts[industry] = industry_counts.get(industry, 0) + 1
            if len(kept_rows) >= target_max:
                break
        controlled = pd.DataFrame(kept_rows)
        if not controlled.empty:
            counts = controlled["industry"].fillna("UNKNOWN").astype(str).value_counts()
            self.last_industry_concentration = (counts / len(controlled)).round(4).to_dict()
        return controlled.reset_index(drop=True)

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
        close = pd.to_numeric(row.get("close"), errors="coerce")
        volume = pd.to_numeric(row.get("volume"), errors="coerce")
        turnover = pd.to_numeric(row.get("turnover"), errors="coerce")
        history_days = pd.to_numeric(row.get("history_days"), errors="coerce")
        industry = row.get("industry")

        if pd.isna(close):
            fail_reasons.append("missing_close")
        elif close <= 0:
            fail_reasons.append("invalid_ohlcv")
        elif close < self.config.history_minimum_close:
            fail_reasons.append("price_below_min")

        if pd.notna(volume) and volume < 0:
            fail_reasons.append("invalid_ohlcv")
        if pd.notna(turnover) and turnover < 0:
            fail_reasons.append("invalid_ohlcv")
        open_ = pd.to_numeric(row.get("open"), errors="coerce")
        high = pd.to_numeric(row.get("high"), errors="coerce")
        low = pd.to_numeric(row.get("low"), errors="coerce")
        if pd.notna(open_) and pd.notna(high) and pd.notna(low) and pd.notna(close):
            if high < low or high < open_ or high < close or low > open_ or low > close:
                fail_reasons.append("invalid_ohlcv")

        if pd.isna(history_days):
            fail_reasons.append("history_days_too_short")
        elif history_days < self.config.history_days:
            fail_reasons.append("history_days_too_short")

        if industry is None or str(industry).strip() == "" or pd.isna(industry):
            fail_reasons.append("missing_industry")

        if row.get("is_common_stock") is False:
            fail_reasons.append("non_common_stock")

        if self.config.industries and "All" not in self.config.industries and industry not in self.config.industries:
            fail_reasons.append("industry_not_allowed")

        return not fail_reasons

    def _row_passes_active_volume_path(self, row: pd.Series, fail_reasons: list[str]) -> bool:
        close = pd.to_numeric(row.get("close"), errors="coerce")
        history_pass = bool(row.get("history_pass", False))
        required_turnover = pd.to_numeric(row.get("required_turnover"), errors="coerce")
        avg_volume_20 = pd.to_numeric(row.get("avg_volume_20"), errors="coerce")
        avg_turnover_20 = pd.to_numeric(row.get("avg_turnover_20"), errors="coerce")
        market_cap = pd.to_numeric(row.get("market_cap"), errors="coerce")
        if pd.isna(close):
            fail_reasons.append("missing_close")
        elif close < self.config.history_minimum_close:
            fail_reasons.append("price_below_min")
        if not history_pass:
            fail_reasons.append("history_days_too_short")
        if not bool(row.get("feature_readiness_pass", False)):
            fail_reasons.extend(self._normalize_reason_list(row.get("missing_feature_fields")) or ["feature_readiness_failed"])
        if pd.isna(avg_turnover_20):
            fail_reasons.append("missing_avg_turnover_20")
        else:
            if pd.isna(market_cap) and self.config.drop_missing_market_cap:
                fail_reasons.append("missing_market_cap")
            if pd.isna(required_turnover):
                required_turnover = self.config.fallback_turnover_threshold if pd.isna(market_cap) else self.required_turnover_by_bucket(self.assign_market_cap_bucket(row))
            bucket_turnover_pass = avg_turnover_20 >= required_turnover
            volume_assisted_pass = (
                avg_turnover_20 >= self.config.min_avg_turnover
                and pd.notna(avg_volume_20)
                and avg_volume_20 >= self.config.min_avg_volume_shares
            )
            high_price_liquidity_pass = pd.notna(close) and close >= 100 and avg_turnover_20 >= self.config.quality_path_min_avg_turnover
            if not (bucket_turnover_pass or volume_assisted_pass or high_price_liquidity_pass):
                if pd.isna(avg_volume_20):
                    fail_reasons.append("missing_avg_volume_20")
                elif avg_volume_20 < self.config.min_avg_volume_shares and avg_turnover_20 >= self.config.min_avg_turnover:
                    fail_reasons.append("volume_shares_below_threshold_but_turnover_ok")
                else:
                    fail_reasons.append("avg_turnover_20_below_threshold")

        return not fail_reasons

    def _row_passes_quality_swing_path(self, row: pd.Series, fail_reasons: list[str]) -> bool:
        if not self.config.quality_path_enabled:
            fail_reasons.append("quality_path_disabled")
            return False

        close = pd.to_numeric(row.get("close"), errors="coerce")
        avg_turnover_20 = pd.to_numeric(row.get("avg_turnover_20"), errors="coerce")
        ma60 = pd.to_numeric(row.get("ma60"), errors="coerce")
        ma60_slope = pd.to_numeric(row.get("ma60_slope"), errors="coerce")
        trend_score = pd.to_numeric(row.get("trend_score"), errors="coerce")
        history_pass = bool(row.get("history_pass", False))
        avg_volume_20 = pd.to_numeric(row.get("avg_volume_20"), errors="coerce")
        market_cap = pd.to_numeric(row.get("market_cap"), errors="coerce")

        if pd.isna(close):
            fail_reasons.append("missing_close")
        elif close < self.config.quality_path_min_close:
            fail_reasons.append("close_below_quality_threshold")
        if not history_pass:
            fail_reasons.append("history_days_too_short")
        if not bool(row.get("feature_readiness_pass", False)):
            fail_reasons.extend(self._normalize_reason_list(row.get("missing_feature_fields")) or ["feature_readiness_failed"])

        if pd.isna(avg_turnover_20):
            fail_reasons.append("missing_avg_turnover_20")
        elif avg_turnover_20 < self.config.quality_path_min_avg_turnover:
            fail_reasons.append("avg_turnover_20_below_quality_threshold")
        if pd.notna(avg_volume_20) and avg_volume_20 < self.config.quality_path_min_avg_volume_shares and not (pd.notna(close) and close >= 100):
            fail_reasons.append("avg_volume_20_below_quality_threshold")
        if self.config.drop_missing_market_cap and pd.isna(market_cap):
            fail_reasons.append("missing_market_cap")

        if self.config.quality_path_require_trend:
            if pd.isna(ma60):
                fail_reasons.append("missing_ma60")
            elif pd.notna(close) and close <= ma60:
                fail_reasons.append("close_below_ma60")

            if pd.isna(ma60_slope):
                fail_reasons.append("missing_ma60_slope")
            elif ma60_slope < 0:
                fail_reasons.append("ma60_slope_negative")

            if pd.isna(trend_score):
                fail_reasons.append("missing_trend_score")
            elif trend_score < self.config.quality_min_trend_score:
                fail_reasons.append("trend_score_below_threshold")

        return not fail_reasons
