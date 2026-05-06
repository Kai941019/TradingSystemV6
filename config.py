from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from typing import Any, ClassVar
import warnings

from .risk_lifecycle import StopMode, TrailingExitMethod


class ConfigValidationError(ValueError):
    pass


class CrossConfigValidationError(ConfigValidationError):
    pass


class AliasResolutionError(AttributeError):
    pass


def _ensure_positive(name: str, value: float | int, *, allow_zero: bool = False) -> None:
    if allow_zero:
        if value < 0:
            raise ConfigValidationError(f"{name} must be >= 0, got {value}.")
        return
    if value <= 0:
        raise ConfigValidationError(f"{name} must be > 0, got {value}.")


def _ensure_unit_interval(name: str, value: float, *, allow_zero: bool = True, allow_one: bool = True) -> None:
    lower_ok = value >= 0 if allow_zero else value > 0
    upper_ok = value <= 1 if allow_one else value < 1
    if not (lower_ok and upper_ok):
        lower_text = ">=" if allow_zero else ">"
        upper_text = "<=" if allow_one else "<"
        raise ConfigValidationError(f"{name} must satisfy {lower_text} 0 and {upper_text} 1, got {value}.")


def _coerce_enum(enum_cls, value: str | Any, field_name: str):
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(str(value))
    except ValueError as exc:
        valid = ", ".join(item.value for item in enum_cls)
        raise ConfigValidationError(f"{field_name} must be one of: {valid}. Got {value!r}.") from exc


def _dataclass_field_names(cls: type) -> set[str]:
    return {item.name for item in fields(cls)}


@dataclass(slots=True)
class UniverseConfig:
    industries: tuple[str, ...] = ("All",)
    market_profile: str = "TW"
    min_avg_volume_shares: int = 200_000
    min_avg_turnover: float = 40_000_000.0  # TWD
    history_days: int = 120
    min_holding_history_days: int = 120
    history_minimum_close: float = 30.0
    market_cap_large_threshold: float = 500_000_000_000.0  # TWD, 5000 億
    market_cap_mid_threshold: float = 100_000_000_000.0  # TWD, 1000 億
    market_cap_small_threshold: float = 30_000_000_000.0  # TWD, 300 億
    history_min_avg_turnover_large_cap: float = 150_000_000.0  # TWD
    history_min_avg_turnover_mid_cap: float = 60_000_000.0  # TWD
    history_min_avg_turnover_small_cap: float = 30_000_000.0  # TWD
    history_min_avg_turnover_default: float = 30_000_000.0  # TWD
    fallback_turnover_threshold: float = 60_000_000.0  # TWD
    drop_missing_market_cap: bool = True
    use_liquidity_percentile_filter: bool = True
    liquidity_percentile_keep: float = 0.60
    minimum_universe_size: int = 20
    universe_target_min: int = 30
    universe_target_max: int = 120
    active_volume_keep_percentile: float = 0.60
    max_active_volume_universe: int = 300
    drop_bottom_percentile: float = 0.00
    liquidity_capacity_epsilon: float = 0.001
    max_industry_weight: float | None = 0.50
    max_symbols_per_industry: int | None = None
    universe_top_n_by_daily_volume: int = 300
    universe_drop_bottom_pct: float = 0.00
    quality_path_enabled: bool = True
    quality_path_min_avg_turnover: float = 50_000_000.0  # TWD
    quality_path_min_market_cap: float = 20_000_000_000.0  # TWD
    quality_path_min_close: float = 20.0
    quality_path_min_avg_volume_shares: int = 100_000
    quality_min_trend_score: float = 0.0
    quality_path_require_trend: bool = False
    enable_fundamental_guardrails: bool = False
    require_positive_operating_cash_flow: bool = True
    require_positive_free_cash_flow: bool = False
    min_revenue_yoy_growth: float | None = None
    min_ebit_margin: float | None = None
    max_debt_to_equity: float | None = None
    strict_fundamental_data: bool = True

    def __post_init__(self) -> None:
        if self.market_profile not in {"TW", "US"}:
            raise ConfigValidationError("market_profile must be one of: TW, US.")
        _ensure_positive("history_days", self.history_days)
        _ensure_positive("min_holding_history_days", self.min_holding_history_days)
        _ensure_positive("min_avg_volume_shares", self.min_avg_volume_shares)
        _ensure_positive("min_avg_turnover", self.min_avg_turnover)
        _ensure_positive("history_minimum_close", self.history_minimum_close)
        for name in (
            "market_cap_large_threshold",
            "market_cap_mid_threshold",
            "market_cap_small_threshold",
            "fallback_turnover_threshold",
            "liquidity_capacity_epsilon",
            "quality_path_min_avg_turnover",
            "quality_path_min_market_cap",
            "quality_path_min_close",
            "quality_path_min_avg_volume_shares",
        ):
            _ensure_positive(name, getattr(self, name))
        _ensure_positive("quality_min_trend_score", self.quality_min_trend_score, allow_zero=True)
        if not (self.market_cap_large_threshold > self.market_cap_mid_threshold > self.market_cap_small_threshold):
            raise ConfigValidationError("market cap thresholds must satisfy large > mid > small.")
        _ensure_unit_interval("universe_drop_bottom_pct", self.universe_drop_bottom_pct, allow_zero=True, allow_one=False)
        _ensure_unit_interval("liquidity_percentile_keep", self.liquidity_percentile_keep, allow_zero=False, allow_one=True)
        _ensure_unit_interval("active_volume_keep_percentile", self.active_volume_keep_percentile, allow_zero=False, allow_one=True)
        _ensure_unit_interval("drop_bottom_percentile", self.drop_bottom_percentile, allow_zero=True, allow_one=False)
        if self.universe_top_n_by_daily_volume < 0:
            raise ConfigValidationError("universe_top_n_by_daily_volume must be >= 0.")
        if self.max_active_volume_universe < 0:
            raise ConfigValidationError("max_active_volume_universe must be >= 0.")
        if self.minimum_universe_size < 0 or self.universe_target_min < 0 or self.universe_target_max < 0:
            raise ConfigValidationError("universe size targets must be >= 0.")
        if self.universe_target_max and self.universe_target_max < self.universe_target_min:
            raise ConfigValidationError("universe_target_max must be >= universe_target_min.")
        if self.max_industry_weight is not None:
            _ensure_unit_interval("max_industry_weight", self.max_industry_weight, allow_zero=False, allow_one=True)
        if self.max_symbols_per_industry is not None and self.max_symbols_per_industry <= 0:
            raise ConfigValidationError("max_symbols_per_industry must be > 0 when set.")
        if not self.industries:
            raise ConfigValidationError("industries must contain at least one entry.")


@dataclass(slots=True)
class TrendConfig:
    ma_fast: int = 10
    ma_short: int = 20
    ma_mid: int = 60
    ma_long: int = 200
    ma_slope_lookback: int = 5
    ma_acceleration_lookback: int = 3
    adx_period: int = 14
    adx_trend_threshold: float = 20.0
    adx_strong_trend_threshold: float = 25.0
    adx_hard_floor: float = 12.0
    require_adx_for_pullback: bool = True
    require_adx_for_breakout: bool = True
    enable_adx_filter: bool = True
    min_adx: float = 20.0
    require_di_positive: bool = True
    enable_kama_filter: bool = False

    def __post_init__(self) -> None:
        for name in ("ma_fast", "ma_short", "ma_mid", "ma_long", "ma_slope_lookback", "ma_acceleration_lookback", "adx_period"):
            _ensure_positive(name, getattr(self, name))
        if not (self.ma_fast < self.ma_short < self.ma_mid < self.ma_long):
            raise ConfigValidationError("Trend moving averages must satisfy ma_fast < ma_short < ma_mid < ma_long.")
        _ensure_positive("adx_trend_threshold", self.adx_trend_threshold, allow_zero=True)
        _ensure_positive("adx_strong_trend_threshold", self.adx_strong_trend_threshold, allow_zero=True)
        _ensure_positive("adx_hard_floor", self.adx_hard_floor, allow_zero=True)
        _ensure_positive("min_adx", self.min_adx, allow_zero=True)


@dataclass(slots=True)
class PullbackConfig:
    pullback_lookback: int = 20
    swing_window: int = 3
    pullback_min_pct_from_high: float = 0.02
    pullback_max_pct_from_high: float = 0.18
    shallow_pullback_min_pct: float = 0.02
    shallow_pullback_max_pct: float = 0.15
    retracement_pullback_min: float = 0.382
    retracement_pullback_max: float = 0.618
    retracement_pullback_deep_max: float = 0.786
    candidate_require_any_support: bool = False
    allow_candidate_without_trigger: bool = True
    max_ma20_distance_pct: float = 0.08
    pullback_volume_ratio_max: float = 1.20
    support_band_pct_ma: float = 0.04
    support_band_pct_avwap: float = 0.05
    support_band_pct_breakout: float = 0.04
    support_band_pct_fib: float = 0.04
    support_band_pct_poc: float = 0.04
    fib_golden_min: float = 0.500
    fib_golden_max: float = 0.618
    fib_deep_value_min: float = 0.618
    fib_deep_value_max: float = 0.786
    trigger_volume_ratio_min: float = 1.0
    extreme_depth_fail_pct: float = 0.35
    require_reversal_candle: bool = True
    allow_bullish_engulfing: bool = True
    allow_hammer: bool = True

    def __post_init__(self) -> None:
        for name in ("pullback_lookback", "swing_window"):
            _ensure_positive(name, getattr(self, name))
        for name in (
            "pullback_min_pct_from_high",
            "pullback_max_pct_from_high",
            "shallow_pullback_min_pct",
            "shallow_pullback_max_pct",
            "retracement_pullback_min",
            "retracement_pullback_max",
            "retracement_pullback_deep_max",
            "max_ma20_distance_pct",
            "pullback_volume_ratio_max",
            "support_band_pct_ma",
            "support_band_pct_avwap",
            "support_band_pct_breakout",
            "support_band_pct_fib",
            "support_band_pct_poc",
            "fib_golden_min",
            "fib_golden_max",
            "fib_deep_value_min",
            "fib_deep_value_max",
            "trigger_volume_ratio_min",
            "extreme_depth_fail_pct",
        ):
            _ensure_positive(name, getattr(self, name), allow_zero=True)
        if self.pullback_max_pct_from_high < self.pullback_min_pct_from_high:
            raise ConfigValidationError("pullback_max_pct_from_high must be >= pullback_min_pct_from_high.")
        if self.shallow_pullback_max_pct < self.shallow_pullback_min_pct:
            raise ConfigValidationError("shallow_pullback_max_pct must be >= shallow_pullback_min_pct.")
        if not (self.retracement_pullback_min <= self.retracement_pullback_max <= self.retracement_pullback_deep_max):
            raise ConfigValidationError(
                "retracement thresholds must satisfy retracement_pullback_min <= retracement_pullback_max <= retracement_pullback_deep_max."
            )
        if self.fib_golden_max < self.fib_golden_min:
            raise ConfigValidationError("fib_golden_max must be >= fib_golden_min.")
        if self.fib_deep_value_max < self.fib_deep_value_min:
            raise ConfigValidationError("fib_deep_value_max must be >= fib_deep_value_min.")


@dataclass(slots=True)
class BreakoutConfig:
    breakout_box_min_days: int = 5
    breakout_box_max_days: int = 30
    breakout_close_to_top_max: float = 0.04
    breakout_volume_ratio_min: float = 1.20
    breakout_pre_volume_ratio_max: float = 1.20
    upper_shadow_max_ratio: float = 0.45
    micro_breakout_lookback: int = 10
    breakout_retest_enabled: bool = True
    breakout_retest_lookback: int = 10
    breakout_retest_tolerance_pct: float = 0.04
    breakout_retest_band_pct: float = 0.04
    breakout_retest_volume_ratio_max: float = 1.20
    candidate_tight_range_threshold: float = 0.20
    ideal_tight_range_threshold: float = 0.12

    def __post_init__(self) -> None:
        for name in ("breakout_box_min_days", "breakout_box_max_days", "micro_breakout_lookback", "breakout_retest_lookback"):
            _ensure_positive(name, getattr(self, name))
        for name in (
            "breakout_close_to_top_max",
            "breakout_volume_ratio_min",
            "breakout_pre_volume_ratio_max",
            "upper_shadow_max_ratio",
            "breakout_retest_tolerance_pct",
            "breakout_retest_band_pct",
            "breakout_retest_volume_ratio_max",
            "candidate_tight_range_threshold",
            "ideal_tight_range_threshold",
        ):
            _ensure_positive(name, getattr(self, name), allow_zero=True)
        if self.breakout_box_max_days < self.breakout_box_min_days:
            raise ConfigValidationError("breakout_box_max_days must be >= breakout_box_min_days.")
        if self.ideal_tight_range_threshold > self.candidate_tight_range_threshold:
            raise ConfigValidationError("ideal_tight_range_threshold must be <= candidate_tight_range_threshold.")


@dataclass(slots=True)
class RankingConfig:
    score_threshold: float = 5.0
    volume_ratio_window: int = 10
    rr_small_size_penalty_threshold: float = 0.02
    watchlist_top_n: int = 30
    max_sector_names_in_watchlist: int = 2
    candidate_score_weight: float = 0.6
    trigger_score_weight: float = 0.4
    tier1_weight: float = 1.0
    tier2_weight: float = 0.7
    tier3_weight: float = 0.4
    display_priority_trigger_bonus: float = 5.0

    def __post_init__(self) -> None:
        for name in ("score_threshold", "rr_small_size_penalty_threshold", "candidate_score_weight", "trigger_score_weight", "tier1_weight", "tier2_weight", "tier3_weight", "display_priority_trigger_bonus"):
            _ensure_positive(name, getattr(self, name), allow_zero=True)
        for name in ("volume_ratio_window", "watchlist_top_n", "max_sector_names_in_watchlist"):
            _ensure_positive(name, getattr(self, name))
        if self.candidate_score_weight + self.trigger_score_weight <= 0:
            raise ConfigValidationError("candidate_score_weight + trigger_score_weight must be > 0.")


@dataclass(slots=True)
class ExecutionConfig:
    near_trigger_distance_pct: float = 0.02
    breakout_confirm_close_buffer_pct: float = 0.003
    gap_atr_chase_max: float = 1.5
    entry_support_chase_atr: float = 1.0
    max_gap_entry_pct: float = 0.03
    allow_gap_entry: bool = True
    slippage_assumption_pct: float = 0.001
    order_sizing_mode: str = "risk_based"
    execution_confirmation_bars: int = 2
    max_breakout_confirm_close_buffer_pct: float = 0.03

    def __post_init__(self) -> None:
        for name in (
            "near_trigger_distance_pct",
            "breakout_confirm_close_buffer_pct",
            "gap_atr_chase_max",
            "entry_support_chase_atr",
            "max_gap_entry_pct",
            "slippage_assumption_pct",
            "max_breakout_confirm_close_buffer_pct",
        ):
            _ensure_positive(name, getattr(self, name), allow_zero=True)
        _ensure_positive("execution_confirmation_bars", self.execution_confirmation_bars)
        if self.breakout_confirm_close_buffer_pct > self.max_breakout_confirm_close_buffer_pct:
            raise ConfigValidationError(
                "breakout_confirm_close_buffer_pct exceeds max_breakout_confirm_close_buffer_pct."
            )
        if self.order_sizing_mode not in {"risk_based", "fixed_notional"}:
            raise ConfigValidationError("order_sizing_mode must be one of: risk_based, fixed_notional.")


@dataclass(slots=True)
class RiskConfig:
    atr_period: int = 14
    hard_stop_pct: float = 0.05
    primary_stop_method: str = "structure_first"
    atr_stop_k: float = 1.5
    atr_buffer_k: float = 0.5
    trailing_stop_atr_k: float = 2.0
    chandelier_exit_factor: float = 3.0
    profit_target_r_multiple: float = 2.0
    risk_per_trade: float = 0.01
    max_position_pct: float = 0.20
    max_open_positions: int = 5
    max_sector_exposure_pct: float = 0.35
    lot_size: int = 1000
    account_size: float = 1_000_000.0
    wide_stop_pct_threshold: float = 0.08
    atr_large_pct_threshold: float = 0.05
    illiquid_turnover_threshold: float = 80_000_000.0
    gap_risk_atr_threshold: float = 1.8
    stop_distance_penalty_step: float = 0.25
    enable_partial_take_profit: bool = True
    partial_take_profit_at_r: float = 1.0
    partial_exit_position_pct: float = 0.5
    runner_position_pct: float = 0.5
    trailing_exit_method: str = "chandelier"
    ma_trailing_period: int = 10
    post_entry_observation_bars: int = 3
    disable_breakeven_move_in_observation: bool = True
    stop_mode: StopMode = field(init=False)
    trailing_method: TrailingExitMethod = field(init=False)

    def __post_init__(self) -> None:
        for name in (
            "atr_period",
            "atr_stop_k",
            "atr_buffer_k",
            "trailing_stop_atr_k",
            "chandelier_exit_factor",
            "profit_target_r_multiple",
            "max_open_positions",
            "lot_size",
            "account_size",
            "wide_stop_pct_threshold",
            "atr_large_pct_threshold",
            "illiquid_turnover_threshold",
            "gap_risk_atr_threshold",
            "stop_distance_penalty_step",
            "partial_take_profit_at_r",
            "ma_trailing_period",
        ):
            _ensure_positive(name, getattr(self, name))
        for name, allow_one in (
            ("risk_per_trade", True),
            ("max_position_pct", True),
            ("max_sector_exposure_pct", True),
            ("runner_position_pct", True),
            ("partial_exit_position_pct", True),
        ):
            _ensure_unit_interval(name, getattr(self, name), allow_zero=False if name in {"risk_per_trade", "max_position_pct", "runner_position_pct"} else True, allow_one=allow_one)
        _ensure_positive("hard_stop_pct", self.hard_stop_pct)
        self.stop_mode = _coerce_enum(StopMode, self.primary_stop_method, "primary_stop_method")
        self.trailing_method = _coerce_enum(TrailingExitMethod, self.trailing_exit_method, "trailing_exit_method")


@dataclass(slots=True)
class SMCConfig:
    enabled: bool = True
    check_fvg_confluence: bool = True
    fvg_min_body_ratio: float = 0.5
    fvg_support_band_pct: float = 0.01
    check_bos_confirmation: bool = False
    bos_lookback: int = 5
    use_smc_as_score_boost: bool = True
    require_smc_for_entry: bool = False

    def __post_init__(self) -> None:
        _ensure_positive("fvg_min_body_ratio", self.fvg_min_body_ratio, allow_zero=True)
        _ensure_positive("fvg_support_band_pct", self.fvg_support_band_pct, allow_zero=True)
        _ensure_positive("bos_lookback", self.bos_lookback)


@dataclass(slots=True)
class MarketRegimeConfig:
    market_symbol: str = "^TWII"
    market_ma_short: int = 20
    market_ma_mid: int = 60
    market_return_lookback: int = 5
    market_adx_period: int = 14
    market_max_drawdown_5d: float = -0.03
    breakout_disable_below_confidence: float = 0.45
    bullish_risk_multiplier: float = 1.0
    neutral_risk_multiplier: float = 0.75
    choppy_risk_multiplier: float = 0.5
    bearish_risk_multiplier: float = 0.25
    bullish_watchlist_size_multiplier: float = 1.0
    neutral_watchlist_size_multiplier: float = 0.8
    choppy_watchlist_size_multiplier: float = 0.6
    bearish_watchlist_size_multiplier: float = 0.3
    flat_mode_adx_floor: float = 15.0
    flat_mode_risk_multiplier: float = 0.0
    flat_mode_watchlist_size_multiplier: float = 0.0

    def __post_init__(self) -> None:
        for name in ("market_ma_short", "market_ma_mid", "market_return_lookback", "market_adx_period"):
            _ensure_positive(name, getattr(self, name))
        if self.market_ma_short >= self.market_ma_mid:
            raise ConfigValidationError("market_ma_short must be < market_ma_mid.")
        for name in (
            "breakout_disable_below_confidence",
            "bullish_risk_multiplier",
            "neutral_risk_multiplier",
            "choppy_risk_multiplier",
            "bearish_risk_multiplier",
            "bullish_watchlist_size_multiplier",
            "neutral_watchlist_size_multiplier",
            "choppy_watchlist_size_multiplier",
            "bearish_watchlist_size_multiplier",
            "flat_mode_adx_floor",
            "flat_mode_risk_multiplier",
            "flat_mode_watchlist_size_multiplier",
        ):
            _ensure_positive(name, getattr(self, name), allow_zero=True)


LEGACY_ALIAS_TARGETS: dict[str, tuple[str, str]] = {
    "max_risk_pct_per_trade": ("risk", "risk_per_trade"),
    "near_trigger_distance_pct": ("execution", "near_trigger_distance_pct"),
    "breakout_confirm_close_buffer_pct": ("execution", "breakout_confirm_close_buffer_pct"),
    "gap_atr_chase_max": ("execution", "gap_atr_chase_max"),
    "entry_support_chase_atr": ("execution", "entry_support_chase_atr"),
    "pullback_support_band_pct": ("pullback", "support_band_pct_ma"),
    "avwap_support_band_pct": ("pullback", "support_band_pct_avwap"),
    "support_from_breakout_band_pct": ("pullback", "support_band_pct_breakout"),
}

DEPRECATED_ALIASES: dict[str, str] = {
    "max_risk_pct_per_trade": "Use risk.risk_per_trade instead.",
    "pullback_support_band_pct": "Use pullback.support_band_pct_ma instead.",
    "avwap_support_band_pct": "Use pullback.support_band_pct_avwap instead.",
    "support_from_breakout_band_pct": "Use pullback.support_band_pct_breakout instead.",
}


def validate_risk_constraints(risk_cfg: RiskConfig) -> None:
    if risk_cfg.partial_take_profit_at_r > risk_cfg.profit_target_r_multiple:
        raise ConfigValidationError("partial_take_profit_at_r must be <= profit_target_r_multiple.")
    if risk_cfg.enable_partial_take_profit and risk_cfg.partial_exit_position_pct + risk_cfg.runner_position_pct > 1:
        raise ConfigValidationError("partial_exit_position_pct + runner_position_pct must be <= 1 when partial take profit is enabled.")


def validate_breakout_constraints(breakout_cfg: BreakoutConfig) -> None:
    if breakout_cfg.breakout_box_min_days < 1:
        raise ConfigValidationError("breakout_box_min_days must be >= 1.")


def validate_pullback_constraints(pullback_cfg: PullbackConfig) -> None:
    if pullback_cfg.pullback_max_pct_from_high < pullback_cfg.pullback_min_pct_from_high:
        raise ConfigValidationError("pullback_max_pct_from_high must be >= pullback_min_pct_from_high.")


def validate_cross_config(scanner_cfg: "ScannerConfig") -> None:
    risk = scanner_cfg.risk
    pullback = scanner_cfg.pullback
    breakout = scanner_cfg.breakout
    execution = scanner_cfg.execution
    if risk.partial_take_profit_at_r > risk.profit_target_r_multiple:
        raise CrossConfigValidationError("risk.partial_take_profit_at_r must be <= risk.profit_target_r_multiple.")
    if not (risk.runner_position_pct < 1):
        raise CrossConfigValidationError("risk.runner_position_pct must be < 1.")
    if risk.enable_partial_take_profit and risk.runner_position_pct + risk.partial_exit_position_pct > 1:
        raise CrossConfigValidationError(
            "risk.runner_position_pct + risk.partial_exit_position_pct must be <= 1 when partial take profit is enabled."
        )
    if execution.near_trigger_distance_pct > pullback.pullback_max_pct_from_high:
        raise CrossConfigValidationError(
            "execution.near_trigger_distance_pct must be <= pullback.pullback_max_pct_from_high."
        )
    if execution.breakout_confirm_close_buffer_pct > execution.max_breakout_confirm_close_buffer_pct:
        raise CrossConfigValidationError(
            "execution.breakout_confirm_close_buffer_pct exceeds execution.max_breakout_confirm_close_buffer_pct."
        )
    if risk.risk_per_trade > risk.max_position_pct:
        raise CrossConfigValidationError("risk.risk_per_trade must be <= risk.max_position_pct.")
    if risk.hard_stop_pct > 0 and risk.atr_stop_k > 0 and risk.stop_mode not in {
        StopMode.STRUCTURE_FIRST,
        StopMode.ATR_ONLY,
        StopMode.HARD_ONLY,
        StopMode.MIN_OF_STRUCTURE_AND_ATR,
        StopMode.MAX_OF_STRUCTURE_AND_HARD,
    }:
        raise CrossConfigValidationError("risk.stop_mode must define priority when hard_stop_pct and atr_stop_k are both enabled.")
    if execution.allow_gap_entry and execution.max_gap_entry_pct > 0.10:
        raise CrossConfigValidationError("execution.max_gap_entry_pct must be <= 0.10 when gap entry is enabled.")
    if risk.runner_position_pct > 0 and risk.enable_partial_take_profit and risk.trailing_method not in {
        TrailingExitMethod.CHANDELIER,
        TrailingExitMethod.MA,
        TrailingExitMethod.STRUCTURE,
        TrailingExitMethod.ATR,
    }:
        raise CrossConfigValidationError("Runner mode requires a valid trailing exit method.")
    if breakout.breakout_box_min_days > breakout.breakout_box_max_days:
        raise CrossConfigValidationError("breakout.breakout_box_min_days must be <= breakout.breakout_box_max_days.")
    if not (pullback.retracement_pullback_min <= pullback.retracement_pullback_max <= pullback.retracement_pullback_deep_max):
        raise CrossConfigValidationError(
            "pullback retracement thresholds must satisfy min <= max <= deep_max."
        )


@dataclass(slots=True)
class ScannerConfig:
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    trend: TrendConfig = field(default_factory=TrendConfig)
    pullback: PullbackConfig = field(default_factory=PullbackConfig)
    breakout: BreakoutConfig = field(default_factory=BreakoutConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    smc: SMCConfig = field(default_factory=SMCConfig)
    market: MarketRegimeConfig = field(default_factory=MarketRegimeConfig)

    CONFIG_SECTIONS: ClassVar[tuple[str, ...]] = (
        "universe",
        "trend",
        "pullback",
        "breakout",
        "ranking",
        "execution",
        "risk",
        "smc",
        "market",
    )
    ALIAS_MAP: ClassVar[dict[str, tuple[str, str]]] = {}

    def __post_init__(self) -> None:
        self._validate_alias_registry()
        validate_pullback_constraints(self.pullback)
        validate_breakout_constraints(self.breakout)
        validate_risk_constraints(self.risk)
        validate_cross_config(self)

    @classmethod
    def _build_alias_map(cls) -> dict[str, tuple[str, str]]:
        alias_map: dict[str, tuple[str, str]] = {}
        collisions: dict[str, list[tuple[str, str]]] = {}
        section_to_cls = {
            "universe": UniverseConfig,
            "trend": TrendConfig,
            "pullback": PullbackConfig,
            "breakout": BreakoutConfig,
            "ranking": RankingConfig,
            "execution": ExecutionConfig,
            "risk": RiskConfig,
            "smc": SMCConfig,
            "market": MarketRegimeConfig,
        }
        for section, section_cls in section_to_cls.items():
            for field_name in _dataclass_field_names(section_cls):
                target = (section, field_name)
                if field_name in alias_map and alias_map[field_name] != target:
                    collisions.setdefault(field_name, [alias_map[field_name]]).append(target)
                alias_map[field_name] = target
        for alias, target in LEGACY_ALIAS_TARGETS.items():
            if alias in alias_map and alias_map[alias] != target:
                collisions.setdefault(alias, [alias_map[alias]]).append(target)
            alias_map[alias] = target
        if collisions:
            formatted = ", ".join(f"{alias}: {targets}" for alias, targets in collisions.items())
            raise AliasResolutionError(f"Alias collisions detected: {formatted}")
        return alias_map

    @classmethod
    def _validate_alias_registry(cls) -> None:
        if not cls.ALIAS_MAP:
            cls.ALIAS_MAP = cls._build_alias_map()
        section_to_cls = {
            "universe": UniverseConfig,
            "trend": TrendConfig,
            "pullback": PullbackConfig,
            "breakout": BreakoutConfig,
            "ranking": RankingConfig,
            "execution": ExecutionConfig,
            "risk": RiskConfig,
            "smc": SMCConfig,
            "market": MarketRegimeConfig,
        }
        for alias, (section, field_name) in cls.ALIAS_MAP.items():
            section_cls = section_to_cls.get(section)
            if section_cls is None:
                raise AliasResolutionError(f"Alias '{alias}' targets unknown config section '{section}'.")
            if field_name not in _dataclass_field_names(section_cls):
                raise AliasResolutionError(f"Alias '{alias}' targets missing field '{section}.{field_name}'.")

    def resolve_alias(self, name: str) -> Any:
        self._validate_alias_registry()
        if name in self.CONFIG_SECTIONS:
            return object.__getattribute__(self, name)
        target = self.ALIAS_MAP.get(name)
        if target is None:
            raise AliasResolutionError(f"ScannerConfig has no attribute '{name}'.")
        section, field_name = target
        if name in DEPRECATED_ALIASES:
            warnings.warn(f"ScannerConfig.{name} is deprecated. {DEPRECATED_ALIASES[name]}", DeprecationWarning, stacklevel=2)
        return getattr(getattr(self, section), field_name)

    def __getattr__(self, name: str):
        return self.resolve_alias(name)

    def to_nested_dict(self) -> dict[str, Any]:
        return {
            section: asdict(getattr(self, section))
            for section in self.CONFIG_SECTIONS
        }

    def to_flat_dict(self, *, include_aliases: bool = False) -> dict[str, Any]:
        flat: dict[str, Any] = {}
        for section in self.CONFIG_SECTIONS:
            for key, value in asdict(getattr(self, section)).items():
                flat[key] = value
        if include_aliases:
            for alias in self.ALIAS_MAP:
                try:
                    flat[alias] = self.resolve_alias(alias)
                except AliasResolutionError:
                    continue
        return flat

    def summary(self) -> dict[str, Any]:
        return {
            "universe_industries": self.universe.industries,
            "risk_per_trade": self.risk.risk_per_trade,
            "max_position_pct": self.risk.max_position_pct,
            "stop_mode": self.risk.stop_mode.value,
            "trailing_exit_method": self.risk.trailing_method.value,
            "score_threshold": self.ranking.score_threshold,
            "near_trigger_distance_pct": self.execution.near_trigger_distance_pct,
            "breakout_confirm_close_buffer_pct": self.execution.breakout_confirm_close_buffer_pct,
        }

    @classmethod
    def from_legacy_dict(cls, raw: dict[str, Any]) -> "ScannerConfig":
        cls._validate_alias_registry()
        nested: dict[str, dict[str, Any]] = {section: {} for section in cls.CONFIG_SECTIONS}
        for key, value in raw.items():
            if key in cls.CONFIG_SECTIONS and isinstance(value, dict):
                nested[key].update(value)
                continue
            target = cls.ALIAS_MAP.get(key)
            if target is None:
                continue
            section, field_name = target
            nested[section][field_name] = value
        return cls(
            universe=UniverseConfig(**nested["universe"]),
            trend=TrendConfig(**nested["trend"]),
            pullback=PullbackConfig(**nested["pullback"]),
            breakout=BreakoutConfig(**nested["breakout"]),
            ranking=RankingConfig(**nested["ranking"]),
            execution=ExecutionConfig(**nested["execution"]),
            risk=RiskConfig(**nested["risk"]),
            smc=SMCConfig(**nested["smc"]),
            market=MarketRegimeConfig(**nested["market"]),
        )

    @classmethod
    def describe_config_schema(cls) -> dict[str, dict[str, dict[str, Any]]]:
        schema: dict[str, dict[str, dict[str, Any]]] = {}
        for section, config_cls in (
            ("universe", UniverseConfig),
            ("trend", TrendConfig),
            ("pullback", PullbackConfig),
            ("breakout", BreakoutConfig),
            ("ranking", RankingConfig),
            ("execution", ExecutionConfig),
            ("risk", RiskConfig),
            ("smc", SMCConfig),
            ("market", MarketRegimeConfig),
        ):
            section_schema: dict[str, dict[str, Any]] = {}
            for item in fields(config_cls):
                default = None
                if item.default is not MISSING:
                    default = item.default
                elif item.default_factory is not MISSING:  # type: ignore[attr-defined]
                    default = item.default_factory()  # type: ignore[misc]
                section_schema[item.name] = {
                    "type": str(item.type),
                    "default": default,
                }
            schema[section] = section_schema
        return schema


def validate_config(cfg: ScannerConfig) -> ScannerConfig:
    cfg.__post_init__()
    return cfg
