from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


TrendRegime = Literal["Uptrend", "Range", "Downtrend"]
MarketRegime = Literal["Bull", "Bear", "Unknown"]
SetupType = Literal["Pullback", "Breakout", "None"]
ScanStage = Literal[
    "universe_pass",
    "setup_ready",
    "ready_to_trade",
    "rejected_market_regime",
    "rejected_risk_too_wide",
]


@dataclass(slots=True)
class SwingPoint:
    index: int
    date: str
    price: float


@dataclass(slots=True)
class PullbackAnalysis:
    recent_high: float
    recent_swing_low: float
    pullback_pct_from_high: float
    fib_retracement: float | None
    near_ma20: bool
    near_avwap: bool
    above_swing_low: bool
    valid_pullback: bool
    avwap_distance_pct: float | None = None
    ma20_distance_pct: float | None = None


@dataclass(slots=True)
class TradePlan:
    entry: float
    stop: float
    risk_pct: float
    shares: int
    position_value: float


@dataclass(slots=True)
class UniverseEntry:
    symbol: str
    name: str
    market: str
    industry: str
    theme_tags: tuple[str, ...]
    is_active: bool = True


@dataclass(slots=True)
class ScanResult:
    date: str
    symbol: str
    name: str
    market: str
    industry: str
    theme_tags: tuple[str, ...]
    close: float
    avg_volume_20: float
    avg_turnover_20: float
    ma10: float | None
    ma20: float | None
    ma20_slope_5: float | None
    ma60: float | None
    swing_low: float | None
    swing_high: float | None
    pullback_pct: float | None
    distance_to_ma20_pct: float | None
    is_red_k: bool
    breaks_prev_high: bool
    volume_vs_avg10: float | None
    atr14: float | None
    entry: float | None
    stop: float | None
    risk_pct_to_stop: float | None
    position_size: int | None
    position_value: float | None
    stage: ScanStage
    notes: str
    volume: float | None = None
    turnover: float | None = None
    regime: TrendRegime = "Range"
    setup_type: SetupType = "None"
    score: float = 0.0
    trend_score: float = 0.0
    pullback_quality_score: float = 0.0
    trigger_score: float = 0.0
    risk_reward_score: float = 0.0
    liquidity_score: float = 0.0
    context_score: float = 0.0
    fib_retracement: float | None = None
    avwap_distance_pct: float | None = None
    history_rows: int = 0
    signal_date: str | None = None
    confirmation_date: str | None = None
    signal_low: float | None = None
    prev_low: float | None = None
    high60: float | None = None
    close_to_high60: float | None = None
    atr_ratio: float | None = None
    hard_stop: float | None = None
    trailing_stop: float | None = None
    target_2r: float | None = None
    position_scale: float = 0.0
    market_regime: MarketRegime = "Unknown"
    market_ma50: float | None = None
    market_ma200: float | None = None
    market_return_5d: float | None = None
    sweep_pass: bool = False
    absorption_pass: bool = False
    trend_filter_pass: bool = False
    failure_filter_pass: bool = False
    low_position_pass: bool = False
    volatility_pass: bool = False
    trend_strength_pass: bool = False
    setup_pass: bool = False
    trigger_pass: bool = False
    metadata: dict[str, str | float | int | bool | None] = field(default_factory=dict)
