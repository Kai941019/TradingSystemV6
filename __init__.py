"""Scanner module - TW market screener and signal detection."""

# Core config classes - import first to avoid circular imports
from .config import (
    ScannerConfig,
    UniverseConfig,
    TrendConfig,
    PullbackConfig,
    BreakoutConfig,
    RankingConfig,
    ExecutionConfig,
    RiskConfig,
    SMCConfig,
    MarketRegimeConfig,
)

# Data fetching
from .data_fetcher import BaseFetcher, TPEXFetcher, TWSEFetcher, fetch_tw_market_snapshot

# Universe building
from .universe import build_scan_universe, save_universe
from .universe import prepare_scan_candidates

# Filtering and detection
from .universe_filter import UniverseFilter
from .universe_filter import debug_symbol_paths, diagnose_filter_funnel
from .pullback_detector import PullbackDetector
from .breakout_detector import BreakoutDetector
from .trend_filter import TrendFilter
from .strategy_scoring import StrategyScorer
from .entry_trigger_engine import EntryTriggerEngine
from .exit_engine import ExitEngine
from .market_regime_engine import MarketRegimeEngine

__all__ = [
    "BaseFetcher",
    "BreakoutConfig",
    "BreakoutDetector",
    "EntryTriggerEngine",
    "ExecutionConfig",
    "ExitEngine",
    "PullbackConfig",
    "PullbackDetector",
    "RankingConfig",
    "RiskConfig",
    "SMCConfig",
    "ScannerConfig",
    "prepare_scan_candidates",
    "TrendConfig",
    "TrendFilter",
    "StrategyScorer",
    "MarketRegimeEngine",
    "TPEXFetcher",
    "TWSEFetcher",
    "UniverseConfig",
    "UniverseFilter",
    "debug_symbol_paths",
    "build_scan_universe",
    "fetch_tw_market_snapshot",
    "MarketRegimeConfig",
    "run_scan",
    "save_universe",
    "save_watchlist",
]


def __getattr__(name):
    if name in {"run_scan", "save_watchlist"}:
        from .engine import run_scan, save_watchlist

        return {"run_scan": run_scan, "save_watchlist": save_watchlist}[name]
    raise AttributeError(f"module 'scanner' has no attribute {name!r}")
