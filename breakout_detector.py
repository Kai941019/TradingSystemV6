"""Breakout setup detection with candidate, confirmed, and retest-ready states."""

from __future__ import annotations

import pandas as pd

from .config import BreakoutConfig, ExecutionConfig, PullbackConfig, RankingConfig, RiskConfig, SMCConfig, TrendConfig
from .strategy_scoring import StrategyScorer


class BreakoutDetector:
    """Backward-compatible breakout detector that returns layered state analysis."""

    REQUIRED_COLUMNS = ("symbol", "open", "high", "low", "close", "volume")

    def __init__(self, config: BreakoutConfig, trend_config: TrendConfig):
        self.config = config
        self.trend_config = trend_config
        self._scorer = StrategyScorer(
            trend_config=trend_config,
            pullback_config=PullbackConfig(),
            breakout_config=config,
            ranking_config=RankingConfig(score_threshold=0.0),
            execution_config=ExecutionConfig(),
            smc_config=SMCConfig(),
            risk_config=RiskConfig(),
        )

    def detect(self, df: pd.DataFrame) -> dict | None:
        if df.empty:
            return None
        analysis = self._scorer.analyze_breakout(df, symbol=str(df.iloc[-1].get("symbol", "UNKNOWN")))
        if not analysis["candidate_pass"]:
            return None
        return analysis
