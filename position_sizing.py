from __future__ import annotations

import math

from .config import ScannerConfig
from .scan_types import TradePlan


def build_trade_plan(entry: float, stop: float, cfg: ScannerConfig, effective_risk_per_trade: float | None = None) -> TradePlan | None:
    if stop >= entry:
        return None

    risk_pct = (entry - stop) / entry
    allowed_risk = effective_risk_per_trade if effective_risk_per_trade is not None else cfg.risk.risk_per_trade
    if risk_pct > allowed_risk:
        return None

    risk_amount = cfg.risk.account_size * allowed_risk
    raw_shares = risk_amount / (entry - stop)
    shares = math.floor(raw_shares / cfg.risk.lot_size) * cfg.risk.lot_size
    if shares <= 0:
        return None

    position_value = shares * entry
    max_position_value = cfg.risk.account_size * cfg.risk.max_position_pct
    if position_value > max_position_value:
        shares = math.floor((max_position_value / entry) / cfg.risk.lot_size) * cfg.risk.lot_size
        position_value = shares * entry

    if shares <= 0:
        return None

    return TradePlan(
        entry=entry,
        stop=stop,
        risk_pct=risk_pct,
        shares=shares,
        position_value=position_value,
    )
