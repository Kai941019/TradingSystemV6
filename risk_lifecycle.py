from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class StopMode(str, Enum):
    STRUCTURE_FIRST = "structure_first"
    ATR_ONLY = "atr_only"
    HARD_ONLY = "hard_only"
    MIN_OF_STRUCTURE_AND_ATR = "min_of_structure_and_atr"
    MAX_OF_STRUCTURE_AND_HARD = "max_of_structure_and_hard"


class TrailingExitMethod(str, Enum):
    CHANDELIER = "chandelier"
    MA = "ma"
    STRUCTURE = "structure"
    ATR = "atr"


class RiskLifecycleState(str, Enum):
    INITIAL_RISK = "initial_risk"
    PARTIAL_TP_ARMED = "partial_tp_armed"
    RUNNER_MODE = "runner_mode"
    TRAILING_EXIT = "trailing_exit"
    CLOSED = "closed"


STATE_FIELD_RULES: dict[RiskLifecycleState, dict[str, tuple[str, ...]]] = {
    RiskLifecycleState.INITIAL_RISK: {
        "allowed": ("entry_price", "stop_price", "hard_stop_price", "structure_stop_price", "atr_stop_price", "tp1_price", "tp2_price"),
        "forbidden": ("trail_level", "close_reason"),
    },
    RiskLifecycleState.PARTIAL_TP_ARMED: {
        "allowed": ("entry_price", "stop_price", "tp1_price", "tp2_price", "partial_exit_position_pct", "runner_position_pct"),
        "forbidden": ("close_reason",),
    },
    RiskLifecycleState.RUNNER_MODE: {
        "allowed": ("entry_price", "stop_price", "tp2_price", "runner_position_pct", "trailing_method"),
        "forbidden": ("partial_exit_position_pct", "close_reason"),
    },
    RiskLifecycleState.TRAILING_EXIT: {
        "allowed": ("entry_price", "stop_price", "runner_position_pct", "trailing_method", "trail_level"),
        "forbidden": ("partial_exit_position_pct",),
    },
    RiskLifecycleState.CLOSED: {
        "allowed": ("close_reason",),
        "forbidden": (),
    },
}


@dataclass(slots=True)
class InitialRiskPlan:
    stop_price: float
    hard_stop_price: float | None
    structure_stop_price: float | None
    atr_stop_price: float | None
    stop_source: str


@dataclass(slots=True)
class ProfitTargetPlan:
    tp1_price: float | None
    tp2_price: float | None
    partial_exit_position_pct: float
    runner_position_pct: float


@dataclass(slots=True)
class RiskLifecycleSnapshot:
    state: RiskLifecycleState
    entry_price: float
    stop_price: float
    hard_stop_price: float | None = None
    structure_stop_price: float | None = None
    atr_stop_price: float | None = None
    tp1_price: float | None = None
    tp2_price: float | None = None
    partial_exit_position_pct: float = 0.0
    runner_position_pct: float = 0.0
    remaining_position_pct: float = 1.0
    trailing_method: TrailingExitMethod | None = None
    trail_level: float | None = None
    close_reason: str | None = None


def choose_initial_stop(
    *,
    entry_price: float,
    stop_mode: StopMode,
    hard_stop_pct: float | None,
    atr_stop_k: float | None,
    atr_buffer_k: float,
    structure_low: float | None = None,
    reversal_low: float | None = None,
    atr_value: float | None = None,
) -> InitialRiskPlan:
    hard_stop = entry_price * (1 - hard_stop_pct) if hard_stop_pct is not None else None
    structure_candidates = [value for value in (structure_low, reversal_low) if value is not None]
    structure_stop = None
    if structure_candidates:
        buffer = (atr_value or 0.0) * atr_buffer_k
        structure_stop = min(float(value) for value in structure_candidates) - buffer
    atr_stop = None
    if atr_stop_k is not None and atr_value is not None:
        atr_stop = entry_price - atr_value * atr_stop_k

    if stop_mode is StopMode.HARD_ONLY:
        stop_price = hard_stop
        stop_source = "hard_stop"
    elif stop_mode is StopMode.ATR_ONLY:
        stop_price = atr_stop
        stop_source = "atr_stop"
    elif stop_mode is StopMode.MIN_OF_STRUCTURE_AND_ATR:
        candidates = [value for value in (structure_stop, atr_stop) if value is not None]
        stop_price = min(candidates) if candidates else hard_stop
        stop_source = "min_of_structure_and_atr"
    elif stop_mode is StopMode.MAX_OF_STRUCTURE_AND_HARD:
        candidates = [value for value in (structure_stop, hard_stop) if value is not None]
        stop_price = max(candidates) if candidates else atr_stop
        stop_source = "max_of_structure_and_hard"
    else:
        stop_price = structure_stop if structure_stop is not None else atr_stop if atr_stop is not None else hard_stop
        stop_source = "structure_stop" if structure_stop is not None else "atr_stop" if atr_stop is not None else "hard_stop"

    # Hard stop floor: hard_stop is the CLOSEST permissible stop (highest price
    # for longs), acting as an absolute risk ceiling.  Any mode that places the
    # stop further away — e.g. a post-crash structure low at –60% — is capped
    # here.  HARD_ONLY is excluded: its stop_price already IS hard_stop.
    if (
        stop_mode is not StopMode.HARD_ONLY
        and hard_stop is not None
        and stop_price is not None
        and stop_price < hard_stop
    ):
        stop_price = hard_stop
        stop_source = f"{stop_source}_capped_by_hard_stop"

    if stop_price is None:
        raise ValueError("Unable to determine initial stop price from the configured stop mode and inputs.")

    return InitialRiskPlan(
        stop_price=float(stop_price),
        hard_stop_price=hard_stop,
        structure_stop_price=structure_stop,
        atr_stop_price=atr_stop,
        stop_source=stop_source,
    )


def build_profit_target_plan(
    *,
    entry_price: float,
    stop_price: float,
    partial_take_profit_at_r: float,
    profit_target_r_multiple: float,
    partial_exit_position_pct: float,
    runner_position_pct: float,
    prior_high: float | None = None,
) -> ProfitTargetPlan:
    risk_per_share = max(entry_price - stop_price, 0.0)
    if risk_per_share <= 0:
        return ProfitTargetPlan(
            tp1_price=None,
            tp2_price=None,
            partial_exit_position_pct=partial_exit_position_pct,
            runner_position_pct=runner_position_pct,
        )

    r_target_tp1 = entry_price + risk_per_share * partial_take_profit_at_r
    r_target_tp2 = entry_price + risk_per_share * profit_target_r_multiple
    structure_target = prior_high if prior_high is not None and prior_high > entry_price else None

    if structure_target is None:
        tp1 = r_target_tp1
        tp2 = r_target_tp2
    else:
        nearer_target = min(r_target_tp1, structure_target)
        extended_candidates = [r_target_tp2, structure_target, nearer_target]
        tp1 = nearer_target
        tp2 = max(extended_candidates)

    if tp2 < tp1:
        raise ValueError("Profit target builder produced tp2 < tp1, which violates long-side target ordering.")
    return ProfitTargetPlan(
        tp1_price=float(tp1),
        tp2_price=float(tp2),
        partial_exit_position_pct=partial_exit_position_pct,
        runner_position_pct=runner_position_pct,
    )


def build_risk_lifecycle_snapshot(
    *,
    entry_price: float,
    initial_plan: InitialRiskPlan,
    target_plan: ProfitTargetPlan,
    trailing_method: TrailingExitMethod | None,
) -> RiskLifecycleSnapshot:
    return RiskLifecycleSnapshot(
        state=RiskLifecycleState.INITIAL_RISK,
        entry_price=entry_price,
        stop_price=initial_plan.stop_price,
        hard_stop_price=initial_plan.hard_stop_price,
        structure_stop_price=initial_plan.structure_stop_price,
        atr_stop_price=initial_plan.atr_stop_price,
        tp1_price=target_plan.tp1_price,
        tp2_price=target_plan.tp2_price,
        partial_exit_position_pct=target_plan.partial_exit_position_pct,
        runner_position_pct=target_plan.runner_position_pct,
        remaining_position_pct=1.0,
        trailing_method=trailing_method,
    )


def transition_risk_lifecycle(
    snapshot: RiskLifecycleSnapshot,
    *,
    high_price: float | None = None,
    low_price: float | None = None,
    close_price: float | None = None,
    trail_level: float | None = None,
) -> RiskLifecycleSnapshot:
    if snapshot.state is RiskLifecycleState.CLOSED:
        return snapshot

    high_value = snapshot.entry_price if high_price is None else high_price
    low_value = snapshot.entry_price if low_price is None else low_price
    close_value = snapshot.entry_price if close_price is None else close_price

    if low_value <= snapshot.stop_price:
        return replace(snapshot, state=RiskLifecycleState.CLOSED, remaining_position_pct=0.0, close_reason="initial_stop_hit")

    if snapshot.state is RiskLifecycleState.INITIAL_RISK:
        if snapshot.tp1_price is not None and high_value >= snapshot.tp1_price and snapshot.partial_exit_position_pct > 0:
            next_state = replace(
                snapshot,
                state=RiskLifecycleState.PARTIAL_TP_ARMED,
                remaining_position_pct=snapshot.runner_position_pct,
            )
            if snapshot.runner_position_pct > 0:
                return replace(next_state, state=RiskLifecycleState.RUNNER_MODE)
            return replace(next_state, state=RiskLifecycleState.CLOSED, remaining_position_pct=0.0, close_reason="partial_tp_completed")
        return snapshot

    if snapshot.state in {RiskLifecycleState.PARTIAL_TP_ARMED, RiskLifecycleState.RUNNER_MODE}:
        next_snapshot = snapshot
        if trail_level is not None:
            next_snapshot = replace(
                snapshot,
                state=RiskLifecycleState.TRAILING_EXIT,
                trail_level=trail_level,
            )
        if snapshot.tp2_price is not None and high_value >= snapshot.tp2_price and snapshot.runner_position_pct <= 0:
            return replace(next_snapshot, state=RiskLifecycleState.CLOSED, remaining_position_pct=0.0, close_reason="final_target_hit")
        return next_snapshot

    if snapshot.state is RiskLifecycleState.TRAILING_EXIT:
        effective_trail = trail_level if trail_level is not None else snapshot.trail_level
        if effective_trail is not None and close_value <= effective_trail:
            return replace(snapshot, state=RiskLifecycleState.CLOSED, remaining_position_pct=0.0, trail_level=effective_trail, close_reason="trailing_exit_hit")
        return replace(snapshot, trail_level=effective_trail)

    return snapshot
