"""Semantic intraday watchlist builder with strict output validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd


class OutputContractError(ValueError):
    """Raised when a record violates the watchlist output contract."""


class ScanState(str, Enum):
    REJECTED = "rejected"
    CANDIDATE = "candidate"
    NEAR_TRIGGER = "near_trigger"
    TRIGGERED = "triggered"
    CONFIRMED = "confirmed"


class PositionState(str, Enum):
    NOT_ENTERED = "not_entered"
    ENTERED_INITIAL_RISK = "entered_initial_risk"
    PARTIAL_TAKEN = "partial_taken"
    RUNNER_MODE = "runner_mode"
    CLOSED = "closed"


class RouteBucket(str, Enum):
    TRADE_SHEET = "trade_sheet"
    OBSERVATION_SHEET = "observation_sheet"
    INVALID = "invalid_items"


class ScoreBlockReason(str, Enum):
    NONE = "NONE"
    TARGET_INCONSISTENT = "TARGET_INCONSISTENT"
    MISSING_INPUT = "MISSING_INPUT"
    INVALID_STATE = "INVALID_STATE"
    TRIGGER_REASON_MISSING = "TRIGGER_REASON_MISSING"


class LiquidityGrade(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    UNKNOWN = "UNKNOWN"


@dataclass(slots=True)
class TriggerEvaluation:
    trigger_pass: bool
    reasons: list[str]
    flags: dict[str, bool]
    scan_state: ScanState
    completeness: float
    summary: str


@dataclass(slots=True)
class ProjectedExitPlan:
    stop_price: float | None
    entry_reference: float | None
    tp1: float | None
    tp2: float | None
    stop_quality: str
    risk_pct: float | None
    runner_position_pct: float | None
    partial_exit_position_pct: float | None
    trailing_method: str | None
    summary: str


@dataclass(slots=True)
class ActiveExitPlan:
    lifecycle_state: PositionState
    trail_level: float | None
    exit_triggered: bool
    partial_taken: bool
    runner_position_pct: float | None


@dataclass(slots=True)
class RiskEvaluation:
    projected_exit_plan: ProjectedExitPlan
    active_exit_plan: ActiveExitPlan | None
    target_consistent: bool
    stop_quality: str
    risk_pct: float | None
    summary: str


@dataclass(slots=True)
class ExecutionEvaluation:
    entry_reference: float | None
    close: float | None
    distance_to_entry_pct: float | None
    in_entry_zone: bool
    liquidity_grade: LiquidityGrade
    stop_quality: str
    trigger_complete: bool
    missing_inputs: list[str]
    trigger_maturity_score: float
    risk_restriction: str
    execution_restriction: str
    execution_score: float | None
    final_trade_priority: float | None
    action_label: str


@dataclass(slots=True)
class OutputValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    score_blocked_by_validation: bool = False
    score_block_reason: ScoreBlockReason = ScoreBlockReason.NONE


@dataclass(slots=True)
class TradeSheetItem:
    detail_key: str
    symbol: str
    name: str
    industry: str
    setup_type: str
    scan_state: ScanState
    position_state: PositionState
    setup_score: float
    trigger_score: float
    execution_score: float | None
    final_trade_priority: float | None
    action_label: str
    trigger_evaluation: TriggerEvaluation
    risk_evaluation: RiskEvaluation
    execution_evaluation: ExecutionEvaluation
    validation: OutputValidationResult
    route: RouteBucket
    close: float | None
    entry_reference: float | None
    distance_to_entry_pct: float | None
    stop_price: float | None
    tp1: float | None
    tp2: float | None
    note: str
    failed_conditions: list[str]


@dataclass(slots=True)
class ObservationSheetItem(TradeSheetItem):
    pass


READY_SCAN_STATES = {ScanState.NEAR_TRIGGER, ScanState.TRIGGERED, ScanState.CONFIRMED}
ENTERED_POSITION_STATES = {
    PositionState.ENTERED_INITIAL_RISK,
    PositionState.PARTIAL_TAKEN,
    PositionState.RUNNER_MODE,
    PositionState.CLOSED,
}

COMBINED_COLUMNS = [
    "detail_key",
    "symbol",
    "name",
    "industry",
    "setup_type",
    "route",
    "scan_state",
    "position_state",
    "action_label",
    "setup_score",
    "trigger_score",
    "trigger_maturity_score",
    "execution_score",
    "final_trade_priority",
    "trigger_pass",
    "trigger_reasons",
    "close",
    "entry_reference",
    "distance_to_entry_pct",
    "in_entry_zone",
    "stop_price",
    "stop_quality",
    "risk_pct",
    "risk_restriction",
    "execution_restriction",
    "tp1",
    "tp2",
    "liquidity_grade",
    "score_blocked_by_validation",
    "score_block_reason",
    "validation_errors",
    "note",
]


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _parse_maybe_structured(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text and text[0] in "[{(" and text[-1] in "]})":
            try:
                return ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return value
    return value


def _mapping(value: Any) -> dict[str, Any]:
    parsed = _parse_maybe_structured(value)
    if isinstance(parsed, dict):
        return parsed
    return {}


def _sequence(value: Any) -> list[Any]:
    parsed = _parse_maybe_structured(value)
    if isinstance(parsed, list):
        return parsed
    return []


def _listify_reasons(*values: Any) -> list[str]:
    reasons: list[str] = []
    for value in values:
        if value is None:
            continue
        parsed = _parse_maybe_structured(value)
        if isinstance(parsed, list):
            candidates = parsed
        elif isinstance(value, str):
            candidates = [part.strip() for part in value.split(",")]
        else:
            continue
        for candidate in candidates:
            if candidate and candidate not in reasons:
                reasons.append(candidate)
    return reasons


def _scan_state_from_raw(record: dict[str, Any]) -> ScanState:
    raw_state = str(record.get("state", "candidate")).strip().lower()
    mapping = {
        "rejected": ScanState.REJECTED,
        "candidate": ScanState.CANDIDATE,
        "near_trigger": ScanState.NEAR_TRIGGER,
        "triggered": ScanState.TRIGGERED,
        "confirmed": ScanState.CONFIRMED,
        "retest_ready": ScanState.TRIGGERED,
    }
    return mapping.get(raw_state, ScanState.CANDIDATE)


def _position_state_from_raw(record: dict[str, Any]) -> PositionState:
    explicit = record.get("position_state")
    if explicit is None:
        explicit = _mapping(record.get("execution_context")).get("position_state")
    if explicit is None:
        explicit = _mapping(record.get("portfolio_context")).get("position_state")
    lifecycle_state = str(explicit or "").strip().lower()
    mapping = {
        "entered_initial_risk": PositionState.ENTERED_INITIAL_RISK,
        "partial_tp_armed": PositionState.PARTIAL_TAKEN,
        "partial_taken": PositionState.PARTIAL_TAKEN,
        "runner_mode": PositionState.RUNNER_MODE,
        "closed": PositionState.CLOSED,
    }
    return mapping.get(lifecycle_state, PositionState.NOT_ENTERED)


def _entry_reference_from_hint(record: dict[str, Any]) -> float | None:
    direct = _to_float(record.get("entry_reference"))
    if direct is not None:
        return direct
    hint = str(record.get("entry_zone_hint", "")).strip()
    if not hint:
        return None
    if "=" in hint:
        hint = hint.split("=", 1)[1]
    values = []
    for token in hint.replace("附近", "").split("-"):
        token = token.strip()
        try:
            values.append(float(token))
        except ValueError:
            continue
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _distance_to_entry_pct(record: dict[str, Any], close: float | None, entry_reference: float | None) -> float | None:
    direct = _to_float(record.get("distance_to_entry_pct"))
    if direct is not None:
        return direct
    if close is None or entry_reference in (None, 0):
        return None
    return abs(close - entry_reference) / max(entry_reference, 1e-6)


def _in_entry_zone(record: dict[str, Any], distance_to_entry_pct: float | None) -> bool:
    if "in_entry_zone" in record and record.get("in_entry_zone") not in ("", None):
        return _to_bool(record.get("in_entry_zone"))
    return distance_to_entry_pct is not None and distance_to_entry_pct <= 0.02


def _missing_execution_inputs(entry_reference: float | None, distance_to_entry_pct: float | None, liquidity_grade: LiquidityGrade) -> list[str]:
    missing: list[str] = []
    if entry_reference is None:
        missing.append("entry_reference")
    if distance_to_entry_pct is None:
        missing.append("distance_to_entry_pct")
    if liquidity_grade == LiquidityGrade.UNKNOWN:
        missing.append("liquidity_grade")
    return missing


def _score_block_reason(errors: list[str]) -> ScoreBlockReason:
    if any(error.startswith("missing_input:") for error in errors):
        return ScoreBlockReason.MISSING_INPUT
    if any(error in {"pre_entry_scan_state_requires_not_entered_position_state", "not_entered_cannot_have_active_exit_plan", "not_entered_cannot_have_exit_triggered"} for error in errors):
        return ScoreBlockReason.INVALID_STATE
    if any(error in {"tp1_must_be_lte_tp2", "stop_price_must_be_below_entry_reference", "entry_reference_must_be_below_tp1"} for error in errors):
        return ScoreBlockReason.TARGET_INCONSISTENT
    if "trigger_failure_requires_reasons" in errors:
        return ScoreBlockReason.TRIGGER_REASON_MISSING
    return ScoreBlockReason.NONE


def _liquidity_grade(record: dict[str, Any]) -> LiquidityGrade:
    explicit = record.get("liquidity_grade")
    if explicit is not None and str(explicit).strip():
        raw = str(explicit).strip().upper()
        try:
            return LiquidityGrade(raw)
        except ValueError:
            pass
    turnover = _to_float(record.get("avg_turnover_20"))
    if turnover is None:
        return LiquidityGrade.UNKNOWN
    if turnover >= 300_000_000:
        return LiquidityGrade.A
    if turnover >= 150_000_000:
        return LiquidityGrade.B
    if turnover >= 80_000_000:
        return LiquidityGrade.C
    return LiquidityGrade.D


def _safe_pct(value: float | None) -> float:
    return value if value is not None else 1.0


def _trigger_maturity_score(trigger: TriggerEvaluation) -> float:
    flags = trigger.flags
    score = trigger.completeness * 55.0
    if trigger.scan_state == ScanState.NEAR_TRIGGER:
        score += 15.0
    if flags.get("trigger_volume"):
        score += 10.0
    if flags.get("choch"):
        score += 8.0
    if flags.get("micro_bos"):
        score += 7.0
    if flags.get("bullish_fvg"):
        score += 5.0
    return round(min(score, 100.0), 4)


def _entry_proximity_score(distance_to_entry_pct: float | None, in_entry_zone: bool) -> float:
    if in_entry_zone:
        return 100.0
    if distance_to_entry_pct is None:
        return 20.0
    if distance_to_entry_pct <= 0.01:
        return 92.0
    if distance_to_entry_pct <= 0.02:
        return 82.0
    if distance_to_entry_pct <= 0.03:
        return 70.0
    if distance_to_entry_pct <= 0.04:
        return 58.0
    if distance_to_entry_pct <= 0.05:
        return 42.0
    return 10.0


def _risk_quality_score(risk_pct: float | None, stop_quality: str) -> float:
    if risk_pct is None:
        base = 35.0
    elif risk_pct <= 0.04:
        base = 100.0
    elif risk_pct <= 0.06:
        base = 92.0
    elif risk_pct <= 0.08:
        base = 82.0
    elif risk_pct <= 0.10:
        base = 68.0
    elif risk_pct <= 0.12:
        base = 52.0
    elif risk_pct <= 0.18:
        base = 28.0
    elif risk_pct <= 0.25:
        base = 8.0
    else:
        base = 0.0

    if stop_quality == "wide":
        base -= 8.0
    elif stop_quality == "volatile":
        base -= 4.0
    elif stop_quality == "good":
        base += 4.0
    return round(max(0.0, min(base, 100.0)), 4)


def _liquidity_score(liquidity: LiquidityGrade) -> float:
    mapping = {
        LiquidityGrade.A: 100.0,
        LiquidityGrade.B: 82.0,
        LiquidityGrade.C: 60.0,
        LiquidityGrade.D: 28.0,
        LiquidityGrade.UNKNOWN: 40.0,
    }
    return mapping[liquidity]


def _determine_action_label(
    trigger: TriggerEvaluation,
    risk: RiskEvaluation,
    execution: ExecutionEvaluation,
    validation: OutputValidationResult,
) -> str:
    if not validation.is_valid:
        return "INVALID"

    risk_pct = _safe_pct(risk.risk_pct)
    distance = execution.distance_to_entry_pct

    if (
        trigger.trigger_pass
        and execution.in_entry_zone
        and execution.stop_quality == "good"
        and risk_pct <= 0.08
    ):
        return "READY"
    if (
        not trigger.trigger_pass
        and trigger.completeness >= 0.6
        and execution.in_entry_zone
        and execution.stop_quality == "good"
        and risk_pct <= 0.08
    ):
        return "NEAR_TRIGGER"
    if risk_pct > 0.25:
        return "SKIP_WIDE_RISK"
    if risk_pct > 0.18:
        return "SKIP_WIDE_RISK"
    if risk_pct > 0.10:
        return "WATCH_WIDE_RISK"
    if distance is not None and distance > 0.05:
        return "SKIP_WIDE_RISK"
    if risk_pct <= 0.10 and distance is not None and distance <= 0.04:
        return "WATCH"
    if risk_pct <= 0.10:
        return "WATCH"
    return "WATCH_WIDE_RISK"


def _risk_restriction(risk: RiskEvaluation) -> str:
    risk_pct = risk.risk_pct
    if risk_pct is not None and risk_pct > 0.18:
        return "EXTREME_WIDE_STOP"
    if risk.stop_quality == "wide" or (risk_pct is not None and risk_pct > 0.10):
        return "WIDE_STOP"
    return "NONE"


def _execution_restriction(action_label: str, execution: ExecutionEvaluation) -> str:
    distance = execution.distance_to_entry_pct
    if action_label == "READY":
        return "NONE"
    if action_label == "NEAR_TRIGGER":
        return "NEED_CONFIRMATION"
    if action_label == "SKIP_WIDE_RISK":
        if distance is not None and distance > 0.05:
            return "FAR_FROM_ENTRY"
        return "SKIP"
    if action_label == "WATCH_WIDE_RISK":
        return "WATCH_ONLY"
    if action_label == "WATCH":
        if distance is not None and distance > 0.04:
            return "FAR_FROM_ENTRY"
        return "NEED_CONFIRMATION"
    return "SKIP"


def _apply_risk_penalty(execution_score: float, risk_pct: float | None) -> float:
    if risk_pct is None:
        return execution_score
    if risk_pct > 0.25:
        return execution_score * 0.2
    if risk_pct > 0.18:
        return execution_score * 0.4
    if risk_pct > 0.12:
        return execution_score * 0.65
    return execution_score


def _apply_observation_maturity_boost(execution_score: float, trigger_maturity_score: float, action_label: str) -> float:
    if action_label in {"WATCH", "WATCH_WIDE_RISK"}:
        return execution_score + trigger_maturity_score * 0.15
    return execution_score


def _final_trade_priority(execution_score: float, setup_score: float, trigger_score: float) -> float:
    return round(execution_score * 0.6 + setup_score * 0.25 + trigger_score * 0.15, 4)


def build_trigger_evaluation(record: dict[str, Any]) -> TriggerEvaluation:
    scan_state = _scan_state_from_raw(record)
    flags_raw = _mapping(record.get("trigger_flags"))
    flags = {str(key): _to_bool(value) for key, value in flags_raw.items()}
    reasons = _listify_reasons(
        record.get("failed_conditions"),
        _mapping(record.get("metadata")).get("missing_trigger_conditions"),
    )
    trigger_pass = _to_bool(record.get("trigger_pass"))
    if not trigger_pass and not reasons:
        missing = [key for key, value in flags.items() if not value and key != "intraday_used"]
        reasons = [f"{name}_missing" for name in missing] if missing else ["trigger_reason_missing"]
    completeness = 1.0 if trigger_pass else (sum(1 for value in flags.values() if value) / max(len(flags), 1))
    if trigger_pass:
        summary = "Trigger complete"
    elif reasons:
        summary = "Missing: " + ", ".join(reasons)
    else:
        summary = "Awaiting trigger"
    return TriggerEvaluation(
        trigger_pass=trigger_pass,
        reasons=reasons,
        flags=flags,
        scan_state=scan_state,
        completeness=round(completeness, 4),
        summary=summary,
    )


def build_projected_exit_plan(record: dict[str, Any]) -> ProjectedExitPlan:
    risk = _mapping(record.get("risk"))
    exit_plan = _mapping(record.get("exit_plan"))
    stop_price = _to_float(risk.get("primary_stop"))
    entry_reference = _entry_reference_from_hint(record)
    tp1 = _to_float(exit_plan.get("tp1"))
    tp2 = _to_float(exit_plan.get("tp2"))
    stop_quality = str(record.get("stop_quality") or risk.get("stop_quality") or "unknown")
    risk_pct = _to_float(risk.get("risk_pct"))
    runner_position_pct = _to_float(exit_plan.get("runner_position_pct"))
    partial_exit_position_pct = _to_float(exit_plan.get("partial_exit_position_pct"))
    trailing_method = exit_plan.get("trailing_method")
    summary = f"Projected stop {stop_price}, tp1 {tp1}, tp2 {tp2}"
    return ProjectedExitPlan(
        stop_price=stop_price,
        entry_reference=entry_reference,
        tp1=tp1,
        tp2=tp2,
        stop_quality=stop_quality,
        risk_pct=risk_pct,
        runner_position_pct=runner_position_pct,
        partial_exit_position_pct=partial_exit_position_pct,
        trailing_method=str(trailing_method) if trailing_method is not None else None,
        summary=summary,
    )


def build_active_exit_plan(record: dict[str, Any], position_state: PositionState) -> ActiveExitPlan | None:
    if position_state == PositionState.NOT_ENTERED:
        return None
    exit_plan = _mapping(record.get("exit_plan"))
    exit_triggered = _to_bool(exit_plan.get("exit_triggered"))
    return ActiveExitPlan(
        lifecycle_state=position_state,
        trail_level=_to_float(exit_plan.get("trail_level")),
        exit_triggered=exit_triggered,
        partial_taken=position_state in {PositionState.PARTIAL_TAKEN, PositionState.RUNNER_MODE, PositionState.CLOSED},
        runner_position_pct=_to_float(exit_plan.get("runner_position_pct")),
    )


def build_risk_evaluation(record: dict[str, Any], position_state: PositionState) -> RiskEvaluation:
    projected = build_projected_exit_plan(record)
    active = build_active_exit_plan(record, position_state)
    target_consistent = validate_target_stop_relationship(projected).is_valid
    summary = "Projected exit only" if active is None else f"Active lifecycle: {active.lifecycle_state.value}"
    return RiskEvaluation(
        projected_exit_plan=projected,
        active_exit_plan=active,
        target_consistent=target_consistent,
        stop_quality=projected.stop_quality,
        risk_pct=projected.risk_pct,
        summary=summary,
    )


def compute_execution_evaluation(
    record: dict[str, Any],
    trigger: TriggerEvaluation,
    risk: RiskEvaluation,
) -> ExecutionEvaluation:
    close = _to_float(record.get("close"))
    entry_reference = _entry_reference_from_hint(record) or risk.projected_exit_plan.entry_reference
    distance = _distance_to_entry_pct(record, close, entry_reference)
    in_entry_zone = _in_entry_zone(record, distance)
    liquidity = _liquidity_grade(record)
    missing_inputs = _missing_execution_inputs(entry_reference, distance, liquidity)
    stop_quality = risk.stop_quality
    trigger_maturity_score = _trigger_maturity_score(trigger)
    entry_proximity_score = _entry_proximity_score(distance, in_entry_zone)
    risk_quality_score = _risk_quality_score(risk.risk_pct, stop_quality)
    liquidity_score = _liquidity_score(liquidity)
    execution_score = (
        entry_proximity_score * 0.25
        + risk_quality_score * 0.40
        + trigger_maturity_score * 0.20
        + liquidity_score * 0.15
    )

    return ExecutionEvaluation(
        entry_reference=entry_reference,
        close=close,
        distance_to_entry_pct=round(distance, 4) if distance is not None else None,
        in_entry_zone=in_entry_zone,
        liquidity_grade=liquidity,
        stop_quality=stop_quality,
        trigger_complete=trigger.trigger_pass,
        missing_inputs=missing_inputs,
        trigger_maturity_score=trigger_maturity_score,
        risk_restriction="NONE",
        execution_restriction="NONE",
        execution_score=round(execution_score, 4),
        final_trade_priority=None,
        action_label="WATCH",
    )


def validate_target_stop_relationship(projected: ProjectedExitPlan) -> OutputValidationResult:
    errors: list[str] = []
    stop_price = projected.stop_price
    entry_reference = projected.entry_reference
    tp1 = projected.tp1
    tp2 = projected.tp2
    if stop_price is not None and entry_reference is not None and not (stop_price < entry_reference):
        errors.append("stop_price_must_be_below_entry_reference")
    if entry_reference is not None and tp1 is not None and not (entry_reference < tp1):
        errors.append("entry_reference_must_be_below_tp1")
    if tp1 is not None and tp2 is not None and not (tp1 <= tp2):
        errors.append("tp1_must_be_lte_tp2")
    return OutputValidationResult(is_valid=not errors, errors=errors)


def validate_output_contract(
    record: dict[str, Any],
    scan_state: ScanState,
    position_state: PositionState,
    trigger: TriggerEvaluation,
    risk: RiskEvaluation,
    execution: ExecutionEvaluation,
) -> OutputValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    target_validation = validate_target_stop_relationship(risk.projected_exit_plan)
    errors.extend(target_validation.errors)

    if position_state == PositionState.NOT_ENTERED and risk.active_exit_plan is not None:
        errors.append("not_entered_cannot_have_active_exit_plan")

    if position_state == PositionState.NOT_ENTERED and risk.active_exit_plan is None:
        exit_plan = risk.projected_exit_plan
        if exit_plan.runner_position_pct is not None and exit_plan.runner_position_pct <= 0:
            errors.append("runner_position_pct_must_be_positive_when_present")

    if scan_state in {ScanState.CANDIDATE, ScanState.NEAR_TRIGGER, ScanState.TRIGGERED, ScanState.CONFIRMED, ScanState.REJECTED} and position_state != PositionState.NOT_ENTERED:
        errors.append("pre_entry_scan_state_requires_not_entered_position_state")

    if not trigger.trigger_pass and not trigger.reasons:
        errors.append("trigger_failure_requires_reasons")
    if "trigger_reason_missing" in trigger.reasons:
        errors.append("trigger_failure_requires_reasons")

    raw_exit_plan = _mapping(record.get("exit_plan"))
    if (risk.active_exit_plan is not None and risk.active_exit_plan.exit_triggered and position_state == PositionState.NOT_ENTERED) or (
        position_state == PositionState.NOT_ENTERED and _to_bool(raw_exit_plan.get("exit_triggered"))
    ):
        errors.append("not_entered_cannot_have_exit_triggered")
    if execution.missing_inputs:
        errors.extend(f"missing_input:{name}" for name in execution.missing_inputs)

    if risk.risk_pct is not None and risk.risk_pct > 0.12:
        warnings.append("risk_pct_extremely_wide")

    return OutputValidationResult(
        is_valid=not errors,
        errors=errors,
        warnings=warnings,
        score_blocked_by_validation=bool(errors),
        score_block_reason=_score_block_reason(errors),
    )


def _build_note(trigger: TriggerEvaluation, risk: RiskEvaluation, execution: ExecutionEvaluation) -> str:
    chunks = [trigger.summary]
    if risk.risk_pct is not None:
        chunks.append(f"risk {risk.risk_pct:.2%}")
    if execution.distance_to_entry_pct is not None:
        chunks.append(f"distance {execution.distance_to_entry_pct:.2%}")
    chunks.append(f"trigger maturity {execution.trigger_maturity_score:.1f}")
    if execution.risk_restriction != "NONE":
        chunks.append(f"risk restriction {execution.risk_restriction}")
    if execution.execution_restriction != "NONE":
        chunks.append(f"execution restriction {execution.execution_restriction}")
    chunks.append(f"liquidity {execution.liquidity_grade.value}")
    return "; ".join(chunks)


def _route_item(
    scan_state: ScanState,
    position_state: PositionState,
    trigger: TriggerEvaluation,
    risk: RiskEvaluation,
    execution: ExecutionEvaluation,
    validation: OutputValidationResult,
) -> RouteBucket:
    if not validation.is_valid:
        return RouteBucket.INVALID
    if position_state != PositionState.NOT_ENTERED:
        return RouteBucket.OBSERVATION_SHEET
    if execution.action_label not in {"READY", "NEAR_TRIGGER"}:
        return RouteBucket.OBSERVATION_SHEET
    if execution.action_label in {"READY", "NEAR_TRIGGER"}:
        return RouteBucket.TRADE_SHEET
    if execution.action_label in {"WATCH", "WATCH_WIDE_RISK", "SKIP_WIDE_RISK"}:
        return RouteBucket.OBSERVATION_SHEET
    return RouteBucket.INVALID


def _detail_key(record: dict[str, Any]) -> str:
    return f"{record.get('setup_type', 'setup')}::{record.get('symbol', '')}"


def _sheet_item_from_record(record: dict[str, Any]) -> TradeSheetItem:
    scan_state = _scan_state_from_raw(record)
    position_state = _position_state_from_raw(record)
    trigger = build_trigger_evaluation(record)
    risk = build_risk_evaluation(record, position_state)
    execution = compute_execution_evaluation(record, trigger, risk)
    validation = validate_output_contract(record, scan_state, position_state, trigger, risk, execution)
    setup_score = round(_to_float(record.get("total_score")) or 0.0, 4)
    trigger_score = round((_to_float(record.get("trigger_score")) or _to_float(record.get("confirmation_score")) or _to_float(record.get("retest_score")) or 0.0), 4)
    if not validation.is_valid:
        execution = ExecutionEvaluation(
            entry_reference=execution.entry_reference,
            close=execution.close,
            distance_to_entry_pct=execution.distance_to_entry_pct,
            in_entry_zone=execution.in_entry_zone,
            liquidity_grade=execution.liquidity_grade,
            stop_quality=execution.stop_quality,
            trigger_complete=execution.trigger_complete,
            missing_inputs=execution.missing_inputs,
            trigger_maturity_score=execution.trigger_maturity_score,
            risk_restriction=_risk_restriction(risk),
            execution_restriction="SKIP",
            execution_score=None,
            final_trade_priority=None,
            action_label="INVALID",
        )
    else:
        action_label = _determine_action_label(trigger, risk, execution, validation)
        tuned_execution_score = _apply_risk_penalty(execution.execution_score or 0.0, risk.risk_pct)
        tuned_execution_score = _apply_observation_maturity_boost(
            tuned_execution_score,
            execution.trigger_maturity_score,
            action_label,
        )
        execution = ExecutionEvaluation(
            entry_reference=execution.entry_reference,
            close=execution.close,
            distance_to_entry_pct=execution.distance_to_entry_pct,
            in_entry_zone=execution.in_entry_zone,
            liquidity_grade=execution.liquidity_grade,
            stop_quality=execution.stop_quality,
            trigger_complete=execution.trigger_complete,
            missing_inputs=execution.missing_inputs,
            trigger_maturity_score=execution.trigger_maturity_score,
            risk_restriction=_risk_restriction(risk),
            execution_restriction=_execution_restriction(action_label, execution),
            execution_score=round(tuned_execution_score, 4),
            final_trade_priority=_final_trade_priority(tuned_execution_score, setup_score, trigger_score),
            action_label=action_label,
        )
    route = _route_item(scan_state, position_state, trigger, risk, execution, validation)
    note = _build_note(trigger, risk, execution)

    item_cls = TradeSheetItem if route == RouteBucket.TRADE_SHEET else ObservationSheetItem
    return item_cls(
        detail_key=_detail_key(record),
        symbol=str(record.get("symbol", "")),
        name=str(record.get("name", "")),
        industry=str(record.get("industry", "All")),
        setup_type=str(record.get("setup_type", "")),
        scan_state=scan_state,
        position_state=position_state,
        setup_score=setup_score,
        trigger_score=trigger_score,
        execution_score=execution.execution_score,
        final_trade_priority=execution.final_trade_priority,
        action_label=execution.action_label,
        trigger_evaluation=trigger,
        risk_evaluation=risk,
        execution_evaluation=execution,
        validation=validation,
        route=route,
        close=execution.close,
        entry_reference=execution.entry_reference,
        distance_to_entry_pct=execution.distance_to_entry_pct,
        stop_price=risk.projected_exit_plan.stop_price,
        tp1=risk.projected_exit_plan.tp1,
        tp2=risk.projected_exit_plan.tp2,
        note=note,
        failed_conditions=trigger.reasons,
    )


def _serialize_item(item: TradeSheetItem) -> dict[str, Any]:
    payload = asdict(item)
    payload["scan_state"] = item.scan_state.value
    payload["position_state"] = item.position_state.value
    payload["route"] = item.route.value
    payload["execution_evaluation"]["liquidity_grade"] = item.execution_evaluation.liquidity_grade.value
    payload["trigger_evaluation"]["scan_state"] = item.trigger_evaluation.scan_state.value
    payload["validation"]["score_block_reason"] = item.validation.score_block_reason.value
    if item.risk_evaluation.active_exit_plan is not None:
        payload["risk_evaluation"]["active_exit_plan"]["lifecycle_state"] = item.risk_evaluation.active_exit_plan.lifecycle_state.value
    return payload


def _flatten_for_table(item: TradeSheetItem) -> dict[str, Any]:
    return {
        "detail_key": item.detail_key,
        "symbol": item.symbol,
        "name": item.name,
        "industry": item.industry,
        "setup_type": item.setup_type,
        "route": item.route.value,
        "scan_state": item.scan_state.value,
        "position_state": item.position_state.value,
        "action_label": item.action_label,
        "setup_score": item.setup_score,
        "trigger_score": item.trigger_score,
        "trigger_maturity_score": item.execution_evaluation.trigger_maturity_score,
        "execution_score": item.execution_score,
        "final_trade_priority": item.final_trade_priority,
        "trigger_pass": item.trigger_evaluation.trigger_pass,
        "trigger_reasons": ",".join(item.trigger_evaluation.reasons),
        "close": item.close,
        "entry_reference": item.entry_reference,
        "distance_to_entry_pct": item.distance_to_entry_pct,
        "in_entry_zone": item.execution_evaluation.in_entry_zone,
        "stop_price": item.stop_price,
        "stop_quality": item.execution_evaluation.stop_quality,
        "risk_pct": item.risk_evaluation.risk_pct,
        "risk_restriction": item.execution_evaluation.risk_restriction,
        "execution_restriction": item.execution_evaluation.execution_restriction,
        "tp1": item.tp1,
        "tp2": item.tp2,
        "liquidity_grade": item.execution_evaluation.liquidity_grade.value,
        "score_blocked_by_validation": item.validation.score_blocked_by_validation,
        "score_block_reason": item.validation.score_block_reason.value,
        "validation_errors": ",".join(item.validation.errors),
        "note": item.note,
    }


def build_intraday_watchlist(records: list[dict[str, Any]], strategy_name: str = "intraday_watchlist") -> dict[str, Any]:
    items = [_sheet_item_from_record(record) for record in records]
    trade_sheet = [item for item in items if item.route == RouteBucket.TRADE_SHEET]
    observation_sheet = [item for item in items if item.route == RouteBucket.OBSERVATION_SHEET]
    invalid_items = [item for item in items if item.route == RouteBucket.INVALID]

    sort_key = lambda item: (
        -(item.final_trade_priority or 0.0),
        -(item.execution_evaluation.trigger_maturity_score or 0.0),
        -(item.execution_score or 0.0),
        -item.setup_score,
        item.symbol,
    )
    trade_sheet.sort(key=sort_key)
    observation_sheet.sort(key=sort_key)
    invalid_items.sort(key=sort_key)

    combined = [*trade_sheet, *observation_sheet]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategy_name": strategy_name,
        "trade_sheet": [_serialize_item(item) for item in trade_sheet],
        "observation_sheet": [_serialize_item(item) for item in observation_sheet],
        "invalid_items": [_serialize_item(item) for item in invalid_items],
        "intraday_watchlist": [_serialize_item(item) for item in combined],
        "details_map": {item.detail_key: _serialize_item(item) for item in [*combined, *invalid_items]},
        "details_by_symbol": {item.symbol: _serialize_item(item) for item in [*combined, *invalid_items]},
        "details_index": [item.detail_key for item in combined],
        "summary": {
            "trade_sheet_count": len(trade_sheet),
            "observation_sheet_count": len(observation_sheet),
            "invalid_item_count": len(invalid_items),
        },
        "metadata": {
            "trade_sheet_semantics": "priority_monitor_not_immediate_order",
        },
    }


def export_intraday_watchlist(payload: dict[str, Any], json_path: str | Path, csv_path: str | Path) -> None:
    json_target = Path(json_path)
    csv_target = Path(csv_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    csv_target.parent.mkdir(parents=True, exist_ok=True)

    json_target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    combined_rows = []
    for item in payload.get("intraday_watchlist", []):
        combined_rows.append(
            {
                "detail_key": item["detail_key"],
                "symbol": item["symbol"],
                "name": item["name"],
                "industry": item["industry"],
                "setup_type": item["setup_type"],
                "route": item["route"],
                "scan_state": item["scan_state"],
                "position_state": item["position_state"],
                "action_label": item["action_label"],
                "setup_score": item["setup_score"],
                "trigger_score": item["trigger_score"],
                "trigger_maturity_score": item["execution_evaluation"]["trigger_maturity_score"],
                "execution_score": item["execution_score"],
                "final_trade_priority": item["final_trade_priority"],
                "trigger_pass": item["trigger_evaluation"]["trigger_pass"],
                "trigger_reasons": ",".join(item["trigger_evaluation"]["reasons"]),
                "close": item["close"],
                "entry_reference": item["entry_reference"],
                "distance_to_entry_pct": item["distance_to_entry_pct"],
                "in_entry_zone": item["execution_evaluation"]["in_entry_zone"],
                "stop_price": item["stop_price"],
                "stop_quality": item["execution_evaluation"]["stop_quality"],
                "risk_pct": item["risk_evaluation"]["risk_pct"],
                "risk_restriction": item["execution_evaluation"]["risk_restriction"],
                "execution_restriction": item["execution_evaluation"]["execution_restriction"],
                "tp1": item["tp1"],
                "tp2": item["tp2"],
                "liquidity_grade": item["execution_evaluation"]["liquidity_grade"],
                "score_blocked_by_validation": item["validation"]["score_blocked_by_validation"],
                "score_block_reason": item["validation"]["score_block_reason"],
                "validation_errors": ",".join(item["validation"]["errors"]),
                "note": item["note"],
            }
        )
    pd.DataFrame(combined_rows, columns=COMBINED_COLUMNS).to_csv(csv_target, index=False, encoding="utf-8-sig")

    sibling_stem = csv_target.stem.replace("intraday_watchlist", "")
    trade_csv = csv_target.with_name(f"trade_sheet{sibling_stem}.csv")
    observation_csv = csv_target.with_name(f"observation_sheet{sibling_stem}.csv")
    invalid_csv = csv_target.with_name(f"invalid_watchlist_items{sibling_stem}.csv")

    for target, key in (
        (trade_csv, "trade_sheet"),
        (observation_csv, "observation_sheet"),
        (invalid_csv, "invalid_items"),
    ):
        rows = []
        for item in payload.get(key, []):
            rows.append(
                {
                    "detail_key": item["detail_key"],
                    "symbol": item["symbol"],
                    "name": item["name"],
                    "industry": item["industry"],
                    "setup_type": item["setup_type"],
                    "route": item["route"],
                    "scan_state": item["scan_state"],
                    "position_state": item["position_state"],
                "action_label": item["action_label"],
                "setup_score": item["setup_score"],
                "trigger_score": item["trigger_score"],
                "trigger_maturity_score": item["execution_evaluation"]["trigger_maturity_score"],
                "execution_score": item["execution_score"],
                "final_trade_priority": item["final_trade_priority"],
                    "trigger_pass": item["trigger_evaluation"]["trigger_pass"],
                    "trigger_reasons": ",".join(item["trigger_evaluation"]["reasons"]),
                    "close": item["close"],
                    "entry_reference": item["entry_reference"],
                    "distance_to_entry_pct": item["distance_to_entry_pct"],
                    "in_entry_zone": item["execution_evaluation"]["in_entry_zone"],
                "stop_price": item["stop_price"],
                "stop_quality": item["execution_evaluation"]["stop_quality"],
                "risk_pct": item["risk_evaluation"]["risk_pct"],
                "risk_restriction": item["execution_evaluation"]["risk_restriction"],
                "execution_restriction": item["execution_evaluation"]["execution_restriction"],
                "tp1": item["tp1"],
                "tp2": item["tp2"],
                    "liquidity_grade": item["execution_evaluation"]["liquidity_grade"],
                    "score_blocked_by_validation": item["validation"]["score_blocked_by_validation"],
                    "score_block_reason": item["validation"]["score_block_reason"],
                    "validation_errors": ",".join(item["validation"]["errors"]),
                    "note": item["note"],
                }
            )
        pd.DataFrame(rows, columns=COMBINED_COLUMNS).to_csv(target, index=False, encoding="utf-8-sig")
