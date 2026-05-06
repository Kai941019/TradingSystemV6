from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .config import ScannerConfig
from .engine import prepare_symbol_dataframe
from .universe import load_price_history


@dataclass(slots=True)
class HoldingAdvice:
    date: str
    symbol: str
    close: float
    trend_pass: bool
    confluence_pass: bool
    entry_trigger_pass: bool
    buy_signal: bool
    swing_low: float | None
    swing_high: float | None
    fib_050: float | None
    fib_0618: float | None
    avwap: float | None
    poc: float | None
    zone_lower: float | None
    zone_upper: float | None
    stop_loss: float | None
    take_profit_1: float | None
    take_profit_1_action: str
    chandelier_exit: float | None
    trailing_action: str
    notes: str


def parse_holding_symbols(raw: str) -> list[str]:
    symbols = [item.strip() for item in re.split(r"[,，\s]+", raw) if item.strip()]
    deduped: list[str] = []
    seen: set[str] = set()
    for symbol in symbols:
        normalized = symbol.upper()
        if normalized not in seen:
            seen.add(normalized)
            deduped.append(normalized)
    return deduped


def prompt_holding_symbols() -> list[str]:
    try:
        raw = input("請輸入已持有標的代號（可用逗號或空白分隔；若無持倉請直接按 Enter）：").strip()
    except EOFError:
        raw = ""
    return parse_holding_symbols(raw)


def load_holding_symbols(symbols_arg: str | None = None, symbols_file: str | Path | None = None) -> list[str] | None:
    if symbols_arg is not None:
        return parse_holding_symbols(symbols_arg)
    if symbols_file is not None:
        path = Path(symbols_file)
        if path.exists():
            return parse_holding_symbols(path.read_text(encoding="utf-8-sig"))
        return []
    return None


def _safe_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


# Override the legacy prompt/parser text above; the original strings were mojibake
# from an older encoding pass.
def parse_holding_symbols(raw: str) -> list[str]:
    symbols = [item.strip() for item in re.split(r"[,，\s]+", raw) if item.strip()]
    deduped: list[str] = []
    seen: set[str] = set()
    for symbol in symbols:
        normalized = symbol.upper()
        if normalized not in seen:
            seen.add(normalized)
            deduped.append(normalized)
    return deduped


def prompt_holding_symbols() -> list[str]:
    try:
        raw = input("請輸入已持有標的代號（可用逗號或空白分隔；若無持股請直接按 Enter）：").strip()
    except EOFError:
        raw = ""
    return parse_holding_symbols(raw)


def _swing_indices(df: pd.DataFrame, column: str, window: int, mode: str) -> list[int]:
    values = df[column].to_numpy()
    indices: list[int] = []
    for idx in range(window, len(df) - window):
        center = values[idx]
        left = values[idx - window:idx]
        right = values[idx + 1:idx + 1 + window]
        if mode == "high" and center >= left.max() and center >= right.max():
            indices.append(idx)
        if mode == "low" and center <= left.min() and center <= right.min():
            indices.append(idx)
    return indices


def _trend_identification(df: pd.DataFrame, cfg: ScannerConfig) -> tuple[bool, dict[str, float | bool | None]]:
    last = df.iloc[-1]
    high_indices = _swing_indices(df, "high", cfg.swing_window, "high")
    low_indices = _swing_indices(df, "low", cfg.swing_window, "low")
    previous_swing_high = float(df.iloc[high_indices[-1]]["high"]) if high_indices else None
    previous_swing_low = float(df.iloc[low_indices[-1]]["low"]) if low_indices else None

    close_above_ema50 = bool(pd.notna(last["ema50"]) and float(last["close"]) > float(last["ema50"]))
    higher_high = bool(previous_swing_high is not None and float(last["high"]) > previous_swing_high)
    higher_low = bool(previous_swing_low is not None and float(last["low"]) > previous_swing_low)
    momentum_ok = bool(
        pd.notna(last["adx14"])
        and pd.notna(last["plus_di14"])
        and pd.notna(last["minus_di14"])
        and float(last["adx14"]) > 20
        and float(last["plus_di14"]) > float(last["minus_di14"])
    )
    return close_above_ema50 and higher_high and higher_low and momentum_ok, {
        "close_above_ema50": close_above_ema50,
        "higher_high": higher_high,
        "higher_low": higher_low,
        "momentum_ok": momentum_ok,
        "previous_swing_high": previous_swing_high,
        "previous_swing_low": previous_swing_low,
        "adx14": _safe_float(last["adx14"]),
        "plus_di14": _safe_float(last["plus_di14"]),
        "minus_di14": _safe_float(last["minus_di14"]),
    }


def _active_wave(df: pd.DataFrame, cfg: ScannerConfig) -> tuple[int | None, int | None]:
    high_indices = _swing_indices(df, "high", cfg.swing_window, "high")
    low_indices = _swing_indices(df, "low", cfg.swing_window, "low")
    if not low_indices:
        return None, None

    for low_idx in reversed(low_indices):
        highs_after = [idx for idx in high_indices if idx > low_idx]
        if highs_after:
            high_idx = max(highs_after, key=lambda idx: float(df.iloc[idx]["high"]))
            return low_idx, high_idx

    low_idx = low_indices[-1]
    high_idx = int(df["high"].iloc[low_idx:].idxmax())
    if high_idx <= low_idx:
        return None, None
    return low_idx, high_idx


def _volume_profile_poc(wave: pd.DataFrame, bins: int = 24) -> float | None:
    if wave.empty:
        return None
    low = float(wave["low"].min())
    high = float(wave["high"].max())
    if high <= low:
        return float(wave.iloc[-1]["close"])

    typical = ((wave["high"] + wave["low"] + wave["close"]) / 3).to_numpy()
    volume = wave["volume"].to_numpy()
    bin_edges = np.linspace(low, high, bins + 1)
    bin_ids = np.clip(np.digitize(typical, bin_edges) - 1, 0, bins - 1)
    bucket_volume = np.zeros(bins)
    for bucket, vol in zip(bin_ids, volume):
        bucket_volume[bucket] += vol
    poc_bucket = int(bucket_volume.argmax())
    return float((bin_edges[poc_bucket] + bin_edges[poc_bucket + 1]) / 2)


def _confluence_zone(df: pd.DataFrame, cfg: ScannerConfig, tolerance_pct: float = 0.01) -> tuple[bool, dict[str, float | int | None]]:
    low_idx, high_idx = _active_wave(df, cfg)
    if low_idx is None or high_idx is None:
        return False, {}

    swing_low = float(df.iloc[low_idx]["low"])
    swing_high = float(df.iloc[high_idx]["high"])
    if swing_high <= swing_low:
        return False, {}

    fib_050 = swing_high - 0.500 * (swing_high - swing_low)
    fib_0618 = swing_high - 0.618 * (swing_high - swing_low)
    anchored = df.iloc[low_idx:]
    tp = (anchored["high"] + anchored["low"] + anchored["close"]) / 3
    avwap = float((tp * anchored["volume"]).sum() / anchored["volume"].sum()) if anchored["volume"].sum() else None
    poc = _volume_profile_poc(df.iloc[low_idx:high_idx + 1])
    fib_lower = min(fib_050, fib_0618)
    fib_upper = max(fib_050, fib_0618)
    levels = [value for value in [avwap, poc, fib_050, fib_0618] if value is not None]
    center = float(np.mean(levels)) if levels else None
    max_deviation = max(abs(value - center) / center for value in levels) if center else None
    zone_match = bool(max_deviation is not None and max_deviation <= tolerance_pct)
    zone_lower = min([fib_lower, *(value for value in [avwap, poc] if value is not None)])
    zone_upper = max([fib_upper, *(value for value in [avwap, poc] if value is not None)])

    return zone_match, {
        "swing_low_index": low_idx,
        "swing_high_index": high_idx,
        "swing_low": swing_low,
        "swing_high": swing_high,
        "fib_050": fib_050,
        "fib_0618": fib_0618,
        "avwap": avwap,
        "poc": poc,
        "zone_lower": zone_lower,
        "zone_upper": zone_upper,
        "max_confluence_deviation_pct": max_deviation,
    }


def _entry_trigger(df: pd.DataFrame, zone: dict[str, float | int | None]) -> tuple[bool, dict[str, float | bool | None]]:
    if len(df) < 3 or zone.get("zone_lower") is None or zone.get("zone_upper") is None:
        return False, {}
    last = df.iloc[-1]
    prev = df.iloc[-2]
    third = df.iloc[-3]
    zone_lower = float(zone["zone_lower"])
    zone_upper = float(zone["zone_upper"])
    price_in_zone = bool(float(last["low"]) <= zone_upper and float(last["close"]) >= zone_lower)
    bullish_engulfing = bool(
        float(prev["close"]) < float(prev["open"])
        and float(last["close"]) > float(last["open"])
        and float(last["open"]) < float(prev["close"])
        and float(last["close"]) > float(prev["open"])
    )
    avg_volume_20 = df["volume"].iloc[-21:-1].mean() if len(df) >= 21 else np.nan
    volume_confirmed = bool(pd.notna(avg_volume_20) and float(last["volume"]) > float(avg_volume_20))
    bullish_fvg = bool(float(last["low"]) > float(third["high"]))
    trigger_pass = price_in_zone and bullish_engulfing and volume_confirmed
    return trigger_pass, {
        "price_in_zone": price_in_zone,
        "bullish_engulfing": bullish_engulfing,
        "volume_confirmed": volume_confirmed,
        "bullish_fvg": bullish_fvg,
        "avg_volume_20_before_trigger": _safe_float(avg_volume_20),
        "reversal_candle_low": float(last["low"]),
    }


def _risk_management(df: pd.DataFrame, zone: dict[str, float | int | None], trigger: dict[str, float | bool | None], cfg: ScannerConfig) -> dict[str, float | str | None]:
    last = df.iloc[-1]
    swing_low = zone.get("swing_low")
    swing_high = zone.get("swing_high")
    reversal_low = trigger.get("reversal_candle_low")
    stop_values = [value for value in [reversal_low, swing_low] if value is not None]
    stop_loss = min(float(value) for value in stop_values) if stop_values else None
    take_profit_1 = float(swing_high) if swing_high is not None else None
    tp1_action = "建議價格回到前波高點時平倉 50%" if take_profit_1 is not None and float(last["close"]) >= take_profit_1 else "尚未到 TP1，續抱並觀察"

    atr_ema = df["atr14"].ewm(span=14, adjust=False).mean()
    wave_start = int(zone.get("swing_low_index") or 0)
    highest_high = float(df["high"].iloc[wave_start:].max())
    atr_value = _safe_float(atr_ema.iloc[-1])
    chandelier = highest_high - cfg.chandelier_exit_factor * atr_value if atr_value is not None else None
    avwap = zone.get("avwap")
    exit_by_chandelier = bool(chandelier is not None and float(last["close"]) < chandelier)
    exit_by_avwap = bool(avwap is not None and float(last["close"]) < float(avwap))
    if exit_by_chandelier or exit_by_avwap:
        trailing_action = "Close < Chandelier Exit 或 AVWAP，建議賣出剩餘部位"
    else:
        trailing_action = "尚未跌破追蹤防守線，剩餘部位續抱"
    return {
        "stop_loss": stop_loss,
        "take_profit_1": take_profit_1,
        "take_profit_1_action": tp1_action,
        "chandelier_exit": chandelier,
        "trailing_action": trailing_action,
    }


def analyze_holding(symbol: str, cfg: ScannerConfig, history_dir: str | Path = "data/history") -> HoldingAdvice:
    history = load_price_history(symbol, data_dir=history_dir)
    if history is None or history.empty:
        return HoldingAdvice(
            date="N/A",
            symbol=symbol,
            close=0.0,
            trend_pass=False,
            confluence_pass=False,
            entry_trigger_pass=False,
            buy_signal=False,
            swing_low=None,
            swing_high=None,
            fib_050=None,
            fib_0618=None,
            avwap=None,
            poc=None,
            zone_lower=None,
            zone_upper=None,
            stop_loss=None,
            take_profit_1=None,
            take_profit_1_action="N/A",
            chandelier_exit=None,
            trailing_action="N/A",
            notes="找不到本地歷史資料，無法產生持倉建議。",
        )

    df = prepare_symbol_dataframe(history, cfg)
    trend_pass, trend_detail = _trend_identification(df, cfg)
    confluence_pass, zone = _confluence_zone(df, cfg)
    entry_trigger_pass, trigger = _entry_trigger(df, zone)
    risk = _risk_management(df, zone, trigger, cfg) if zone else {}
    buy_signal = trend_pass and confluence_pass and entry_trigger_pass
    last = df.iloc[-1]

    notes = []
    notes.append("趨勢成立" if trend_pass else "趨勢未完全成立")
    notes.append("共振區成立" if confluence_pass else "共振區未成立")
    notes.append("進場觸發成立" if entry_trigger_pass else "尚未出現完整進場觸發")
    if trigger.get("bullish_fvg"):
        notes.append("出現看多 FVG 加分條件")
    notes.append(
        f"ADX={trend_detail.get('adx14')}, +DI={trend_detail.get('plus_di14')}, -DI={trend_detail.get('minus_di14')}"
    )

    return HoldingAdvice(
        date=str(last["date"]),
        symbol=symbol,
        close=float(last["close"]),
        trend_pass=trend_pass,
        confluence_pass=confluence_pass,
        entry_trigger_pass=entry_trigger_pass,
        buy_signal=buy_signal,
        swing_low=_safe_float(zone.get("swing_low")),
        swing_high=_safe_float(zone.get("swing_high")),
        fib_050=_safe_float(zone.get("fib_050")),
        fib_0618=_safe_float(zone.get("fib_0618")),
        avwap=_safe_float(zone.get("avwap")),
        poc=_safe_float(zone.get("poc")),
        zone_lower=_safe_float(zone.get("zone_lower")),
        zone_upper=_safe_float(zone.get("zone_upper")),
        stop_loss=_safe_float(risk.get("stop_loss")),
        take_profit_1=_safe_float(risk.get("take_profit_1")),
        take_profit_1_action=str(risk.get("take_profit_1_action", "N/A")),
        chandelier_exit=_safe_float(risk.get("chandelier_exit")),
        trailing_action=str(risk.get("trailing_action", "N/A")),
        notes="；".join(notes),
    )


def analyze_holdings(symbols: list[str], cfg: ScannerConfig, history_dir: str | Path = "data/history") -> list[HoldingAdvice]:
    return [analyze_holding(symbol, cfg, history_dir=history_dir) for symbol in symbols]


def export_holding_advice(advice: list[HoldingAdvice], date_str: str, output_dir: str | Path = "output/watchlists") -> Path:
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"holdings_advice_{date_str}.csv"
    pd.DataFrame([asdict(item) for item in advice]).to_csv(path, index=False, encoding="utf-8-sig")

    markdown_path = base / f"holdings_advice_{date_str}.md"
    lines = [f"# Holdings Advice - {date_str}", ""]
    if not advice:
        lines.extend(["目前未輸入持有標的。", ""])
    for item in advice:
        lines.extend(
            [
                f"## {item.symbol}",
                f"- Close: {item.close:.2f}",
                f"- Trend / Confluence / Trigger: {item.trend_pass} / {item.confluence_pass} / {item.entry_trigger_pass}",
                f"- Buy Signal: {item.buy_signal}",
                f"- Swing Low / Swing High: {item.swing_low if item.swing_low is not None else 'N/A'} / {item.swing_high if item.swing_high is not None else 'N/A'}",
                f"- Fib 0.500 / 0.618: {item.fib_050 if item.fib_050 is not None else 'N/A'} / {item.fib_0618 if item.fib_0618 is not None else 'N/A'}",
                f"- AVWAP / POC: {item.avwap if item.avwap is not None else 'N/A'} / {item.poc if item.poc is not None else 'N/A'}",
                f"- Confluence Zone: {item.zone_lower if item.zone_lower is not None else 'N/A'} - {item.zone_upper if item.zone_upper is not None else 'N/A'}",
                f"- Stop Loss: {item.stop_loss if item.stop_loss is not None else 'N/A'}",
                f"- TP1: {item.take_profit_1 if item.take_profit_1 is not None else 'N/A'} ({item.take_profit_1_action})",
                f"- Chandelier Exit: {item.chandelier_exit if item.chandelier_exit is not None else 'N/A'}",
                f"- Trailing Action: {item.trailing_action}",
                f"- Notes: {item.notes}",
                "",
            ]
        )
    markdown_path.write_text("\n".join(lines), encoding="utf-8-sig")
    return path
