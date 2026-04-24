from __future__ import annotations

import pandas as pd

from .config import ScannerConfig
from .structure import detect_regime, find_swing_low


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0 or pd.isna(denominator):
        return None
    return float(numerator / denominator)


def _upper_shadow_ratio(row: pd.Series) -> float | None:
    candle_range = float(row["high"]) - float(row["low"])
    if candle_range <= 0:
        return None
    return float((float(row["high"]) - max(float(row["open"]), float(row["close"]))) / candle_range)


def _volume_vs_avg_on_row(df: pd.DataFrame, row_index: int, window: int) -> float | None:
    start = row_index - window
    if start < 0:
        return None
    avg_volume = df["volume"].iloc[start:row_index].mean()
    if avg_volume == 0 or pd.isna(avg_volume):
        return None
    return float(df.iloc[row_index]["volume"] / avg_volume)


def _price_tick(price: float) -> float:
    if price < 10:
        return 0.01
    if price < 50:
        return 0.05
    if price < 100:
        return 0.1
    if price < 500:
        return 0.5
    if price < 1000:
        return 1.0
    return 5.0


def _near_pct(value: float | None, reference: float | None) -> float | None:
    if value is None or reference is None or reference == 0:
        return None
    return abs(value - reference) / abs(reference)


def _recent_swing_high(df: pd.DataFrame, lookback: int) -> float | None:
    window = df.tail(lookback)
    if window.empty:
        return None
    value = window["high"].max()
    return None if pd.isna(value) else float(value)


def _recent_base_low(df: pd.DataFrame, lookback: int) -> float | None:
    window = df.tail(lookback)
    if window.empty:
        return None
    value = window["low"].min()
    return None if pd.isna(value) else float(value)


def evaluate_market_regime(df: pd.DataFrame | None, cfg: ScannerConfig) -> dict:
    if df is None or len(df) < max(cfg.ma_long, cfg.market_return_lookback + 1):
        return {
            "market_regime": "Unknown",
            "market_ma50": None,
            "market_ma200": None,
            "market_return_5d": None,
            "market_pass": False,
        }

    last = df.iloc[-1]
    prev_close = df["close"].iloc[-(cfg.market_return_lookback + 1)]
    market_return = _safe_ratio(float(last["close"]) - float(prev_close), float(prev_close))
    market_ma50 = float(last["ma60"]) if pd.notna(last["ma60"]) else None
    market_ma200 = float(last["ma200"]) if pd.notna(last["ma200"]) else None
    market_pass = bool(
        market_ma50 is not None
        and market_ma200 is not None
        and market_return is not None
        and market_ma50 > market_ma200
        and market_return > cfg.market_max_drawdown_5d
    )
    return {
        "market_regime": "Bull" if market_pass else "Bear",
        "market_ma50": market_ma50,
        "market_ma200": market_ma200,
        "market_return_5d": market_return,
        "market_pass": market_pass,
    }


def _trend_filter(df: pd.DataFrame, row_index: int) -> tuple[bool, str]:
    row = df.iloc[row_index]
    ma20_slope = df["ma20_slope_5"].iloc[row_index]
    trend_ok = bool(
        pd.notna(row["ma20"])
        and pd.notna(row["ma60"])
        and row["close"] > row["ma20"] > row["ma60"]
        and pd.notna(ma20_slope)
        and ma20_slope > 0
    )
    return trend_ok, detect_regime(df.iloc[: row_index + 1], 5)


def _trend_score(df: pd.DataFrame, row_index: int, swing_low: float | None, cfg: ScannerConfig) -> tuple[float, dict]:
    row = df.iloc[row_index]
    score = 0.0
    detail: dict[str, float | bool | None] = {}

    if pd.notna(row["close"]) and pd.notna(row["ma20"]) and row["close"] > row["ma20"]:
        score += 2
        detail["close_above_ma20"] = True
    if pd.notna(row["ma20"]) and pd.notna(row["ma50"]) and row["ma20"] > row["ma50"]:
        score += 3
        detail["ma20_above_ma50"] = True
    if pd.notna(row["ma50"]) and pd.notna(row["ma200"]) and row["ma50"] > row["ma200"]:
        score += 3
        detail["ma50_above_ma200"] = True

    ma20_slope = df["ma20_slope_5"].iloc[row_index] if "ma20_slope_5" in df.columns else None
    ma50_slope = ((row["ma50"] - df["ma50"].iloc[max(0, row_index - cfg.ma_slope_lookback)]) / df["ma50"].iloc[max(0, row_index - cfg.ma_slope_lookback)]
        if row_index >= cfg.ma_slope_lookback and pd.notna(row["ma50"]) and pd.notna(df["ma50"].iloc[max(0, row_index - cfg.ma_slope_lookback)]) and df["ma50"].iloc[max(0, row_index - cfg.ma_slope_lookback)] != 0
        else None)
    prev_ma20_slope = df["ma20_slope_5"].iloc[max(0, row_index - cfg.ma_acceleration_lookback)] if "ma20_slope_5" in df.columns else None
    if ma20_slope is not None and pd.notna(ma20_slope) and ma20_slope > 0:
        score += 2
    if ma50_slope is not None and pd.notna(ma50_slope) and ma50_slope > 0:
        score += 2
    if (
        ma20_slope is not None
        and pd.notna(ma20_slope)
        and ma20_slope > 0.01
        and prev_ma20_slope is not None
        and pd.notna(prev_ma20_slope)
        and ma20_slope > prev_ma20_slope
    ):
        score += 2

    high60 = _recent_swing_high(df.iloc[: row_index + 1], 60)
    if pd.notna(row["close"]) and pd.notna(row["ma20"]) and row["close"] > row["ma20"]:
        score += 2
    close_to_high60 = None if high60 is None else (float(row["close"]) - high60) / high60
    if close_to_high60 is not None and close_to_high60 >= -0.15:
        score += 2
    if swing_low is not None and float(row["close"]) >= swing_low:
        score += 2

    detail["trend_score"] = score
    detail["close_to_high60_pct"] = close_to_high60
    return min(score, 20.0), detail


def _common_exclusions(df: pd.DataFrame, row_index: int, cfg: ScannerConfig) -> dict:
    row = df.iloc[row_index]
    prev_close = df.iloc[row_index - 1]["close"] if row_index >= 1 else None
    atr_value = float(row["atr14"]) if pd.notna(row["atr14"]) else None
    gap_atr = None
    gap_chase = False
    if prev_close is not None and atr_value:
        gap_atr = abs(float(row["open"]) - float(prev_close)) / atr_value if atr_value > 0 else None
        gap_chase = bool(gap_atr is not None and gap_atr > cfg.gap_atr_chase_max)
    return {
        "earnings_blocked": False,
        "theme_exposure_blocked": False,
        "gap_atr": gap_atr,
        "gap_chase": gap_chase,
        "exclusion_pass": not gap_chase,
    }


def _find_breakout_box(df: pd.DataFrame, row_index: int, cfg: ScannerConfig) -> dict:
    best: dict | None = None
    for box_days in range(cfg.breakout_box_min_days, cfg.breakout_box_max_days + 1):
        start = row_index - box_days
        end = row_index
        if start < cfg.volume_ratio_window:
            continue
        box_df = df.iloc[start:end]
        if box_df.empty:
            continue
        box_top = float(box_df["high"].max())
        box_bottom = float(box_df["low"].min())
        close_to_top = _safe_ratio(box_top - float(df.iloc[row_index]["close"]), box_top)
        volume_ratio_before = _volume_vs_avg_on_row(df, row_index - 1, cfg.volume_ratio_window)
        long_upper_shadow = False
        for _, row in box_df.iterrows():
            shadow_ratio = _upper_shadow_ratio(row)
            if shadow_ratio is not None and shadow_ratio > cfg.upper_shadow_max_ratio:
                long_upper_shadow = True
                break
        if (
            close_to_top is not None
            and close_to_top < cfg.breakout_close_to_top_max
            and volume_ratio_before is not None
            and volume_ratio_before < cfg.breakout_pre_volume_ratio_max
            and not long_upper_shadow
        ):
            best = {
                "box_days": box_days,
                "box_top": box_top,
                "box_bottom": box_bottom,
                "close_to_top": close_to_top,
                "pre_breakout_volume_ratio": volume_ratio_before,
                "long_upper_shadow": long_upper_shadow,
            }
            break
    return best or {
        "box_days": None,
        "box_top": None,
        "box_bottom": None,
        "close_to_top": None,
        "pre_breakout_volume_ratio": None,
        "long_upper_shadow": None,
    }


def _pullback_quality_score(
    df: pd.DataFrame,
    row_index: int,
    swing_low: float | None,
    recent_high: float | None,
    cfg: ScannerConfig,
) -> tuple[float, dict]:
    row = df.iloc[row_index]
    base_low = _recent_base_low(df.iloc[: row_index + 1], max(cfg.breakout_box_max_days, 20))
    score = 0.0
    detail: dict[str, float | bool | None] = {}

    depth_ratio = None
    if recent_high is not None and base_low is not None and recent_high > base_low:
        depth_ratio = (recent_high - float(row["close"])) / (recent_high - base_low)
        if 0.10 <= depth_ratio <= 0.15:
            score += 8
        elif 0.05 <= depth_ratio < 0.10:
            score += 6
        elif 0.15 < depth_ratio <= 0.20:
            score += 4
        elif 0 <= depth_ratio < 0.05:
            score += 2

    ma20_distance = _near_pct(float(row["close"]), float(row["ma20"])) if pd.notna(row["ma20"]) else None
    avwap_distance = _near_pct(float(row["close"]), float(row["avwap20"])) if pd.notna(row.get("avwap20")) else None
    breakout_support = _recent_swing_high(df.iloc[: row_index], cfg.pullback_lookback)
    breakout_support_distance = _near_pct(float(row["close"]), breakout_support)
    if ma20_distance is not None and ma20_distance <= cfg.pullback_support_band_pct:
        score += 3
    if avwap_distance is not None and avwap_distance <= cfg.avwap_support_band_pct:
        score += 3
    if breakout_support_distance is not None and breakout_support_distance <= cfg.support_from_breakout_band_pct:
        score += 2

    if swing_low is not None and float(row["close"]) >= swing_low:
        score += 3
    prior_low = float(df.iloc[row_index - 1]["low"]) if row_index >= 1 else None
    if prior_low is not None and float(row["low"]) >= prior_low:
        score += 2

    volume_ratio = _volume_vs_avg_on_row(df, row_index, cfg.volume_ratio_window)
    if volume_ratio is not None and volume_ratio < cfg.pullback_volume_ratio_max:
        score += 2
    wide_black_break = bool(
        float(row["close"]) < float(row["open"])
        and volume_ratio is not None
        and volume_ratio > 1.5
        and swing_low is not None
        and float(row["close"]) < swing_low
    )
    if not wide_black_break:
        score += 2

    detail["pullback_depth_ratio"] = depth_ratio
    detail["ma20_distance_pct"] = ma20_distance
    detail["avwap_distance_pct"] = avwap_distance
    detail["breakout_support_distance_pct"] = breakout_support_distance
    detail["pullback_quality_score"] = score
    return min(score, 25.0), detail


def _trigger_score(df: pd.DataFrame, row_index: int, cfg: ScannerConfig) -> tuple[float, dict]:
    row = df.iloc[row_index]
    score = 0.0
    detail: dict[str, float | bool | None] = {}

    if float(row["close"]) > float(row["open"]):
        score += 2
    if row_index >= 1 and float(row["close"]) > float(df.iloc[row_index - 1]["high"]):
        score += 2
    close_in_range = 1 - (_upper_shadow_ratio(row) or 0)
    if close_in_range >= 0.7:
        score += 2

    avg5 = df["volume"].iloc[max(0, row_index - 5):row_index].mean() if row_index >= 1 else None
    avg10 = df["volume"].iloc[max(0, row_index - 10):row_index].mean() if row_index >= 1 else None
    if avg5 and float(row["volume"]) > avg5:
        score += 3
    if avg10 and float(row["volume"]) > avg10:
        score += 3

    rsi_value = float(row["rsi14"]) if pd.notna(row["rsi14"]) else None
    prev_rsi = float(df.iloc[row_index - 1]["rsi14"]) if row_index >= 1 and pd.notna(df.iloc[row_index - 1]["rsi14"]) else None
    if rsi_value is not None and prev_rsi is not None and rsi_value > prev_rsi and 45 <= rsi_value <= 65:
        score += 2
    macd_hist = float(row["macd_hist"]) if pd.notna(row.get("macd_hist")) else None
    prev_macd_hist = float(df.iloc[row_index - 1]["macd_hist"]) if row_index >= 1 and pd.notna(df.iloc[row_index - 1].get("macd_hist")) else None
    macd_line = float(row["macd_line"]) if pd.notna(row.get("macd_line")) else None
    prev_macd_line = float(df.iloc[row_index - 1]["macd_line"]) if row_index >= 1 and pd.notna(df.iloc[row_index - 1].get("macd_line")) else None
    if (
        macd_hist is not None
        and prev_macd_hist is not None
        and macd_line is not None
        and prev_macd_line is not None
        and (macd_hist > prev_macd_hist or macd_line > prev_macd_line)
    ):
        score += 2

    micro_high = _recent_swing_high(df.iloc[:row_index], cfg.micro_breakout_lookback)
    if micro_high is not None and float(row["close"]) > micro_high:
        score += 2
    rolling_highs = df["high"].iloc[max(0, row_index - cfg.micro_breakout_lookback):row_index]
    if len(rolling_highs) >= 2:
        prev_trendline = rolling_highs.iloc[-2]
        last_trendline = rolling_highs.iloc[-1]
        if float(row["close"]) > min(prev_trendline, last_trendline):
            score += 2

    detail["trigger_score"] = score
    detail["micro_high"] = micro_high
    return min(score, 20.0), detail


def _risk_reward_score(entry: float | None, stop: float | None, target1: float | None, cfg: ScannerConfig) -> tuple[float, dict]:
    score = 0.0
    detail: dict[str, float | bool | None] = {"rr_ratio": None}
    if entry is None or stop is None or target1 is None or stop >= entry or target1 <= entry:
        return score, detail
    risk = entry - stop
    reward = target1 - entry
    rr_ratio = reward / risk if risk > 0 else None
    detail["rr_ratio"] = rr_ratio
    if rr_ratio is None:
        return score, detail
    if rr_ratio >= 3.0:
        score += 15
    elif rr_ratio >= 2.0:
        score += 12
    elif rr_ratio >= 1.5:
        score += 8
    elif rr_ratio >= 1.2:
        score += 4
    return min(score, 15.0), detail


def _liquidity_score(avg_volume_20: float, avg_turnover_20: float) -> tuple[float, dict]:
    score = 0.0
    if avg_volume_20 >= 2_000_000:
        score += 4
    if avg_turnover_20 >= 500_000_000:
        score += 4
    if avg_turnover_20 >= 1_000_000_000:
        score += 2
    return min(score, 10.0), {"liquidity_score": score}


def _context_score(
    row: pd.Series,
    market_state: dict,
    relative_strength: float | None,
) -> tuple[float, dict]:
    score = 0.0
    if market_state["market_ma50"] is not None and market_state["market_ma50"] > 0:
        score += 2
    if market_state["market_regime"] == "Bull":
        score += 2
    theme_strength = 0.0
    if relative_strength is not None and relative_strength > 0.05:
        score += 3
    detail = {
        "context_score": min(score + theme_strength, 10.0),
        "relative_strength": relative_strength,
        "theme_strength_score": theme_strength,
    }
    return min(score + theme_strength, 10.0), detail


def evaluate_signal_state(df: pd.DataFrame, cfg: ScannerConfig, market_state: dict | None = None) -> dict:
    market_state = market_state or evaluate_market_regime(None, cfg)
    last_index = len(df) - 1
    if last_index < max(cfg.volume_ratio_window, cfg.breakout_box_max_days + 1):
        return {
            "regime": "Range",
            "market_state": market_state,
            "setup_type": "None",
            "setup_pass": False,
            "trigger_pass": False,
            "score": 0.0,
            "volume_vs_avg10": None,
            "signal_date": None,
            "confirmation_date": str(df.iloc[-1]["date"]) if len(df) else None,
            "signal_low": None,
            "prev_low": None,
            "high60": None,
            "close_to_high60": None,
            "atr_ratio": None,
            "swing_low": None,
            "trend_filter_pass": False,
            "failure_filter_pass": False,
            "low_position_pass": False,
            "volatility_pass": False,
            "trend_strength_pass": False,
            "sweep_pass": False,
            "absorption_pass": False,
            "entry": None,
            "stop": None,
            "target_2r": None,
            "trailing_stop": None,
            "hard_stop": None,
            "veto_market": market_state["market_regime"] == "Bear",
            "metadata": {},
        }

    last = df.iloc[last_index]
    prev = df.iloc[last_index - 1]
    atr_value = float(last["atr14"]) if pd.notna(last["atr14"]) else None
    trend_pass, regime = _trend_filter(df, last_index)
    common_exclusions = _common_exclusions(df, last_index, cfg)
    high10 = float(df["high"].iloc[max(0, last_index - cfg.pullback_lookback + 1):last_index + 1].max())
    close_to_high10 = _safe_ratio(high10 - float(last["close"]), high10)
    distance_to_ma20_pct = (
        abs(float(last["close"]) - float(last["ma20"])) / float(last["ma20"])
        if pd.notna(last["ma20"]) and float(last["ma20"]) != 0
        else None
    )
    volume_ratio = _volume_vs_avg_on_row(df, last_index, cfg.volume_ratio_window)
    prev_volume_ratio = _volume_vs_avg_on_row(df, last_index - 1, cfg.volume_ratio_window)
    upper_shadow_ratio = _upper_shadow_ratio(last)
    atr_ratio = _safe_ratio(float(last["atr14"]), float(last["close"])) if atr_value is not None else None
    swing_low = find_swing_low(df, cfg.swing_window)
    swing_low_price = swing_low.price if swing_low is not None else None
    box = _find_breakout_box(df, last_index, cfg)
    recent_high = _recent_swing_high(df.iloc[: last_index + 1], 60)
    market_return = market_state["market_return_5d"]
    symbol_return = _safe_ratio(float(last["close"]) - float(df.iloc[max(0, last_index - cfg.market_return_lookback)]["close"]), float(df.iloc[max(0, last_index - cfg.market_return_lookback)]["close"])) if last_index >= cfg.market_return_lookback else None
    relative_strength = None if symbol_return is None or market_return is None else symbol_return - market_return

    pullback_setup_pass = bool(
        trend_pass
        and close_to_high10 is not None
        and cfg.pullback_min_pct_from_high <= close_to_high10 <= cfg.pullback_max_pct_from_high
        and distance_to_ma20_pct is not None
        and distance_to_ma20_pct <= cfg.max_ma20_distance_pct
        and volume_ratio is not None
        and volume_ratio < cfg.pullback_volume_ratio_max
        and common_exclusions["exclusion_pass"]
    )
    pullback_signal_day = bool(
        trend_pass
        and prev_volume_ratio is not None
        and prev_volume_ratio < cfg.pullback_volume_ratio_max
        and prev["close"] > prev["open"]
        and pd.notna(prev["ma20"])
        and abs(float(prev["close"]) - float(prev["ma20"])) / float(prev["ma20"]) <= cfg.max_ma20_distance_pct
    )
    pullback_trigger_pass = bool(pullback_signal_day and float(last["high"]) > float(prev["high"]) and common_exclusions["exclusion_pass"])
    pullback_entry = None
    pullback_stop = None
    if pullback_trigger_pass and atr_value is not None and pd.notna(last["ma20"]):
        pullback_entry = max(float(prev["high"]), float(last["ma20"]) + 0.2 * atr_value)
        swing_price = swing_low.price if swing_low is not None else float(last["low"])
        pullback_stop = min(float(swing_price), float(last["ma20"]) - 1.0 * atr_value)

    breakout_setup_pass = bool(
        trend_pass
        and box["box_days"] is not None
        and common_exclusions["exclusion_pass"]
    )
    breakout_trigger_pass = bool(
        breakout_setup_pass
        and box["box_top"] is not None
        and float(last["close"]) > float(box["box_top"])
        and volume_ratio is not None
        and volume_ratio > cfg.breakout_volume_ratio_min
        and upper_shadow_ratio is not None
        and upper_shadow_ratio <= cfg.upper_shadow_max_ratio
    )
    breakout_entry = None
    breakout_stop = None
    if breakout_trigger_pass and atr_value is not None and box["box_top"] is not None and box["box_bottom"] is not None:
        breakout_entry = float(box["box_top"]) + _price_tick(float(last["close"]))
        raw_stop = min(float(last["low"]), float(box["box_bottom"]))
        breakout_stop = min(raw_stop, breakout_entry - atr_value)

    setup_type = "None"
    setup_pass = False
    trigger_pass = False
    entry = None
    stop = None
    signal_date = None
    signal_low = None
    score = 0.0

    if breakout_setup_pass:
        setup_type = "Breakout"
        setup_pass = True
        trigger_pass = breakout_trigger_pass
        entry = breakout_entry
        stop = breakout_stop
        signal_date = str(last["date"])
        signal_low = float(last["low"])
        score = 2.0
        score += 1.0 if breakout_trigger_pass else 0.0
        score += 0.5 if volume_ratio is not None and volume_ratio > 2.0 else 0.0
        score += 0.5 if market_state["market_regime"] == "Bull" else 0.0
    elif pullback_setup_pass or pullback_trigger_pass:
        setup_type = "Pullback"
        setup_pass = pullback_setup_pass or pullback_signal_day
        trigger_pass = pullback_trigger_pass
        entry = pullback_entry
        stop = pullback_stop
        signal_date = str(prev["date"])
        signal_low = float(prev["low"])
        score = 2.0
        score += 1.0 if pullback_trigger_pass else 0.0
        score += 0.5 if distance_to_ma20_pct is not None and distance_to_ma20_pct <= cfg.max_ma20_distance_pct / 2 else 0.0
        score += 0.5 if market_state["market_regime"] == "Bull" else 0.0

    target_2r = None
    trailing_stop = None
    hard_stop = None
    if entry is not None and stop is not None and stop < entry and atr_value is not None:
        risk = entry - stop
        target_2r = entry + cfg.profit_target_r_multiple * risk
        ma10_value = float(last["ma10"]) if pd.notna(last["ma10"]) else None
        atr_trail = float(last["close"]) - cfg.trailing_stop_atr_k * atr_value
        trailing_stop = max([value for value in [ma10_value, atr_trail] if value is not None], default=None)
        hard_stop = entry * (1 - cfg.hard_stop_pct)

    trend_score, trend_detail = _trend_score(df, last_index, swing_low_price, cfg)
    pullback_quality_score, pullback_detail = _pullback_quality_score(df, last_index, swing_low_price, recent_high, cfg)
    trigger_score, trigger_detail = _trigger_score(df, last_index, cfg)
    risk_reward_score, risk_detail = _risk_reward_score(entry, stop, target_2r if target_2r is not None else recent_high, cfg)
    liquidity_score, liquidity_detail = _liquidity_score(float(last["avg_volume_20"]), float(last["avg_turnover_20"]))
    context_score, context_detail = _context_score(last, market_state, relative_strength)
    total_score = trend_score + pullback_quality_score + trigger_score + risk_reward_score + liquidity_score + context_score
    if entry is not None and stop is not None and last["avg_turnover_20"] < cfg.account_size * cfg.rr_small_size_penalty_threshold:
        risk_reward_score = max(0.0, risk_reward_score - 2.0)
        total_score -= 2.0
    if entry is not None and atr_value is not None and pd.notna(last["ma20"]) and (entry - float(last["ma20"])) > cfg.entry_support_chase_atr * atr_value:
        risk_reward_score = max(0.0, risk_reward_score - 2.0)
        total_score -= 2.0

    return {
        "regime": regime,
        "market_state": market_state,
        "setup_type": setup_type,
        "setup_pass": setup_pass,
        "trigger_pass": trigger_pass,
        "score": total_score,
        "trend_score": trend_score,
        "pullback_quality_score": pullback_quality_score,
        "trigger_score": trigger_score,
        "risk_reward_score": risk_reward_score,
        "liquidity_score": liquidity_score,
        "context_score": context_score,
        "volume_vs_avg10": volume_ratio,
        "signal_date": signal_date,
        "confirmation_date": str(last["date"]),
        "signal_low": signal_low,
        "prev_low": swing_low.price if swing_low is not None else None,
        "high60": high10,
        "close_to_high60": _safe_ratio(float(last["close"]), high10) if high10 else None,
        "atr_ratio": atr_ratio,
        "swing_low": swing_low,
        "trend_filter_pass": trend_pass,
        "failure_filter_pass": trigger_pass,
        "low_position_pass": pullback_setup_pass,
        "volatility_pass": atr_ratio is not None,
        "trend_strength_pass": trend_pass,
        "sweep_pass": pullback_setup_pass,
        "absorption_pass": breakout_setup_pass,
        "entry": entry,
        "stop": stop,
        "target_2r": target_2r,
        "trailing_stop": trailing_stop,
        "hard_stop": hard_stop,
        "veto_market": market_state["market_regime"] == "Bear",
        "metadata": {
            "earnings_blocked": common_exclusions["earnings_blocked"],
            "theme_exposure_blocked": common_exclusions["theme_exposure_blocked"],
            "gap_atr": common_exclusions["gap_atr"],
            "upper_shadow_ratio": upper_shadow_ratio,
            "pullback_close_to_high10": close_to_high10,
            "breakout_box_days": box["box_days"],
            "breakout_box_top": box["box_top"],
            "breakout_box_bottom": box["box_bottom"],
            "pre_breakout_volume_ratio": box["pre_breakout_volume_ratio"],
            **trend_detail,
            **pullback_detail,
            **trigger_detail,
            **risk_detail,
            **liquidity_detail,
            **context_detail,
        },
    }
