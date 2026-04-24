from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"date", "open", "high", "low", "close", "volume"}


def validate_ohlcv_columns(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    validate_ohlcv_columns(df)
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    validate_ohlcv_columns(df)
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    high_low = high - low
    high_close = (high - close.shift(1)).abs()
    low_close = (low - close.shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr_wilder = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    plus_di = 100 * plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_wilder.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_wilder.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_line = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return adx_line, plus_di, minus_di


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def anchored_vwap(df: pd.DataFrame, anchor_index: int) -> pd.Series:
    anchor_index = max(0, min(anchor_index, len(df) - 1))
    anchored = df.iloc[anchor_index:].copy()
    typical_price = (anchored["high"] + anchored["low"] + anchored["close"]) / 3
    pv = typical_price * anchored["volume"]
    cum_pv = pv.cumsum()
    cum_vol = anchored["volume"].cumsum().replace(0, np.nan)
    avwap = cum_pv / cum_vol
    result = pd.Series(index=df.index, dtype=float)
    result.loc[anchored.index] = avwap
    return result


def slope_pct(series: pd.Series, lookback: int = 5) -> pd.Series:
    shifted = series.shift(lookback)
    return (series - shifted) / shifted.replace(0, np.nan)


def add_indicators(
    df: pd.DataFrame,
    ma_fast: int = 10,
    ma_short: int = 20,
    ma_mid: int = 50,
    ma_long: int = 200,
    atr_period: int = 14,
) -> pd.DataFrame:
    out = df.copy()
    out["ma10"] = sma(out["close"], ma_fast)
    out["ma20"] = sma(out["close"], ma_short)
    out["ma50"] = sma(out["close"], 50)
    out["ema50"] = ema(out["close"], 50)
    out["ma60"] = sma(out["close"], ma_mid)
    out["ma200"] = sma(out["close"], ma_long)
    out["atr14"] = atr(out, atr_period)
    adx_line, plus_di, minus_di = adx(out, 14)
    out["adx14"] = adx_line
    out["plus_di14"] = plus_di
    out["minus_di14"] = minus_di
    out["rsi14"] = rsi(out["close"], 14)
    out["avwap20"] = anchored_vwap(out, max(0, len(out) - ma_short))
    macd_line, signal_line, histogram = macd(out["close"])
    out["macd_line"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = histogram
    return out
