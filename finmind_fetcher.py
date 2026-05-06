from __future__ import annotations

import logging
import os
import time
import warnings
from datetime import date
from typing import Iterator

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


logger = logging.getLogger(__name__)

_BASE_URL = "https://api.finmindtrade.com/api/v4/data"

# FinMind data_id mapping for known market indices
_INDEX_DATA_ID_MAP: dict[str, str] = {
    "TAIEX": "Y9999",
    "^TWII": "Y9999",
}

OHLCV_COLUMNS = ["date", "open", "high", "low", "close", "volume", "turnover", "symbol"]


def _make_session() -> requests.Session:
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist={429, 500, 502, 503, 504},
        allowed_methods={"GET"},
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _empty_ohlcv() -> pd.DataFrame:
    return pd.DataFrame(columns=OHLCV_COLUMNS)


def _normalize_finmind_ohlcv(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Map FinMind TaiwanStockPrice response columns to canonical OHLCV schema."""
    if df.empty:
        return _empty_ohlcv()

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["open"] = pd.to_numeric(df.get("open"), errors="coerce")
    out["high"] = pd.to_numeric(df.get("max"), errors="coerce")
    out["low"] = pd.to_numeric(df.get("min"), errors="coerce")
    out["close"] = pd.to_numeric(df.get("close"), errors="coerce")
    out["volume"] = pd.to_numeric(df.get("Trading_Volume"), errors="coerce")
    out["turnover"] = pd.to_numeric(df.get("Trading_money"), errors="coerce")
    out["symbol"] = symbol

    out = out.dropna(subset=["date", "close"]).reset_index(drop=True)
    return out[OHLCV_COLUMNS]


class FinMindFetcher:
    """Fetch historical OHLCV from FinMind API (https://finmindtrade.com).

    Token is read from FINMIND_API_TOKEN env var if not passed explicitly.
    Free tier works without a token but rate-limits to ~600 requests/hour.

    Derived columns (ma*, atr14, rsi14, etc.) are NOT computed here — the
    local_history_pipeline is responsible for those.
    """

    def __init__(self, api_token: str | None = None) -> None:
        self.api_token = api_token or os.environ.get("FINMIND_API_TOKEN", "")
        self._session = _make_session()

    def _get(self, params: dict) -> dict:
        call_params = dict(params)
        if self.api_token:
            call_params["token"] = self.api_token
        try:
            resp = self._session.get(_BASE_URL, params=call_params, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") != 200:
                msg = payload.get("msg", "unknown error")
                warnings.warn(
                    f"FinMind API error ({params.get('dataset')} {params.get('data_id')}): {msg}",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return {}
            return payload
        except Exception as exc:
            warnings.warn(
                f"FinMind request failed ({params.get('dataset')} {params.get('data_id')}): {exc}",
                RuntimeWarning,
                stacklevel=3,
            )
            return {}

    def fetch_symbol_history(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV for a single symbol.

        Returns empty DataFrame (with correct columns) on any failure — never raises.
        Columns returned: date, open, high, low, close, volume, turnover, symbol.
        Derived columns (ma*, atr14, rsi14) are absent; the pipeline adds them.
        """
        params = {
            "dataset": "TaiwanStockPrice",
            "data_id": symbol,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        }
        payload = self._get(params)
        data = payload.get("data", [])
        if not data:
            return _empty_ohlcv()
        return _normalize_finmind_ohlcv(pd.DataFrame(data), symbol)

    def fetch_index_history(
        self,
        index: str = "TAIEX",
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        """Fetch daily OHLCV for a market index.

        FinMind maps TAIEX / ^TWII to data_id "Y9999" within TaiwanStockPrice.
        Verify the mapping at https://finmindtrade.com/analysis if data seems off.
        Returns empty DataFrame (with correct columns) on any failure — never raises.
        """
        data_id = _INDEX_DATA_ID_MAP.get(index, index)
        if start_date is None:
            start_date = date(2019, 1, 1)
        if end_date is None:
            end_date = date.today()
        params = {
            "dataset": "TaiwanStockPrice",
            "data_id": data_id,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        }
        payload = self._get(params)
        data = payload.get("data", [])
        if not data:
            return _empty_ohlcv()
        return _normalize_finmind_ohlcv(pd.DataFrame(data), index)

    def bulk_fetch(
        self,
        symbols: list[str],
        start_date: date,
        end_date: date,
        sleep_seconds: float = 0.5,
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV for multiple symbols sequentially.

        Sleeps sleep_seconds between requests (free tier: ~600 req/hour).
        Returns dict mapping symbol → DataFrame; failed symbols map to empty DataFrame.
        """
        results: dict[str, pd.DataFrame] = {}

        iterator: Iterator[str]
        try:
            from tqdm import tqdm  # type: ignore[import]
            iterator = tqdm(symbols, desc="FinMind bulk fetch", unit="sym")
        except ImportError:
            iterator = iter(symbols)

        for symbol in iterator:
            results[symbol] = self.fetch_symbol_history(symbol, start_date, end_date)
            time.sleep(sleep_seconds)

        return results
