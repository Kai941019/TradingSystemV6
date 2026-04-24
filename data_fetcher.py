from __future__ import annotations

import json
import re
import ssl
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener, urlopen

import pandas as pd


UNIFIED_COLUMNS = [
    "date",
    "symbol",
    "name",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "turnover",
    "trades",
    "market",
]

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "X-Requested-With": "XMLHttpRequest",
}


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _open_with_ssl_fallback(req: Request, timeout: int):
    try:
        return urlopen(req, timeout=timeout)
    except URLError as exc:
        ssl_error = getattr(exc, "reason", None)
        if not isinstance(ssl_error, ssl.SSLCertVerificationError):
            raise

    insecure_context = ssl._create_unverified_context()
    opener = build_opener(HTTPSHandler(context=insecure_context), _NoRedirectHandler)
    last_error: HTTPError | None = None
    for attempt in range(4):
        try:
            return opener.open(req, timeout=timeout)
        except HTTPError as exc:
            if exc.code not in {307, 308}:
                raise
            last_error = exc
            time.sleep(0.5 * (attempt + 1))
    raise last_error  # type: ignore[misc]


def is_tw_stock_symbol(symbol: str) -> bool:
    normalized = str(symbol).strip()
    return normalized.isdigit() and len(normalized) == 4 and not normalized.startswith("0")


def is_tw_etf_symbol(symbol: str) -> bool:
    normalized = str(symbol).strip()
    return normalized.isdigit() and (
        (len(normalized) == 4 and normalized.startswith("00")) or
        (len(normalized) == 6 and normalized.startswith("00"))
    )


def is_tw_stock_or_etf_symbol(symbol: str) -> bool:
    return is_tw_stock_symbol(symbol) or is_tw_etf_symbol(symbol)


def _format_trade_date(value: date | datetime | str) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    parsed = pd.to_datetime(value)
    if pd.isna(parsed):
        raise ValueError(f"Invalid trade_date: {value}")
    return parsed.strftime("%Y-%m-%d")


def _to_roc_date(value: str) -> str:
    dt = pd.to_datetime(value)
    if pd.isna(dt):
        raise ValueError(f"Invalid trade_date: {value}")
    roc_year = dt.year - 1911
    return f"{roc_year}/{dt.month:02d}/{dt.day:02d}"


def _clean_numeric(series: pd.Series | None, index: pd.Index | None = None) -> pd.Series:
    if series is None:
        return pd.Series(index=index, dtype=float)
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(" ", "", regex=False)
        .replace({"--": None, "---": None, "----": None, "": None, "nan": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _normalize_column_name(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]", "", str(value)).lower()


def _normalize_tpex_dates(series: pd.Series, fallback: str) -> pd.Series:
    raw = series.astype(str).str.strip()
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    roc_mask = raw.str.match(r"^\d{2,3}/\d{1,2}/\d{1,2}$", na=False)
    if roc_mask.any():
        parts = raw[roc_mask].str.split("/", expand=True).astype(int)
        parsed.loc[roc_mask] = pd.to_datetime(
            {
                "year": parts[0] + 1911,
                "month": parts[1],
                "day": parts[2],
            },
            errors="coerce",
        )

    normal_mask = ~roc_mask
    if normal_mask.any():
        parsed.loc[normal_mask] = pd.to_datetime(
            raw[normal_mask].str.replace("/", "-", regex=False),
            errors="coerce",
        )

    return parsed.dt.strftime("%Y-%m-%d").fillna(fallback)


def _pick_column(df: pd.DataFrame, candidates: list[str], required: bool = True) -> pd.Series | None:
    normalized_candidates = [_normalize_column_name(col) for col in candidates]

    for col in candidates:
        if col in df.columns:
            return df[col]

    normalized_map = {_normalize_column_name(col): col for col in df.columns}
    for candidate in normalized_candidates:
        if candidate in normalized_map:
            return df[normalized_map[candidate]]

    for candidate in normalized_candidates:
        for normalized, original in normalized_map.items():
            if candidate and candidate in normalized:
                return df[original]

    if required:
        raise ValueError(f"Missing required column. Tried: {candidates}")
    return None


def _normalize_name_column(name_col: pd.Series | None, symbols: pd.Series) -> pd.Series:
    if name_col is None:
        return symbols
    names = name_col.fillna("").astype(str).str.strip().replace({"None": ""})
    names.loc[names == ""] = symbols.loc[names == ""]
    return names


def _resolve_turnover(df: pd.DataFrame, close: pd.Series, volume: pd.Series) -> pd.Series:
    turnover = _clean_numeric(
        _pick_column(
            df,
            [
                "成交金額",
                "成交值",
                "成交金額元",
                "成交值元",
                "turnover",
                "Turnover",
                "TransactionAmount",
                "TradeValue",
            ],
            required=False,
        ),
        index=df.index,
    )
    if turnover.notna().any():
        return turnover
    return close * volume


@dataclass(slots=True)
class BaseFetcher(ABC):
    url: str
    market: str
    timeout: int = 20
    verify_ssl: bool = True

    def build_url(self, trade_date: str) -> str:
        return self.url

    def _open_json(self, req: Request) -> list | dict:
        if self.verify_ssl:
            with _open_with_ssl_fallback(req, self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        with urlopen(req, timeout=self.timeout, context=ssl._create_unverified_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_raw(self, trade_date: date | datetime | str) -> pd.DataFrame:
        normalized_date = _format_trade_date(trade_date)
        req = Request(
            self.build_url(normalized_date),
            headers=REQUEST_HEADERS,
        )
        payload = self._open_json(req)

        if isinstance(payload, list):
            return pd.DataFrame(payload)
        if isinstance(payload, dict):
            if isinstance(payload.get("data"), list):
                return pd.DataFrame(payload["data"])
            if isinstance(payload.get("aaData"), list):
                return pd.DataFrame(payload["aaData"])
        raise ValueError(f"Unsupported payload shape from {self.url}")

    @abstractmethod
    def normalize(self, df: pd.DataFrame, trade_date: date | datetime | str) -> pd.DataFrame:
        raise NotImplementedError

    def fetch(self, trade_date: date | datetime | str) -> pd.DataFrame:
        normalized_date = _format_trade_date(trade_date)
        raw = self.fetch_raw(normalized_date)
        return self.normalize(raw, normalized_date)


@dataclass(slots=True)
class TWSEFetcher(BaseFetcher):
    url: str = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    market: str = "TWSE"

    def normalize(self, df: pd.DataFrame, trade_date: date | datetime | str) -> pd.DataFrame:
        normalized_date = _format_trade_date(trade_date)
        symbols = _pick_column(df, ["證券代號", "Code", "code"]).astype(str).str.strip()
        names = _normalize_name_column(_pick_column(df, ["證券名稱", "Name", "name"], required=False), symbols)
        close = _clean_numeric(_pick_column(df, ["收盤價", "收盤", "close", "Close", "ClosingPrice"]))
        volume = _clean_numeric(_pick_column(df, ["成交股數", "成交量", "volume", "Volume", "TradingShares"]))

        out = pd.DataFrame(
            {
                "date": normalized_date,
                "symbol": symbols,
                "name": names,
                "open": _clean_numeric(_pick_column(df, ["開盤價", "開盤", "open", "Open", "OpeningPrice"])),
                "high": _clean_numeric(_pick_column(df, ["最高價", "最高", "high", "High", "HighestPrice"])),
                "low": _clean_numeric(_pick_column(df, ["最低價", "最低", "low", "Low", "LowestPrice"])),
                "close": close,
                "volume": volume,
                "turnover": _resolve_turnover(df, close, volume),
                "trades": _clean_numeric(
                    _pick_column(df, ["成交筆數", "成交次數", "trades", "Trades", "TransactionCount"], required=False),
                    index=df.index,
                ),
                "market": self.market,
            }
        )
        return out[UNIFIED_COLUMNS].dropna(subset=["symbol", "close"]).reset_index(drop=True)


@dataclass(slots=True)
class TPEXFetcher(BaseFetcher):
    url: str = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
    market: str = "TPEX"
    language: str = "zh-tw"
    sort: str = "0,asc,0"

    def build_url(self, trade_date: str) -> str:
        query = urlencode(
            {
                "l": self.language,
                "d": _to_roc_date(trade_date),
                "s": self.sort,
            }
        )
        return f"{self.url}?{query}"

    def normalize(self, df: pd.DataFrame, trade_date: date | datetime | str) -> pd.DataFrame:
        normalized_date = _format_trade_date(trade_date)

        date_col = _pick_column(df, ["資料日期", "日期", "Date"], required=False)
        fill_date = _normalize_tpex_dates(date_col, normalized_date) if date_col is not None else normalized_date

        symbols = _pick_column(df, ["股票代號", "證券代號", "代號", "SecuritiesCompanyCode"]).astype(str).str.strip()
        names = _normalize_name_column(
            _pick_column(df, ["名稱", "股票名稱", "證券名稱", "CompanyName"], required=False),
            symbols,
        )
        close = _clean_numeric(_pick_column(df, ["收盤", "收盤價", "Close", "ClosingPrice"]))
        volume = _clean_numeric(_pick_column(df, ["成交股數", "成交量", "Volume", "TradingShares"]))

        out = pd.DataFrame(
            {
                "date": fill_date,
                "symbol": symbols,
                "name": names,
                "open": _clean_numeric(_pick_column(df, ["開盤", "開盤價", "Open", "OpeningPrice"])),
                "high": _clean_numeric(_pick_column(df, ["最高", "最高價", "High", "HighestPrice"])),
                "low": _clean_numeric(_pick_column(df, ["最低", "最低價", "Low", "LowestPrice"])),
                "close": close,
                "volume": volume,
                "turnover": _resolve_turnover(df, close, volume),
                "trades": _clean_numeric(
                    _pick_column(df, ["成交筆數", "成交次數", "Transactions", "TransactionCount"], required=False),
                    index=df.index,
                ),
                "market": self.market,
            }
        )
        return out[UNIFIED_COLUMNS].dropna(subset=["symbol", "close"]).reset_index(drop=True)


def fetch_tw_market_snapshot(trade_date: date | datetime | str, only_stocks_and_etfs: bool = True) -> pd.DataFrame:
    twse = TWSEFetcher().fetch(trade_date)
    tpex = TPEXFetcher().fetch(trade_date)
    combined = pd.concat([twse, tpex], ignore_index=True)
    if only_stocks_and_etfs:
        combined = combined[combined["symbol"].map(is_tw_stock_or_etf_symbol)]
    return combined.sort_values(["market", "symbol"]).reset_index(drop=True)


def _open_historical_json(url: str) -> dict:
    req = Request(
        url,
        headers=REQUEST_HEADERS,
    )
    with _open_with_ssl_fallback(req, 20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_twse_historical_daily_quotes(trade_date: date | datetime | str) -> pd.DataFrame:
    normalized_date = _format_trade_date(trade_date)
    url = (
        "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?"
        + urlencode(
            {
                "response": "json",
                "date": pd.Timestamp(normalized_date).strftime("%Y%m%d"),
                "type": "ALLBUT0999",
                "_": int(datetime.now().timestamp() * 1000),
            }
        )
    )
    payload = _open_historical_json(url)
    tables = payload.get("tables", [])
    target = None
    for table in tables:
        fields = table.get("fields", [])
        if "證券代號" in fields and "收盤價" in fields:
            target = table
            break
    if target is None:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    df = pd.DataFrame(target.get("data", []), columns=target.get("fields", []))
    if df.empty:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    symbols = df["證券代號"].astype(str).str.strip()
    names = df["證券名稱"].astype(str).str.strip()
    close = _clean_numeric(df["收盤價"])
    volume = _clean_numeric(df["成交股數"])
    out = pd.DataFrame(
        {
            "date": normalized_date,
            "symbol": symbols,
            "name": names,
            "open": _clean_numeric(df["開盤價"]),
            "high": _clean_numeric(df["最高價"]),
            "low": _clean_numeric(df["最低價"]),
            "close": close,
            "volume": volume,
            "turnover": _clean_numeric(df["成交金額"]),
            "trades": _clean_numeric(df["成交筆數"]),
            "market": "TWSE",
        }
    )
    return out[UNIFIED_COLUMNS].dropna(subset=["symbol", "close"]).reset_index(drop=True)


def _fetch_tpex_historical_daily_quotes(trade_date: date | datetime | str) -> pd.DataFrame:
    normalized_date = _format_trade_date(trade_date)
    url = (
        "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?"
        + urlencode({"date": pd.Timestamp(normalized_date).strftime("%Y/%m/%d"), "id": "", "response": "json"})
    )
    payload = _open_historical_json(url)
    tables = payload.get("tables", [])
    if not tables:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)
    table = tables[0]
    df = pd.DataFrame(table.get("data", []), columns=table.get("fields", []))
    if df.empty:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    symbols = df["代號"].astype(str).str.strip()
    names = df["名稱"].astype(str).str.strip()
    close = _clean_numeric(df["收盤"])
    volume = _clean_numeric(df["成交股數"])
    out = pd.DataFrame(
        {
            "date": normalized_date,
            "symbol": symbols,
            "name": names,
            "open": _clean_numeric(df["開盤"]),
            "high": _clean_numeric(df["最高"]),
            "low": _clean_numeric(df["最低"]),
            "close": close,
            "volume": volume,
            "turnover": _clean_numeric(df["成交金額(元)"]),
            "trades": _clean_numeric(df["成交筆數"]),
            "market": "TPEX",
        }
    )
    return out[UNIFIED_COLUMNS].dropna(subset=["symbol", "close"]).reset_index(drop=True)


def fetch_tw_market_snapshot_historical(trade_date: date | datetime | str, only_stocks_and_etfs: bool = True) -> pd.DataFrame:
    twse = _fetch_twse_historical_daily_quotes(trade_date)
    tpex = _fetch_tpex_historical_daily_quotes(trade_date)
    combined = pd.concat([twse, tpex], ignore_index=True)
    if only_stocks_and_etfs:
        combined = combined[combined["symbol"].map(is_tw_stock_or_etf_symbol)]
    return combined.sort_values(["market", "symbol"]).reset_index(drop=True)
