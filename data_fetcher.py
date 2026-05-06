from __future__ import annotations

import argparse
import json
import re
import ssl
import time
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import HTTPSHandler, Request, build_opener, urlopen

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

RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
NUMERIC_NULL_VALUES = {
    "",
    "-",
    "--",
    "---",
    "----",
    "nan",
    "NaN",
    "N/A",
    "n/a",
    "None",
    "none",
    "null",
    "NULL",
    "除權息",
    "暫停交易",
}


def _headers_with_referer(referer: str | None = None) -> dict[str, str]:
    headers = dict(REQUEST_HEADERS)
    if referer:
        headers["Referer"] = referer
    return headers


def _clone_request_for_redirect(req: Request, location: str) -> Request:
    redirected_url = urljoin(req.full_url, location)
    return Request(redirected_url, headers=dict(req.header_items()), method=req.get_method())


def _open_following_temporary_redirects(req: Request, timeout: int, opener=None, max_redirects: int = 5):
    current_req = req
    for _ in range(max_redirects + 1):
        try:
            if opener is None:
                return urlopen(current_req, timeout=timeout)
            return opener.open(current_req, timeout=timeout)
        except HTTPError as exc:
            if exc.code not in {301, 302, 303, 307, 308}:
                raise
            location = exc.headers.get("Location")
            if not location:
                raise
            current_req = _clone_request_for_redirect(current_req, location)
    raise HTTPError(req.full_url, 508, "Too many redirects", hdrs=None, fp=None)


def _open_once_with_ssl_fallback(req: Request, timeout: int):
    try:
        return _open_following_temporary_redirects(req, timeout)
    except URLError as exc:
        ssl_error = getattr(exc, "reason", None)
        if not isinstance(ssl_error, ssl.SSLCertVerificationError):
            raise

    insecure_context = ssl._create_unverified_context()
    opener = build_opener(HTTPSHandler(context=insecure_context))
    return _open_following_temporary_redirects(req, timeout, opener=opener)


def _open_with_ssl_fallback(req: Request, timeout: int):
    last_error: HTTPError | None = None
    for attempt in range(3):
        try:
            return _open_once_with_ssl_fallback(req, timeout)
        except HTTPError as exc:
            if exc.code not in RETRY_STATUS_CODES or attempt == 2:
                raise
            last_error = exc
            time.sleep(0.75 * (2**attempt))
    raise last_error  # type: ignore[misc]


def _read_json_response(req: Request, timeout: int = 20) -> list | dict:
    with _open_with_ssl_fallback(req, timeout) as resp:
        return json.loads(resp.read().decode("utf-8-sig"))


def is_tw_stock_symbol(symbol: str) -> bool:
    normalized = str(symbol).strip()
    return normalized.isdigit() and len(normalized) == 4 and not normalized.startswith("0")


def is_tw_etf_symbol(symbol: str) -> bool:
    normalized = str(symbol).strip()
    return normalized.isdigit() and (
        (len(normalized) == 4 and normalized.startswith("00"))
        or (len(normalized) == 6 and normalized.startswith("00"))
    )


def is_tw_stock_or_etf_symbol(symbol: str) -> bool:
    return is_tw_stock_symbol(symbol) or is_tw_etf_symbol(symbol)


def _format_trade_date(value: date | datetime | str) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Invalid trade_date: {value}")
    return parsed.strftime("%Y-%m-%d")


def _to_roc_date(value: date | datetime | str) -> str:
    dt = pd.Timestamp(_format_trade_date(value))
    roc_year = dt.year - 1911
    return f"{roc_year}/{dt.month:02d}/{dt.day:02d}"


def is_probably_non_trading_day(value: date | datetime | str) -> bool:
    return pd.Timestamp(_format_trade_date(value)).weekday() >= 5


def _clean_numeric(series: pd.Series | None, index: pd.Index | None = None) -> pd.Series:
    if series is None:
        return pd.Series(index=index, dtype=float)
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace("\u3000", "", regex=False)
    cleaned = cleaned.str.replace("\xa0", "", regex=False)
    cleaned = cleaned.str.replace(r"\s+", "", regex=True)
    cleaned = cleaned.replace({value: None for value in NUMERIC_NULL_VALUES})
    return pd.to_numeric(cleaned, errors="coerce")


def _normalize_column_name(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]", "", str(value)).lower()


def _column_matches(field: str, candidates: list[str]) -> bool:
    normalized = _normalize_column_name(field)
    return any(_normalize_column_name(candidate) in normalized for candidate in candidates)


def _pick_column(df: pd.DataFrame, candidates: list[str], required: bool = True) -> pd.Series | None:
    for col in candidates:
        if col in df.columns:
            return df[col]

    for col in df.columns:
        if _column_matches(str(col), candidates):
            return df[col]

    if required:
        raise ValueError(f"Missing required column. Tried: {candidates}. Available: {list(df.columns)}")
    return None


def _normalize_name_column(name_col: pd.Series | None, symbols: pd.Series) -> pd.Series:
    if name_col is None:
        return symbols
    names = name_col.fillna("").astype(str).str.strip().replace({"None": ""})
    names.loc[names == ""] = symbols.loc[names == ""]
    return names


def _normalize_tpex_dates(series: pd.Series, fallback: str) -> pd.Series:
    raw = series.astype(str).str.strip()
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    roc_mask = raw.str.match(r"^\d{2,3}/\d{1,2}/\d{1,2}$", na=False)
    if roc_mask.any():
        parts = raw[roc_mask].str.split("/", expand=True).astype(int)
        parsed.loc[roc_mask] = pd.to_datetime(
            {"year": parts[0] + 1911, "month": parts[1], "day": parts[2]},
            errors="coerce",
        )

    normal_mask = ~roc_mask
    if normal_mask.any():
        parsed.loc[normal_mask] = pd.to_datetime(raw[normal_mask].str.replace("/", "-", regex=False), errors="coerce")

    return parsed.dt.strftime("%Y-%m-%d").fillna(fallback)


def _resolve_turnover(df: pd.DataFrame, close: pd.Series, volume: pd.Series) -> pd.Series:
    turnover = _clean_numeric(
        _pick_column(
            df,
            ["成交金額", "成交值", "成交金額(元)", "成交值(元)", "turnover", "TransactionAmount", "TradeValue"],
            required=False,
        ),
        index=df.index,
    )
    if turnover.notna().any():
        return turnover
    return close * volume


def debug_payload_summary(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        return {"payload_type": type(payload).__name__}
    tables = payload.get("tables")
    table_summaries = []
    if isinstance(tables, list):
        for index, table in enumerate(tables):
            if not isinstance(table, dict):
                table_summaries.append({"index": index, "type": type(table).__name__})
                continue
            fields = table.get("fields", [])
            data = table.get("data", [])
            table_summaries.append(
                {
                    "index": index,
                    "title": table.get("title"),
                    "fields": fields,
                    "row_count": len(data) if isinstance(data, list) else None,
                }
            )
    return {
        "stat": payload.get("stat"),
        "date": payload.get("date"),
        "title": payload.get("title"),
        "tables_count": len(tables) if isinstance(tables, list) else 0,
        "tables": table_summaries,
    }


def _find_table(payload: dict, symbol_candidates: list[str], close_candidates: list[str], market: str, trade_date: str) -> dict:
    tables = payload.get("tables", [])
    for table in tables if isinstance(tables, list) else []:
        if not isinstance(table, dict):
            continue
        fields = [str(field) for field in table.get("fields", [])]
        has_symbol = any(_column_matches(field, symbol_candidates) for field in fields)
        has_close = any(_column_matches(field, close_candidates) for field in fields)
        if has_symbol and has_close:
            return table
    summary = debug_payload_summary(payload)
    raise ValueError(f"{market} historical daily quotes table not found for {trade_date}: {summary}")


def _normalize_quotes_table(df: pd.DataFrame, normalized_date: str, market: str) -> pd.DataFrame:
    symbols = _pick_column(df, ["證券代號", "股票代號", "代號", "Code", "SecuritiesCompanyCode"]).astype(str).str.strip()
    names = _normalize_name_column(
        _pick_column(df, ["證券名稱", "股票名稱", "名稱", "Name", "CompanyName"], required=False),
        symbols,
    )
    close = _clean_numeric(_pick_column(df, ["收盤價", "收盤", "Close", "ClosingPrice"]))
    volume = _clean_numeric(_pick_column(df, ["成交股數", "成交股數(股)", "成交量", "Volume", "TradingShares"]))

    date_col = _pick_column(df, ["資料日期", "日期", "Date"], required=False)
    dates = _normalize_tpex_dates(date_col, normalized_date) if date_col is not None else normalized_date

    out = pd.DataFrame(
        {
            "date": dates,
            "symbol": symbols,
            "name": names,
            "open": _clean_numeric(_pick_column(df, ["開盤價", "開盤", "Open", "OpeningPrice"], required=False), index=df.index),
            "high": _clean_numeric(_pick_column(df, ["最高價", "最高", "High", "HighestPrice"], required=False), index=df.index),
            "low": _clean_numeric(_pick_column(df, ["最低價", "最低", "Low", "LowestPrice"], required=False), index=df.index),
            "close": close,
            "volume": volume,
            "turnover": _resolve_turnover(df, close, volume),
            "trades": _clean_numeric(_pick_column(df, ["成交筆數", "成交筆數(筆)", "Transactions", "TransactionCount"], required=False), index=df.index),
            "market": market,
        }
    )
    out["symbol"] = out["symbol"].astype(str).str.strip()
    out = out[out["symbol"] != ""]
    return out[UNIFIED_COLUMNS].dropna(subset=["close"]).reset_index(drop=True)


def _validate_market_date(df: pd.DataFrame, expected_date: str, market: str, strict_date: bool = True) -> None:
    if df.empty:
        hint = " This date is probably a non-trading day." if is_probably_non_trading_day(expected_date) else ""
        message = f"{market} returned no rows for {expected_date}.{hint} It may be a holiday or data may not be published yet."
        if strict_date:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return

    dates = set(pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d").dropna())
    if dates != {expected_date}:
        message = f"{market} returned date(s) {sorted(dates)} but expected {expected_date}; refusing to silently use wrong-date data."
        if strict_date:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)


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
            return _read_json_response(req, self.timeout)
        with urlopen(req, timeout=self.timeout, context=ssl._create_unverified_context()) as resp:
            return json.loads(resp.read().decode("utf-8-sig"))

    def fetch_raw(self, trade_date: date | datetime | str) -> pd.DataFrame:
        normalized_date = _format_trade_date(trade_date)
        req = Request(self.build_url(normalized_date), headers=_headers_with_referer("https://openapi.twse.com.tw/"))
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
    """Official TWSE OpenAPI latest snapshot fetcher; it is not a historical date endpoint."""

    url: str = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    market: str = "TWSE"

    def normalize(self, df: pd.DataFrame, trade_date: date | datetime | str) -> pd.DataFrame:
        return _normalize_quotes_table(df, _format_trade_date(trade_date), self.market)


@dataclass(slots=True)
class TPEXFetcher(BaseFetcher):
    """Official TPEx OpenAPI latest snapshot fetcher; it is not the primary historical endpoint."""

    url: str = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
    market: str = "TPEX"
    language: str = "zh-tw"
    sort: str = "0,asc,0"

    def build_url(self, trade_date: str) -> str:
        query = urlencode({"l": self.language, "d": _to_roc_date(trade_date), "s": self.sort})
        return f"{self.url}?{query}"

    def normalize(self, df: pd.DataFrame, trade_date: date | datetime | str) -> pd.DataFrame:
        return _normalize_quotes_table(df, _format_trade_date(trade_date), self.market)


def _open_historical_json(url: str, referer: str | None = None, timeout: int = 20) -> dict:
    req = Request(url, headers=_headers_with_referer(referer))
    payload = _read_json_response(req, timeout)
    if not isinstance(payload, dict):
        raise ValueError(f"Historical endpoint returned unsupported payload shape: {type(payload).__name__}")
    return payload


def _fetch_twse_historical_daily_quotes(trade_date: date | datetime | str, strict_date: bool = True) -> pd.DataFrame:
    normalized_date = _format_trade_date(trade_date)
    url = (
        "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?"
        + urlencode({"response": "json", "date": pd.Timestamp(normalized_date).strftime("%Y%m%d"), "type": "ALLBUT0999"})
    )
    payload = _open_historical_json(url, referer="https://www.twse.com.tw/")
    table = _find_table(payload, ["證券代號", "代號", "Code"], ["收盤價", "收盤", "ClosingPrice"], "TWSE", normalized_date)
    df = pd.DataFrame(table.get("data", []), columns=table.get("fields", []))
    out = _normalize_quotes_table(df, normalized_date, "TWSE") if not df.empty else pd.DataFrame(columns=UNIFIED_COLUMNS)
    _validate_market_date(out, normalized_date, "TWSE", strict_date=strict_date)
    return out


def _fetch_tpex_historical_daily_quotes(trade_date: date | datetime | str, strict_date: bool = True) -> pd.DataFrame:
    normalized_date = _format_trade_date(trade_date)
    url = (
        "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?"
        + urlencode({"date": pd.Timestamp(normalized_date).strftime("%Y/%m/%d"), "id": "", "response": "json"})
    )
    payload = _open_historical_json(url, referer="https://www.tpex.org.tw/")
    table = _find_table(payload, ["代號", "股票代號", "證券代號", "Code"], ["收盤", "收盤價", "ClosingPrice"], "TPEX", normalized_date)
    df = pd.DataFrame(table.get("data", []), columns=table.get("fields", []))
    out = _normalize_quotes_table(df, normalized_date, "TPEX") if not df.empty else pd.DataFrame(columns=UNIFIED_COLUMNS)
    _validate_market_date(out, normalized_date, "TPEX", strict_date=strict_date)
    return out


def fetch_tw_market_snapshot_historical(
    trade_date: date | datetime | str,
    only_stocks_and_etfs: bool = True,
    strict_date: bool = True,
) -> pd.DataFrame:
    normalized_date = _format_trade_date(trade_date)
    frames: list[pd.DataFrame] = []
    errors: list[str] = []

    for market, fetcher in (
        ("TWSE", _fetch_twse_historical_daily_quotes),
        ("TPEX", _fetch_tpex_historical_daily_quotes),
    ):
        try:
            frames.append(fetcher(normalized_date, strict_date=strict_date))
        except Exception as exc:
            errors.append(f"{market}: {exc}")
            if strict_date:
                raise ValueError("; ".join(errors)) from exc
            warnings.warn(f"{market} fetch failed for {normalized_date}: {exc}", RuntimeWarning, stacklevel=2)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=UNIFIED_COLUMNS)
    if only_stocks_and_etfs and not combined.empty:
        combined = combined[combined["symbol"].map(is_tw_stock_or_etf_symbol)]
    _validate_market_date(combined, normalized_date, "combined TW market", strict_date=strict_date)
    return combined.sort_values(["market", "symbol"]).reset_index(drop=True)


def fetch_tw_market_snapshot(
    trade_date: date | datetime | str,
    only_stocks_and_etfs: bool = True,
    strict_date: bool = True,
) -> pd.DataFrame:
    """Fetch official TWSE + TPEx quotes for an explicit trade date using historical endpoints."""

    return fetch_tw_market_snapshot_historical(
        trade_date,
        only_stocks_and_etfs=only_stocks_and_etfs,
        strict_date=strict_date,
    )


def fetch_latest_tw_market_snapshot(
    only_stocks_and_etfs: bool = True,
    strict_date: bool = False,
) -> pd.DataFrame:
    """Fetch official OpenAPI latest snapshots.

    This function does not guarantee a requested date. Use fetch_tw_market_snapshot()
    for explicit historical-date queries.
    """

    today = date.today().isoformat()
    twse = TWSEFetcher().fetch(today)
    tpex = TPEXFetcher().fetch(today)
    combined = pd.concat([twse, tpex], ignore_index=True)
    if only_stocks_and_etfs:
        combined = combined[combined["symbol"].map(is_tw_stock_or_etf_symbol)]
    if strict_date:
        _validate_market_date(combined, today, "latest TW market snapshot", strict_date=True)
    return combined.sort_values(["market", "symbol"]).reset_index(drop=True)


def _main() -> int:
    parser = argparse.ArgumentParser(description="Fetch official TWSE/TPEx daily quotes for a trade date.")
    parser.add_argument("--date", required=True, help="Trade date in YYYY-MM-DD format, e.g. 2026-04-28.")
    parser.add_argument("--include-non-equities", action="store_true", help="Do not filter to TW stocks and ETFs.")
    parser.add_argument("--non-strict-date", action="store_true", help="Warn instead of failing on empty or wrong-date data.")
    args = parser.parse_args()

    try:
        twse = _fetch_twse_historical_daily_quotes(args.date, strict_date=not args.non_strict_date)
        tpex = _fetch_tpex_historical_daily_quotes(args.date, strict_date=not args.non_strict_date)
        combined = pd.concat([twse, tpex], ignore_index=True)
        if not args.include_non_equities:
            combined = combined[combined["symbol"].map(is_tw_stock_or_etf_symbol)]
        dates = pd.to_datetime(combined["date"], errors="coerce").dt.strftime("%Y-%m-%d").dropna()

        print(f"TWSE rows: {len(twse)}")
        print(f"TPEX rows: {len(tpex)}")
        print(f"combined rows: {len(combined)}")
        print(f"min date: {dates.min() if not dates.empty else 'N/A'}")
        print(f"max date: {dates.max() if not dates.empty else 'N/A'}")
        print(combined.head(5).to_string(index=False))
        return 0
    except Exception as exc:
        print(f"Failed to fetch {args.date}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(_main())
