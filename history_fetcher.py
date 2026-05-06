from __future__ import annotations

import json
import re
import ssl
import time
from io import StringIO
from dataclasses import dataclass
from datetime import date, datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlencode
from urllib.request import HTTPSHandler, Request, build_opener, urlopen

import pandas as pd


REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "X-Requested-With": "XMLHttpRequest",
}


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


def _open_with_ssl_fallback(req: Request, timeout: int):
    try:
        return _open_following_temporary_redirects(req, timeout)
    except URLError as exc:
        ssl_error = getattr(exc, "reason", None)
        if not isinstance(ssl_error, ssl.SSLCertVerificationError):
            raise

    insecure_context = ssl._create_unverified_context()
    opener = build_opener(HTTPSHandler(context=insecure_context))
    last_error: HTTPError | None = None
    for attempt in range(4):
        try:
            return _open_following_temporary_redirects(req, timeout, opener=opener)
        except HTTPError as exc:
            if exc.code not in {307, 308}:
                raise
            last_error = exc
            time.sleep(0.5 * (attempt + 1))
    raise last_error  # type: ignore[misc]


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    parsed = pd.to_datetime(value)
    if pd.isna(parsed):
        raise ValueError(f"Invalid date: {value}")
    return parsed.date()


def _month_starts(end_date: date, count: int) -> list[date]:
    months: list[date] = []
    year = end_date.year
    month = end_date.month
    for _ in range(count):
        months.append(date(year, month, 1))
        month -= 1
        if month == 0:
            month = 12
            year -= 1
    months.reverse()
    return months


def _months_between(start_date: date, end_date: date, extra_months: int = 1) -> int:
    if start_date > end_date:
        return extra_months
    return ((end_date.year - start_date.year) * 12 + (end_date.month - start_date.month) + 1) + extra_months


def _clean_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("X", "", regex=False)
        .str.replace(" ", "", regex=False)
        .replace({"--": None, "---": None, "----": None, "": None, "nan": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")


@dataclass(slots=True)
class BaseHistoryFetcher:
    timeout: int = 20
    verify_ssl: bool = True

    def _open_json(self, url: str) -> dict:
        req = Request(
            url,
            headers=REQUEST_HEADERS,
        )
        if self.verify_ssl:
            with _open_with_ssl_fallback(req, self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        with urlopen(req, timeout=self.timeout, context=ssl._create_unverified_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_recent_history(
        self,
        symbol: str,
        end_date: date | datetime | str,
        days: int = 250,
        start_date: date | datetime | str | None = None,
    ) -> pd.DataFrame:
        raise NotImplementedError


@dataclass(slots=True)
class TWSEHistoryFetcher(BaseHistoryFetcher):
    base_url: str = "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY"

    def _build_url(self, symbol: str, month_start: date) -> str:
        query = urlencode(
            {
                "response": "json",
                "date": month_start.strftime("%Y%m%d"),
                "stockNo": symbol,
                "_": int(datetime.now().timestamp() * 1000),
            }
        )
        return f"{self.base_url}?{query}"

    def _normalize_month(self, payload: dict) -> pd.DataFrame:
        data = payload.get("data", [])
        if not data:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "turnover"])

        columns = payload.get("fields", [])
        df = pd.DataFrame(data, columns=columns)
        rename_map = {
            "日期": "date",
            "成交股數": "volume",
            "成交金額": "turnover",
            "開盤價": "open",
            "最高價": "high",
            "最低價": "low",
            "收盤價": "close",
        }
        out = df.rename(columns=rename_map)
        roc_parts = out["date"].astype(str).str.split("/", expand=True).astype(int)
        out["date"] = pd.to_datetime(
            {
                "year": roc_parts[0] + 1911,
                "month": roc_parts[1],
                "day": roc_parts[2],
            }
        ).dt.strftime("%Y-%m-%d")
        for col in ["open", "high", "low", "close", "volume", "turnover"]:
            out[col] = _clean_numeric(out[col])
        return out[["date", "open", "high", "low", "close", "volume", "turnover"]]

    def fetch_recent_history(
        self,
        symbol: str,
        end_date: date | datetime | str,
        days: int = 250,
        start_date: date | datetime | str | None = None,
    ) -> pd.DataFrame:
        target_date = _as_date(end_date)
        min_start_date = _as_date(start_date) if start_date is not None else None
        month_count = max(1, _months_between(min_start_date, target_date, extra_months=0)) if min_start_date is not None else 16
        frames: list[pd.DataFrame] = []
        for month_start in _month_starts(target_date, month_count):
            payload = self._open_json(self._build_url(symbol, month_start))
            month_df = self._normalize_month(payload)
            if not month_df.empty:
                frames.append(month_df)

        if not frames:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "turnover"])

        out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date"]).sort_values("date")
        out = out[out["date"] <= target_date.strftime("%Y-%m-%d")]
        if min_start_date is not None:
            out = out[out["date"] >= min_start_date.strftime("%Y-%m-%d")]
        return out.tail(days).reset_index(drop=True)


@dataclass(slots=True)
class TPEXHistoryFetcher(BaseHistoryFetcher):
    base_url: str = "https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock"

    def _build_url(self, symbol: str, month_start: date) -> str:
        query = urlencode(
            {
                "code": symbol,
                "date": month_start.strftime("%Y/%m/%d"),
                "response": "csv",
            }
        )
        return f"{self.base_url}?{query}"

    def _open_text(self, url: str) -> str:
        req = Request(
            url,
            headers={
                "User-Agent": REQUEST_HEADERS["User-Agent"],
                "Accept": "text/csv",
            },
        )
        if self.verify_ssl:
            with _open_with_ssl_fallback(req, self.timeout) as resp:
                return resp.read().decode("cp950", errors="replace")
        with urlopen(req, timeout=self.timeout, context=ssl._create_unverified_context()) as resp:
            return resp.read().decode("cp950", errors="replace")

    def _normalize_month(self, raw_text: str) -> pd.DataFrame:
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        data_lines = [line for line in lines if re.match(r'^"\d{2,3}/\d{2}/\d{2}"', line)]
        if not data_lines:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "turnover"])

        csv_text = "\n".join(
            ['date,volume,turnover,open,high,low,close,change,trades', *data_lines]
        )
        df = pd.read_csv(StringIO(csv_text))
        roc_parts = df["date"].astype(str).str.replace('"', "", regex=False).str.split("/", expand=True).astype(int)
        df["date"] = pd.to_datetime(
            {"year": roc_parts[0] + 1911, "month": roc_parts[1], "day": roc_parts[2]}
        ).dt.strftime("%Y-%m-%d")
        for col in ["open", "high", "low", "close", "volume", "turnover"]:
            df[col] = _clean_numeric(df[col])
        return df[["date", "open", "high", "low", "close", "volume", "turnover"]].dropna(subset=["date"])

    def fetch_recent_history(
        self,
        symbol: str,
        end_date: date | datetime | str,
        days: int = 250,
        start_date: date | datetime | str | None = None,
    ) -> pd.DataFrame:
        target_date = _as_date(end_date)
        min_start_date = _as_date(start_date) if start_date is not None else None
        month_count = max(1, _months_between(min_start_date, target_date, extra_months=0)) if min_start_date is not None else 16
        frames: list[pd.DataFrame] = []
        for month_start in _month_starts(target_date, month_count):
            raw_text = self._open_text(self._build_url(symbol, month_start))
            month_df = self._normalize_month(raw_text)
            if not month_df.empty:
                frames.append(month_df)

        if not frames:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "turnover"])

        out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date"]).sort_values("date")
        out = out[out["date"] <= target_date.strftime("%Y-%m-%d")]
        if min_start_date is not None:
            out = out[out["date"] >= min_start_date.strftime("%Y-%m-%d")]
        return out.tail(days).reset_index(drop=True)


def fetch_symbol_history(
    symbol: str,
    market: str,
    end_date: date | datetime | str,
    days: int = 250,
    start_date: date | datetime | str | None = None,
) -> pd.DataFrame:
    if market == "TWSE":
        return TWSEHistoryFetcher().fetch_recent_history(symbol, end_date, days=days, start_date=start_date)
    if market == "TPEX":
        return TPEXHistoryFetcher().fetch_recent_history(symbol, end_date, days=days, start_date=start_date)
    raise ValueError(f"Unsupported market: {market}")
