from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime

import pandas as pd

from .history_fetcher import fetch_symbol_history


def _normalize_trade_date(value: date | datetime | str) -> str:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Invalid trade date: {value}")
    return parsed.strftime("%Y-%m-%d")


def normalize_history_frame(history: pd.DataFrame | None, symbol: str | None = None) -> pd.DataFrame:
    if history is None or history.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "turnover"])

    out = history.copy()
    if "date" not in out.columns:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "turnover"])

    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["date"]).copy()
    for column in ["open", "high", "low", "close", "volume", "turnover"]:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
        else:
            out[column] = pd.NA
    if "symbol" not in out.columns and symbol:
        out["symbol"] = symbol
    if "symbol" in out.columns:
        out["symbol"] = out["symbol"].astype(str).str.strip()
        if symbol:
            out["symbol"] = symbol
    out = out.sort_values("date").reset_index(drop=True)
    return out


@dataclass(slots=True)
class DataQualityIssue:
    scope: str
    symbol: str
    market: str
    trade_date: str
    severity: str
    message: str


class MarketDataDoubleChecker:
    def __init__(
        self,
        trade_date: date | datetime | str,
        fetch_days: int = 10,
        max_consecutive_fetch_failures: int = 5,
    ) -> None:
        self.trade_date = _normalize_trade_date(trade_date)
        self.fetch_days = fetch_days
        self.max_consecutive_fetch_failures = max(1, max_consecutive_fetch_failures)
        self._daily_bar_cache: dict[tuple[str, str], dict | None] = {}
        self._issue_keys: set[tuple[str, str, str, str, str, str]] = set()
        self._consecutive_fetch_failures = 0
        self._fetch_disabled = False
        self._fetch_disabled_reason: str | None = None
        self.issues: list[DataQualityIssue] = []

    def add_issue(
        self,
        *,
        scope: str,
        symbol: str,
        market: str,
        severity: str,
        message: str,
    ) -> None:
        key = (scope, symbol, market, self.trade_date, severity, message)
        if key in self._issue_keys:
            return
        self._issue_keys.add(key)
        self.issues.append(
            DataQualityIssue(
                scope=scope,
                symbol=symbol,
                market=market,
                trade_date=self.trade_date,
                severity=severity,
                message=message,
            )
        )

    def _validate_history_frame(self, history: pd.DataFrame, symbol: str, market: str) -> pd.DataFrame:
        normalized = normalize_history_frame(history, symbol=symbol)
        if normalized.empty:
            self.add_issue(
                scope="history_fetch",
                symbol=symbol,
                market=market,
                severity="error",
                message="Fetcher returned no usable history rows.",
            )
            return normalized

        duplicate_dates = normalized["date"].duplicated(keep=False)
        if duplicate_dates.any():
            duplicate_list = ",".join(sorted(normalized.loc[duplicate_dates, "date"].astype(str).unique().tolist())[:5])
            self.add_issue(
                scope="history_integrity",
                symbol=symbol,
                market=market,
                severity="error",
                message=f"Duplicate history dates detected: {duplicate_list}",
            )
            normalized = normalized.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

        invalid_ohlc = (
            normalized[["open", "high", "low", "close"]].isna().any(axis=1)
            | (normalized["high"] < normalized["low"])
            | (normalized["high"] < normalized["open"])
            | (normalized["high"] < normalized["close"])
            | (normalized["low"] > normalized["open"])
            | (normalized["low"] > normalized["close"])
        )
        if invalid_ohlc.any():
            bad_date = str(normalized.loc[invalid_ohlc, "date"].iloc[0])
            self.add_issue(
                scope="history_integrity",
                symbol=symbol,
                market=market,
                severity="error",
                message=f"Invalid OHLC relationship detected on {bad_date}.",
            )

        invalid_volume = normalized["volume"].isna() | (normalized["volume"] < 0)
        if invalid_volume.any():
            bad_date = str(normalized.loc[invalid_volume, "date"].iloc[0])
            self.add_issue(
                scope="history_integrity",
                symbol=symbol,
                market=market,
                severity="error",
                message=f"Invalid volume detected on {bad_date}.",
            )

        return normalized

    def _mark_fetch_failure(self, symbol: str, market: str, exc: Exception) -> None:
        self._consecutive_fetch_failures += 1
        self.add_issue(
            scope="history_fetch",
            symbol=symbol,
            market=market,
            severity="error",
            message=f"Authoritative history fetch failed: {exc.__class__.__name__}: {exc}",
        )
        if self._consecutive_fetch_failures >= self.max_consecutive_fetch_failures:
            self._fetch_disabled = True
            self._fetch_disabled_reason = (
                f"Authoritative history fetch disabled after "
                f"{self._consecutive_fetch_failures} consecutive failures. "
                "Use the official EOD pipeline / clean storage before running scanner."
            )
            self.add_issue(
                scope="market_status",
                symbol="TW_MARKET",
                market="MULTI",
                severity="error",
                message=self._fetch_disabled_reason,
            )

    def get_verified_daily_bar(self, symbol: str, market: str) -> dict | None:
        cache_key = (symbol, market)
        if cache_key in self._daily_bar_cache:
            return self._daily_bar_cache[cache_key]
        if self._fetch_disabled:
            self._daily_bar_cache[cache_key] = None
            return None

        try:
            fetched = fetch_symbol_history(symbol, market, end_date=self.trade_date, days=self.fetch_days)
        except Exception as exc:
            self._mark_fetch_failure(symbol, market, exc)
            self._daily_bar_cache[cache_key] = None
            return None

        self._consecutive_fetch_failures = 0

        normalized = self._validate_history_frame(fetched, symbol, market)
        if normalized.empty:
            self._daily_bar_cache[cache_key] = None
            return None

        latest_date = str(normalized["date"].iloc[-1])
        if latest_date != self.trade_date:
            self.add_issue(
                scope="target_date_missing",
                symbol=symbol,
                market=market,
                severity="warning",
                message=f"Missing authoritative close for {self.trade_date}; latest available date is {latest_date}.",
            )
            self._daily_bar_cache[cache_key] = None
            return None

        row = normalized.loc[normalized["date"] == self.trade_date]
        if row.empty:
            self.add_issue(
                scope="target_date_missing",
                symbol=symbol,
                market=market,
                severity="warning",
                message=f"History fetched through {latest_date} but did not contain an exact row for {self.trade_date}.",
            )
            self._daily_bar_cache[cache_key] = None
            return None

        verified = {
            "date": self.trade_date,
            "open": float(row.iloc[-1]["open"]),
            "high": float(row.iloc[-1]["high"]),
            "low": float(row.iloc[-1]["low"]),
            "close": float(row.iloc[-1]["close"]),
            "volume": float(row.iloc[-1]["volume"]),
            "turnover": float(row.iloc[-1]["turnover"]),
        }
        self._daily_bar_cache[cache_key] = verified
        return verified

    def verify_market_open(
        self,
        reference_symbols: tuple[tuple[str, str], ...] = (
            ("0050", "TWSE"),
            ("2330", "TWSE"),
            ("2317", "TWSE"),
            ("8069", "TPEX"),
        ),
    ) -> bool:
        for symbol, market in reference_symbols:
            if self.get_verified_daily_bar(symbol, market) is not None:
                return True
        self.add_issue(
            scope="market_status",
            symbol="TW_MARKET",
            market="MULTI",
            severity="error",
            message=(
                f"No authoritative close data found for reference symbols on {self.trade_date}. "
                "Market may be closed or official close data is not published yet."
            ),
        )
        return False

    def build_report(self) -> dict:
        severity_counts: dict[str, int] = {}
        scope_counts: dict[str, int] = {}
        for issue in self.issues:
            severity_counts[issue.severity] = severity_counts.get(issue.severity, 0) + 1
            scope_counts[issue.scope] = scope_counts.get(issue.scope, 0) + 1
        return {
            "trade_date": self.trade_date,
            "issue_count": len(self.issues),
            "severity_counts": severity_counts,
            "scope_counts": scope_counts,
            "issues": [asdict(issue) for issue in self.issues],
        }
