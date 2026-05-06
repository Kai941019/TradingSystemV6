"""Fetch official TWSE/TPEX industry classification and save to data/industry_map.csv.

Usage:
    python scripts/build_industry_map.py [--output data/industry_map.csv]

Run monthly or after new IPOs to keep the map fresh.
Idempotent: overwrites existing file.
"""
from __future__ import annotations

import argparse
import json
import ssl
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

# ---------------------------------------------------------------------------
# Endpoints
# Both return numeric 產業別 / SecuritiesIndustryCode codes (same code system).
# ---------------------------------------------------------------------------
TWSE_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
TPEX_URL = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O"

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "application/json, */*",
}

# ---------------------------------------------------------------------------
# Official TWSE/TPEX industry code → Chinese name mapping
# Codes verified by cross-checking known symbols:
#   2330 (TSMC) → 24 = 半導體業
#   2882/2886 (financial) → 17 = 金融保險業
#   2002 (China Steel) → 10 = 鋼鐵工業
#   1101 (Taiwan Cement) → 01 = 水泥工業
# Both markets share the same code system.
# ---------------------------------------------------------------------------
INDUSTRY_CODE_MAP: dict[str, str] = {
    "01": "水泥工業",
    "02": "食品工業",
    "03": "塑膠工業",
    "04": "紡織纖維",
    "05": "電機機械",
    "06": "電器電纜",
    "07": "化學生技醫療業",
    "08": "玻璃陶瓷",
    "09": "造紙工業",
    "10": "鋼鐵工業",
    "11": "橡膠工業",
    "12": "汽車工業",
    "13": "電子工業",
    "14": "建材營造業",
    "15": "航運業",
    "16": "觀光餐旅",
    "17": "金融保險業",
    "18": "貿易百貨業",
    "19": "綜合",
    "20": "其他",
    "21": "化學工業",
    "22": "生技醫療業",
    "23": "油電燃氣業",
    "24": "半導體業",
    "25": "電腦及週邊設備業",
    "26": "光電業",
    "27": "通信網路業",
    "28": "電子零組件業",
    "29": "電子通路業",
    "30": "資訊服務業",
    "31": "其他電子業",
    "32": "文化創意業",
    "33": "農業科技業",
    "35": "存託憑證",
    "36": "管理股票",
    "37": "受益憑證",
    "38": "特別股",
    "91": "境外ETF",
}

# ---------------------------------------------------------------------------
# Sector grouping (broad classification for concentration limits)
# ---------------------------------------------------------------------------
_ELECTRONIC_CODES = {"13", "24", "25", "26", "27", "28", "29", "30", "31"}
_FINANCIAL_CODES = {"17"}


def _sector(code: str) -> str:
    if code in _ELECTRONIC_CODES:
        return "電子"
    if code in _FINANCIAL_CODES:
        return "金融"
    return "傳產"


# ---------------------------------------------------------------------------
# HTTP fetch
# ---------------------------------------------------------------------------
def _fetch_json(url: str, timeout: int = 30, verify_ssl: bool = True) -> list[dict] | None:
    ctx = None if verify_ssl else ssl._create_unverified_context()
    req = Request(url, headers=REQUEST_HEADERS)
    try:
        if ctx:
            resp_cm = urlopen(req, timeout=timeout, context=ctx)
        else:
            resp_cm = urlopen(req, timeout=timeout)
        with resp_cm as resp:
            raw = resp.read()
        return json.loads(raw.decode("utf-8"))
    except Exception as exc:
        print(f"  WARNING: failed to fetch {url}: {exc}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Parse TWSE records (fields: 公司代號, 產業別, 公司名稱)
# ---------------------------------------------------------------------------
def _parse_twse(data: list[dict]) -> list[dict]:
    records = []
    for item in data:
        symbol = str(item.get("公司代號", "")).strip()
        name = str(item.get("公司名稱", item.get("公司簡稱", ""))).strip()
        code = str(item.get("產業別", "")).strip()

        if not symbol or len(symbol) < 4 or symbol.isalpha():
            continue

        industry = INDUSTRY_CODE_MAP.get(code, f"其他({code})" if code else "Unknown")
        records.append({
            "symbol": symbol,
            "name": name,
            "industry": industry,
            "sector": _sector(code),
            "market": "TWSE",
        })
    return records


# ---------------------------------------------------------------------------
# Parse TPEX records (fields: SecuritiesCompanyCode, SecuritiesIndustryCode, CompanyName)
# ---------------------------------------------------------------------------
def _parse_tpex(data: list[dict]) -> list[dict]:
    records = []
    for item in data:
        symbol = str(item.get("SecuritiesCompanyCode", "")).strip()
        code = str(item.get("SecuritiesIndustryCode", "")).strip()

        if not symbol or len(symbol) < 4 or symbol.isalpha():
            continue

        # CompanyName in TPEX is often Latin — try both; pick the non-Latin one
        name_raw = str(item.get("CompanyAbbreviation", item.get("CompanyName", ""))).strip()
        # Use Symbol field if it exists (sometimes has Chinese abbreviation)
        name = name_raw  # best we can do from this endpoint

        industry = INDUSTRY_CODE_MAP.get(code, f"其他({code})" if code else "Unknown")
        records.append({
            "symbol": symbol,
            "name": name,
            "industry": industry,
            "sector": _sector(code),
            "market": "TPEX",
        })
    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_industry_map(output_path: Path) -> pd.DataFrame:
    print("Fetching TWSE listed stocks …")
    # TWSE endpoint sometimes has SSL cert issues on Windows — bypass if needed
    twse_data = _fetch_json(TWSE_URL, verify_ssl=True)
    if twse_data is None:
        print("  Retrying TWSE without SSL verification …")
        twse_data = _fetch_json(TWSE_URL, verify_ssl=False)
    time.sleep(0.5)

    print("Fetching TPEX (OTC) stocks …")
    tpex_data = _fetch_json(TPEX_URL)

    records: list[dict] = []

    if twse_data:
        twse_records = _parse_twse(twse_data)
        print(f"  TWSE: {len(twse_records)} symbols")
        records.extend(twse_records)
    else:
        print("  WARNING: TWSE data unavailable — skipping.")

    if tpex_data:
        tpex_records = _parse_tpex(tpex_data)
        print(f"  TPEX: {len(tpex_records)} symbols")
        records.extend(tpex_records)
    else:
        print("  WARNING: TPEX data unavailable — skipping.")

    if not records:
        print("ERROR: No data fetched from either endpoint.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(records, columns=["symbol", "name", "industry", "sector", "market"])
    # Deduplicate: prefer TWSE over TPEX if same symbol appears in both
    df = df.drop_duplicates(subset=["symbol"], keep="first")
    df = df.sort_values("symbol").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} symbols → {output_path}")

    # Summary
    print("\n--- Sector breakdown ---")
    for sector, cnt in df["sector"].value_counts().items():
        print(f"  {sector}: {cnt}")

    print("\n--- Top 15 industries by count ---")
    for industry, cnt in df["industry"].value_counts().head(15).items():
        print(f"  {industry}: {cnt}")

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TWSE/TPEX industry map CSV")
    parser.add_argument(
        "--output", default="data/industry_map.csv",
        help="Output path (default: data/industry_map.csv)",
    )
    args = parser.parse_args()
    build_industry_map(Path(args.output))


if __name__ == "__main__":
    main()
