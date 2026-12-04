"""All US-listed common stocks (Nasdaq Trader symbol directory) + SEC SIC codes.

This is the *extended* universe candidate list. Liquidity filtering happens
later, on downloaded prices (``mi.analytics.universe``).

Sources (free, official):
  * https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt
  * https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt   (NYSE, NYSE American, Arca, Cboe)
  * https://www.sec.gov/files/company_tickers_exchange.json        (ticker → CIK)
  * https://data.sec.gov/submissions/CIK##########.json            (SIC code)

SIC codes are cached per CIK forever (they almost never change); daily runs
only query CIKs not seen before. EDGAR asks for ≤10 requests/s and a
descriptive User-Agent (override with the MI_SEC_UA environment variable).
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

from mi.config import CACHE_DIR

logger = logging.getLogger(__name__)

NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

SEC_UA = os.environ.get("MI_SEC_UA", "AIQuantLab research@aiquantlab.app")
_LISTINGS_CACHE = CACHE_DIR / "listings.json"
_SIC_CACHE = CACHE_DIR / "sec_sic.json"

EXCHANGES = {"Q": "NASDAQ", "N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX"}

# Security names that are not common equity.
_EXCLUDE = re.compile(
    r"warrant|\bright[s]?\b|\bunits?\b|preferred|\bpfd\b|depositary shares? each|notes due|debenture|"
    r"\d+(?:\.\d+)?%|trust preferred|subordinated|when[- ]issued|contingent value",
    re.IGNORECASE,
)
_SPAC = re.compile(r"acquisition corp|acquisition co\b|blank check|spac\b", re.IGNORECASE)


def _read_symdir(text: str, symbol_col: str, exchange: str | None) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), sep="|", dtype=str)
    df = df[~df[symbol_col].fillna("").str.startswith("File Creation Time")]
    df = df[(df["Test Issue"] == "N") & (df["ETF"] == "N")]
    out = pd.DataFrame({
        "ticker": df[symbol_col].str.strip(),
        "name": df["Security Name"].str.strip(),
        "exchange": exchange if exchange else df["Exchange"].map(EXCHANGES),
    })
    return out


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["name"].str.contains(_EXCLUDE, na=False)]
    df = df[~df["name"].str.contains(_SPAC, na=False)]
    # Symbols with $, ^ or = are preferreds/indices in these files.
    df = df[~df["ticker"].str.contains(r"[\$\^=]", na=True)]
    df = df.drop_duplicates("ticker")
    df["yahoo"] = df["ticker"].str.replace(".", "-", regex=False)
    df["is_adr"] = df["name"].str.contains("american depositary|ADS|ADR", case=False, na=False)
    return df.reset_index(drop=True)


def load_listings(cache: Path = _LISTINGS_CACHE) -> tuple[list[dict], bool]:
    """US-listed common stocks and ADRs. Returns (rows, stale)."""
    try:
        h = {"User-Agent": "Mozilla/5.0"}
        nq = requests.get(NASDAQ_URL, headers=h, timeout=30)
        ot = requests.get(OTHER_URL, headers=h, timeout=30)
        nq.raise_for_status()
        ot.raise_for_status()
        df = pd.concat([
            _read_symdir(nq.text, "Symbol", "NASDAQ"),
            _read_symdir(ot.text, "ACT Symbol", None),
        ])
        rows = _clean(df).to_dict("records")
        if len(rows) < 3000:
            raise RuntimeError(f"only {len(rows)} listings parsed")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        logger.info("listings: %d common stocks/ADRs", len(rows))
        return rows, False
    except Exception as e:  # noqa: BLE001
        logger.error("listings fetch failed: %s", e)
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8")), True
        raise


def _sec_get(url: str, session: requests.Session) -> requests.Response:
    for attempt in range(1, 4):
        r = session.get(url, timeout=30)
        if r.status_code in (429, 503):
            time.sleep(5 * attempt)
            continue
        return r
    return r


def attach_sic(rows: list[dict], cache: Path = _SIC_CACHE, rate: float = 8.0, max_new: int | None = None) -> int:
    """Add ``cik``, ``sic`` and ``sic_desc`` to each row in place.

    Args:
        rows: Listing rows (``ticker`` key).
        cache: CIK → {sic, sic_desc} JSON cache.
        rate: Max SEC requests per second.
        max_new: Cap on uncached CIK lookups this run (None = all).

    Returns:
        Number of new CIKs looked up.
    """
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"})
    sic_cache: dict[str, dict] = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}

    try:
        r = _sec_get(SEC_TICKERS_URL, s)
        r.raise_for_status()
        doc = r.json()
        idx = {f: i for i, f in enumerate(doc["fields"])}
        cik_of = {str(d[idx["ticker"]]).upper(): int(d[idx["cik"]]) for d in doc["data"]}
    except Exception as e:  # noqa: BLE001
        logger.error("SEC ticker map failed: %s — SIC from cache only", e)
        cik_of = {}

    def _cik(t: str) -> int | None:
        for k in (t.upper(), t.upper().replace(".", "-"), t.upper().replace(".", "")):
            if k in cik_of:
                return cik_of[k]
        return None

    todo = sorted({c for row in rows if (c := _cik(row["ticker"])) and str(c) not in sic_cache})
    if max_new is not None:
        todo = todo[:max_new]
    if todo:
        logger.info("SEC SIC: %d new CIKs (~%.0f s)", len(todo), len(todo) / rate)
    gap = 1.0 / rate
    for n, cik in enumerate(todo, 1):
        t0 = time.monotonic()
        try:
            r = _sec_get(SEC_SUBMISSIONS_URL.format(cik=cik), s)
            if r.ok:
                j = r.json()
                sic_cache[str(cik)] = {"sic": j.get("sic") or None, "sic_desc": j.get("sicDescription") or None}
            elif r.status_code == 404:
                sic_cache[str(cik)] = {"sic": None, "sic_desc": None}
        except Exception as e:  # noqa: BLE001
            logger.warning("SEC CIK %s failed: %s", cik, e)
        if n % 500 == 0:
            cache.write_text(json.dumps(sic_cache), encoding="utf-8")
            logger.info("  SIC %d/%d", n, len(todo))
        time.sleep(max(0.0, gap - (time.monotonic() - t0)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(sic_cache), encoding="utf-8")

    for row in rows:
        cik = _cik(row["ticker"])
        info = sic_cache.get(str(cik), {}) if cik else {}
        row["cik"] = cik
        row["sic"] = info.get("sic")
        row["sic_desc"] = info.get("sic_desc")
    return len(todo)
