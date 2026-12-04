"""S&P 1500 constituents (S&P 500 + 400 + 600) with GICS sector from Wikipedia.

Also the seed for the ontology: every stock node gets its sector and
sub-industry from here. Cached as JSON; on failure the cache is reused.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pandas as pd
import requests

from mi.config import CACHE_DIR

logger = logging.getLogger(__name__)

PAGES = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
_CACHE = CACHE_DIR / "universe.json"
_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) market-intel-data"}


def _first_col(df: pd.DataFrame, *names: str) -> str:
    for n in names:
        for c in df.columns:
            if str(c).strip().lower() == n.lower():
                return c
    raise KeyError(f"none of {names} in {list(df.columns)}")


def _parse(html: str, index: str) -> list[dict]:
    tables = pd.read_html(io.StringIO(html))
    for t in tables:
        try:
            sym = _first_col(t, "Symbol", "Ticker symbol", "Ticker")
            sector = _first_col(t, "GICS Sector", "GICS sector")
        except KeyError:
            continue
        name = _first_col(t, "Security", "Company")
        try:
            sub = _first_col(t, "GICS Sub-Industry", "GICS sub-industry")
        except KeyError:
            sub = None
        rows = []
        for _, r in t.iterrows():
            ticker = str(r[sym]).strip()
            if not ticker or ticker == "nan":
                continue
            rows.append({
                "ticker": ticker,
                "yahoo": ticker.replace(".", "-"),
                "name": str(r[name]).strip(),
                "sector": str(r[sector]).strip(),
                "sub_industry": None if sub is None else str(r[sub]).strip(),
                "index": index,
            })
        if len(rows) > 300:
            return rows
    raise RuntimeError(f"{index}: constituents table not found")


def load(cache: Path = _CACHE) -> tuple[list[dict], bool]:
    """Return (constituents, stale)."""
    try:
        rows: list[dict] = []
        for index, url in PAGES.items():
            resp = requests.get(url, headers=_UA, timeout=30)
            resp.raise_for_status()
            rows += _parse(resp.text, index)
        seen: set[str] = set()
        rows = [r for r in rows if not (r["ticker"] in seen or seen.add(r["ticker"]))]
        if len(rows) < 1400:
            raise RuntimeError(f"only {len(rows)} constituents parsed")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        logger.info("universe: %d constituents", len(rows))
        return rows, False
    except Exception as e:  # noqa: BLE001
        logger.error("universe fetch failed: %s", e)
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8")), True
        raise
