"""SEC XBRL "frames": one financial item for every filer and one period.

``https://data.sec.gov/api/xbrl/frames/{taxonomy}/{concept}/{unit}/{period}.json``
returns, for e.g. ``CY2019`` (annual) or ``CY2019Q4I`` (instant at year end),
the value each company reported. One request per item per year, so a
15-year history of a few items is ~100 small requests — no per-company
downloads. Used by the stock-factor test (quality and value need history).

Cached under ``.cache/sec_frames/``; past years never change, so a cached
file is reused as is.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import requests

from mi.collectors.listings import SEC_TICKERS_URL, SEC_UA
from mi.config import CACHE_DIR

logger = logging.getLogger(__name__)

_DIR = CACHE_DIR / "sec_frames"
BASE = "https://data.sec.gov/api/xbrl/frames"
GAP = 0.15  # SEC asks for ≤10 requests/second


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"})
    return s


def ticker_ciks(cache_dir: Path = _DIR) -> dict[str, int]:
    """Ticker → CIK (current SEC list)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / "tickers.json"
    if not p.exists():
        r = _session().get(SEC_TICKERS_URL, timeout=60)
        r.raise_for_status()
        p.write_text(r.text, encoding="utf-8")
    d = json.loads(p.read_text(encoding="utf-8"))
    f = d["fields"]
    i_t, i_c = f.index("ticker"), f.index("cik")
    return {row[i_t].upper().replace("-", "."): int(row[i_c]) for row in d["data"]}


def frame(concept: str, period: str, unit: str = "USD", taxonomy: str = "us-gaap",
          cache_dir: Path = _DIR, session: requests.Session | None = None) -> dict[int, dict]:
    """{cik: {"val", "end", "filed"}} for one concept and period ('' if missing)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{taxonomy}_{concept}_{unit}_{period}.json"
    if not p.exists():
        s = session or _session()
        url = f"{BASE}/{taxonomy}/{concept}/{unit}/{period}.json"
        for attempt in range(4):
            r = s.get(url, timeout=60)
            time.sleep(GAP)
            if r.status_code == 404:
                p.write_text("{}", encoding="utf-8")
                break
            if r.ok:
                p.write_text(r.text, encoding="utf-8")
                break
            logger.warning("SEC frame %s %s: HTTP %s", concept, period, r.status_code)
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"SEC frame {concept} {period} failed")
    d = json.loads(p.read_text(encoding="utf-8"))
    return {int(x["cik"]): {"val": x["val"], "end": x.get("end"), "filed": x.get("filed")} for x in d.get("data", [])}
