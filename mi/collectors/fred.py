"""FRED collector via the public CSV endpoint (no API key).

Each series is cached locally as CSV. If a download fails, the last good
cache is used and the series is flagged ``stale`` so the dashboard can say so
instead of silently showing old data.

We shell out to ``curl``: on macOS, Python's HTTP stack has been seen to time
out against fred.stlouisfed.org while curl answers in under a second (same
finding as stock-dashboard's cache_macro_data.py). Keep curl's default
User-Agent: FRED answers custom agents with an empty reply.
"""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mi.config import CACHE_DIR, FRED_START

logger = logging.getLogger(__name__)

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
_RAW_DIR = CACHE_DIR / "fred"


@dataclass
class FetchResult:
    """Outcome of fetching one series."""

    fred_id: str
    data: pd.Series | None
    stale: bool
    error: str | None = None


def _download(fred_id: str, start: str, retries: int = 3, timeout: int = 45) -> str:
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl not found on PATH")
    url = f"{FRED_CSV}?id={fred_id}&cosd={start}"
    last_err = ""
    for attempt in range(1, retries + 1):
        proc = subprocess.run(
            [curl, "-sS", "-f", "-L", "--http1.1", "-m", str(timeout), url],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.startswith("observation_date"):
            return proc.stdout
        last_err = (proc.stderr or proc.stdout[:200]).strip()
        time.sleep(2 * attempt)
    raise RuntimeError(f"FRED {fred_id}: {last_err}")


def parse_csv(text: str) -> pd.Series:
    """Parse FRED CSV text into a float Series indexed by date."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = ["date", "value"]
    s = pd.Series(
        pd.to_numeric(df["value"], errors="coerce").to_numpy(),
        index=pd.to_datetime(df["date"]),
        name="value",
    )
    return s.dropna().sort_index()


def fetch(fred_id: str, start: str = FRED_START, cache_dir: Path = _RAW_DIR) -> FetchResult:
    """Fetch one series, falling back to the local cache on failure."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{fred_id}.csv"
    try:
        text = _download(fred_id, start)
        s = parse_csv(text)
        if s.empty:
            raise RuntimeError("empty series")
        cache_file.write_text(text, encoding="utf-8")
        return FetchResult(fred_id, s, stale=False)
    except Exception as e:  # noqa: BLE001 — any failure falls back to cache
        logger.error("FRED %s failed: %s", fred_id, e)
        if cache_file.exists():
            return FetchResult(fred_id, parse_csv(cache_file.read_text(encoding="utf-8")), True, str(e))
        return FetchResult(fred_id, None, True, str(e))


def fetch_many(fred_ids: list[str], pause: float = 1.0) -> dict[str, FetchResult]:
    """Fetch several series sequentially (FRED dislikes bursts)."""
    out: dict[str, FetchResult] = {}
    for fid in fred_ids:
        out[fid] = fetch(fid)
        status = "stale" if out[fid].stale else "ok"
        n = 0 if out[fid].data is None else len(out[fid].data)
        logger.info("  %-14s %-5s %5d obs", fid, status, n)
        time.sleep(pause)
    return out
