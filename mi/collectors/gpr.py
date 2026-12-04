"""Geopolitical Risk index (Caldara & Iacoviello), daily, free download.

The index counts newspaper articles about wars, military threats and
terrorism (10 papers, since 1985); 100 = the 1985-2019 average. The file also
labels major spikes ("Gulf War", "Russia / Ukraine Tensions" ...).

Source: https://www.matteoiacoviello.com/gpr.htm — updated weekly-ish.
Downloaded with curl (same reason as fred.py) and cached; on failure the last
good file is used and flagged stale.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass

import pandas as pd

from mi.config import CACHE_DIR

logger = logging.getLogger(__name__)

GPR_DAILY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
_CACHE = CACHE_DIR / "gpr_daily.xls"


@dataclass
class GprData:
    """Daily GPR series plus labelled events."""

    daily: pd.Series        # GPRD (raw daily)
    ma7: pd.Series          # 7-day average (smoother, used as factor)
    events: list[dict]      # [{"date", "label", "value"}]
    stale: bool


def _download(timeout: int = 90) -> None:
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl not found on PATH")
    tmp = _CACHE.with_suffix(".tmp")
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [curl, "-sS", "-f", "-L", "-m", str(timeout), "-o", str(tmp), GPR_DAILY_URL],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 100_000:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"GPR download failed: {proc.stderr.strip()[:200]}")
    tmp.replace(_CACHE)


def parse(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, list[dict]]:
    """Turn the spreadsheet frame into (daily, ma7, events)."""
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    daily = pd.to_numeric(df["GPRD"], errors="coerce").dropna()
    ma7 = pd.to_numeric(df["GPRD_MA7"], errors="coerce").dropna()
    events = [
        {"date": d.strftime("%Y-%m-%d"), "label": str(lbl).strip(), "value": round(float(v), 1)}
        for d, lbl, v in zip(df.index, df["event"], df["GPRD"])
        if isinstance(lbl, str) and lbl.strip()
    ]
    return daily.rename("GPRD"), ma7.rename("GPRD_MA7"), events


def load() -> GprData:
    """Download (or fall back to cache) and parse the daily GPR file."""
    stale = False
    try:
        _download()
    except Exception as e:  # noqa: BLE001 — fall back to cache
        if not _CACHE.exists():
            raise
        logger.warning("GPR: %s — using cached file", e)
        stale = True
    daily, ma7, events = parse(pd.read_excel(_CACHE))
    logger.info("GPR: %d days to %s, %d labelled events", len(daily), daily.index[-1].date(), len(events))
    return GprData(daily, ma7, events, stale)
