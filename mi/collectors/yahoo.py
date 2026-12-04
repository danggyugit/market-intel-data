"""Yahoo Finance collector (yfinance) with an incremental local cache.

Runs on the MacBook: Yahoo rate-limits data-centre IPs (see stock-dashboard's
disabled cache-update workflow), so this must not move to GitHub Actions.

Cache: one pickle of adjusted closes per *panel name* in ``.cache/yahoo/``.
Daily runs only download the last ``refresh_days`` and splice them on, so the
1,500-stock universe is a full download once and a small one after.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from mi.config import CACHE_DIR, YAHOO_START

logger = logging.getLogger(__name__)

_DIR = CACHE_DIR / "yahoo"


def _download(symbols: list[str], start: str | None, period: str | None, chunk: int, pause: float) -> pd.DataFrame:
    import yfinance as yf  # imported lazily: tests run without it

    frames = []
    for i in range(0, len(symbols), chunk):
        batch = symbols[i : i + chunk]
        for attempt in range(1, 4):
            try:
                df = yf.download(
                    batch,
                    start=start,
                    period=period,
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                    group_by="column",
                )
                break
            except Exception as e:  # noqa: BLE001
                logger.warning("yahoo batch %d try %d failed: %s", i // chunk, attempt, e)
                time.sleep(5 * attempt)
        else:
            continue
        if df.empty:
            continue
        close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": batch[0]})
        frames.append(close)
        if i + chunk < len(symbols):
            time.sleep(pause)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    return out.loc[:, ~out.columns.duplicated()].sort_index()


def closes(
    name: str,
    symbols: list[str],
    start: str = YAHOO_START,
    refresh_days: int = 10,
    chunk: int = 100,
    pause: float = 1.0,
    cache_dir: Path = _DIR,
) -> tuple[pd.DataFrame, bool]:
    """Adjusted daily closes for ``symbols``.

    Returns:
        (panel, stale): ``stale`` is True when the download failed and the
        cached panel was returned unchanged.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}.pkl"
    cached = pd.read_pickle(path) if path.exists() else pd.DataFrame()

    missing = [s for s in symbols if s not in cached.columns]
    known = [s for s in symbols if s in cached.columns]
    parts = []
    if missing:
        logger.info("yahoo %s: full history for %d symbols", name, len(missing))
        parts.append(_download(missing, start, None, chunk, pause))
    if known:
        logger.info("yahoo %s: refresh %d symbols (%dd)", name, len(known), refresh_days)
        parts.append(_download(known, None, f"{refresh_days}d", chunk, pause))

    fresh = pd.concat([p for p in parts if not p.empty], axis=1) if any(not p.empty for p in parts) else pd.DataFrame()
    if fresh.empty:
        logger.error("yahoo %s: download returned nothing; using cache", name)
        return cached.reindex(columns=symbols), True

    # Splice: fresh values overwrite cached ones on overlapping dates.
    panel = fresh.combine_first(cached) if not cached.empty else fresh
    panel = panel.reindex(columns=symbols).sort_index()
    panel.to_pickle(path)
    return panel, False
