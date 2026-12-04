"""Yahoo Finance collector (yfinance) with an incremental local cache.

Runs on the MacBook: Yahoo rate-limits data-centre IPs (see stock-dashboard's
disabled cache-update workflow), so this must not move to GitHub Actions.

Cache: one pickle per *panel name* and field in ``.cache/yahoo/``
(e.g. ``universe.pkl`` for closes, ``extended.Volume.pkl``). Daily runs only
download the last ``refresh_days`` and splice them on, so a large universe is
a full download once and a small one after.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from mi.config import CACHE_DIR, YAHOO_START

logger = logging.getLogger(__name__)

_DIR = CACHE_DIR / "yahoo"


def _download(
    symbols: list[str],
    start: str | None,
    period: str | None,
    chunk: int,
    pause: float,
    fields: tuple[str, ...],
) -> dict[str, pd.DataFrame]:
    import yfinance as yf  # imported lazily: tests run without it

    frames: dict[str, list[pd.DataFrame]] = {f: [] for f in fields}
    for i in range(0, len(symbols), chunk):
        batch = symbols[i : i + chunk]
        df = pd.DataFrame()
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
        if df.empty:
            continue
        for f in fields:
            if isinstance(df.columns, pd.MultiIndex):
                frames[f].append(df[f])
            else:
                frames[f].append(df[[f]].rename(columns={f: batch[0]}))
        if i + chunk < len(symbols):
            time.sleep(pause)
    out: dict[str, pd.DataFrame] = {}
    for f, parts in frames.items():
        if not parts:
            out[f] = pd.DataFrame()
            continue
        p = pd.concat(parts, axis=1)
        p.index = pd.to_datetime(p.index).tz_localize(None).normalize()
        out[f] = p.loc[:, ~p.columns.duplicated()].sort_index()
    return out


def _cache_path(cache_dir: Path, name: str, field: str) -> Path:
    # Closes keep the bare name for backward compatibility with existing caches.
    return cache_dir / (f"{name}.pkl" if field == "Close" else f"{name}.{field}.pkl")


def panels(
    name: str,
    symbols: list[str],
    start: str = YAHOO_START,
    fields: tuple[str, ...] = ("Close",),
    refresh_days: int = 10,
    chunk: int = 100,
    pause: float = 1.0,
    cache_dir: Path = _DIR,
) -> tuple[dict[str, pd.DataFrame], bool]:
    """Daily panels (dates × symbols) for each requested OHLCV field.

    Returns:
        (panels by field, stale): ``stale`` is True when the download failed
        and the cached panels were returned unchanged.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = {
        f: (pd.read_pickle(p) if (p := _cache_path(cache_dir, name, f)).exists() else pd.DataFrame())
        for f in fields
    }
    # A symbol is "known" only if every requested field has it cached.
    known_set = set(symbols)
    for f in fields:
        known_set &= set(cached[f].columns)
    missing = [s for s in symbols if s not in known_set]
    known = [s for s in symbols if s in known_set]

    parts: list[dict[str, pd.DataFrame]] = []
    if missing:
        logger.info("yahoo %s: full history for %d symbols", name, len(missing))
        parts.append(_download(missing, start, None, chunk, pause, fields))
    if known:
        logger.info("yahoo %s: refresh %d symbols (%dd)", name, len(known), refresh_days)
        parts.append(_download(known, None, f"{refresh_days}d", chunk, pause, fields))

    out: dict[str, pd.DataFrame] = {}
    got_any = False
    for f in fields:
        fresh_parts = [p[f] for p in parts if not p[f].empty]
        if not fresh_parts:
            out[f] = cached[f].reindex(columns=symbols)
            continue
        got_any = True
        fresh = pd.concat(fresh_parts, axis=1)
        fresh = fresh.loc[:, ~fresh.columns.duplicated()]
        # Splice: fresh values overwrite cached ones on overlapping dates.
        panel = fresh.combine_first(cached[f]) if not cached[f].empty else fresh
        panel = panel.reindex(columns=symbols).sort_index()
        panel.to_pickle(_cache_path(cache_dir, name, f))
        out[f] = panel
    if not got_any:
        logger.error("yahoo %s: download returned nothing; using cache", name)
    return out, not got_any


def closes(name: str, symbols: list[str], start: str = YAHOO_START, **kw) -> tuple[pd.DataFrame, bool]:
    """Adjusted daily closes for ``symbols`` (see :func:`panels`)."""
    p, stale = panels(name, symbols, start=start, fields=("Close",), **kw)
    return p["Close"], stale
