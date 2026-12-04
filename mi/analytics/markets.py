"""Market cards (indices, volatility, commodities, FX, sectors, style)."""

from __future__ import annotations

import pandas as pd

from mi.config import MARKET_GROUPS, MARKET_TICKERS
from mi.io import series_points

PERIODS = {"1d": 1, "1w": 5, "1m": 21, "3m": 63, "1y": 252}
HISTORY_YEARS = 5


def period_returns(s: pd.Series) -> dict[str, float | None]:
    """Percent change over trading-day lookbacks plus year-to-date."""
    s = s.dropna()
    out: dict[str, float | None] = {}
    for k, n in PERIODS.items():
        out[k] = round(float(s.iloc[-1] / s.iloc[-1 - n] - 1) * 100, 2) if len(s) > n else None
    prev_year = s.loc[: pd.Timestamp(year=s.index[-1].year - 1, month=12, day=31)]
    out["ytd"] = round(float(s.iloc[-1] / prev_year.iloc[-1] - 1) * 100, 2) if not prev_year.empty else None
    return out


def build_markets(closes: pd.DataFrame, stale: bool) -> dict:
    """Assemble ``data/markets.json`` from the market close panel."""
    groups: dict[str, list[dict]] = {g: [] for g in MARKET_GROUPS}
    for t in MARKET_TICKERS:
        s = closes[t.symbol].dropna() if t.symbol in closes else pd.Series(dtype=float)
        if s.empty:
            groups[t.group].append({"slug": t.slug, "symbol": t.symbol, "label": t.label, "error": "no data"})
            continue
        recent = s.loc[s.index[-1] - pd.DateOffset(years=HISTORY_YEARS):]
        groups[t.group].append({
            "slug": t.slug,
            "symbol": t.symbol,
            "label": t.label,
            "unit": t.unit,
            "date": s.index[-1],
            "value": round(float(s.iloc[-1]), 4),
            "returns": period_returns(s),
            "high_52w": round(float(s.iloc[-252:].max()), 4),
            "low_52w": round(float(s.iloc[-252:].min()), 4),
            "history": series_points(recent.resample("W-FRI").last().dropna()),
        })
    return {
        "stale": stale,
        "groups": [{"id": g, "label": MARKET_GROUPS[g], "cards": c} for g, c in groups.items() if c],
    }
