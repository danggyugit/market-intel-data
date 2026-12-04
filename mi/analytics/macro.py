"""Macro dashboard cards: latest value, changes, 10-year percentile, history."""

from __future__ import annotations

import pandas as pd

from mi.config import CATEGORIES, FRED_SERIES, Series
from mi.io import series_points

HISTORY_YEARS = 5


def apply_transform(s: pd.Series, spec: Series) -> pd.Series:
    """Turn a raw FRED series into the displayed quantity."""
    if spec.transform == "level":
        return s
    if spec.transform == "yoy":
        periods = {"M": 12, "Q": 4, "W": 52}.get(spec.freq)
        if periods is None:
            raise ValueError(f"yoy not supported for freq {spec.freq}")
        return s.pct_change(periods, fill_method=None) * 100
    if spec.transform == "diff":
        return s.diff()
    if spec.transform == "ma30":
        return s.rolling(30, min_periods=20).mean()
    raise ValueError(f"unknown transform {spec.transform}")


def _value_asof(s: pd.Series, when: pd.Timestamp) -> float | None:
    sub = s.loc[:when]
    return None if sub.empty else float(sub.iloc[-1])


def percentile_rank(s: pd.Series, years: int = 10, min_years: int = 5) -> float | None:
    """Percentile (0-100) of the latest value within the trailing window.

    Returns None when the series covers less than ``min_years`` (e.g. FRED
    serves only ~3 years of ICE high-yield spreads) — a rank over a short
    window would be mislabelled as a 10-year percentile.
    """
    s = s.dropna()
    if s.empty or s.index[-1] - s.index[0] < pd.Timedelta(days=365 * min_years):
        return None
    window = s.loc[s.index[-1] - pd.DateOffset(years=years):]
    if len(window) < 10:
        return None
    return float((window <= window.iloc[-1]).mean() * 100)


def _compact_history(s: pd.Series, freq: str) -> pd.Series:
    """Trailing HISTORY_YEARS, daily series thinned to weekly closes."""
    s = s.dropna()
    if s.empty:
        return s
    s = s.loc[s.index[-1] - pd.DateOffset(years=HISTORY_YEARS):]
    if freq == "D":
        s = s.resample("W-FRI").last().dropna()
    return s


def build_card(raw: pd.Series, spec: Series, stale: bool) -> dict:
    """Build one dashboard card for ``spec`` from its raw FRED series."""
    s = apply_transform(raw, spec).dropna()
    if s.empty:
        return {"slug": spec.slug, "label": spec.label, "error": "no data", "stale": True}
    last_date = s.index[-1]
    latest = float(s.iloc[-1])
    prev = float(s.iloc[-2]) if len(s) > 1 else None
    year_ago = _value_asof(s, last_date - pd.DateOffset(years=1))
    return {
        "slug": spec.slug,
        "fred_id": spec.fred_id,
        "label": spec.label,
        "unit": spec.unit,
        "freq": spec.freq,
        "higher_is": spec.higher_is,
        "date": last_date,
        "value": round(latest, 4),
        "prev": None if prev is None else round(prev, 4),
        "change": None if prev is None else round(latest - prev, 4),
        "change_1y": None if year_ago is None else round(latest - year_ago, 4),
        "pct_10y": None if (p := percentile_rank(s)) is None else round(p, 1),
        "stale": stale,
        "history": series_points(_compact_history(s, spec.freq)),
    }


def build_macro(raw: dict[str, pd.Series], stale: dict[str, bool]) -> dict:
    """Group cards by category for ``data/macro.json``."""
    groups: dict[str, list[dict]] = {k: [] for k in CATEGORIES}
    for spec in FRED_SERIES:
        series = raw.get(spec.fred_id)
        if series is None:
            groups[spec.category].append(
                {"slug": spec.slug, "label": spec.label, "error": "fetch failed", "stale": True}
            )
            continue
        groups[spec.category].append(build_card(series, spec, stale.get(spec.fred_id, True)))
    return {
        "categories": [
            {"id": cid, "label": CATEGORIES[cid], "cards": cards}
            for cid, cards in groups.items()
            if cards
        ]
    }
