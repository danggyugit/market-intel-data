"""Offline tests with synthetic series (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mi.analytics import liquidity as liq
from mi.analytics.stats import rolling_percentile
from mi.analytics.macro import apply_transform, build_card, percentile_rank
from mi.collectors.fred import parse_csv
from mi.config import Series


def _series(freq: str, start: str = "2008-01-02", end: str = "2026-12-02", seed: int = 0, base: float = 1.0) -> pd.Series:
    idx = pd.date_range(start, end, freq=freq)
    rng = np.random.default_rng(seed)
    return pd.Series(base + np.cumsum(rng.normal(0, 0.01, len(idx))) * base, index=idx)


def _raw() -> dict[str, pd.Series]:
    return {
        "WALCL": _series("W-WED", seed=1, base=7e6),
        "WTREGEN": _series("W-WED", seed=2, base=7e5),
        "RRPONTSYD": _series("B", seed=3, base=100.0),
        "WRESBAL": _series("W-WED", seed=4, base=3e6),
        "M2SL": _series("MS", seed=5, base=2e4),
        "BAA10Y": _series("B", seed=6, base=2.0),
        "NFCI": _series("W-FRI", seed=7, base=0.0) - 0.3,
        "DTWEXBGS": _series("B", seed=8, base=110.0),
        "DFII10": _series("B", seed=9, base=1.5),
    }


def test_parse_csv_drops_missing() -> None:
    s = parse_csv("observation_date,DGS10\n2024-01-01,\n2024-01-02,3.9\n2024-01-03,.\n")
    assert list(s.values) == [3.9]


def test_yoy_transform() -> None:
    idx = pd.date_range("2020-01-01", periods=24, freq="MS")
    s = pd.Series(np.r_[np.full(12, 100.0), np.full(12, 103.0)], index=idx)
    out = apply_transform(s, Series("x", "X", "x", "inflation", "%", "M", "yoy"))
    assert out.iloc[-1] == pytest.approx(3.0)


def test_percentile_requires_long_history() -> None:
    short = _series("B", start="2024-01-01")
    assert percentile_rank(short) is None
    long = pd.Series(np.arange(3000.0), index=pd.date_range("2010-01-01", periods=3000, freq="B"))
    assert percentile_rank(long) == pytest.approx(100.0)


def test_build_card_fields() -> None:
    card = build_card(_series("B", base=4.0), Series("ust_10y", "DGS10", "10Y", "rates", "%", "D"), stale=False)
    assert {"value", "change", "change_1y", "pct_10y", "history"} <= card.keys()
    assert len(card["history"]) < 300  # daily thinned to weekly over 5y


def test_publication_lag_shifts_m2() -> None:
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-01", "2024-02-01"]))
    w = liq._weekly(s, "M2SL")
    assert w.index[0] >= pd.Timestamp("2024-01-01") + pd.Timedelta(days=56)


def test_rolling_percentile_bounds() -> None:
    s = pd.Series(np.arange(400.0))
    p = rolling_percentile(s, window=200, min_periods=50)
    assert p.iloc[:49].isna().all()
    assert p.dropna().between(0, 100).all()
    assert p.iloc[-1] == 100.0


def test_nfci_zscore_orientation() -> None:
    panel = pd.DataFrame({c.key: [0.0, -1.0, 1.0] for c in liq.COMPONENTS})
    scores = liq.score_panel(panel)
    assert scores["nfci"].iloc[0] == pytest.approx(50, abs=0.01)
    assert scores["nfci"].iloc[1] == pytest.approx(84.13, abs=0.05)  # looser than average
    assert scores["nfci"].iloc[2] == pytest.approx(15.87, abs=0.05)


def test_composite_renormalises_and_requires_coverage() -> None:
    keys = [c.key for c in liq.COMPONENTS]
    full = pd.DataFrame([[80.0] * len(keys)], columns=keys)
    assert liq.composite(full).iloc[0] == pytest.approx(80.0)
    sparse = full.copy()
    sparse.loc[0, keys[:4]] = np.nan  # drops 0.65 of weight
    assert np.isnan(liq.composite(sparse).iloc[0])


def test_build_liquidity_end_to_end() -> None:
    out = liq.build_liquidity(_raw())
    assert 0 <= out["score"] <= 100
    assert out["regime_label"]
    assert len(out["components"]) == len(liq.COMPONENTS)
    assert out["net_liquidity"]["history"]


# ── phase 2: markets / overheat ─────────────────────────────

from mi.analytics import overheat as oh  # noqa: E402
from mi.analytics.markets import period_returns  # noqa: E402


def test_period_returns_ytd() -> None:
    idx = pd.bdate_range("2025-12-01", "2026-02-27")
    s = pd.Series(100.0, index=idx)
    s.loc["2026-01-01":] = 110.0
    r = period_returns(s)
    assert r["ytd"] == pytest.approx(10.0)
    assert r["1d"] == pytest.approx(0.0)


def test_buffett_uses_only_released_quarters() -> None:
    spx = pd.Series(100.0, index=pd.bdate_range("2024-01-01", "2024-12-31"))
    spx.loc["2024-07-01":] = 120.0
    eq = pd.Series([50_000_000.0, 60_000_000.0], index=pd.to_datetime(["2024-01-01", "2024-04-01"]))
    gdp = pd.Series([25_000.0, 25_000.0], index=pd.to_datetime(["2024-01-01", "2024-04-01"]))
    b = oh.buffett_indicator(spx, eq, gdp)
    # Q2 (anchor Jun 30) is unpublished until mid-September: July still uses Q1 scaled by SPX.
    assert b.loc["2024-07-15"] == pytest.approx(50_000 / 25_000 * 100 * 1.2)
    # Q2 published by October; SPX is 20% above its Jun 30 anchor.
    assert b.loc["2024-10-01"] == pytest.approx(60_000 / 25_000 * 100 * 1.2)


def test_breadth_fraction() -> None:
    idx = pd.bdate_range("2020-01-01", periods=300)
    up = np.linspace(1, 2, 300)
    u = pd.DataFrame({f"S{i}": (up if i < 300 else up[::-1]) for i in range(400)}, index=idx)
    b = oh.breadth(u).dropna()
    assert b["above200"].iloc[-1] == pytest.approx(75.0)


def test_overheat_levels() -> None:
    assert oh.level(85)[1] == "극단적 과열"
    assert oh.level(50)[1] == "다소 뜨거움"
    assert oh.level(5)[1] == "공포"
