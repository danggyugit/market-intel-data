"""Regime / analog tests on synthetic data (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mi.analytics import analogs as A


def _weekly_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2005-01-07", periods=n, freq="W-FRI")


def test_distance_zero_to_itself_and_groups_weighted_equally():
    idx = _weekly_index(3)
    z = pd.DataFrame(0.0, index=idx, columns=A.FEATURE_KEYS)
    # Row 1: one market feature off by 2. Row 2: one inflation feature off by 2.
    z.iloc[1, A.FEATURE_KEYS.index("vix")] = 2.0
    z.iloc[2, A.FEATURE_KEYS.index("core_cpi")] = 2.0
    d = A.distances(z, z.iloc[0])
    assert d.iloc[0] == 0
    n_market = sum(f.group == "market" for f in A.FEATURES)
    n_infl = sum(f.group == "inflation" for f in A.FEATURES)
    n_groups = len(A.GROUPS)
    assert np.isclose(d.iloc[1], np.sqrt(4 / n_market / n_groups))
    assert np.isclose(d.iloc[2], np.sqrt(4 / n_infl / n_groups))
    # Fewer features in the group → each one weighs more.
    assert d.iloc[2] > d.iloc[1]


def test_distance_needs_enough_features():
    idx = _weekly_index(2)
    z = pd.DataFrame(0.0, index=idx, columns=A.FEATURE_KEYS)
    z.iloc[1, : len(A.FEATURE_KEYS) // 2] = np.nan
    d = A.distances(z, z.iloc[0])
    assert np.isnan(d.iloc[1])


def test_pick_episodes_respects_gap():
    idx = _weekly_index(200)
    dist = pd.Series(np.arange(200, dtype=float), index=idx)   # nearest = earliest
    eps = A.pick_episodes(dist, n=4, gap=26)
    assert eps[0] == idx[0]
    gaps = np.diff([e.value for e in sorted(eps)]) / 1e9 / 86400 / 7
    assert len(eps) == 4 and (gaps >= 26).all()


def test_robust_z_uses_only_past_when_asked():
    idx = _weekly_index(10)
    x = pd.DataFrame({"a": [0, 1, 2, 3, 4, 100, 100, 100, 100, 100.0]}, index=idx)
    z_all = A.robust_z(x)
    z_past = A.robust_z(x, upto=idx[4])
    assert z_past.loc[idx[2], "a"] == 0           # median of first 5 = 2
    assert z_all.loc[idx[2], "a"] != 0


def test_released_shifts_by_publication_lag():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-01", "2024-02-01"]))
    w = A._released(s, "CPILFESL")
    # January CPI (dated 01-01) is published ~Feb 14: not known on Friday Feb 9.
    assert np.isnan(w.get(pd.Timestamp("2024-02-09"), np.nan))
    assert w.loc[pd.Timestamp("2024-02-16")] == 1.0


def test_score_stocks_ranks_consistent_winner_over_one_lucky_episode():
    eps = list(_weekly_index(6))
    rng = np.random.default_rng(0)
    fwd = pd.DataFrame(rng.normal(0, 5, (6, 50)), index=eps, columns=[f"S{i}" for i in range(50)])
    fwd["STEADY"] = 15.0                     # beats everyone every time
    fwd["LOTTO"] = [500, -20, -20, -20, -20, -20]   # one huge episode
    bench = pd.Series(0.0, index=eps)
    ind = pd.DataFrame({"X": 0.0}, index=eps)
    sc = A.score_stocks(eps, fwd, bench, ind, {})
    assert sc.loc["STEADY", "score"] > sc.loc["LOTTO", "score"]
    assert sc["score"].idxmax() == "STEADY"


def test_quadrant_labels():
    assert A._quad(1.0, -1.0)[0] == "goldilocks"
    assert A._quad(-0.5, 0.5)[0] == "stagflation"
    assert A._quad(np.nan, 1.0) is None


def _synthetic_inputs(n_days: int = 22 * 252):
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2005-01-03", periods=n_days)
    def walk(vol=0.01, drift=0.0003):
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(drift, vol, n_days))), index=days)
    mk = pd.DataFrame({sym: walk() for _, sym, _, _ in A.ASSETS})
    mk["^VIX"] = 15 + rng.gamma(2, 2, n_days)
    months = pd.date_range("2004-01-01", days[-1], freq="MS")
    weeks = pd.date_range("2004-01-02", days[-1], freq="W-FRI")
    fred = {
        "UNRATE": pd.Series(5 + np.cumsum(rng.normal(0, 0.1, len(months))), index=months),
        "PAYEMS": pd.Series(130000 + np.cumsum(rng.normal(100, 50, len(months))), index=months),
        "INDPRO": pd.Series(100 + np.cumsum(rng.normal(0.1, 0.5, len(months))), index=months),
        "CPILFESL": pd.Series(200 * np.exp(np.cumsum(rng.normal(0.002, 0.001, len(months)))), index=months),
        "M2SL": pd.Series(6000 * np.exp(np.cumsum(rng.normal(0.005, 0.002, len(months)))), index=months),
        "ICSA": pd.Series(300000 + rng.normal(0, 20000, len(weeks)), index=weeks),
        "NFCI": pd.Series(rng.normal(0, 0.5, len(weeks)), index=weeks),
    }
    for k, base in {"T10YIE": 2, "DFF": 2, "DGS10": 3.5, "T10Y3M": 1, "DFII10": 1, "BAA10Y": 2,
                    "USEPUINDXD": 100}.items():
        fred[k] = pd.Series(np.abs(base + np.cumsum(rng.normal(0, 0.02, n_days))), index=days)
    stocks = pd.DataFrame({f"S{i}": walk(0.02) for i in range(40)})
    members = [{"ticker": f"S{i}", "yahoo": f"S{i}", "name": f"Stock {i}", "sector": "Tech",
                "industry": f"Ind{i % 4}"} for i in range(40)]
    return mk, fred, stocks, members


def test_build_regime_end_to_end():
    mk, fred, stocks, members = _synthetic_inputs()
    out = A.build_regime(mk, fred, None, None, None, core_close=stocks, members=members, validate=True)
    assert pd.Timestamp(out["asof"]) >= mk.index[-1] - pd.Timedelta(days=7)
    assert len(out["episodes"]) == A.N_EPISODES
    last_allowed = pd.Timestamp(out["asof"]) - pd.Timedelta(weeks=A.EXCLUDE_RECENT)
    assert all(pd.Timestamp(e["date"]) <= last_allowed for e in out["episodes"])
    assert {a["key"] for a in out["assets"]} >= {"spx", "XLK", "gold"}
    assert len(out["industries"]) == 4
    assert out["picks"] and out["avoid"]
    v = out["validation"]
    assert v["tests"] > 100 and len(v["variants"]) == 3
    # Random data: no real skill should show up.
    assert abs(v["sector_ic"]["mean"]) < 0.15


def test_distance_can_use_feature_subset():
    idx = _weekly_index(2)
    z = pd.DataFrame(0.0, index=idx, columns=A.FEATURE_KEYS)
    z.iloc[1, A.FEATURE_KEYS.index("tech_dd")] = 3.0     # only a leadership feature differs
    assert A.distances(z, z.iloc[0]).iloc[1] > 0
    assert A.distances(z, z.iloc[0], A.MACRO_KEYS).iloc[1] == 0
    assert len(A.MACRO_KEYS) == 26 and set(A.LEADERSHIP_KEYS) <= set(A.FEATURE_KEYS)


def test_semis_index_needs_members():
    days = pd.bdate_range("2020-01-01", periods=400)
    close = pd.DataFrame({f"C{i}": np.linspace(10, 20 + i, 400) for i in range(6)}, index=days)
    members = [{"ticker": f"C{i}", "yahoo": f"C{i}", "sub_industry": "Semiconductors"} for i in range(6)]
    s = A.semis_index(close, members)
    assert s is not None and s.dropna().iloc[-1] > 1.5
    assert A.semis_index(close, members[:3]) is None
    assert A.semis_index(None, members) is None


def test_build_regime_reports_recent_and_feature_sets():
    mk, fred, stocks, members = _synthetic_inputs()
    for i in range(6):   # add a semiconductor industry so the semis features exist
        members[i]["industry"] = "Semiconductors"
    out = A.build_regime(mk, fred, None, None, None, core_close=stocks, members=members, validate=True)
    keys = {f["key"] for f in out["features"] if f["value"] is not None}
    assert {"tech_rel_6m", "growth_value_6m", "semis_6m", "semis_dd"} <= keys
    r = out["recent"]
    assert {a["key"] for a in r["assets"]} >= {"spx", "XLK", "value"}
    assert r["industries_top"] and r["semis"]["peak_date"]
    labels = [fs["label"] for fs in out["validation"]["feature_sets"]]
    assert len(labels) == 2 and "이전" in labels[0]
