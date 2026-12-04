"""Ontology tests on synthetic data with known betas (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mi.analytics import ontology as onto


def _world(weeks: int = 140, seed: int = 1):
    """Daily closes where stock A loads on oil, B on rates, C copies A's residual."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=weeks * 5)
    def walk(vol):
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, vol, len(days)))), index=days)
    mk = pd.DataFrame({f.symbol: walk(0.01) for f in onto.FACTORS if f.source == "yahoo"})
    for etf in onto.SECTOR_ETFS.values():
        mk[etf] = walk(0.01)
    fred = {"DGS10": pd.Series(4 + np.cumsum(rng.normal(0, 0.03, len(days))), index=days),
            "BAA10Y": pd.Series(2 + np.cumsum(rng.normal(0, 0.01, len(days))), index=days)}

    fx = onto.factor_returns(mk, fred)
    w = fx.index
    noise = lambda s=1.0: pd.Series(rng.normal(0, s, len(w)), index=w)  # noqa: E731
    shared = noise(2.0)
    rets = pd.DataFrame({
        "AAA": 1.0 * fx["market"] + 0.5 * fx["oil"] + shared + noise(0.5),
        "BBB": 0.8 * fx["market"] - 0.05 * fx["ust10y"] + noise(),
        "CCC": 1.2 * fx["market"] + shared + noise(0.5),
    }).fillna(0)
    close = (1 + rets / 100).cumprod() * 50
    members = [
        {"ticker": "AAA", "yahoo": "AAA", "name": "A", "tier": "core", "index": "sp500",
         "sector": "Energy", "industry": "Oil & Gas"},
        {"ticker": "BBB", "yahoo": "BBB", "name": "B", "tier": "core", "index": "sp400",
         "sector": "Real Estate", "industry": "REITs"},
        {"ticker": "CCC", "yahoo": "CCC", "name": "C", "tier": "extended", "index": None,
         "sector": "Energy", "industry": "Oil & Gas"},
    ]
    return mk, fred, members, close


def test_regress_recovers_known_betas():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    y = pd.DataFrame({"y": 2 * x["a"] - 1 * x["b"] + rng.normal(0, 0.1, 200)})
    r = onto.regress(y, x)
    assert abs(r["beta"].at["y", "a"] - 2) < 0.05
    assert abs(r["beta"].at["y", "b"] + 1) < 0.05
    assert r["t"].at["y", "a"] > 50 and r["r2"]["y"] > 0.99


def test_regress_skips_short_history():
    x = pd.DataFrame({"a": np.arange(50.0)})
    y = pd.DataFrame({"y": np.arange(50.0)})
    assert onto.regress(y, x)["beta"].empty


def test_factor_returns_units():
    days = pd.bdate_range("2024-01-01", periods=15)
    mk = pd.DataFrame({f.symbol: 100.0 for f in onto.FACTORS if f.source == "yahoo"}, index=days)
    mk.loc[days[5]:, "CL=F"] = 110.0
    fred = {"DGS10": pd.Series(4.0, index=days), "BAA10Y": pd.Series(2.0, index=days)}
    fred["DGS10"].loc[days[5]:] = 4.25
    fx = onto.factor_returns(mk, fred)
    assert round(fx["oil"].max(), 6) == 10.0    # +10 %
    assert round(fx["ust10y"].max(), 6) == 25.0  # +25 bp


def test_build_ontology_shape_and_signal():
    mk, fred, members, close = _world()
    out = onto.build_ontology(mk, fred, members, close)
    g, ex = out["graph"], out["exposures"]
    types = {n["type"] for n in g["nodes"]}
    assert types == {"Factor", "Sector", "Index", "Industry"}  # stocks live in universe/exposures
    assert g["node_count"] == len(g["nodes"]) and g["edge_count"] == len(g["edges"])
    assert any(e["type"] == "PART_OF" and e["s"] == "industry:Oil & Gas" for e in g["edges"])

    keys = [f["key"] for f in ex["factors"]]
    rows = {r["ticker"]: r for r in ex["stocks"]}
    a = rows["AAA"]
    assert abs(a["beta"][keys.index("oil")] - 0.5) < 0.1
    assert a["t"][keys.index("oil")] >= onto.T_SIGNIFICANT
    b = rows["BBB"]
    assert b["beta"][keys.index("ust10y")] < 0
    # A and C share a non-market shock → market-neutral peers.
    assert ["CCC", rows["AAA"]["peers"][0][1]] == rows["AAA"]["peers"][0]
    assert "peers" not in rows["BBB"]
    assert {s["etf"] for s in ex["sectors"]} == {"XLE", "XLRE"}
