"""Ontology v2 tests on synthetic data with known structure (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mi.analytics import ontology as onto
from mi.analytics.channels import channels_for
from mi.analytics.factors import FACTORS, factor_panel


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
    assert onto.regress(pd.DataFrame({"y": np.arange(50.0)}), x)["beta"].empty


def test_total_beta_includes_indirect_effect():
    """y loads only on the market; oil moves the market → total oil beta ≠ 0."""
    rng = np.random.default_rng(1)
    oil = rng.normal(0, 5, 300)
    market = -0.2 * oil + rng.normal(0, 2, 300)
    x = pd.DataFrame({"market": market, "oil": oil})
    y = pd.DataFrame({"tech": 1.5 * market + rng.normal(0, 0.5, 300)})
    direct = onto.regress(y, x)["beta"].at["tech", "oil"]
    total = onto.total_betas(y, x).at["tech", "oil"]
    assert abs(direct) < 0.03
    assert abs(total - (-0.3)) < 0.05


def test_conditional_moves_follow_covariance():
    cov = np.array([[4.0, -2.0], [-2.0, 25.0]])  # market, oil
    m = onto.conditional_moves(cov, ["market", "oil"], {"oil": 10})
    assert m["oil"] == 10
    assert abs(m["market"] - (-2.0 / 25.0 * 10)) < 1e-9


def test_shrunk_cov_is_psd_with_missing_pairs():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(60, 3)), columns=list("abc"))
    df.loc[:40, "c"] = np.nan  # short history column
    w = np.linalg.eigvalsh(onto.shrunk_cov(df, 0.2))
    assert (w > 0).all()


def test_classify_statuses():
    oil_air = channels_for("oil", "industry", "Passenger Airlines")
    assert oil_air and oil_air[0].sign == -1
    assert onto.classify(-0.4, -7, True, oil_air)[0] == "verified"
    assert onto.classify(+0.4, 7, True, oil_air)[0] == "contrary"
    assert onto.classify(-0.01, -0.5, True, oil_air)[0] == "theory"
    assert onto.classify(0.2, 4, True, [])[0] == "statistical"
    assert onto.classify(0.2, 4, False, [])[0] is None          # unstable across halves
    assert onto.classify(0.6, 8, True, [], factor="value")[0] == "style"


def test_channel_sector_vs_industry_matching():
    assert channels_for("oil", "sector", "Energy")
    assert not channels_for("oil", "sector", "Oil & Gas Drilling")
    assert channels_for("gold", "industry", "Gold")


def _world(weeks: int = 190, seed: int = 3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=weeks * 5)

    def walk(vol: float) -> pd.Series:
        return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, vol, len(days)))), index=days)

    syms = ["^GSPC", "^VIX", "CL=F", "NG=F", "HG=F", "GC=F", "DX-Y.NYB", "BTC-USD", "^RUT", "IVE", "IVW", "MTUM", "SPY"]
    mk = pd.DataFrame({s: walk(0.01) for s in syms})
    mk["^VIX"] = 15 + rng.normal(0, 2, len(days)).cumsum() * 0.1
    for etf in onto.SECTOR_ETFS.values():
        mk[etf] = walk(0.01)
    lvl = lambda base, v: pd.Series(base + np.cumsum(rng.normal(0, v, len(days))), index=days)  # noqa: E731
    fred = {"DGS2": lvl(4, 0.03), "DFII10": lvl(2, 0.03), "T10YIE": lvl(2.3, 0.02), "BAMLH0A0HYM2": lvl(3, 0.03)}
    gpr = pd.Series(np.exp(np.log(100) + np.cumsum(rng.normal(0, 0.05, len(days)))), index=days)
    fx = factor_panel(mk, fred, gpr)

    w = fx.index
    noise = lambda s=1.0: pd.Series(rng.normal(0, s, len(w)), index=w)  # noqa: E731
    shared = noise(2.0)
    rets = {}
    # Airlines: 3 members loading negatively on oil.
    for t in ["AL1", "AL2", "AL3"]:
        rets[t] = fx["market"] - 0.4 * fx["oil"] + shared + noise(0.5)
    rets["TEC"] = 1.3 * fx["market"] + noise()
    close = (1 + pd.DataFrame(rets).fillna(0) / 100).cumprod() * 50
    close = close.reindex(days, method="ffill").bfill()
    members = [{"ticker": t, "name": t, "tier": "core", "index": "sp500", "sector": "Industrials",
                "industry": "Passenger Airlines"} for t in ["AL1", "AL2", "AL3"]]
    members.append({"ticker": "TEC", "name": "T", "tier": "extended", "index": None,
                    "sector": "Information Technology", "industry": "Application Software"})
    return mk, fx, members, close


def test_factor_panel_has_all_factors():
    _, fx, _, _ = _world(weeks=60)
    assert list(fx.columns) == [f.key for f in FACTORS]


def test_build_ontology_end_to_end():
    mk, fx, members, close = _world()
    out = onto.build_ontology(mk, fx, members, close)
    g, ex, fa, st = out["graph"], out["exposures"], out["factors"], out["stocks"]
    assert {n["type"] for n in g["nodes"]} == {"Factor", "Sector", "Index", "Industry"}
    airline = [e for e in g["edges"] if e["s"] == "industry:Passenger Airlines" and e["t"] == "factor:oil"]
    assert airline and airline[0]["status"] == "verified" and airline[0]["beta"] < -0.3
    assert [i["industry"] for i in ex["industries"]] == ["Passenger Airlines"]
    assert set(fa["regimes"]) >= {"long", "recent"}
    n = len(fa["factors"])
    assert all(len(r) == n for r in fa["regimes"]["long"]["cov"])
    assert fa["episodes"] and all(len(e["factors"]) == n for e in fa["episodes"])
    rows = {r["ticker"]: r for r in st["stocks"]}
    assert rows["AL1"]["peers"][0][0] in {"AL2", "AL3"}
    assert "peers" not in rows["TEC"]
