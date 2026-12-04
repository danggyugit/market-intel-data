"""Market ontology: nodes, edges and macro-factor sensitivities.

Node types
    Factor    macro drivers (10Y yield, dollar, oil, copper, gold, credit
              spread) + the market itself
    Sector    11 GICS sectors
    Industry  GICS sub-industry (core) or SEC SIC description (extended)
    Stock     every member of the two-tier universe (attributes in universe.json)
    Index     S&P 500 / 400 / 600

Edge types
    PART_OF         Industry → Sector
    BELONGS_TO      Stock → Industry
    MEMBER_OF       Stock → Index
    SENSITIVE_TO    Sector/Stock → Factor   (regression beta, t-stat)
    MOVES_WITH      Stock ↔ Stock           (market-neutral return correlation)

Sensitivities come from a weekly regression over the trailing two years:

    r_i = a + b_mkt·r_SPX + Σ_k b_k·Δfactor_k + e

so factor betas are *net of the market*: "if oil rises 10% with the market
flat, energy moves +b·10%". The shock simulator on the web page applies
exactly this: Σ b·shock.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEK = "W-FRI"
WINDOW_WEEKS = 104
MIN_WEEKS = 78
T_SIGNIFICANT = 2.0
PEERS = 5
PEER_MIN_CORR = 0.35


@dataclass(frozen=True)
class Factor:
    """A macro factor used in the regressions."""

    key: str
    label: str
    source: str          # "yahoo" or "fred"
    symbol: str
    change: str          # "pct" (% change) or "bp" (level change in basis points)
    shock_unit: str      # how the web simulator labels a shock
    desc: str


FACTORS: tuple[Factor, ...] = (
    Factor("market", "S&P 500", "yahoo", "^GSPC", "pct", "%", "시장 전체 (베타)"),
    Factor("ust10y", "미 국채 10년 금리", "fred", "DGS10", "bp", "bp", "장기 금리 변화"),
    Factor("dollar", "달러 인덱스", "yahoo", "DX-Y.NYB", "pct", "%", "달러 강세/약세"),
    Factor("oil", "WTI 원유", "yahoo", "CL=F", "pct", "%", "유가"),
    Factor("copper", "구리", "yahoo", "HG=F", "pct", "%", "경기 민감 원자재"),
    Factor("gold", "금", "yahoo", "GC=F", "pct", "%", "안전자산·실질금리"),
    Factor("credit", "회사채 스프레드", "fred", "BAA10Y", "bp", "bp", "신용 위험"),
)
# Breakeven inflation was tried and dropped: it is nearly collinear with the
# 10-year yield over weekly changes, which made both betas unstable.

SECTOR_ETFS = {
    "Information Technology": "XLK", "Communication Services": "XLC",
    "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Financials": "XLF",
    "Health Care": "XLV", "Industrials": "XLI", "Energy": "XLE", "Materials": "XLB",
    "Utilities": "XLU", "Real Estate": "XLRE",
}
INDEX_LABELS = {"sp500": "S&P 500", "sp400": "S&P 400", "sp600": "S&P 600"}


def factor_returns(mk: pd.DataFrame, fred: dict[str, pd.Series]) -> pd.DataFrame:
    """Weekly factor moves (% for prices, basis points for rates/spreads)."""
    cols = {}
    for f in FACTORS:
        s = mk[f.symbol] if f.source == "yahoo" else fred[f.symbol]
        w = s.dropna().resample(WEEK).last()
        cols[f.key] = w.pct_change(fill_method=None) * 100 if f.change == "pct" else w.diff() * 100
    return pd.DataFrame(cols)


def weekly_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Weekly % returns from daily closes."""
    return close.resample(WEEK).last().pct_change(fill_method=None) * 100


def regress(y: pd.DataFrame, x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """OLS of each column of ``y`` on ``x`` (+ intercept) over shared valid weeks.

    Returns:
        ``beta`` and ``t`` frames (index = y columns, columns = x columns) and
        ``r2`` / ``n`` series.
    """
    x = x.dropna()
    y = y.reindex(x.index)
    X = np.column_stack([np.ones(len(x)), x.to_numpy()])
    k = X.shape[1]
    betas, tstats, r2s, ns = {}, {}, {}, {}
    for col in y.columns:
        yv = y[col].to_numpy()
        ok = ~np.isnan(yv)
        n = int(ok.sum())
        if n < MIN_WEEKS:
            continue
        Xo, yo = X[ok], yv[ok]
        coef, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
        resid = yo - Xo @ coef
        dof = max(n - k, 1)
        sigma2 = float(resid @ resid) / dof
        try:
            cov = sigma2 * np.linalg.inv(Xo.T @ Xo)
            se = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
        except np.linalg.LinAlgError:
            continue
        betas[col] = coef[1:]
        tstats[col] = coef[1:] / se[1:]
        ss_tot = float(((yo - yo.mean()) ** 2).sum()) or np.nan
        r2s[col] = 1 - float(resid @ resid) / ss_tot
        ns[col] = n
    cols = list(x.columns)
    return {
        "beta": pd.DataFrame(betas, index=cols).T,
        "t": pd.DataFrame(tstats, index=cols).T,
        "r2": pd.Series(r2s),
        "n": pd.Series(ns),
    }


def market_neutral_peers(rets: pd.DataFrame, market: pd.Series) -> dict[str, list[tuple[str, float]]]:
    """Top correlated stocks after removing each stock's market beta."""
    r = rets.reindex(market.index)
    m = market.to_numpy()
    resid = {}
    for col in r.columns:
        y = r[col].to_numpy()
        ok = ~np.isnan(y) & ~np.isnan(m)
        if ok.sum() < MIN_WEEKS:
            continue
        b = np.polyfit(m[ok], y[ok], 1)
        e = np.full(len(y), np.nan)
        e[ok] = y[ok] - np.polyval(b, m[ok])
        resid[col] = e
    if not resid:
        return {}
    E = pd.DataFrame(resid, index=r.index)
    C = E.corr(min_periods=MIN_WEEKS).to_numpy(copy=True)
    np.fill_diagonal(C, np.nan)
    names = list(E.columns)
    out: dict[str, list[tuple[str, float]]] = {}
    for i, name in enumerate(names):
        row = C[i]
        order = np.argsort(-np.nan_to_num(row, nan=-1))[:PEERS]
        peers = [(names[j], float(row[j])) for j in order if not np.isnan(row[j]) and row[j] >= PEER_MIN_CORR]
        if peers:
            out[name] = peers
    return out


def build_ontology(
    mk: pd.DataFrame,
    fred: dict[str, pd.Series],
    members: list[dict],
    close: pd.DataFrame,
) -> dict[str, dict]:
    """Return {"graph": ..., "exposures": ...} payloads for data/ontology/."""
    fx = factor_returns(mk, fred)
    end = fx.dropna().index[-1]
    fx = fx.loc[:end].iloc[-WINDOW_WEEKS:]

    # Sector sensitivities from sector ETFs (clean, liquid, long history).
    etf = weekly_returns(mk[[s for s in SECTOR_ETFS.values() if s in mk.columns]])
    sec = regress(etf, fx)

    # Stock sensitivities.
    sym_of = {m["ticker"]: m["yahoo"] if "yahoo" in m else m["ticker"].replace(".", "-") for m in members}
    rets = weekly_returns(close).loc[:end]
    stk = regress(rets, fx)
    peers = market_neutral_peers(rets.loc[fx.index], fx["market"])

    factor_keys = [f.key for f in FACTORS]

    # ── nodes ──
    nodes: list[dict] = []
    for f in FACTORS:
        nodes.append({"id": f"factor:{f.key}", "type": "Factor", "label": f.label, "desc": f.desc,
                      "unit": f.shock_unit})
    sectors = sorted({m["sector"] for m in members if m.get("sector") and m["sector"] != "Unclassified"})
    for s in sectors:
        nodes.append({"id": f"sector:{s}", "type": "Sector", "label": s, "etf": SECTOR_ETFS.get(s)})
    for k, v in INDEX_LABELS.items():
        nodes.append({"id": f"index:{k}", "type": "Index", "label": v})
    industries: dict[str, str] = {}
    for m in members:
        if m.get("industry") and m.get("sector") in sectors:
            industries.setdefault(m["industry"], m["sector"])
    for ind, s in sorted(industries.items()):
        nodes.append({"id": f"industry:{ind}", "type": "Industry", "label": ind, "sector": s})

    # ── edges ──
    edges: list[dict] = []
    for ind, s in industries.items():
        edges.append({"s": f"industry:{ind}", "t": f"sector:{s}", "type": "PART_OF"})
    for s in sectors:
        etf_sym = SECTOR_ETFS.get(s)
        if etf_sym not in sec["beta"].index:
            continue
        for fk in factor_keys:
            b, t = float(sec["beta"].at[etf_sym, fk]), float(sec["t"].at[etf_sym, fk])
            edges.append({"s": f"sector:{s}", "t": f"factor:{fk}", "type": "SENSITIVE_TO",
                          "beta": round(b, 3), "tstat": round(t, 2), "sig": abs(t) >= T_SIGNIFICANT})

    # Stocks are not graph nodes in graph.json: universe.json already carries
    # their name/sector/industry/index (BELONGS_TO, MEMBER_OF), and per-stock
    # betas + peers live in exposures.json. The web page joins them, which keeps
    # every file well under the JSON size budget.
    ticker_of = {sym: t for t, sym in sym_of.items()}
    stocks: list[dict] = []
    for m in members:
        sym = sym_of[m["ticker"]]
        row: dict = {"ticker": m["ticker"]}
        if sym in stk["beta"].index:
            b, t = stk["beta"].loc[sym], stk["t"].loc[sym]
            row["beta"] = [round(float(b[fk]), 3) for fk in factor_keys]
            row["t"] = [round(float(t[fk]), 1) for fk in factor_keys]
            row["r2"] = round(float(stk["r2"].get(sym, np.nan)), 3)
        p = [[ticker_of[ps], round(c, 2)] for ps, c in peers.get(sym, []) if ps in ticker_of]
        if p:
            row["peers"] = p
        if len(row) > 1:
            stocks.append(row)

    sector_exposure = [
        {"sector": s, "etf": SECTOR_ETFS[s],
         "beta": [round(float(sec["beta"].at[SECTOR_ETFS[s], fk]), 3) for fk in factor_keys],
         "t": [round(float(sec["t"].at[SECTOR_ETFS[s], fk]), 1) for fk in factor_keys],
         "r2": round(float(sec["r2"].get(SECTOR_ETFS[s], np.nan)), 3)}
        for s in sectors if SECTOR_ETFS.get(s) in sec["beta"].index
    ]

    window = {"start": fx.index[0], "end": end, "weeks": len(fx)}
    factors = [{"key": f.key, "label": f.label, "unit": f.shock_unit, "desc": f.desc} for f in FACTORS]
    return {
        "graph": {"window": window, "factors": factors, "node_count": len(nodes), "edge_count": len(edges),
                  "nodes": nodes, "edges": edges},
        "exposures": {"window": window, "factors": factors, "sectors": sector_exposure, "stocks": stocks,
                      "t_significant": T_SIGNIFICANT,
                      "method": "최근 2년 주간 수익률을 S&P 500과 매크로 요인 변화에 동시 회귀. 요인 베타는 시장 영향을 뺀 순수 민감도. "
                                "|t| ≥ 2인 관계만 그래프 연결선으로 표시. peers는 시장 베타를 제거한 잔차 수익률 상관 상위 종목."},
    }
