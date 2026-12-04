"""Market ontology v2: factors → sectors → industries → stocks, with causes.

Nodes
    Factor    16 macro / risk / style / geopolitical factors (factors.py)
    Sector    11 GICS sectors (sector ETFs)
    Industry  GICS sub-industries (equal-weight portfolios of S&P 1500 members)
    Index     S&P 500 / 400 / 600
    Stock     universe members — attributes in universe.json, betas in stocks.json

Edges
    LINKED       Factor ↔ Factor   partial correlation of weekly changes
                                    (e.g. oil ↔ breakeven, real yield ↔ gold)
    SENSITIVE_TO Sector/Industry → Factor, carrying
                   beta    direct effect: other factors held fixed
                   total   total co-movement: one-factor beta, includes knock-on
                           effects through the market and other factors
                   recent  beta over the last 52 weeks (has it changed?)
                   status  verified | statistical | contrary | theory | style
                           (statistics × economic channel, see channels.py)
    PART_OF      Industry → Sector
    MOVES_WITH   Stock ↔ Stock  residual correlation after removing all factors
                                (stocks.json "peers")

Why v1 misled: it held the market fixed and had only 7 factors, so an oil
spike looked harmless for tech. In the Oct 2026 war week tech fell 7.7%; this
model attributes about −2.4 to the market, −2.8 to the value rotation and −2.2
to the momentum unwind. The simulator therefore offers (1) replay of real
episodes and (2) shock propagation through factor covariances estimated in
different regimes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mi.analytics.channels import channels_for
from mi.analytics.factors import FACTOR_GROUPS, WEEK, Factor, active_factors

LONG_WEEKS = 156
RECENT_WEEKS = 52
MIN_WEEKS = 104          # stocks need 2/3 of the long window
MIN_RECENT = 40
T_SIG = 2.5              # 16 factors × ~150 targets → stricter than 2
PEERS = 5
PEER_MIN_CORR = 0.30
INDUSTRY_MIN_MEMBERS = 3
LINK_MIN_PCORR = 0.15

SECTOR_ETFS = {
    "Information Technology": "XLK", "Communication Services": "XLC",
    "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Financials": "XLF",
    "Health Care": "XLV", "Industrials": "XLI", "Energy": "XLE", "Materials": "XLB",
    "Utilities": "XLU", "Real Estate": "XLRE",
}
INDEX_LABELS = {"sp500": "S&P 500", "sp400": "S&P 400", "sp600": "S&P 600"}

# Well-known weeks (week ending Friday). Other episodes are picked
# automatically from the biggest factor moves and labelled by those moves.
NAMED_EPISODES: dict[str, str] = {
    "2020-03-13": "코로나19 폭락",
    "2022-03-04": "러시아 우크라이나 침공",
    "2023-03-10": "SVB 파산 (지역은행 위기)",
    "2024-08-02": "엔캐리 청산 (2024년 8월 급락)",
    "2025-04-04": "미국 상호관세 발표",
}


def _week_end(date: str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(date).to_period(WEEK).end_time.normalize()


# ── regression helpers ────────────────────────────────────────

def weekly_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Weekly % returns from daily closes."""
    return close.resample(WEEK).last().pct_change(fill_method=None) * 100


def regress(y: pd.DataFrame, x: pd.DataFrame, min_weeks: int = MIN_WEEKS) -> dict[str, pd.DataFrame]:
    """OLS of each column of ``y`` on all columns of ``x`` (+ intercept).

    Returns ``beta``/``t`` frames (index = y columns) and ``r2``/``n``/``resid``.
    """
    x = x.dropna()
    y = y.reindex(x.index)
    X = np.column_stack([np.ones(len(x)), x.to_numpy()])
    k = X.shape[1]
    betas, tstats, r2s, ns, resid = {}, {}, {}, {}, {}
    for col in y.columns:
        yv = y[col].to_numpy(dtype=float)
        ok = ~np.isnan(yv)
        n = int(ok.sum())
        if n < min_weeks:
            continue
        Xo, yo = X[ok], yv[ok]
        coef, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
        e = yo - Xo @ coef
        sigma2 = float(e @ e) / max(n - k, 1)
        try:
            se = np.sqrt(np.clip(np.diag(sigma2 * np.linalg.inv(Xo.T @ Xo)), 1e-18, None))
        except np.linalg.LinAlgError:
            continue
        betas[col] = coef[1:]
        tstats[col] = coef[1:] / se[1:]
        ss = float(((yo - yo.mean()) ** 2).sum()) or np.nan
        r2s[col] = 1 - float(e @ e) / ss
        ns[col] = n
        full = np.full(len(yv), np.nan)
        full[ok] = e
        resid[col] = full
    cols = list(x.columns)
    return {
        "beta": pd.DataFrame(betas, index=cols).T,
        "t": pd.DataFrame(tstats, index=cols).T,
        "r2": pd.Series(r2s, dtype=float),
        "n": pd.Series(ns, dtype=float),
        "resid": pd.DataFrame(resid, index=x.index),
    }


def total_betas(y: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """One-factor-at-a-time betas: cov(y, f) / var(f)."""
    x = x.dropna()
    y = y.reindex(x.index)
    out = {}
    for f in x.columns:
        v = x[f].var()
        out[f] = y.apply(lambda s, f=f: s.cov(x[f]) / v if v else np.nan)
    return pd.DataFrame(out)


def industry_returns(members: list[dict], rets: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Equal-weight weekly returns per GICS sub-industry (S&P 1500 members only)."""
    groups: dict[str, list[str]] = {}
    sector_of: dict[str, str] = {}
    for m in members:
        if m.get("tier") != "core" or not m.get("industry"):
            continue
        sym = m.get("yahoo") or m["ticker"].replace(".", "-")
        if sym in rets.columns:
            groups.setdefault(m["industry"], []).append(sym)
            sector_of[m["industry"]] = m["sector"]
    cols, meta = {}, {}
    for ind, syms in groups.items():
        if len(syms) < INDUSTRY_MIN_MEMBERS:
            continue
        cols[ind] = rets[syms].clip(-40, 40).mean(axis=1, skipna=True)
        meta[ind] = {"sector": sector_of[ind], "members": len(syms)}
    return pd.DataFrame(cols), meta


def partial_correlations(x: pd.DataFrame) -> pd.DataFrame:
    """Partial correlation matrix (each pair net of all other factors)."""
    c = x.dropna().corr().to_numpy()
    p = np.linalg.pinv(c)
    d = np.sqrt(np.outer(np.diag(p), np.diag(p)))
    pc = -p / d
    np.fill_diagonal(pc, 1.0)
    return pd.DataFrame(pc, index=x.columns, columns=x.columns)


def shrunk_cov(x: pd.DataFrame, shrink: float) -> np.ndarray:
    """Pairwise covariance, shrunk toward its diagonal, made positive semi-definite."""
    s = x.cov(min_periods=8).to_numpy()
    var = np.nanvar(x.to_numpy(dtype=float), axis=0, ddof=1)
    dg = np.diag(s)
    dg = np.where(np.isnan(dg), var, dg)
    s = np.where(np.isnan(s), 0.0, s)
    np.fill_diagonal(s, dg)
    s = (1 - shrink) * s + shrink * np.diag(dg)
    w, v = np.linalg.eigh((s + s.T) / 2)
    return (v * np.clip(w, 1e-9, None)) @ v.T


def conditional_moves(cov: np.ndarray, keys: list[str], shock: dict[str, float]) -> dict[str, float]:
    """E[all factors | shocked factors = shock] under a zero-mean Gaussian with ``cov``.

    The web simulator implements the same formula in TypeScript; this one is
    used by the tests to pin the maths down.
    """
    idx = [keys.index(k) for k in shock]
    s = np.array([shock[k] for k in shock], dtype=float)
    m = cov[:, idx] @ np.linalg.solve(cov[np.ix_(idx, idx)], s)
    return dict(zip(keys, m))


STYLE_WHY = {
    ("value", 1): "가치주 성격 — 가치주가 성장주보다 강한 장에서 함께 강함",
    ("value", -1): "성장주 성격 — 성장주 장세에서 강하고 가치주로 쏠리면 약함",
    ("momentum", 1): "최근 주도주와 겹침 — 모멘텀 청산 때 같이 빠짐",
    ("momentum", -1): "최근 소외주 성격 — 모멘텀 청산 때 상대적으로 강함",
    ("size", 1): "소형주 성격 — 소형주 강세장에서 함께 강함",
    ("size", -1): "대형주 성격 — 소형주 약세(대형주 쏠림)에서 상대적으로 강함",
}


def classify(beta: float, t: float, stable: bool, chans: list,
             factor: str | None = None) -> tuple[str | None, str | None]:
    """Combine statistics and economic channels into an edge status.

    Style factors (value, momentum, size) describe *what kind of stock* a
    target is rather than an outside cause, so significant style links get
    their own status instead of "statistical (cause unknown)".
    """
    sig = abs(t) >= T_SIG and stable
    if factor in ("value", "momentum", "size") and sig:
        return "style", STYLE_WHY[(factor, int(np.sign(beta)))]
    if chans:
        same = [c for c in chans if np.sign(c.sign) == np.sign(beta)]
        if sig and same:
            return "verified", same[0].why
        if sig:
            return "contrary", chans[0].why
        return "theory", chans[0].why
    if sig:
        return "statistical", None
    return None, None


def market_neutral_peers(resid: pd.DataFrame) -> dict[str, list[tuple[str, float]]]:
    """Top residual correlations (business similarity once all factors are removed)."""
    if resid.empty:
        return {}
    C = resid.corr(min_periods=MIN_WEEKS - 10).to_numpy(copy=True)
    np.fill_diagonal(C, np.nan)
    names = list(resid.columns)
    out: dict[str, list[tuple[str, float]]] = {}
    for i, name in enumerate(names):
        row = C[i]
        order = np.argsort(-np.nan_to_num(row, nan=-1))[:PEERS]
        peers = [(names[j], float(row[j])) for j in order if not np.isnan(row[j]) and row[j] >= PEER_MIN_CORR]
        if peers:
            out[name] = peers
    return out


# ── episodes ──────────────────────────────────────────────────

def episode_label(row: pd.Series, factors: list[Factor], top: int = 3) -> str:
    """Describe a week by its biggest factor moves, e.g. 'WTI 원유 +10% · VIX +5pt'."""
    ranked = sorted(factors, key=lambda f: -abs(np.nan_to_num(row.get(f.key, np.nan)) / f.shock))
    parts = []
    for f in ranked[:top]:
        v = row.get(f.key, np.nan)
        if pd.isna(v):
            continue
        parts.append(f"{f.label.split(' (')[0]} {v:+.0f}{f.unit}")
    return " · ".join(parts)


def pick_episodes(fx_all: pd.DataFrame, factors: list[Factor], gpr_events: list[dict],
                  window_start: pd.Timestamp, per_factor: int = 1, limit: int = 26) -> list[pd.Timestamp]:
    """Named weeks + GPR-labelled events + the biggest recent week per factor."""
    picks: dict[pd.Timestamp, None] = {}
    for d in NAMED_EPISODES:
        ts = _week_end(d)
        if ts in fx_all.index:
            picks[ts] = None
    for e in gpr_events:
        ts = _week_end(e["date"])
        if ts in fx_all.index and ts >= pd.Timestamp("2008-01-01"):
            picks[ts] = None
    recent = fx_all.loc[window_start:]
    for f in factors:
        if f.key not in recent:
            continue
        s = (recent[f.key] / f.shock).abs().dropna()
        for ts in s.nlargest(per_factor + (2 if f.key == "market" else 0)).index:
            picks[ts] = None
    return sorted(picks)[-limit:]


# ── main ──────────────────────────────────────────────────────

def build_ontology(
    mk: pd.DataFrame,
    fx_all: pd.DataFrame,
    members: list[dict],
    close: pd.DataFrame,
    core_close: pd.DataFrame | None = None,
    gpr_events: list[dict] | None = None,
) -> dict[str, dict]:
    """Return {"graph", "exposures", "factors", "stocks"} payloads for data/ontology/.

    Args:
        mk: Daily closes of market instruments (sector ETFs, ^VIX ...).
        fx_all: Weekly factor panel from ``factors.factor_panel``.
        members: Two-tier universe rows (``ticker``, ``yahoo``, ``tier``,
            ``sector``, ``industry`` ...).
        close: Daily closes of universe members (extended panel, ~3.5 years).
        core_close: Daily closes of S&P 1500 since 2013, so industry returns
            exist for older episodes. Optional.
        gpr_events: Labelled GPR spikes for the episode list.
    """
    factors = active_factors(fx_all)
    keys = [f.key for f in factors]
    full = fx_all[keys].dropna()
    end = full.index[-1]
    fx = full.iloc[-LONG_WEEKS:]
    fx_recent = full.iloc[-RECENT_WEEKS:]
    half = len(fx) // 2

    # Targets: sector ETFs and industry portfolios.
    etf_cols = [e for e in SECTOR_ETFS.values() if e in mk.columns]
    etf_rets = weekly_returns(mk[etf_cols])
    stock_rets = weekly_returns(close)
    hist_rets = stock_rets if core_close is None else weekly_returns(core_close).combine_first(stock_rets)
    ind_rets, ind_meta = industry_returns(members, hist_rets)
    targets = pd.concat([etf_rets, ind_rets], axis=1)

    long_ = regress(targets, fx, min_weeks=MIN_WEEKS)
    recent = regress(targets, fx_recent, min_weeks=MIN_RECENT)
    h1 = regress(targets, fx.iloc[:half], min_weeks=40)
    h2 = regress(targets, fx.iloc[half:], min_weeks=40)
    tot = total_betas(targets, fx)

    def stable(col: str, k: str) -> bool:
        """Same sign, and not clearly zero, in both halves of the window."""
        try:
            b1, b2 = h1["beta"].at[col, k], h2["beta"].at[col, k]
            t1, t2 = h1["t"].at[col, k], h2["t"].at[col, k]
        except KeyError:
            return False
        return bool(np.sign(b1) == np.sign(b2) and min(abs(t1), abs(t2)) >= 1.0)

    def change_flag(col: str, k: str) -> str | None:
        if col not in recent["beta"].index:
            return None
        bl, tl = long_["beta"].at[col, k], long_["t"].at[col, k]
        br, tr = recent["beta"].at[col, k], recent["t"].at[col, k]
        if abs(tr) >= 2 and abs(tl) >= 2 and np.sign(br) != np.sign(bl):
            return "flipped"
        if abs(tr) >= 2 and abs(br) > 1.5 * abs(bl):
            return "stronger"
        if abs(tl) >= T_SIG and abs(tr) < 1:
            return "weaker"
        return None

    # ── nodes ──
    nodes: list[dict] = [
        {"id": f"factor:{f.key}", "type": "Factor", "label": f.label, "group": f.group,
         "unit": f.unit, "desc": f.desc} for f in factors
    ]
    sectors = [s for s in SECTOR_ETFS if SECTOR_ETFS[s] in long_["beta"].index]
    nodes += [{"id": f"sector:{s}", "type": "Sector", "label": s, "etf": SECTOR_ETFS[s]} for s in sectors]
    nodes += [{"id": f"index:{k}", "type": "Index", "label": v} for k, v in INDEX_LABELS.items()]
    all_ind: dict[str, str] = {}
    for m in members:
        if m.get("industry") and m.get("sector") in SECTOR_ETFS:
            all_ind.setdefault(m["industry"], m["sector"])
    modelled = sorted(i for i in ind_meta if i in long_["beta"].index)
    for ind, s in sorted(all_ind.items()):
        node = {"id": f"industry:{ind}", "type": "Industry", "label": ind, "sector": s}
        if ind in ind_meta:
            node["members"] = ind_meta[ind]["members"]
        nodes.append(node)

    # ── edges ──
    edges: list[dict] = [{"s": f"industry:{i}", "t": f"sector:{s}", "type": "PART_OF"} for i, s in all_ind.items()]

    pc = partial_correlations(fx)
    cc = fx.corr()
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if abs(pc.at[a, b]) >= LINK_MIN_PCORR:
                edges.append({"s": f"factor:{a}", "t": f"factor:{b}", "type": "LINKED",
                              "pcorr": round(float(pc.at[a, b]), 2), "corr": round(float(cc.at[a, b]), 2)})

    def target_edges(kind: str, names: list[str], col_of) -> list[dict]:
        rows = []
        for name in names:
            col = col_of(name)
            for k in keys:
                if k == "market":
                    continue
                b, t = float(long_["beta"].at[col, k]), float(long_["t"].at[col, k])
                status, why = classify(b, t, stable(col, k), channels_for(k, kind, name), factor=k)
                if status is None:
                    continue
                e = {"s": f"{kind}:{name}", "t": f"factor:{k}", "type": "SENSITIVE_TO", "status": status,
                     "beta": round(b, 4), "tstat": round(t, 1), "total": round(float(tot.at[col, k]), 4)}
                if why:
                    e["why"] = why
                if col in recent["beta"].index:
                    e["recent"] = round(float(recent["beta"].at[col, k]), 4)
                    flag = change_flag(col, k)
                    if flag:
                        e["change"] = flag
                rows.append(e)
        return rows

    edges += target_edges("sector", sectors, lambda s: SECTOR_ETFS[s])
    edges += target_edges("industry", modelled, lambda i: i)

    # ── exposures (full matrices for the table and the simulator) ──
    def matrix(col: str) -> dict:
        row = {"beta": [round(float(long_["beta"].at[col, k]), 4) for k in keys],
               "t": [round(float(long_["t"].at[col, k]), 1) for k in keys],
               "total": [round(float(tot.at[col, k]), 4) for k in keys],
               "r2": round(float(long_["r2"].get(col, np.nan)), 3)}
        if col in recent["beta"].index:
            row["recent"] = [round(float(recent["beta"].at[col, k]), 4) for k in keys]
        return row

    sector_exp = [{"sector": s, "etf": SECTOR_ETFS[s], **matrix(SECTOR_ETFS[s])} for s in sectors]
    industry_exp = [{"industry": i, "sector": ind_meta[i]["sector"], "members": ind_meta[i]["members"],
                     **matrix(i)} for i in modelled]

    # ── factor regimes for shock propagation ──
    fa = fx_all[keys]
    regimes: dict[str, dict] = {
        "long": {"label": f"최근 {round(len(fx) / 52)}년 평균", "weeks": len(fx), "cov": shrunk_cov(fx, 0.05)},
        "recent": {"label": "최근 6개월", "weeks": 26, "cov": shrunk_cov(full.iloc[-26:], 0.4)},
    }
    if "^VIX" in mk.columns:
        vix_w = mk["^VIX"].resample(WEEK).last().reindex(fa.index)
        st = fa.loc[(vix_w >= 25).to_numpy()]
        if len(st) >= 20:
                regimes["stress"] = {"label": "위기 국면 (VIX 25 이상인 주, 2005~)", "weeks": int(len(st)),
                                 "cov": shrunk_cov(st, 0.2)}
    if "geopol" in fa:
        g = fa.loc["2005":, "geopol"].dropna()
        gw = fa.loc[g.index[g >= g.quantile(0.9)]]
        if len(gw) >= 20:
            regimes["geopol"] = {"label": "지정학 긴장 주간 (GPR 급등 상위 10%, 2005~)", "weeks": int(len(gw)),
                                 "cov": shrunk_cov(gw, 0.3)}
    regime_out = {k: {**v, "cov": [[round(float(c), 4) for c in r] for r in v["cov"]]} for k, v in regimes.items()}

    # ── episodes: actual factor moves vs actual sector / industry returns ──
    gpr_events = gpr_events or []
    gpr_by_week = {_week_end(e["date"]): e["label"] for e in gpr_events}
    episodes = []
    for d in pick_episodes(fa, factors, gpr_events, fx.index[0]):
        row = fa.loc[d]
        sec_row = etf_rets.reindex([d])[[SECTOR_ETFS[s] for s in sectors]].iloc[0]
        ind_row = targets.reindex([d])[modelled].iloc[0]
        episodes.append({
            "date": d,
            "name": NAMED_EPISODES.get(d.strftime("%Y-%m-%d")) or gpr_by_week.get(d),
            "label": episode_label(row, factors),
            "in_window": bool(d >= fx.index[0]),
            "factors": [None if pd.isna(v) else round(float(v), 2) for v in row],
            "sectors": [None if pd.isna(v) else round(float(v), 2) for v in sec_row],
            "industries": [None if pd.isna(v) else round(float(v), 2) for v in ind_row],
        })

    last = fa.iloc[-1]
    last4 = fa.iloc[-4:].sum(min_count=1)
    sd = fx.std()
    latest = [{"key": k,
               "week": None if pd.isna(last[k]) else round(float(last[k]), 2),
               "four_weeks": None if pd.isna(last4[k]) else round(float(last4[k]), 2),
               "z": None if pd.isna(last[k]) or not sd[k] else round(float(last[k] / sd[k]), 2)}
              for k in keys]

    # ── stocks ──
    sym_of = {m["ticker"]: (m.get("yahoo") or m["ticker"].replace(".", "-")) for m in members}
    ticker_of = {v: k for k, v in sym_of.items()}
    syms = [s for s in dict.fromkeys(sym_of.values()) if s in stock_rets.columns]
    stk = regress(stock_rets[syms], fx)
    peers = market_neutral_peers(stk["resid"])
    stocks = []
    for m in members:
        sym = sym_of[m["ticker"]]
        row: dict = {"ticker": m["ticker"]}
        if sym in stk["beta"].index:
            b, t = stk["beta"].loc[sym], stk["t"].loc[sym]
            row["b"] = [round(float(b[k]), 3) for k in keys]
            row["t"] = [int(np.clip(round(float(t[k])), -99, 99)) for k in keys]
            row["r2"] = round(float(stk["r2"][sym]), 2)
        p = [[ticker_of[ps], round(c, 2)] for ps, c in peers.get(sym, []) if ps in ticker_of]
        if p:
            row["peers"] = p
        if len(row) > 1:
            stocks.append(row)

    window = {"start": fx.index[0], "end": end, "weeks": len(fx), "recent_weeks": len(fx_recent)}
    fmeta = [{"key": f.key, "label": f.label, "group": f.group, "unit": f.unit, "desc": f.desc, "shock": f.shock}
             for f in factors]
    method = (f"최근 {round(len(fx) / 52)}년 주간 수익률을 {len(keys)}개 요인 변화에 동시 회귀. "
              "'직접 효과'는 다른 요인을 고정한 순수 민감도, '전체 동행'은 그 요인 하나로만 본 민감도"
              "(시장·다른 요인을 거친 간접 효과 포함). "
              f"|t| ≥ {T_SIG}이고 기간을 반으로 나눠도 방향이 같은 관계만 통계적으로 인정. "
              "경제적 경로가 있으면 '검증된 경로', 없으면 '통계적 동조(원인 불명)'.")
    return {
        "graph": {"window": window, "groups": FACTOR_GROUPS, "factors": fmeta, "t_significant": T_SIG,
                  "node_count": len(nodes), "edge_count": len(edges), "nodes": nodes, "edges": edges,
                  "method": method},
        "exposures": {"window": window, "factors": keys, "sectors": sector_exp, "industries": industry_exp},
        "factors": {"window": window, "groups": FACTOR_GROUPS, "factors": fmeta, "latest": latest,
                    "regimes": regime_out, "sector_order": sectors, "industry_order": modelled,
                    "episodes": episodes},
        "stocks": {"window": window, "factors": keys, "t_significant": T_SIG, "stocks": stocks},
    }
