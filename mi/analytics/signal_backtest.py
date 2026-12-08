"""Point-in-time backtest of the sector signals shown in 종합 판단.

Question: at week t, using only data up to t, does a signal rank the 11 SPDR
sector ETFs in the same order as their *next* h-week return vs the S&P 500?

Signals (all computed with data up to t only):

* ``recent``    — 13-week excess return (what 종합 판단 shows as 최근 흐름)
* ``mom26``     — 26-week excess return
* ``mom12_1``   — 52-week excess return skipping the last 4 weeks (classic momentum)
* ``rev4``      — minus the last 4 weeks' excess return (short-term reversal)
* ``factors``   — 종합 판단's 요인 바람: last 4 weeks' non-market factor moves ×
                  the sector's direct betas, betas re-estimated every week
                  on the previous 156 weeks only
* ``agree``     — recent + factors when they point the same way, else 0

Metrics per signal and horizon:

* ``ic``      mean cross-sectional Spearman correlation (−1…1)
* ``t``       t-stat of the IC on non-overlapping dates (every h weeks)
* ``hit``     % of dates with IC > 0
* ``spread``  mean next-h-week excess of the top 3 minus the bottom 3 sectors (%p)
* ``spread_ann`` that spread scaled to a year
* by period (2008–15, 2016–20, 2021–) to see whether it holds up
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mi.analytics.ontology import SECTOR_ETFS, weekly_returns

LOOKBACK = 156
FACTOR_WEEKS = 4
HORIZONS = (4, 13)
START = "2008-01-01"
MIN_SECTORS = 7
TOP = 3
PERIODS = (("2008–2015", "2008-01-01", "2015-12-31"),
           ("2016–2020", "2016-01-01", "2020-12-31"),
           ("2021–현재", "2021-01-01", "2100-01-01"))
SIGNAL_LABELS = {
    "recent": "최근 3개월 흐름",
    "mom26": "최근 6개월 흐름",
    "mom12_1": "12개월 흐름 (최근 1개월 제외)",
    "rev4": "최근 1개월 반대로",
    "factors": "요인 바람",
    "agree": "최근 흐름·요인 일치",
}


def _excess_window(px: pd.DataFrame, spx: pd.Series, end_lag: int, length: int) -> pd.DataFrame:
    """Excess return (%) from week t-end_lag-length to t-end_lag."""
    a = px.shift(end_lag) / px.shift(end_lag + length) - 1
    b = spx.shift(end_lag) / spx.shift(end_lag + length) - 1
    return a.sub(b, axis=0) * 100


def factor_signal(rets: pd.DataFrame, fx: pd.DataFrame, lookback: int = LOOKBACK,
                  weeks: int = FACTOR_WEEKS, start: str = START) -> pd.DataFrame:
    """Rolling point-in-time 요인 바람 for every week since ``start``."""
    fx = fx.dropna(how="all")
    moves = fx.rolling(weeks).sum()
    out = {}
    for t in rets.index[rets.index >= pd.Timestamp(start)]:
        win_x = fx.loc[:t].iloc[-lookback:]
        cols = [c for c in win_x.columns if win_x[c].notna().all()]
        if "market" not in cols or len(win_x) < lookback:
            continue
        X = np.column_stack([np.ones(len(win_x)), win_x[cols].to_numpy()])
        mv = np.array(moves.loc[t, cols].to_numpy(dtype=float), copy=True)
        mv[cols.index("market")] = 0.0
        if np.isnan(mv).any():
            continue
        row = {}
        for etf in rets.columns:
            y = rets[etf].reindex(win_x.index).to_numpy(dtype=float)
            if np.isnan(y).sum() > lookback // 3:
                continue
            ok = ~np.isnan(y)
            coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
            row[etf] = float(coef[1:] @ mv)
        out[t] = row
    return pd.DataFrame.from_dict(out, orient="index")


def signals(mk: pd.DataFrame, fx: pd.DataFrame | None, start: str = START) -> dict[str, pd.DataFrame]:
    etfs = [e for e in SECTOR_ETFS.values() if e in mk.columns]
    w = mk[etfs + ["^GSPC"]].resample("W-FRI").last()
    px, spx = w[etfs], w["^GSPC"]
    sig = {
        "recent": _excess_window(px, spx, 0, 13),
        "mom26": _excess_window(px, spx, 0, 26),
        "mom12_1": _excess_window(px, spx, 4, 48),
        "rev4": -_excess_window(px, spx, 0, 4),
    }
    if fx is not None and not fx.empty:
        f = factor_signal(weekly_returns(mk[etfs]), fx, start=start)
        sig["factors"] = f.reindex(index=px.index, columns=px.columns)
        r, fz = sig["recent"], sig["factors"]
        same = np.sign(r) == np.sign(fz)
        rz = r.sub(r.mean(axis=1), axis=0).div(r.std(axis=1), axis=0)
        fzz = fz.sub(fz.mean(axis=1), axis=0).div(fz.std(axis=1), axis=0)
        sig["agree"] = (rz + fzz).where(same, 0.0).where(fz.notna())
    return {k: v.loc[start:] for k, v in sig.items()}


def forward_excess(mk: pd.DataFrame, h: int) -> pd.DataFrame:
    etfs = [e for e in SECTOR_ETFS.values() if e in mk.columns]
    w = mk[etfs + ["^GSPC"]].resample("W-FRI").last()
    px, spx = w[etfs], w["^GSPC"]
    a = px.shift(-h) / px - 1
    b = spx.shift(-h) / spx - 1
    return a.sub(b, axis=0) * 100


def _score(s: pd.DataFrame, fwd: pd.DataFrame, h: int) -> dict | None:
    ics, spreads, dates = [], [], []
    for t in s.index:
        if t not in fwd.index:
            continue
        both = pd.concat([s.loc[t], fwd.loc[t]], axis=1, keys=["s", "r"], sort=True).dropna()
        if len(both) < MIN_SECTORS or both["s"].nunique() < 3:
            continue
        ics.append(both["s"].rank().corr(both["r"].rank()))
        srt = both.sort_values("s")
        spreads.append(srt["r"].iloc[-TOP:].mean() - srt["r"].iloc[:TOP].mean())
        dates.append(t)
    if len(ics) < 20:
        return None
    ic = pd.Series(ics, index=dates)
    sp = pd.Series(spreads, index=dates)
    nov = ic.iloc[::h]  # non-overlapping
    t_stat = float(nov.mean() / (nov.std(ddof=1) / np.sqrt(len(nov)))) if len(nov) > 2 and nov.std() > 0 else None
    return {
        "ic": round(float(ic.mean()), 3),
        "t": None if t_stat is None else round(t_stat, 2),
        "hit": round(float((ic > 0).mean() * 100)),
        "spread": round(float(sp.mean()), 2),
        "spread_ann": round(float(sp.mean() * 52 / h), 1),
        "n": len(ic),
        "n_indep": len(nov),
        "first": dates[0].strftime("%Y-%m-%d"),
        "last": dates[-1].strftime("%Y-%m-%d"),
    }


def run(mk: pd.DataFrame, fx: pd.DataFrame | None, start: str = START) -> dict:
    sig = signals(mk, fx, start)
    out: dict = {"signals": {}, "labels": SIGNAL_LABELS, "horizons": list(HORIZONS),
                 "periods": [p[0] for p in PERIODS], "top": TOP, "lookback": LOOKBACK}
    for name, s in sig.items():
        res = {}
        for h in HORIZONS:
            fwd = forward_excess(mk, h)
            full = _score(s, fwd, h)
            by = {lab: _score(s.loc[a:b], fwd, h) for lab, a, b in PERIODS}
            res[str(h)] = {"all": full, "periods": by}
        out["signals"][name] = res
    return out
