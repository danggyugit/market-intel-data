"""Do well-known stock traits pick better stocks 6–12 months ahead? (S&P 1500)

Monthly from mid-2011, using only what was knowable at each month end:

* ``mom12_1``  12-month return skipping the last month (price)
* ``lowvol``   minus 1-year daily volatility (price)
* ``roa``      net income / total assets, last fiscal year (SEC XBRL)
* ``gp``       gross profit / total assets (Novy-Marx), last fiscal year
* ``ep``       net income / market value (earnings yield)
* ``bm``       book equity / market value
* ``combo``    average rank of roa, ep, mom12_1, lowvol

Financials count only from 4 months after the fiscal year end (filing lag).
Market value = the public float a company reports on its 10-K cover (a
dollar amount at its fiscal Q2 end) × the price change since that date.
Dollar amounts and price ratios are unaffected by stock splits (share
counts in SEC frames are not: later filings restate them for splits).
Float excludes insider holdings, so insider-heavy firms look a bit cheaper. Ranks are taken
within each GICS sector (a bank is compared with banks).

Metrics per trait and horizon (1, 6, 12 months):
  ``ic``      mean Spearman correlation of rank vs forward return
  ``t``       t-stat on non-overlapping months
  ``top_ex``  top-fifth equal-weight return minus the whole universe, per year
  ``spread``  top fifth minus bottom fifth, per year
  ``hit``     % of months the top fifth beat the universe
  by period: 2011–15, 2016–20, 2021–

Pre-declared rule for "evidence": 12-month (or 6-month) t ≥ 2.5 *and* the
top fifth beat the universe in all three periods.

Known bias: the universe is *today's* S&P 1500, so companies that failed or
left the index since 2011 are missing (survivorship). That flatters the
universe average and tends to shrink spreads; results are read with that in
mind.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mi.collectors import sec_frames as sf

AVAIL_DAYS = 120
START = "2011-05-31"
HORIZONS = (1, 6, 12)
PERIODS = (("2011–2015", "2011-01-01", "2015-12-31"),
           ("2016–2020", "2016-01-01", "2020-12-31"),
           ("2021–현재", "2021-01-01", "2100-01-01"))
SIGNALS = ("mom12_1", "lowvol", "roa", "gp", "ep", "bm", "combo")
LABELS = {
    "mom12_1": "12개월 모멘텀 (최근 1개월 제외)",
    "lowvol": "저변동성",
    "roa": "수익성 (순이익/자산)",
    "gp": "수익성 (매출총이익/자산)",
    "ep": "밸류 (이익수익률)",
    "bm": "밸류 (장부가/시가)",
    "combo": "종합 (수익성·밸류·모멘텀·저변동)",
}
ITEMS = {  # name: (concept, unit, period suffix)
    "ni": ("NetIncomeLoss", "USD", ""),
    "gp": ("GrossProfit", "USD", ""),
    "assets": ("Assets", "USD", "Q4I"),
    "equity": ("StockholdersEquity", "USD", "Q4I"),
}


def load_fundamentals(ciks: dict[str, int], years: range) -> pd.DataFrame:
    """Long table: ticker, fy_end, avail, ni, gp, assets, equity."""
    rows: dict[tuple[str, int], dict] = {}
    inv = {}
    for t, c in ciks.items():
        inv.setdefault(c, []).append(t)
    for y in years:
        for name, (concept, unit, suf) in ITEMS.items():
            fr = sf.frame(concept, f"CY{y}{suf}", unit=unit)
            for cik, rec in fr.items():
                for t in inv.get(cik, []):
                    r = rows.setdefault((t, y), {"ticker": t, "year": y})
                    r[name] = rec["val"]
                    if name == "ni" and rec.get("end"):
                        r["fy_end"] = rec["end"]
    df = pd.DataFrame(rows.values())
    df = df.dropna(subset=["fy_end"])
    df["fy_end"] = pd.to_datetime(df["fy_end"])
    df["avail"] = df["fy_end"] + pd.Timedelta(days=AVAIL_DAYS)
    return df


def load_floats(ciks: dict[str, int], years: range) -> pd.DataFrame:
    """Public float observations: ticker, end, float (USD)."""
    inv: dict[int, list[str]] = {}
    for t, c in ciks.items():
        inv.setdefault(c, []).append(t)
    rows = []
    for y in years:
        for q in (1, 2, 3, 4):
            for cik, rec in sf.frame("EntityPublicFloat", f"CY{y}Q{q}I", unit="USD", taxonomy="dei").items():
                if rec.get("end") and rec["val"] and rec["val"] > 0:
                    rows += [{"ticker": t, "end": pd.Timestamp(rec["end"]), "float": float(rec["val"])}
                             for t in inv.get(cik, [])]
    return pd.DataFrame(rows).drop_duplicates(["ticker", "end"]).sort_values("end")


def _rank_within(x: pd.Series, sector: pd.Series) -> pd.Series:
    return x.groupby(sector).rank(pct=True)


def build_signals(close: pd.DataFrame, members: list[dict], fund: pd.DataFrame,
                  floats: pd.DataFrame, start: str = START) -> dict[pd.Timestamp, pd.DataFrame]:
    """Per month-end: DataFrame (ticker × signals, sector-neutral ranks)."""
    sym_of = {m["ticker"].upper(): m["yahoo"] for m in members}
    sector = pd.Series({m["yahoo"]: m.get("sector") or "?" for m in members})
    rets = close.pct_change(fill_method=None)
    me = close.resample("ME").last()
    vol = rets.rolling(252, min_periods=200).std().resample("ME").last()
    mom = me.shift(1) / me.shift(12) - 1
    fund = fund.assign(sym=fund["ticker"].map(sym_of)).dropna(subset=["sym"]).sort_values("avail")
    floats = floats.assign(sym=floats["ticker"].map(sym_of)).dropna(subset=["sym"])
    floats = floats[floats["sym"].isin(close.columns)].copy()
    daily = close.ffill(limit=5)

    def px_at(sym: str, d: pd.Timestamp) -> float:
        s_ = daily[sym].loc[:d].dropna()
        return float(s_.iloc[-1]) if len(s_) and (d - s_.index[-1]).days < 10 else np.nan

    floats["px_end"] = [px_at(r.sym, r.end) for r in floats.itertuples()]
    floats = floats.dropna(subset=["px_end"])
    out = {}
    for t in me.index[me.index >= pd.Timestamp(start)]:
        f = fund[fund["avail"] <= t].groupby("sym").last()
        df = pd.DataFrame(index=me.columns)
        df["mom12_1"] = mom.loc[t]
        df["lowvol"] = -vol.loc[t]
        f = f.reindex(df.index)
        assets = f["assets"].where(f["assets"] > 0)
        df["roa"] = f["ni"] / assets
        df["gp"] = f["gp"] / assets
        fl = floats[(floats["end"] <= t) & (floats["end"] > t - pd.Timedelta(days=460))].groupby("sym").last()
        fl = fl.reindex(df.index)
        px_t = daily.loc[:t].iloc[-1]
        mcap = fl["float"] * px_t.reindex(df.index) / fl["px_end"]
        mcap = mcap.where(mcap > 0)
        df["ep"] = f["ni"] / mcap
        df["bm"] = (f["equity"] / mcap).where(f["equity"] > 0)
        df = df[me.loc[t].notna()]
        sec = sector.reindex(df.index).fillna("?")
        ranks = pd.DataFrame({c: _rank_within(df[c], sec) for c in df.columns if c in SIGNALS})
        core = ranks[["roa", "ep", "mom12_1", "lowvol"]]
        ranks["combo"] = core.mean(axis=1, skipna=False)
        ranks["sector"] = sec
        out[t] = ranks
    return out


def forward_returns(close: pd.DataFrame, h: int) -> pd.DataFrame:
    me = close.resample("ME").last()
    return me.shift(-h) / me - 1


def _score(ranks: dict, fwd: pd.DataFrame, sig: str, h: int, dates: list) -> dict | None:
    ics, top_ex, spread, hits, used = [], [], [], [], []
    for t in dates:
        if t not in fwd.index:
            continue
        r = ranks[t][sig]
        y = fwd.loc[t].reindex(r.index)
        ok = r.notna() & y.notna()
        if ok.sum() < 200:
            continue
        r, y = r[ok], y[ok]
        ics.append(r.rank().corr(y.rank()))
        q = pd.qcut(r.rank(method="first"), 5, labels=False)
        top, bot, uni = y[q == 4].mean(), y[q == 0].mean(), y.mean()
        top_ex.append(top - uni)
        spread.append(top - bot)
        hits.append(top > uni)
        used.append(t)
    if len(ics) < 12:
        return None
    ic = pd.Series(ics, index=used)
    nov = ic.iloc[::h]
    t_stat = float(nov.mean() / (nov.std(ddof=1) / np.sqrt(len(nov)))) if len(nov) > 2 and nov.std() > 0 else None
    ann = 12 / h
    return {
        "ic": round(float(ic.mean()), 3),
        "t": None if t_stat is None else round(t_stat, 2),
        "top_ex": round(float(np.mean(top_ex)) * 100 * ann, 1),
        "spread": round(float(np.mean(spread)) * 100 * ann, 1),
        "hit": round(float(np.mean(hits)) * 100),
        "n": len(ics),
        "first": used[0].strftime("%Y-%m"),
        "last": used[-1].strftime("%Y-%m"),
    }


def run(close: pd.DataFrame, members: list[dict], fund: pd.DataFrame, floats: pd.DataFrame,
        start: str = START) -> dict:
    ranks = build_signals(close, members, fund, floats, start)
    dates = sorted(ranks)
    res: dict = {"labels": LABELS, "horizons": list(HORIZONS), "periods": [p[0] for p in PERIODS],
                 "universe": len(members), "signals": {}}
    for h in HORIZONS:
        fwd = forward_returns(close, h)
        for sig in SIGNALS:
            if not any(sig in ranks[t] for t in dates):
                continue
            all_ = _score(ranks, fwd, sig, h, dates)
            by = {lab: _score(ranks, fwd, sig, h, [d for d in dates if pd.Timestamp(a) <= d <= pd.Timestamp(b)])
                  for lab, a, b in PERIODS}
            res["signals"].setdefault(sig, {})[str(h)] = {"all": all_, "periods": by}
    for sig, v in res["signals"].items():
        ok = False
        for h in ("12", "6"):
            a = v.get(h, {}).get("all")
            ps = v.get(h, {}).get("periods", {})
            if a and a["t"] is not None and a["t"] >= 2.5 and all(p and p["top_ex"] > 0 for p in ps.values()):
                ok = True
        v["evidence"] = ok
    res["latest"] = {"date": dates[-1].strftime("%Y-%m-%d"), "ranks": ranks[dates[-1]]}
    return res
