"""Market overheating composite (0-100, high = hot) and S&P 1500 breadth.

Components are weekly (Friday) and ranked within a trailing window like the
liquidity score, flipped where a *low* reading signals heat (VIX, spreads).

Buffett indicator: Fed Z.1 corporate-equity value / GDP. Z.1 is quarterly and
published ~75 days after quarter end, so the latest published quarter is
carried forward and scaled by the S&P 500's move since that quarter end.

Breadth caveat: computed on *current* S&P 1500 members, so older history is
flattered by survivorship (stocks that fell out are missing). Percentiles
therefore lean slightly low today; the weight is kept modest for that reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mi.analytics.stats import rolling_percentile
from mi.io import series_points

WEEK = "W-FRI"


@dataclass(frozen=True)
class Component:
    """One overheating signal."""

    key: str
    label: str
    group: str
    unit: str
    weight: float
    hot_when: str           # "high" or "low"
    desc: str
    window_weeks: int = 520
    min_weeks: int = 156


COMPONENTS: tuple[Component, ...] = (
    Component("spx_ext200", "S&P 500 200일선 이격도", "가격", "%", 0.15, "high",
              "지수가 200일 이동평균보다 얼마나 위에 있는지"),
    Component("spx_rsi14", "S&P 500 RSI(14)", "가격", "pt", 0.10, "high",
              "70 이상이면 단기 과매수"),
    Component("spx_ret1y", "S&P 500 1년 수익률", "가격", "%", 0.10, "high",
              "최근 1년 상승 폭"),
    Component("vix", "VIX", "심리", "pt", 0.10, "low",
              "낮을수록 시장이 안심(안주)하고 있다는 뜻"),
    Component("vix_term", "VIX / VIX 3개월", "심리", "x", 0.10, "low",
              "1보다 많이 낮으면 단기 공포가 거의 없음"),
    Component("spec_3m", "고베타 / 저변동성 3개월", "심리", "%", 0.10, "high",
              "SPHB 대비 SPLV. 투기적 종목 선호도"),
    Component("breadth200", "200일선 위 종목 비율 (S&P 1500)", "시장 폭", "%", 0.10, "high",
              "광범위한 상승 참여. 극단적으로 높으면 과매수"),
    Component("buffett", "버핏 지수 (시총/GDP)", "밸류에이션", "%", 0.15, "high",
              "미국 기업 주식 시가총액 ÷ GDP (Z.1 발표 지연 반영, 이후는 S&P 500으로 추정)",
              window_weeks=1040, min_weeks=260),
    Component("credit", "회사채 스프레드 (Baa-10Y)", "신용", "%p", 0.10, "low",
              "좁을수록 위험을 싸게 받아주는 상태"),
)

LEVELS = ((80, "extreme_hot", "극단적 과열"), (65, "hot", "과열"), (50, "warm", "다소 뜨거움"),
          (35, "neutral", "중립"), (20, "cool", "냉각"), (-1, "fear", "공포"))


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI."""
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def buffett_indicator(spx: pd.Series, equities: pd.Series, gdp: pd.Series) -> pd.Series:
    """Daily market-cap/GDP (%) using only data released by each date.

    Args:
        spx: Daily S&P 500 closes.
        equities: FRED NCBEILQ027S ($ millions, dated quarter start).
        gdp: FRED GDP ($ billions SAAR, dated quarter start).
    """
    def _released(s: pd.Series, lag_days: int) -> pd.DataFrame:
        qend = s.index + pd.offsets.QuarterEnd(0)
        return pd.DataFrame({"v": s.to_numpy(), "anchor": qend}, index=qend + pd.Timedelta(days=lag_days))

    days = spx.index
    eq = _released(equities, 75).reindex(days.union(_released(equities, 75).index)).ffill().reindex(days)
    gd = _released(gdp, 30)["v"].reindex(days.union(_released(gdp, 30).index)).ffill().reindex(days)
    spx_anchor = spx.reindex(spx.index.union(eq["anchor"].dropna().unique())).ffill()
    scale = spx / spx_anchor.reindex(eq["anchor"]).to_numpy()
    return (eq["v"] / 1000 * scale) / gd * 100


def breadth(u: pd.DataFrame) -> pd.DataFrame:
    """Daily % of members above 50/200-day MA, and net 52-week highs − lows."""
    ma200 = u.rolling(200, min_periods=200).mean()
    ma50 = u.rolling(50, min_periods=50).mean()
    hi = u.rolling(252, min_periods=252).max()
    lo = u.rolling(252, min_periods=252).min()
    valid = ma200.notna() & u.notna()
    n = valid.sum(axis=1).replace(0, np.nan)
    return pd.DataFrame({
        "above200": ((u > ma200) & valid).sum(axis=1) / n * 100,
        "above50": ((u > ma50) & valid).sum(axis=1) / n * 100,
        "net_highs": (((u >= hi) & valid).sum(axis=1) - ((u <= lo) & valid).sum(axis=1)) / n * 100,
        "members": n,
    }).where(n >= 300)


def component_panel(mk: pd.DataFrame, fred: dict[str, pd.Series], br: pd.DataFrame | None) -> pd.DataFrame:
    """Daily raw component values."""
    spx = mk["^GSPC"].dropna()
    cols = {
        "spx_ext200": (spx / spx.rolling(200).mean() - 1) * 100,
        "spx_rsi14": rsi(spx),
        "spx_ret1y": spx.pct_change(252, fill_method=None) * 100,
        "vix": mk["^VIX"],
        "vix_term": mk["^VIX"] / mk["^VIX3M"],
        "spec_3m": (mk["SPHB"] / mk["SPLV"]).pct_change(63, fill_method=None) * 100,
        "breadth200": br["above200"] if br is not None else None,
        "buffett": buffett_indicator(spx, fred["NCBEILQ027S"], fred["GDP"]),
        "credit": fred["BAA10Y"],
    }
    # Align on S&P 500 trading days; FRED credit spread is carried forward.
    return pd.DataFrame({
        k: (pd.Series(np.nan, index=spx.index) if v is None else v.reindex(spx.index, method="ffill" if k == "credit" else None))
        for k, v in cols.items()
    })


def score_panel(daily: pd.DataFrame) -> pd.DataFrame:
    """Weekly oriented percentile per component (100 = hottest)."""
    weekly = daily.resample(WEEK).last()
    out = {}
    for c in COMPONENTS:
        p = rolling_percentile(weekly[c.key], c.window_weeks, c.min_weeks)
        out[c.key] = p if c.hot_when == "high" else 100 - p
    return pd.DataFrame(out)


def composite(scores: pd.DataFrame) -> pd.Series:
    """Weighted mean of available scores; needs ≥70% of weight."""
    w = pd.Series({c.key: c.weight for c in COMPONENTS})
    wsum = scores.notna().mul(w, axis=1).sum(axis=1)
    val = scores.fillna(0).mul(w, axis=1).sum(axis=1) / wsum.replace(0, np.nan)
    return val.where(wsum >= 0.7 * w.sum())


def level(score: float) -> tuple[str, str]:
    """(key, Korean label) for a composite score."""
    for th, key, label in LEVELS:
        if score >= th:
            return key, label
    return LEVELS[-1][1], LEVELS[-1][2]


def _signal(score: float | None) -> str:
    if score is None or np.isnan(score):
        return "n/a"
    return "과열" if score >= 70 else ("냉각" if score <= 30 else "중립")


def build_overheat(mk: pd.DataFrame, fred: dict[str, pd.Series], universe_closes: pd.DataFrame | None,
                   universe: list[dict] | None, all_closes: pd.DataFrame | None = None,
                   all_members: list[dict] | None = None) -> dict:
    """Assemble ``data/overheat.json``.

    ``universe_*`` is the core S&P 1500 (feeds the score). ``all_*`` is the
    liquidity-filtered whole market (display only: ``breadth_all``).
    """
    br = breadth(universe_closes) if universe_closes is not None and not universe_closes.empty else None
    daily = component_panel(mk, fred, br)
    scores = score_panel(daily)
    comp = composite(scores).dropna()
    if comp.empty:
        raise RuntimeError("overheat composite has no valid weeks")

    asof = daily["spx_ext200"].dropna().index[-1]
    score = float(comp.iloc[-1])
    key, label = level(score)

    def _ago(weeks: int) -> float | None:
        sub = comp.iloc[:-weeks] if len(comp) > weeks else None
        return None if sub is None else round(score - float(sub.iloc[-1]), 1)

    components = []
    for c in COMPONENTS:
        v = daily[c.key].dropna()
        sc = scores[c.key].dropna()
        cur = None if sc.empty else float(sc.iloc[-1])
        components.append({
            "key": c.key, "label": c.label, "group": c.group, "unit": c.unit, "weight": c.weight,
            "desc": c.desc,
            "value": None if v.empty else round(float(v.iloc[-1]), 3),
            "date": None if v.empty else v.index[-1],
            "score": None if cur is None else round(cur, 1),
            "signal": _signal(cur),
        })

    hottest = sorted((x for x in components if x["score"] is not None),
                     key=lambda x: x["score"] * x["weight"], reverse=True)[:3]
    summary = f"과열 점수 {score:.0f}/100 ({label}). 가장 뜨거운 지표: " + ", ".join(
        f"{h['label']} {h['score']:.0f}" for h in hottest)

    out = {
        "asof": asof,
        "score": round(score, 1),
        "level": key,
        "level_label": label,
        "change_4w": _ago(4),
        "change_13w": _ago(13),
        "summary": summary,
        "components": components,
        "score_history": series_points(comp.loc[comp.index[-1] - pd.DateOffset(years=10):], 1),
        "method": "지표별 과거 백분위(10년, 버핏 지수는 20년. VIX·스프레드는 낮을수록 과열로 반전)를 가중평균. "
                  "80↑ 극단적 과열, 65~80 과열, 50~65 다소 뜨거움, 35~50 중립, 20~35 냉각, 20↓ 공포.",
    }
    if br is not None:
        out["breadth"] = _breadth_payload(br, universe_closes, universe,
                                          "현재 S&P 1500 구성 종목 기준 (과거 이력은 생존 편향으로 다소 높게 나옴)")
    if all_closes is not None and not all_closes.empty:
        br_all = breadth(all_closes)
        if br_all.dropna().shape[0]:
            out["breadth_all"] = _breadth_payload(
                br_all, all_closes, all_members,
                "미국 상장 보통주 전체 중 주가 $5 이상·일평균 거래대금 $100만 이상 종목 기준 (점수에는 미반영)")
    return out


def _breadth_payload(br: pd.DataFrame, u: pd.DataFrame, universe: list[dict] | None, note: str) -> dict:
    last = br.dropna().iloc[-1]
    recent = br.loc[br.index[-1] - pd.DateOffset(years=5):].resample(WEEK).last()
    payload = {
        "date": br.dropna().index[-1],
        "members": int(last["members"]),
        "above200": round(float(last["above200"]), 1),
        "above50": round(float(last["above50"]), 1),
        "net_highs": round(float(last["net_highs"]), 1),
        "history": {k: series_points(recent[k], 1) for k in ("above200", "above50", "net_highs")},
        "note": note,
    }
    if universe:
        sector_of = {r["yahoo"]: r["sector"] for r in universe}
        ma200 = u.rolling(200, min_periods=200).mean().iloc[-1]
        lastpx = u.ffill().iloc[-1]
        ok = ma200.notna() & lastpx.notna()
        above = (lastpx > ma200)[ok]
        by = above.groupby(above.index.map(sector_of)).agg(["mean", "size"])
        payload["by_sector"] = [
            {"sector": s, "above200": round(float(r["mean"]) * 100, 1), "members": int(r["size"])}
            for s, r in by.sort_values("mean", ascending=False).iterrows()
        ]
    return payload
