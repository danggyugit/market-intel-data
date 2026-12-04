"""Liquidity composite score (0-100).

Method
------
1. Build a weekly (Wednesday, H.4.1 date) panel of liquidity drivers.
2. Turn each driver into its percentile within the trailing 10 years
   (min 3 years), flipped where higher means *tighter* liquidity. NFCI is
   already a z-score, so it is mapped through the normal CDF instead.
3. Weighted average of available components = composite score.

Net liquidity = Fed total assets − Treasury General Account − reverse repo.

Publication lag: monthly M2 is dated the 1st of the month but published about
8 weeks later; NFCI is dated Friday and published the next Wednesday. Indexes
are shifted by those lags so the history never uses data before its release.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mi.io import series_points

WEEK = "W-WED"
WINDOW_WEEKS = 520     # 10 years
MIN_WEEKS = 156        # 3 years before a percentile is trusted
HISTORY_YEARS = 10

# Release lag (days) added to the observation date.
PUBLICATION_LAG = {"M2SL": 56, "NFCI": 5}


@dataclass(frozen=True)
class Component:
    """One driver of the composite."""

    key: str
    label: str
    unit: str
    weight: float
    loosening_when: str  # "high" or "low"
    desc: str
    scale: str = "percentile"  # "percentile" (10y rank) or "zscore" (already standardised)


COMPONENTS: tuple[Component, ...] = (
    Component("net_liq_13w", "순유동성 13주 변화", "%", 0.25, "high",
              "연준 자산 − TGA − 역레포. 늘면 시장에 돈이 풀리는 방향"),
    Component("reserves_13w", "지급준비금 13주 변화", "%", 0.10, "high",
              "은행 시스템의 현금 여유. 줄면 단기자금 시장 긴장"),
    Component("m2_yoy", "M2 전년비", "%", 0.15, "high",
              "광의 통화 증가율 (발표 지연 8주 반영)"),
    Component("baa_spread", "회사채 스프레드", "%p", 0.15, "low",
              "Baa 회사채 − 10년물. 넓어지면 신용 경색"),
    Component("nfci", "금융여건지수", "pt", 0.15, "low",
              "시카고 연준 NFCI (1971년 이후 평균 0, 표준편차 1). 0보다 낮으면 평균보다 완화적",
              scale="zscore"),
    Component("dollar_13w", "달러 13주 변화", "%", 0.10, "low",
              "달러 강세는 글로벌 유동성 축소 방향"),
    Component("real_rate_13w", "실질금리 13주 변화", "%p", 0.10, "low",
              "10년 TIPS 금리 상승은 위험자산 할인율 상승"),
)


def _weekly(s: pd.Series, fred_id: str) -> pd.Series:
    lag = PUBLICATION_LAG.get(fred_id, 0)
    if lag:
        s = s.copy()
        s.index = s.index + pd.Timedelta(days=lag)
    return s.resample(WEEK).last().ffill()


def net_liquidity(raw: dict[str, pd.Series]) -> pd.Series:
    """Weekly net liquidity in trillions of USD."""
    walcl = _weekly(raw["WALCL"], "WALCL")          # $ millions
    tga = _weekly(raw["WTREGEN"], "WTREGEN")        # $ millions
    rrp = _weekly(raw["RRPONTSYD"], "RRPONTSYD")    # $ billions
    df = pd.concat({"walcl": walcl, "tga": tga, "rrp": rrp * 1000}, axis=1).dropna()
    return (df["walcl"] - df["tga"] - df["rrp"]) / 1e6


def component_panel(raw: dict[str, pd.Series]) -> pd.DataFrame:
    """Weekly raw component values (before percentile ranking)."""
    nl = net_liquidity(raw)
    m2 = _weekly(raw["M2SL"].pct_change(12, fill_method=None) * 100, "M2SL")
    panel = pd.concat(
        {
            "net_liq_13w": nl.pct_change(13, fill_method=None) * 100,
            "reserves_13w": _weekly(raw["WRESBAL"], "WRESBAL").pct_change(13, fill_method=None) * 100,
            "m2_yoy": m2,
            "baa_spread": _weekly(raw["BAA10Y"], "BAA10Y"),
            "nfci": _weekly(raw["NFCI"], "NFCI"),
            "dollar_13w": _weekly(raw["DTWEXBGS"], "DTWEXBGS").pct_change(13, fill_method=None) * 100,
            "real_rate_13w": _weekly(raw["DFII10"], "DFII10").diff(13),
        },
        axis=1,
    )
    # Drop the trailing partial week if nothing new landed in it.
    return panel.loc[: nl.index.max()]


def rolling_percentile(s: pd.Series, window: int = WINDOW_WEEKS, min_periods: int = MIN_WEEKS) -> pd.Series:
    """Percentile (0-100) of each value within its trailing window."""
    def _rank(a: np.ndarray) -> float:
        a = a[~np.isnan(a)]
        if len(a) < min_periods:
            return np.nan
        return float((a <= a[-1]).mean() * 100)

    return s.rolling(window, min_periods=min_periods).apply(_rank, raw=True)


def _erf(x: pd.Series) -> pd.Series:
    """Vectorised error function (Abramowitz-Stegun 7.1.26, |err| < 1.5e-7)."""
    a = x.to_numpy(dtype=float)
    sign = np.sign(a)
    a = np.abs(a)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return pd.Series(sign * (1 - poly * np.exp(-a * a)), index=x.index)


def score_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Oriented percentile per component (100 = most loosening)."""
    out = {}
    for c in COMPONENTS:
        if c.scale == "zscore":
            # Standard normal CDF: z=0 → 50, z=-1 → 84 (for "low" = loosening).
            p = 50 * (1 + _erf(panel[c.key] / np.sqrt(2)))
        else:
            p = rolling_percentile(panel[c.key])
        out[c.key] = p if c.loosening_when == "high" else 100 - p
    return pd.DataFrame(out)


def composite(scores: pd.DataFrame) -> pd.Series:
    """Weighted mean of available component scores; weights renormalised.

    Requires at least 70% of total weight present, else NaN.
    """
    w = pd.Series({c.key: c.weight for c in COMPONENTS})
    avail = scores.notna()
    wsum = avail.mul(w, axis=1).sum(axis=1)
    val = scores.fillna(0).mul(w, axis=1).sum(axis=1) / wsum.replace(0, np.nan)
    return val.where(wsum >= 0.7 * w.sum())


def regime(score: float) -> tuple[str, str]:
    """Return (key, Korean label) for a composite score."""
    if score >= 65:
        return "abundant", "유동성 풍부"
    if score >= 50:
        return "expanding", "완만한 확장"
    if score >= 35:
        return "neutral_tight", "중립 · 다소 긴축"
    return "tight", "유동성 긴축"


def _signal(score: float | None) -> str:
    if score is None or np.isnan(score):
        return "n/a"
    return "완화" if score >= 60 else ("긴축" if score <= 40 else "중립")


def build_liquidity(raw: dict[str, pd.Series]) -> dict:
    """Assemble ``data/liquidity.json``."""
    panel = component_panel(raw)
    scores = score_panel(panel)
    comp = composite(scores).dropna()
    if comp.empty:
        raise RuntimeError("liquidity composite has no valid weeks")

    asof = comp.index[-1]
    score = float(comp.iloc[-1])
    rkey, rlabel = regime(score)

    def _ago(weeks: int) -> float | None:
        sub = comp.loc[: asof - pd.Timedelta(weeks=weeks)]
        return None if sub.empty else round(score - float(sub.iloc[-1]), 1)

    components = []
    for c in COMPONENTS:
        v = panel[c.key].loc[:asof].dropna()
        sc = scores[c.key].loc[:asof].dropna()
        cur = None if sc.empty else float(sc.iloc[-1])
        components.append({
            "key": c.key,
            "label": c.label,
            "unit": c.unit,
            "weight": c.weight,
            "desc": c.desc,
            "value": None if v.empty else round(float(v.iloc[-1]), 3),
            "score": None if cur is None else round(cur, 1),
            "signal": _signal(cur),
        })

    nl = net_liquidity(raw)
    nl_recent = nl.loc[nl.index[-1] - pd.DateOffset(years=5):]
    hist_start = asof - pd.DateOffset(years=HISTORY_YEARS)

    spx = raw.get("SP500")
    overlay = None
    if spx is not None and not spx.empty:
        overlay = series_points(spx.resample(WEEK).last().dropna().loc[nl_recent.index[0]:], 2)

    drivers = sorted(
        (x for x in components if x["score"] is not None),
        key=lambda x: abs(x["score"] - 50) * x["weight"],
        reverse=True,
    )[:3]
    summary = f"유동성 점수 {score:.0f}/100 ({rlabel}). 주요 요인: " + ", ".join(
        f"{d['label']} {d['signal']}" for d in drivers
    )

    return {
        "asof": asof,
        "score": round(score, 1),
        "regime": rkey,
        "regime_label": rlabel,
        "change_4w": _ago(4),
        "change_13w": _ago(13),
        "summary": summary,
        "components": components,
        "net_liquidity": {
            "unit": "조$",
            "latest": round(float(nl.iloc[-1]), 4),
            "date": nl.index[-1],
            "change_4w": round(float(nl.iloc[-1] - nl.iloc[-5]), 4) if len(nl) > 5 else None,
            "change_13w": round(float(nl.iloc[-1] - nl.iloc[-14]), 4) if len(nl) > 14 else None,
            "history": series_points(nl_recent),
            "spx_overlay": overlay,
        },
        "score_history": series_points(comp.loc[hist_start:], 1),
        "method": "각 요인의 10년 백분위(긴축 방향은 반전, NFCI는 정규분포 환산)를 가중평균. 65↑ 풍부, 50~65 확장, 35~50 중립·다소 긴축, 35↓ 긴축.",
    }
