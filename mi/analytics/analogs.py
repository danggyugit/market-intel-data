"""Market regime ("국면 분석"): where are we, which past weeks looked like
now, what worked after them, which stocks — and did this method work before?

Method
------
1. **State panel** — 31 weekly (Friday) features in 8 groups: growth and
   jobs, inflation, rates/policy, liquidity/credit, the stock market itself,
   commodities/dollar, uncertainty and market leadership (tech relative
   strength, growth vs value, semiconductor trend and drawdown). Monthly and weekly macro series are
   shifted by their *release* lag, so each week only sees what had been
   published by then.
2. **Distance** — each feature becomes a robust z-score (median / MAD).
   Distance to now = root of the group-weighted mean squared z gap, every
   group weighted equally so 5 market features cannot outvote 3 inflation
   ones. Missing features are skipped (≥ 70% must be present).
3. **Analog episodes** — the nearest week, then the next nearest that is at
   least 26 weeks away from any chosen one, … (8 episodes). The last 52
   weeks are excluded: they are "now", not history.
4. **What followed** — 3/6/12-month returns after each episode for indices,
   sectors, styles and other assets (sectors/styles vs the S&P 500),
   GICS sub-industries and S&P 1500 stocks (vs the S&P 1500 equal weight).
5. **Stock picks** — per stock: average excess return after the episodes,
   shrunk toward 0 by the number of episodes it existed in, blended 50/50
   with its sub-industry's analog record.
6. **Walk-forward test** — every 4 weeks since 2010 the whole procedure is
   re-run using only data available at that date (scaling included), and
   the predictions are compared with what happened in the next 26 weeks.

Caveats shown on the page: overlapping test windows (not independent), and
stocks are *today's* S&P 1500 (survivorship flatters absolute returns; the
excess-vs-equal-weight comparison is affected less).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEK = "W-FRI"
HORIZONS = (13, 26, 52)
MAIN_H = 26
EXCLUDE_RECENT = 52
EPISODE_GAP = 26
N_EPISODES = 8
MIN_FEATURE_SHARE = 0.7
MIN_STOCK_EPISODES = 4
STOCK_SHRINK = 3
INDUSTRY_MIN_MEMBERS = 3
N_PICKS = 30
N_AVOID = 15
TEST_START = "2010-01-01"
TEST_STEP = 4

# Days from the observation date to its release (monthly series are dated the
# 1st of the month they describe).
RELEASE_LAG = {
    "UNRATE": 36, "PAYEMS": 36, "CPIAUCSL": 44, "CPILFESL": 44, "INDPRO": 47,
    "M2SL": 56, "ICSA": 5, "NFCI": 5,
}

GROUPS: dict[str, str] = {
    "growth": "경기·고용",
    "inflation": "물가",
    "policy": "금리·통화정책",
    "liquidity": "유동성·신용",
    "market": "주식시장",
    "commodity": "원자재·달러",
    "uncertainty": "불확실성",
    "leadership": "주도주 흐름",
}


@dataclass(frozen=True)
class Feature:
    """One state variable."""

    key: str
    label: str
    group: str
    unit: str
    desc: str
    digits: int = 1


FEATURES: tuple[Feature, ...] = (
    Feature("unrate_gap", "실업률 − 12개월 최저", "growth", "%p",
            "0.5%p를 넘으면 과거 경기침체 초입과 비슷 (삼의 법칙 계열)", 2),
    Feature("claims_26w", "실업수당 청구 6개월 변화", "growth", "%", "신규 청구 4주 평균의 26주 변화"),
    Feature("payrolls_3m", "비농업고용 3개월 평균 증감", "growth", "천명", "월평균 일자리 증가", 0),
    Feature("indpro_yoy", "산업생산 전년비", "growth", "%", "제조·광업·유틸리티 생산"),
    Feature("core_cpi", "근원 CPI 전년비", "inflation", "%", "식품·에너지 제외 물가"),
    Feature("core_cpi_6m", "근원 CPI 6개월 방향", "inflation", "%p", "전년비가 6개월 전보다 오르면 +", 2),
    Feature("bei10y", "10년 기대인플레", "inflation", "%", "채권시장이 보는 향후 10년 물가", 2),
    Feature("fed_funds", "연방기금금리", "policy", "%", "연준 정책금리 수준", 2),
    Feature("fed_6m", "기준금리 6개월 변화", "policy", "%p", "+면 인상 중, −면 인하 중", 2),
    Feature("ust10y", "국채 10년 금리", "policy", "%", "장기 금리 수준", 2),
    Feature("curve", "장단기차 (10년−3개월)", "policy", "%p", "음수 = 역전 (과거 침체 선행)", 2),
    Feature("real10y", "10년 실질금리", "policy", "%", "물가를 뺀 금리 (할인율)", 2),
    Feature("liq_score", "유동성 점수", "liquidity", "점", "대시보드 유동성 종합 점수 (높을수록 완화)", 0),
    Feature("nfci", "금융여건지수", "liquidity", "pt", "0보다 낮으면 평균보다 완화적", 2),
    Feature("baa_spread", "회사채 스프레드", "liquidity", "%p", "Baa 회사채 − 10년물", 2),
    Feature("m2_yoy", "M2 전년비", "liquidity", "%", "통화량 증가율"),
    Feature("spx_6m", "S&P 500 6개월 수익률", "market", "%", "최근 추세"),
    Feature("spx_ext200", "200일선 이격도", "market", "%", "장기 추세선 대비 위치"),
    Feature("spx_dd", "52주 고점 대비", "market", "%", "고점에서 얼마나 내려왔나"),
    Feature("vix", "VIX", "market", "pt", "옵션시장 공포"),
    Feature("heat_score", "과열 점수", "market", "점", "대시보드 과열 종합 점수 (높을수록 뜨거움)", 0),
    Feature("oil_6m", "유가 6개월 변화", "commodity", "%", "WTI 원유"),
    Feature("cu_au_6m", "구리/금 비율 6개월 변화", "commodity", "%", "경기 기대(구리) 대 안전 선호(금)"),
    Feature("dollar_6m", "달러 6개월 변화", "commodity", "%", "달러 인덱스"),
    Feature("epu", "경제정책 불확실성", "uncertainty", "pt", "뉴스 기반 EPU 30일 평균", 0),
    Feature("gpr", "지정학 리스크", "uncertainty", "pt", "GPR 지수 4주 평균", 0),
    # Leadership: lets the analog search tell "leaders cracking" from "leaders running".
    Feature("tech_rel_6m", "기술주 6개월 상대 성과", "leadership", "%p", "XLK 6개월 수익률 − S&P 500"),
    Feature("tech_dd", "기술주 52주 고점 대비", "leadership", "%", "XLK가 고점에서 얼마나 내려왔나"),
    Feature("growth_value_6m", "성장주 − 가치주 6개월", "leadership", "%", "IVW ÷ IVE 6개월 변화"),
    Feature("semis_6m", "반도체 6개월 수익률", "leadership", "%", "S&P 1500 반도체·장비 동일가중"),
    Feature("semis_dd", "반도체 52주 고점 대비", "leadership", "%", "반도체·장비 동일가중 지수의 고점 대비 낙폭"),
)
FEATURE_KEYS = [f.key for f in FEATURES]
LEADERSHIP_KEYS = [f.key for f in FEATURES if f.group == "leadership"]
MACRO_KEYS = [k for k in FEATURE_KEYS if k not in LEADERSHIP_KEYS]   # the original 26
SEMI_INDUSTRIES = ("Semiconductors", "Semiconductor Materials & Equipment")

# (key, yahoo symbol, label, group). Equity groups are judged vs the S&P 500.
ASSETS: tuple[tuple[str, str, str, str], ...] = (
    ("spx", "^GSPC", "S&P 500", "index"),
    ("ndx", "^NDX", "나스닥 100", "index"),
    ("rut", "^RUT", "러셀 2000 (소형주)", "index"),
    ("XLK", "XLK", "기술", "sector"),
    ("XLC", "XLC", "커뮤니케이션", "sector"),
    ("XLY", "XLY", "경기소비재", "sector"),
    ("XLP", "XLP", "필수소비재", "sector"),
    ("XLF", "XLF", "금융", "sector"),
    ("XLV", "XLV", "헬스케어", "sector"),
    ("XLI", "XLI", "산업재", "sector"),
    ("XLE", "XLE", "에너지", "sector"),
    ("XLB", "XLB", "소재", "sector"),
    ("XLU", "XLU", "유틸리티", "sector"),
    ("XLRE", "XLRE", "부동산", "sector"),
    ("value", "IVE", "가치주", "style"),
    ("growth", "IVW", "성장주", "style"),
    ("equal", "RSP", "동일가중", "style"),
    ("highbeta", "SPHB", "고베타", "style"),
    ("lowvol", "SPLV", "저변동성", "style"),
    ("momentum", "MTUM", "모멘텀", "style"),
    ("tlt", "TLT", "미 장기국채", "other"),
    ("gold", "GC=F", "금", "other"),
    ("oil", "CL=F", "원유", "other"),
    ("copper", "HG=F", "구리", "other"),
    ("dollar", "DX-Y.NYB", "달러 인덱스", "other"),
    ("btc", "BTC-USD", "비트코인", "other"),
)
ASSET_GROUPS = {"index": "지수", "sector": "섹터 (S&P 500 대비)", "style": "스타일 (S&P 500 대비)", "other": "기타 자산"}
# Sectors with full history: the walk-forward sector test uses only these.
CORE_SECTORS = ["XLK", "XLY", "XLP", "XLF", "XLV", "XLI", "XLE", "XLB", "XLU"]

# Context for analog dates (inclusive month ranges).
PERIODS: tuple[tuple[str, str, str], ...] = (
    ("2005-01", "2006-06", "연준 연속 인상 · 주택 붐"),
    ("2006-07", "2007-07", "금리 동결 · 주택 경기 정점"),
    ("2007-08", "2008-08", "서브프라임 위기 확산"),
    ("2008-09", "2009-03", "글로벌 금융위기"),
    ("2009-04", "2010-03", "금융위기 후 반등 · QE1"),
    ("2010-04", "2010-10", "유럽 재정위기 1차"),
    ("2010-11", "2011-06", "QE2 · 원자재 랠리"),
    ("2011-07", "2011-12", "미 신용등급 강등 · 유럽 위기"),
    ("2012-01", "2013-04", "유럽 위기 진정 · QE3"),
    ("2013-05", "2013-12", "테이퍼 텐트럼"),
    ("2014-01", "2014-06", "테이퍼링 진행"),
    ("2014-07", "2016-02", "유가 폭락 · 달러 강세 · 중국 쇼크"),
    ("2016-03", "2016-12", "유가 회복 · 리플레이션 기대"),
    ("2017-01", "2018-01", "저변동 동반 성장"),
    ("2018-02", "2018-09", "변동성 쇼크 · 무역분쟁"),
    ("2018-10", "2018-12", "연준 긴축 우려 급락"),
    ("2019-01", "2019-12", "연준 방향 전환 · 보험성 인하"),
    ("2020-01", "2020-02", "코로나 직전"),
    ("2020-03", "2020-04", "코로나19 폭락"),
    ("2020-05", "2021-03", "팬데믹 부양 · 유동성 랠리"),
    ("2021-04", "2021-12", "인플레 상승 · 성장주 고점"),
    ("2022-01", "2022-10", "인플레 · 급격한 금리 인상 · 약세장"),
    ("2022-11", "2023-02", "인플레 정점 통과"),
    ("2023-03", "2023-05", "지역은행 위기"),
    ("2023-06", "2023-12", "AI 랠리 · 고금리 유지"),
    ("2024-01", "2024-07", "AI 주도 상승"),
    ("2024-08", "2024-12", "금리 인하 개시"),
    ("2025-01", "2025-05", "관세 충격"),
    ("2025-06", "2025-12", "관세 충격 이후 회복"),
)

QUADRANTS = {
    (1, 1): ("reflation", "경기 개선 · 물가 상승", "리플레이션 — 경기와 물가가 같이 오르는 구간"),
    (1, -1): ("goldilocks", "경기 개선 · 물가 둔화", "골디락스 — 성장은 좋고 물가 부담은 줄어드는 구간"),
    (-1, 1): ("stagflation", "경기 둔화 · 물가 상승", "스태그플레이션 위험 — 성장은 꺾이는데 물가는 오르는 구간"),
    (-1, -1): ("disinflation", "경기 둔화 · 물가 둔화", "디스인플레이션 둔화 — 경기와 물가가 함께 식는 구간"),
}


# ── state panel ─────────────────────────────────────────────────
def _released(s: pd.Series, fred_id: str, ffill_weeks: int = 10) -> pd.Series:
    """Weekly series as known on each Friday (release lag applied)."""
    s = s.dropna()
    lag = RELEASE_LAG.get(fred_id, 1)
    s = s.copy()
    s.index = s.index + pd.Timedelta(days=lag)
    return s.resample(WEEK).last().ffill(limit=ffill_weeks)


def _monthly(s: pd.Series) -> pd.Series:
    # Interpolate isolated missing months (e.g. releases skipped in a shutdown).
    return s.dropna().resample("MS").last().interpolate(limit=2, limit_area="inside")


def _wk(s: pd.Series) -> pd.Series:
    return s.dropna().resample(WEEK).last()


def state_panel(
    mk: pd.DataFrame,
    fred: dict[str, pd.Series],
    gpr_ma7: pd.Series | None = None,
    liq_score: pd.Series | None = None,
    heat_score: pd.Series | None = None,
    core_close: pd.DataFrame | None = None,
    members: list[dict] | None = None,
) -> pd.DataFrame:
    """Weekly state features (columns = ``FEATURE_KEYS``).

    ``core_close`` + ``members`` (GICS sub-industry) enable the semiconductor
    features; without them those columns stay empty and are skipped.
    """
    f = fred
    cols: dict[str, pd.Series] = {}

    def has(*ids: str) -> bool:
        return all(i in f and f[i] is not None and not f[i].dropna().empty for i in ids)

    if has("UNRATE"):
        u = _monthly(f["UNRATE"])
        cols["unrate_gap"] = _released(u - u.rolling(12, min_periods=12).min(), "UNRATE")
    if has("ICSA"):
        c = f["ICSA"].dropna().rolling(4).mean()
        cols["claims_26w"] = _released(c.pct_change(26, fill_method=None) * 100, "ICSA")
    if has("PAYEMS"):
        cols["payrolls_3m"] = _released(_monthly(f["PAYEMS"]).diff().rolling(3).mean(), "PAYEMS")
    if has("INDPRO"):
        cols["indpro_yoy"] = _released(_monthly(f["INDPRO"]).pct_change(12, fill_method=None) * 100, "INDPRO")
    if has("CPILFESL"):
        yoy = _monthly(f["CPILFESL"]).pct_change(12, fill_method=None) * 100
        cols["core_cpi"] = _released(yoy, "CPILFESL")
        cols["core_cpi_6m"] = _released(yoy.diff(6), "CPILFESL")
    if has("T10YIE"):
        cols["bei10y"] = _released(f["T10YIE"], "T10YIE")
    if has("DFF"):
        ff = _wk(f["DFF"])
        cols["fed_funds"] = _released(f["DFF"], "DFF")
        cols["fed_6m"] = ff.diff(26).reindex(cols["fed_funds"].index).ffill(limit=2)
    if has("DGS10"):
        cols["ust10y"] = _released(f["DGS10"], "DGS10")
    if has("T10Y3M"):
        cols["curve"] = _released(f["T10Y3M"], "T10Y3M")
    if has("DFII10"):
        cols["real10y"] = _released(f["DFII10"], "DFII10")
    if liq_score is not None:
        cols["liq_score"] = _wk(liq_score).ffill(limit=2)
    if has("NFCI"):
        cols["nfci"] = _released(f["NFCI"], "NFCI")
    if has("BAA10Y"):
        cols["baa_spread"] = _released(f["BAA10Y"], "BAA10Y")
    if has("M2SL"):
        cols["m2_yoy"] = _released(_monthly(f["M2SL"]).pct_change(12, fill_method=None) * 100, "M2SL")

    spx = mk["^GSPC"].dropna() if "^GSPC" in mk else pd.Series(dtype=float)
    if not spx.empty:
        w = _wk(spx)
        cols["spx_6m"] = w.pct_change(26, fill_method=None) * 100
        cols["spx_ext200"] = _wk((spx / spx.rolling(200).mean() - 1) * 100)
        cols["spx_dd"] = _wk((spx / spx.rolling(252, min_periods=200).max() - 1) * 100)
    if "^VIX" in mk:
        cols["vix"] = _wk(mk["^VIX"])
    if heat_score is not None:
        cols["heat_score"] = _wk(heat_score)
    if "CL=F" in mk:
        oil = mk["CL=F"].where(mk["CL=F"] > 1)
        cols["oil_6m"] = _wk(oil.ffill()).pct_change(26, fill_method=None) * 100
    if "HG=F" in mk and "GC=F" in mk:
        cols["cu_au_6m"] = _wk(mk["HG=F"] / mk["GC=F"]).pct_change(26, fill_method=None) * 100
    if "DX-Y.NYB" in mk:
        cols["dollar_6m"] = _wk(mk["DX-Y.NYB"]).pct_change(26, fill_method=None) * 100
    if has("USEPUINDXD"):
        cols["epu"] = _released(f["USEPUINDXD"].dropna().rolling(30, min_periods=20).mean(), "USEPUINDXD")
    if gpr_ma7 is not None and not gpr_ma7.dropna().empty:
        cols["gpr"] = _wk(gpr_ma7).rolling(4, min_periods=2).mean()

    # ── leadership
    def wk_ret(sym: str, h: int = 26) -> pd.Series | None:
        return _wk(mk[sym]).pct_change(h, fill_method=None) * 100 if sym in mk else None

    if "XLK" in mk and not spx.empty:
        cols["tech_rel_6m"] = wk_ret("XLK") - wk_ret("^GSPC")
        xlk = mk["XLK"].dropna()
        cols["tech_dd"] = _wk((xlk / xlk.rolling(252, min_periods=200).max() - 1) * 100)
    if "IVW" in mk and "IVE" in mk:
        cols["growth_value_6m"] = _wk(mk["IVW"] / mk["IVE"]).pct_change(26, fill_method=None) * 100
    semis = semis_index(core_close, members)
    if semis is not None:
        cols["semis_6m"] = semis.pct_change(26, fill_method=None) * 100
        cols["semis_dd"] = (semis / semis.rolling(52, min_periods=40).max() - 1) * 100

    panel = pd.DataFrame(cols).reindex(columns=FEATURE_KEYS)
    panel = panel.loc[panel.index >= pd.Timestamp("2005-01-01")]
    # Trim trailing weeks where the market itself has no data yet.
    last = spx.index.max() if not spx.empty else panel.index.max()
    return panel.loc[: last + pd.offsets.Week(weekday=4)]


def semis_index(core_close: pd.DataFrame | None, members: list[dict] | None) -> pd.Series | None:
    """Weekly equal-weight index of S&P 1500 semiconductor + equipment stocks."""
    if core_close is None or not members:
        return None
    syms = [_sym(m) for m in members if _industry(m) in SEMI_INDUSTRIES and _sym(m) in core_close.columns]
    if len(syms) < 5:
        return None
    w = core_close[syms].resample(WEEK).last()
    idx = _eq_weight_index(w, syms)
    return idx.where(w.notna().sum(axis=1) >= 5)


# Features whose raw scale is skewed: compare in logs.
LOG_FEATURES = {"vix", "epu", "gpr"}


def transform(panel: pd.DataFrame) -> pd.DataFrame:
    """Raw → comparison scale (logs for skewed fear/uncertainty gauges)."""
    out = panel.copy()
    for k in LOG_FEATURES & set(out.columns):
        out[k] = np.log(out[k].where(out[k] > 0))
    return out


def robust_z(x: pd.DataFrame, upto: pd.Timestamp | None = None) -> pd.DataFrame:
    """(x − median) / (1.4826·MAD), statistics from rows ≤ ``upto``; clipped ±4."""
    ref = x if upto is None else x.loc[:upto]
    med = ref.median()
    mad = (ref - med).abs().median() * 1.4826
    mad = mad.where(mad > 1e-9, ref.std())
    return ((x - med) / mad).clip(-4, 4)


def _group_index(keys: list[str] | None = None) -> dict[str, list[int]]:
    """Group → column positions within ``keys`` (default: all features)."""
    keys = keys or FEATURE_KEYS
    group_of = {f.key: f.group for f in FEATURES}
    g: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        g.setdefault(group_of[k], []).append(i)
    return g


def distances(z: pd.DataFrame, target: pd.Series, keys: list[str] | None = None) -> pd.Series:
    """Group-weighted RMS z distance of every row to ``target`` over ``keys``."""
    keys = keys or FEATURE_KEYS
    Z = z.reindex(columns=keys).to_numpy(dtype=float)
    t = target.reindex(keys).to_numpy(dtype=float)
    d2 = (Z - t) ** 2
    present = ~np.isnan(d2)
    gsum = np.zeros(len(Z))
    gcnt = np.zeros(len(Z))
    with np.errstate(invalid="ignore", divide="ignore"):
        for idx in _group_index(keys).values():
            sub = d2[:, idx]
            n = (~np.isnan(sub)).sum(axis=1)
            m = np.where(n > 0, np.nansum(sub, axis=1) / np.maximum(n, 1), np.nan)
            ok = ~np.isnan(m)
            gsum[ok] += m[ok]
            gcnt[ok] += 1
        d = np.sqrt(gsum / gcnt)
    share = present.sum(axis=1) / max(int((~np.isnan(t)).sum()), 1)
    d[share < MIN_FEATURE_SHARE] = np.nan
    return pd.Series(d, index=z.index)


def pick_episodes(dist: pd.Series, n: int = N_EPISODES, gap: int = EPISODE_GAP) -> list[pd.Timestamp]:
    """Nearest weeks, each at least ``gap`` weeks from those already chosen."""
    chosen: list[pd.Timestamp] = []
    for t in dist.dropna().sort_values().index:
        if all(abs((t - c).days) >= gap * 7 for c in chosen):
            chosen.append(t)
            if len(chosen) == n:
                break
    return chosen


def period_label(t: pd.Timestamp) -> str | None:
    ym = t.strftime("%Y-%m")
    for a, b, label in PERIODS:
        if a <= ym <= b:
            return label
    return None


def quadrant_series(raw: pd.DataFrame) -> pd.DataFrame:
    """Growth / inflation direction per week (+1 / −1)."""
    g_parts = []
    if "indpro_yoy" in raw:
        g_parts.append(robust_z(raw[["indpro_yoy"]].diff(26))["indpro_yoy"])
    if "unrate_gap" in raw:
        g_parts.append(-robust_z(raw[["unrate_gap"]])["unrate_gap"])
    if "claims_26w" in raw:
        g_parts.append(-robust_z(raw[["claims_26w"]])["claims_26w"])
    if "payrolls_3m" in raw:
        p = raw["payrolls_3m"]
        g_parts.append(robust_z((p - p.rolling(52, min_periods=26).mean()).to_frame("p"))["p"])
    growth = pd.concat(g_parts, axis=1).mean(axis=1) if g_parts else pd.Series(dtype=float)
    i_parts = []
    if "core_cpi_6m" in raw:
        i_parts.append(robust_z(raw[["core_cpi_6m"]])["core_cpi_6m"])
    if "bei10y" in raw:
        i_parts.append(robust_z(raw[["bei10y"]].diff(26))["bei10y"])
    infl = pd.concat(i_parts, axis=1).mean(axis=1) if i_parts else pd.Series(dtype=float)
    return pd.DataFrame({"growth": growth, "inflation": infl})


def _quad(g: float, i: float) -> tuple[str, str, str] | None:
    if np.isnan(g) or np.isnan(i):
        return None
    return QUADRANTS[(1 if g >= 0 else -1, 1 if i >= 0 else -1)]


# ── forward returns ─────────────────────────────────────────────
def forward_returns(weekly_close: pd.DataFrame, h: int) -> pd.DataFrame:
    """% return from each week-end to ``h`` weeks later (NaN when unknown)."""
    return (weekly_close.shift(-h) / weekly_close - 1) * 100


def _eq_weight_index(weekly_close: pd.DataFrame, cols: list[str]) -> pd.Series:
    r = weekly_close[cols].pct_change(fill_method=None).clip(-0.5, 0.5).mean(axis=1, skipna=True)
    return (1 + r.fillna(0)).cumprod()


def industry_indices(weekly_close: pd.DataFrame, members: list[dict]) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Equal-weight weekly index per GICS sub-industry (≥3 members)."""
    groups: dict[str, list[str]] = {}
    meta: dict[str, dict] = {}
    for m in members:
        sym, ind = _sym(m), _industry(m)
        if ind and sym in weekly_close.columns:
            groups.setdefault(ind, []).append(sym)
            meta.setdefault(ind, {"sector": m.get("sector"), "members": 0})
    cols = {}
    for ind, syms in groups.items():
        if len(syms) >= INDUSTRY_MIN_MEMBERS:
            idx = _eq_weight_index(weekly_close, syms)
            # Start the index when at least 3 members have prices.
            live = weekly_close[syms].notna().sum(axis=1) >= INDUSTRY_MIN_MEMBERS
            cols[ind] = idx.where(live)
            meta[ind]["members"] = len(syms)
    return pd.DataFrame(cols), {k: v for k, v in meta.items() if k in cols}


def _sym(m: dict) -> str:
    return m.get("yahoo") or m["ticker"].replace(".", "-")


def _industry(m: dict) -> str | None:
    return m.get("industry") or m.get("sub_industry")


def _summ(vals: np.ndarray, w: np.ndarray | None = None) -> dict | None:
    ok = ~np.isnan(vals)
    if ok.sum() == 0:
        return None
    v = vals[ok]
    return {
        "mean": round(float(v.mean()), 2),
        "median": round(float(np.median(v)), 2),
        "hit": round(float((v > 0).mean() * 100)),
        "n": int(ok.sum()),
        "min": round(float(v.min()), 1),
        "max": round(float(v.max()), 1),
    }


def score_stocks(
    eps: list[pd.Timestamp],
    stock_fwd: pd.DataFrame,
    bench_fwd: pd.Series,
    ind_fwd: pd.DataFrame,
    ind_of: dict[str, str],
) -> pd.DataFrame:
    """Per-stock analog record and score.

    Ranking is by *cross-sectional percentile* in each episode, not by raw
    return, so a few very volatile stocks with one huge episode cannot top
    the list. Rank 50 = average stock. Each record is shrunk toward 50 by
    the number of episodes the stock (or industry) existed in.
    """
    rows = stock_fwd.reindex(eps)
    ex = rows.sub(bench_fwd.reindex(eps), axis=0)
    rank = ex.rank(axis=1, pct=True) * 100
    n = ex.notna().sum()
    mean = ex.clip(-100, 300).mean()
    hit = (ex > 0).sum() / n.replace(0, np.nan) * 100
    shrunk = 50 + (rank.mean() - 50) * n / (n + STOCK_SHRINK)
    ind_rank = ind_fwd.reindex(eps).rank(axis=1, pct=True) * 100
    ind_n = ind_rank.notna().sum()
    ind_score = 50 + (ind_rank.mean() - 50) * ind_n / (ind_n + STOCK_SHRINK)
    ind_mean = ind_score.reindex([ind_of.get(s) for s in ex.columns]).to_numpy()
    out = pd.DataFrame({"mean": mean, "hit": hit, "n": n, "rank": rank.mean(), "shrunk": shrunk,
                        "ind": ind_mean}, index=ex.columns)
    out["score"] = 0.5 * out["shrunk"] + 0.5 * out["ind"].fillna(50)
    return out[out["n"] >= MIN_STOCK_EPISODES]


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 4:
        return np.nan
    ra = pd.Series(a[ok]).rank().to_numpy()
    rb = pd.Series(b[ok]).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


# ── walk-forward validation ─────────────────────────────────────
def walk_forward(
    x: pd.DataFrame,
    asset_w: pd.DataFrame,
    stock_w: pd.DataFrame | None,
    ind_w: pd.DataFrame | None,
    ind_of: dict[str, str],
    bench_w: pd.Series | None,
    h: int = MAIN_H,
    k: int = N_EPISODES,
    start: str = TEST_START,
    step: int = TEST_STEP,
    series: bool = True,
    keys: list[str] | None = None,
) -> dict:
    """Re-run the method at past dates with only the data known then."""
    ind_fwd = forward_returns(ind_w, h) if ind_w is not None else None
    afwd = forward_returns(asset_w, h)
    sect = [s for s in CORE_SECTORS if s in afwd.columns]
    sec_ex = afwd[sect].sub(afwd["^GSPC"], axis=0)
    past_ex = (asset_w[sect].pct_change(h, fill_method=None) * 100).sub(
        asset_w["^GSPC"].pct_change(h, fill_method=None) * 100, axis=0)
    stock_fwd = forward_returns(stock_w, h) if stock_w is not None else None
    bench_fwd = forward_returns(bench_w.to_frame("b"), h)["b"] if bench_w is not None else None

    last_known = x.index[-1] - pd.Timedelta(weeks=h)
    tests = [t for t in x.index[x.index >= pd.Timestamp(start)] if t <= last_known][::step]
    rows = []
    for T in tests:
        z = robust_z(x.loc[:T], upto=T)
        if z.loc[T].notna().mean() < MIN_FEATURE_SHARE:
            continue
        cand = z.loc[: T - pd.Timedelta(weeks=EXCLUDE_RECENT)]
        eps = pick_episodes(distances(cand, z.loc[T], keys), n=k)
        if len(eps) < 4:
            continue
        pred = sec_ex.reindex(eps).mean().to_numpy()
        real = sec_ex.loc[T].to_numpy()
        mom = past_ex.loc[T].to_numpy()
        order = np.argsort(-np.nan_to_num(pred, nan=-1e9))
        top, bot = order[:3], order[-3:]
        spx_pred = float(afwd["^GSPC"].reindex(eps).mean())
        spx_real = float(afwd["^GSPC"].loc[T])
        row = {
            "date": T.strftime("%Y-%m-%d"),
            "ic": _spearman(pred, real),
            "ic_mom": _spearman(mom, real),
            "spread": float(np.nanmean(real[top]) - np.nanmean(real[bot])),
            "spx_pred": spx_pred,
            "spx_real": spx_real,
        }
        if stock_fwd is not None and bench_fwd is not None and ind_fwd is not None:
            sc = score_stocks(eps, stock_fwd, bench_fwd, ind_fwd, ind_of)
            alive = stock_w.loc[T].notna()
            sc = sc[alive.reindex(sc.index).fillna(False)]
            if len(sc) >= N_PICKS * 3:
                real_ex = stock_fwd.loc[T] - bench_fwd.loc[T]
                picks = sc.nlargest(N_PICKS, "score").index
                avoid = sc.nsmallest(N_PICKS, "score").index
                row["picks"] = float(real_ex.reindex(picks).mean())
                row["avoid"] = float(real_ex.reindex(avoid).mean())
        rows.append(row)
    if not rows:
        return {}
    df = pd.DataFrame(rows)

    def stat(col: str) -> dict | None:
        if col not in df or df[col].notna().sum() == 0:
            return None
        v = df[col].dropna()
        return {"mean": round(float(v.mean()), 3), "hit": round(float((v > 0).mean() * 100)), "n": int(len(v))}

    spx_ok = df.dropna(subset=["spx_pred", "spx_real"])
    out = {
        "horizon_weeks": h,
        "episodes": k,
        "step_weeks": step,
        "start": df["date"].iloc[0],
        "end": df["date"].iloc[-1],
        "tests": len(df),
        "sector_ic": stat("ic"),
        "sector_ic_momentum": stat("ic_mom"),
        "sector_spread": stat("spread"),
        "spx_direction_hit": round(float(((spx_ok["spx_pred"] > 0) == (spx_ok["spx_real"] > 0)).mean() * 100)),
        "spx_up_share": round(float((spx_ok["spx_real"] > 0).mean() * 100)),
        "spx_pred_corr": round(float(np.corrcoef(spx_ok["spx_pred"], spx_ok["spx_real"])[0, 1]), 2),
        "picks": stat("picks"),
        "avoid": stat("avoid"),
    }
    if series:
        out["series"] = [
            [r["date"], _r(r["ic"], 2), _r(r["spread"], 1), _r(r.get("picks"), 1), _r(r.get("avoid"), 1)]
            for r in rows
        ]
    return out


def _r(v, d: int):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), d)


def recent_moves(
    asset_w: pd.DataFrame,
    stock_w: pd.DataFrame | None,
    ind_w: pd.DataFrame | None,
    ind_meta: dict[str, dict],
    bench_w: pd.Series | None,
    semis: pd.Series | None,
) -> dict:
    """What actually happened over the last 3 / 6 months (not a forecast)."""
    out: dict = {"horizons": [13, 26]}
    spx = asset_w["^GSPC"].dropna()

    def back(s: pd.Series, h: int) -> float | None:
        s = s.dropna()
        if len(s) <= h:
            return None
        return float(s.iloc[-1] / s.iloc[-1 - h] - 1) * 100

    rows = []
    for key, sym, label, group in ASSETS:
        if sym not in asset_w.columns or group not in ("index", "sector", "style"):
            continue
        r = {"key": key, "label": label, "group": group}
        for h in (13, 26):
            v = back(asset_w[sym], h)
            if v is not None and group != "index":
                v -= back(spx, h) or 0.0
            r[str(h)] = _r(v, 1)
        rows.append(r)
    out["assets"] = rows

    if ind_w is not None and bench_w is not None and not ind_w.empty:
        b = {h: back(bench_w, h) or 0.0 for h in (13, 26)}
        inds = []
        for ind in ind_w.columns:
            v26 = back(ind_w[ind], 26)
            if v26 is None:
                continue
            v13 = back(ind_w[ind], 13)
            inds.append({"name": ind, "sector": ind_meta.get(ind, {}).get("sector"),
                         "members": ind_meta.get(ind, {}).get("members"),
                         "13": _r(None if v13 is None else v13 - b[13], 1), "26": _r(v26 - b[26], 1)})
        inds.sort(key=lambda r: -(r["26"] or 0))
        out["industries_top"] = inds[:8]
        out["industries_bottom"] = inds[-8:][::-1]

    if semis is not None and semis.dropna().size > 60:
        s = semis.dropna()
        last52 = s.iloc[-52:]
        peak = last52.idxmax()
        out["semis"] = {
            "peak_date": peak.strftime("%Y-%m-%d"),
            "from_peak": _r((s.iloc[-1] / last52.max() - 1) * 100, 1),
            "ret_13": _r(back(s, 13), 1),
            "ret_26": _r(back(s, 26), 1),
            "ret_52": _r(back(s, 52), 1),
        }
    return out


# ── payload ─────────────────────────────────────────────────────
def build_regime(
    mk: pd.DataFrame,
    fred: dict[str, pd.Series],
    gpr_ma7: pd.Series | None,
    liq_score: pd.Series | None,
    heat_score: pd.Series | None,
    core_close: pd.DataFrame | None = None,
    members: list[dict] | None = None,
    validate: bool = True,
) -> dict:
    """Everything the /regime page shows."""
    raw = state_panel(mk, fred, gpr_ma7, liq_score, heat_score, core_close, members)
    x = transform(raw)
    z = robust_z(x)
    now = z.index[-1]
    # The current week may still lack a few late features: carry the last value.
    z_now = z.ffill(limit=6).loc[now]
    raw_now = raw.ffill(limit=6).loc[now]

    cand = z.loc[: now - pd.Timedelta(weeks=EXCLUDE_RECENT)]
    dist = distances(cand, z_now)
    eps = pick_episodes(dist)
    dist_pct = dist.rank(pct=True) * 100

    # Forward returns.
    asset_syms = [s for _, s, _, _ in ASSETS if s in mk.columns]
    asset_w = mk[asset_syms].resample(WEEK).last()
    afwd = {h: forward_returns(asset_w, h) for h in HORIZONS}
    spx_daily = mk["^GSPC"].dropna()

    quad = quadrant_series(raw)
    q_now = _quad(*quad.ffill(limit=8).loc[now].to_numpy())

    # ── 1. where are we
    feats = []
    hist_raw = raw.loc[: now]
    for f in FEATURES:
        v = raw_now.get(f.key)
        col = hist_raw[f.key].dropna()
        pct = None if v is None or np.isnan(v) or col.empty else round(float((col <= v).mean() * 100))
        feats.append({
            "key": f.key, "label": f.label, "group": f.group, "unit": f.unit, "desc": f.desc,
            "digits": f.digits,
            "value": None if v is None or np.isnan(v) else round(float(v), f.digits + 1),
            "pct": pct,
            "z": None if np.isnan(z_now.get(f.key, np.nan)) else round(float(z_now[f.key]), 2),
            "ago26": _r(raw[f.key].ffill(limit=6).shift(26).loc[now], f.digits + 1),
        })

    # ── 2. analogs
    episodes = []
    for t in eps:
        gap = (z.loc[t] - z_now).abs()
        per_group = {}
        for g, idx in _group_index().items():
            keys = [FEATURE_KEYS[i] for i in idx]
            v = gap[keys].dropna()
            per_group[g] = None if v.empty else round(float(np.sqrt((v ** 2).mean())), 2)
        ranked = gap.dropna().sort_values()
        after = {}
        for h in HORIZONS:
            v = afwd[h]["^GSPC"].get(t)
            after[str(h)] = _r(v, 1)
        window = spx_daily.loc[t : t + pd.Timedelta(weeks=MAIN_H)]
        mdd = float((window / window.iloc[0]).min() - 1) * 100 if len(window) > 1 else np.nan
        q = _quad(*quad.loc[t].to_numpy()) if t in quad.index else None
        episodes.append({
            "date": t.strftime("%Y-%m-%d"),
            "label": period_label(t),
            "distance": round(float(dist[t]), 2),
            "closeness_pct": round(100 - float(dist_pct[t]), 1),
            "quadrant": q[1] if q else None,
            "groups": per_group,
            "similar": list(ranked.index[:4]),
            "different": list(ranked.index[::-1][:4]),
            "values": {k: _r(raw.loc[t, k], 2) for k in FEATURE_KEYS},
            "spx_after": after,
            "spx_mdd": _r(mdd, 1),
        })

    # ── 3. what followed
    assets = []
    for key, sym, label, group in ASSETS:
        if sym not in asset_w.columns:
            continue
        per_h = {}
        per_ep = {}
        for h in HORIZONS:
            v = afwd[h][sym].reindex(eps)
            if group in ("sector", "style"):
                v = v - afwd[h]["^GSPC"].reindex(eps)
            per_h[str(h)] = _summ(v.to_numpy())
            per_ep[str(h)] = [_r(x_, 1) for x_ in v.to_numpy()]
        if per_h[str(MAIN_H)] is None:
            continue
        assets.append({"key": key, "label": label, "group": group, "excess": group in ("sector", "style"),
                       "stats": per_h, "episodes": per_ep})

    industries: list[dict] = []
    picks: list[dict] = []
    avoid: list[dict] = []
    stock_w = ind_fwd = bench_w = ind_w = None
    ind_meta: dict[str, dict] = {}
    ind_of: dict[str, str] = {}
    meta_by_sym: dict[str, dict] = {}
    if core_close is not None and members:
        stock_w = core_close.resample(WEEK).last()
        stock_w = stock_w.loc[:, stock_w.notna().sum() > 0]
        mem = [m for m in members if _sym(m) in stock_w.columns]
        meta_by_sym = {_sym(m): m for m in mem}
        ind_of = {_sym(m): _industry(m) for m in mem if _industry(m)}
        ind_w, ind_meta = industry_indices(stock_w, mem)
        bench_w = _eq_weight_index(stock_w, list(stock_w.columns))
        bench_fwd = {h: forward_returns(bench_w.to_frame("b"), h)["b"] for h in HORIZONS}
        ind_fwd_h = {h: forward_returns(ind_w, h) for h in HORIZONS}
        ind_fwd = ind_fwd_h[MAIN_H]
        for ind in ind_w.columns:
            stats = {}
            for h in HORIZONS:
                v = ind_fwd_h[h][ind].reindex(eps) - bench_fwd[h].reindex(eps)
                stats[str(h)] = _summ(v.to_numpy())
            s = stats[str(MAIN_H)]
            if s is None or s["n"] < MIN_STOCK_EPISODES:
                continue
            industries.append({"name": ind, "sector": ind_meta[ind]["sector"], "members": ind_meta[ind]["members"],
                               "stats": stats})
        industries.sort(key=lambda r: -r["stats"][str(MAIN_H)]["mean"] * r["stats"][str(MAIN_H)]["n"]
                        / (r["stats"][str(MAIN_H)]["n"] + STOCK_SHRINK))

        stock_fwd = forward_returns(stock_w, MAIN_H)
        sc = score_stocks(eps, stock_fwd, bench_fwd[MAIN_H], ind_fwd, ind_of)
        # Only stocks still trading now.
        sc = sc[stock_w.iloc[-1].reindex(sc.index).notna()]
        now_6m = (stock_w.iloc[-1] / stock_w.shift(26).iloc[-1] - 1) * 100
        ma40 = stock_w.rolling(40, min_periods=30).mean().iloc[-1]
        ext = (stock_w.iloc[-1] / ma40 - 1) * 100
        ex_rows = stock_fwd.reindex(eps).sub(bench_fwd[MAIN_H].reindex(eps), axis=0)

        def stock_row(sym: str) -> dict:
            m = meta_by_sym.get(sym, {})
            r = sc.loc[sym]
            return {
                "ticker": m.get("ticker", sym), "name": m.get("name"), "sector": m.get("sector"),
                "industry": _industry(m), "index": m.get("index"),
                "score": _r(r["score"], 1), "rank": _r(r["rank"], 0), "mean": _r(r["mean"], 1),
                "hit": _r(r["hit"], 0), "n": int(r["n"]), "ind": _r(r["ind"], 0), "now_6m": _r(now_6m.get(sym), 1), "ext": _r(ext.get(sym), 1),
                "dv": m.get("dollar_volume_m"),
                "episodes": [_r(v, 1) for v in ex_rows[sym].to_numpy()],
            }

        picks = [stock_row(s) for s in sc.nlargest(N_PICKS, "score").index]
        avoid = [stock_row(s) for s in sc.nsmallest(N_AVOID, "score").index]

    validation: dict = {}
    if validate:
        validation = walk_forward(x, asset_w, stock_w, ind_w, ind_of, bench_w)
        # Before/after the leadership group, same settings — shown side by side.
        keep = ("sector_ic", "sector_spread", "picks", "avoid", "spx_pred_corr", "spx_direction_hit", "tests")
        old = walk_forward(x, asset_w, stock_w, ind_w, ind_of, bench_w, series=False, keys=MACRO_KEYS)
        validation["feature_sets"] = [
            {"label": f"거시 지표 {len(MACRO_KEYS)}개 (이전 방식)", **{k_: old.get(k_) for k_ in keep}},
            {"label": f"거시 + 주도주 흐름 {len(FEATURE_KEYS)}개 (현재)", **{k_: validation.get(k_) for k_ in keep}},
        ]
        # Same test with other settings, so one lucky setting cannot pass for skill.
        validation["variants"] = [
            {k_: v for k_, v in walk_forward(x, asset_w, stock_w, ind_w, ind_of, bench_w, h=h, k=k, series=False).items()
             if k_ in ("horizon_weeks", "episodes", "sector_ic", "sector_spread", "picks", "avoid", "spx_pred_corr")}
            for k, h in ((8, 13), (20, 13), (20, 26))
        ]

    recent = recent_moves(asset_w, stock_w, ind_w, ind_meta, bench_w,
                          semis_index(core_close, members))

    # Distance of every past week to now, for the timeline chart.
    timeline = [[d.strftime("%Y-%m-%d"), round(float(v), 2)] for d, v in dist.dropna().items()]
    quad_hist = [
        [d.strftime("%Y-%m-%d"), (q[0] if (q := _quad(g, i)) else None)]
        for d, (g, i) in quad.loc[quad.index >= pd.Timestamp("2006-01-01")].iloc[::4].iterrows()
    ]

    return {
        # Week bins are labelled by their Friday, which can be in the future
        # on a weekend run: report the last market day actually observed.
        "asof": min(now, spx_daily.index[-1]).strftime("%Y-%m-%d"),
        "groups": [{"key": k, "label": v} for k, v in GROUPS.items()],
        "features": feats,
        "quadrant": None if q_now is None else {
            "key": q_now[0], "label": q_now[1], "desc": q_now[2],
            "growth": _r(quad.ffill(limit=8).loc[now, "growth"], 2),
            "inflation": _r(quad.ffill(limit=8).loc[now, "inflation"], 2),
        },
        "quadrant_history": quad_hist,
        "horizons": list(HORIZONS),
        "main_horizon": MAIN_H,
        "episodes": episodes,
        "timeline": timeline,
        "asset_groups": ASSET_GROUPS,
        "assets": assets,
        "industries": industries,
        "picks": picks,
        "avoid": avoid,
        "validation": validation,
        "recent": recent,
        "method": (
            f"상태 변수 {len(FEATURES)}개({len(GROUPS)}개 그룹)를 매주 '당시 발표된 값'으로 기록하고, 중앙값·MAD로 표준화한 뒤 "
            f"그룹별 동일 가중 거리로 지금과 가장 가까운 과거 주를 찾습니다. 가까운 순서대로 서로 {EPISODE_GAP}주 이상 "
            f"떨어진 {N_EPISODES}개 시점을 '유사 국면'으로 쓰고, 최근 {EXCLUDE_RECENT}주는 제외합니다. "
            f"섹터·스타일은 S&P 500 대비, 산업·종목은 S&P 1500 동일가중 대비 초과수익입니다. "
            f"종목 점수(0~100, 50 = 평균) = 각 유사 국면 이후 종목의 S&P 1500 내 순위 평균(존재한 국면 수로 50 쪽으로 축소) 50% + 소속 세부 산업 순위 50%. "
            f"종목은 현재 S&P 1500 구성 종목이라 과거에 탈락한 종목이 빠져 있습니다(생존 편향)."
        ),
    }
