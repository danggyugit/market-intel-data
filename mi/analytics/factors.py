"""Macro, risk and style factors for the ontology (weekly changes).

Sixteen factors in six groups. Prices enter as weekly % change, rates and
spreads as basis-point change, VIX as point change, style factors as the
weekly return *spread* of one ETF over another, and geopolitical risk as the
% change of the GPR index's 7-day average.

Rates are split three ways because they hit different businesses:
2-year (Fed path → banks, housing), 10-year *real* yield (discount rate →
long-duration growth, REITs, utilities, gold) and 10-year breakeven
(inflation expectations → energy, materials). The nominal 10-year is
real + breakeven, so it is not a separate factor.

Style factors matter: in the October 2026 war week the oil spike hit tech
mostly through a rotation out of growth/momentum into value, not directly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEK = "W-FRI"

FACTOR_GROUPS: dict[str, str] = {
    "risk": "시장·위험",
    "rates": "금리·신용",
    "commodity": "원자재",
    "fx": "달러·가상자산",
    "style": "스타일",
    "event": "지정학",
}


@dataclass(frozen=True)
class Factor:
    """One factor: how to build its weekly change and how to label it."""

    key: str
    label: str
    group: str
    unit: str            # "%", "bp" or "pt" — unit of one weekly change
    desc: str
    shock: float         # a "typical big week" used for labels and slider ranges


FACTORS: tuple[Factor, ...] = (
    Factor("market", "S&P 500", "risk", "%", "시장 전체", 5),
    Factor("vix", "VIX (공포지수)", "risk", "pt", "주가와 별개인 공포·변동성 확대", 8),
    Factor("ust2y", "국채 2년 금리", "rates", "bp", "연준 정책 경로 기대", 25),
    Factor("real10y", "10년 실질금리", "rates", "bp", "할인율 — 성장주·부동산 가치", 25),
    Factor("bei10y", "10년 기대인플레", "rates", "bp", "시장이 예상하는 물가 상승률", 15),
    Factor("credit", "하이일드 스프레드", "rates", "bp", "신용 위험 · 자금 경색", 50),
    Factor("oil", "WTI 원유", "commodity", "%", "유가", 10),
    Factor("natgas", "천연가스", "commodity", "%", "가스·전력 원가", 15),
    Factor("copper", "구리", "commodity", "%", "글로벌 경기·설비투자", 5),
    Factor("gold", "금", "commodity", "%", "안전자산 · 실질금리 · 달러 신뢰", 5),
    Factor("dollar", "달러 인덱스", "fx", "%", "달러 강세/약세", 2),
    Factor("bitcoin", "비트코인", "fx", "%", "투기적 유동성", 15),
    Factor("size", "소형주 − 대형주", "style", "%", "러셀2000 대비 S&P500 상대 성과", 2),
    Factor("value", "가치주 − 성장주", "style", "%", "S&P500 가치(IVE) − 성장(IVW)", 3),
    Factor("momentum", "모멘텀 − 시장", "style", "%", "최근 주도주(MTUM) − 시장(SPY)", 3),
    Factor("geopol", "지정학 리스크 (GPR)", "event", "%", "전쟁·군사 위협·테러 보도량 (Caldara·Iacoviello)", 25),
)
FACTOR_KEYS = [f.key for f in FACTORS]


def _weekly(s: pd.Series) -> pd.Series:
    return s.dropna().resample(WEEK).last()


def _pct(s: pd.Series, clip: float | None = None) -> pd.Series:
    r = _weekly(s).pct_change(fill_method=None) * 100
    return r.clip(-clip, clip) if clip else r


def _bp(s: pd.Series) -> pd.Series:
    return _weekly(s).diff() * 100


def factor_panel(mk: pd.DataFrame, fred: dict[str, pd.Series], gpr_ma7: pd.Series | None) -> pd.DataFrame:
    """Weekly factor changes over all available history.

    Factors whose inputs are missing are left out (the column is absent), so
    one failed source does not take the whole ontology down.
    """
    def col(sym: str) -> pd.Series:
        return mk[sym] if sym in mk.columns else pd.Series(dtype=float)

    def rel(a: str, b: str) -> pd.Series:
        return _pct(col(a)) - _pct(col(b))

    build: dict[str, Callable[[], pd.Series]] = {
        "market": lambda: _pct(col("^GSPC")),
        "vix": lambda: _weekly(col("^VIX")).diff(),
        "ust2y": lambda: _bp(fred["DGS2"]),
        "real10y": lambda: _bp(fred["DFII10"]),
        "bei10y": lambda: _bp(fred["T10YIE"]),
        "credit": lambda: _bp(fred["BAMLH0A0HYM2"]),
        "oil": lambda: _pct(col("CL=F"), clip=40),   # WTI went negative in Apr 2020
        "natgas": lambda: _pct(col("NG=F"), clip=40),
        "copper": lambda: _pct(col("HG=F")),
        "gold": lambda: _pct(col("GC=F")),
        "dollar": lambda: _pct(col("DX-Y.NYB")),
        "bitcoin": lambda: _pct(col("BTC-USD")),
        "size": lambda: rel("^RUT", "^GSPC"),
        "value": lambda: rel("IVE", "IVW"),
        "momentum": lambda: rel("MTUM", "SPY"),
        "geopol": lambda: (np.log(_weekly(gpr_ma7)).diff() * 100) if gpr_ma7 is not None else pd.Series(dtype=float),
    }
    cols = {}
    for f in FACTORS:
        try:
            s = build[f.key]()
        except KeyError:
            continue
        if s.dropna().size:
            cols[f.key] = s
    return pd.DataFrame(cols)


def active_factors(panel: pd.DataFrame) -> list[Factor]:
    """Factors present in ``panel``, in canonical order."""
    return [f for f in FACTORS if f.key in panel.columns]
