"""Paths and the FRED series registry.

Every macro series the pipeline tracks is declared once in ``FRED_SERIES``.
Collectors, analytics and the web app all key off the ``slug``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"          # committed JSON read by aiquantlab-web
CACHE_DIR = REPO_ROOT / ".cache"       # local raw cache (gitignored)
LOG_DIR = REPO_ROOT / "logs"           # launchd logs (gitignored)

# Raw history start. Long enough for a 10-year percentile window by ~2015.
FRED_START = "2005-01-01"

# Web payload budget: Next.js does not cache fetch responses over 2 MB.
MAX_JSON_BYTES = 1_500_000


@dataclass(frozen=True)
class Series:
    """One FRED series.

    Attributes:
        slug: Stable key used in JSON output.
        fred_id: FRED series ID.
        label: Korean display label.
        category: Card group on the dashboard.
        unit: Display unit after ``transform``.
        freq: Native frequency (D/W/M/Q).
        transform: ``level`` | ``yoy`` (12-month % change) |
            ``diff`` (period change, e.g. payrolls) | ``ma30`` (30-obs mean).
        higher_is: ``good`` | ``bad`` | ``neutral`` — colours the change arrow.
    """

    slug: str
    fred_id: str
    label: str
    category: str
    unit: str
    freq: str
    transform: str = "level"
    higher_is: str = "neutral"


CATEGORIES: dict[str, str] = {
    "rates": "금리",
    "inflation": "물가",
    "employment": "고용",
    "growth": "경기",
    "liquidity": "유동성",
    "credit": "신용",
    "policy": "정책 불확실성",
}

FRED_SERIES: tuple[Series, ...] = (
    # ── 금리 ──────────────────────────────────────────────
    Series("fed_funds", "DFF", "실효 연방기금금리", "rates", "%", "D"),
    Series("sofr", "SOFR", "SOFR", "rates", "%", "D"),
    Series("ust_3m", "DGS3MO", "미 국채 3개월", "rates", "%", "D"),
    Series("ust_2y", "DGS2", "미 국채 2년", "rates", "%", "D"),
    Series("ust_10y", "DGS10", "미 국채 10년", "rates", "%", "D"),
    Series("ust_30y", "DGS30", "미 국채 30년", "rates", "%", "D"),
    Series("spread_10y2y", "T10Y2Y", "장단기차 (10Y-2Y)", "rates", "%p", "D", higher_is="good"),
    Series("spread_10y3m", "T10Y3M", "장단기차 (10Y-3M)", "rates", "%p", "D", higher_is="good"),
    Series("real_10y", "DFII10", "실질금리 10년 (TIPS)", "rates", "%", "D", higher_is="bad"),
    # ── 물가 ──────────────────────────────────────────────
    Series("cpi", "CPIAUCSL", "CPI (전년비)", "inflation", "%", "M", "yoy", "bad"),
    Series("core_cpi", "CPILFESL", "근원 CPI (전년비)", "inflation", "%", "M", "yoy", "bad"),
    Series("core_pce", "PCEPILFE", "근원 PCE (전년비)", "inflation", "%", "M", "yoy", "bad"),
    Series("breakeven_10y", "T10YIE", "기대인플레 10년", "inflation", "%", "D", higher_is="bad"),
    # ── 고용 ──────────────────────────────────────────────
    Series("payrolls", "PAYEMS", "비농업고용 (월간 증감)", "employment", "천명", "M", "diff", "good"),
    Series("unemployment", "UNRATE", "실업률", "employment", "%", "M", higher_is="bad"),
    Series("claims", "ICSA", "신규 실업수당 청구", "employment", "건", "W", higher_is="bad"),
    Series("cont_claims", "CCSA", "연속 실업수당 청구", "employment", "건", "W", higher_is="bad"),
    Series("job_openings", "JTSJOL", "구인건수 (JOLTS)", "employment", "천건", "M", higher_is="good"),
    # ── 경기 ──────────────────────────────────────────────
    Series("indpro", "INDPRO", "산업생산 (전년비)", "growth", "%", "M", "yoy", "good"),
    Series("retail_sales", "RSAFS", "소매판매 (전년비)", "growth", "%", "M", "yoy", "good"),
    Series("consumer_sent", "UMCSENT", "미시간 소비자심리", "growth", "pt", "M", higher_is="good"),
    # ── 유동성 ────────────────────────────────────────────
    Series("fed_assets", "WALCL", "연준 총자산", "liquidity", "백만$", "W", higher_is="good"),
    Series("tga", "WTREGEN", "재무부 TGA 잔고", "liquidity", "백만$", "W", higher_is="bad"),
    Series("rrp", "RRPONTSYD", "역레포 잔고", "liquidity", "십억$", "D", higher_is="bad"),
    Series("reserves", "WRESBAL", "은행 지급준비금", "liquidity", "백만$", "W", higher_is="good"),
    Series("m2", "M2SL", "M2 통화량", "liquidity", "십억$", "M", higher_is="good"),
    Series("m2_yoy", "M2SL", "M2 (전년비)", "liquidity", "%", "M", "yoy", "good"),
    Series("dollar_broad", "DTWEXBGS", "달러 인덱스 (Broad)", "liquidity", "pt", "D", higher_is="bad"),
    # ── 신용 ──────────────────────────────────────────────
    Series("nfci", "NFCI", "금융여건지수 (NFCI)", "credit", "pt", "W", higher_is="bad"),
    Series("baa_spread", "BAA10Y", "회사채 스프레드 (Baa-10Y)", "credit", "%p", "D", higher_is="bad"),
    Series("hy_oas", "BAMLH0A0HYM2", "하이일드 스프레드", "credit", "%p", "D", higher_is="bad"),
    # ── 정책 불확실성 ─────────────────────────────────────
    Series("epu", "USEPUINDXD", "경제정책 불확실성 (30일 평균)", "policy", "pt", "D", "ma30", "bad"),
)


def unique_fred_ids() -> list[str]:
    """Return each FRED ID once (several slugs can share one series)."""
    seen: dict[str, None] = {}
    for s in FRED_SERIES:
        seen.setdefault(s.fred_id, None)
    return list(seen)


# ── Yahoo Finance (fetched on the MacBook: residential IP) ──────────────
YAHOO_START = "2005-01-01"


@dataclass(frozen=True)
class Ticker:
    """One Yahoo Finance instrument shown on the dashboard."""

    slug: str
    symbol: str
    label: str
    group: str
    unit: str = ""


MARKET_GROUPS: dict[str, str] = {
    "index": "주요 지수",
    "volatility": "변동성",
    "commodity": "원자재",
    "fx": "환율·달러",
    "sector": "섹터 ETF",
    "style": "스타일",
    "crypto": "가상자산",
    "bond": "채권",
}

MARKET_TICKERS: tuple[Ticker, ...] = (
    Ticker("spx", "^GSPC", "S&P 500", "index"),
    Ticker("ndx", "^NDX", "나스닥 100", "index"),
    Ticker("rut", "^RUT", "러셀 2000", "index"),
    Ticker("dji", "^DJI", "다우존스", "index"),
    Ticker("vix", "^VIX", "VIX", "volatility"),
    Ticker("vix3m", "^VIX3M", "VIX 3개월", "volatility"),
    Ticker("wti", "CL=F", "WTI 원유", "commodity", "$/bbl"),
    Ticker("brent", "BZ=F", "브렌트유", "commodity", "$/bbl"),
    Ticker("natgas", "NG=F", "천연가스", "commodity", "$/MMBtu"),
    Ticker("gold", "GC=F", "금", "commodity", "$/oz"),
    Ticker("silver", "SI=F", "은", "commodity", "$/oz"),
    Ticker("copper", "HG=F", "구리", "commodity", "$/lb"),
    Ticker("corn", "ZC=F", "옥수수", "commodity", "¢/bu"),
    Ticker("wheat", "ZW=F", "밀", "commodity", "¢/bu"),
    Ticker("dxy", "DX-Y.NYB", "달러 인덱스 (DXY)", "fx"),
    Ticker("usdkrw", "KRW=X", "원/달러", "fx", "원"),
    Ticker("usdjpy", "JPY=X", "엔/달러", "fx", "엔"),
    Ticker("eurusd", "EURUSD=X", "달러/유로", "fx", "$"),
    Ticker("xlk", "XLK", "기술", "sector"),
    Ticker("xlc", "XLC", "커뮤니케이션", "sector"),
    Ticker("xly", "XLY", "경기소비재", "sector"),
    Ticker("xlp", "XLP", "필수소비재", "sector"),
    Ticker("xlf", "XLF", "금융", "sector"),
    Ticker("xlv", "XLV", "헬스케어", "sector"),
    Ticker("xli", "XLI", "산업재", "sector"),
    Ticker("xle", "XLE", "에너지", "sector"),
    Ticker("xlb", "XLB", "소재", "sector"),
    Ticker("xlu", "XLU", "유틸리티", "sector"),
    Ticker("xlre", "XLRE", "부동산", "sector"),
    Ticker("sphb", "SPHB", "고베타 (SPHB)", "style"),
    Ticker("splv", "SPLV", "저변동성 (SPLV)", "style"),
    Ticker("rsp", "RSP", "S&P 500 동일가중", "style"),
    Ticker("spy", "SPY", "S&P 500 ETF", "style"),
    Ticker("ive", "IVE", "S&P 500 가치 (IVE)", "style"),
    Ticker("ivw", "IVW", "S&P 500 성장 (IVW)", "style"),
    Ticker("mtum", "MTUM", "모멘텀 (MTUM)", "style"),
    Ticker("btc", "BTC-USD", "비트코인", "crypto", "$"),
    Ticker("tlt", "TLT", "미 장기국채 (TLT)", "bond", "$"),
)
