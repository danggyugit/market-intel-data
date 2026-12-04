"""Economic transmission channels: *why* a factor should move a sector/industry.

Regression betas say *that* two things moved together; this table says
whether there is a known economic reason. The ontology combines both:

    통계 O + 경로 O  → "검증된 경로"   (solid edge)
    통계 O + 경로 X  → "통계적 동조"   (dashed: co-movement without a known cause,
                                         may be coincidence such as two policy
                                         announcements on the same day)
    통계 X + 경로 O  → "이론상 경로"   (shown faintly: expected, weak recently)

Targets are GICS sector names or regexes over GICS sub-industry / SEC SIC
descriptions. ``sign`` is the expected direction of the *direct* effect when
the factor rises (other factors held fixed).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Channel:
    """One expected factor → target link."""

    factor: str
    target: str          # "sector:<GICS sector>" or "industry:<regex>"
    sign: int            # +1 / -1
    why: str


CHANNELS: tuple[Channel, ...] = (
    # ── 유가 ──
    Channel("oil", "sector:Energy", +1, "유가 상승 → 원유·가스 매출과 이익 증가"),
    Channel("oil", r"industry:Oil & Gas (Exploration|Drilling|Equipment)|Crude Petroleum|Oil Royalty", +1, "생산·시추 수익성은 유가에 직접 연동"),
    Channel("oil", r"industry:Oil & Gas Refining|Integrated Oil", +1, "정제마진·재고평가이익 (유가 상승기에 확대되는 경향)"),
    Channel("oil", r"industry:Oil & Gas Storage|Pipelines", +1, "물동량·유가 연동 계약 + 에너지 섹터 자금 유입"),
    Channel("oil", r"industry:Passenger Airlines|Air Transportation", -1, "연료비가 영업비용의 20~30%"),
    Channel("oil", r"industry:Cargo Ground|Trucking|Air Freight", -1, "연료비 부담, 운임 전가 지연"),
    Channel("oil", r"industry:Hotels, Resorts & Cruise|Cruise", -1, "크루즈 연료비 + 여행 수요 위축"),
    Channel("oil", r"industry:Specialty Chemicals|Paper & Plastic Packaging|Metal, Glass & Plastic Containers", -1, "원유 기반 원재료 비용 상승 (판가 전가가 느린 다운스트림)"),
    Channel("oil", r"industry:Automobile Manufacturers|Automotive Retail|Automotive Parts", -1, "휘발유 가격 상승 → 차량 수요·마진 압박"),
    Channel("oil", r"industry:Restaurants|Apparel Retail|Other Specialty Retail|Broadline Retail", -1, "기름값이 가계 가처분소득을 잠식"),
    # ── 천연가스 ──
    Channel("oil", r"industry:Commodity Chemicals", +1, "석유화학 제품 가격이 유가를 따라 오름 (업스트림 화학)"),
    Channel("natgas", r"industry:Gas Utilities|Natural Gas", +1, "가스 판매·운송 물량 가치 상승"),
    Channel("natgas", r"industry:Oil & Gas Storage|Pipelines", +1, "가스 운송·저장 수요 증가"),
    Channel("natgas", r"industry:Fertilizers", -1, "질소비료 원가의 대부분이 천연가스"),
    Channel("natgas", r"industry:Electric Utilities|Multi-Utilities", -1, "발전 연료비 상승, 요금 전가 지연"),
    # ── 구리 / 금 ──
    Channel("copper", "sector:Materials", +1, "산업 금속 가격 = 소재 기업 판가"),
    Channel("copper", r"industry:Copper|Aluminum|Diversified Metals|Steel|Metal Mining", +1, "금속 판가 직접 연동"),
    Channel("copper", r"industry:Construction Machinery|Industrial Machinery|Electrical Components", +1, "구리 강세 = 글로벌 설비투자·경기 확장 신호"),
    Channel("gold", r"industry:Gold|Precious Metals|Silver", +1, "금값 = 금광 매출, 영업 레버리지 큼"),
    # ── 금리 ──
    Channel("ust2y", r"industry:Regional Banks|Diversified Banks|Consumer Finance", +1, "단기금리 상승 → 대출 금리 재조정, 예대마진 확대"),
    Channel("ust2y", r"industry:Homebuilding|Home Furnishings|Building Products", -1, "모기지 금리 상승 → 주택 수요 위축"),
    Channel("ust2y", "sector:Real Estate", -1, "차입 비용 상승 + 배당 매력 하락"),
    Channel("ust2y", r"industry:Transaction & Payment|Consumer Finance", -1, "신용 비용 상승 → 소비·대출 연체 우려"),
    Channel("real10y", r"industry:Application Software|Systems Software|Internet Services|Interactive Media|Biotechnology", -1, "먼 미래 이익의 현재가치 하락 (할인율 상승)"),
    Channel("real10y", "sector:Utilities", -1, "채권 대체재 → 실질금리 상승 시 매력 하락"),
    Channel("real10y", "sector:Real Estate", -1, "캡레이트 상승 → 부동산 가치 하락"),
    Channel("real10y", r"industry:Gold", -1, "이자 없는 금의 기회비용 상승"),
    Channel("real10y", r"industry:Life & Health Insurance|Multi-line Insurance", +1, "보험사 운용수익률 상승"),
    Channel("bei10y", "sector:Energy", +1, "기대인플레 상승은 원자재 가격 상승과 동행"),
    Channel("bei10y", "sector:Materials", +1, "실물자산·원자재 기업은 인플레 헤지"),
    Channel("bei10y", r"industry:Packaged Foods|Household Products|Restaurants", -1, "원가 상승을 판가에 늦게 반영"),
    # ── 신용 ──
    Channel("credit", r"industry:Regional Banks|Consumer Finance|Mortgage", -1, "부실 위험 상승 → 대손충당금 증가"),
    Channel("credit", r"industry:Asset Management|Investment Banking", -1, "신용 경색 → 거래·발행 위축"),
    Channel("credit", r"industry:Hotel & Resort REITs|Office REITs|Retail REITs", -1, "차환 비용 상승, 레버리지 높은 업종"),
    # ── 달러 ──
    Channel("dollar", r"industry:Semiconductors|Systems Software|Technology Hardware|Life Sciences Tools", -1, "해외 매출 비중 큼 → 달러 강세 시 환산 이익 감소"),
    Channel("dollar", "sector:Materials", -1, "달러 강세 → 달러표시 원자재 가격 약세"),
    Channel("dollar", r"industry:Agricultural Products|Agricultural & Farm Machinery", -1, "미국산 농산물 수출 경쟁력 하락"),
    Channel("dollar", r"industry:Apparel Retail|Footwear|Other Specialty Retail", +1, "수입 원가 하락 (해외 생산)"),
    # ── 변동성 · 위험 ──
    Channel("vix", r"industry:Financial Exchanges", +1, "변동성 확대 → 거래량·수수료 증가"),
    Channel("vix", r"industry:Investment Banking", -1, "위험회피 → IPO·M&A 위축"),
    # ── 지정학 ──
    Channel("geopol", r"industry:Aerospace & Defense", +1, "지정학 긴장 → 국방 예산·수주 기대"),
    Channel("geopol", r"industry:Passenger Airlines|Hotels, Resorts & Cruise", -1, "여행 수요 위축 + 유가 상승"),
    Channel("geopol", r"industry:Gold", +1, "안전자산 선호"),
    # ── 스타일 (구성 자체가 해당 스타일) ──
    Channel("value", "sector:Energy", +1, "가치 지수 비중 큰 업종 (저PER·고배당)"),
    Channel("value", "sector:Financials", +1, "가치 지수 비중 큰 업종"),
    Channel("value", "sector:Information Technology", -1, "성장 지수 비중 큰 업종"),
    Channel("value", "sector:Communication Services", -1, "성장 지수 비중 큰 업종"),
    Channel("momentum", r"industry:Semiconductors|Application Software|Systems Software", +1, "최근 주도주 비중이 큰 업종 — 모멘텀 청산 시 동반 하락"),
    Channel("size", r"industry:Regional Banks|Biotechnology", +1, "소형주 비중이 큰 업종"),
    Channel("bitcoin", r"industry:Investment Banking & Brokerage|Application Software|Transaction & Payment", +1, "가상자산 거래·보유 기업 포함 (거래소·채굴·보유 기업)"),
)

_compiled = [(c, re.compile(c.target.split(":", 1)[1], re.IGNORECASE)) for c in CHANNELS]


def channels_for(factor: str, kind: str, name: str) -> list[Channel]:
    """Channels for ``factor`` that apply to a sector (exact) or industry (regex)."""
    out = []
    for c, rx in _compiled:
        if c.factor != factor:
            continue
        ctype, pattern = c.target.split(":", 1)
        if ctype != kind:
            continue
        if (kind == "sector" and pattern == name) or (kind == "industry" and rx.search(name)):
            out.append(c)
    return out
