"""Map SEC SIC codes onto the 11 GICS sector names used by S&P 1500 members.

S&P 1500 members keep their official GICS sector (Wikipedia). Everything else
in the extended universe gets an *approximate* sector from its SIC code so
both tiers share one vocabulary in the ontology and in breadth-by-sector.
The original SIC description is kept as the industry label.
"""

from __future__ import annotations

IT = "Information Technology"
HC = "Health Care"
FIN = "Financials"
RE = "Real Estate"
CD = "Consumer Discretionary"
CS = "Consumer Staples"
IND = "Industrials"
MAT = "Materials"
EN = "Energy"
UT = "Utilities"
COM = "Communication Services"

# (low, high, sector) — first match wins, so specific ranges come first.
_RANGES: tuple[tuple[int, int, str], ...] = (
    # specific carve-outs
    (1531, 1531, CD),            # operative builders (homebuilders)
    (2830, 2836, HC),            # pharma, biologics, diagnostics
    (2840, 2844, CS),            # soaps, cosmetics
    (3559, 3559, IT),            # special industry machinery (mostly semiconductor equipment)
    (3570, 3579, IT),            # computers & office equipment
    (3630, 3639, CD),            # household appliances
    (3660, 3699, IT),            # communications equipment, semiconductors, electronics
    (3710, 3716, CD),            # motor vehicles & parts
    (3750, 3751, CD),            # motorcycles, bicycles
    (3812, 3812, IND),           # defense electronics
    (3820, 3829, IT),            # measuring & control instruments
    (3840, 3851, HC),            # medical instruments & supplies
    (3861, 3861, IT),            # photographic equipment
    (4512, 4581, IND),           # airlines, airports
    (5122, 5122, HC),            # drug wholesale
    (5140, 5149, CS),            # grocery wholesale
    (5400, 5499, CS),            # food stores
    (5912, 5912, CS),            # drug stores
    (6500, 6553, RE),            # real estate
    (6798, 6798, RE),            # REITs
    (7310, 7319, COM),           # advertising
    (7370, 7379, IT),            # software & computer services
    (7800, 7899, COM),           # motion pictures, entertainment
    (8731, 8731, HC),            # commercial biological research
    # broad divisions
    (100, 999, CS),              # agriculture
    (1000, 1099, MAT),           # metal mining
    (1200, 1399, EN),            # coal, oil & gas extraction
    (1400, 1499, MAT),           # nonmetallic minerals
    (1500, 1799, IND),           # construction
    (2000, 2199, CS),            # food, beverages, tobacco
    (2200, 2399, CD),            # textiles, apparel
    (2400, 2499, MAT),           # lumber
    (2500, 2599, CD),            # furniture
    (2600, 2699, MAT),           # paper
    (2700, 2799, COM),           # publishing
    (2800, 2899, MAT),           # chemicals
    (2900, 2999, EN),            # petroleum refining
    (3000, 3099, MAT),           # rubber & plastics
    (3100, 3199, CD),            # leather
    (3200, 3399, MAT),           # stone, glass, primary metals
    (3400, 3699, IND),           # fabricated metal, machinery, electrical equipment
    (3700, 3799, IND),           # aerospace, ships, rail
    (3800, 3899, IT),            # other instruments
    (3900, 3999, CD),            # misc manufacturing (toys, jewelry, sporting goods)
    (4000, 4799, IND),           # transportation
    (4800, 4899, COM),           # telecom & broadcasting
    (4900, 4999, UT),            # utilities
    (5000, 5199, IND),           # wholesale
    (5200, 5999, CD),            # retail
    (6000, 6799, FIN),           # banks, insurance, brokers, holding cos
    (7000, 7299, CD),            # hotels, personal services
    (7300, 7399, IND),           # business services
    (7500, 7599, CD),            # auto services
    (7600, 7699, IND),           # repair services
    (7900, 7999, CD),            # amusement & recreation
    (8000, 8099, HC),            # health services
    (8100, 8199, IND),           # legal services
    (8200, 8299, CD),            # education
    (8300, 8399, HC),            # social services
    (8700, 8799, IND),           # engineering, research, management
)


def sector_from_sic(sic: str | int | None) -> str | None:
    """Approximate GICS sector for an SIC code, or None if unmapped."""
    if sic in (None, ""):
        return None
    try:
        code = int(sic)
    except (TypeError, ValueError):
        return None
    for lo, hi, sector in _RANGES:
        if lo <= code <= hi:
            return sector
    return None
