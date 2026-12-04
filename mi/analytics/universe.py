"""Two-tier stock universe.

* **core** — S&P 1500 members (official GICS sector from Wikipedia). Used for
  scores that need consistent history (overheat breadth, later backtests).
* **extended** — every other US-listed common stock/ADR that passes a
  liquidity filter, sector approximated from its SEC SIC code. Used for
  market-wide breadth, ontology stock nodes and screening.

The filter keeps out penny stocks and untradeable names that would distort
breadth: last close ≥ $5 and 20-day median dollar volume ≥ $1M.
"""

from __future__ import annotations

import re

import pandas as pd

from mi.analytics.sectors import sector_from_sic

MIN_PRICE = 5.0
MIN_DOLLAR_VOLUME = 1_000_000.0
STALE_DAYS = 10  # a symbol with no close in the last N sessions is dropped

# Registered funds file without an SIC code. Closed-end funds are not
# operating companies and would skew breadth; BDCs (also no SIC) are kept as
# Financials.
_FUND = re.compile(r"\bfund\b|municipal|\bmuni\b|income trust|opportunit(y|ies) trust", re.IGNORECASE)
# BDCs are often listed as "Closed End Fund" (e.g. ARCC) but carry these words.
_BDC = re.compile(r"capital|lending|finance|\bbdc\b", re.IGNORECASE)


def liquidity_stats(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Per-symbol last price and 20-day median dollar volume."""
    recent_c = close.iloc[-20:]
    recent_v = volume.reindex_like(close).iloc[-20:]
    dollar = (recent_c * recent_v).median()
    last_valid = close.iloc[-STALE_DAYS:].ffill().iloc[-1]
    return pd.DataFrame({"price": last_valid, "dollar_volume": dollar})


def build_members(
    core: list[dict],
    listings: list[dict],
    close: pd.DataFrame | None,
    volume: pd.DataFrame | None,
) -> list[dict]:
    """Merge core and filtered extended members into one list.

    Args:
        core: S&P 1500 rows (``ticker``, ``yahoo``, ``name``, ``sector``,
            ``sub_industry``, ``index``).
        listings: All-listings rows with SIC (``ticker``, ``yahoo``, ``name``,
            ``exchange``, ``is_adr``, ``cik``, ``sic``, ``sic_desc``).
        close, volume: Extended price panels keyed by Yahoo symbol.
    """
    stats = liquidity_stats(close, volume) if close is not None and volume is not None and not close.empty else None
    by_yahoo = {r["yahoo"]: r for r in listings}

    def _liq(sym: str) -> tuple[float | None, float | None]:
        if stats is None or sym not in stats.index:
            return None, None
        p, dv = stats.at[sym, "price"], stats.at[sym, "dollar_volume"]
        return (None if pd.isna(p) else float(p)), (None if pd.isna(dv) else float(dv))

    members: list[dict] = []
    core_syms = set()
    for r in core:
        core_syms.add(r["yahoo"])
        lst = by_yahoo.get(r["yahoo"], {})
        price, dv = _liq(r["yahoo"])
        members.append({
            "ticker": r["ticker"],
            "yahoo": r["yahoo"],
            "name": r["name"],
            "tier": "core",
            "index": r["index"],
            "sector": r["sector"],
            "industry": r.get("sub_industry"),
            "sector_source": "GICS",
            "exchange": lst.get("exchange"),
            "is_adr": bool(lst.get("is_adr", False)),
            "cik": lst.get("cik"),
            "sic": lst.get("sic"),
            "price": price,
            "dollar_volume_m": None if dv is None else round(dv / 1e6, 2),
        })

    for r in listings:
        if r["yahoo"] in core_syms:
            continue
        price, dv = _liq(r["yahoo"])
        if price is None or dv is None or price < MIN_PRICE or dv < MIN_DOLLAR_VOLUME:
            continue
        if str(r.get("sic") or "") == "6770":  # blank-check companies (SPACs)
            continue
        sector = sector_from_sic(r.get("sic"))
        industry = r.get("sic_desc")
        if sector is None and r.get("cik") and not r.get("sic"):
            if _FUND.search(r["name"]) and not _BDC.search(r["name"]):
                continue
            sector, industry = "Financials", "Investment company (BDC, no SIC)"
        members.append({
            "ticker": r["ticker"],
            "yahoo": r["yahoo"],
            "name": r["name"],
            "tier": "extended",
            "index": None,
            "sector": sector or "Unclassified",
            "industry": industry,
            "sector_source": "SIC",
            "exchange": r.get("exchange"),
            "is_adr": bool(r.get("is_adr", False)),
            "cik": r.get("cik"),
            "sic": r.get("sic"),
            "price": round(price, 2),
            "dollar_volume_m": round(dv / 1e6, 2),
        })
    return members
