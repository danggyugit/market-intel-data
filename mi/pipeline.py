"""Daily pipeline entry point: ``python -m mi.pipeline``.

Each output is built in its own try-block: one failing job keeps yesterday's
file for that output and is recorded in ``data/_manifest.json``; the others
still update.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable

import pandas as pd

from mi.analytics import liquidity, overheat
from mi.analytics.analogs import build_regime
from mi.analytics.liquidity import build_liquidity
from mi.analytics.macro import build_macro
from mi.analytics.factors import factor_panel
from mi.analytics.markets import build_markets
from mi.analytics.news import build_news
from mi.analytics.ontology import build_ontology
from mi.analytics.overheat import build_overheat
from mi.analytics.synthesis import build_synthesis
from mi.analytics.universe import build_members
from mi import llm
from mi.collectors import fred, gdelt, gnews, gpr, listings, universe, yahoo
from mi.config import DATA_DIR, MARKET_TICKERS, unique_fred_ids
from mi.io import now_iso, write_json

logger = logging.getLogger("mi.pipeline")

# FRED series used by analytics but not shown as macro cards.
EXTRA_FRED_IDS = ["SP500", "NCBEILQ027S", "GDP"]
UNIVERSE_START = "2005-01-01"   # core: long history for percentiles and regime analogs
UNIVERSE_PANEL = "universe_long"  # cache name (the 2013+ "universe" panel is retired)
EXTENDED_START = "2023-06-01"   # extended: enough for 200-day MA and 52-week highs

# Fields written to universe.json (yahoo symbol is derivable from ticker).
MEMBER_FIELDS = ("ticker", "name", "tier", "index", "sector", "industry", "sector_source",
                 "exchange", "is_adr", "cik", "sic", "price", "dollar_volume_m")


def run(skip_universe: bool = False) -> int:
    """Run all jobs. Returns a process exit code (0 = at least one job ok)."""
    started = now_iso()
    sources: dict[str, dict] = {}

    # ── collect ─────────────────────────────────────────────
    ids = unique_fred_ids() + [i for i in EXTRA_FRED_IDS if i not in unique_fred_ids()]
    logger.info("Fetching %d FRED series", len(ids))
    results = fred.fetch_many(ids)
    raw: dict[str, pd.Series] = {k: r.data for k, r in results.items() if r.data is not None}
    stale = {k: r.stale for k, r in results.items()}

    mk, mk_stale = yahoo.closes("markets", [t.symbol for t in MARKET_TICKERS])
    sources["yahoo_markets"] = {"stale": mk_stale, "last_date": None if mk.empty else mk.index[-1]}

    gpr_data = None
    try:
        gpr_data = gpr.load()
        sources["gpr"] = {"stale": gpr_data.stale, "last_date": gpr_data.daily.index[-1]}
    except Exception as e:  # noqa: BLE001 — geopolitical factor is optional
        logger.exception("GPR collection failed")
        sources["gpr"] = {"stale": True, "error": str(e)}

    members: list[dict] | None = None
    uni: pd.DataFrame | None = None
    all_members: list[dict] | None = None
    all_close: pd.DataFrame | None = None
    if not skip_universe:
        try:
            members, uni_stale = universe.load()
            uni, px_stale = yahoo.closes(UNIVERSE_PANEL, [r["yahoo"] for r in members], start=UNIVERSE_START)
            sources["universe"] = {"stale": uni_stale or px_stale, "members": len(members),
                                   "last_date": None if uni.empty else uni.index[-1]}
        except Exception as e:  # noqa: BLE001 — breadth is optional for overheat
            logger.exception("universe collection failed")
            sources["universe"] = {"stale": True, "error": str(e)}
        if members:
            try:
                rows, lst_stale = listings.load_listings()
                new_ciks = listings.attach_sic(rows)
                symbols = list(dict.fromkeys([r["yahoo"] for r in members] + [r["yahoo"] for r in rows]))
                px, ext_stale = yahoo.panels("extended", symbols, start=EXTENDED_START, fields=("Close", "Volume"))
                all_members = build_members(members, rows, px["Close"], px["Volume"])
                keep = [m["yahoo"] for m in all_members if m["yahoo"] in px["Close"].columns]
                all_close = px["Close"][keep]
                sources["extended"] = {
                    "stale": lst_stale or ext_stale, "listings": len(rows), "new_sic_lookups": new_ciks,
                    "members": len(all_members),
                    "extended_only": sum(1 for m in all_members if m["tier"] == "extended"),
                }
            except Exception as e:  # noqa: BLE001 — extended tier is optional
                logger.exception("extended universe failed")
                sources["extended"] = {"stale": True, "error": str(e)}

    # ── build ───────────────────────────────────────────────
    jobs: dict[str, Callable[[], dict]] = {
        "macro": lambda: build_macro(raw, stale),
        "liquidity": lambda: build_liquidity(raw),
        "markets": lambda: build_markets(mk, mk_stale),
        "overheat": lambda: build_overheat(mk, raw, uni, members, all_close, all_members),
    }
    def _regime() -> dict:
        liq = liquidity.composite(liquidity.score_panel(liquidity.component_panel(raw)))
        br = overheat.breadth(uni) if uni is not None and not uni.empty else None
        heat = overheat.composite(overheat.score_panel(overheat.component_panel(mk, raw, br)))
        return build_regime(mk, raw, gpr_data.ma7 if gpr_data else None, liq, heat,
                            core_close=uni, members=all_members or members)

    jobs["regime"] = _regime
    if all_members:
        jobs["universe"] = lambda: {
            "count": len(all_members),
            "core": sum(1 for m in all_members if m["tier"] == "core"),
            "extended": sum(1 for m in all_members if m["tier"] == "extended"),
            "filter": "extended: 주가 $5 이상, 20일 중앙 거래대금 $100만 이상, SPAC 제외. 섹터는 SEC SIC 코드로 근사",
            "members": [{k: m.get(k) for k in MEMBER_FIELDS} for m in all_members],
        }

    # Multi-file jobs: each returns {file_stem: payload} written under data/<job>/.
    multi: dict[str, Callable[[], dict[str, dict]]] = {}
    if all_members and all_close is not None:
        multi["ontology"] = lambda: build_ontology(
            mk,
            factor_panel(mk, raw, gpr_data.ma7 if gpr_data else None),
            all_members,
            all_close,
            core_close=uni,
            gpr_events=gpr_data.events if gpr_data else None,
        )

    job_status: dict[str, dict] = {}
    for name, build in jobs.items():
        try:
            payload = {"updated_at": now_iso(), **build()}
            size = write_json(DATA_DIR / f"{name}.json", payload)
            job_status[name] = {"ok": True, "bytes": size}
            logger.info("wrote %s.json (%d bytes)", name, size)
        except Exception as e:  # noqa: BLE001 — isolate jobs
            logger.exception("job %s failed", name)
            job_status[name] = {"ok": False, "error": str(e)}
    for name, build in multi.items():
        try:
            files = build()
            ts = now_iso()
            sizes = {stem: write_json(DATA_DIR / name / f"{stem}.json", {"updated_at": ts, **payload})
                     for stem, payload in files.items()}
            job_status[name] = {"ok": True, "bytes": sizes}
            logger.info("wrote %s/ (%s)", name, sizes)
        except Exception as e:  # noqa: BLE001 — isolate jobs
            logger.exception("job %s failed", name)
            job_status[name] = {"ok": False, "error": str(e)}

    # News runs last: it reads the ontology files written above.
    def _news() -> dict:
        heads = gnews.fetch_all()
        vol = gdelt.fetch_all()
        prev_path = DATA_DIR / "news.json"
        previous = None
        if prev_path.exists():
            try:
                previous = json.loads(prev_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                previous = None
        sources["gnews"] = {"stale": all(s for _, s in heads.values()),
                            "headlines": sum(len(a) for a, _ in heads.values())}
        sources["gdelt"] = {"stale": any(v.stale for v in vol.values()),
                            "themes_ok": sum(1 for v in vol.values() if v.volume is not None and not v.stale)}
        tickers = {m["ticker"] for m in (all_members or members or [])} or None
        return build_news(
            heads, vol, raw.get("USEPUINDXD"), gpr_data.ma7 if gpr_data else None,
            DATA_DIR / "ontology", previous=previous, universe_tickers=tickers,
            llm=llm.run_json if llm.available() else None, model=llm.model_name(),
        )

    try:
        payload = {"updated_at": now_iso(), **_news()}
        size = write_json(DATA_DIR / "news.json", payload)
        job_status["news"] = {"ok": True, "bytes": size, "llm": payload.get("llm_error") is None}
        logger.info("wrote news.json (%d bytes, llm error: %s)", size, payload.get("llm_error"))
    except Exception as e:  # noqa: BLE001 — isolate jobs
        logger.exception("job news failed")
        job_status["news"] = {"ok": False, "error": str(e)}

    # Synthesis last: it reads every file above and logs today's signals.
    try:
        today = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")
        payload = {"updated_at": now_iso(),
                   **build_synthesis(mk, DATA_DIR, DATA_DIR / "signals" / "history.jsonl", today,
                                     fx=factor_panel(mk, raw, gpr_data.ma7 if gpr_data else None))}
        size = write_json(DATA_DIR / "synthesis.json", payload)
        job_status["synthesis"] = {"ok": True, "bytes": size}
    except Exception as e:  # noqa: BLE001 — isolate jobs
        logger.exception("job synthesis failed")
        job_status["synthesis"] = {"ok": False, "error": str(e)}

    manifest = {
        "started_at": started,
        "finished_at": now_iso(),
        "jobs": job_status,
        "sources": sources,
        "fred": {
            k: {
                "stale": r.stale,
                "error": r.error,
                "last_date": None if r.data is None or r.data.empty else r.data.index[-1],
            }
            for k, r in results.items()
        },
    }
    write_json(DATA_DIR / "_manifest.json", manifest)
    return 0 if any(j["ok"] for j in job_status.values()) else 1


def main() -> None:
    """CLI wrapper."""
    ap = argparse.ArgumentParser(description="market-intel-data daily pipeline")
    ap.add_argument("--skip-universe", action="store_true", help="skip S&P 1500 prices (no breadth)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    sys.exit(run(skip_universe=args.skip_universe))


if __name__ == "__main__":
    main()
