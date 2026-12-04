"""Daily pipeline entry point: ``python -m mi.pipeline``.

Each output is built in its own try-block: one failing job keeps yesterday's
file for that output and is recorded in ``data/_manifest.json``; the others
still update.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable

import pandas as pd

from mi.analytics.liquidity import build_liquidity
from mi.analytics.macro import build_macro
from mi.analytics.markets import build_markets
from mi.analytics.overheat import build_overheat
from mi.collectors import fred, universe, yahoo
from mi.config import DATA_DIR, MARKET_TICKERS, unique_fred_ids
from mi.io import now_iso, write_json

logger = logging.getLogger("mi.pipeline")

# FRED series used by analytics but not shown as macro cards.
EXTRA_FRED_IDS = ["SP500", "NCBEILQ027S", "GDP"]
UNIVERSE_START = "2013-01-01"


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

    members: list[dict] | None = None
    uni: pd.DataFrame | None = None
    if not skip_universe:
        try:
            members, uni_stale = universe.load()
            uni, px_stale = yahoo.closes("universe", [r["yahoo"] for r in members], start=UNIVERSE_START)
            sources["universe"] = {"stale": uni_stale or px_stale, "members": len(members),
                                   "last_date": None if uni.empty else uni.index[-1]}
        except Exception as e:  # noqa: BLE001 — breadth is optional for overheat
            logger.exception("universe collection failed")
            sources["universe"] = {"stale": True, "error": str(e)}

    # ── build ───────────────────────────────────────────────
    jobs: dict[str, Callable[[], dict]] = {
        "macro": lambda: build_macro(raw, stale),
        "liquidity": lambda: build_liquidity(raw),
        "markets": lambda: build_markets(mk, mk_stale),
        "overheat": lambda: build_overheat(mk, raw, uni, members),
    }
    if members:
        jobs["universe"] = lambda: {
            "count": len(members),
            "members": [{k: r[k] for k in ("ticker", "name", "sector", "sub_industry", "index")} for r in members],
        }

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
