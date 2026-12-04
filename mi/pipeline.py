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
from mi.collectors import fred
from mi.config import DATA_DIR, unique_fred_ids
from mi.io import now_iso, write_json

logger = logging.getLogger("mi.pipeline")

# FRED series used by analytics but not shown as macro cards.
EXTRA_FRED_IDS = ["SP500"]


def run() -> int:
    """Run all jobs. Returns a process exit code (0 = at least one job ok)."""
    started = now_iso()
    ids = unique_fred_ids() + [i for i in EXTRA_FRED_IDS if i not in unique_fred_ids()]
    logger.info("Fetching %d FRED series", len(ids))
    results = fred.fetch_many(ids)

    raw: dict[str, pd.Series] = {k: r.data for k, r in results.items() if r.data is not None}
    stale = {k: r.stale for k, r in results.items()}

    jobs: dict[str, Callable[[], dict]] = {
        "macro": lambda: build_macro(raw, stale),
        "liquidity": lambda: build_liquidity(raw),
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
    argparse.ArgumentParser(description="market-intel-data daily pipeline").parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    sys.exit(run())


if __name__ == "__main__":
    main()
