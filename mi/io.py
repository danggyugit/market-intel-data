"""JSON output helpers: atomic writes, size budget, NaN-safe encoding."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from mi.config import MAX_JSON_BYTES

logger = logging.getLogger(__name__)


def now_iso() -> str:
    """Current UTC time, ISO-8601, second precision."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def clean(obj: Any) -> Any:
    """Recursively replace NaN/inf with None and pandas scalars with Python ones."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def series_points(s: pd.Series, decimals: int = 4) -> list[list[Any]]:
    """Series → ``[[YYYY-MM-DD, value], ...]`` dropping NaN (compact for charts)."""
    s = s.dropna()
    return [[d.strftime("%Y-%m-%d"), round(float(v), decimals)] for d, v in s.items()]


def write_json(path: Path, payload: Any) -> int:
    """Write ``payload`` atomically. Returns byte size; warns over budget.

    Atomic replace means the web app never reads a half-written file, and a
    crash mid-run leaves yesterday's file intact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean(payload), ensure_ascii=False, separators=(",", ":"))
    size = len(text.encode("utf-8"))
    if size > MAX_JSON_BYTES:
        logger.warning("%s is %d bytes (> %d budget)", path.name, size, MAX_JSON_BYTES)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return size
