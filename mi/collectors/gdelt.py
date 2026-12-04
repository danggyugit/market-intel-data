"""News themes, plus GDELT DOC 2.0 coverage volume and tone (free, no key).

Headlines come from Google News RSS (``gnews.py``) — fast and reliable.
GDELT is used only for the *history* of how much each theme is covered and
its average tone. It asks for at most one request every 5 seconds and often
resets connections, so it is optional: responses are cached in
``.cache/gdelt/``, a failed request falls back to the cache, and after
``MAX_FAILURES`` failures in a row the remaining themes skip straight to cache.

Docs: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
import urllib.parse
from dataclasses import dataclass, field

import pandas as pd

from mi.config import CACHE_DIR

logger = logging.getLogger(__name__)

API = "https://api.gdeltproject.org/api/v2/doc/doc"
SCOPE = "sourcecountry:US sourcelang:english"
MIN_SPACING = 6.0           # seconds between requests (GDELT limit: 5)
_DIR = CACHE_DIR / "gdelt"
_last_call = 0.0
MAX_FAILURES = 4
_failures = 0


@dataclass(frozen=True)
class Theme:
    """A news theme: GDELT query + labels."""

    key: str
    label: str
    query: str
    desc: str


THEMES: tuple[Theme, ...] = (
    Theme("trade", "관세·무역", '(tariff OR tariffs OR "trade war" OR "trade deal" OR "trade talks")',
          "관세 부과·협상, 무역 분쟁"),
    Theme("fed", "연준·통화정책", '("Federal Reserve" OR FOMC OR "rate cut" OR "rate hike" OR "Fed chair" OR Powell)',
          "금리 결정, 연준 인사·독립성"),
    Theme("fiscal", "재정·예산", '("government shutdown" OR "debt ceiling" OR "spending bill" OR "tax bill" OR "budget deal" OR "deficit")',
          "셧다운, 부채한도, 세법·지출"),
    Theme("geopolitics", "전쟁·지정학", '(war OR missile OR airstrike OR invasion OR ceasefire OR "military strike")',
          "전쟁, 군사 충돌, 휴전"),
    Theme("china", "미·중 관계", '("US-China" OR "U.S.-China" OR Beijing OR Taiwan OR "export controls")',
          "미·중 갈등, 대만, 수출 통제"),
    Theme("energy", "에너지 정책", '(OPEC OR "oil supply" OR "Strategic Petroleum Reserve" OR "oil sanctions" OR "energy policy")',
          "산유국 감산, 제재, 비축유"),
    Theme("regulation", "규제·반독점", '(antitrust OR deregulation OR "bank regulation" OR "SEC chair" OR "FTC lawsuit" OR "Justice Department lawsuit")',
          "빅테크·금융 규제, 반독점 소송"),
    Theme("tech_policy", "AI·반도체 정책", '("AI regulation" OR "AI policy" OR "chip export" OR "semiconductor tariff" OR "CHIPS Act" OR "AI chips")',
          "AI 규제, 반도체 수출·보조금"),
    Theme("health_policy", "보건 정책", '(Medicare OR Medicaid OR "drug pricing" OR "drug prices" OR "Affordable Care Act" OR FDA)',
          "약가, 보험, FDA"),
    Theme("labor", "노동·이민", '(immigration OR deportation OR "labor strike" OR "union strike" OR "minimum wage")',
          "이민 정책, 파업, 임금"),
    Theme("elections", "선거·정국", '(election OR "midterm" OR impeachment OR "Supreme Court ruling" OR "executive order")',
          "선거, 탄핵, 대법원, 행정명령"),
    Theme("crypto_policy", "가상자산 정책", '(stablecoin OR "crypto regulation" OR "crypto bill" OR "bitcoin reserve" OR "crypto ETF")',
          "스테이블코인·가상자산 입법"),
)


@dataclass
class ThemeData:
    """Everything fetched for one theme."""

    volume: pd.DataFrame | None = None      # daily: value (articles), norm (all articles)
    tone: pd.Series | None = None           # daily average tone
    stale: bool = False
    errors: list[str] = field(default_factory=list)


def _get(params: dict, retries: int = 3, timeout: int = 60) -> dict:
    """One spaced, retried GET returning parsed JSON."""
    global _last_call
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl not found on PATH")
    url = f"{API}?{urllib.parse.urlencode(params)}"
    last_err = ""
    for attempt in range(1, retries + 1):
        wait = MIN_SPACING - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        proc = subprocess.run([curl, "-sS", "-m", str(timeout), "-w", "\n%{http_code}", url],
                              capture_output=True, text=True, check=False)
        body, _, code = proc.stdout.rpartition("\n")
        if proc.returncode == 0 and code == "200":
            try:
                return json.loads(body) if body.strip() else {}
            except json.JSONDecodeError as e:  # GDELT sometimes returns an HTML error page
                last_err = f"bad json: {e}"
        else:
            last_err = f"http {code or '-'} {proc.stderr.strip()[:120]}"
        time.sleep(8 * attempt)
    raise RuntimeError(last_err)


def _cached(name: str, params: dict) -> tuple[dict, bool]:
    """Fetch with cache fallback. Returns (json, stale)."""
    global _failures
    path = _DIR / f"{name}.json"
    try:
        if _failures >= MAX_FAILURES:
            raise RuntimeError("GDELT skipped after repeated failures")
        try:
            data = _get(params, retries=2)
            _failures = 0
        except Exception:
            _failures += 1
            raise
        _DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
        return data, False
    except Exception as e:  # noqa: BLE001 — fall back to cache
        if path.exists():
            logger.warning("gdelt %s failed (%s); using cache", name, e)
            return json.loads(path.read_text(encoding="utf-8")), True
        raise


def parse_timeline(data: dict) -> pd.DataFrame:
    """GDELT timeline JSON → daily frame (one column per series)."""
    cols = {}
    for s in data.get("timeline", []) or []:
        pts = s.get("data", []) or []
        idx = pd.to_datetime([p["date"][:8] for p in pts], format="%Y%m%d")
        cols["value"] = pd.Series([float(p.get("value", 0)) for p in pts], index=idx)
        if pts and "norm" in pts[0]:
            cols["norm"] = pd.Series([float(p.get("norm", 0)) for p in pts], index=idx)
    return pd.DataFrame(cols)


def fetch_theme(theme: Theme, timespan: str = "1y") -> ThemeData:
    """Volume + tone history for one theme."""
    q = f"{theme.query} {SCOPE}"
    td = ThemeData()
    steps = (
        ("volume", {"query": q, "mode": "timelinevolraw", "format": "json", "timespan": timespan}),
        ("tone", {"query": q, "mode": "timelinetone", "format": "json", "timespan": timespan}),
    )
    for what, params in steps:
        try:
            data, stale = _cached(f"{theme.key}_{what}", params)
            td.stale |= stale
            if what == "volume":
                td.volume = parse_timeline(data)
            else:
                t = parse_timeline(data)
                td.tone = t["value"] if "value" in t else None
        except Exception as e:  # noqa: BLE001 — one theme part failing is fine
            logger.warning("gdelt %s/%s failed: %s", theme.key, what, e)
            td.errors.append(f"{what}: {e}")
            td.stale = True
    return td


def fetch_all(themes: tuple[Theme, ...] = THEMES) -> dict[str, ThemeData]:
    """All themes (2 requests × 6 s each ⇒ about 3 minutes when GDELT is up)."""
    global _failures
    _failures = 0
    out = {}
    for t in themes:
        out[t.key] = fetch_theme(t)
        logger.info("gdelt %-14s days=%s stale=%s", t.key,
                    0 if out[t.key].volume is None else len(out[t.key].volume), out[t.key].stale)
    return out
