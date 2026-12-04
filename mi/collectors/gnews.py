"""Recent US headlines per news theme from Google News RSS (free, no key).

One RSS search per theme (``when:2d``, US English edition). Responses are
cached in ``.cache/gnews/``; a failed request falls back to the cache and the
theme is flagged stale.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

from mi.collectors.gdelt import THEMES, Theme
from mi.config import CACHE_DIR

logger = logging.getLogger(__name__)

RSS = "https://news.google.com/rss/search"
_DIR = CACHE_DIR / "gnews"
PAUSE = 1.5


def _download(query: str, timeout: int = 30, retries: int = 3) -> str:
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl not found on PATH")
    url = f"{RSS}?{urllib.parse.urlencode({'q': query, 'hl': 'en-US', 'gl': 'US', 'ceid': 'US:en'})}"
    err = ""
    for attempt in range(1, retries + 1):
        proc = subprocess.run([curl, "-sS", "-f", "-L", "-m", str(timeout), url],
                              capture_output=True, text=True, check=False)
        if proc.returncode == 0 and "<rss" in proc.stdout[:500]:
            return proc.stdout
        err = proc.stderr.strip()[:160]
        time.sleep(3 * attempt)
    raise RuntimeError(f"google news failed: {err}")


def parse_rss(xml_text: str) -> list[dict]:
    """RSS → [{title, url, source, published}] (newest first, deduplicated)."""
    root = ET.fromstring(xml_text)
    out, seen = [], set()
    for it in root.iter("item"):
        title = " ".join((it.findtext("title") or "").split())
        url = (it.findtext("link") or "").strip()
        src_el = it.find("source")
        source = src_el.text.strip() if src_el is not None and src_el.text else None
        # Google appends " - Source" to titles; drop it when it matches.
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3].rstrip()
        if not title or not url.startswith(("http://", "https://")):
            continue
        key = title.lower()[:90]
        if key in seen:
            continue
        seen.add(key)
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate") or "").isoformat()
        except (TypeError, ValueError):
            pub = None
        out.append({"title": title[:220], "url": url, "source": source, "published": pub})
    out.sort(key=lambda a: a["published"] or "", reverse=True)
    return out


def fetch_theme(theme: Theme, window: str = "2d") -> tuple[list[dict], bool]:
    """Headlines for one theme. Returns (articles, stale)."""
    path = _DIR / f"{theme.key}.xml"
    try:
        text = _download(f"{theme.query} when:{window}")
        _DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return parse_rss(text), False
    except Exception as e:  # noqa: BLE001
        if path.exists():
            logger.warning("gnews %s failed (%s); using cache", theme.key, e)
            return parse_rss(path.read_text(encoding="utf-8")), True
        raise


def fetch_all(themes: tuple[Theme, ...] = THEMES) -> dict[str, tuple[list[dict], bool]]:
    out = {}
    for t in themes:
        try:
            out[t.key] = fetch_theme(t)
            logger.info("gnews %-14s %d headlines stale=%s", t.key, len(out[t.key][0]), out[t.key][1])
        except Exception as e:  # noqa: BLE001
            logger.warning("gnews %s failed: %s", t.key, e)
            out[t.key] = ([], True)
        time.sleep(PAUSE)
    return out
