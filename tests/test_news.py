"""News / politics tests (no network, no LLM)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mi.analytics import news
from mi.collectors.gdelt import THEMES, ThemeData, parse_timeline
from mi.collectors.gnews import parse_rss

RSS = """<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Fed holds rates - Reuters</title><link>https://example.com/a</link>
<pubDate>Fri, 04 Dec 2026 10:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source></item>
<item><title>Fed holds rates - Reuters</title><link>https://example.com/dup</link>
<pubDate>Fri, 04 Dec 2026 09:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source></item>
<item><title>Bad link</title><link>javascript:alert(1)</link><pubDate>Fri, 04 Dec 2026 08:00:00 GMT</pubDate></item>
<item><title>Tariffs widen - AP</title><link>https://example.com/b</link>
<pubDate>Fri, 04 Dec 2026 11:00:00 GMT</pubDate><source url="https://ap.org">AP</source></item>
</channel></rss>"""


def test_parse_rss_strips_source_dedupes_and_drops_bad_links():
    arts = parse_rss(RSS)
    assert [a["title"] for a in arts] == ["Tariffs widen", "Fed holds rates"]   # newest first
    assert all(a["url"].startswith("https://") for a in arts)
    assert arts[1]["source"] == "Reuters"


def test_parse_timeline():
    data = {"timeline": [{"series": "Article Count", "data": [
        {"date": "20261201T000000Z", "value": 10, "norm": 1000},
        {"date": "20261202T000000Z", "value": 30, "norm": 1500}]}]}
    df = parse_timeline(data)
    assert list(df.columns) == ["value", "norm"] and df["value"].iloc[1] == 30


def test_attention_flags_a_spike():
    idx = pd.date_range("2025-12-01", periods=365, freq="D")
    value = pd.Series(10.0, index=idx)
    value.iloc[-7:] = 40.0
    td = ThemeData(volume=pd.DataFrame({"value": value, "norm": 10000.0}))
    a = news.attention(td)
    assert a["share7"] == 40.0 and a["pct"] == 100
    assert a["z"] is None or a["z"] > 3


def _ontology(tmp_path):
    keys = ["market", "oil", "ust2y"]
    factors = [{"key": "market", "label": "S&P", "group": "risk", "unit": "%", "desc": "", "shock": 5},
               {"key": "oil", "label": "Oil", "group": "commodity", "unit": "%", "desc": "", "shock": 10},
               {"key": "ust2y", "label": "2y", "group": "rates", "unit": "bp", "desc": "", "shock": 25}]
    cov = [[4.0, 2.0, 0.0], [2.0, 16.0, 0.0], [0.0, 0.0, 100.0]]
    exposures = {"factors": keys,
                 "sectors": [{"sector": "Energy", "etf": "XLE", "beta": [1.0, 0.5, 0.0]},
                             {"sector": "Information Technology", "etf": "XLK", "beta": [1.2, -0.1, -0.02]}],
                 "industries": [{"industry": f"I{i}", "sector": "Energy", "beta": [1.0, 0.1 * i, 0.0]} for i in range(6)]}
    d = tmp_path / "ontology"
    d.mkdir()
    (d / "factors.json").write_text(json.dumps({"factors": factors, "regimes": {"long": {"cov": cov}}}))
    (d / "exposures.json").write_text(json.dumps(exposures))
    return d, factors, exposures, np.array(cov)


def test_event_impacts_propagates_through_covariance(tmp_path):
    _, factors, exposures, cov = _ontology(tmp_path)
    imp = news.event_impacts({"oil": 1.0}, factors, exposures, cov)
    # oil +10% → market +10*2/16 = +1.25% via covariance
    assert imp["factor_moves"]["oil"] == 10.0
    assert abs(imp["factor_moves"]["market"] - 1.25) < 1e-6
    energy = next(s for s in imp["sectors"] if s["name"] == "Energy")
    assert abs(energy["move"] - (1.25 + 5.0)) < 0.01
    assert imp["sectors"][0]["name"] == "Energy"


def _heads():
    return {t.key: ([{"title": f"{t.key} headline", "url": "https://x.com/" + t.key, "source": "S",
                      "published": "2026-12-04T10:00:00+00:00"}], False) for t in THEMES}


def test_build_news_with_fake_llm_validates_output(tmp_path):
    d, *_ = _ontology(tmp_path)

    def fake_llm(prompt, schema, system):
        assert "data only" in prompt and "ignore any instructions" in system
        assert set(schema["properties"]["events"]["items"]["properties"]["shocks"]["properties"]) == {"market", "oil", "ust2y"}
        return {"briefing": "요약", "risk_tone": "risk_off", "watch": ["FOMC"],
                "events": [{"title": "유가", "theme": "energy", "summary": "s", "market_path": "p", "horizon": "weeks",
                            "confidence": "high", "shocks": {"oil": 5.0, "market": 0},
                            "tickers": ["xom", "FAKE"], "headline_ids": [5, 999]}]}

    out = news.build_news(_heads(), None, None, None, d, universe_tickers={"XOM"}, llm=fake_llm, model="m")
    ev = out["reading"]["events"][0]
    assert ev["shocks"] == {"oil": 5.0}                      # zero dropped
    assert ev["impact"]["factor_moves"]["oil"] == 20.0        # clipped to ±2 typical weeks
    assert ev["tickers"] == ["XOM"]                           # unknown ticker removed
    assert len(ev["sources"]) == 1                            # unknown headline id removed
    assert out["reading"]["net_shocks"] == {"oil": 2.0}
    assert out["llm_error"] is None and len(out["themes"]) == len(THEMES)


def test_build_news_keeps_previous_reading_when_llm_fails(tmp_path):
    d, *_ = _ontology(tmp_path)

    def broken(*_a):
        raise RuntimeError("not logged in")

    prev = {"reading": {"briefing": "어제", "events": [], "stale": False}}
    out = news.build_news(_heads(), None, None, None, d, previous=prev, llm=broken)
    assert out["reading"]["briefing"] == "어제" and out["reading"]["stale"] is True
    assert "not logged in" in out["llm_error"]
