import json

import numpy as np
import pandas as pd

from mi.analytics import synthesis as sy
from mi.analytics.ontology import SECTOR_ETFS


def _mk(days=400, drift=None):
    idx = pd.bdate_range("2025-01-01", periods=days)
    drift = drift or {}
    data = {"^GSPC": 100 * np.exp(np.arange(days) * 0.0003)}
    for etf in SECTOR_ETFS.values():
        data[etf] = 100 * np.exp(np.arange(days) * (0.0003 + drift.get(etf, 0.0)))
    return pd.DataFrame(data, index=idx)


def test_signals_and_agreement(tmp_path):
    (tmp_path / "ontology").mkdir()
    facs = ["market", "oil"]
    (tmp_path / "ontology" / "exposures.json").write_text(json.dumps({
        "factors": facs,
        "sectors": [{"sector": "Energy", "etf": "XLE", "beta": [1.0, 0.5]},
                    {"sector": "Utilities", "etf": "XLU", "beta": [1.0, -0.5]}]}))
    (tmp_path / "ontology" / "factors.json").write_text(json.dumps({
        "latest": [{"key": "market", "four_weeks": -5.0}, {"key": "oil", "four_weeks": 10.0}]}))
    (tmp_path / "news.json").write_text(json.dumps({"reading": {"risk_tone": "neutral", "net_impact": {
        "factor_moves": {"market": -1.0},
        "sectors": [{"name": "Energy", "move": 1.0}, {"name": "Utilities", "move": -2.0}]}}}))
    mk = _mk(drift={"XLE": 0.002, "XLU": -0.002})
    rows, ctx = sy.sector_signals(mk, tmp_path)
    by = {r["etf"]: r for r in rows}
    # market factor is excluded from the tailwind: 0.5 * 10 = 5
    assert by["XLE"]["signals"]["factors"] == 5.0
    assert by["XLE"]["signals"]["news"] == 2.0           # relative to S&P (-1)
    assert by["XLE"]["agree"] == "up" and by["XLU"]["agree"] == "down"
    assert by["XLK"]["agree"] is None                     # only one signal
    assert any("에너지" in line for line in sy.headline(rows, ctx))


def test_log_upserts_by_date(tmp_path):
    p = tmp_path / "h.jsonl"
    rows = [{"etf": "XLE", "signals": {"recent": 1.0}}]
    assert sy.append_log(p, "2026-01-02", rows) == 1
    assert sy.append_log(p, "2026-01-02", [{"etf": "XLE", "signals": {"recent": 2.0}}]) == 1
    assert sy.append_log(p, "2026-01-05", rows) == 2
    lines = p.read_text().splitlines()
    assert json.loads(lines[0])["sectors"]["XLE"]["recent"] == 2.0


def test_evaluate_finds_perfect_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(sy, "MIN_EVAL_DATES", 5)
    etfs = list(SECTOR_ETFS.values())
    drift = {e: 0.0005 * i for i, e in enumerate(etfs)}
    mk = _mk(days=500, drift=drift)
    p = tmp_path / "h.jsonl"
    for d in mk.index[:200:20]:
        sy.append_log(p, d.strftime("%Y-%m-%d"),
                      [{"etf": e, "signals": {"recent": float(i), "news": float(-i)}} for i, e in enumerate(etfs)])
    ev = sy.evaluate(p, mk)
    assert ev["ready"]
    assert ev["signals"]["recent"]["4"]["ic"] > 0.95
    assert ev["signals"]["news"]["4"]["ic"] < -0.95
    assert ev["signals"]["factors"]["4"] is None


def test_backtest_detects_known_signal_and_not_noise():
    from mi.analytics import signal_backtest as sb
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2006-01-02", "2012-12-31")
    etfs = list(SECTOR_ETFS.values())
    rets = pd.DataFrame(rng.normal(0, 0.01, (len(idx), len(etfs))), index=idx, columns=etfs)
    mk = 100 * np.exp(rets.cumsum())
    mk["^GSPC"] = 100 * np.exp(rets.mean(axis=1).cumsum())
    fwd = sb.forward_excess(mk, 4)
    assert sb._score(fwd.loc["2008":], fwd, 4)["ic"] > 0.99      # look-ahead = perfect
    res = sb.run(mk, None, start="2008-01-01")
    assert abs(res["signals"]["recent"]["4"]["all"]["ic"]) < 0.1  # random walk = nothing
