import pandas as pd

from mi.collectors import yahoo


def _frame(sym, start, n, scale=1.0):
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({sym: [scale * (100 + i) for i in range(n)]}, index=idx)


def test_thin_cache_refetches_full_history(tmp_path, monkeypatch):
    # Cache holds only 3 rows of XLK (an earlier full download failed).
    _frame("XLK", "2026-11-30", 3).to_pickle(tmp_path / "m.pkl")
    calls = []

    def fake(symbols, start, period, *a):
        calls.append((tuple(symbols), start, period))
        return {"Close": _frame("XLK", "2026-01-01", 240)}

    monkeypatch.setattr(yahoo, "_download", fake)
    out, stale = yahoo.closes("m", ["XLK"], start="2026-01-01", cache_dir=tmp_path)
    assert calls[0][1] == "2026-01-01" and calls[0][2] is None  # full history
    assert out["XLK"].notna().sum() >= 240 and not stale


def test_rebased_history_is_refetched(tmp_path, monkeypatch):
    _frame("XLK", "2026-01-01", 200).to_pickle(tmp_path / "m.pkl")
    calls = []

    def fake(symbols, start, period, *a):
        calls.append(period)
        if period:  # refresh window after a 2:1 split: half the cached level
            return {"Close": _frame("XLK", "2026-01-01", 200, 0.5).iloc[-10:]}
        return {"Close": _frame("XLK", "2026-01-01", 200, 0.5)}

    monkeypatch.setattr(yahoo, "_download", fake)
    out, _ = yahoo.closes("m", ["XLK"], start="2026-01-01", cache_dir=tmp_path)
    assert calls == ["10d", None]
    assert abs(out["XLK"].iloc[0] - 50) < 1e-9  # whole history on the new basis


def test_consistent_cache_only_refreshes(tmp_path, monkeypatch):
    _frame("XLK", "2026-01-01", 200).to_pickle(tmp_path / "m.pkl")
    calls = []

    def fake(symbols, start, period, *a):
        calls.append(period)
        return {"Close": _frame("XLK", "2026-01-01", 200).iloc[-10:]}

    monkeypatch.setattr(yahoo, "_download", fake)
    yahoo.closes("m", ["XLK"], start="2026-01-01", cache_dir=tmp_path)
    assert calls == ["10d"]
