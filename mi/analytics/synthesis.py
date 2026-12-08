"""종합 판단: one table where the other outputs meet, sector by sector — plus a
daily signal log so the signals can be tested later.

Per sector (11 GICS sectors via their SPDR ETFs) four signals, each as an
excess over the S&P 500 in %p, sign = direction:

* ``recent``  — what already happened: last 13 weeks (and 26 weeks) excess return.
* ``factors`` — ontology: the last 4 weeks' moves of the 15 non-market factors
  × the sector's direct betas. "Have the macro/style winds been for or
  against this sector lately?" (measured relationship, explains the past).
* ``news``    — politics & news: today's model-read news shocks pushed
  through the ontology, minus the S&P 500 effect (interpretation, untested).
* ``analog``  — regime: average 6-month excess after past analog weeks
  (walk-forward test found no skill; shown for reference only).

No combined score: the signals differ in reliability and two are untested.
The page shows where they agree or disagree. Every run appends the signals
to ``data/signals/history.jsonl``; once enough days are logged
:func:`evaluate` measures each signal against later sector returns, the same
way the regime page was tested.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from mi.analytics.ontology import SECTOR_ETFS

logger = logging.getLogger(__name__)

SIGNALS = ("recent", "factors", "news", "analog")
SIGNAL_INFO = {
    "recent": {"label": "최근 흐름", "desc": "최근 3개월 S&P 500 대비 실제 성과", "kind": "사실 · 예측력 없음"},
    "factors": {"label": "요인 바람", "desc": "최근 4주 금리·유가·달러·스타일 등 요인 변화가 이 섹터에 준 영향 (온톨로지)", "kind": "측정된 관계 · 예측력 없음"},
    "news": {"label": "뉴스 해석", "desc": "오늘 AI가 읽은 뉴스 충격을 온톨로지로 계산한 S&P 500 대비 영향", "kind": "AI 해석 · 미검증"},
    "analog": {"label": "과거 유사 국면", "desc": "닮은 과거 시점 이후 6개월 S&P 500 대비 평균", "kind": "예측력 없음으로 검증됨"},
}
SECTOR_KO = {
    "Information Technology": "기술", "Communication Services": "커뮤니케이션",
    "Consumer Discretionary": "경기소비재", "Consumer Staples": "필수소비재", "Financials": "금융",
    "Health Care": "헬스케어", "Industrials": "산업재", "Energy": "에너지", "Materials": "소재",
    "Utilities": "유틸리티", "Real Estate": "부동산",
}
# Below these magnitudes a signal counts as neutral (%p).
DEADBAND = {"recent": 1.0, "factors": 0.3, "news": 0.2, "analog": 1.0}
EVAL_HORIZONS = (4, 13)        # weeks ahead
MIN_EVAL_DATES = 40            # logged days before a signal is scored


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _excess(mk: pd.DataFrame, etf: str, weeks: int) -> float | None:
    if etf not in mk or "^GSPC" not in mk:
        return None
    w = mk[[etf, "^GSPC"]].resample("W-FRI").last().dropna()
    if len(w) <= weeks:
        return None
    r = w.iloc[-1] / w.iloc[-1 - weeks] - 1
    return float((r[etf] - r["^GSPC"]) * 100)


def sector_signals(mk: pd.DataFrame, data_dir: Path) -> tuple[list[dict], dict]:
    """Signals per sector plus the context they came from."""
    exposures = _load(data_dir / "ontology" / "exposures.json")
    factors = _load(data_dir / "ontology" / "factors.json")
    news = _load(data_dir / "news.json")
    regime = _load(data_dir / "regime.json")

    # Ontology: 4-week factor moves (non-market) × direct betas.
    fac_moves = None
    if exposures and factors:
        latest = {r["key"]: r.get("four_weeks") for r in factors.get("latest", [])}
        fac_moves = np.array([0.0 if k == "market" or latest.get(k) is None else float(latest[k])
                              for k in exposures["factors"]])
    beta_of = {r["sector"]: r["beta"] for r in (exposures or {}).get("sectors", [])}

    reading = (news or {}).get("reading") or {}
    net = reading.get("net_impact") or {}
    mkt_news = (net.get("factor_moves") or {}).get("market", 0.0)
    news_of = {s["name"]: s["move"] - mkt_news for s in net.get("sectors", [])}

    analog_of = {}
    for a in (regime or {}).get("assets", []):
        if a.get("group") == "sector":
            st = (a.get("stats") or {}).get("26")
            if st:
                analog_of[a["key"]] = (st["mean"], st["hit"], st["n"])

    rows = []
    for sector, etf in SECTOR_ETFS.items():
        sig: dict[str, float | None] = {
            "recent": _excess(mk, etf, 13),
            "factors": None,
            "news": news_of.get(sector),
            "analog": analog_of.get(etf, (None,))[0],
        }
        if fac_moves is not None and sector in beta_of:
            b = np.nan_to_num(np.array(beta_of[sector], dtype=float))
            sig["factors"] = float(b @ fac_moves)
        dirs = {k: (None if v is None else (0 if abs(v) < DEADBAND[k] else (1 if v > 0 else -1)))
                for k, v in sig.items()}
        # Agreement among the three "now" signals (analog is reference only).
        now_dirs = [dirs[k] for k in ("recent", "factors", "news") if dirs[k]]
        agree = None
        if len(now_dirs) >= 2:
            agree = "up" if all(d > 0 for d in now_dirs) else "down" if all(d < 0 for d in now_dirs) else "mixed"
        rows.append({
            "sector": sector,
            "etf": etf,
            "signals": {k: (None if v is None else round(v, 2)) for k, v in sig.items()},
            "dirs": dirs,
            "recent_26w": None if (x := _excess(mk, etf, 26)) is None else round(x, 2),
            "analog_hit": analog_of.get(etf, (None, None))[1],
            "agree": agree,
        })

    ctx = {
        "liquidity": None, "overheat": None,
        "uncertainty": (news or {}).get("uncertainty", {}).get("epu"),
        "quadrant": (regime or {}).get("quadrant"),
        "risk_tone": reading.get("risk_tone"),
        "news_stale": reading.get("stale"),
        "news_generated_at": reading.get("generated_at"),
        "analog_episodes": [{"date": e["date"], "label": e.get("label")} for e in (regime or {}).get("episodes", [])[:4]],
        "regime_validation": ((regime or {}).get("validation") or {}).get("sector_ic"),
        "factor_window": None if not factors else (factors.get("window") or {}).get("end"),
    }
    for key, file, label_key in (("liquidity", "liquidity.json", "regime_label"), ("overheat", "overheat.json", "level_label")):
        d = _load(data_dir / file)
        if d:
            ctx[key] = {"score": d.get("score"), "label": d.get(label_key), "change_4w": d.get("change_4w")}
    return rows, ctx


def headline(rows: list[dict], ctx: dict) -> list[str]:
    """Plain-Korean summary lines built from the numbers (no model)."""
    out = []
    parts = []
    if ctx.get("liquidity"):
        parts.append(f"유동성 {ctx['liquidity']['score']:.0f}점({ctx['liquidity']['label']})")
    if ctx.get("overheat"):
        parts.append(f"과열 {ctx['overheat']['score']:.0f}점({ctx['overheat']['label']})")
    u = ctx.get("uncertainty")
    if u:
        parts.append(f"정책 불확실성 2005년 이후 상위 {100 - u['pct']}%")
    if ctx.get("quadrant"):
        parts.append(f"경기·물가 국면: {ctx['quadrant']['label']}")
    if ctx.get("risk_tone"):
        parts.append({"risk_on": "뉴스 톤: 위험 선호", "neutral": "뉴스 톤: 중립", "risk_off": "뉴스 톤: 위험 회피"}[ctx["risk_tone"]])
    if parts:
        out.append(" · ".join(parts))
    up = [r for r in rows if r["agree"] == "up"]
    down = [r for r in rows if r["agree"] == "down"]
    mixed = [r for r in rows if r["agree"] == "mixed"]
    if up:
        out.append("최근 흐름·요인·뉴스 모두 강세: " + ", ".join(SECTOR_KO.get(r["sector"], r["sector"]) for r in up))
    if down:
        out.append("모두 약세: " + ", ".join(SECTOR_KO.get(r["sector"], r["sector"]) for r in down))
    if mixed and not up and not down:
        out.append("모든 섹터에서 신호가 엇갈립니다.")
    if up or down:
        out.append("※ 지금의 흐름을 요약한 것입니다. 2008년 이후 검증에서 이 신호들로 다음 1~3개월 섹터 성과를 맞히지 못했습니다.")
    return out


# ── signal log & evaluation ─────────────────────────────────────
def append_log(path: Path, date: str, rows: list[dict]) -> int:
    """Upsert today's signals (one JSON line per date). Returns number of dates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: dict[str, str] = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            try:
                lines[json.loads(ln)["date"]] = ln
            except (json.JSONDecodeError, KeyError):
                continue
    rec = {"date": date, "sectors": {r["etf"]: r["signals"] for r in rows}}
    lines[date] = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines[d] for d in sorted(lines)) + "\n", encoding="utf-8")
    tmp.replace(path)
    return len(lines)


def evaluate(path: Path, mk: pd.DataFrame, horizons: tuple[int, ...] = EVAL_HORIZONS) -> dict:
    """Rank correlation of each logged signal with later sector excess returns.

    For each log date and horizon h (weeks): Spearman correlation across
    sectors between the signal and the realised h-week excess return vs the
    S&P 500 that *followed* the date. Dates without a full h-week future
    are skipped. Needs ``MIN_EVAL_DATES`` scored dates per signal.
    """
    if not path.exists():
        return {"dates": 0, "ready": False}
    recs = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: dict = {"dates": len(recs), "first": recs[0]["date"] if recs else None,
                 "min_dates": MIN_EVAL_DATES, "signals": {}}
    if not recs:
        out["ready"] = False
        return out
    etfs = sorted({e for r in recs for e in r["sectors"]})
    px = mk[[e for e in etfs if e in mk] + ["^GSPC"]].dropna(how="all")
    for sig in SIGNALS:
        per_h = {}
        for h in horizons:
            ics = []
            for r in recs:
                t0 = pd.Timestamp(r["date"])
                t1 = t0 + pd.Timedelta(weeks=h)
                if t1 > px.index[-1]:
                    continue
                p0 = px.loc[:t0].iloc[-1]
                p1 = px.loc[:t1].iloc[-1]
                ex = (p1 / p0 - 1) * 100
                ex = ex.drop("^GSPC") - ex["^GSPC"]
                s = pd.Series({e: v.get(sig) for e, v in r["sectors"].items()}, dtype=float)
                both = pd.concat([s, ex], axis=1, keys=["s", "r"], sort=True).dropna()
                if len(both) >= 5 and both["s"].nunique() > 1:
                    ics.append(float(both["s"].rank().corr(both["r"].rank())))
            per_h[str(h)] = None if len(ics) < MIN_EVAL_DATES else {
                "ic": round(float(np.mean(ics)), 3), "hit": round(float(np.mean(np.array(ics) > 0) * 100)), "n": len(ics)}
        out["signals"][sig] = per_h
    out["ready"] = any(v for s in out["signals"].values() for v in s.values())
    return out


def build_synthesis(mk: pd.DataFrame, data_dir: Path, log_path: Path, today: str,
                    fx: pd.DataFrame | None = None) -> dict:
    rows, ctx = sector_signals(mk, data_dir)
    backtest = None
    try:
        from mi.analytics.signal_backtest import run as run_backtest
        backtest = run_backtest(mk, fx)
    except Exception:  # noqa: BLE001 — the table still ships without it
        logger.exception("signal backtest failed")
    n_dates = append_log(log_path, today, rows)
    ev = evaluate(log_path, mk)
    logger.info("synthesis: %d sectors, signal log %d dates", len(rows), n_dates)
    return {
        "asof": today,
        "headline": headline(rows, ctx),
        "context": ctx,
        "signal_info": SIGNAL_INFO,
        "deadband": DEADBAND,
        "sectors": rows,
        "evaluation": ev,
        "backtest": backtest,
        "method": (
            "섹터마다 성격이 다른 네 신호를 나란히 둡니다. 이 표는 '지금 어디가 강하고 약한가'를 요약하는 것이지 "
            "다음에 오를 섹터를 고르는 도구가 아닙니다. 2008년 이후 매주, 그 시점까지의 데이터만으로 최근 흐름·요인 바람을 계산해 "
            "다음 4주·13주 섹터 성과와 비교한 결과 어느 신호도 우연 이상으로 맞히지 못했습니다(아래 검증). 뉴스 해석은 과거 기록이 "
            "없어 매일 기록 중이며, 기록이 쌓이면 같은 방식으로 검증해 공개합니다."
        ),
    }
