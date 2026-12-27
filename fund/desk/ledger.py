"""The desk's memory: every decision is written down before the outcome and scored by code afterwards.

A call says: direction, stop, target, horizon and the probability that it ends in profit after costs.
Calls the desk did NOT take (ESPERAR, RECHAZAR) are scored too: that is the only way to know whether
saying no helps. All calls are paper; this module cannot reach the engine, the registry or IBKR.

  python -m desk.ledger add decision.json    check a decision against the rules and record it
  python -m desk.ledger score                settle finished calls and print the scoreboard
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from desk.snapshot import desk_config, symbol_periods
from engine.risk import Limits, kill_switch_on, load_limits
from research import data
from research.strategies import ewma_vol

ROOT = Path(__file__).resolve().parents[1]
CALLS = ROOT / "journal" / "desk" / "calls.jsonl"
DECISIONS = ("EJECUTAR", "ESPERAR", "RECHAZAR")
FIELDS = ("symbol", "decision", "side", "stop_pct", "target_pct", "horizon_days", "prob", "thesis", "what_kills_it")


def load_calls() -> list[dict]:
    return [json.loads(x) for x in CALLS.read_text().splitlines() if x.strip()] if CALLS.exists() else []


def save_calls(calls: list[dict]) -> None:
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    tmp = CALLS.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in calls))
    tmp.replace(CALLS)


def break_even(stop: float, target: float, cost: float) -> float:
    """Share of winners needed to end flat when every trade ends at its stop or its target."""
    return (stop + cost) / (stop + target)


def validate(c: dict, periods: dict[str, int], cfg: dict) -> list[str]:
    missing = [k for k in FIELDS if c.get(k) in (None, "")]
    if missing:
        return [f"faltan campos: {missing}"]
    bad = []
    if c["symbol"] not in periods:
        bad.append(f"{c['symbol']} no está en el universo del fondo")
    if c["decision"] not in DECISIONS:
        bad.append(f"decision debe ser una de {DECISIONS}")
    if c["side"] not in ("largo", "corto"):
        bad.append("side debe ser largo o corto")
    if not 0 < c["prob"] < 1:
        bad.append("prob debe estar entre 0 y 1")
    if not (0 < c["stop_pct"] < 1 and c["target_pct"] > 0 and (c["side"] == "largo" or c["target_pct"] < 1)):
        bad.append("stop_pct y target_pct son fracciones positivas (0.05 = 5%)")
    if not (isinstance(c["horizon_days"], int) and 1 <= c["horizon_days"] <= cfg["max_horizon_days"]):
        bad.append(f"horizon_days debe ser un entero de 1 a {cfg['max_horizon_days']} barras")
    return bad


def vetoes(c: dict, bars: pd.DataFrame, open_calls: list[dict], limits: Limits, cfg: dict, today: dt.date,
           weekdays_only: bool, halted: bool) -> tuple[list[str], float]:
    """Reasons code gives to refuse an EJECUTAR, and the size it would allow (fraction of equity)."""
    v, cost = [], cfg["cost_bps"] / 1e4
    if halted:
        v.append("KILL o halted activo")
    expected = today - dt.timedelta(days=1)
    last = bars.index[-1].date()
    age = int(np.busday_count(last, expected)) if weekdays_only else (expected - last).days
    if age > limits.max_data_age_bars:
        v.append(f"datos con {age} barras de retraso")
    be = break_even(c["stop_pct"], c["target_pct"], cost)
    if c["prob"] <= be:
        v.append(f"prob {c['prob']:.0%} no supera el {be:.0%} necesario con ese stop, objetivo y costes")
    vol = float(ewma_vol(bars[["close"]]).iloc[-1, 0])
    if c["stop_pct"] < cfg["min_stop_in_daily_vols"] * vol:
        v.append(f"stop {c['stop_pct']:.1%} dentro del ruido de un día normal ({vol:.1%})")
    if len(open_calls) >= cfg["max_open_calls"]:
        v.append(f"ya hay {len(open_calls)} operaciones abiertas")
    if any(o["symbol"] == c["symbol"] for o in open_calls):
        v.append(f"ya hay una operación abierta en {c['symbol']}")
    room = limits.max_gross_exposure - sum(o["size"] for o in open_calls)
    size = min(cfg["risk_per_call"] / (c["stop_pct"] + cost), limits.max_order_fraction, max(room, 0.0))
    if size <= 0:
        v.append("sin hueco: exposición total al límite")
    return v, round(size, 4)


def add(c: dict, now: dt.datetime | None = None) -> dict:
    cfg, uni, limits = desk_config(), data.load_universe(), load_limits()
    periods = symbol_periods(uni)
    bad = validate(c, periods, cfg)
    if bad:
        raise SystemExit("decisión no registrada: " + "; ".join(bad))
    bars = data.load_bars([c["symbol"]]).get(c["symbol"])
    if bars is None or bars.empty:
        raise SystemExit(f"decisión no registrada: no hay datos de {c['symbol']}")
    now = now or dt.datetime.now(dt.timezone.utc)
    calls = load_calls()
    acct = ROOT / "state" / "paper_account.json"
    halted = kill_switch_on(limits) or bool(acct.exists() and json.loads(acct.read_text()).get("halted"))
    open_calls = [x for x in calls if x["decision"] == "EJECUTAR" and x["status"] == "abierta"]
    v, size = vetoes(c, bars, open_calls, limits, cfg, now.date(), c["symbol"] in uni["etf"]["symbols"], halted)
    rec = {k: c[k] for k in FIELDS}
    rec["proposed"] = c["decision"]
    if c["decision"] == "EJECUTAR" and v:
        rec["decision"] = "RECHAZAR"
    rec.update(vetoes=v, size=size if rec["decision"] == "EJECUTAR" else 0.0, status="abierta",
               ts=now.isoformat(timespec="seconds"), last_bar=str(bars.index[-1].date()),
               ref_close=float(bars["close"].iloc[-1]), cost=cfg["cost_bps"] / 1e4)
    rec["id"] = "M-" + hashlib.sha256(f"{rec['ts']}|{rec['symbol']}|{len(calls)}".encode()).hexdigest()[:8]
    save_calls(calls + [rec])
    return rec


def settle(c: dict, bars: pd.DataFrame) -> dict | None:
    """Outcome of a call, or None while it is still running. Enters at the first open after the day it was made."""
    after = bars[bars.index > pd.Timestamp(c["ts"][:10])]
    if after.empty:
        return None
    w = after.iloc[: c["horizon_days"]]
    e, sgn = float(w["open"].iloc[0]), 1 if c["side"] == "largo" else -1
    stop, target = e * (1 - sgn * c["stop_pct"]), e * (1 + sgn * c["target_pct"])
    for t, b in w.iterrows():
        # a gap through the stop fills at the open, worse than the stop; both touched in one day = stop
        if sgn * (b["open"] - stop) <= 0:
            px, why = b["open"], "stop"
        elif (b["low"] <= stop) if sgn > 0 else (b["high"] >= stop):
            px, why = stop, "stop"
        elif (b["high"] >= target) if sgn > 0 else (b["low"] <= target):
            px, why = target, "objetivo"
        else:
            continue
        break
    else:
        if len(w) < c["horizon_days"]:
            return None
        t, px, why = w.index[-1], w["close"].iloc[-1], "plazo"
    ret = sgn * (float(px) / e - 1) - c["cost"]
    return {"entry": e, "exit": float(px), "exit_date": str(t.date()), "exit_reason": why, "ret": round(ret, 5), "win": ret > 0}


def score() -> dict:
    calls, cfg = load_calls(), desk_config()
    bars = data.load_bars(sorted({c["symbol"] for c in calls}))
    for c in calls:
        if c["status"] == "abierta" and c["symbol"] in bars:
            r = settle(c, bars[c["symbol"]])
            if r:
                c.update(r, status="cerrada")
    if calls:
        save_calls(calls)
    rep = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "abiertas": [{k: c[k] for k in ("id", "symbol", "side", "decision", "size")} for c in calls if c["status"] == "abierta"]}
    for d in DECISIONS:
        x = [c for c in calls if c["decision"] == d and c["status"] == "cerrada"]
        rep[d] = {"cerradas": len(x)}
        if x:
            p, y = np.array([c["prob"] for c in x]), np.array([c["win"] for c in x], float)
            rep[d].update(aciertos=round(float(y.mean()), 3), prob_media=round(float(p.mean()), 3),
                          ret_medio=round(float(np.mean([c["ret"] for c in x])), 5),
                          brier=round(float(((p - y) ** 2).mean()), 3))
    taken = [c for c in calls if c["decision"] == "EJECUTAR" and c["status"] == "cerrada"]
    rep["resultado_total"] = round(sum(c["ret"] * c["size"] for c in taken), 5)
    n = len(taken)
    need = cfg["min_calls_to_judge"]
    if n < need:
        rep["veredicto"] = f"Demasiado pronto: {n} operaciones cerradas de {need}."
    else:
        r = np.array([c["ret"] for c in taken])
        t = r.mean() / r.std(ddof=1) * np.sqrt(n) if r.std() else 0.0
        rep["t"] = round(float(t), 2)
        rep["veredicto"] = "Ventaja probable (t > 3)." if t > 3 else "Sin ventaja demostrada."
    out = ROOT / "journal" / "desk" / "marcador.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "add":
        res = add(json.loads(Path(sys.argv[2]).read_text()))
    elif sys.argv[1:] == ["score"]:
        res = score()
    else:
        raise SystemExit(__doc__)
    print(json.dumps(res, indent=1, ensure_ascii=False))
