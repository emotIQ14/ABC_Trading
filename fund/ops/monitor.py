"""Ops Monitor (Section VI-C). Read-only view of the system, run every hour.

Checks: the engine is alive, data is fresh, limits hold, and live daily returns
sit inside the range the backtest predicted. Its single power only ever reduces
risk: when a check fails twice in a row it creates the KILL file.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.risk import load_limits  # noqa: E402

STATE = ROOT / "state" / "monitor.json"
ALERTS = ROOT / "journal" / "alerts.log"
MAX_HEARTBEAT_HOURS = 50  # engine runs daily; a closed laptop over a weekend must not trip it


def checks() -> dict[str, str | None]:
    lim = load_limits()
    out: dict[str, str | None] = {}
    hb_path = ROOT / "state" / "heartbeat.json"
    if not hb_path.exists():
        return {"engine_alive": "no heartbeat yet"}
    hb = json.loads(hb_path.read_text())
    age_h = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(hb["ts"])).total_seconds() / 3600
    out["engine_alive"] = None if age_h <= MAX_HEARTBEAT_HOURS else f"heartbeat {age_h:.0f}h old"
    age = hb.get("data_age_bars", 0)
    out["data_fresh"] = None if age <= lim.max_data_age_bars else f"data {age} bars old"
    dd = hb.get("drawdown", 0.0)
    out["drawdown"] = None if dd > lim.max_drawdown else f"drawdown {dd:.2%}"
    ret = hb.get("day_return", 0.0)
    # 5 sigma of the strategy target vol (12%/yr) is ~3.8% a day: anything beyond is not the backtest
    out["returns_in_range"] = None if abs(ret) < 0.038 else f"day return {ret:.2%} outside backtest range"
    ib = hb.get("ibkr") if isinstance(hb.get("ibkr"), dict) else {}
    if ib.get("mode") == "live":
        problem = ib.get("error") or (f"IBKR drawdown {ib['drawdown']:.2%}" if ib.get("drawdown", 0) <= lim.max_drawdown else None)
        problem = problem or (f"IBKR day return {ib['day_return']:.2%}" if abs(ib.get("day_return", 0)) >= 0.038 else None)
        out["ibkr_live"] = problem
    return out


def alert(msg: str) -> None:
    ALERTS.parent.mkdir(parents=True, exist_ok=True)
    with open(ALERTS, "a") as f:
        f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {msg}\n")
    try:  # local macOS notification; nothing leaves the machine
        subprocess.run(["osascript", "-e", f'display notification "{msg[:180]}" with title "ABC Fund"'],
                       timeout=10, check=False)
    except Exception:
        pass


def run() -> dict:
    lim = load_limits()
    prev = json.loads(STATE.read_text()) if STATE.exists() else {"fails": {}}
    res = checks()
    fails = {}
    for name, problem in res.items():
        fails[name] = prev["fails"].get(name, 0) + 1 if problem else 0
    killed = False
    tripped = [n for n, c in fails.items() if c >= 2]
    kill = ROOT / lim.kill_switch_file
    if tripped and not kill.exists():
        kill.write_text(f"created by ops monitor {dt.datetime.now(dt.timezone.utc).isoformat()}: "
                        + "; ".join(f"{n}: {res[n]}" for n in tripped) + "\n")
        alert("KILL creado: " + ", ".join(f"{n} ({res[n]})" for n in tripped))
        killed = True
        # cancel open IBKR orders now instead of waiting for the next engine run (live mode only)
        subprocess.run([sys.executable, str(ROOT / "engine" / "ibkr_broker.py"), "--kill"],
                       timeout=60, check=False, capture_output=True)
    elif any(res.values()):
        alert("Aviso: " + ", ".join(f"{n} ({p})" for n, p in res.items() if p))
    # tell the operator once when the IBKR account reaches the starting capital
    hb_path = ROOT / "state" / "heartbeat.json"
    ib = json.loads(hb_path.read_text()).get("ibkr") if hb_path.exists() else None
    announced = prev.get("start_announced", False)
    if isinstance(ib, dict) and ib.get("started") and not announced:
        alert(f"La cuenta de IBKR ha llegado a {ib['start_at_eur']:.0f} EUR ({ib['equity']:.2f})")
        announced = True
    # shadow sends no orders, so a missed connection is a notice (once per run), never a KILL
    missed = prev.get("shadow_missed")
    if isinstance(ib, dict) and ib.get("mode") == "shadow" and ib.get("error"):
        ts = json.loads(hb_path.read_text())["ts"]
        if ts != missed:
            alert("El bot no pudo leer IBKR esta noche: abre IB Gateway y entra")
            missed = ts
    state = {"shadow_missed": missed, "start_announced": announced, "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "checks": res,
             "fails": fails, "kill_created": killed}
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1))
    return state


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
