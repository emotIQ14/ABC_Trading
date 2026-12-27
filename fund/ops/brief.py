"""Morning brief (Listing 11): one file the operator reads each morning."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def build() -> dict:
    research = _read(ROOT / "journal" / "last_research.json", {})
    hb = _read(ROOT / "state" / "heartbeat.json", {})
    mon = _read(ROOT / "state" / "monitor.json", {})
    acct = _read(ROOT / "state" / "paper_account.json", {})
    refresh = _read(ROOT / "data" / "last_refresh.json", {})
    desk = _read(ROOT / "journal" / "desk" / "marcador.json", {})
    today = str(dt.datetime.now(dt.timezone.utc).date())
    facts = _read(ROOT / "journal" / "desk" / today / "datos.json", {})
    hist = acct.get("equity_history", [])
    start = hist[0]["equity"] if hist else None
    brief = {
        "date": today,
        "ideas_tested": research.get("ideas_tested", 0),
        "n_trials_to_date": research.get("n_trials_to_date", 0),
        "approved": len(research.get("approved", [])),
        "top_reject": research.get("top_reject_gate"),
        "live": {
            "strategies": [f"{s['name']} [{s['stage']}] w={s['weight']}" for s in hb.get("strategies", [])],
            "equity": hb.get("equity"),
            "pnl_day": f"{hb.get('day_return', 0) * 100:+.2f}%",
            "pnl_total": f"{(hb['equity'] / start - 1) * 100:+.2f}%" if start and hb.get("equity") else None,
            "drawdown": hb.get("drawdown"),
            "breaches": len(hb.get("breaches", [])),
            "data_age_bars": hb.get("data_age_bars"),
            "positions": hb.get("positions", {}),
            "orders_queued": len(hb.get("orders", [])),
        },
        "ibkr": hb.get("ibkr"),
        "desk": {  # paper calls of the trading desk (/mesa); never orders
            "open": [c for c in desk.get("abiertas", []) if c["decision"] == "EJECUTAR"],
            "verdict": desk.get("veredicto"),
            "unusual_moves": {s: f["rarezas_5d"] for s, f in facts.get("activos", {}).items() if f["rarezas_5d"]},
        },
        "kill_switch": (ROOT / "KILL").exists(),
        "halted": acct.get("halted"),
        "monitor_problems": {k: v for k, v in mon.get("checks", {}).items() if v},
        "quarantined_data": list(refresh.get("quarantined", {})),
        "awaiting_signature": [],  # nothing is promoted past paper without the operator
    }
    out = ROOT / "journal" / "briefs" / f"{brief['date']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(brief, indent=1, ensure_ascii=False))
    (ROOT / "journal" / "briefs" / "latest.json").write_text(json.dumps(brief, indent=1, ensure_ascii=False))
    return brief


if __name__ == "__main__":
    print(json.dumps(build(), indent=1, ensure_ascii=False))
