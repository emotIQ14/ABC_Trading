"""Nightly/weekly research loop: test every hypothesis, journal every trial,
and let only strategies that pass all seven gates into registry/approved.json.

N for the deflated Sharpe is the number of distinct trials ever recorded in
journal/trials/, so a fund that forgets its failures cannot overstate its
successes. A trial is identified by its hypothesis and the hash of the code that
defines it: re-running the same idea on fresh data re-tests it, it does not add
a trial.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from . import data
from .backtest import sharpe
from .gates import RULES, evaluate
from .strategies import candidate_hypotheses

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "journal" / "trials"
REGISTRY = ROOT / "registry" / "approved.json"
CODE_HASH = hashlib.sha256(
    b"".join((ROOT / "research" / f).read_bytes() for f in ("strategies.py", "backtest.py"))
).hexdigest()[:12]


def trial_id(hyp) -> str:
    """Stable per idea: the hypothesis name plus the source of its family function."""
    import inspect

    from .strategies import FAMILIES

    src = inspect.getsource(FAMILIES[hyp.family])
    return "H-" + hashlib.sha256(f"{hyp.name}|{src}".encode()).hexdigest()[:8]


def _per_day_sr_all() -> list[float]:
    out = []
    for p in TRIALS.glob("*.json"):
        rec = json.loads(p.read_text())
        if rec.get("sr_per_day") is not None:
            out.append(rec["sr_per_day"])
    return out


def run(refresh_data: bool = True) -> dict:
    TRIALS.mkdir(parents=True, exist_ok=True)
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    if refresh_data:
        data.refresh()
    uni = data.load_universe()
    hyps = candidate_hypotheses()
    panels = {k: (data.panel(uni[k]["symbols"], "close"), data.panel(uni[k]["symbols"], "open")) for k in ("etf", "crypto", "carry", "pilot")}

    # pass 1: per-day Sharpe of each new trial so N and the variance include them
    pre = {}
    for h in hyps:
        closes, opens = panels[h.universe]
        if closes.empty:
            continue
        from .backtest import backtest_portfolio
        d = backtest_portfolio(opens, h.weights(closes), uni[h.universe]["fee_bps"], uni[h.universe]["slip_bps"])
        sd = d.std() if len(d) > 1 else 0.0
        pre[h.name] = float(d.mean() / sd) if sd and sd == sd else 0.0
        tid = trial_id(h)
        p = TRIALS / f"{tid}.json"
        if not p.exists():
            p.write_text(json.dumps({"id": tid, "hypothesis": h.name, "sr_per_day": pre[h.name], "status": "pending"}))
    srs = _per_day_sr_all()
    n_trials, sr_var = len(srs), float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0

    approved, results = [], []
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    for h in hyps:
        if h.name not in pre:
            continue
        if pre[h.name] == 0.0:  # never traded: record and skip the gates
            rec = {"id": trial_id(h), "hypothesis": h.name, "verdict": "REJECT", "failed_gates": ["sample_size"],
                   "sr_per_day": 0.0, "n_trials_to_date": n_trials, "ts": now, "note": "no trades"}
            (TRIALS / f"{rec['id']}.json").write_text(json.dumps(rec, indent=1))
            continue
        closes, opens = panels[h.universe]
        u = uni[h.universe]
        ev = evaluate(h, closes, opens, u["fee_bps"], u["slip_bps"], u["periods_per_year"], n_trials, sr_var)
        failed = [g for g, ok in ev["gates"].items() if not ok]
        verdict = "APPROVE" if not failed else "REJECT"
        rec = {
            "id": trial_id(h), "author": "research-loop", "hypothesis": h.name,
            "family": h.family, "universe": h.universe, "params": h.params,
            "rationale": h.rationale, "way_to_fail": h.way_to_fail,
            "inputs": [f"data/raw/{s}.csv" for s in u["symbols"]], "code_hash": CODE_HASH,
            "verdict": verdict, "failed_gates": failed, "gates": ev["gates"], "stats": ev["stats"],
            "sr_per_day": pre[h.name], "n_trials_to_date": n_trials, "ts": now,
        }
        (TRIALS / f"{rec['id']}.json").write_text(json.dumps(rec, indent=1, default=float))
        results.append(rec)
        if verdict == "APPROVE":
            approved.append({k: rec[k] for k in ("id", "hypothesis", "family", "universe", "params", "stats", "ts")})

    REGISTRY.write_text(json.dumps(approved, indent=1, default=float))
    # best rejected candidate = the incubation strategy (paper plumbing only, never promoted)
    # carry returns are synthetic (no basis or counterparty risk), so carry can never be the incubation pick
    SYNTHETIC = {"carry"}
    ranked = sorted([r for r in results if r["family"] not in SYNTHETIC], key=lambda r: (sum(r["gates"].values()), r["stats"]["sharpe_holdout"]), reverse=True)
    summary = {
        "ts": now, "ideas_tested": len(results), "n_trials_to_date": n_trials,
        "approved": [a["hypothesis"] for a in approved],
        "best_candidate": ranked[0]["hypothesis"] if ranked else None,
        "top_reject_gate": _top_reject(results), "gate_rules": RULES,
    }
    (ROOT / "journal" / "last_research.json").write_text(json.dumps(summary, indent=1))
    (ROOT / "registry" / "incubation.json").write_text(json.dumps(
        {k: ranked[0][k] for k in ("id", "hypothesis", "family", "universe", "params", "stats", "gates")} if ranked else {},
        indent=1, default=float))
    return {"summary": summary, "results": results}


def _top_reject(results) -> str | None:
    counts: dict[str, int] = {}
    for r in results:
        for g in r["failed_gates"]:
            counts[g] = counts.get(g, 0) + 1
    if not counts:
        return None
    g = max(counts, key=counts.get)
    return f"{g} ({counts[g]})"


if __name__ == "__main__":
    import sys

    out = run(refresh_data="--no-refresh" not in sys.argv)
    for r in out["results"]:
        s = r["stats"]
        mark = "".join("✓" if v else "·" for v in r["gates"].values())
        print(f"{r['verdict']:7} {mark} {r['hypothesis']:40} SR {s['sharpe']:5.2f} hold {s['sharpe_holdout']:5.2f} "
              f"t {s['t_stat']:5.2f} DSR {s['dsr']:.2f} trips {s['round_trips']}")
    print(json.dumps(out["summary"], indent=1, ensure_ascii=False))
