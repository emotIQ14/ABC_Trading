"""Daily trading cycle (paper always; IBKR shadow or live when its three locks allow). Runs from launchd once a day after the daily bars close.

1. KILL file present -> cancel every pending order and stop.
2. Refresh and validate data.
3. Fill yesterday's orders at today's open (next-bar fill).
4. Mark to market; apply daily-loss halt and max-drawdown flatten.
5. Block trading if data is older than max_data_age_bars.
6. Target weights = sum over strategies of w_strategy (eq. 12) x asset weights.
7. Every order passes the pre-trade check before it is queued.

Only strategies in registry/approved.json trade. If none is approved and
config/engine.toml has incubation = true, the best rejected candidate runs as an
INCUBATION strategy so the plumbing is tested; it is labelled as such
everywhere and can never be promoted past paper.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import ibkr_broker  # noqa: E402
from engine.paper_broker import PaperBroker  # noqa: E402
from engine.risk import Reject, ewma_sigma, kill_switch_on, load_limits, pre_trade, scale_to_gross, strategy_weight  # noqa: E402
from research import data  # noqa: E402
from research.backtest import backtest_portfolio  # noqa: E402
from research.strategies import Hypothesis  # noqa: E402

LOG = ROOT / "journal" / "engine.log"
HEARTBEAT = ROOT / "state" / "heartbeat.json"
MIN_TRADE_FRACTION = 0.02  # ignore rebalances smaller than 2% of equity


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {msg}"
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line)


def engine_config() -> dict:
    with open(ROOT / "config" / "engine.toml", "rb") as f:
        return tomllib.load(f)


def active_strategies(cfg: dict) -> list[dict]:
    reg = ROOT / "registry" / "approved.json"
    approved = json.loads(reg.read_text()) if reg.exists() else []
    for a in approved:
        a["stage"] = "paper"
    if approved:
        return approved
    name = cfg.get("incubation_strategy")
    if cfg.get("incubation") and name:  # operator picked the incubation strategy by name
        for p in sorted((ROOT / "journal" / "trials").glob("*.json")):
            rec = json.loads(p.read_text())
            if rec.get("hypothesis") == name and "stats" in rec:
                rec["stage"] = "incubation"
                return [rec]
        log(f"incubation_strategy {name} not found in journal/trials; falling back to the automatic pick")
    inc = ROOT / "registry" / "incubation.json"
    if cfg.get("incubation") and inc.exists():
        s = json.loads(inc.read_text())
        if s:
            s["stage"] = "incubation"
            return [s]
    return []


def bars_behind(last: pd.Timestamp, kind: str, today: dt.date) -> int:
    expected = today - dt.timedelta(days=1)
    if last.date() >= expected:
        return 0
    if kind in ("crypto", "carry"):
        return (expected - last.date()).days
    return int(np.busday_count(last.date() + dt.timedelta(days=1), expected + dt.timedelta(days=1)))


def run(refresh: bool = True) -> dict:
    limits, cfg, uni = load_limits(), engine_config(), data.load_universe()
    broker = PaperBroker(uni["paper"]["starting_equity"])
    today = dt.datetime.now(dt.timezone.utc).date()
    status: dict = {"date": str(today), "orders": [], "rejects": [], "breaches": []}

    if kill_switch_on(limits):
        n = broker.cancel_all()
        broker.save()
        log(f"KILL switch present: cancelled {n} pending orders, engine stopped")
        status["killed"] = True
        try:
            status["ibkr"] = ibkr_broker.kill(ibkr_broker.resolve_mode(cfg), log=log)
        except Exception as e:  # the paper side is already safe; report and stop
            status["ibkr"] = f"error: {e}"
            log(f"IBKR KILL failed: {e}")
        _heartbeat(status)
        return status

    if refresh:
        rep = data.refresh()
        if rep["quarantined"] or rep["errors"]:
            log(f"data issues: quarantined={list(rep['quarantined'])} errors={list(rep['errors'])}")

    kinds = {s: k for k in ("etf", "crypto", "carry", "pilot") for s in uni[k]["symbols"]}
    bars = data.load_bars(list(kinds))
    last_close = {s: float(b["close"].iloc[-1]) for s, b in bars.items()}

    for f in broker.fill_pending(bars):
        log(f"FILL {f['symbol']} {f['qty']:+.4f} @ {f['price']:.4f} on {f['filled_on']} ({f['reason']})")

    # positions in a symbol whose data is missing cannot be valued: block trading
    missing = [s for s in broker.s["positions"] if s not in last_close]
    eq = broker.equity({**last_close, **{s: 0.0 for s in missing}})
    hist = broker.s["equity_history"]
    prev_eq = hist[-1]["equity"] if hist else eq
    if not hist or hist[-1]["date"] != str(today):
        hist.append({"date": str(today), "equity": round(eq, 2)})
    else:
        hist[-1]["equity"] = round(eq, 2)
    broker.s["peak"] = max(broker.s["peak"], eq)
    dd = eq / broker.s["peak"] - 1
    day_ret = eq / prev_eq - 1 if prev_eq else 0.0
    status.update(equity=round(eq, 2), drawdown=round(dd, 4), day_return=round(day_ret, 4))

    halted = bool(broker.s.get("halted"))
    if dd <= limits.max_drawdown:
        broker.s["halted"] = f"max_drawdown {dd:.2%} on {today}"
        status["breaches"].append("max_drawdown")
        for sym, q in list(broker.s["positions"].items()):
            broker.submit(sym, -q, str(bars[sym].index[-1].date()), _cost(uni, kinds[sym]), "flatten: max_drawdown")
        log(f"BREACH max_drawdown {dd:.2%}: flattening everything, operator must clear 'halted' in state")
        halted = True
    elif day_ret <= limits.daily_loss_halt:
        status["breaches"].append("daily_loss_halt")
        log(f"BREACH daily loss {day_ret:.2%}: no new orders today")
        halted = True

    strategies = active_strategies(cfg)
    syms_needed = set(missing)
    for st in strategies:
        syms_needed |= set(uni[st["universe"]]["symbols"])
    ages = {s: (bars_behind(bars[s].index[-1], kinds[s], today) if s in bars else 99) for s in syms_needed}
    status["data_age_bars"] = max(ages.values(), default=0)
    if status["data_age_bars"] > limits.max_data_age_bars:
        status["breaches"].append("max_data_age_bars")
        log(f"BLOCK: stale data {ages}")
        halted = True

    targets: dict[str, float] = {}
    status["strategies"] = []
    for st in strategies:
        u = uni[st["universe"]]
        syms = [s for s in u["symbols"] if s in bars]
        closes = pd.DataFrame({s: bars[s]["close"] for s in syms}).sort_index()
        opens = pd.DataFrame({s: bars[s]["open"] for s in syms}).sort_index()
        hyp = Hypothesis(st["family"], st["universe"], st["params"])
        w_assets = hyp.weights(closes)
        daily = backtest_portfolio(opens, w_assets, u["fee_bps"], u["slip_bps"])
        sig_hat = ewma_sigma(daily.iloc[-500:], u["periods_per_year"])
        w_strat = strategy_weight(sig_hat, st["stats"]["ann_return"], st["stats"]["ann_vol"], limits.max_strategy_weight)
        status["strategies"].append({"name": st["hypothesis"], "stage": st["stage"], "weight": round(w_strat, 4),
                                     "sigma_hat": round(sig_hat, 4)})
        for s, w in w_assets.iloc[-1].items():
            targets[s] = targets.get(s, 0.0) + w_strat * float(w)
    targets = scale_to_gross(targets, limits.max_gross_exposure)

    drift = float(cfg.get("rebalance_drift", 0.5))
    # IBKR (shadow or live) runs on the same targets but on its own account, equity and limits
    mode = ibkr_broker.resolve_mode(cfg)
    if mode.mode != "paper":
        try:
            status["ibkr"] = ibkr_broker.run_cycle(
                mode, targets if strategies else None, limits, drift,
                blocked="stale signal data" if "max_data_age_bars" in status["breaches"] else None, log=log)
        except Exception as e:
            status["ibkr"] = {"mode": mode.mode, "error": f"{type(e).__name__}: {e}"}
            log(f"IBKR cycle failed ({mode.mode}): {type(e).__name__}: {e}")
    else:
        status["ibkr"] = {"mode": "paper", "reasons": mode.reasons}
    if not halted:
        # unfilled rebalances from an earlier run today are replaced, never stacked
        broker.s["pending"] = [o for o in broker.s["pending"] if o["reason"] != "rebalance"]
        gross = broker.gross(last_close)
        wanted = []
        for s in set(targets) | set(broker.s["positions"]):
            if s not in last_close:
                continue
            tgt_val = targets.get(s, 0.0) * eq
            cur_val = broker.s["positions"].get(s, 0.0) * last_close[s]
            diff = tgt_val - cur_val
            opening_or_closing = (tgt_val == 0) != (cur_val == 0)
            if not opening_or_closing:
                # resize an open position only when it is far from target: every order pays a minimum commission
                if abs(diff) < MIN_TRADE_FRACTION * eq or abs(diff) < drift * abs(cur_val):
                    continue
            wanted.append((abs(tgt_val) - abs(cur_val), s, diff))
        for dgross, s, diff in sorted(wanted):  # reduce exposure first
            qty = diff / last_close[s]
            try:
                pre_trade(qty, last_close[s], gross + dgross, eq, limits, halted)
            except Reject as r:
                status["rejects"].append({"symbol": s, "reason": str(r)})
                log(f"REJECT {s} {qty:+.4f}: {r}")
                continue
            gross += dgross
            broker.submit(s, qty, str(bars[s].index[-1].date()), _cost(uni, kinds[s]), "rebalance")
            status["orders"].append({"symbol": s, "qty": round(qty, 6), "target_weight": round(targets.get(s, 0.0), 4)})
            log(f"ORDER {s} {qty:+.4f} (target {targets.get(s, 0.0):.2%}) fills at next open")

    status["positions"] = {s: round(q, 6) for s, q in broker.s["positions"].items()}
    status["cash"] = round(broker.s["cash"], 2)
    status["halted"] = broker.s.get("halted")
    broker.save()
    _heartbeat(status)
    log(f"cycle done: equity {eq:,.2f} dd {dd:.2%} orders {len(status['orders'])} breaches {status['breaches']}")
    return status


def _cost(uni: dict, kind: str) -> float:
    return uni[kind]["fee_bps"] + uni[kind]["slip_bps"]


def _heartbeat(status: dict) -> None:
    HEARTBEAT.parent.mkdir(parents=True, exist_ok=True)
    HEARTBEAT.write_text(json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                     **status}, indent=1, default=str))


if __name__ == "__main__":
    print(json.dumps(run(refresh="--no-refresh" not in sys.argv), indent=1, default=str))
