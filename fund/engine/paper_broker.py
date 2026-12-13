"""A local simulated broker. No network, no keys, no real money.

Orders decided at a bar's close are filled at the OPEN of the next bar of that
symbol (the same rule as research/backtest.py), paying the universe's fee and
slippage. State lives in state/paper_account.json so the engine can restart.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "state" / "paper_account.json"


class PaperBroker:
    def __init__(self, starting_equity: float, path: Path = STATE):
        self.path = path
        if path.exists():
            self.s = json.loads(path.read_text())
        else:
            self.s = {"cash": starting_equity, "positions": {}, "pending": [], "fills": [],
                      "equity_history": [], "peak": starting_equity, "halted": None,
                      "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}

    # -- orders ----------------------------------------------------------------
    def submit(self, symbol: str, qty: float, decided_on: str, cost_bps: float, reason: str) -> None:
        self.s["pending"].append({"symbol": symbol, "qty": qty, "decided_on": decided_on,
                                  "cost_bps": cost_bps, "reason": reason})

    def cancel_all(self) -> int:
        n = len(self.s["pending"])
        self.s["pending"] = []
        return n

    def fill_pending(self, bars: dict[str, pd.DataFrame]) -> list[dict]:
        done, keep = [], []
        for o in self.s["pending"]:
            b = bars.get(o["symbol"])
            nxt = b[b.index > pd.Timestamp(o["decided_on"])] if b is not None else None
            if nxt is None or nxt.empty:
                keep.append(o)
                continue
            day, px_open = nxt.index[0], float(nxt["open"].iloc[0])
            side = 1 if o["qty"] > 0 else -1
            px = px_open * (1 + side * o["cost_bps"] / 1e4)
            self.s["cash"] -= o["qty"] * px
            pos = self.s["positions"].get(o["symbol"], 0.0) + o["qty"]
            if abs(pos) < 1e-9:
                self.s["positions"].pop(o["symbol"], None)
            else:
                self.s["positions"][o["symbol"]] = pos
            f = {**o, "filled_on": str(day.date()), "price": round(px, 6), "open": px_open}
            self.s["fills"].append(f)
            done.append(f)
        self.s["pending"] = keep
        return done

    # -- valuation ---------------------------------------------------------------
    def equity(self, last_close: dict[str, float]) -> float:
        return self.s["cash"] + sum(q * last_close[s] for s, q in self.s["positions"].items())

    def gross(self, last_close: dict[str, float]) -> float:
        return sum(abs(q) * last_close[s] for s, q in self.s["positions"].items())

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.s["fills"] = self.s["fills"][-500:]
        self.path.write_text(json.dumps(self.s, indent=1))
