"""What whole shares and the minimum commission do to the pilot strategy in a small account.

For many start dates it runs the engine's own order rules (open/close, 50% drift, order cap, whole
shares) for 3 years. At each start the proxies are rescaled to today's UCITS share price, so one share
weighs what it would weigh now. Costs: max(1.25 EUR, 0.05%) per order plus 3 bps. Cash earns nothing
and currency moves are ignored. This is a sizing study of an already registered trial, not a new one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.ibkr_broker import plan_rebalance  # noqa: E402
from research import data  # noqa: E402
from research.strategies import Hypothesis  # noqa: E402

SHARE_EUR = {"SPY": 130.08, "IEF": 142.9, "GLD": 66.22, "DBC": 8.91}  # IBKR closes of 2026-12-18
YEARS, MIN_FEE, FEE, SLIP = 3, 1.25, 0.0005, 0.0003


def simulate(px: np.ndarray, w: np.ndarray, syms: list[str], equity: float, cap: float, order_cap: float):
    cash, pos, orders, fees = equity, {}, 0, 0.0
    curve = [equity]
    for t in range(1, len(px)):
        ref = dict(zip(syms, px[t - 1]))
        now = dict(zip(syms, px[t]))
        eq = cash + sum(q * ref[s] for s, q in pos.items())
        for _, s, q in plan_rebalance(dict(zip(syms, w[t - 1] * cap)), pos, ref, eq, 0.5):
            if abs(q) * ref[s] > order_cap * eq:
                continue
            fee = max(MIN_FEE, FEE * abs(q) * now[s]) + SLIP * abs(q) * now[s]
            if q > 0 and q * now[s] + fee > cash:
                continue
            cash -= q * now[s] + fee
            fees, orders = fees + fee, orders + 1
            pos[s] = pos.get(s, 0) + q
            if pos[s] == 0:
                del pos[s]
        curve.append(cash + sum(q * now[s] for s, q in pos.items()))
    c = np.array(curve)
    years = len(px) / 252
    return ((c[-1] / equity) ** (1 / years) - 1, (c / np.maximum.accumulate(c) - 1).min(), orders / years, fees / years / equity)


def main(excluded: list[str]) -> pd.DataFrame:
    trial = next(r for r in (json.loads(p.read_text()) for p in (ROOT / "journal" / "trials").glob("*.json"))
                 if r.get("hypothesis") == "trend_pilot_window200")
    syms = list(SHARE_EUR)
    closes = pd.DataFrame({s: b["close"] for s, b in data.load_bars(syms).items()})[syms].dropna()
    w = Hypothesis(trial["family"], trial["universe"], trial["params"]).weights(closes).fillna(0.0)
    w[excluded] = 0.0
    n = YEARS * 252
    starts = range(260, len(closes) - n, 63)
    rows = []
    for cap, oc in ((0.30, 0.35), (1.00, 0.45)):
        for e in (400, 500, 1000, 2000, 3000):
            res = []
            for i in starts:
                px = closes.iloc[i:i + n].to_numpy()
                px = px / px[0] * np.array([SHARE_EUR[s] for s in syms])
                res.append(simulate(px, w.iloc[i:i + n].to_numpy(), syms, float(e), cap, oc))
            r = np.array(res)
            rows.append({"cap": cap, "order_cap": oc, "eur": e, "cagr_median": np.median(r[:, 0]),
                         "windows_losing": (r[:, 0] < 0).mean(), "worst_dd": r[:, 1].min(),
                         "orders_year": r[:, 2].mean(), "fees_year": r[:, 3].mean(), "windows": len(r)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[])
    print(main(ap.parse_args().exclude).round(4).to_string(index=False))
