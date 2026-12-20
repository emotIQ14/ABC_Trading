"""Interactive Brokers connector (IB Gateway / TWS through ib_async).

Three locks decide what this module may do. Any lock missing means a safer mode:

  1. config/engine.toml   broker = "paper" | "shadow" | "live"   (operator file; default paper)
  2. environment          IBKR_HOST, IBKR_PORT, IBKR_CLIENT_ID, IBKR_ACCOUNT  (~/.abc_fund.env)
  3. LIVE_APPROVED        a file Ander writes by hand in the fund folder:
                              approved_on = 2027-01-31
                              account = "U1234567"
                              max_capital_eur = 3000
                              start_at_eur = 2000

  paper  : this module does nothing; the simulated PaperBroker is the only broker.
  shadow : locks 1 (shadow or live) and 2. Reads the account, resolves the contracts, computes
           the orders it would send and writes them to journal/ibkr_orders.jsonl. Nothing is sent:
           the session is wrapped in NoOrders, which raises on any order or cancel call. ib_async's
           readonly flag only skips order queries at connect; the broker-side lock is the
           "Read-Only API" box in IB Gateway, which should stay ticked until live.
  live   : all three locks, the account in LIVE_APPROVED equals IBKR_ACCOUNT, approved_on is not in
           the future, and the account's net liquidation is within max_capital_eur (+10%).
           The first order waits until the account has reached start_at_eur once.
           Only then are limit orders sent. A live request that fails a check runs as shadow.

Every order still passes engine.risk.pre_trade. Orders are DAY limit orders within +-0.5% of the
reference price, whole shares, tagged orderRef "abcfund". KILL cancels every open order at IBKR.
The language model is not in this path: this is deterministic code run by launchd.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.risk import Limits, Reject, pre_trade  # noqa: E402

STATE = ROOT / "state" / "ibkr_account.json"
ORDER_LOG = ROOT / "journal" / "ibkr_orders.jsonl"
APPROVAL = ROOT / "LIVE_APPROVED"
INSTRUMENTS = ROOT / "config" / "instruments.toml"
MODES = ("paper", "shadow", "live")
ENV_KEYS = ("IBKR_HOST", "IBKR_PORT", "IBKR_CLIENT_ID", "IBKR_ACCOUNT")
ORDER_REF = "abcfund"
LIMIT_BAND = 0.005          # limit price within 0.5% of the reference price
CAPITAL_TOLERANCE = 1.10    # live stops if net liquidation exceeds the approved capital by >10%
START_AT_EUR = 2000.0       # Ander, 2026-12-20: aims to fund the account with 2,000 EUR before going live
FLOW_TOLERANCE = 0.02       # unexplained equity changes above 2% are deposits or withdrawals, not returns
MIN_TRADE_FRACTION = 0.02   # same rule as the paper engine


class IBKRError(Exception):
    pass


class NoOrders:
    """Wraps an IB session so that no order or cancel can leave it. Used for everything but live."""
    BLOCKED = {"placeOrder", "cancelOrder", "reqGlobalCancel", "bracketOrder", "oneCancelsAll",
               "exerciseOptions", "client", "wrapper"}

    def __init__(self, ib):
        self._ib = ib

    def __getattr__(self, name):
        if name in self.BLOCKED:
            raise IBKRError(f"{name} is blocked outside live mode")
        return getattr(self._ib, name)


@dataclass
class Mode:
    mode: str
    reasons: list[str]
    env: dict = field(default_factory=dict)
    approval: dict | None = None


def _today() -> dt.date:
    return dt.datetime.now(dt.timezone.utc).date()


def resolve_mode(cfg: dict, env: dict | None = None, today: dt.date | None = None,
                 approval_path: Path = APPROVAL) -> Mode:
    env = dict(os.environ) if env is None else env
    today = today or _today()
    want = str(cfg.get("broker", "paper")).lower()
    if want not in MODES:
        return Mode("paper", [f"unknown broker mode {want!r} in config/engine.toml"])
    if want == "paper":
        return Mode("paper", ["broker = paper"])
    missing = [k for k in ENV_KEYS if not env.get(k)]
    if missing:
        return Mode("paper", [f"missing environment variables {missing}"])
    e = {k: env[k] for k in ENV_KEYS}
    try:
        int(e["IBKR_PORT"]), int(e["IBKR_CLIENT_ID"])
    except ValueError:
        return Mode("paper", ["IBKR_PORT and IBKR_CLIENT_ID must be integers"])
    if want == "shadow":
        return Mode("shadow", ["broker = shadow"], e)
    # live requested: every failed check falls back to shadow, which sends nothing
    if not approval_path.exists():
        return Mode("shadow", ["live requested but LIVE_APPROVED is missing"], e)
    try:
        appr = tomllib.loads(approval_path.read_text())
    except tomllib.TOMLDecodeError as err:
        return Mode("shadow", [f"LIVE_APPROVED unreadable: {err}"], e)
    problems = []
    on = appr.get("approved_on")
    if not isinstance(on, dt.date) or isinstance(on, dt.datetime):
        problems.append("approved_on must be a date like 2027-01-31")
    elif on > today:
        problems.append(f"approved_on {on} is in the future")
    if appr.get("account") != e["IBKR_ACCOUNT"]:
        problems.append("account in LIVE_APPROVED differs from IBKR_ACCOUNT")
    cap = appr.get("max_capital_eur")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap <= 0:
        problems.append("max_capital_eur must be a positive number")
    start = appr.get("start_at_eur")
    if not isinstance(start, (int, float)) or isinstance(start, bool) or start < 0:
        problems.append("start_at_eur must be a number, for example 2000")
    if problems:
        return Mode("shadow", ["live requested but " + "; ".join(problems)], e)
    return Mode("live", ["all three locks present"], e, appr)


# ---- contracts and market data ---------------------------------------------------

def load_instruments(path: Path = INSTRUMENTS) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def resolve_contracts(ib, instruments: dict) -> tuple[dict, dict]:
    """proxy -> contract, and proxy -> reason for every instrument that did not resolve."""
    from ib_async import Contract

    found, failed = {}, {}
    for proxy, spec in instruments.items():
        why = []
        for exchange, currency in spec["listings"]:
            q = Contract(secType="STK", secIdType="ISIN", secId=spec["isin"], exchange=exchange, currency=currency)
            details = ib.reqContractDetails(q) or []
            if len(details) == 1:
                found[proxy] = details[0].contract
                break
            why.append(f"{exchange}/{currency}: {'none' if not details else f'{len(details)} matches (ambiguous)'}")
        else:
            failed[proxy] = "; ".join(why)
    return found, failed


def reference_price(ib, contract, today: dt.date, max_age_bars: int) -> tuple[float | None, str]:
    """Last daily close from IBKR, or a delayed snapshot when there are no bars. None if stale."""
    try:
        bars = ib.reqHistoricalData(contract, endDateTime="", durationStr="10 D", barSizeSetting="1 day",
                                    whatToShow="TRADES", useRTH=True)
    except Exception:
        bars = []
    if bars:
        last = bars[-1]
        day = last.date if isinstance(last.date, dt.date) else dt.date.fromisoformat(str(last.date)[:10])
        behind = int(np.busday_count(day + dt.timedelta(days=1), today)) if day < today else 0
        if behind > max_age_bars:
            return None, f"last IBKR bar {day} is {behind} bars old"
        return float(last.close), f"close {day}"
    ib.reqMarketDataType(3)  # delayed data needs no subscription
    t = (ib.reqTickers(contract) or [None])[0]
    p = None if t is None else t.marketPrice()
    if p is None or (isinstance(p, float) and math.isnan(p)):
        p = None if t is None else t.close
    if p is None or (isinstance(p, float) and (math.isnan(p) or p <= 0)):
        return None, "no price from IBKR"
    return float(p), "delayed snapshot"


def fx_to_base(ib, currency: str, base: str) -> float | None:
    """Units of `base` per unit of `currency`, from IBKR's last daily midpoint. None if unknown."""
    if currency == base:
        return 1.0
    from ib_async import Forex

    try:
        bars = ib.reqHistoricalData(Forex(base + currency), endDateTime="", durationStr="10 D",
                                    barSizeSetting="1 day", whatToShow="MIDPOINT", useRTH=True)
        px = float(bars[-1].close)
    except Exception:
        return None
    return 1 / px if px > 0 else None


def _connect(mode: Mode):
    from ib_async import IB

    ib = IB()
    e = mode.env
    ib.connect(e["IBKR_HOST"], int(e["IBKR_PORT"]), clientId=int(e["IBKR_CLIENT_ID"]),
               readonly=mode.mode != "live", timeout=20, account=e["IBKR_ACCOUNT"])
    return ib


def _net_liquidation(ib, account: str) -> tuple[float, str]:
    vals = [v for v in ib.accountSummary(account) if v.tag == "NetLiquidation"]
    if not vals:
        raise IBKRError("NetLiquidation not reported")
    return float(vals[0].value), vals[0].currency


# ---- state ---------------------------------------------------------------------

def _load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"equity_history": [], "halted": None, "positions": {}, "last_sent": {}, "started": False}


def performance(st: dict, today: dt.date, eq: float, positions: dict, prices: dict) -> tuple[float, float, float]:
    """(day return, drawdown, flow), with deposits and withdrawals taken out.

    The day's return is yesterday's positions times their price change. What is left of the equity
    change counts as return too when it is small (fees, interest, fill price) and as a cash flow when
    it exceeds FLOW_TOLERANCE. Returns compound into an index; drawdown is measured on that index."""
    last = st.get("snapshot")
    if last and last["date"] != str(today):
        st["prev"] = last
    prev = st.get("prev")
    day_ret, flow, index = 0.0, 0.0, 1.0
    if prev:
        index = prev["index"]
        if prev["equity"] > 0:
            pnl = sum(q * (prices[s] - prev["prices"][s]) for s, q in prev["positions"].items()
                      if s in prices and s in prev["prices"])
            rest = eq - prev["equity"] - pnl
            if abs(rest) > FLOW_TOLERANCE * prev["equity"]:
                flow = rest
            else:
                pnl += rest
            day_ret = pnl / prev["equity"]
        else:
            flow = eq
    index *= 1 + day_ret
    st["index_peak"] = max(st.get("index_peak", 1.0), index)
    st["snapshot"] = {"date": str(today), "equity": eq, "positions": positions, "prices": prices, "index": index}
    return day_ret, index / st["index_peak"] - 1, flow


def _append_orders(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def plan_rebalance(targets: dict[str, float], positions: dict[str, float], prices: dict[str, float],
                   equity: float, drift: float) -> list[tuple[float, str, int]]:
    """Whole-share orders, exposure-reducing first. Same open/close/drift rule as the paper engine."""
    out = []
    for s in sorted(set(targets) | set(positions)):
        if s not in prices:
            continue
        px = prices[s]
        tgt_val = targets.get(s, 0.0) * equity
        cur_val = positions.get(s, 0.0) * px
        diff = tgt_val - cur_val
        opening_or_closing = (tgt_val == 0) != (cur_val == 0)
        if not opening_or_closing and (abs(diff) < MIN_TRADE_FRACTION * equity or abs(diff) < drift * abs(cur_val)):
            continue
        qty = int(diff / px)  # toward zero: never buys more than the target
        if tgt_val == 0 and cur_val != 0:
            qty = -int(round(positions[s]))  # closing sells everything
        if qty == 0:
            continue
        out.append((abs(cur_val + qty * px) - abs(cur_val), s, qty))
    return sorted(out)


def limit_price(qty: int, ref: float) -> float:
    if qty > 0:
        return math.floor(ref * (1 + LIMIT_BAND) * 100) / 100
    return math.ceil(ref * (1 - LIMIT_BAND) * 100) / 100


# ---- the daily cycle -----------------------------------------------------------

def run_cycle(mode: Mode, targets: dict[str, float] | None, limits: Limits, drift: float,
              blocked: str | None = None, ib=None, today: dt.date | None = None,
              state_path: Path = STATE, order_log: Path = ORDER_LOG,
              instruments: dict | None = None, log=print) -> dict:
    """targets: proxy -> weight, or None when no strategy is active (then nothing trades).
    blocked: a reason from the engine (stale signal data) that forbids new orders today."""
    today = today or _today()
    out: dict = {"mode": mode.mode, "reasons": mode.reasons, "orders": [], "rejects": [], "breaches": [],
                 "unresolved": {}}
    if mode.mode == "paper":
        return out
    own_ib = ib is None
    ib = ib or _connect(mode)
    if mode.mode != "live":
        ib = NoOrders(ib)
    try:
        acct = mode.env["IBKR_ACCOUNT"]
        if acct not in (ib.managedAccounts() or []):
            raise IBKRError("IBKR_ACCOUNT is not an account of this login")
        contracts, failed = resolve_contracts(ib, instruments or load_instruments())
        out["unresolved"] = failed
        by_conid = {c.conId: p for p, c in contracts.items()}

        st = _load_state(state_path)
        eq, ccy = _net_liquidation(ib, acct)
        positions, unmanaged = {}, []
        for pos in ib.positions(acct):
            if pos.position == 0:
                continue
            proxy = by_conid.get(pos.contract.conId)
            if proxy is None:
                unmanaged.append(f"{pos.contract.localSymbol or pos.contract.symbol} {pos.position:g}")
            else:
                positions[proxy] = positions.get(proxy, 0.0) + float(pos.position)

        # reconciliation: yesterday's positions plus what was actually sent must match today's
        expected = dict(st.get("positions", {}))
        for s, q in st.get("last_sent", {}).items():
            expected[s] = expected.get(s, 0.0) + q
        diffs = {s: round(positions.get(s, 0.0) - expected.get(s, 0.0), 6)
                 for s in set(positions) | set(expected) if abs(positions.get(s, 0.0) - expected.get(s, 0.0)) > 1e-9}
        out["reconciliation"] = diffs or "ok"
        if diffs:
            log(f"IBKR reconciliation: positions differ from expected {diffs} (unfilled limit, manual trade or corporate action)")

        # prices in the account's currency, local in the listing's
        prices, local, notes = {}, {}, {}
        for s in sorted((set(targets or {}) & set(contracts)) | set(positions)):
            p, note = reference_price(ib, contracts[s], today, limits.max_data_age_bars)
            notes[s] = note
            fx = fx_to_base(ib, contracts[s].currency, ccy) if p is not None else None
            if p is None or fx is None:
                out["rejects"].append({"symbol": s, "reason": note if p is None else
                                       f"no {contracts[s].currency}/{ccy} rate from IBKR"})
            else:
                local[s], prices[s] = p, p * fx
        unpriced = sorted(set(positions) - set(prices))

        hist = st["equity_history"]
        day_ret, dd, flow = 0.0, 0.0, 0.0
        if not unpriced:  # a held fund without a price leaves the index where it was; orders stop below
            day_ret, dd, flow = performance(st, today, eq, positions, prices)
        row = {"date": str(today), "equity": round(eq, 2), "flow": round(flow, 2)}
        if hist and hist[-1]["date"] == str(today):
            hist[-1] = row
        else:
            hist.append(row)
        if flow:
            log(f"IBKR cash flow {flow:+,.2f} {ccy}: not counted as profit or loss")
        start_at = mode.approval["start_at_eur"] if mode.mode == "live" else START_AT_EUR
        if eq >= start_at:
            st["started"] = True
        out.update(start_at_eur=start_at, started=st.get("started", False), flow=round(flow, 2))
        out.update(equity=round(eq, 2), currency=ccy, drawdown=round(dd, 4), day_return=round(day_ret, 4),
                   positions=positions, unmanaged=unmanaged)

        halted = bool(st.get("halted"))
        why_no_orders = []
        flatten = False
        if halted:
            why_no_orders.append(f"halted: {st['halted']}")
        if dd <= limits.max_drawdown:
            st["halted"] = st.get("halted") or f"max_drawdown {dd:.2%} on {today}"
            out["breaches"].append("max_drawdown")
            flatten = True
        elif day_ret <= limits.daily_loss_halt:
            out["breaches"].append("daily_loss_halt")
            why_no_orders.append(f"daily loss {day_ret:.2%}")
        if blocked:
            why_no_orders.append(blocked)
        if targets is None and not flatten:
            why_no_orders.append("no active strategy: positions are left as they are")
        if unpriced:
            why_no_orders.append(f"cannot price open positions {unpriced}")
        if mode.mode == "live" and not st.get("started") and not positions:
            why_no_orders.append(f"waiting for {start_at:,.0f} {ccy}: the account has {eq:,.2f}")
        if unmanaged:
            why_no_orders.append(f"positions the bot does not manage: {unmanaged}")
        if mode.mode == "live" and eq > mode.approval["max_capital_eur"] * CAPITAL_TOLERANCE:
            out["breaches"].append("capital_above_approval")
            why_no_orders.append(f"net liquidation {eq:,.0f} {ccy} above approved {mode.approval['max_capital_eur']:,.0f}")

        if flatten:
            # a drawdown breach overrides every other block except missing prices, unmanaged positions and the capital lock
            why_no_orders = [w for w in why_no_orders if w.startswith(("positions the bot", "net liquidation", "cannot price"))]
            targets, halted = {}, False
            log(f"IBKR BREACH max_drawdown {dd:.2%}: flattening; operator must clear 'halted' in {state_path.name}")
        tradable = {} if targets is None else {s: w for s, w in targets.items() if s in contracts}
        for s in (targets or {}):
            if s not in contracts:
                out["rejects"].append({"symbol": s, "reason": f"no IBKR contract ({failed.get(s, 'not in instruments.toml')})"})

        sent_now: dict[str, float] = {}
        rows, trades = [], []
        if why_no_orders:
            out["no_orders"] = why_no_orders
            log("IBKR no orders today: " + "; ".join(why_no_orders))
        else:
            from ib_async import LimitOrder

            if mode.mode == "live":  # yesterday's unfilled DAY orders are gone; drop any of ours still open
                for t in ib.openTrades():
                    if getattr(t.order, "orderRef", "") == ORDER_REF:
                        ib.cancelOrder(t.order)
            gross = sum(abs(q) * prices[s] for s, q in positions.items())
            for dgross, s, qty in plan_rebalance(tradable, positions, prices, eq, drift):
                if mode.mode == "live" and qty > 0 and contracts[s].currency != ccy:
                    why = f"needs {contracts[s].currency}; the bot does not exchange currency"
                    out["rejects"].append({"symbol": s, "reason": why})
                    log(f"IBKR REJECT {s} {qty:+d}: {why}")
                    continue
                try:
                    if dgross >= 0 or halted:  # the size limit must never stop an order that reduces risk
                        pre_trade(qty, prices[s], gross + dgross, eq, limits, halted)
                except Reject as r:
                    out["rejects"].append({"symbol": s, "reason": str(r)})
                    log(f"IBKR REJECT {s} {qty:+d}: {r}")
                    continue
                gross += dgross
                c = contracts[s]
                lmt = limit_price(qty, local[s])
                row = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "mode": mode.mode,
                       "proxy": s, "symbol": c.localSymbol or c.symbol, "exchange": c.exchange,
                       "currency": c.currency, "conId": c.conId, "action": "BUY" if qty > 0 else "SELL",
                       "qty": abs(qty), "limit": lmt, "ref_price": local[s], "ref": notes[s],
                       "target_weight": round(tradable.get(s, 0.0), 4), "sent": False}
                if mode.mode == "live":
                    order = LimitOrder(row["action"], abs(qty), lmt, tif="DAY", account=acct, orderRef=ORDER_REF)
                    trade = ib.placeOrder(c, order)
                    row["sent"], row["order_id"] = True, getattr(trade.order, "orderId", None)
                    sent_now[s] = float(qty)
                    trades.append((s, trade, row))
                    log(f"IBKR LIVE {row['action']} {abs(qty)} {row['symbol']} limit {lmt} {c.currency}")
                else:
                    log(f"IBKR SHADOW would {row['action']} {abs(qty)} {row['symbol']} limit {lmt} {c.currency}")
                rows.append(row)
                out["orders"].append(row)
        if trades:
            ib.sleep(5)  # let IBKR answer before disconnecting
            for s, trade, row in trades:
                row["status"] = trade.orderStatus.status
                if row["status"] in ("Cancelled", "ApiCancelled", "Inactive"):
                    row["sent"] = False
                    sent_now.pop(s, None)
                    why = trade.log[-1].message if trade.log else ""
                    out["rejects"].append({"symbol": s, "reason": f"IBKR {row['status']}: {why}"})
                    log(f"IBKR refused {row['action']} {row['qty']} {row['symbol']}: {row['status']} {why}")
        _append_orders(order_log, rows)
        st["positions"], st["last_sent"] = positions, sent_now
        st["updated"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(st, indent=1))
        out["halted"] = st.get("halted")
        return out
    finally:
        if own_ib:
            ib.disconnect()


def kill(mode: Mode, ib=None, log=print) -> str:
    """KILL: in live, cancel every open order at IBKR (reqGlobalCancel). Shadow and paper send nothing."""
    if mode.mode != "live":
        return f"{mode.mode}: nothing to cancel at IBKR"
    own_ib = ib is None
    ib = ib or _connect(mode)
    try:
        ib.reqGlobalCancel()
        ib.sleep(3)
        log("IBKR KILL: global cancel sent")
        return "global cancel sent"
    finally:
        if own_ib:
            ib.disconnect()


def check(mode: Mode, log=print) -> dict:
    """Read-only setup check for the operator: connects, resolves contracts, reads the account."""
    if mode.mode == "paper":
        return {"mode": "paper", "reasons": mode.reasons}
    ro = Mode("shadow", mode.reasons, mode.env)
    ib = NoOrders(_connect(ro))
    try:
        acct = mode.env["IBKR_ACCOUNT"]
        contracts, failed = resolve_contracts(ib, load_instruments())
        eq, ccy = _net_liquidation(ib, acct)
        return {"mode": mode.mode, "reasons": mode.reasons, "account_ok": acct in ib.managedAccounts(),
                "net_liquidation": eq, "currency": ccy,
                "contracts": {p: f"{c.localSymbol or c.symbol} {c.exchange} {c.currency} conId {c.conId}"
                              for p, c in contracts.items()},
                "unresolved": failed,
                "positions": [f"{p.contract.localSymbol or p.contract.symbol} {p.position:g}" for p in ib.positions(acct)]}
    finally:
        ib.disconnect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="read-only connection test")
    ap.add_argument("--kill", action="store_true", help="cancel every open IBKR order (live mode only)")
    a = ap.parse_args()
    with open(ROOT / "config" / "engine.toml", "rb") as f:
        m = resolve_mode(tomllib.load(f))
    if a.kill:
        print(kill(m))
    else:
        print(json.dumps(check(m), indent=1, default=str))
