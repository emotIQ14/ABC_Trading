"""IBKR connector tests against a fake IB session: nothing here touches the network."""
import datetime as dt
import json
from types import SimpleNamespace

import pytest
from ib_async import Contract

from engine import ibkr_broker as ib_mod
from engine.risk import Limits

ENV = {"IBKR_HOST": "127.0.0.1", "IBKR_PORT": "4002", "IBKR_CLIENT_ID": "7", "IBKR_ACCOUNT": "DU123"}
TODAY = dt.date(2027, 2, 3)  # a Wednesday
LIM = Limits(max_strategy_weight=0.3, max_gross_exposure=1.0, daily_loss_halt=-0.02, max_drawdown=-0.15,
             max_data_age_bars=2, kill_switch_file="KILL", max_order_fraction=0.35)
INSTR = {
    "SPY": {"isin": "IE00B4L5Y983", "listings": [["IBIS", "EUR"], ["AEB", "EUR"]]},
    "IEF": {"isin": "IE00B3VWN518", "listings": [["IBIS", "EUR"]]},
}


def _approval(tmp_path, **kw):
    vals = {"approved_on": "2027-01-31", "account": '"DU123"', "max_capital_eur": "3000",
            "start_at_eur": "400", **kw}
    p = tmp_path / "LIVE_APPROVED"
    p.write_text("".join(f"{k} = {v}\n" for k, v in vals.items()))
    return p


class FakeIB:
    status = "Submitted"

    def sleep(self, s):
        pass

    def __init__(self, equity=3000.0, positions=(), listings=None, prices=None, open_trades=()):
        self.equity, self.pos = equity, list(positions)
        self.listings = listings or {("IE00B4L5Y983", "IBIS"): 1, ("IE00B3VWN518", "IBIS"): 1}
        self.prices = {0: 1.25, **(prices or {101: 100.0, 202: 50.0})}  # conId 0 = EURUSD
        self.placed, self.cancelled, self.global_cancel, self.trades = [], [], 0, list(open_trades)

    def managedAccounts(self):
        return ["DU123"]

    def reqContractDetails(self, q):
        n = self.listings.get((q.secId, q.exchange), 0)
        con = 101 if q.secId == "IE00B4L5Y983" else 202
        sym = "EUNL" if con == 101 else "SXRM"
        return [SimpleNamespace(contract=Contract(conId=con + i, symbol=sym, localSymbol=sym, exchange=q.exchange,
                                                  currency=q.currency, secType="STK")) for i in range(n)]

    def accountSummary(self, acct):
        return [SimpleNamespace(tag="NetLiquidation", value=str(self.equity), currency="EUR")]

    def positions(self, acct):
        return self.pos

    def reqHistoricalData(self, c, **kw):
        return [SimpleNamespace(date=dt.date(2027, 2, 2), close=self.prices[c.conId])]

    def openTrades(self):
        return self.trades

    def cancelOrder(self, o):
        self.cancelled.append(o)

    def placeOrder(self, c, o):
        o.orderId = len(self.placed) + 1
        self.placed.append((c, o))
        return SimpleNamespace(order=o, orderStatus=SimpleNamespace(status=self.status), log=[])

    def reqGlobalCancel(self):
        self.global_cancel += 1

    def disconnect(self):
        pass


def _pos(con, qty, sym="EUNL"):
    return SimpleNamespace(contract=Contract(conId=con, symbol=sym, localSymbol=sym), position=qty)


def _run(tmp_path, mode, fake, targets=None, **kw):
    return ib_mod.run_cycle(mode, {"SPY": 0.3, "IEF": 0.2} if targets is None else targets, LIM, 0.5,
                            ib=fake, today=TODAY, state_path=tmp_path / "ibkr.json",
                            order_log=tmp_path / "orders.jsonl", instruments=INSTR, log=lambda m: None, **kw)


# ---- the three locks ---------------------------------------------------------

def test_default_is_paper():
    assert ib_mod.resolve_mode({}, ENV).mode == "paper"


def test_shadow_needs_the_environment():
    assert ib_mod.resolve_mode({"broker": "shadow"}, ENV).mode == "shadow"
    assert ib_mod.resolve_mode({"broker": "shadow"}, {**ENV, "IBKR_ACCOUNT": ""}).mode == "paper"


def test_live_without_every_lock_runs_as_shadow(tmp_path):
    cfg = {"broker": "live"}
    assert ib_mod.resolve_mode(cfg, ENV, TODAY, tmp_path / "missing").mode == "shadow"
    assert ib_mod.resolve_mode(cfg, ENV, TODAY, _approval(tmp_path, account='"U999"')).mode == "shadow"
    assert ib_mod.resolve_mode(cfg, ENV, TODAY, _approval(tmp_path, approved_on="2027-03-01")).mode == "shadow"
    assert ib_mod.resolve_mode(cfg, ENV, TODAY, _approval(tmp_path, max_capital_eur="0")).mode == "shadow"
    m = ib_mod.resolve_mode(cfg, ENV, TODAY, _approval(tmp_path))
    assert m.mode == "live" and m.approval["max_capital_eur"] == 3000


# ---- contracts -------------------------------------------------------------------

def test_contract_resolution_refuses_ambiguity_and_falls_back():
    fake = FakeIB(listings={("IE00B4L5Y983", "IBIS"): 0, ("IE00B4L5Y983", "AEB"): 1, ("IE00B3VWN518", "IBIS"): 2})
    found, failed = ib_mod.resolve_contracts(fake, INSTR)
    assert found["SPY"].exchange == "AEB"
    assert "IEF" in failed and "ambiguous" in failed["IEF"]


# ---- orders ------------------------------------------------------------------------

def test_shadow_computes_orders_and_sends_nothing(tmp_path):
    fake = FakeIB()
    out = _run(tmp_path, ib_mod.Mode("shadow", [], ENV), fake)
    assert fake.placed == [] and fake.cancelled == []
    rows = [json.loads(x) for x in (tmp_path / "orders.jsonl").read_text().splitlines()]
    assert {r["symbol"]: r["qty"] for r in rows} == {"EUNL": 9, "SXRM": 12}  # 900/100, 600/50 whole shares
    for r in rows:
        assert r["sent"] is False and r["action"] == "BUY"
        assert r["ref_price"] <= r["limit"] <= r["ref_price"] * 1.005
    assert out["equity"] == 3000.0


def test_live_sends_limit_orders_and_cancels_its_old_ones(tmp_path):
    mode = ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400})
    old = SimpleNamespace(order=SimpleNamespace(orderRef="abcfund"))
    other = SimpleNamespace(order=SimpleNamespace(orderRef="manual"))
    fake = FakeIB(open_trades=[old, other])
    _run(tmp_path, mode, fake)
    assert fake.cancelled == [old.order]
    assert len(fake.placed) == 2
    for c, o in fake.placed:
        assert o.orderType == "LMT" and o.tif == "DAY" and o.account == "DU123" and o.orderRef == "abcfund"
        assert o.totalQuantity == int(o.totalQuantity)
    st = json.loads((tmp_path / "ibkr.json").read_text())
    assert st["last_sent"] == {"SPY": 9.0, "IEF": 12.0}


def test_live_stops_above_the_approved_capital(tmp_path):
    fake = FakeIB(equity=5000.0)
    out = _run(tmp_path, ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400}), fake)
    assert fake.placed == [] and "capital_above_approval" in out["breaches"]


def test_no_strategy_means_no_orders_not_a_liquidation(tmp_path):
    fake = FakeIB(positions=[_pos(101, 9)])
    out = ib_mod.run_cycle(ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400}), None, LIM, 0.5, ib=fake,
                           today=TODAY, state_path=tmp_path / "s.json", order_log=tmp_path / "o.jsonl",
                           instruments=INSTR, log=lambda m: None)
    assert fake.placed == [] and out["no_orders"]


def test_unmanaged_positions_block_live_orders(tmp_path):
    fake = FakeIB(positions=[_pos(999, 5, "AAPL")])
    out = _run(tmp_path, ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400}), fake)
    assert fake.placed == [] and out["unmanaged"] == ["AAPL 5"]


def test_closing_sells_the_whole_position(tmp_path):
    fake = FakeIB(positions=[_pos(101, 9)])
    _run(tmp_path, ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400}), fake, targets={"SPY": 0.0, "IEF": 0.2})
    sells = [o for c, o in fake.placed if o.action == "SELL"]
    assert len(sells) == 1 and sells[0].totalQuantity == 9


def test_reconciliation_flags_a_missing_fill(tmp_path):
    mode = ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400})
    _run(tmp_path, mode, FakeIB())  # sends 9 EUNL + 12 SXRM
    out = _run(tmp_path, mode, FakeIB(positions=[_pos(101, 9)]))  # SXRM never filled
    assert out["reconciliation"] == {"IEF": -12.0}


def test_drawdown_breach_flattens_even_when_halted(tmp_path):
    (tmp_path / "ibkr.json").write_text(json.dumps({
        "equity_history": [], "halted": "max_drawdown earlier", "positions": {"SPY": 9.0}, "last_sent": {},
        "started": True, "index_peak": 1.2,
        "snapshot": {"date": "2027-02-02", "equity": 2900, "positions": {"SPY": 9.0}, "prices": {"SPY": 100.0},
                     "index": 1.0}}))
    fake = FakeIB(equity=2900.0, positions=[_pos(101, 9)])
    out = _run(tmp_path, ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400}), fake)
    assert "max_drawdown" in out["breaches"]
    assert [(o.action, o.totalQuantity) for c, o in fake.placed] == [("SELL", 9)]


def test_kill_cancels_everything_only_in_live():
    fake = FakeIB()
    ib_mod.kill(ib_mod.Mode("shadow", [], ENV), ib=fake, log=lambda m: None)
    assert fake.global_cancel == 0
    ib_mod.kill(ib_mod.Mode("live", [], ENV, {"max_capital_eur": 1, "start_at_eur": 400}), ib=fake, log=lambda m: None)
    assert fake.global_cancel == 1


def test_stale_ibkr_price_blocks_that_symbol(tmp_path):
    fake = FakeIB()
    fake.reqHistoricalData = lambda c, **kw: [SimpleNamespace(date=dt.date(2027, 1, 25), close=100.0)]
    out = _run(tmp_path, ib_mod.Mode("shadow", [], ENV), fake)
    assert out["orders"] == [] and all("bars old" in r["reason"] for r in out["rejects"])


USD_IEF = {**INSTR, "IEF": {"isin": "IE00B3VWN518", "listings": [["IBIS", "USD"]]}}


def test_dollar_listing_is_sized_in_euros(tmp_path):
    fake = FakeIB()
    out = ib_mod.run_cycle(ib_mod.Mode("shadow", [], ENV), {"IEF": 0.2}, LIM, 0.5, ib=fake, today=TODAY,
                           state_path=tmp_path / "s.json", order_log=tmp_path / "o.jsonl",
                           instruments=USD_IEF, log=lambda m: None)
    assert out["orders"][0]["qty"] == 15  # 600 EUR at 50 USD = 40 EUR
    assert out["orders"][0]["ref_price"] == 50.0  # the limit stays in the listing's currency


def test_live_never_buys_in_a_foreign_currency(tmp_path):
    fake = FakeIB()
    out = ib_mod.run_cycle(ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400}), {"IEF": 0.2}, LIM, 0.5,
                           ib=fake, today=TODAY, state_path=tmp_path / "s.json", order_log=tmp_path / "o.jsonl",
                           instruments=USD_IEF, log=lambda m: None)
    assert fake.placed == [] and "does not exchange currency" in out["rejects"][0]["reason"]


def test_session_outside_live_refuses_every_order_call():
    ib = ib_mod.NoOrders(FakeIB())
    for name in ("placeOrder", "cancelOrder", "reqGlobalCancel"):
        with pytest.raises(ib_mod.IBKRError):
            getattr(ib, name)
    assert ib.managedAccounts() == ["DU123"]


def test_live_waits_for_the_starting_capital(tmp_path):
    mode = ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400})
    fake = FakeIB(equity=399.0)
    out = _run(tmp_path, mode, fake)
    assert fake.placed == [] and "waiting for 400" in out["no_orders"][0] and not out["started"]
    fake = FakeIB(equity=401.0, prices={101: 10.0, 202: 5.0})
    assert _run(tmp_path, mode, fake)["started"] and fake.placed


def test_deposits_and_withdrawals_are_not_returns():
    st = {}
    d = [dt.date(2027, 2, i) for i in (1, 2, 3, 4)]
    ib_mod.performance(st, d[0], 150.0, {}, {})
    assert ib_mod.performance(st, d[1], 400.0, {"SPY": 2.0}, {"SPY": 100.0}) == (0.0, 0.0, 250.0)
    ret, dd, flow = ib_mod.performance(st, d[2], 360.0, {"SPY": 2.0}, {"SPY": 80.0})  # a real 10% loss
    assert (ret, dd, flow) == (pytest.approx(-0.1), pytest.approx(-0.1), 0.0)
    again = ib_mod.performance(st, d[2], 360.0, {"SPY": 2.0}, {"SPY": 80.0})  # second run the same day
    assert again == (ret, dd, flow)
    ret, dd, flow = ib_mod.performance(st, d[3], 260.0, {"SPY": 2.0}, {"SPY": 80.0})  # takes out 100
    assert (ret, dd, flow) == (0.0, pytest.approx(-0.1), -100.0)


def test_daily_loss_halt_uses_the_real_loss(tmp_path):
    mode = ib_mod.Mode("live", [], ENV, {"max_capital_eur": 9000, "start_at_eur": 400})
    (tmp_path / "ibkr.json").write_text(json.dumps({
        "equity_history": [], "halted": None, "positions": {"SPY": 9.0}, "last_sent": {}, "started": True,
        "snapshot": {"date": "2027-02-02", "equity": 3000, "positions": {"SPY": 9.0}, "prices": {"SPY": 110.0},
                     "index": 1.0}}))
    fake = FakeIB(equity=3910.0, positions=[_pos(101, 9)])  # lost 90, deposited 1000
    out = _run(tmp_path, mode, fake)
    assert out["flow"] == 1000.0 and "daily_loss_halt" in out["breaches"] and fake.placed == []


def test_order_refused_by_ibkr_is_not_counted_as_sent(tmp_path):
    fake = FakeIB()
    fake.status = "Inactive"
    out = _run(tmp_path, ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400}), fake)
    assert len(out["rejects"]) == 2 and all(not r["sent"] for r in out["orders"])
    assert json.loads((tmp_path / "ibkr.json").read_text())["last_sent"] == {}


def test_size_limit_never_blocks_a_sale(tmp_path):
    fake = FakeIB(equity=1000.0, positions=[_pos(101, 9)])  # 90% of the account in one fund
    _run(tmp_path, ib_mod.Mode("live", [], ENV, {"max_capital_eur": 3000, "start_at_eur": 400}), fake,
         targets={"SPY": 0.0})
    assert [(o.action, o.totalQuantity) for c, o in fake.placed] == [("SELL", 9)]
