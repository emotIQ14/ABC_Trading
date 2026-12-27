import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from desk import ledger, snapshot
from engine.risk import load_limits
from research import intraday_rules as ir

CFG = snapshot.desk_config()
CALL = {"symbol": "BTC-USD", "decision": "EJECUTAR", "side": "largo", "stop_pct": 0.10, "target_pct": 0.20,
        "horizon_days": 3, "prob": 0.45, "thesis": "t", "what_kills_it": "k"}


def bars(rows, start="2026-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq="D", name="date")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float).assign(volume=1000.0)


def walk(n=400, seed=1, start="2025-01-01"):
    r = np.random.default_rng(seed).normal(0, 0.02, n)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100, c[:-1]]
    b = bars(np.c_[o, np.maximum(o, c) * 1.005, np.minimum(o, c) * 0.995, c], start)
    b["volume"] = np.random.default_rng(seed + 1).lognormal(10, 0.2, n)
    return b


# ---- ledger: outcomes ------------------------------------------------------------------

def settled(rows, **kw):
    c = {**CALL, "ts": "2026-01-01T10:00:00+00:00", "cost": 0.002, **kw}
    return ledger.settle(c, bars(rows))


FLAT = [100, 101, 99, 100]


def test_entry_is_the_open_after_the_day_of_the_call():
    r = settled([[50, 200, 10, 60], [100, 121, 99, 118], FLAT, FLAT])
    assert r["entry"] == 100 and r["exit_reason"] == "objetivo" and r["ret"] == pytest.approx(0.198)


def test_stop_wins_when_both_levels_trade_in_one_day_and_gaps_fill_at_the_open():
    assert settled([FLAT, [100, 125, 85, 100]])["exit_reason"] == "stop"
    r = settled([FLAT, FLAT, [70, 72, 69, 71]])
    assert r["exit"] == 70 and r["ret"] == pytest.approx(-0.302)


def test_short_call_mirrors_the_long_one():
    assert settled([FLAT, [100, 101, 79, 80]], side="corto")["ret"] == pytest.approx(0.198)
    assert settled([FLAT, [100, 111, 99, 105]], side="corto")["ret"] == pytest.approx(-0.102)


def test_call_stays_open_until_its_horizon():
    assert settled([FLAT]) is None
    assert settled([FLAT, FLAT, FLAT]) is None
    r = settled([FLAT, FLAT, FLAT, [100, 105, 99, 104]])
    assert r["exit_reason"] == "plazo" and r["win"] and r["exit"] == 104


# ---- ledger: vetoes ----------------------------------------------------------------------

def veto(c=None, open_calls=(), today=dt.date(2026, 2, 5), halted=False, b=None):
    b = walk(400, start="2025-01-01") if b is None else b
    return ledger.vetoes({**CALL, **(c or {})}, b, list(open_calls), load_limits(), CFG, today, False, halted)


def test_clean_call_is_sized_by_its_stop():
    v, size = veto()
    assert v == [] and size == pytest.approx(0.01 / 0.102, abs=1e-4)


@pytest.mark.parametrize("change,word", [({"prob": 0.33}, "necesario"), ({"stop_pct": 0.005, "prob": 0.9}, "ruido")])
def test_bad_numbers_are_vetoed(change, word):
    assert any(word in x for x in veto(change)[0])


def test_state_vetoes():
    assert any("KILL" in x for x in veto(halted=True)[0])
    assert any("retraso" in x for x in veto(today=dt.date(2026, 3, 1))[0])
    o = {"symbol": "BTC-USD", "size": 0.1}
    assert any("abierta en" in x for x in veto(open_calls=[o])[0])
    assert any("operaciones abiertas" in x for x in veto(open_calls=[{**o, "symbol": s} for s in "ABC"])[0])


def test_size_never_exceeds_the_order_limit_or_the_free_exposure():
    assert veto({"stop_pct": 0.021, "prob": 0.9})[1] == load_limits().max_order_fraction
    assert veto({"stop_pct": 0.021, "prob": 0.9}, [{"symbol": "X", "size": 0.9}])[1] == pytest.approx(0.1)


@pytest.fixture
def home(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    today = dt.datetime.now(dt.timezone.utc).date()
    for s, seed in (("BTC-USD", 1), ("SPY", 2), ("IEF", 3), ("GLD", 4), ("DBC", 5)):
        walk(700, seed, str(today - dt.timedelta(days=700))).to_csv(raw / f"{s}.csv")
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(snapshot, "ROOT", tmp_path)
    monkeypatch.setattr(ledger, "CALLS", tmp_path / "journal" / "desk" / "calls.jsonl")
    monkeypatch.setattr(ledger.data, "RAW", raw)
    monkeypatch.setattr(ledger, "desk_config", lambda: CFG)
    monkeypatch.setattr(snapshot, "desk_config", lambda: CFG)
    return tmp_path


def test_add_turns_a_vetoed_execute_into_a_reject_and_keeps_both(home):
    a, b = ledger.add(CALL), ledger.add({**CALL, "prob": 0.2})
    assert (a["decision"], a["size"] > 0) == ("EJECUTAR", True)
    assert (b["proposed"], b["decision"], b["size"]) == ("EJECUTAR", "RECHAZAR", 0.0) and b["vetoes"]
    assert [c["id"] for c in ledger.load_calls()] == [a["id"], b["id"]] and a["id"] != b["id"]


def test_invalid_calls_are_not_recorded(home):
    for bad in ({"prob": 1.2}, {"symbol": "ADA-USD"}, {"side": "long"}, {"horizon_days": 500}, {"thesis": ""}):
        with pytest.raises(SystemExit):
            ledger.add({**CALL, **bad})
    assert ledger.load_calls() == []


def test_score_settles_refused_calls_too_and_asks_for_patience(home):
    past = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=30)
    b = ledger.data.load_bars(["BTC-USD"])["BTC-USD"]
    b[b.index < pd.Timestamp(past.date())].to_csv(ledger.data.RAW / "BTC-USD.csv")
    ledger.add(CALL, past)
    ledger.add({**CALL, "decision": "RECHAZAR"}, past)
    b.to_csv(ledger.data.RAW / "BTC-USD.csv")
    s = ledger.score()
    assert s["EJECUTAR"]["cerradas"] == s["RECHAZAR"]["cerradas"] == 1 and s["abiertas"] == []
    assert s["veredicto"].startswith("Demasiado pronto")
    assert ledger.score()["resultado_total"] == s["resultado_total"]


# ---- snapshot ------------------------------------------------------------------------------

def test_unusual_day_is_flagged_and_normal_days_are_not():
    b = walk()
    assert snapshot.facts(b, 365, 4.5)["rarezas_5d"] == []
    b.iloc[-1, b.columns.get_loc("close")] *= 1.3
    assert [o["que"] for o in snapshot.facts(b, 365, 4.5)["rarezas_5d"]] == ["precio"]


def test_mixes_are_long_only_and_prefer_the_calm_asset():
    cov = np.diag([0.01, 0.04, 0.09])
    for f in snapshot.MIXES.values():
        w = f(cov)
        assert w.sum() == pytest.approx(1) and (w >= 0).all()
    w = snapshot.min_variance(cov)
    assert w == pytest.approx((1 / np.diag(cov)) / (1 / np.diag(cov)).sum(), abs=1e-3)


def test_a_mix_is_judged_only_after_it_was_chosen():
    c = pd.DataFrame({s: walk(600, i)["close"] for i, s in enumerate("ABC")})
    p = snapshot.portfolio(c, 252, window=252)
    assert set(p["repartos"]) == set(snapshot.MIXES)
    assert pd.Timestamp(p["desde"]) == c.index[253]  # one bar lost to returns, then 252 to choose the first mix
    assert snapshot.portfolio(c.iloc[:300], 252) is None


def test_snapshot_writes_both_files(home):
    snap = snapshot.build()
    d = snapshot.write(snap)
    assert json.loads((d / "datos.json").read_text())["cartera"] and "BTC-USD" in (d / "datos.md").read_text()
    assert "ETH-USD" in snap["sin_datos"]


# ---- study of the post's rules ---------------------------------------------------------------

def minute_bars(n=80, price=100.0):
    ts = np.arange(n) * ir.MINUTE
    return pd.DataFrame({"open": price, "high": price * 1.001, "low": price * 0.999, "close": price, "volume": 10.0}, index=ts)


def test_rules_need_breakout_volume_and_btc():
    c, btc = minute_bars(), minute_bars()
    c.loc[50 * ir.MINUTE, ["high", "close", "volume"]] = [100.6, 100.5, 26.0]
    assert np.flatnonzero(ir.signals(c, btc["close"])).tolist() == [50]
    quiet = c.copy()
    quiet.loc[50 * ir.MINUTE, "volume"] = 24.0
    assert not ir.signals(quiet, btc["close"]).any()
    btc.loc[50 * ir.MINUTE, "close"] = 99.9
    assert not ir.signals(c, btc["close"]).any()


def test_rule_exits():
    o, h, l = np.full(5, 100.0), np.array([100, 100, 103, 100, 100.0]), np.array([100, 100, 100, 98, 100.0])
    assert ir.exit_trade(o, h, l, 0, 1, 0.015, 0.025) == (2, 0.025)
    assert ir.exit_trade(o, h, l, 0, -1, 0.015, 0.025) == (2, -0.015)
    assert ir.exit_trade(o, h, l, 3, 1, 0.015, 0.025) == (3, -0.015)
    assert ir.exit_trade(o, h, l, 4, 1, 0.015, 0.025) is None
    both = np.array([98.0])
    assert ir.exit_trade(np.array([100.0]), np.array([103.0]), both, 0, 1, 0.015, 0.025) == (0, -0.015)


def test_break_even_shares():
    t = pd.DataFrame({"gross": [0.025, -0.015]})
    s = ir.summary(t)
    assert s["win_rate_needed"] == 0.4 and s["win_rate_needed_compounding"] == pytest.approx(0.496, abs=1e-3)
