import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import risk
from engine.paper_broker import PaperBroker
from research import data
from research.backtest import backtest, backtest_portfolio, deflated_sharpe, round_trips
from research.gates import lookahead_ok
from research.strategies import Hypothesis, tsmom

ROOT = Path(__file__).resolve().parents[1]


def _bars(opens):
    idx = pd.date_range("2020-01-01", periods=len(opens), freq="D")
    return pd.DataFrame({"open": opens, "close": opens}, index=idx)


# ---- backtester: next-bar fill and cost model --------------------------------

def test_signal_at_close_is_filled_next_open():
    bars = _bars([100.0, 100.0, 110.0, 121.0])
    sig = pd.Series([1.0, 0.0, 0.0, 0.0], index=bars.index)  # long decided at close of bar 0
    r = backtest(bars, sig, fee_bps=0, slip_bps=0)
    # held from open of bar 1 to open of bar 2: +10%, nothing from bar 0's own move
    assert r.iloc[0] == 0.0 and r.iloc[1] == pytest.approx(0.10) and r.iloc[2] == 0.0


def test_costs_charged_on_every_position_change():
    bars = _bars([100.0] * 5)
    sig = pd.Series([1.0, -1.0, 0.0, 0.0, 0.0], index=bars.index)
    r = backtest(bars, sig, fee_bps=5, slip_bps=5)
    # turnover 1 (enter), 2 (flip), 1 (exit) at 10 bp each
    assert list(np.round(r.iloc[:4] * 1e4, 6)) == [0.0, -10.0, -20.0, -10.0]


def test_portfolio_backtest_matches_single_asset():
    rng = np.random.default_rng(0)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    bars = _bars(p)
    sig = pd.Series(np.sign(rng.normal(size=300)), index=bars.index)
    single = backtest(bars, sig, 5, 5)
    port = backtest_portfolio(bars[["open"]].rename(columns={"open": "X"}), sig.to_frame("X"), 5, 5)
    common = port.index
    assert np.allclose(single.loc[common].to_numpy(), port.to_numpy())


def test_deflated_sharpe_penalises_more_trials():
    rng = np.random.default_rng(1)
    d = pd.Series(rng.normal(0.0008, 0.01, 2500))
    assert deflated_sharpe(d, 1, 0.0) > deflated_sharpe(d, 100, 0.02**2) > deflated_sharpe(d, 1000, 0.02**2)


def test_round_trips():
    w = pd.DataFrame({"A": [0, 1, 1, 0, -1, 0]})
    assert round_trips(w) == 2


# ---- gates ------------------------------------------------------------------

def test_lookahead_gate_catches_a_cheat():
    rng = np.random.default_rng(2)
    closes = pd.DataFrame({"A": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 800))),
                           "B": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 800)))},
                          index=pd.date_range("2015-01-01", periods=800))
    honest = Hypothesis("tsmom", "etf", {"lookback": 63, "long_only": False})
    assert lookahead_ok(honest, closes)

    class Cheat(Hypothesis):
        def weights(self, c):  # uses tomorrow's close
            return np.sign(c.shift(-1) / c - 1).fillna(0.0)

    assert not lookahead_ok(Cheat("x", "etf", {}), closes)


def test_tsmom_weights_bounded():
    rng = np.random.default_rng(3)
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (600, 5)), axis=0)),
                          index=pd.date_range("2015-01-01", periods=600))
    w = tsmom(closes, 126, False)
    assert (w.abs().sum(axis=1) <= 1 + 1e-12).all()


# ---- sizing and limits ---------------------------------------------------------

def test_worked_example_of_eq_12():
    # paper Section V-A: sigma = 24%, mu = 6% -> sigma*/sigma = 0.5, f*/4 = 0.26 -> w = 0.26
    assert risk.strategy_weight(0.24, 0.06, 0.24, 0.30) == pytest.approx(0.06 / 0.0576 / 4)


def test_pre_trade_property_no_limit_ever_crossed():
    lim = risk.load_limits()
    rng = np.random.default_rng(4)
    for _ in range(100_000):
        qty, price = rng.normal(0, 50), rng.uniform(1, 500)
        equity, gross = rng.uniform(1_000, 20_000), rng.uniform(0, 25_000)
        halted = rng.random() < 0.1
        try:
            risk.pre_trade(qty, price, gross, equity, lim, halted)
        except risk.Reject:
            continue
        assert not halted
        assert abs(qty) * price <= lim.max_order_fraction * equity
        assert gross <= lim.max_gross_exposure * equity + 1e-9


def test_limits_file_is_read_only_on_disk():
    p = ROOT / "risk" / "limits.toml"
    assert not (p.stat().st_mode & 0o222)


def test_guard_hook_blocks_risk_and_env():
    hook = ROOT / ".claude" / "hooks" / "guard.sh"
    for path, code in [("/x/fund/risk/limits.toml", 2), ("/x/.env", 2), ("/x/fund/LIVE_APPROVED", 2),
                       ("/x/fund/research/a.py", 0)]:
        r = subprocess.run([str(hook)], input=json.dumps({"tool_input": {"file_path": path}}),
                           text=True, capture_output=True)
        assert r.returncode == code, path


# ---- paper broker ----------------------------------------------------------------

def test_paper_broker_fills_at_next_open(tmp_path):
    b = PaperBroker(1000.0, tmp_path / "acct.json")
    bars = {"X": pd.DataFrame({"open": [10.0, 11.0], "close": [10.5, 11.5]},
                              index=pd.to_datetime(["2026-01-01", "2026-01-02"]))}
    b.submit("X", 10, "2026-01-01", cost_bps=10, reason="t")
    fills = b.fill_pending(bars)
    assert fills[0]["price"] == pytest.approx(11.0 * 1.001)
    assert b.s["cash"] == pytest.approx(1000 - 110 * 1.001)
    assert b.equity({"X": 11.5}) == pytest.approx(1000 - 110.11 + 115)


def test_pending_order_waits_for_a_new_bar(tmp_path):
    b = PaperBroker(1000.0, tmp_path / "acct.json")
    bars = {"X": pd.DataFrame({"open": [10.0], "close": [10.5]}, index=pd.to_datetime(["2026-01-01"]))}
    b.submit("X", 1, "2026-01-01", 0, "t")
    assert b.fill_pending(bars) == [] and len(b.s["pending"]) == 1


# ---- data validation ------------------------------------------------------------

def test_validation_flags_reverted_spike_but_not_a_crash():
    rng = np.random.default_rng(5)
    p = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    df = pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": 1.0}, index=idx)
    crash = df.copy()
    crash.iloc[200:, :4] *= 0.8  # a real -20% crash that stays
    assert data.validate(crash, "crypto") == []
    spike = df.copy()
    spike.iloc[200, :4] *= 1.5  # a bad print that reverts
    assert any("spike" in x for x in data.validate(spike, "crypto"))
    neg = df.copy()
    neg.iloc[10, 4] = -5
    assert "negative volume" in data.validate(neg, "crypto")


def test_engine_config_names_an_existing_hypothesis():
    import tomllib

    from research.strategies import candidate_hypotheses

    cfg = tomllib.loads((ROOT / "config" / "engine.toml").read_text())
    names = {h.name for h in candidate_hypotheses()}
    assert cfg.get("incubation_strategy") in names
