"""The one shared backtester and the deflated Sharpe gate (paper Listing 5).

`backtest` and `deflated_sharpe` are the listing's code (with a guard for
n_trials <= 1). `backtest_portfolio` applies exactly the same rule column by
column: a weight decided at the close of bar t is held from the open of t+1,
every change in position pays fees + slippage, and returns run open to open.
No strategy may bring its own backtester.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772


def backtest(bars: pd.DataFrame, signal: pd.Series, fee_bps: float = 5, slip_bps: float = 5) -> pd.Series:
    # signal: +1 long, 0 flat, -1 short, set at close
    pos = signal.shift(1).fillna(0)  # act next open
    r = bars["open"].shift(-1) / bars["open"] - 1
    turnover = pos.diff().abs().fillna(pos.abs())
    cost = turnover * (fee_bps + slip_bps) / 1e4
    return (pos * r - cost).dropna()


def backtest_portfolio(opens: pd.DataFrame, weights: pd.DataFrame, fee_bps: float, slip_bps: float) -> pd.Series:
    """Same rule as `backtest`, for a dates x assets weight matrix. Daily portfolio returns."""
    weights = weights.reindex(opens.index).fillna(0.0)
    pos = weights.shift(1).fillna(0.0)
    r = opens.shift(-1) / opens - 1
    turnover = pos.diff().abs().fillna(pos.abs())
    cost = turnover * (fee_bps + slip_bps) / 1e4
    daily = (pos * r.fillna(0.0) - cost).sum(axis=1)
    # drop the last bar (no next open yet) and the warm-up before any position
    daily = daily.iloc[:-1]
    first = pos.abs().sum(axis=1).to_numpy().nonzero()[0]
    return daily.iloc[first[0]:] if len(first) else daily.iloc[0:0]


def deflated_sharpe(daily: pd.Series, n_trials: int, sr_var: float) -> float:
    sr, g = daily.mean() / daily.std(), EULER_GAMMA
    if n_trials > 1:
        sr0 = np.sqrt(sr_var) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    else:
        sr0 = 0.0
    g3, g4 = skew(daily), kurtosis(daily, fisher=False)
    z = (sr - sr0) * np.sqrt(len(daily) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(norm.cdf(z))  # gate: >= 0.95


def sharpe(daily: pd.Series, periods: int = 252) -> float:
    s = daily.std()
    return float(np.sqrt(periods) * daily.mean() / s) if s and len(daily) > 1 else 0.0


def t_stat(daily: pd.Series, periods: int = 252) -> float:
    years = len(daily) / periods
    return sharpe(daily, periods) * np.sqrt(years)


def max_drawdown(daily: pd.Series) -> float:
    eq = (1 + daily).cumprod()
    return float((eq / eq.cummax() - 1).min()) if len(eq) else 0.0


def round_trips(weights: pd.DataFrame) -> int:
    """Count round-trip trades: each change of position sign (incl. to/from flat) is half a trip."""
    sgn = np.sign(weights.fillna(0.0))
    changes = (sgn.diff().fillna(sgn) != 0).sum().sum()
    return int(changes // 2)
