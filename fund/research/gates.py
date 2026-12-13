"""The seven gates of Table IV. Approve only if every gate passes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import backtest_portfolio, deflated_sharpe, round_trips, sharpe, t_stat

RULES = {
    "no_lookahead": "prefix test: weights on truncated data == weights on full data",
    "sample_size": "round-trip trades >= 100",
    "costs": "mean return > 0 with fees and slippage x2",
    "unseen_data": "Sharpe >= 0.5 on the last 30% (held out)",
    "walk_forward": "Sharpe > 0 in at least 5 of 6 rolling windows",
    "significance": "t-statistic > 3.0",
    "selection_bias": "deflated Sharpe >= 0.95",
}


def lookahead_ok(hyp, closes: pd.DataFrame, n_cuts: int = 6, seed: int = 7) -> bool:
    full = hyp.weights(closes)
    rng = np.random.default_rng(seed)
    lo = max(300, len(closes) // 5)
    for cut in rng.integers(lo, len(closes) - 1, n_cuts):
        part = hyp.weights(closes.iloc[: cut + 1])
        if not np.allclose(part.iloc[-1].to_numpy(), full.iloc[cut].to_numpy(), atol=1e-12, equal_nan=True):
            return False
    return True


def evaluate(hyp, closes, opens, fee, slip, periods, n_trials, sr_var) -> dict:
    w = hyp.weights(closes)
    daily = backtest_portfolio(opens, w, fee, slip)
    daily2x = backtest_portfolio(opens, w, 2 * fee, 2 * slip)
    split = int(len(daily) * 0.7)
    hold = daily.iloc[split:]
    windows = np.array_split(daily.to_numpy(), 6)
    wf = [sharpe(pd.Series(x), periods) for x in windows]
    trips = round_trips(w.loc[daily.index])
    stats = {
        "no_lookahead": lookahead_ok(hyp, closes),
        "round_trips": trips,
        "mean_bp_2x_costs": float(daily2x.mean() * 1e4),
        "sharpe_holdout": sharpe(hold, periods),
        "walk_forward_sharpes": [round(x, 2) for x in wf],
        "t_stat": t_stat(daily, periods),
        "dsr": deflated_sharpe(daily, n_trials, sr_var),
        "sharpe": sharpe(daily, periods),
        "ann_return": float(daily.mean() * periods),
        "ann_vol": float(daily.std() * np.sqrt(periods)),
        "years": round(len(daily) / periods, 1),
        "start": str(daily.index[0].date()) if len(daily) else None,
    }
    gates = {
        "no_lookahead": stats["no_lookahead"],
        "sample_size": trips >= 100,
        "costs": stats["mean_bp_2x_costs"] > 0,
        "unseen_data": stats["sharpe_holdout"] >= 0.5,
        "walk_forward": sum(x > 0 for x in wf) >= 5,
        "significance": stats["t_stat"] > 3.0,
        "selection_bias": stats["dsr"] >= 0.95,
    }
    return {"stats": stats, "gates": {k: bool(v) for k, v in gates.items()}, "daily": daily}
