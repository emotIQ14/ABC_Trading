"""Strategy hypotheses: one function per signal family (paper Section IV-C).

Every function takes close prices (dates x assets) and returns target weights
decided at each bar's close, using only data up to that bar. Weights are risk-
balanced across assets (inverse EWMA volatility) and sum to a gross of at most 1
for the strategy's sleeve; the engine sizes the sleeve with eq. (12).

Each (family, params, universe) combination is a separate trial and is counted
in the journal, because every variant tried raises the bar (eq. 3 and 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

LAMBDA = 0.94  # RiskMetrics


def ewma_vol(closes: pd.DataFrame) -> pd.DataFrame:
    r = np.log(closes).diff()
    var = (r**2).ewm(alpha=1 - LAMBDA, adjust=False).mean()
    return np.sqrt(var)


def risk_balance(signal: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
    """Inverse-vol weights. Dividing by the inverse vol of the whole available
    universe (not only the active assets) keeps gross <= 1 and stops a lone
    signal from taking the whole sleeve."""
    inv = 1.0 / ewma_vol(closes).replace(0, np.nan)
    denom = inv.sum(axis=1).replace(0, np.nan)
    return (signal * inv).div(denom, axis=0).fillna(0.0)


def tsmom(closes: pd.DataFrame, lookback: int, long_only: bool) -> pd.DataFrame:
    """Time-series momentum, eq. (6): sign of the past `lookback` return."""
    sig = np.sign(closes / closes.shift(lookback) - 1)
    if long_only:
        sig = sig.clip(lower=0)
    return risk_balance(sig.fillna(0.0), closes)


def mean_reversion(closes: pd.DataFrame, window: int, long_only: bool, entry: float = 2.0) -> pd.DataFrame:
    """Mean reversion, eq. (7): trade against moves with |z| > entry."""
    mu = closes.rolling(window).mean()
    sd = closes.rolling(window).std()
    z = (closes - mu) / sd
    sig = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    sig[z > entry] = -1.0
    sig[z < -entry] = 1.0
    if long_only:
        sig = sig.clip(lower=0)
    return risk_balance(sig, closes)


def trend_filter(closes: pd.DataFrame, window: int) -> pd.DataFrame:
    """Long while close is above its moving average, flat otherwise."""
    sig = (closes > closes.rolling(window).mean()).astype(float)
    return risk_balance(sig, closes)


@dataclass(frozen=True)
class Hypothesis:
    family: str
    universe: str
    params: dict = field(hash=False, compare=False)
    rationale: str = ""
    way_to_fail: str = ""

    @property
    def name(self) -> str:
        p = "_".join(f"{k}{int(v) if isinstance(v, bool) else v}" for k, v in sorted(self.params.items()))
        return f"{self.family}_{self.universe}_{p}"

    def weights(self, closes: pd.DataFrame) -> pd.DataFrame:
        return FAMILIES[self.family](closes, **self.params)


FAMILIES: dict[str, Callable[..., pd.DataFrame]] = {
    "tsmom": tsmom,
    "meanrev": mean_reversion,
    "trend": trend_filter,
}


def candidate_hypotheses() -> list[Hypothesis]:
    hs = []
    for uni in ("etf", "crypto"):
        for lb in (63, 126, 252):
            for lo in (False, True):
                hs.append(Hypothesis("tsmom", uni, {"lookback": lb, "long_only": lo},
                                     "Trends persist for months (Moskowitz-Ooi-Pedersen 2012).",
                                     "Whipsaw in range-bound markets; crashes at reversals."))
        for w in (10, 20, 40):
            for lo in (False, True):
                hs.append(Hypothesis("meanrev", uni, {"window": w, "long_only": lo},
                                     "Sharp short moves partly undo themselves (liquidity provision).",
                                     "Costs eat the small edge; trending moves keep going."))
        for w in (100, 200):
            hs.append(Hypothesis("trend", uni, {"window": w},
                                 "Avoiding assets below their trend cuts drawdowns.",
                                 "Late exits and re-entries; cash drag in V-shaped recoveries."))
    return hs
