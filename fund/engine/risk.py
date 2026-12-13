"""Hard limits (Listing 8), sizing (eq. 8-12) and the pre-trade check (Listing 9).

Deterministic code only: no model ever sits between a signal and an order.
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET_VOL = 0.12  # sigma*, 12% a year
LAMBDA = 0.94


@dataclass(frozen=True)
class Limits:
    max_strategy_weight: float
    max_gross_exposure: float
    daily_loss_halt: float
    max_drawdown: float
    max_data_age_bars: int
    kill_switch_file: str
    max_order_fraction: float


def load_limits(path: Path | None = None) -> Limits:
    with open(path or ROOT / "risk" / "limits.toml", "rb") as f:
        return Limits(**tomllib.load(f))


def kill_switch_on(limits: Limits) -> bool:
    return (ROOT / limits.kill_switch_file).exists()


# ---- sizing -----------------------------------------------------------------

def ewma_sigma(daily: pd.Series, periods: int) -> float:
    """Eq. (9): RiskMetrics EWMA variance with lambda = 0.94, annualized."""
    var = 0.0
    r = daily.dropna().to_numpy()
    if len(r) == 0:
        return float("nan")
    var = r[: min(20, len(r))].var() or 1e-8
    for x in r:
        var = LAMBDA * var + (1 - LAMBDA) * x * x
    return math.sqrt(var * periods)


def strategy_weight(sigma_hat: float, mu: float, sigma: float, cap: float) -> float:
    """Eq. (12): w = min(sigma*/sigma_hat, f*/4, cap), with f* = mu / sigma^2 (eq. 10)."""
    if not (sigma_hat > 0 and sigma > 0) or mu <= 0:
        return 0.0
    vol_w = TARGET_VOL / sigma_hat
    kelly_q = (mu / sigma**2) / 4
    return float(max(0.0, min(vol_w, kelly_q, cap)))


# ---- pre-trade check (Listing 9) ---------------------------------------------

class Reject(Exception):
    pass


def pre_trade(qty: float, price: float, gross_after: float, equity: float, limits: Limits, halted: bool) -> None:
    """Allocates nothing and makes three comparisons. Raises Reject on failure."""
    if halted:
        raise Reject("Halted")
    notional = abs(qty) * price
    if notional > limits.max_order_fraction * equity:
        raise Reject("OrderTooLarge")
    if gross_after > limits.max_gross_exposure * equity + 1e-9:
        raise Reject("GrossLimit")


def scale_to_gross(weights: dict[str, float], max_gross: float) -> dict[str, float]:
    g = sum(abs(w) for w in weights.values())
    if g <= max_gross or g == 0:
        return dict(weights)
    return {k: v * max_gross / g for k, v in weights.items()}


def impact_bps(order_shares: float, daily_volume: float, daily_vol: float, y: float = 1.0) -> float:
    """Eq. (13): square-root impact I(Q) ~ Y * sigma_d * sqrt(Q / V_d), in basis points."""
    if daily_volume <= 0:
        return 0.0
    return float(y * daily_vol * np.sqrt(abs(order_shares) / daily_volume) * 1e4)
