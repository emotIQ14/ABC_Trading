"""Facts for the desk, computed without AI from the fund's own daily bars.

`python -m desk.snapshot [SYMBOL ...]` writes journal/desk/<UTC date>/datos.json and datos.md.
The desk's agents read these files; they never compute an indicator from memory.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from research import data
from research.strategies import ewma_vol

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("etf", "crypto")


def desk_config() -> dict:
    with open(ROOT / "config" / "desk.toml", "rb") as f:
        return tomllib.load(f)


def symbol_periods(uni: dict) -> dict[str, int]:
    """Bars per year of every symbol the desk covers."""
    return {s: uni[k]["periods_per_year"] for k in KINDS for s in uni[k]["symbols"]}


def _num(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def facts(b: pd.DataFrame, periods: int, z_limit: float) -> dict:
    """State of one symbol at its last closed bar."""
    c = b["close"]
    r = np.log(c).diff()
    sd = r.rolling(60).std().shift(1)  # what was normal before the bar being judged
    z = (r - r.rolling(60).mean().shift(1)) / sd
    lv = np.log(b["volume"].where(b["volume"] > 0))
    vz = (lv - lv.rolling(60).mean().shift(1)) / lv.rolling(60).std().shift(1)
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    down = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    rng = pd.concat([b["high"] - b["low"], (b["high"] - c.shift()).abs(), (b["low"] - c.shift()).abs()], axis=1).max(axis=1)
    last_year = c.iloc[-periods:]
    ret = lambda n: _num(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else None  # noqa: E731
    odd = []
    for name, s in (("precio", z), ("volumen", vz)):
        for t, v in s.iloc[-5:].items():
            if np.isfinite(v) and abs(v) >= z_limit:
                odd.append({"fecha": str(t.date()), "que": name, "z": _num(v, 1)})
    return {
        "ultima_barra": str(b.index[-1].date()),
        "cierre": _num(c.iloc[-1], 6),
        "ret_1d": ret(1), "ret_5d": ret(5), "ret_20d": ret(20), "ret_1a": ret(periods),
        "sobre_media_50": bool(c.iloc[-1] > c.iloc[-50:].mean()) if len(c) >= 50 else None,
        "sobre_media_200": bool(c.iloc[-1] > c.iloc[-200:].mean()) if len(c) >= 200 else None,
        "maximo_20d": _num(b["high"].iloc[-20:].max(), 6), "minimo_20d": _num(b["low"].iloc[-20:].min(), 6),
        "rsi_14": _num(100 * up / (up + down), 1) if up + down > 0 else None,
        "atr_14_pct": _num(rng.iloc[-14:].mean() / c.iloc[-1]),
        "vol_diaria": _num(ewma_vol(c.to_frame()).iloc[-1, 0]),
        "vol_anual": _num(ewma_vol(c.to_frame()).iloc[-1, 0] * np.sqrt(periods)),
        "perdida_dia_malo_5pct": _num(np.exp(r.iloc[-periods:].quantile(0.05)) - 1),
        "caida_desde_max_1a": _num(c.iloc[-1] / last_year.max() - 1),
        "rarezas_5d": odd,
    }


# ---- portfolio comparison ------------------------------------------------------------

def min_variance(cov: np.ndarray) -> np.ndarray:
    """Long-only, fully invested. Covariances are pulled halfway to zero because sample ones are noisy."""
    n = len(cov)
    s = 0.5 * cov + 0.5 * np.diag(np.diag(cov))
    s = s / np.trace(s)
    res = minimize(lambda w: w @ s @ w, np.full(n, 1 / n), jac=lambda w: 2 * s @ w, method="SLSQP",
                   bounds=[(0, 1)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def inverse_vol(cov: np.ndarray) -> np.ndarray:
    w = 1 / np.sqrt(np.diag(cov))
    return w / w.sum()


MIXES = {"a_partes_iguales": lambda cov: np.full(len(cov), 1 / len(cov)), "por_volatilidad": inverse_vol,
         "minima_varianza": min_variance}


def portfolio(closes: pd.DataFrame, periods: int, window: int = 252, step: int = 21, cost: float = 0.0008) -> dict | None:
    """Three ways to split money, each judged only on the month after it was chosen."""
    r = closes.dropna().pct_change().dropna()
    if len(r) < window + 6 * step or r.shape[1] < 2:
        return None
    out = {"activos": list(r.columns), "correlaciones": r.iloc[-window:].corr().round(2).to_dict(), "repartos": {}}
    for name, f in MIXES.items():
        chunks, prev = [], np.zeros(r.shape[1])
        for i in range(window, len(r), step):
            w = f(r.iloc[i - window:i].cov().to_numpy())
            month = (r.iloc[i:i + step] * w).sum(axis=1)
            month.iloc[0] -= cost * np.abs(w - prev).sum()
            chunks.append(month)
            prev = w
        d = pd.concat(chunks)
        eq = (1 + d).cumprod()
        now = f(r.iloc[-window:].cov().to_numpy())
        out["repartos"][name] = {
            "pesos_hoy": {s: _num(x, 3) for s, x in zip(r.columns, now)},
            "ret_anual": _num(d.mean() * periods), "vol_anual": _num(d.std() * np.sqrt(periods)),
            "sharpe": _num(d.mean() / d.std() * np.sqrt(periods), 2),
            "peor_caida": _num((eq / eq.cummax() - 1).min()),
        }
    out["desde"] = str(d.index[0].date())
    return out


def build(symbols: list[str] | None = None) -> dict:
    uni, cfg = data.load_universe(), desk_config()
    periods = symbol_periods(uni)
    symbols = symbols or list(periods)
    unknown = [s for s in symbols if s not in periods]
    if unknown:
        raise SystemExit(f"fuera del universo del fondo: {unknown}. Disponibles: {list(periods)}")
    bars = data.load_bars(symbols)
    snap = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "fuente": "data/raw/*.csv (barras diarias validadas del fondo)",
        "sin_datos": [s for s in symbols if s not in bars or len(bars[s]) < 80],
        "activos": {s: facts(b, periods[s], cfg["anomaly_z"]) for s, b in bars.items() if len(b) >= 80},
        "cartera": portfolio(data.panel(uni["pilot"]["symbols"], "close"), uni["pilot"]["periods_per_year"]),
    }
    return snap


def to_markdown(snap: dict) -> str:
    pct = lambda x: "s/d" if x is None else f"{x * 100:+.1f}%"  # noqa: E731
    size = lambda x: "s/d" if x is None else f"{x * 100:.1f}%"  # noqa: E731
    yn = lambda x: "s/d" if x is None else ("encima" if x else "debajo")  # noqa: E731
    L = [f"# Datos de la mesa ({snap['ts']})", "", f"Fuente: {snap['fuente']}", "",
         "| Activo | Barra | Cierre | 1d | 20d | 1 año | Media 200 | RSI | Vol. anual | Desde máx. |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s, f in snap["activos"].items():
        L.append(f"| {s} | {f['ultima_barra']} | {f['cierre']:g} | {pct(f['ret_1d'])} | {pct(f['ret_20d'])} | {pct(f['ret_1a'])} "
                 f"| {yn(f['sobre_media_200'])} | {f['rsi_14']} | {size(f['vol_anual'])} | {pct(f['caida_desde_max_1a'])} |")
    odd = [f"- {s}: {o['que']} del {o['fecha']} a {o['z']} desviaciones de lo normal"
           for s, f in snap["activos"].items() for o in f["rarezas_5d"]]
    L += ["", "## Movimientos raros (últimas 5 barras)", ""] + (odd or ["Ninguno."])
    if snap["sin_datos"]:
        L += ["", f"Sin datos suficientes: {', '.join(snap['sin_datos'])}"]
    if snap["cartera"]:
        p = snap["cartera"]
        L += ["", f"## Repartos de la cartera piloto (fuera de muestra desde {p['desde']})", "",
              "| Reparto | Pesos hoy | Ret. anual | Vol. | Sharpe | Peor caída |", "|---|---|---|---|---|---|"]
        for n, m in p["repartos"].items():
            w = ", ".join(f"{k} {v:.0%}" for k, v in m["pesos_hoy"].items())
            L.append(f"| {n} | {w} | {pct(m['ret_anual'])} | {size(m['vol_anual'])} | {m['sharpe']} | {pct(m['peor_caida'])} |")
        L += ["", "Es una comparación histórica, no una previsión ni una orden de cambiar la cartera."]
    return "\n".join(L) + "\n"


def write(snap: dict) -> Path:
    d = ROOT / "journal" / "desk" / snap["ts"][:10]
    d.mkdir(parents=True, exist_ok=True)
    (d / "datos.json").write_text(json.dumps(snap, indent=1, ensure_ascii=False))
    (d / "datos.md").write_text(to_markdown(snap))
    return d


if __name__ == "__main__":
    s = build([a.upper() for a in sys.argv[1:]] or None)
    out = write(s)
    print(to_markdown(s))
    print(f"escrito en {out}")
