"""Data pipeline (paper Section IV-A/B).

* Daily bars from yfinance, adjusted for splits and dividends (auto_adjust=True).
* Crypto falls back to ccxt (public endpoints, no keys) when yfinance fails.
* Every timestamp is a UTC date; the bar of the current UTC day is dropped because
  it is still forming.
* Every file is validated before any strategy sees it. A file that fails is moved
  to data/quarantine/ and named in the morning brief. Raw files are never edited
  by hand.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
QUAR = ROOT / "data" / "quarantine"
COLS = ["open", "high", "low", "close", "volume"]


def load_universe() -> dict:
    with open(ROOT / "config" / "universe.toml", "rb") as f:
        return tomllib.load(f)


def _today_utc() -> dt.date:
    return dt.datetime.now(dt.timezone.utc).date()


def _fetch_yf(symbol: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(symbol).history(start=start, auto_adjust=True, actions=False)
    if df.empty:
        raise RuntimeError(f"yfinance returned no rows for {symbol}")
    df = df.rename(columns=str.lower)[COLS]
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_convert("UTC") if idx.tz is not None else idx
    df.index = pd.DatetimeIndex(idx.date, name="date")
    return df


def _fetch_ccxt(symbol: str, start: str) -> pd.DataFrame:
    import ccxt

    pair = symbol.replace("-USD", "/USDT")
    ex = ccxt.binance({"enableRateLimit": True})
    since = ex.parse8601(f"{start}T00:00:00Z")
    rows: list = []
    while True:
        batch = ex.fetch_ohlcv(pair, "1d", since=since, limit=1000)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + 86_400_000
        if len(batch) < 1000:
            break
    df = pd.DataFrame(rows, columns=["ts", *COLS])
    df.index = pd.DatetimeIndex(pd.to_datetime(df.ts, unit="ms", utc=True).dt.date, name="date")
    return df[COLS]


def validate(df: pd.DataFrame, kind: str) -> list[str]:
    """Checks of Section IV-B. Returns the list of problems (empty = clean)."""
    problems = []
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        problems.append("timestamps not strictly increasing")
    if (df["volume"] < 0).any():
        problems.append("negative volume")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        problems.append("non-positive price")
    if df[["open", "close"]].isna().any().any():
        problems.append("missing open/close")
    max_gap = 1 if kind == "crypto" else 5  # calendar days: weekends + holidays
    gaps = pd.Series(df.index).diff().dt.days.dropna()
    if (gaps > max_gap).any():
        problems.append(f"gap longer than a session ({int(gaps.max())} days)")
    r = np.log(df["close"]).diff().dropna()
    if len(r) > 30:
        # Real crashes (2008, March 2020) reach 10+ std on fat-tailed returns, so a jump
        # is only treated as a bad print when the next bar undoes most of it (a spike).
        sd = r.std()
        for t in r.index[(r - r.mean()).abs() > 10 * sd]:
            nxt = r.shift(-1).get(t)
            if nxt is not None and not np.isnan(nxt) and np.sign(nxt) != np.sign(r[t]) and abs(nxt) > 0.7 * abs(r[t]):
                problems.append(f"price spike on {t.date()} ({r[t] / sd:.1f} std, reverted next bar)")
    return problems


def refresh(start: str | None = None) -> dict:
    """Download, validate and store every symbol. Returns a report dict."""
    uni = load_universe()
    start = start or uni["start"]
    RAW.mkdir(parents=True, exist_ok=True)
    QUAR.mkdir(parents=True, exist_ok=True)
    report = {"ok": [], "quarantined": {}, "errors": {}}
    today = _today_utc()
    for kind in ("etf", "crypto"):
        for sym in uni[kind]["symbols"]:
            try:
                try:
                    df = _fetch_yf(sym, start)
                except Exception:
                    if kind != "crypto":
                        raise
                    df = _fetch_ccxt(sym, start)
                df = df[df.index < pd.Timestamp(today)]  # drop the forming bar
                problems = validate(df, kind)
                path = RAW / f"{sym}.csv"
                df.to_csv(path)
                if problems:
                    shutil.move(path, QUAR / path.name)
                    report["quarantined"][sym] = problems
                else:
                    report["ok"].append(sym)
            except Exception as e:  # network or provider failure
                report["errors"][sym] = repr(e)[:300]
    report["ts"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (ROOT / "data" / "last_refresh.json").write_text(json.dumps(report, indent=1))
    return report


def load_bars(symbols: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for s in symbols:
        p = RAW / f"{s}.csv"
        if p.exists():
            df = pd.read_csv(p, index_col="date", parse_dates=["date"])
            out[s] = df
    return out


def panel(symbols: list[str], field: str) -> pd.DataFrame:
    bars = load_bars(symbols)
    return pd.DataFrame({s: b[field] for s, b in bars.items()}).sort_index()


if __name__ == "__main__":
    print(json.dumps(refresh(), indent=1))
