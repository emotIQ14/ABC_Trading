"""Test of the four intraday rules from the 'trading desk' post (0xZayaaa, 2026-12-25).

Rules, on 1-minute USD-M perpetual candles:
  1. the candle closes outside the high/low of the previous 15 minutes
  2. its volume is at least 2.5x the average of the previous 30 minutes
  3. BTC is not moving against the trade (sign of its last 15-minute return)
  4. stop 1.5% from entry; target 2.5%
Entry at the next candle's open. If one candle touches both stop and target the stop counts.
One position at a time over all symbols, as in the post, whose balance rolls from trade to trade.

This is a study, not a strategy of the fund: nothing here can reach the engine or the registry.
It is journalled apart from journal/trials/ because the deflated Sharpe there compares daily strategies.

Data: Binance's public archive (no key). Usage:
  python -m research.intraday_rules --start 2024-05 --end 2026-11
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "binance_1m"
# official bucket behind https://data.binance.vision
BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um"
SYMBOLS = ("ADA", "ENA", "WLD")
MINUTE = 60_000


def _candles(blob: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(blob))
    df = pd.read_csv(z.open(z.namelist()[0]), usecols=range(6), header=None, dtype=str)
    df = df[df[0].str.isdigit()].astype(float)  # some files carry a header row
    df.columns = ["ts", "open", "high", "low", "close", "volume"]
    df["ts"] = df["ts"].astype("int64")
    return df


def load(coin: str, start: str, end: str) -> pd.DataFrame:
    """1-minute candles for months start..end (YYYY-MM); a month without a monthly file is read by day."""
    CACHE.mkdir(parents=True, exist_ok=True)
    pair, parts = f"{coin}USDT", []

    def get(kind: str, stamp: str) -> bytes | None:
        name = f"{pair}-1m-{stamp}.zip"
        path = CACHE / name
        if not path.exists():
            try:
                with urllib.request.urlopen(f"{BASE}/{kind}/klines/{pair}/1m/{name}", timeout=60) as r:
                    path.write_bytes(r.read())
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                raise
        return path.read_bytes()

    today = dt.datetime.now(dt.timezone.utc).date()
    for month in pd.period_range(start, end, freq="M"):
        blob = get("monthly", str(month)) if month.end_time.date() < today else None
        blobs = [blob] if blob else [get("daily", str(d.date())) for d in pd.date_range(month.start_time, month.end_time)
                                     if d.date() < today]
        parts += [_candles(b) for b in blobs if b]
    if not parts:
        raise RuntimeError(f"no candles for {pair} between {start} and {end}")
    return pd.concat(parts).drop_duplicates("ts").set_index("ts").sort_index()


def signals(c: pd.DataFrame, btc_close: pd.Series, lookback=15, vol_window=30, vol_mult=2.5) -> np.ndarray:
    """+1 long, -1 short, 0 nothing, decided at each candle's close with past data only."""
    hi = c["high"].rolling(lookback).max().shift(1)
    lo = c["low"].rolling(lookback).min().shift(1)
    busy = c["volume"] >= vol_mult * c["volume"].rolling(vol_window).mean().shift(1)
    btc = btc_close.reindex(c.index)
    btc_ret = (btc / btc.shift(lookback) - 1).to_numpy()
    long = (c["close"] > hi) & busy & (btc_ret >= 0)
    short = (c["close"] < lo) & busy & (btc_ret <= 0)
    return long.to_numpy().astype(int) - short.to_numpy().astype(int)


def exit_trade(o, h, l, i: int, side: int, stop: float, target: float) -> tuple[int, float] | None:
    """Trade entered at o[i]. Returns (exit bar, gross return), or None if it is still open at the end."""
    e, n, a, step = o[i], len(o), i, 512
    up, dn = (target, stop) if side > 0 else (stop, target)
    while a < n:
        b = min(a + step, n)
        hit_up, hit_dn = h[a:b] >= e * (1 + up), l[a:b] <= e * (1 - dn)
        hit = hit_up | hit_dn
        if hit.any():
            k = int(hit.argmax())
            stopped = hit_dn[k] if side > 0 else hit_up[k]
            return a + k, -stop if stopped else target
        a, step = b, step * 2
    return None


def run(candles: dict[str, pd.DataFrame], btc: pd.DataFrame, stop=0.015, target=0.025, flip=False, **kw) -> pd.DataFrame:
    """Every trade the rules take, one at a time over all coins. flip=True takes the opposite side."""
    ev = []
    arr = {}
    for coin, c in candles.items():
        s = signals(c, btc["close"], **kw)
        ts = c.index.to_numpy()
        arr[coin] = (ts, *(c[k].to_numpy() for k in ("open", "high", "low")))
        idx = np.flatnonzero(s[:-1])
        idx = idx[ts[idx + 1] - ts[idx] == MINUTE]  # never enter across a hole in the data
        ev += [(int(ts[i]), coin, int(i), int(s[i])) for i in idx]
    ev.sort()
    free_at, out = -1, []
    for ts, coin, i, side in ev:
        if ts < free_at:
            continue
        side = -side if flip else side
        t, o, h, l = arr[coin]
        x = exit_trade(o, h, l, i + 1, side, stop, target)
        if x is None:
            break
        free_at = int(t[x[0]])
        out.append((pd.Timestamp(ts, unit="ms"), pd.Timestamp(free_at, unit="ms"), coin, side, o[i + 1], x[1]))
    return pd.DataFrame(out, columns=["signal", "exit", "coin", "side", "entry", "gross"])


def streaks_from_any_start(candles: dict[str, pd.DataFrame], btc: pd.DataFrame, stop=0.015, target=0.025) -> np.ndarray:
    """Winning streak that follows each signal if you had started trading exactly there."""
    ev = []
    for c in candles.values():
        s, ts = signals(c, btc["close"]), c.index.to_numpy()
        o, h, l = (c[k].to_numpy() for k in ("open", "high", "low"))
        for i in np.flatnonzero(s[:-1]):
            if ts[i + 1] - ts[i] == MINUTE and (x := exit_trade(o, h, l, i + 1, int(s[i]), stop, target)):
                ev.append((int(ts[i]), int(ts[x[0]]), x[1] > 0))
    ev.sort()
    following = np.searchsorted([e[0] for e in ev], [e[1] for e in ev])
    streak = np.zeros(len(ev) + 1, int)
    for i in range(len(ev) - 1, -1, -1):
        streak[i] = 1 + streak[following[i]] if ev[i][2] else 0
    return streak[:-1]


def summary(t: pd.DataFrame, leverage=20.0, fee=0.0005, slip=0.0) -> dict:
    """fee and slip are per side, as a fraction of the position."""
    if t.empty:
        return {"trades": 0}
    net = t["gross"].to_numpy() - 2 * (fee + slip)
    win = t["gross"].to_numpy() > 0
    run_len = best = 0
    for w in win:
        run_len = run_len + 1 if w else 0
        best = max(best, run_len)
    growth = np.log(np.maximum(1 + leverage * net, 1e-12))
    gain, loss = t["gross"].max() - 2 * (fee + slip), -(t["gross"].min() - 2 * (fee + slip))
    half = np.flatnonzero(np.cumsum(growth) <= np.log(0.1))
    return {
        "trades": len(t),
        "win_rate": round(float(win.mean()), 4),
        "win_rate_needed": round(float(loss / (gain + loss)), 4),
        "win_rate_needed_compounding": round(float(-np.log(1 - leverage * loss) / (np.log(1 + leverage * gain) - np.log(1 - leverage * loss))), 4)
        if leverage * loss < 1 else None,
        "net_per_trade_pct": round(float(net.mean() * 100), 4),
        "t_stat": round(float(net.mean() / net.std(ddof=1) * np.sqrt(len(net))), 2) if len(t) > 1 and net.std() else None,
        "longest_win_streak": best,
        "trades_until_90pct_lost": int(half[0]) + 1 if len(half) else None,
        "max_leveraged_loss_pct": round(float(-net.min() * leverage * 100), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", default="2024-05")
    ap.add_argument("--end", default=str(pd.Timestamp.now().to_period("M") - 1))
    a = ap.parse_args()
    btc = load("BTC", a.start, a.end)
    candles = {s: load(s, a.start, a.end) for s in SYMBOLS}
    t = run(candles, btc)
    streaks = streaks_from_any_start(candles, btc)
    rep = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source": BASE, "symbols": SYMBOLS, "start": a.start, "end": a.end,
        "as_in_post": summary(t), "with_slippage_2bp": summary(t, slip=0.0002), "without_costs": summary(t, fee=0),
        "opposite_side": summary(run(candles, btc, flip=True)),
        "any_start": {"signals": len(streaks), "longest_streak": int(streaks.max()), "starts_with_11_wins": int((streaks >= 11).sum())},
        "by_year": {str(y): summary(g) for y, g in t.groupby(t["signal"].dt.year)},
        "by_coin": {c: summary(g) for c, g in t.groupby("coin")},
        "variants": {f"lookback{lb}_vol{vm}": summary(run(candles, btc, lookback=lb, vol_mult=vm))
                     for lb in (15, 30, 60) for vm in (2.5, 5.0, 10.0)},
    }
    out = ROOT / "journal" / "studies"
    out.mkdir(parents=True, exist_ok=True)
    (out / "intraday_rules.json").write_text(json.dumps(rep, indent=1))
    t.to_csv(out / "intraday_rules_trades.csv", index=False)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
