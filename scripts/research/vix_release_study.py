"""vix_release_study.py — lift the HighIV block once VIX has calmed down?

Question (2026-12-02): the HighIV gate (``ticker_filters._check_high_iv``)
blocks every new entry while the ticker's realized-vol rank is > 95. After
November 2026's −4.4 % / −3.6 % / +4.7 % days the rank sat at 100 for three
weeks while VIX fell back to 18. Would bull put spreads opened on blocked
days *after VIX calmed* (VIX < 20 and below its level 5 sessions ago) have
paid, or does the block correctly wait for the 20-day window to roll off?

Rank: the live ``RegimeClassifier._compute_iv_rank`` on the last
``LIVE_BARS`` daily closes (the agent fetches 200 calendar days). Real
end-of-day SPY / QQQ / IWM chains, ``credit_chain_backtest`` selection and
fills (entry halfway mid → natural), agent stops without strike proximity
(§9), one position per ticker at a time. Shapes are the two live put
spreads: the vol-band put (14 d, 0.25Δ, 2 %, 30 % target) and the regular
vertical (21 d, 0.25Δ, 2.5 %, 50 % target). research_credit_vol.md §18.

    PYTHONPATH=$PWD python scripts/research/vix_release_study.py [--data ~/data/options_chains]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from credit_chain_backtest import Exits, load, select, simulate  # noqa: E402
from put_spread_playbook_backtest import report  # noqa: E402
from trading_agent.regime import RegimeClassifier  # noqa: E402

LIVE_BARS = 138          # ≈ 200 calendar days of daily bars
SHAPES = {
    "vol-band 14d 0.25Δ 2% tp30": (("put", 14, 0.25, 0.02), Exits(target=0.30, proximity=None)),
    "vertical 21d 0.25Δ 2.5% tp50": (("put", 21, 0.25, 0.025), Exits(target=0.50, proximity=None)),
}


def vix_days():
    vx = yf.download("^VIX ^VIX3M", start="2007-01-01", progress=False, auto_adjust=False)["Close"]
    v = vx["^VIX"].dropna()
    v3 = vx["^VIX3M"].dropna()
    out = {}
    vals, days = v.tolist(), [k.date() for k in v.index]
    for i in range(5, len(vals)):
        t3 = v3.get(v.index[i])
        out[days[i]] = dict(vix=vals[i], falling5=vals[i] < vals[i - 5],
                            term=(vals[i] / t3) if t3 else None)
    return out


GROUPS = {
    "normal (rank ≤ 95, live today)": lambda r: not r["blocked"],
    "blocked, all": lambda r: r["blocked"],
    "blocked, VIX < 20": lambda r: r["blocked"] and r["vix"] < 20,
    "blocked, RELEASE (VIX<20 & falling 5d)": lambda r: r["blocked"] and r["release"],
    "blocked, release & VIX/VIX3M < 1": lambda r: r["blocked"] and r["release"] and (r["term"] or 9) < 1,
    "blocked, not release": lambda r: r["blocked"] and not r["release"],
    "live + release (proposed rule)": lambda r: (not r["blocked"]) or r["release"],
}


def collect(data: Path, tickers, vix):
    rows = []
    for tk in tickers:
        u, by_day, by_leg = load(data, tk, max_dte=26)
        c, dates = u["close"].tolist(), u["date"].tolist()
        closes = dict(zip(dates, c))
        for i in range(LIVE_BARS, len(c) - 1):
            d = dates[i]
            m = vix.get(d)
            if m is None or d not in by_day:
                continue
            rank, blocked = RegimeClassifier._compute_iv_rank(pd.Series(c[i - LIVE_BARS + 1:i + 1]))
            base = dict(tk=tk, day=d, rank=rank, blocked=blocked, vix=m["vix"], term=m["term"],
                        release=m["vix"] < 20 and m["falling5"])
            for name, (shape, ex) in SHAPES.items():
                tr = select(by_day[d], shape, c[i])
                if tr is None:
                    continue
                out = simulate(tr, by_leg, closes, d, ex)
                if out:
                    rows.append(dict(base, shape=name, pnl=out[0], why=out[1], exit_day=out[2]))
        print(f"  {tk}: done", flush=True)
    return rows


def walk(rows, shape, keep):
    busy, out = defaultdict(lambda: date.min), []
    for r in sorted((r for r in rows if r["shape"] == shape), key=lambda r: (r["day"], r["tk"])):
        if r["day"] <= busy[r["tk"]] or not keep(r):
            continue
        out.append((r["tk"], r["day"], r["exit_day"], r["pnl"], r["why"]))
        busy[r["tk"]] = r["exit_day"]
    return out


def episodes(rows, shape):
    """Release entries grouped into episodes (> 20 days apart) with their P&L."""
    rel = sorted((r for r in walk(rows, shape, GROUPS["blocked, RELEASE (VIX<20 & falling 5d)"])),
                 key=lambda r: r[1])
    eps, cur = [], []
    for r in rel:
        if cur and (r[1] - cur[-1][1]).days > 20:
            eps.append(cur)
            cur = []
        cur.append(r)
    if cur:
        eps.append(cur)
    for e in eps:
        print(f"  {e[0][1]} … {e[-1][1]}  n={len(e):2d}  avg/$ {sum(x[3] for x in e) / len(e):+.3f}  "
              f"worst {min(x[3] for x in e):+.2f}  " + ",".join(sorted({x[0] for x in e})))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(Path.home() / "data/options_chains"))
    ap.add_argument("--tickers", default="SPY,QQQ,IWM")
    args = ap.parse_args()
    vix = vix_days()
    rows = collect(Path(args.data), args.tickers.split(","), vix)
    days = {(r["tk"], r["day"]): r for r in rows}.values()
    print(f"\nticker-days: {len(days)}, blocked {sum(r['blocked'] for r in days)}, "
          f"blocked with VIX<20 & falling {sum(r['blocked'] and r['release'] for r in days)}")
    for shape in SHAPES:
        print(f"\n=== {shape} ===")
        report({g: walk(rows, shape, f) for g, f in GROUPS.items()})
        print("\nrelease episodes:")
        episodes(rows, shape)


if __name__ == "__main__":
    main()
