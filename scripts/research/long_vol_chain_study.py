"""long_vol_chain_study.py — buying options outright on real chains: straddles, puts, tail hedges.

Question (2026-12-01): should the agent add long-volatility trades — long
straddles, long puts / calls, protective put hedges — that gain when
volatility spikes? Real end-of-day chains (~/data/options_chains, 2008 …
2025), natural fills (buy at the ask, sell at the bid), entries every 5
sessions:

  straddle   — ATM call + put, ~35 DTE (25–50); exits: hold 10 / 20
               sessions, or +50 % on the bid else 20 sessions
  put 30Δ    — ~35 DTE; hold 20 sessions, or +100 % else 20 sessions
  call 30Δ   — the same on the call side (the control)
  tail 10Δ   — ~60 DTE (45–75) 10Δ put bought every 21 sessions, sold
               21 sessions later (a rolling hedge); per-year totals

Split by the prior VIX close and by "cheap vol" (ATM IV below the 20-day
realized vol of the underlying). Per-$ = P&L / premium paid.
research_credit_vol.md §17.

    PYTHONPATH=$PWD python scripts/research/long_vol_chain_study.py [--ticker SPY]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

D = Path.home() / "data/options_chains"
STEP = 5


def load(tk: str):
    u = pd.read_parquet(D / f"{tk}_underlying.parquet").sort_values("date").reset_index(drop=True)
    u["date"] = pd.to_datetime(u["date"])
    r = np.log(u["close"]).diff()
    u["rv20"] = r.rolling(20).std() * math.sqrt(252)
    o = ds.dataset(D / f"{tk}_options.parquet").to_table(
        columns=["date", "expiration", "strike", "type", "bid", "ask", "delta", "implied_volatility"]).to_pandas()
    o["type"] = o["type"].astype(str)
    o = o[(o.ask > 0) & (o.bid >= 0)]
    o["dte"] = (o.expiration - o.date).dt.days
    by_date = {d: g for d, g in o[(o.dte >= 20) & (o.dte <= 80)].groupby("date")}
    path = o.set_index(["expiration", "strike", "type", "date"]).sort_index()[["bid", "ask"]]
    return u, by_date, path


def vix_closes(start):
    import yfinance as yf
    v = yf.download("^VIX", start=start, progress=False, auto_adjust=False)["Close"]["^VIX"]
    return {pd.Timestamp(k).normalize(): float(x) for k, x in v.items()}


def pick_exp(g, lo, hi, target):
    exps = g.loc[(g.dte >= lo) & (g.dte <= hi), ["expiration", "dte"]].drop_duplicates()
    if exps.empty:
        return None
    return exps.iloc[(exps.dte - target).abs().argsort().iloc[0]].expiration


def bids(path, key, dates):
    """Bid of contract ``key`` on each of ``dates`` (NaN when missing)."""
    try:
        s = path.loc[key]["bid"]
    except KeyError:
        return np.full(len(dates), np.nan)
    return s.reindex(dates).to_numpy(dtype=float)


def run_leg_set(path, legs, cost, later, target=None):
    """legs: [(exp, strike, type)], cost = sum of asks. Returns P&L per $ at
    the first date the bid value reaches ``target`` × cost, else the last date."""
    vals = np.nansum([bids(path, k, later) for k in legs], axis=0)
    ok = ~np.isnan(np.array([bids(path, k, later) for k in legs]).sum(axis=0))
    if not ok.any():
        return None
    vals = np.where(ok, vals, np.nan)
    if target is not None:
        hit = np.where(vals >= cost * (1 + target))[0]
        if len(hit):
            return vals[hit[0]] / cost - 1
    last = np.where(~np.isnan(vals))[0][-1]
    return vals[last] / cost - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticker", default="SPY")
    tk = ap.parse_args().ticker.upper()
    u, by_date, path = load(tk)
    vix = vix_closes(u.date.min() - pd.Timedelta(days=10))
    vdays = sorted(vix)
    sessions = [d for d in u.date if d in by_date]
    pos = {d: i for i, d in enumerate(sessions)}
    close = dict(zip(u.date, u.close)); rv = dict(zip(u.date, u.rv20))
    rows, tail = [], []
    for n, d in enumerate(sessions):
        i = pos[d]
        g = by_date[d]
        s = close.get(d)
        prior = [x for x in vdays[-3000:] if x < d] if False else None
        vx = vix.get(vdays[max(0, np.searchsorted(vdays, d) - 1)]) if vdays else None
        if n % 21 == 0:                                   # rolling tail hedge
            e = pick_exp(g, 45, 75, 60)
            if e is not None:
                p = g[(g.expiration == e) & (g.type == "put")]
                p = p.iloc[(p.delta.abs() - 0.10).abs().argsort()[:1]]
                later = sessions[i + 1:i + 22]
                if len(p) and len(later) >= 15 and p.ask.iloc[0] > 0:
                    k = (e, float(p.strike.iloc[0]), "put")
                    r = run_leg_set(path, [k], float(p.ask.iloc[0]), later)
                    if r is not None:
                        tail.append(dict(d=d, cost=float(p.ask.iloc[0]), pnl=r * float(p.ask.iloc[0]), spot=s))
        if n % STEP or s is None:
            continue
        e = pick_exp(g, 25, 50, 35)
        if e is None:
            continue
        ge = g[g.expiration == e]
        later10, later20 = sessions[i + 1:i + 11], sessions[i + 1:i + 21]
        if len(later20) < 15:
            continue
        calls, puts = ge[ge.type == "call"], ge[ge.type == "put"]
        k_atm = ge.strike.iloc[(ge.strike - s).abs().argsort().iloc[0]]
        c, p = calls[calls.strike == k_atm], puts[puts.strike == k_atm]
        if c.empty or p.empty:
            continue
        iv = float(np.nanmean([c.implied_volatility.iloc[0], p.implied_volatility.iloc[0]]))
        row = dict(d=d, vix=vx, cheap=bool(iv < rv.get(d, np.nan)), iv=iv)
        cost = float(c.ask.iloc[0] + p.ask.iloc[0])
        legs = [(e, float(k_atm), "call"), (e, float(k_atm), "put")]
        row["straddle_h10"] = run_leg_set(path, legs, cost, later10)
        row["straddle_h20"] = run_leg_set(path, legs, cost, later20)
        row["straddle_t50"] = run_leg_set(path, legs, cost, later20, target=0.5)
        for side, frame in (("put", puts), ("call", calls)):
            x = frame.iloc[(frame.delta.abs() - 0.30).abs().argsort()[:1]]
            if len(x) and x.ask.iloc[0] > 0:
                k = [(e, float(x.strike.iloc[0]), side)]
                row[f"{side}30_h20"] = run_leg_set(path, k, float(x.ask.iloc[0]), later20)
                row[f"{side}30_t100"] = run_leg_set(path, k, float(x.ask.iloc[0]), later20, target=1.0)
        rows.append(row)
    x = pd.DataFrame(rows)
    cols = ["straddle_h10", "straddle_h20", "straddle_t50", "put30_h20", "put30_t100", "call30_h20", "call30_t100"]

    def show(name, m):
        sub = x[m]
        cells = []
        for c_ in cols:
            v = sub[c_].dropna()
            cells.append(f"{v.mean():+.2f}/{(v > 0).mean():3.0%}" if len(v) else "   —   ")
        print(f"{name:22} n={len(sub):4d}  " + "  ".join(f"{c:>11}" for c in cells))

    print(f"{tk} {x.d.min():%Y-%m-%d} … {x.d.max():%Y-%m-%d}: avg P&L per $ premium / win rate, natural fills\n")
    print(" " * 30 + "  ".join(f"{c:>11}" for c in cols))
    show("all", x.d == x.d)
    for lo, hi in ((0, 15), (15, 20), (20, 30), (30, 99)):
        show(f"prior VIX {lo}–{hi}", (x.vix >= lo) & (x.vix < hi))
    show("cheap vol (IV < RV20)", x.cheap)
    show("rich vol (IV ≥ RV20)", ~x.cheap)
    show("cheap vol & VIX < 15", x.cheap & (x.vix < 15))
    yr = x.d.dt.year
    for y0, y1 in ((2008, 2012), (2013, 2019), (2020, 2025)):
        show(f"{y0}–{y1}", (yr >= y0) & (yr <= y1))
    t = pd.DataFrame(tail)
    t["year"] = t.d.dt.year
    print(f"\nrolling 10Δ ~60 DTE put, bought every 21 sessions, sold 21 sessions later "
          f"(1 contract; cost and P&L in $ per contract):")
    per = t.groupby("year").agg(rolls=("pnl", "size"), premium=("cost", lambda c: 100 * c.sum()),
                                pnl=("pnl", lambda p: 100 * p.sum()), spot=("spot", "mean"))
    per["pnl_pct_of_spy_notional"] = per.pnl / (per.spot * 100) * 100
    print(per.round(1).to_string())
    print(f"total: premium ${100 * t.cost.sum():,.0f}, P&L ${100 * t.pnl.sum():+,.0f}; "
          f"best roll ${100 * t.pnl.max():+,.0f} ({t.loc[t.pnl.idxmax(), 'd']:%Y-%m-%d})")


if __name__ == "__main__":
    main()
