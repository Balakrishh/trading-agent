"""first_half_hour_study.py — does SPY's first 30 minutes predict the rest of the day? (skill 72)

SPY 30-minute bars 2016 … today from Alpaca (SIP, split / dividend adjusted),
regular hours. Per session: open, the 10:00 price (close of the 09:30 bar),
the close, the prior close; split by the first-30-minute direction, its
size, period and prior VIX. The same-day debit buys at the slot price, so the
column that matters is close < 10:00, not close < open.
research_credit_vol.md §15.

    PYTHONPATH=$PWD python scripts/research/first_half_hour_study.py [--cache spy30.parquet]
"""
import argparse
import bisect
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--cache", default=str(Path.home() / "data/research/spy_30min.parquet"))
args = ap.parse_args()
cache = Path(args.cache).expanduser()
if not cache.exists():
    from dotenv import load_dotenv
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.data.enums import DataFeed, Adjustment
    load_dotenv(".env")
    c = StockHistoricalDataClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    req = StockBarsRequest(symbol_or_symbols="SPY", timeframe=TimeFrame(30, TimeFrameUnit.Minute),
                           start=datetime(2016, 1, 1), feed=DataFeed.SIP, adjustment=Adjustment.ALL)
    cache.parent.mkdir(parents=True, exist_ok=True)
    c.get_stock_bars(req).df.reset_index().to_parquet(cache)
df = pd.read_parquet(cache)
df["t"] = df.timestamp.dt.tz_convert("America/New_York")
df = df[(df.t.dt.time >= pd.Timestamp("09:30").time()) & (df.t.dt.time < pd.Timestamp("16:00").time())].copy()
df["d"] = df.t.dt.date
rows = []
for d, g in df.groupby("d"):
    g = g.sort_values("t")
    if g.t.iloc[0].time() != pd.Timestamp("09:30").time() or len(g) < 7: continue
    o, p10 = g.open.iloc[0], g.close.iloc[0]
    rest = g.iloc[1:]
    c = g.close.iloc[-1]
    # first touch from 10:00: down 0.3% vs up 0.3% (bar-level; same-bar both -> ambiguous)
    first = None
    for _, b in rest.iterrows():
        dn, up = b.low <= p10 * 0.997, b.high >= p10 * 1.003
        if dn and up: first = "both"; break
        if dn: first = "down"; break
        if up: first = "up"; break
    rows.append(dict(d=d, o=o, p10=p10, c=c, first=first, full=len(g) >= 13))
x = pd.DataFrame(rows)
x["prev"] = x.c.shift(1)
x = x.dropna()
x["r30"] = x.p10 / x.o - 1
x["rest"] = x.c / x.p10 - 1
def show(name, m):
    s = x[m]
    print(f"{name:44} n={len(s):4d}  close<10:00 {np.mean(s.c < s.p10):4.0%}  close<open {np.mean(s.c < s.o):4.0%}  "
          f"close<prev {np.mean(s.c < s.prev):4.0%}  10:00→close avg {s.rest.mean()*100:+.2f}%  "
          f"first 0.3% move down {np.mean(s['first']=='down') / max(1e-9, np.mean(s['first'].isin(['down','up']))):4.0%}")
print(f"SPY {x.d.min()} … {x.d.max()}, {len(x)} sessions\n")
show("all days", x.r30 == x.r30)
show("first 30 min UP", x.r30 > 0)
show("first 30 min DOWN", x.r30 < 0)
show("DOWN and below prior close at 10:00", (x.r30 < 0) & (x.p10 < x.prev))
show("DOWN but above prior close at 10:00", (x.r30 < 0) & (x.p10 >= x.prev))
for lo, hi in ((0, .002), (.002, .005), (.005, .01), (.01, 1)):
    show(f"DOWN {lo*100:.1f}–{hi*100:.1f}% in first 30 min", (-x.r30 > lo) & (-x.r30 <= hi))
print()
yr = pd.to_datetime(x.d).dt.year
for y0, y1 in ((2016, 2019), (2020, 2022), (2023, 2026)):
    show(f"DOWN, {y0}–{y1}", (x.r30 < 0) & (yr >= y0) & (yr <= y1))
import yfinance as yf
v = yf.download("^VIX", start="2015-12-01", progress=False, auto_adjust=False)["Close"]["^VIX"]
v = {k.date(): float(z) for k, z in v.items()}
vd = sorted(v)
x["vix"] = [v[vd[bisect.bisect_left(vd, d) - 1]] for d in x.d]
print()
for lo, hi in ((0, 18), (18, 25), (25, 99)):
    show(f"DOWN, prior VIX {lo}–{hi}", (x.r30 < 0) & (x.vix >= lo) & (x.vix < hi))
    show(f"UP,   prior VIX {lo}–{hi}", (x.r30 > 0) & (x.vix >= lo) & (x.vix < hi))
