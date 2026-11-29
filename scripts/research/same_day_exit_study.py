"""same_day_exit_study.py — target / trailing exits for the confirmed same-day trades (skill 72).

Replays the momentum debit on the logged 0DTE chains, only on slots that pass the 30-minute
confirmation, at natural fills with a 50 % stop, under fixed targets and trailing exits.
research_credit_vol.md §13.

    PYTHONPATH=$PWD python scripts/research/same_day_exit_study.py [--ticker QQQ]
"""
import sys
from datetime import time as dtime, datetime, timedelta, date
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/research")
import same_day_replay as r
import argparse
_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument("--ticker", default="SPY")
TICKER = _ap.parse_args().ticker.upper()
from trading_agent.calendar_utils import session_close_et
from trading_agent import same_day_momentum as sdm
r.FRAC = 1.0
def run(snaps, i0, legs, last, rule):
    v0 = r.spread_value(snaps[i0][2], legs)
    if v0 is None: return None
    debit = v0[1]
    if not 0 < debit < 5: return None
    peak = 0.0
    for t, s, q in snaps[i0 + 1:]:
        v = r.spread_value(q, legs, closing=True)
        if v is None: continue
        pm, pf = (v[0] - debit) / debit, v[1] - debit
        peak = max(peak, pm)
        kind, a, b, stop = rule
        hit = -pm >= stop or t >= last
        if kind == "fixed": hit |= pm >= a
        if kind == "trail": hit |= peak >= a and pm <= peak - b
        if kind == "trail_floor": hit |= (peak >= a and pm <= peak - b) or (peak >= a and pm <= a * 0.5)
        if hit: return 100 * pf, pf / debit
    return None
RULES = {"fixed 50% (live)": ("fixed", 0.5, 0, 0.5), "fixed 80%": ("fixed", 0.8, 0, 0.5),
         "no target": ("fixed", 99, 0, 0.5),
         "trail: arm +30%, give back 20pt": ("trail", 0.3, 0.2, 0.5),
         "trail: arm +50%, give back 25pt": ("trail", 0.5, 0.25, 0.5),
         "trail: arm +50%, give back 35pt": ("trail", 0.5, 0.35, 0.5),
         "trail: arm +80%, give back 30pt": ("trail", 0.8, 0.3, 0.5)}
res = {k: [] for k in RULES}
for fp in r.day_files(TICKER):
    d = date.fromisoformat(fp.stem.split("_")[1].split(".")[0])
    snaps = r.load_day(fp)
    if len(snaps) < 50: continue
    last = min(dtime(15, 25), (datetime.combine(d, session_close_et(d)) - timedelta(minutes=35)).time())
    ref = snaps[0][1]
    for et in r.ENTRY_TIMES:
        if et >= last: continue
        i0 = next((i for i, s in enumerate(snaps) if s[0] >= et), None)
        if i0 is None: continue
        t0, spot, q = snaps[i0]
        hist = [[s[0].strftime("%H:%M:%S"), s[1]] for s in snaps[:i0]]
        past = sdm.price_minutes_ago(hist, datetime.combine(d, t0), 30, fallback=ref)
        side = sdm.direction(spot, ref)
        if not sdm.confirmed(side, spot, past): continue
        plan = r.build("momentum debit", q, spot, spot - ref)
        if not plan or any(k not in q for k, _ in plan[1]): continue
        for k, rule in RULES.items():
            x = run(snaps, i0, plan[1], last, rule)
            if x: res[k].append((d, x))
for k, xs in res.items():
    u = np.array([x[1][0] for x in xs]); p = np.array([x[1][1] for x in xs])
    h1 = [x[1][1] for x in xs if x[0] < date(2026, 11, 19)]; h2 = [x[1][1] for x in xs if x[0] >= date(2026, 11, 19)]
    print(f"{k:34} n={len(u)} win={np.mean(u>0):4.0%} avg/$={p.mean():+.3f} total=${u.sum():+5.0f}  halves {np.mean(h1):+.3f} / {np.mean(h2):+.3f}")
