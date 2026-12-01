"""same_day_wall_study.py — same-day momentum trades vs the dealer-gamma wall (skills 68, 72).

Replays the confirmed momentum debit at the paper slots (11:00 / 12:30 /
14:00) on the logged 0DTE SPY quotes, natural fills, ±50 % exits, forced
close min(15:25, close − 35 min), and splits the P&L by the room from the
entry to the prior session's call wall (calls) or put wall (puts) from
trade_journal/gamma_exposure.jsonl (rows from 2026-10-28). The live agent
records the same ``gamma_wall_room`` on every slot row from 2026-12-01.
research_credit_vol.md §16.

    PYTHONPATH=$PWD python scripts/research/same_day_wall_study.py [trade_journal/gamma_exposure.jsonl]
"""
import sys, json
from datetime import time as dtime, datetime, timedelta, date
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/research")
import same_day_replay as r
from trading_agent.calendar_utils import session_close_et
r.FRAC = 1.0
g = {}
for l in open(sys.argv[1] if len(sys.argv) > 1 else "trade_journal/gamma_exposure.jsonl"):
    x = json.loads(l)
    if x.get("ticker") == "SPY": g[x["date"]] = x
gd = sorted(g)
def run(snaps, i0, legs, last):
    v0 = r.spread_value(snaps[i0][2], legs)
    if v0 is None: return None
    debit = v0[1]
    if not 0 < debit < 5: return None
    for t, s, q in snaps[i0 + 1:]:
        v = r.spread_value(q, legs, closing=True)
        if v is None: continue
        pm, pf = v[0] - debit, v[1] - debit
        if abs(pm) >= 0.5 * debit or t >= last: return 100 * pf
    return None
out = []
for fp in r.day_files("SPY"):
    d = date.fromisoformat(fp.stem.split("_")[1].split(".")[0])
    prior = [k for k in gd if k < d.isoformat()]
    if not prior: continue
    w = g[prior[-1]]
    snaps = r.load_day(fp)
    if len(snaps) < 50: continue
    last = min(dtime(15, 25), (datetime.combine(d, session_close_et(d)) - timedelta(minutes=35)).time())
    ref = snaps[0][1]
    for et in (dtime(11, 0), dtime(12, 30), dtime(14, 0)):
        i0 = next((i for i, s in enumerate(snaps) if s[0] >= et), None)
        if i0 is None or et >= last: continue
        t0, spot, q = snaps[i0]
        t30 = (datetime.combine(d, t0) - timedelta(minutes=30)).time()
        j = max((i for i, s in enumerate(snaps[:i0]) if s[0] <= t30), default=0)
        move, recent = spot - ref, spot - snaps[j][1]
        if (move > 0) != (recent > 0): continue
        plan = r.build("momentum debit", q, spot, move)
        if not plan or any(k not in q for k, _ in plan[1]): continue
        usd = run(snaps, i0, plan[1], last)
        if usd is None: continue
        wall = w["call_wall"] if move > 0 else w["put_wall"]
        room = (wall - spot) if move > 0 else (spot - wall)
        out.append((d, et, "call" if move > 0 else "put", round(spot, 2), wall, round(room, 2), round(usd)))
for o in out: print(*o)
a = np.array([o[6] for o in out]); rm = np.array([o[5] for o in out])
for name, m in (("wall ahead within $3", (rm > 0) & (rm <= 3)), ("wall ahead > $3", rm > 3), ("already through the wall", rm <= 0)):
    print(f"{name:26} n={m.sum():2d}  avg ${a[m].mean() if m.any() else 0:+.0f}  win {np.mean(a[m] > 0) if m.any() else 0:.0%}")
