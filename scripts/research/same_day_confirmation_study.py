"""same_day_confirmation_study.py — entry filters for the same-day momentum debit (skill 72).

Replays the 0DTE momentum debit (SPY by default, ``--ticker``) on the agent's intraday chain log
(skill 69) at natural fills with the live exits (target / stop 50 % of the
debit, forced close min(15:25, close − 35 min)) and splits the trades by
candidate filters: size of the move since 09:35, whether the last 30
minutes moved the same way, distance from the day's extreme, slot; then by
prior-VIX regime and sample half. Ends with a parity check: the live
helpers (``same_day_momentum.price_minutes_ago`` / ``confirmed``) must give
the study's agree / disagree on every slot. research_credit_vol.md §12.

    PYTHONPATH=$PWD python scripts/research/same_day_confirmation_study.py [--ticker QQQ]
"""
import sys
from datetime import time as dtime, datetime, timedelta, date
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import same_day_replay as r
import argparse
_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument("--ticker", default="SPY")
TICKER = _ap.parse_args().ticker.upper()
from trading_agent.calendar_utils import session_close_et
r.FRAC = 1.0
def run(snaps, i0, legs, last, tgt=0.5, stp=0.5):
    v0 = r.spread_value(snaps[i0][2], legs)
    if v0 is None: return None
    debit = v0[1]
    if not 0 < debit < 5: return None
    for t, s, q in snaps[i0 + 1:]:
        v = r.spread_value(q, legs, closing=True)
        if v is None: continue
        pm, pf = v[0] - debit, v[1] - debit
        if pm >= tgt * debit or -pm >= stp * debit or t >= last:
            return 100 * pf, pf / debit
    return None
trades = []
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
        # 30-min-ago price
        t30 = (datetime.combine(d, t0) - timedelta(minutes=30)).time()
        j = max((i for i, s in enumerate(snaps[:i0]) if s[0] <= t30), default=0)
        move = spot - ref; recent = spot - snaps[j][1]
        hi = max(s[1] for s in snaps[:i0 + 1]); lo = min(s[1] for s in snaps[:i0 + 1])
        pos = (spot - lo) / (hi - lo) if hi > lo else 0.5
        plan = r.build("momentum debit", q, spot, move)
        if not plan or any(k not in q for k, _ in plan[1]): continue
        x = run(snaps, i0, plan[1], last)
        if x: trades.append(dict(d=d, et=et, move=move / ref * 100, agree=(move > 0) == (recent > 0),
                                 ext=pos if move > 0 else 1 - pos, usd=x[0], p=x[1]))
def show(name, xs):
    if not xs: print(f"{name:34} n=0"); return
    u = np.array([x["usd"] for x in xs]); days = {}
    for x in xs: days[x["d"]] = days.get(x["d"], 0) + x["usd"]
    print(f"{name:34} n={len(u):2d} win={np.mean(u>0):4.0%} avg/$={np.mean([x['p'] for x in xs]):+.3f} total=${u.sum():+6.0f} days+ {sum(v>0 for v in days.values())}/{len(days)}")
show("baseline (all)", trades)
for th in (0.2, 0.4, 0.6):
    show(f"|move since 09:35| >= {th}%", [x for x in trades if abs(x["move"]) >= th])
    show(f"|move since 09:35| <  {th}%", [x for x in trades if abs(x["move"]) < th])
show("last 30 min agrees with move", [x for x in trades if x["agree"]])
show("last 30 min disagrees", [x for x in trades if not x["agree"]])
show("price near day extreme (>=0.8)", [x for x in trades if x["ext"] >= 0.8])
show("price off the extreme (<0.8)", [x for x in trades if x["ext"] < 0.8])
for et in r.ENTRY_TIMES: show(f"slot {et}", [x for x in trades if x["et"] == et])
import yfinance as yf
vix = yf.download("^VIX", period="3mo", progress=False, auto_adjust=False)["Close"]["^VIX"]
vix = {k.date(): float(v) for k, v in vix.items()}
pv = lambda d: vix[max(k for k in vix if k < d)]
print("--- by regime")
for hi in (True, False):
    b = [x for x in trades if (pv(x["d"]) >= 25) == hi]
    tag = "VIX>=25" if hi else "VIX<25 "
    show(f"{tag} all", b); show(f"{tag} agree", [x for x in b if x["agree"]]); show(f"{tag} disagree", [x for x in b if not x["agree"]])
print("--- first half / second half of the sample")
ds = sorted({x["d"] for x in trades}); mid = ds[len(ds)//2]
for name, f in (("Nov 9-18", lambda x: x["d"] < mid), ("Nov 19-27", lambda x: x["d"] >= mid)):
    b = [x for x in trades if f(x)]
    show(f"{name} agree", [x for x in b if x["agree"]]); show(f"{name} disagree", [x for x in b if not x["agree"]])
print("--- live trades this week")
for x in trades:
    if x["d"] >= date(2026, 11, 25): print(x["d"], x["et"], "agree" if x["agree"] else "DISAGREE", f"${x['usd']:+.0f}")
print("--- parity: live helpers vs study")
from trading_agent import same_day_momentum as sdm
mism = 0; n = 0
for fp in r.day_files(TICKER):
    d = date.fromisoformat(fp.stem.split("_")[1].split(".")[0])
    snaps = r.load_day(fp)
    if len(snaps) < 50: continue
    ref = snaps[0][1]
    for et in r.ENTRY_TIMES:
        i0 = next((i for i, s in enumerate(snaps) if s[0] >= et), None)
        if i0 is None: continue
        t0, spot, q = snaps[i0]
        hist = [[s[0].strftime("%H:%M:%S"), s[1]] for s in snaps[:i0]]
        past = sdm.price_minutes_ago(hist, datetime.combine(d, t0), 30, fallback=ref)
        side = sdm.direction(spot, ref)
        live = sdm.confirmed(side, spot, past)
        t30 = (datetime.combine(d, t0) - timedelta(minutes=30)).time()
        j = max((i for i, s in enumerate(snaps[:i0]) if s[0] <= t30), default=0)
        study = (spot - ref > 0) == (spot - snaps[j][1] > 0)
        n += 1
        if live != study:
            mism += 1; print("mismatch", d, et, live, study, spot, snaps[j][1], past)
print(f"slots {n}, mismatches {mism}")
