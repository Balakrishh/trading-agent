"""same_day_entry_timing_study.py — fixed entry slots vs dynamic timing, and the day-extreme age.

Question (2026-12-07): both 14:00 trades lost on 12-07 while price sat just
above a day low set an hour earlier. (1) Does the age of the day's low (put) /
high (call) at entry sort winners from losers? (2) Would entering on a trigger
(a new day extreme or a large move, first time it appears) beat the fixed
11:00 / 12:30 / 14:00 slots? (3) Do denser fixed grids do as well?

Live rules throughout (SPY / QQQ / IWM, 0.68 % width, min debit 15 %, confirm
30 min ≥ 0.05 %, +50 % / −50 % at mid, 15:25 close, natural fills, one per
ticker, cap 2), on the intraday chain log (skill 69). research_credit_vol.md §20.

    PYTHONPATH=$PWD python scripts/research/same_day_entry_timing_study.py
"""
import sys
from pathlib import Path
from datetime import date, datetime, time as T, timedelta
sys.path.insert(0, str(Path(__file__).resolve().parent))
import same_day_confirm_strength_study as st
from trading_agent import same_day_momentum as sdm
from trading_agent.calendar_utils import session_close_et
r = st.r
r.FRAC = 1.0
REENTER = False
def mins(t): return t.hour * 60 + t.minute

def outcome(snaps, i0, side, last):
    t0, spot, q = snaps[i0]
    p = st.plan(q, spot, side)
    if p is None or any(k not in q for k, _ in p[0]): return None
    legs, w = p
    v0 = r.spread_value(q, legs)
    if v0 is None or not 0 < v0[1] < w: return None
    debit = v0[1]
    if debit < st.MIN_DEBIT_PCT * w: return "cheap"
    for t, s, qq in snaps[i0 + 1:]:
        v = r.spread_value(qq, legs, closing=True)
        if v is None: continue
        pm, pf = v[0] - debit, v[1] - debit
        if pm >= 0.5 * debit or -pm >= 0.5 * debit or t >= last:
            return dict(usd=100 * pf, debit=debit, t1=t)
    return None

def events(tk, fp, rule, start, end):
    d = date.fromisoformat(fp.stem.split("_")[1].split(".")[0])
    snaps = r.load_day(fp)
    if len(snaps) < 50: return []
    last = min(T(15, 25), (datetime.combine(d, session_close_et(d)) - timedelta(minutes=35)).time())
    ref = snaps[0][1]
    hi = lo = ref
    out, free_at = [], T(0, 0)
    for i, (t, spot, q) in enumerate(snaps):
        new_hi, new_lo = spot > hi, spot < lo
        hi, lo = max(hi, spot), min(lo, spot)
        if t < start or t > end or t >= last or t < free_at: continue
        side = sdm.direction(spot, ref)
        if side is None: continue
        hist = [[s[0].strftime("%H:%M:%S"), s[1]] for s in snaps[:i]]
        past = sdm.price_minutes_ago(hist, datetime.combine(d, t), 30, fallback=ref)
        if past is None: continue
        recent = (spot - past) / spot * 100 * (1 if side == "call" else -1)
        move = abs(spot - ref) / ref * 100
        fresh = new_lo if side == "put" else new_hi
        if not rule(move, recent, fresh): continue
        o = outcome(snaps, i, side, last)
        if o is None or o == "cheap": continue
        out.append(dict(tk=tk, d=d, et=t, side=side, recent=recent, cheap=False, **o))
        free_at = o["t1"]
        if not REENTER: break
    return out

def walk_events(evs):
    taken, busy = [], {}
    for e in sorted(evs, key=lambda e: (e["d"], e["et"], st.TICKERS.index(e["tk"]))):
        open_now = [tk for tk, (dd, t1) in busy.items() if dd == e["d"] and t1 > e["et"]]
        if e["tk"] in open_now or len(open_now) >= st.CAP: continue
        taken.append(e); busy[e["tk"]] = (e["d"], e["t1"])
    return taken



def extreme_age(slots, files):
    by = {}
    for tk, fp in files:
        by[(tk, fp.stem.split("_")[1][:10])] = fp
    for s in slots:
        snaps = r.load_day(by[(s["tk"], s["d"].isoformat())])
        pre = [(t, p) for t, p, _ in snaps if t < s["et"]]
        t_ext, _ = (min if s["side"] == "put" else max)(pre, key=lambda x: x[1])
        s["age"] = mins(s["et"]) - mins(t_ext)


def main():
    global REENTER
    files = [(tk, fp) for tk in st.TICKERS for fp in r.day_files(tk)]
    slots = [s for tk, fp in files for s in st.day_slots(tk, fp)]
    live = lambda s: s["recent"] > 0.05
    fixed = st.walk(slots, live)
    print("1. Fixed slots, by slot and by age of the day extreme at entry:")
    for et in st.SLOTS:
        st.show(f"slot {et.strftime('%H:%M')}", [x for x in fixed if x["et"] == et])
    st.show("ALL (live)", fixed)
    extreme_age(slots, files)
    for n in (30, 45, 60, 90):
        st.show(f"skip extreme older than {n} min", st.walk(slots, lambda s, n=n: live(s) and s["age"] <= n))
    for lo, hi in ((-1, 15), (15, 30), (30, 60), (60, 999)):
        st.show(f"age {lo + 1}..{hi} min", [x for x in fixed if lo < x["age"] <= hi])

    print("\n2. Dynamic triggers (first time per ticker-day unless re-entry), cap 2:")
    rules = (("new extreme, move>=0.25%", lambda mv, rc, fr: mv >= 0.25 and rc >= 0.05 and fr),
             ("new extreme, move>=0.50%", lambda mv, rc, fr: mv >= 0.50 and rc >= 0.05 and fr),
             ("any, move>=0.25% rec>=.05", lambda mv, rc, fr: mv >= 0.25 and rc >= 0.05),
             ("any, rec>=.05 (slot rule)", lambda mv, rc, fr: rc >= 0.05))
    for start in (T(10, 0), T(10, 30), T(11, 0)):
        for name, rule in rules:
            st.show(f"from {start.strftime('%H:%M')} {name}",
                    walk_events([e for tk, fp in files for e in events(tk, fp, rule, start, T(14, 30))]))
    REENTER = True
    for name, rule in rules[:1] + rules[2:3]:
        st.show(f"re-entry from 10:00 {name}",
                walk_events([e for tk, fp in files for e in events(tk, fp, rule, T(10, 0), T(14, 30))]))
    REENTER = False

    print("\n3. Fixed grids (halves split by day):")
    grids = {"live 11:00/12:30/14:00": (T(11, 0), T(12, 30), T(14, 0)),
             "11:00/12:30 only": (T(11, 0), T(12, 30)),
             "hourly 11-14": (T(11, 0), T(12, 0), T(13, 0), T(14, 0)),
             "every 30 min 11-14": tuple(T(h, m) for h in range(11, 15) for m in (0, 30) if (h, m) <= (14, 0)),
             "every 30 min 10:30-14": tuple(T(h, m) for h in range(10, 15) for m in (0, 30)
                                            if (10, 30) <= (h, m) <= (14, 0))}
    keep = st.SLOTS
    for name, g in grids.items():
        st.SLOTS = g
        sl = [s for tk, fp in files for s in st.day_slots(tk, fp)]
        tk = st.walk(sl, live)
        ds = sorted({s["d"] for s in sl})
        mid = ds[len(ds) // 2]
        st.show(name, tk)
        st.show("   first half", [x for x in tk if x["d"] < mid])
        st.show("   second half", [x for x in tk if x["d"] >= mid])
    st.SLOTS = keep


if __name__ == "__main__":
    main()
