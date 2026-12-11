"""same_day_exit_gate_checks.py — external-feedback checks on the same-day rules (2026-12-11).

Replays the live slot rules (SPY / QQQ / IWM, 11:00 / 12:30 / 14:00, 0.68 % width,
min debit 15 %, 30-min confirm > 0.05 %, one per ticker, cap 2, natural fills) on the
intraday chain log and compares, on the same trades:
  A/B exits — live ±50 % at mid; stop only after 2 / 3 consecutive snapshots at −50 %;
              trails armed at +50 %; no target (hold to 15:25 with the stop);
              what stopped trades and target hits did afterwards.
  D gates   — move since 09:35 ≥ 0.15 / 0.25 / 0.35 %; spot on the trade's side of the
              time-weighted average price since 09:35 (no volume in the log, so no VWAP).
research_credit_vol.md §21.

    PYTHONPATH=$PWD python scripts/research/same_day_exit_gate_checks.py
"""
import sys
from pathlib import Path
from datetime import date, datetime, time as T, timedelta
sys.path.insert(0, str(Path(__file__).resolve().parent))
import same_day_confirm_strength_study as st
from trading_agent import same_day_momentum as sdm
from trading_agent.calendar_utils import session_close_et
r = st.r; r.FRAC = 1.0

def sim(snaps, i0, legs, debit, last, stop_n=1, trail=None):
    """stop_n: consecutive snapshots at <= -50% needed. trail=(arm, giveback, floor)."""
    below, peak, path = 0, 0.0, []
    for t, s, qq in snaps[i0 + 1:]:
        v = r.spread_value(qq, legs, closing=True)
        if v is None: continue
        pm, pf = (v[0] - debit) / debit, v[1] - debit
        path.append(pm); peak = max(peak, pm)
        below = below + 1 if pm <= -0.5 else 0
        if t >= last: return 100 * pf, "close", path, t
        if below >= stop_n: return 100 * pf, "stop", path, t
        if trail is None:
            if pm >= 0.5: return 100 * pf, "target", path, t
        else:
            arm, gb, floor = trail
            if peak >= arm and (pm <= peak - gb or pm <= floor): return 100 * pf, "trail", path, t
    return None

rows = []
for tk in st.TICKERS:
    for fp in r.day_files(tk):
        d = date.fromisoformat(fp.stem.split("_")[1].split(".")[0])
        snaps = r.load_day(fp)
        if len(snaps) < 50: continue
        last = min(T(15, 25), (datetime.combine(d, session_close_et(d)) - timedelta(minutes=35)).time())
        ref = snaps[0][1]
        for et in st.SLOTS:
            i0 = next((i for i, s in enumerate(snaps) if s[0] >= et), None)
            if i0 is None or et >= last: continue
            t0, spot, q = snaps[i0]
            side = sdm.direction(spot, ref)
            hist = [[s[0].strftime("%H:%M:%S"), s[1]] for s in snaps[:i0]]
            past = sdm.price_minutes_ago(hist, datetime.combine(d, t0), 30, fallback=ref)
            if side is None or past is None: continue
            p = st.plan(q, spot, side)
            if p is None or any(k not in q for k, _ in p[0]): continue
            legs, w = p
            v0 = r.spread_value(q, legs)
            if v0 is None or not 0 < v0[1] < w: continue
            debit = v0[1]
            twap = sum(s[1] for s in snaps[:i0 + 1]) / (i0 + 1)
            sgn = 1 if side == "call" else -1
            base = dict(tk=tk, d=d, et=et, side=side, debit=debit, w=w, cheap=debit < 0.15 * w,
                        recent=(spot - past) / spot * 100 * sgn, since_open=abs(spot - ref) / spot * 100,
                        twap_ok=sgn * (spot - twap) > 0)
            for name, kw in (("live", {}), ("stop2", dict(stop_n=2)), ("stop3", dict(stop_n=3)),
                             ("trail50_20_30", dict(trail=(0.5, 0.2, 0.3))),
                             ("trail50_15_35", dict(trail=(0.5, 0.15, 0.35))),
                             ("trail50_40_floor50", dict(trail=(0.5, 0.4, 0.5))),
                             ("no_target", dict(trail=(99, 0, -9)))):
                o = sim(snaps, i0, legs, debit, last, **kw)
                if o: base[name] = o
            if "live" in base:
                base["usd"], base["why"], _, base["t1"] = base["live"]
                full = []
                for tt, ss, qq in snaps[i0 + 1:]:
                    v = r.spread_value(qq, legs, closing=False)
                    if v is not None and tt <= last: full.append(((v[0] - debit) / debit, tt))
                base["path"] = [x for x, _ in full]; base["ptimes"] = [y for _, y in full]
                rows.append(base)

live_ok = lambda s: s["recent"] > 0.05
def taken(keep): return st.walk(rows, lambda s: live_ok(s) and keep(s))
base = taken(lambda s: True)
print(f"live-rule trades: {len(base)}")
def show_variant(name, xs, label=None):
    xs = [dict(x, usd=x[name][0]) for x in xs if name in x]
    st.show(label or name, xs)
print("\nA/B. exits on the same live trades:")
for n in ("live", "stop2", "stop3", "trail50_20_30", "trail50_15_35", "trail50_40_floor50", "no_target"): show_variant(n, base)
ds = sorted({x["d"] for x in base}); mid = ds[len(ds)//2]
for n in ("live", "trail50_40_floor50", "no_target"):
    show_variant(n, [x for x in base if x["d"] < mid], n + " 1st half"); show_variant(n, [x for x in base if x["d"] >= mid], n + " 2nd half")
stops = [x for x in base if x["why"] == "stop"]
def after(x, i): return [p for p, tt in zip(x["path"], x["ptimes"]) if tt > x["t1"]] or [None]
print(f"\nstops: {len(stops)}; after the stop, mid later back to 0%: {sum(1 for x in stops if (max(after(x,0)) or -9) >= 0)}, to +50%: {sum(1 for x in stops if (max(after(x,0)) or -9) >= 0.5)}")
tg = [x for x in base if x["why"] == "target"]
pk = [max(x["path"]) for x in tg]; endv = [x["path"][-1] for x in tg]
print(f"targets: {len(tg)}; best mid before 15:25 >=+100%: {sum(p>=1.0 for p in pk)}, >=+150%: {sum(p>=1.5 for p in pk)}; still >= +50% at 15:25: {sum(e>=0.5 for e in endv)}; below 0 at 15:25: {sum(e<0 for e in endv)}")
print("\nD. extra entry gates (live exits):")
st.show("live", base)
for th in (0.15, 0.25, 0.35):
    st.show(f"since-open move >= {th:.2f}%", taken(lambda s, th=th: s["since_open"] >= th))
st.show("spot on the right side of TWAP", taken(lambda s: s["twap_ok"]))
print("  share of live trades already past 0.15%:", f"{sum(x['since_open']>=0.15 for x in base)}/{len(base)}",
      " TWAP-aligned:", f"{sum(x['twap_ok'] for x in base)}/{len(base)}")
