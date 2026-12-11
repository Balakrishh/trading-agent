"""same_day_confirm_strength_study.py — does the 30-minute confirmation need a minimum size?

Question (2026-12-06): the live confirmation (skill 72, research_credit_vol.md
§12) only asks that the last 30 minutes moved the same way as the move since
09:35. On 12-04 both 11:00 losers "confirmed" on a 0.03–0.04 % move while
the 12:30 winners moved 0.24–0.38 %. Would a minimum recent move help?

Replays the live rules on the agent's intraday chain log (skill 69):
SPY / QQQ / IWM, slots 11:00 / 12:30 / 14:00, reference = first snapshot
from 09:35, implied spot from put–call parity (as live), long strike nearest
spot, short at 0.68 % of spot, skip a debit < 15 % of the width, one position
per ticker, at most 2 open across tickers (SPY → QQQ → IWM order), exits
judged at mid (+50 % / −50 % of the debit, forced close 15:25), fills at
natural (``--frac 1``) or halfway (``--frac 0.5``). The recent price comes
from the live helper ``same_day_momentum.price_minutes_ago``. A filtered
slot frees its cap place for the next ticker, as live. Ends with a
trade-by-trade reconciliation against the live journal. research_credit_vol.md §19.

    PYTHONPATH=$PWD python scripts/research/same_day_confirm_strength_study.py [--frac 0.5] \
        [--journal ~/Documents/trading-agent/trade_journal/signals_live.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import same_day_replay as r  # noqa: E402
from trading_agent import same_day_momentum as sdm  # noqa: E402
from trading_agent.calendar_utils import session_close_et  # noqa: E402

TICKERS = ("SPY", "QQQ", "IWM")
SLOTS = (dtime(11, 0), dtime(12, 30), dtime(14, 0))
WIDTH_PCT, MIN_DEBIT_PCT, TGT, STP, CAP = 0.0068, 0.15, 0.50, 0.50, 2
THRESHOLDS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
JOURNAL = Path("trade_journal/signals_live.jsonl")


def plan(q, spot, side):
    opt = "C" if side == "call" else "P"
    sign = 1 if opt == "C" else -1
    ks = sorted(k for (o, k) in q if o == opt)
    if not ks:
        return None
    k = min(ks, key=lambda x: abs(x - spot))
    outs = [x for x in ks if sign * (x - k) > 0]
    if not outs:
        return None
    far = min(outs, key=lambda x: abs(x - (k + sign * spot * WIDTH_PCT)))
    return [((opt, k), +1), ((opt, far), -1)], abs(far - k)


def day_slots(tk, fp):
    """Every slot of one ticker-day: entry facts + the outcome if taken."""
    d = date.fromisoformat(fp.stem.split("_")[1].split(".")[0])
    snaps = r.load_day(fp)
    if len(snaps) < 50:
        return []
    last = min(dtime(15, 25), (datetime.combine(d, session_close_et(d)) - timedelta(minutes=35)).time())
    ref = snaps[0][1]
    out = []
    for et in SLOTS:
        if et >= last:
            continue
        i0 = next((i for i, s in enumerate(snaps) if s[0] >= et), None)
        if i0 is None or (snaps[i0][0].hour * 60 + snaps[i0][0].minute) - (et.hour * 60 + et.minute) > 20:
            continue
        t0, spot, q = snaps[i0]
        side = sdm.direction(spot, ref)
        hist = [[s[0].strftime("%H:%M:%S"), s[1]] for s in snaps[:i0]]
        past = sdm.price_minutes_ago(hist, datetime.combine(d, t0), 30, fallback=ref)
        if side is None or past is None:
            continue
        recent = (spot - past) / spot * 100 * (1 if side == "call" else -1)    # + = agrees
        p = plan(q, spot, side)
        if p is None or any(k not in q for k, _ in p[0]):
            continue
        legs, w = p
        v0 = r.spread_value(q, legs)
        if v0 is None or not 0 < v0[1] < w:
            continue
        debit = v0[1]
        res = None
        for t, s, qq in snaps[i0 + 1:]:
            v = r.spread_value(qq, legs, closing=True)
            if v is None:
                continue
            pm, pf = v[0] - debit, v[1] - debit
            if pm >= TGT * debit or -pm >= STP * debit or t >= last:
                res = (100 * pf, pf / debit, t, "target" if pm >= TGT * debit else
                       "stop" if -pm >= STP * debit else "close")
                break
        if res is None:
            continue
        out.append(dict(tk=tk, d=d, et=et, side=side, recent=recent,
                        since_open=abs(spot - ref) / spot * 100, debit=debit, w=w,
                        cheap=debit < MIN_DEBIT_PCT * w, usd=res[0], per=res[1], t1=res[2], why=res[3]))
    return out


def walk(slots, keep):
    """Live sequencing: per slot time, tickers in order; one position per
    ticker; at most CAP open; a filtered or cheap slot is skipped."""
    taken, busy = [], {}
    for (d, et) in sorted({(s["d"], s["et"]) for s in slots}):
        open_now = [tk for tk, (dd, t1) in busy.items() if dd == d and t1 > et]
        for s in sorted((s for s in slots if s["d"] == d and s["et"] == et),
                        key=lambda s: TICKERS.index(s["tk"])):
            if s["tk"] in open_now or len(open_now) >= CAP or s["cheap"] or not keep(s):
                continue
            taken.append(s)
            open_now.append(s["tk"])
            busy[s["tk"]] = (d, s["t1"])
    return taken


def show(name, xs):
    if not xs:
        print(f"  {name:30} n= 0")
        return
    usd = [x["usd"] for x in xs]
    risk = sum(100 * x["debit"] for x in xs)
    days = {}
    for x in xs:
        days[x["d"]] = days.get(x["d"], 0) + x["usd"]
    print(f"  {name:30} n={len(xs):2d} win {sum(u > 0 for u in usd) / len(xs):4.0%}  "
          f"per $ {sum(usd) / risk:+.3f}  total ${sum(usd):+6.0f}  worst ${min(usd):+5.0f}  "
          f"days+ {sum(v > 0 for v in days.values())}/{len(days)}")


def live_rows(journal: Path):
    rows = []
    if not journal.exists():
        return rows
    for line in journal.open():
        if '"same_day_momentum"' not in line or '"slot"' not in line:
            continue
        x = json.loads(line)
        s = x.get("raw_signal") or {}
        if x.get("action") in ("submitted", "rejected", "skipped_same_day") and s.get("price_confirm_ago"):
            rows.append(x)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frac", type=float, default=1.0, help="fill: 1 = natural, 0.5 = halfway")
    ap.add_argument("--journal", default=str(JOURNAL), help="the live signals journal")
    args = ap.parse_args()
    r.FRAC = args.frac
    slots = [s for tk in TICKERS for fp in r.day_files(tk) for s in day_slots(tk, fp)]
    counts = ", ".join(f"{tk} {sum(s['tk'] == tk for s in slots)}" for tk in TICKERS)
    print(f"slots {len(slots)} ({counts}), "
          f"fills {'natural' if args.frac == 1 else f'{args.frac:g} of the way to natural'}")

    print("\n1. Every slot on its own (no cap, no one-per-ticker), by recent move (+ = agrees):")
    alls = [s for s in slots if not s["cheap"]]
    for lo, hi in ((-9, 0), (0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 9)):
        show(f"recent {lo:+.2f}..{hi:+.2f} %", [s for s in alls if lo < s["recent"] <= hi])

    print("\n2. Live sequencing (one per ticker, cap 2), minimum recent move:")
    for th in THRESHOLDS:
        show(f"recent > {th:.2f} %", walk(slots, lambda s, th=th: s["recent"] > th))
    print("   by sample half (days):")
    ds = sorted({s["d"] for s in slots})
    mid = ds[len(ds) // 2]
    for name, f in ((f"before {mid}", lambda s: s["d"] < mid), (f"from {mid}", lambda s: s["d"] >= mid)):
        part = [s for s in slots if f(s)]
        for th in (0.0, 0.10):
            show(f"{name}, > {th:.2f} %", walk(part, lambda s, th=th: s["recent"] > th))
    print("   by ticker (> 0 vs > 0.10 %):")
    for tk in TICKERS:
        part = [s for s in slots if s["tk"] == tk]
        for th in (0.0, 0.10):
            show(f"{tk} > {th:.2f} %", walk(part, lambda s, th=th: s["recent"] > th))
    print("   only the SPY days with QQQ / IWM data (from 11-25):")
    part = [s for s in slots if s["d"] >= date(2026, 11, 25)]
    for th in (0.0, 0.10):
        show(f"11-25+ > {th:.2f} %", walk(part, lambda s, th=th: s["recent"] > th))

    print("\n3. Recent move relative to the move since 09:35 (agreeing slots):")
    base = walk(slots, lambda s: s["recent"] > 0)
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 9)):
        show(f"recent / since-open {lo:.2f}..{hi:.2f}",
             [s for s in base if lo < s["recent"] / max(s["since_open"], 1e-9) <= hi])

    print("\n4. Live trades vs the replay (journal rows with the confirmation price):")
    by = {(s["tk"], s["d"], s["et"]): s for s in slots}
    for x in live_rows(Path(args.journal).expanduser()):
        sig = x["raw_signal"]
        ts = datetime.fromisoformat(x["timestamp"].replace("Z", "+00:00")).astimezone(
            __import__("zoneinfo").ZoneInfo("America/New_York"))
        et = dtime(*map(int, str(sig["slot"]).split(":")))
        live_recent = (sig["spot"] - sig["price_confirm_ago"]) / sig["spot"] * 100 * (1 if sig["side"] == "call" else -1)
        s = by.get((x["ticker"], ts.date(), et))
        rep = ("no replay slot" if s is None else
               f"replay recent {s['recent']:+.3f}%  {s['why']:6} ${s['usd']:+5.0f}")
        print(f"  {ts.date()} {sig['slot']} {x['ticker']:3} {sig['side']:4} live recent {live_recent:+.3f}% "
              f"{x['action']:16} | {rep}")


if __name__ == "__main__":
    main()
