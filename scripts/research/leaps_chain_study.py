"""leaps_chain_study.py — LEAPS calls at the quality-at-lows signal on real ETF chains (skill 67 §6).

SPY / IWM 2008–2025, QQQ 2011–2025 end-of-day chains (~/data/options_chains, research only,
not in the repo). Signals: quality_lows.price_features + stage (turn / confirmed) on the
unadjusted underlying, one per ~3 months. Buys the call nearest Δ 0.75 with 300–540 DTE at
the ask; exits on the daily bid under six rules (stock rules, no target, +50 % premium,
two trails, hold a year with the base stop), all forced out at ≤ 60 DTE.
research_credit_vol.md §13.

    python scripts/research/leaps_chain_study.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trading_agent import quality_lows as ql
D = Path.home() / "data/options_chains"
WINDOW = 300
cfg = ql.DEFAULT_CONFIG

def signals(u):
    h, l, c, o = (u[k].astype(float).tolist() for k in ("high", "low", "close", "open"))
    out, i, n = [], WINDOW, len(c)
    while i < n - 1:
        pf = ql.price_features(h[i-WINDOW+1:i+1], l[i-WINDOW+1:i+1], c[i-WINDOW+1:i+1], cfg)
        st = ql.stage(pf, True, "sentiment", cfg) if pf else "x"
        if st in ("turn", "confirmed"):
            out.append((i + 1, pf)); i += 60     # one signal, then skip ~3 months
        else:
            i += 1
    return out

rows = []
for tk in ("SPY", "QQQ", "IWM"):
    u = pd.read_parquet(D / f"{tk}_underlying.parquet").sort_values("date").reset_index(drop=True)
    u["date"] = pd.to_datetime(u["date"]).dt.normalize()
    sma50 = u["close"].rolling(50).mean()
    opt = ds.dataset(D / f"{tk}_options.parquet").to_table(
        columns=["contract_id", "expiration", "strike", "bid", "ask", "delta", "date", "type"],
        filter=ds.field("type") == "call").to_pandas()
    opt["date"] = pd.to_datetime(opt["date"]).dt.normalize()
    opt["dte"] = (pd.to_datetime(opt["expiration"]) - opt["date"]).dt.days
    opt = opt[(opt["dte"] >= 30) & (opt["dte"] <= 600)]
    by_date = dict(tuple(opt.groupby("date")))
    for e, pf in signals(u):
        d0 = u["date"][e]
        ch = by_date.get(d0)
        if ch is None: continue
        ch = ch[(ch["dte"].between(300, 540)) & (ch["ask"] > 0) & (ch["bid"] > 0)]
        if ch.empty: continue
        ch = ch.assign(k=(ch["delta"] - 0.75).abs()).sort_values("k")
        cid, cost = ch.iloc[0]["contract_id"], float(ch.iloc[0]["ask"])
        path = opt[opt["contract_id"] == cid].set_index("date")["bid"]
        stop = pf["base_low"] * (1 - cfg.stop_below_base)
        target = pf["high_52w"] * (1 - cfg.target_below_high)
        entry_px = float(u["open"][e])
        res = {}
        peak = cost
        state = {k: None for k in ("stock_rules", "no_target", "prem50", "trail30_25", "trail50_25", "hold252")}
        for j in range(e, min(len(u), e + 252)):
            d, cl = u["date"][j], float(u["close"][j])
            b = path.get(d)
            if b is None or not b > 0: continue
            b = float(b); peak = max(peak, b)
            last = j == min(len(u), e + 252) - 1 or (j - e) >= 251
            dte_left = (pd.Timestamp(ch.iloc[0]["expiration"]) - d).days
            forced = dte_left <= 60
            def done(name, cond):
                if state[name] is None and (cond or last or forced): state[name] = b
            stopped = cl <= stop
            trail_stock = cl >= entry_px * 1.10 and cl < sma50[j]
            done("stock_rules", stopped or cl >= target or trail_stock or (j - e) >= 125)
            done("no_target", stopped or trail_stock)
            done("prem50", stopped or b >= cost * 1.5)
            done("trail30_25", stopped or (peak >= cost * 1.3 and b <= cost + 0.75 * (peak - cost)))
            done("trail50_25", stopped or (peak >= cost * 1.5 and b <= cost + 0.75 * (peak - cost)))
            done("hold252", stopped)
        if any(v is None for v in state.values()): continue
        rows.append({"tk": tk, "d": str(d0.date()), "cost": cost, **{k: v / cost - 1 for k, v in state.items()},
                     "stock_ret_126": float(u["close"][min(len(u)-1, e+125)]) / entry_px - 1})
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.round(3).to_string())
print("\nper exit rule (return on premium):")
for k in ("stock_rules", "no_target", "prem50", "trail30_25", "trail50_25", "hold252"):
    x = df[k]; print(f"{k:12} n={len(x)} mean {x.mean():+.1%} median {x.median():+.1%} win {(x>0).mean():.0%} worst {x.min():+.0%} best {x.max():+.0%}")
