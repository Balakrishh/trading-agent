"""lows_bearish_study.py — do names breaking down to a 52-week low keep falling? (skill 67 §6)

Signal: a fresh 52-week closing low with a falling SMA-50 and the close > 8 % under it
(one per 63 sessions per ticker); forward 21 / 63 / 126-session returns, raw and vs SPY,
for the watchlist stocks and the ETFs. Ten years of yfinance adjusted bars. The answer
decides whether a bearish put leg belongs at the lows. research_credit_vol.md §13.

    python scripts/research/lows_bearish_study.py
"""
import sys
from pathlib import Path
import numpy as np, yfinance as yf
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trading_agent import quality_lows as ql
tickers = ql.universe()
etfs = "SPY,QQQ,IWM,DIA,XLF,XLE,XLK,XLV,XLI,SMH,EEM,GLD,TLT".split(",")
spy = yf.Ticker("SPY").history(period="10y", auto_adjust=True)["Close"]
def study(names):
    rows = []
    for tk in names:
        df = yf.Ticker(tk).history(period="10y", auto_adjust=True)
        if df is None or len(df) < 400: continue
        c = df["Close"].values; dates = df.index
        sma50 = df["Close"].rolling(50).mean().values
        i = 260
        while i < len(c) - 127:
            low252 = c[i-251:i+1].min()
            if c[i] <= low252 and sma50[i] < sma50[i-10] and c[i] < sma50[i] * 0.92:
                s0 = spy.asof(dates[i]); 
                f = {}
                for k in (21, 63, 126):
                    f[k] = c[i+k] / c[i] - 1
                    f[f"x{k}"] = f[k] - (spy.asof(dates[i+k]) / s0 - 1)
                rows.append(f); i += 63
            else:
                i += 1
    return rows
for name, names in (("stocks (watchlist)", [t for t in tickers if t not in etfs]), ("ETFs", etfs)):
    rows = study(names)
    print(f"{name}: n={len(rows)} signals = fresh 52w low, falling SMA-50, >8% under it")
    for k in (21, 63, 126):
        r = np.array([x[k] for x in rows]); x = np.array([x[f'x{k}'] for x in rows])
        print(f"  {k:3d} sessions: ret median {np.median(r):+.1%} mean {r.mean():+.1%} down {np.mean(r<0):.0%} | vs SPY median {np.median(x):+.1%} under {np.mean(x<0):.0%}")
