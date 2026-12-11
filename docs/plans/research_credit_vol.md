# Selling and buying volatility on real option quotes (2026-11-07)

Question (operator, 2026-11-06): "when volatility is high people make a
lot of money — can the agent make same-day trades on volatility? Fewer
trades don't give more value." Two studies on the real end-of-day
chains (`~/data/options_chains`: SPY / IWM 2008–2025, QQQ 2011–2025;
see `research_debit_stress.md` §2 for the source).

Script: `scripts/research/credit_chain_backtest.py` (§2). The 1-day
study (§1) was a one-off in-session run with the same data. "Vol rank"
is the live RV20 percentile over the last ~200 sessions (the regime's
`iv_rank`); P&L is per $1 risked (width − credit for credit spreads,
the premium for long options), after paying the real bid / ask.

## 1. One-day trades (enter at the close, settle at the next close)

Next-session expiry, entry at natural, settled at intrinsic on the next
close. 1,960 sessions, mostly 2016–2025 (daily expiries).

| 1-day trade | rank < 50 | 50–80 | 80–95 | ≥ 95 |
|---|---|---|---|---|
| Long ATM straddle (buy vol) | 39 % / −0.050 | 36 % / −0.105 | 39 % / −0.073 | 44 % / −0.015 |
| Short iron condor, 10Δ, $5 wings | 86 % / +0.005 | 87 % / +0.012 | 87 % / +0.006 | 81 % / −0.019 |
| Short put spread, 10Δ, $5 | 94 % / +0.001 | 95 % / +0.012 | 92 % / −0.003 | 94 % / +0.004 |

Buying volatility loses in every regime — 1-day options already price
big moves. Selling it wins most days and earns ≈ 0 after the bid / ask;
every variant has full-loss days. Not tested: true intraday trades (the
data is end-of-day) — hence the intraday chain log (skill 69).

## 2. Credit spreads held 1–3 weeks, by volatility regime

Entries every session (overlapping trades — per-trade averages, not an
account curve). Shapes: bull put spreads and iron condors at 7 / 14 /
21 DTE, short |Δ| 0.15 / 0.25 (condors 0.15 / 0.20), width 2 % (one
1 %) of spot; legs pass the live liquidity gate. Entry fill halfway
mid → natural; closes halfway. Exit sets: **agent** (profit target 50 %
of credit on mid, stop at 50 % of max loss, hard stop 3× credit, strike
proximity 1 % on the daily close, DTE safety), **no-prox** (agent
without the proximity rule), **tp-only** (target, else to expiry),
**2x-stop** (target, stop at 2× credit). ~10,000 entries per shape
across the three ETFs.

Avg P&L per $ risked (win rate) by vol rank at entry:

| Shape, exits | < 50 | 50–80 | 80–95 | ≥ 95 | all | after a spike, vol receding |
|---|---|---|---|---|---|---|
| put 21d 0.25Δ, agent | −0.002 (64 %) | +0.020 (72 %) | +0.005 | +0.012 | +0.006 (68 %) | +0.002 |
| put 21d 0.25Δ, no-prox | +0.007 (86 %) | +0.034 (89 %) | +0.002 | +0.008 | +0.014 (86 %) | −0.022 |
| put 14d 0.25Δ, no-prox | +0.014 | +0.031 | −0.001 | −0.005 | +0.015 (86 %) | −0.020 |
| put 21d 0.15Δ, agent | +0.006 (85 %) | +0.016 | −0.004 | −0.002 | +0.007 (86 %) | −0.005 |
| put 7d 0.15Δ, agent | +0.001 | +0.008 | −0.010 | −0.002 | +0.001 (80 %) | −0.001 |
| condor 21d 0.15Δ, agent | −0.011 | −0.021 | −0.042 | −0.056 | −0.021 (57 %) | −0.048 |
| condor 21d 0.20Δ, agent | −0.020 | −0.026 | −0.051 | −0.069 | −0.029 (40 %) | −0.050 |

Month-block bootstrap, 95 % intervals:
put 21d 0.25Δ agent +0.006 [−0.004, +0.015]; no-prox +0.014 [−0.004,
+0.031]; at rank ≥ 80 +0.008 [−0.013, +0.028]; at rank 50–80 no-prox
+0.034 [+0.009, +0.057]. No-prox − agent: put 14d 0.25Δ +0.009
[+0.001, +0.018], put 21d 0.25Δ +0.008 [−0.004, +0.018]. Condor 21d
0.15Δ −0.021 [−0.031, −0.011].

What it shows:

- **Selling after a volatility spike does not pay.** Rank ≥ 80 and the
  "spike, now receding" entries are no better than calm markets, and
  worse for condors. 2008, 2018 and 2020 lose heavily at high rank
  (−0.05 to −0.30 per $). The HighIV gate (no entries above rank 95)
  costs nothing and should stay.
- **The best regime is moderately elevated volatility (rank 50–80)**:
  +0.02 to +0.035 per $ on 0.25Δ put spreads — the only interval that
  excludes zero. Chosen after looking at four buckets, so treat it as a
  hypothesis, not a proven edge.
- **Iron condors lose in every regime and every exit set** (the call
  side gives back what the put side earns: index ETFs drift up and
  call skew is cheap). The agent's delta-sum floor already blocks
  almost all of them; keep it that way.
- **Strike proximity costs ~0.008 per $ on 0.25Δ put spreads** and
  closes 31–38 % of them, turning 86 % winners into 66 %. Measured on
  daily closes only; live, the rule fires on intraday touches, so the
  real cost is probably higher. Candidate change (not built): skip the
  1 % proximity exit for credit verticals and rely on the max-loss stop.
- **The live C/W floor (credit / width ≥ |Δshort|) selects the worst
  trades**: the ~2 % of entries that pass lose −0.03 to −0.04 per $
  (condors −0.21 to −0.29). Rich put credit relative to delta is the
  market pricing crash risk, not free money. This explains why the
  agent rarely sells premium, and it is the right outcome.
- **Edge size**: the best put-spread variants make +0.01 to +0.02 per $
  risked. At 2 % of equity per trade that is about $5–10 a trade on
  this account — real, but small, and it disappears in 2008-type years.

## 3. Recommendations

1. **No same-day or after-spike volatility trades.** Neither buying
   (straddles) nor selling (condors, put spreads) shows an edge after
   real bid / ask; the HighIV gate stays.
2. **Collect intraday data first** — the intraday chain log (skill 69)
   is on from 2026-11-09 for SPY 0–1 DTE. Re-test same-day ideas after
   4–6 weeks of snapshots.
3. **Worth a follow-up study** (not built): 0.25Δ bull put spreads
   without the 1 % strike-proximity exit, gated to vol rank 50–80, as a
   second premium-selling playbook next to the call debits. Needs a
   test that replays the agent's own scan (scoring, C/W floor) before
   it goes on paper.
4. **More trades only help with a per-trade edge.** At ≈ 0 per trade,
   more trades add bid / ask cost and tail risk, not profit.

## 4. Caveats

End-of-day marks: stops and proximity are judged on closes, so
intraday gaps are missed (flatters stops). Overlapping daily entries
inflate n; the month-block bootstrap is the honest interval. Three
index ETFs only. Fills halfway mid → natural; Alpaca paper fills on
0DTE are more generous than real ones.

## 5. Follow-up: a bull-put playbook vs the agent's own scan (2026-11-07)

Script: `scripts/research/put_spread_playbook_backtest.py`. Same chains,
but held the way the agent holds them: one position per ticker, next
entry after the close; account at 2 % of equity at risk per trade
(three ETFs, positions may overlap). "scan" replays the live credit
scan — `decide()` with the live preset (DTE 7–30, Δ 0.18–0.28, widths
1–2.5 %, C/W floor, POP ≥ 55 %). "fixed" = 21 DTE, 0.25Δ, 2 % wide, no
C/W floor. "bull" = close above a rising SMA50 (the agent's bull-put
regime).

| Variant | n | win | avg / $ | 2008–16 | 2017–25 | yearly return | max DD | losing years | 95 % CI avg |
|---|---|---|---|---|---|---|---|---|---|
| agent scan, agent exits, bull | 10 | 70 % | +0.058 | | | +0.2 % | 0.5 % | 0 / 2 | [−0.026, +0.319] |
| fixed, agent exits, bull | 1,229 | 66 % | +0.002 | −0.007 | +0.007 | +0.2 % | 13.5 % | 9 / 18 | [−0.009, +0.013] |
| fixed, no-prox, bull | 954 | 86 % | +0.010 | +0.014 | +0.007 | +1.0 % | 16.4 % | 7 / 18 | [−0.011, +0.029] |
| fixed, agent exits, bull, rank 50–80 | 409 | 71 % | +0.011 | −0.002 | +0.020 | +0.5 % | 3.4 % | 5 / 17 | [−0.003, +0.027] |
| fixed, no-prox, bull, rank 50–80 | 354 | 87 % | +0.017 | +0.033 | +0.007 | +0.7 % | 9.2 % | 6 / 17 | [−0.016, +0.048] |
| fixed, tp-only, bull, rank 50–80 | 353 | 90 % | +0.018 | +0.023 | +0.015 | +0.7 % | 6.2 % | 7 / 17 | [−0.018, +0.049] |
| **fixed, no-prox, rank 50–80, any trend** | 604 | 88 % | **+0.024** | +0.035 | +0.016 | **+1.6 %** | 8.5 % | 5 / 18 | [−0.004, +0.049] |

Per ticker, the best variant is even: SPY +0.025, QQQ +0.025, IWM
+0.022 (87–88 % win). Worst years −6.5 % (2022), −3.7 % (2008), −3.3 %
(2018).

What it shows:

- **The live scan almost never sells a put spread on these ETFs**: 10
  trades in 18 years. The C/W floor (credit ≥ |Δ| × width) rejects
  nearly every candidate (§2: the few that pass are the worst trades).
  The agent's credit side is effectively off on index ETFs, and the
  scan cannot simply be loosened — dropping the floor means EV ≤ 0 by
  its own POP ≈ 1 − |Δ| model, which `_score_candidate` rejects.
- **Best candidate**: 0.25Δ bull puts, 21 DTE, 2 % wide, only at vol rank
  50–80, no 1 % proximity exit (stops at 50 % of max loss / 3× credit
  stay) — +0.024 per $, 88 % win, about +1.6 % a year on the account at
  2 % risk, max drawdown 8.5 %. Consistent across tickers and both eras.
- **But it is not proven**: the 95 % interval still includes zero, and
  the 50–80 band was chosen on this same data (in-sample). The trend
  gate does not help (bull-only +0.017 vs any trend +0.024).
- **The 1 % strike-proximity exit hurts in every comparison** (+0.002
  → +0.010 bull; +0.011 → +0.017 at rank 50–80), on daily closes —
  live it fires on intraday touches, so likely more.
- **Size of the prize**: +1.6 % a year on ~33 trades a year. Next to the
  call debits on SPY / QQQ (+0.07 per $ on real quotes, §2 of
  `research_debit_stress.md`) it is a small, uncorrelated add-on, not a
  new engine.

Options (none built):

1. **Forward-test it on paper** as its own playbook ("vol-band bull
   put": rank 50–80, 0.25Δ / 21 DTE / 2 %, no proximity exit, 2 % risk,
   SPY / QQQ / IWM), journaled so it can be judged after ~30 closes.
2. **Drop the 1 % strike-proximity exit for credit verticals** (keep
   the max-loss and 3× credit stops) — the one finding that holds in
   every variant; affects the few credit spreads the agent does place.
3. **Do nothing** — the edge is within noise and the return small.

## 6. Bear calls with an implied-vs-realized gate (2026-11-09)

Script: `scripts/research/bear_call_backtest.py` (backlog §15: "re-test
bear calls on index ETFs with the IV/RV floor"). Bear call spreads on
SPY / QQQ / IWM, one position per ticker at a time, real quotes, fills
halfway; "bear" = close below a falling SMA50; IV/RV = ATM implied vol of
the chosen expiry ÷ RV20; HighIV (rank > 95) blocks. Default shape 21
DTE, 0.20Δ, 1 % wide, agent exits.

| Variant | n | win | avg / $ | 2008–16 | 2017–25 | yearly | max DD | losing years | 95 % CI |
|---|---|---|---|---|---|---|---|---|---|
| bear, any IV/RV | 386 | 59 % | −0.059 | −0.102 | −0.025 | −2.5 % | 40.7 % | 15 / 18 | [−0.099, −0.022] |
| bear, IV/RV ≥ 1.0 (live floor) | 253 | 56 % | −0.074 | −0.106 | −0.047 | −2.1 % | 34.1 % | 14 / 17 | [−0.120, −0.031] |
| bear, IV/RV ≥ 1.2 | 145 | 57 % | −0.079 | −0.125 | −0.040 | −1.4 % | 23.6 % | 14 / 16 | [−0.142, −0.022] |
| bear, IV/RV ≥ 1.3 | 101 | 55 % | −0.080 | −0.120 | −0.047 | −1.0 % | 17.2 % | 12 / 15 | [−0.151, −0.012] |
| … no proximity exit | 141 | 70 % | −0.069 | −0.131 | −0.017 | −1.2 % | 21.0 % | 13 / 16 | [−0.148, +0.005] |
| … 0.15Δ | 143 | 64 % | −0.074 | | | −1.3 % | | 14 / 16 | [−0.128, −0.024] |
| … 14 DTE | 167 | 57 % | −0.070 | | | −1.3 % | | 15 / 17 | [−0.129, −0.015] |
| … 2 % wide | 151 | 58 % | −0.064 | | | −1.1 % | | 14 / 17 | [−0.112, −0.016] |
| … vol rank ≤ 80 | 120 | 58 % | −0.067 | | | −1.0 % | | 12 / 16 | [−0.134, −0.005] |
| any trend, IV/RV ≥ 1.2 | 935 | 57 % | −0.049 | −0.058 | −0.043 | −5.3 % | 60.2 % | 16 / 17 | [−0.066, −0.032] |

All entries by IV/RV (21d 0.20Δ 1 %, agent exits): every bucket loses,
in and out of down-trends (−0.02 to −0.13 per $); the richest calls
(IV/RV ≥ 1.5 in a down-trend) lose most, −0.134.

What it shows:

- **Bear calls lose on index ETFs under every gate, shape and exit
  tested** — every 95 % interval but one lies below zero, and losing
  years are 12–16 of 15–18. B6's finding holds on real quotes.
- **A high implied-vs-realized ratio does not rescue them**: losses get
  no smaller from ≥ 1.0 to ≥ 1.3. Rich call premium in a sell-off is
  the market pricing the sharp short-covering rallies that hit sold
  calls, not free premium.
- Same pattern as the condors in §2 (their call side is what loses).

Recommendation: **keep `bear_call_enabled` False**; close backlog §15
"re-test bear calls" as tested-negative. On index ETFs in a down-trend
the agent stays with put debits where allowed (DIA, sector ETFs) or no
trade.


## 7. Selling puts after a big up day (2026-11-10)

`scripts/research/upday_put_study.py` — the vol-band shape (21 DTE, 0.25Δ, 2 % wide, no proximity exit), entered at the close, one position per ticker. Prompted by 2026-11-09: SPY +2.5 %, QQQ +3.6 %, IWM +3.1 % on news, SPY still under SMA-20 / SMA-50 and above SMA-200, RV rank 97–100.

| setup | RV rank | n | win | avg/$ | CI95 | target ≤ 1 / 2 / 5 sessions |
|---|---|---|---|---|---|---|
| all days | ≤ 95 | 1,397 | 86 % | +0.014 | [−0.005, +0.032] | 1 / 10 / 44 % |
| all days | > 95 | 152 | 83 % | −0.003 | [−0.062, +0.052] | 3 / 15 / 56 % |
| up ≥ 1.5 % | ≤ 95 | 455 | 84 % | +0.008 | [−0.030, +0.042] | 2 / 14 / 45 % |
| up ≥ 1.5 % | > 95 | 81 | 80 % | −0.032 | [−0.142, +0.066] | 1 / 14 / 43 % |
| < SMA-20 & SMA-50, > SMA-200 | ≤ 95 | 278 | 90 % | +0.039 | [+0.001, +0.072] | 2 / 15 / 53 % |
| today-like (up ≥ 1.5 % and the above) | ≤ 95 | 50 | 88 % | +0.038 | [−0.047, +0.108] | 6 / 18 / 44 % |
| today-like | > 95 | 15 | 73 % | −0.089 | [−0.353, +0.119] | 0 / 13 / 40 % |

- The up day adds nothing; the edge is the dip inside an up-trend.
- The HighIV block (RV rank > 95) is worse in every setup — keep it. Losers in the today-like / high-RV cell: 2020-03-02, 03-10, 2024-07-31.
- A 50 % target by the next close is rare (0–6 %); median hold 5–6 sessions. End-of-day data understates intraday touches (the intraday chain log, skill 69, will measure those).
- Winners ≈ +0.10/$, losers ≈ −0.60/$.

## 8. Vol-band put under CAUTION (2026-11-12)

`scripts/research/vol_band_caution_backtest.py`, on the §7 rows. CAUTION proxy: SPY < its SMA-50 (VIX-term and breadth triggers are not in this data). Rank band 50–80, RV rank > 95 blocked.

| variant | n | win | avg/$ | CAGR | max DD | CI95 |
|---|---|---|---|---|---|---|
| live: not in CAUTION | 475 | 87 % | +0.017 | +0.9 % | 8.6 % | [−0.012, +0.046] |
| + CAUTION when > SMA-200, ½ size | 556 | 88 % | +0.019 | +1.1 % | 8.2 % | [−0.006, +0.043] |
| + CAUTION when > SMA-200, full size | 556 | 88 % | +0.023 | +1.4 % | 9.1 % | [−0.005, +0.048] |
| CAUTION trades only, > SMA-200 | 154 | 90 % | +0.037 | +0.7 % | 4.2 % | [−0.007, +0.074] |
| CAUTION trades only, < SMA-200 | 114 | 77 % | −0.025 | −0.3 % | 8.6 % | [−0.097, +0.045] |
| no market-state gate | 631 | 87 % | +0.020 | +1.3 % | 9.2 % | [−0.008, +0.045] |

Decision: `vol_band_put_in_caution` (skill 70), on for paper, half size kept. The SMA-200 condition carries the result — without it CAUTION trades lose. Small improvement, CI spans zero; review with the skill-70 30-close check.

## 9. Quicker profit targets, and trading high-vol days (2026-11-13)

`scripts/research/hiv_quick_target_study.py` — vol-band put spread (0.25Δ, 2 % wide), targets 20–50 % of credit, agent stops without proximity, one position per ticker.

| days | shape | tp20 | tp30 | tp40 | tp50 |
|---|---|---|---|---|---|
| RV rank > 95 | 21 d | −0.016 | −0.010 | −0.008 | −0.003 |
| RV rank > 95 | 14 d | −0.025 | −0.031 | −0.038 | −0.037 |
| rank 50–80 | 21 d | +0.005 | +0.008 | +0.013 | +0.020 |
| rank 50–80 | 14 d | +0.011 | **+0.018** | +0.020 | +0.018 |

(avg P&L per $ risked; rank 50–80 / 14 d / tp30: n=940, 90 % wins, CAGR +1.9 %, max DD 7.9 %, CI [+0.001, +0.034]; 21 d / tp50: n=637, CAGR +1.4 %, max DD 9.2 %, CI [−0.008, +0.043].)

- High-vol days lose under every target; splitting by SMA-200 does not rescue them. Quicker targets raise the win rate but the hard-stop losers (5–6 %) do not pass through +20–30 % first. Keep the HighIV block.
- On normal days a 14-day spread with a 30–40 % target trades ~50 % more often with a better account curve. Adopted: `vol_band_put_dte` 14, `vol_band_put_profit_target_pct` 0.30 (skill 70 §4). Selected from ~10 variants — expect some shrinkage.

## 10. Put debit spreads on high-vol days (2026-11-19)

`scripts/research/hiv_put_debit_study.py` — bearish put debits on real SPY / QQQ / IWM quotes, selection and exits from `debit_chain_backtest.py` (0.50Δ long, 25–35 DTE, 1–2.5 % wide, entry mid + ½, live trail), bear trend + pullback ≤ 1 ATR, every 5th session. DEFENSIVE proxy: SPY < its SMA-200.

| entries | n | win | live exits | arm 25 | arm 25, stop 35 |
|---|---|---|---|---|---|
| RV rank ≤ 50 (live-allowed) | 31 | 42 % | −0.189 | −0.168 | −0.113 |
| RV rank 50–95 | 70 | 53 % | +0.014 | +0.027 | −0.060 |
| RV rank > 95 | 29 | 34 % | −0.224 | −0.218 | −0.156 |
| RV rank > 95, SPY < SMA-200 | 22 | 32 % | −0.265 | −0.203 | −0.149 |

(avg P&L per $ risked; win % for live exits. Rank > 95, live exits: CI [−0.545, +0.083]; SPY −0.117, QQQ −0.239, IWM −0.385.)

- High-vol put debits lose on every ticker and under every exit; buying puts at a vol peak pays the most for them just before the usual bounce. Keep the HighIV block for debits too. Small samples, but consistent with §2 of `research_debit_stress.md` (put debits lose on index ETFs).
- With §7–§9, no defined-risk trade tested pays in a high-vol sell-off on these ETFs; staying flat is the right result. No preset change.

## 11. After a capitulation, and same-day (0DTE) trades (2026-11-20 … 11-24)

**Post-capitulation bull puts** (`scripts/research/post_capitulation_study.py`, real SPY / QQQ / IWM chains, 25 capitulation episodes 2007–2025 by the skill-58 rule, entries in the 30 sessions after). 21 d 0.15Δ 2 % put spread, 50 % target:

| trigger | n | win | avg/$ | max DD | CI95 |
|---|---|---|---|---|---|
| on the CAPITULATION day | 127 | 86 % | −0.013 | 12.1 % | [−0.090, +0.054] |
| VIX/VIX3M back < 1.00 | 317 | 89 % | +0.018 | 8.0 % | [−0.003, +0.037] |
| VIX ≥ 25 % off its peak | 270 | 87 % | +0.003 | 8.0 % | [−0.028, +0.027] |
| live RECOVERY (SPY > SMA-20) | 240 | 90 % | +0.015 | 4.0 % | [−0.012, +0.038] |

No earlier trigger beats the live rule by more than noise (best of 36 cells), and the early ones double the drawdown (2018: −7.7 % vs −2.9 %). 0.15Δ beat 0.25Δ after a panic; 30 % targets were worse than 50 %. No change.

**Same-day momentum debit** — the agent's own intraday 0DTE SPY quotes (skill 69; `scripts/research/same_day_replay.py`, 11 sessions 2026-11-09 … 11-23, ~90 s snapshots, fills halfway mid → natural, entries 10:00 / 11:00 / 12:30 / 14:00, exits +50 % / −50 % of debit or the session end). Spot from put–call parity (the 11-23 09:32 snapshot carried Friday's close as spot).

| rule (1 contract) | n | win | avg/$ | total |
|---|---|---|---|---|
| put credit 0.10Δ $5 | 43 | 72 % | −0.015 | −$294 |
| call credit 0.10Δ $5 | 44 | 93 % | +0.013 | +$280 |
| iron condor | 43 | 77 % | −0.009 | −$182 |
| **debit $5 ≈ATM, with the move since 09:35** | 42 | 62 % | **+0.168** | **+$1,051** |
| same debit, against the move (control) | 44 | 34 % | — | −$1,272 |

Momentum beat the control at every entry time; 7 of 11 days positive. Two years of SPY hourly bars with a Black–Scholes 0DTE price (σ = k × prior VIX, k = 0.6 calibrated on the logged straddles, range 0.36–0.89; `scripts/research/same_day_momentum_model.py`): momentum on days with prior VIX ≥ 25 **+0.19 / $** (n = 172, CI [+0.05, +0.32]; +0.33 at k = 0.45, +0.10 at k = 0.75), every calm bucket negative, the control negative everywhere. 60 days of 5-min bars: VIX ≥ 25 ≈ flat (n = 19).

Caveats: the high-VIX hourly sample is ~40 days in three episodes (2024-08, 2025-04, 2026-11); the model prices options, the replay covers 11 days. The two disagree on the VIX filter — on the real quotes the shipped rule (prior VIX ≥ 25) would have traded 5 of 12 days for about +$28, the big winners (11-16, 11-17, 11-19, +$857) came after VIX closes of 19–25. Kept at 25 (the larger sample); revisit with the QQQ / IWM logs.

Built as skill 72 (`same_day_mode: live` on paper, SPY, ≤1 contract / 1 % of equity, forced close 15:25 ET — Alpaca stops SPY 0DTE opening orders at 15:30 and auto-liquidates from ~15:45). Review after 20 closes; intraday chain logging extended to QQQ and IWM.

## 12. Same-day momentum: the first live week and a move confirmation (2026-11-28)

Live (paper, SPY, 1 contract): 11-25 and 11-27, four fills — −$114 stop, a 708/713 call spread split by a leg-pairing bug (−$90 short + $467 long auto-liquidated at 15:45), −$66 forced close, +$77 target; +$274 in the journal, about −$21 under the rules as designed. Two slots were rejected on a 1–2 cent move (both would have lost). Fixed: complete-plan pairing first (skill 28 §4), $0.03 entry slippage, one position at a time, own hourly limit.

All 14 logged days (2026-11-09 … 11-27, 52 trades, natural fills, live exits; `scripts/research/same_day_confirmation_study.py`):

| split | n | win | avg / $ | total |
|---|---|---|---|---|
| prior VIX ≥ 25 | 24 | 46 % | −0.03 | −$225 |
| prior VIX < 25 | 28 | 68 % | +0.22 | +$989 |
| last 30 min **agree** with the move since 09:35 | 34 | 68 % | **+0.22** | +$956 |
| last 30 min disagree | 18 | 39 % | **−0.11** | −$192 |

The confirmation split holds in both regimes (VIX ≥ 25: +0.02 vs −0.18; < 25: +0.45 vs −0.08) and both halves of the sample (11-09 … 18: +0.32 vs −0.14; 11-19 … 27: +0.12 vs −0.07). Move size (0.2 / 0.4 / 0.6 %) and distance from the day's extreme did not separate. The VIX split is the reverse of the two-year model (§11).

Shipped on paper: `same_day_min_vix` 0 (every day) and `same_day_confirm_min` 30 (enter only when the last 30 minutes agree; the 10:00 slot looks back to the 09:35 reference, so it always agrees). The live helpers match the study on all 56 slots. Small sample — review after 20 closes, comparing taken and skipped slots in the replay.

## 13. LEAPS at 52-week lows, a bearish leg, and "let winners run" (2026-11-28)

**ETF LEAPS on real chains** (`scripts/research/leaps_chain_study.py`; SPY / IWM 2008–2025, QQQ 2011–2025 EOD chains; quality-lows `turn` / `confirmed` on the underlying, price only; buy the Δ ≈ 0.75 call with 300–540 DTE at the ask, sell at the bid, all out by 60 DTE), 25 trades, return on premium:

| exit | mean | median | win | worst | best |
|---|---|---|---|---|---|
| stock rules (stop / near the 52w high / SMA-50 trail / 126 sessions) | +4 % | −16 % | 48 % | −68 % | +119 % |
| +50 % premium target, base stop | +4 % | +51 % | 56 % | −88 % | +63 % |
| trail: arm +50 %, give back 25 pt | +7 % | +29 % | 56 % | −88 % | +132 % |
| no target, SMA-50 trail after +10 % | +11 % | +31 % | 56 % | −88 % | +132 % |
| **hold up to a year, base stop only** | **+34 %** | **+29 %** | 56 % | −88 % | +335 % |

A fixed premium target caps the few large rebounds that carry the result (IWM 2020-04 +335 %, 2016-02 +181 %); the losers are mostly 2008 and early 2022, stopped at −50 … −88 %. Stock version on 16 ETFs over 15 years (`quality_lows_backtest.py`): 86 trades, median +6.1 %, win 70 %, about SPY over the same dates — an absolute edge for a long call, not an edge over holding the index.

**Bearish at the lows** (`scripts/research/lows_bearish_study.py`; fresh 52-week closing low, falling SMA-50, close > 8 % under it; 10 years): watchlist stocks n = 29, 126-session median **+17 %**, 10 % lower; ETFs n = 48, median **+14 %**, 19 % lower. Breakdowns to a 52-week low mostly rebounded — a put there would mostly have lost (the stock list has survivorship bias; the ETFs do not). No bearish leg.

**Same-day exits** (`scripts/research/same_day_exit_study.py`, the 34 confirmed slots): fixed +50 % +0.22 per $ (68 % win), no target +0.28 (44 % win), trails +0.16 … +0.23, weaker in the second half of the sample. No change — too few trades to prefer the noisier rule.

Shipped (skill 67 §6, paper, `leaps_sleeve_mode: live`): LEAPS call when one fits 10 % of equity, else a call debit spread within 5 %; ≤ 2 positions, ≤ 20 % of equity; exits on the base stop, ≤ 60 DTE (spread 30), a year held, or a spread at 90 % of its width — no fixed profit target. ETFs (SPY, QQQ, IWM, DIA, XLF, XLE, XLK, XLV, XLI, SMH) join the scan price-only. Small samples; review after 10 closes.

## 14. Same-day momentum on QQQ / IWM / DIA (2026-11-29)

The replay scripts take `--ticker` (`same_day_replay.py`, `same_day_confirmation_study.py`, `same_day_exit_study.py`; SPY output unchanged). The model (`same_day_momentum_model.py --ticker`) prices σ off the ticker's own volatility index — VXN for QQQ, VXD for DIA; Yahoo has no RVX, so IWM falls back to VIX and its k = 0.75 rows are the fairer read. Regime buckets stay on VIX.

Model, 2 years of hourly bars, momentum at k = 0.6, avg per $ of debit: SPY −0.15, QQQ **−0.14** with VXN (−0.04 when wrongly priced off VIX), IWM −0.01 at k = 0.6 / −0.11 at k = 0.75 (VIX), DIA −0.19. Prior VIX ≥ 25: SPY +0.16, QQQ +0.23, IWM +0.20 … +0.27, DIA +0.04. Same shape as SPY — a high-vol edge, negative in calm markets — no better once priced at the right vol.

Real quotes: only 2026-11-25 and 11-27 are logged for QQQ / IWM (7–8 slots each, all confirmed; momentum debit QQQ +$33, IWM +$118). Far too few. No change: same-day stays on SPY. Rerun the confirmation and exit studies with `--ticker QQQ` / `--ticker IWM` at ~15–20 logged days each (about late December); add a ticker only if confirmed moves are positive and unconfirmed negative there too, still one same-day position at a time.

## 15. Does the first half hour predict the day? (2026-11-30)

`scripts/research/first_half_hour_study.py` — SPY 30-minute bars from Alpaca, 2016-01 … 2026-11-27, 2,339 sessions with a 09:30 bar. Days down in the first 30 minutes (n = 1,130): close below the open 60 %, below the prior close 56 % (73 % when already below it at 10:00) — but **close below the 10:00 price only 48 %**, average 10:00 → close 0.00 %, next 0.3 % move down 53 %. The same in every period (2016–19 45 %, 2020–22 50 %, 2023–26 50 %), every size of early drop and every prior-VIX bucket (46–51 %). The early drop is already in the price at 10:00; the rest of the day is a coin flip.

The 10:00 slot's 30-minute confirmation can only look back to the 09:35 reference, so it repeats the open-move test and screens nothing. Paper preset from 2026-11-30: `same_day_entry_times_et` 11:00 / 12:30 / 14:00 (code default unchanged). Prompted by the 11-30 10:00 put debit (prior VIX 23.8).

## 16. Same-day entries vs support / resistance (2026-12-01)

Prompted by the 12-01 11:00 call debit (738 / 743) with the call wall at 740. **Ordinary levels, 10 years** (SPY 30-minute bars, 5,039 confirmed momentum slots at 11:00 / 12:30 / 14:00): room from the entry to the next level in the trade's direction (prior-day high / low / close, opening-range high / low, session high / low so far) against whether SPY moved 0.3 % with the trade before 0.3 % against it — < 0.1 % room 52 %, 0.1–0.25 % 53 %, 0.25–0.5 % 46 %, 0.5–1 % 49 %, > 1 % 55 %, beyond every level 58 % (n = 367); flat in each slot and both halves. No filter: trades that had already broken out did slightly better, the opposite of "open inside support / resistance".

**Gamma walls, real quotes** (`scripts/research/same_day_wall_study.py`; walls from 2026-10-28): 20 confirmed trades — through the wall 12 (83 % win, +$59 avg), wall > $3 ahead 7 (86 %, +$57), wall within $3 ahead 1 (−$91). Too few. Shipped record-only: `gamma_wall`, `gamma_wall_room` on every same-day slot row and in the open alert (skill 72). Review at ~30 trades: skip when the wall is < ~$2 ahead, or sell the strike at the wall.

## 17. Buying options outright: straddles, long puts / calls, tail hedges (2026-12-01)

`scripts/research/long_vol_chain_study.py` — real chains (SPY / IWM 2008–2025, QQQ 2011–2025), natural fills, an entry every 5 sessions, ~35 DTE; avg P&L per $ of premium / win rate.

| | SPY | QQQ | IWM |
|---|---|---|---|
| ATM straddle, hold 20 sessions | −0.06 / 34 % | −0.05 / 39 % | −0.08 / 33 % |
| straddle, +50 % target else 20 sessions | −0.05 / 39 % | −0.01 / 45 % | −0.08 / 37 % |
| straddle bought after prior VIX ≥ 30 (hold 20) | −0.16 | −0.17 | −0.12 |
| 30Δ put, hold 20 | −0.31 / 18 % | −0.39 / 15 % | −0.26 / 19 % |
| 30Δ call, hold 20 (control) | +0.16 / 38 % | +0.30 / 40 % | +0.05 / 33 % |

Straddles lose in every VIX bucket, in "cheap vol" (ATM IV < 20-day realized) and in every period; 2020–2025 ≈ break-even at best. Buying after a spike is the worst — the spike is already in the price. Long puts lose heavily; long calls gain only the market's drift (negative 2008–2012), a leveraged directional bet the LEAPS sleeve already covers.

Rolling tail hedge (10Δ ~60 DTE put, bought every 21 sessions, sold 21 later): SPY paid in 2008 (+12.6 % of one contract's notional) and 2020 (+9.1 %), cost 1–5 % in every other year; 18 years −$8.2k per contract on $36.6k of premium. IWM similar; QQQ missed 2020 (data gaps). At the agent's size one SPY contract (~$70k notional) costs ~$2.5–3.5k a year, ~10 % of equity, against a book whose spreads are already defined-risk. No long-volatility playbook; the market-state hedge suggestion (an idea for `/propose`, never an order) stays the hedge path.

## 18. Lifting the HighIV block once VIX calms down (2026-12-02)

`scripts/research/vix_release_study.py` — after November 2026 (−4.4 %, −3.6 %, +4.7 % days) the HighIV block (live `RegimeClassifier._compute_iv_rank` > 95 on ~138 daily closes) held every ticker at rank 100 for three weeks while VIX fell back to 18. Would a release — VIX < 20 and below its level 5 sessions ago — have found good bull put spreads? Real SPY / QQQ / IWM chains 2008–2025, `credit_chain_backtest` fills, agent stops without proximity, one position per ticker. 11,389 ticker-days, 1,112 blocked, 339 of those with the release condition.

| entries | vol-band put 14 d 0.25Δ 2 % tp30 | vertical 21 d 0.25Δ 2.5 % tp50 |
|---|---|---|
| normal (rank ≤ 95, live) | n=2,269, 89 %, **+0.010**, maxDD 19.1 % | n=1,387, 87 %, **+0.020** [+0.002, +0.036], maxDD 14.4 % |
| blocked, release | n=142, 86 %, **−0.013** [−0.076, +0.036] | n=116, 84 %, **−0.010** [−0.090, +0.051] |
| blocked, not release | n=233, −0.017 | n=163, −0.001 |
| live + release | +0.008, CAGR 2.4 → 2.0 %, maxDD → 21.7 % | +0.019, CAGR 3.0 → 3.1 %, maxDD → 17.0 % |

(avg P&L per $ risked, win rate, month-block CI95; adding VIX/VIX3M < 1 changes nothing.)

- **The release loses.** Most release episodes win small (+0.04 … +0.12 per $), but the bad ones are the calm before a second leg down: 2018-10 (−0.37 / −0.18, before the Q4 crash), 2021-12 (−0.29 on the vertical), 2022-02 (−0.50 / −0.39, before the invasion), 2025-03 (−0.30 / −0.28, before the tariff crash), 2025-10 (−0.75 on the vertical). Positive in 2008–16, negative in 2017–25 (−0.03 to −0.04).
- Adding the release to the live rule raises the max drawdown by 2.6 points on both shapes and does not improve the average. Realized vol staying high while VIX calms is not a sign the risk is over — the block waiting for the 20-day window to roll off is the better rule. Consistent with §2 ("after a spike, vol receding": no edge) and §11 (no early post-capitulation trigger beats the live RECOVERY rule).
- No change. The block lifts on its own as November's big days leave the window (~12-07 for SPY in calm markets).

## 19. A minimum size for the same-day 30-minute confirmation (2026-12-06)

`scripts/research/same_day_confirm_strength_study.py` — the live confirmation (§12) only asks that the last 30 minutes moved the same way as the move since 09:35. On 12-04 both 11:00 losers (SPY / QQQ put debits, −$147) "confirmed" on a 0.03–0.04 % move; both 12:30 winners moved 0.24–0.38 %. Replay of the live rules on the intraday chain log (SPY 11-09 → 12-04, QQQ / IWM 11-25 → 12-04; 93 slots): slots 11:00 / 12:30 / 14:00, parity spot, 0.68 % width, debit ≥ 15 % of width, one position per ticker, cap 2 (SPY → QQQ → IWM), exits at mid ±50 % / 15:25, fills at natural, recent price from the live `price_minutes_ago`.

| recent move in the trade's direction (every slot, no cap) | n | win | per $ |
|---|---|---|---|
| against (≤ 0) | 32 | 34 % | −0.158 |
| 0 – 0.05 % | 7 | 57 % | +0.097 |
| 0.05 – 0.10 % | 4 | 75 % | +0.280 |
| 0.10 – 0.20 % | 10 | 70 % | +0.413 |
| > 0.20 % | 32 | 91 % | +0.440 |

| live sequencing, minimum recent move | n | win | per $ | total |
|---|---|---|---|---|
| > 0 (live today) | 38 | 82 % | +0.379 | +$1,946 |
| > 0.05 % | 35 | 86 % | +0.413 | +$1,983 |
| > 0.10 % | 32 | 88 % | +0.433 | +$1,928 |
| > 0.20 % | 28 | 89 % | +0.433 | +$1,785 |
| > 0.30 % | 18 | 83 % | +0.353 | +$986 |

- **The confirmation's strength matters; its sign alone is noisy.** Win rate and return per $ rise with the size of the recent move. Below ~0.05 % the sign is measurement noise: live and replay read the same 12-04 11:00 SPY slot as +0.027 % and −0.048 % (a few seconds and a parity estimate apart).
- A 0.05–0.10 % minimum keeps the total and raises the return per $ (fewer, better trades); above 0.20 % it starts to cut winners. Halves: 0.10 % helps the later half (+0.353 → +0.448) and is flat on the earlier one (+0.426 → +0.410); per ticker it helps QQQ / IWM and is flat on SPY. Small sample (17 days, one regime: the November sell-off and rebound).
- **The replay matches live trade by trade** (§4 of the script's output): every live same-day trade since the confirmation went live (11-30) has the same outcome in the replay. The gap between the replay's ~82 % wins and live's ~53 % comes from the trades before the confirmation and the dropped 10:00 slot; since 11-30 live is 10 trades, 7 wins, +$190.
- Recommendation: a minimum recent move of **0.05 %** — just above the live-vs-replay measurement noise, no loss of total in the replay. On the live trades it would have skipped 12-04 11:00 SPY / QQQ (−$147) and 12-03 12:30 IWM (−$14), and 12-02 12:30 SPY (+$33) and 12-03 11:00 IWM (+$32). Re-check 0.05 vs 0.10 % in the 12-21 review.

## 20. Same-day entry timing: day-extreme age, dynamic triggers, denser slots (2026-12-07)

`scripts/research/same_day_entry_timing_study.py` — live rules (SPY / QQQ / IWM, 0.68 % width, min debit 15 %, 30-min confirm ≥ 0.05 %, ±50 % at mid, 15:25 close, natural fills, one per ticker, cap 2) on the intraday chain log, 20 SPY days and 8 QQQ / IWM days.

**Why.** On 12-07 the 11:00 put debits hit +50 % (+$161); both 14:00 put debits lost (SPY −$47 stop, QQQ ≈ −$30 at 15:25). At 14:00 SPY sat 0.09 % above a 13:02 low of 719.13, QQQ 0.19 % above a 13:00 low of 641.42; neither low broke again. Gamma put walls (730 / 650) were already above price; prior-day lows far above.

**1. Age of the day's extreme at entry** (low for a put, high for a call):

| | n | win | per $ | total |
|---|---|---|---|---|
| live slots 11:00 / 12:30 / 14:00 | 39 | 82 % | +0.39 | +$2,062 |
| skip extremes older than 30 min | 26 | 96 % | +0.51 | +$1,829 |
| skip older than 60 min | 30 | 87 % | +0.43 | +$1,726 |
| age 0–15 min | 22 | 95 % | +0.50 | |
| age 31–60 min | 3 | 0 % | −0.38 | (two are 12-07 14:00) |
| age > 60 min | 11 | 73 % | +0.29 | |

By slot: 11:00 90 % / +0.45 (n 20), 12:30 82 % / +0.34 (11), 14:00 62 % / +0.33 (8).

**2. Dynamic triggers** (enter the first time a condition appears, ~1.8-min snapshots, window to 14:30): from 10:00 a new day extreme with a ≥ 0.25 % move: 31 trades, 39 % win, −0.13 per $; from 10:30: +0.03; from 11:00: +0.07. Best: any snapshot from 10:30 with a ≥ 0.25 % move, 63 %, +0.19 per $. Re-entering after each exit: 90–140 trades at ≈ 0 per $. Triggers fire at the most stretched price (buying the spike) and mostly at the window's opening minute.

**3. Denser fixed grids:** 11:00 / 12:30 only 87 %, +0.41 per $ (halves +0.39 / +0.41); hourly 11–14 +0.19; every 30 min 11–14 +0.14; every 30 min 10:30–14 +0.10 (second half ≈ 0).

**Reading.**
- Dynamic timing loses to the fixed slots in every variant. No change.
- Every nearby grid does about half as well as the live one, so the live slot times are partly fit to these 20 days. Expect a live edge nearer +0.15–0.20 per $ than +0.40 (live since 11-30: about +$275 on 14 trades).
- The 14:00 slot adds little: dropping it keeps the return per $ in both halves.
- A stale day extreme looks like a warning but rests on 3 trades.

Shipped: journal fields only (`day_extreme`, `day_extreme_age_min`, `day_extreme_dist_pct`; skill 72 §4). Decisions at the 12-21 review (agent_backlog.md §18).

## 21. External feedback on the same-day rules: exits, stops, entry gates (2026-12-11)

`scripts/research/same_day_exit_gate_checks.py` — live slot rules on the intraday chain log through 12-11 (45 trades; SPY, QQQ, IWM), natural fills, every variant on the same trades. Prompted by an outside review proposing trailing exits, a debounced / underlying-confirmed stop, gamma-regime widths, VWAP and minimum-move gates.

**Exits** (n 45):

| exit | win | per $ | total | days + | halves per $ |
|---|---|---|---|---|---|
| live ±50 % at mid | 76 % | +0.30 | +$1,841 | 18/21 | +0.36 / +0.26 |
| stop after 2 snapshots at −50 % | 76 % | +0.29 | +$1,807 | 18/21 | |
| stop after 3 snapshots | 76 % | +0.29 | +$1,800 | 17/21 | |
| trail: arm +50 %, give back 20 pt, floor +30 % | 76 % | +0.22 | +$1,399 | 16/21 | |
| trail: arm +50 %, give back 15 pt, floor +35 % | 76 % | +0.24 | +$1,512 | 16/21 | |
| trail: arm +50 %, give back 40 pt, floor +50 % | 76 % | +0.23 | +$1,407 | 16/21 | +0.31 / +0.18 |
| no target (stop −50 %, close 15:25) | 60 % | **+0.36** | **+$2,234** | 12/21 | +0.43 / +0.32 |

- Of 9 stops, 2 later got back to 0 % at mid and 1 to +50 %: the stops are real moves, not quote noise. The stop is already judged at mid.
- Of 33 target hits, 21 later traded ≥ +100 % at mid and 9 ≥ +150 %, but 8 were below 0 % by 15:25. Trails are shaken out by ~20-point swings and pay natural on the exit.
- Holding to 15:25 beats the fixed +50 % in both halves (as in §13, now with QQQ / IWM), at the cost of far fewer positive days.

**Entry gates** (live exits): move since 09:35 ≥ 0.15 % +0.31 per $ (43 trades), ≥ 0.25 % +0.30 (41), ≥ 0.35 % +0.33 (38) — 41 of 45 trades already exceed 0.15 %, no consistent gain. Spot on the trade's side of the time-weighted average since 09:35: +0.33 per $, +$1,954 (43 trades; 41 of 45 already aligned). The chain log has no volume, so real VWAP is untested.

**Not testable now:** gamma-regime widths — since November SPY was short gamma on 23 of 28 days, QQQ 24/28, IWM 27/28. Opening-range levels: no effect on 10 years of SPY bars (§16).

Shipped: journal fields `twap_since_ref`, `twap_aligned`, `session_vwap`, `vwap_aligned` (skill 72 §4), next to the 12-07 day-extreme fields. Decisions at the 12-21 review (agent_backlog.md §17, §18).

