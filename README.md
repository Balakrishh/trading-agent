# Defined-Risk Options Agent

An autonomous options agent (repo and services: `trading-agent`) that trades defined-risk options playbooks on an Alpaca paper account — credit spreads when premium pays, debit spreads and calendars when it doesn't, an oversold-bounce and a vol-band bull put, same-day (0DTE) SPY / QQQ / IWM momentum debits, a LEAPS sleeve that buys quality stocks and ETFs off their 52-week lows, and operator-approved Wheel legs. Primary goal: **capital preservation** — every trade has a known, capped maximum loss. See [Strategies at a Glance](#strategies-at-a-glance).

## Contents

- [Quickstart](#quickstart)
- [Strategies at a Glance](#strategies-at-a-glance)
- [Architecture Overview](#architecture-overview)
- [Strategy Selection](#strategy-selection)
- [Adaptive Chain Scanner](#adaptive-chain-scanner)
- [Risk Management Guardrails](#risk-management-guardrails)
- [Operations (Raspberry Pi)](#operations-raspberry-pi)
- [Live ↔ Backtest Unified Decision Engine](#live--backtest-unified-decision-engine)
- [Intelligence & Sentiment Layers (Optional)](#intelligence--sentiment-layers-optional)
- [Streamlit Dashboard](#streamlit-dashboard)
- [Multi-provider market data](#multi-provider-market-data)
- [Setup & Configuration](#setup--configuration)
- [Project Structure](#project-structure)
- [Signal Journal Format](#signal-journal-format)
- [Spec-Driven Development (SDD)](#spec-driven-development-sdd)

---

## Quickstart

```bash
pip install -r requirements.txt

# minimum .env
echo "ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
ALPACA_BASE_URL=https://paper-api.alpaca.markets/v2
TICKERS=SPY,QQQ
DRY_RUN=true" > .env

# run a single cycle (paper / dry-run)
python -m trading_agent.agent --dry-run

# launch the dashboard (Live + Backtest + LLM tabs)
streamlit run trading_agent/streamlit/app.py

# continuous: the supervisor restarts the agent after every cycle
# (skill 57) — a cycle ≈ every 75 s in market hours (AGENT_CYCLE_SLEEP_SEC=60)
python -m trading_agent.agent_supervisor
```

The live agent runs on a Raspberry Pi under systemd user units (since 2026-10-07) — see [Operations](#operations-raspberry-pi) and runbook [`08_raspberry_pi_deployment.md`](docs/runbooks/08_raspberry_pi_deployment.md). Run the agent on **one** host only.

After-hours behaviour: exits cleanly before 9:25 AM ET, after 4:05 PM ET (1:05 PM on NYSE half days, from the exchange calendar), on weekends and on holidays. Override with `FORCE_MARKET_OPEN=true` for paper testing.

---

## Strategies at a Glance

*Current as of 2026-11-28 (paper account, `STRATEGY_PRESET.json` custom profile).* Every strategy has a capped maximum loss; the evidence behind each rule is in [`docs/plans/research_credit_vol.md`](docs/plans/research_credit_vol.md) and the linked skill.

| Strategy | When it trades | Structure | Size | Exits | Skill |
|---|---|---|---|---|---|
| **Credit spreads** (bull put, iron condor / butterfly, mean-reversion) | Regime plan per ticker, every cycle; blocked in CAPITULATION and by the HighIV block | 0.18–0.28Δ short, 7–30 DTE, width 1–2.5 % of spot, positive EV over `\|Δ\|×(1+edge_buffer)` | 2 % of equity per trade × market-state multiplier; 20 % total | 50 % of credit (trailing live), 3× hard stop, strike proximity, DTE safety, regime shift | [13](docs/skills/13_preset_system_hot_reload.md), [58](docs/skills/58_market_state_playbook.md) |
| **Bounce bull put** | Bearish, RSI < 30, vol rank ≥ 30, price reclaims its 5-day high | Bull put below the 10-day low | as above | as credit spreads | [58](docs/skills/58_market_state_playbook.md) |
| **Vol-band bull put** | No other plan valid, SPY / QQQ / IWM, vol rank 50–80 (CAUTION allowed above SMA-200) | 0.25Δ, 14 DTE, ≤ 2 % wide | as above | 30 % profit target, stops as credit spreads | [70](docs/skills/70_vol_band_bull_put.md) |
| **Debit spreads & calendars** | Bearish (put debit, any vol) or low-vol fallback (call debit / calendar) | ≈ 0.50Δ long leg, one width step; debit ≤ mid × 1.05, reward/risk ≥ 1 | as above | 50 % of the debit target and stop, DTE safety, trend-change exit | [59](docs/skills/59_debit_spreads_calendars.md) |
| **Same-day momentum (0DTE)** | SPY, QQQ, IWM in that order, every day (VIX floor off on paper), slots 11:00 / 12:30 / 14:00 ET on paper (10:00 dropped 2026-11-30), only when the last 30 min moved ≥ 0.05 % with the move since 09:35; outside the market-state gate | ≈ ATM call or put debit vertical 0.68 % of spot wide in the direction of the move; skipped below 15 % of the width | 1 contract, ≤ 1 % of equity each; at most 2 open, one per ticker | ±50 % of the debit (no debounce), forced close 15:25 ET (12:25 on half days) | [72](docs/skills/72_same_day_momentum.md) |
| **LEAPS sleeve** | Once a day at 15:40 ET: a quality stock (fundamentals and estimates intact) or a price-only ETF making a confirmed turn off its 52-week low | Deep ITM LEAPS call (Δ ≈ 0.75, 9–18 months), else a call debit spread | LEAPS ≤ 10 %, spread ≤ 5 % of equity; ≤ 2 positions, ≤ 20 % total, outside the agent's risk budget | Base low − 8 % stop, ≤ 60 DTE (spread 30), a year held, spread at 90 % of width — no fixed profit target | [67 §6](docs/skills/67_quality_at_lows_sleeve.md) |
| **Wheel** (operator-approved) | `/propose` → `executor_promote`, CSP paused in CAUTION / DEFENSIVE / CAPITULATION | Cash-secured put / covered call | collateral ≤ 40 % of equity | 50 % of credit, CSP \|Δ\| ≥ 0.45 stop, assignment accepted | [40](docs/skills/40_long_term_options_evaluator.md), [55](docs/skills/55_pending_orders_promotion.md) |

**Not traded, by evidence:** bear call spreads (short calls finished in the money more often than their delta implied — off by default), put debits on high-vol days (−0.22 per $), bearish puts at 52-week lows (breakdowns rebounded in 81–90 % of cases).

**Research and records, no orders:** the intraday 0–1 DTE chain log for SPY / QQQ / IWM (skill 69), the daily vol surface (skill 66), dealer gamma (skill 68), the quality-at-lows scan rows (skill 67), the 09:00 pre-market brief and 16:20 plan for tomorrow on Telegram (skill 71).

---

## Architecture Overview

Each cycle runs two stages sequentially: monitor existing positions first, then evaluate new opportunities per ticker.

```
┌─────────────────────────────────────────────────────────────────────┐
│                       AGENT CYCLE  (agent.py)                       │
│                                                                     │
│  STAGE 1 — Monitor Open Positions                                   │
│    Position Monitor → Exit Signal Check → Order Tracker             │
│      (credit: 50 % profit at natural, 3× hard stop, strike prox.;   │
│       debit: 50 % of max profit / 50 % of debit stop; DTE safety)   │
│                                                                     │
│  STAGE 2 — Open New Positions  (per ticker)                         │
│    I·Perceive → II·Classify → III·Plan → IV·Risk → V·LLM → VI·Exec  │
│    yfinance     SMA / RSI     ChainScanner   8 guardrails           │
│    Alpaca       Bollinger     decision_      buying-power           │
│    snapshots    VIX-z gate    engine.decide  daily-DD breaker       │
│                                                                     │
│    Sentiment Pipeline runs concurrently (Tier 0/1/2 gating) and     │
│    delivers a VerifiedSentimentReport to Phase V (LLM Analyst).     │
│    Future is cancelled if Phase III/IV reject the trade.            │
└─────────────────────────────────────────────────────────────────────┘
```

> An interactive HTML diagram lives at `architecture_diagram.html`.

**SMA-50 slope units.** `MarketDataProvider.sma_slope()` returns the 5-day average **dollar change per day** of the SMA. Downstream consumers only read the sign; logs and the LLM prompt annotate `$/day` so the magnitude isn't mistaken for a percentage.

---

## Strategy Selection

*Current as of 2026-12-11 (backlog phases 1–5, the 2026-10-13 plan of record, skills 58–72).* Every cycle the agent first rates the **whole market**, then plans each ticker through a strict priority order, then gates the plan. Two playbooks run beside this per-ticker plan: the same-day momentum stage (before the market-state gate) and the once-a-day LEAPS sleeve (its own timer) — see the end of this section.

**0 · Market risk state (skill 58).** SPY vs its 20/50/200-day averages, SPY RSI, VIX, VIX/VIX3M and equity-ETF breadth → `NORMAL / CAUTION / DEFENSIVE / CAPITULATION / RECOVERY`. It sets a size multiplier (1.0 / 0.5 / 0.25 / 0, 0.5 in RECOVERY) and which strategy families may open; CAPITULATION skips all new entries. Exits are never gated.

**Per-ticker plan, first match wins:**

| Priority | Condition | Plan |
|---|---|---|
| **1** | **Mean reversion** — price touches a 3-σ Bollinger band | Mean-Reversion Spread (bear call above / bull put below) |
| 2 | **VIX inhibit** — `vix_z > +2 σ` and regime Bullish / Sideways | No trade (bear calls are off by default); Bear Call when `bear_call_enabled` |
| 3 | **Leadership bias** — `leadership_z > +1.5 σ`, Bullish / Sideways | Bull Put |
| 4 | **Oversold downtrend** — Bearish, RSI < 30 | vol rank ≥ 30: **Bounce Bull Put** once price reclaims its 5-day high close (short strike below the 10-day low), else no trade; vol rank < 30: no trade (*wait for stabilisation*) — never a bear call into RSI < 30 |
| 5 | **Regime credit plan** | Bullish → Bull Put · Bearish → **Put Debit Spread** at any volatility (Bear Call only when `bear_call_enabled`) · Sideways → Iron Butterfly (opt-in) then Iron Condor |
| 6 | **Low-volatility fallback** — the credit plan found no positive-EV candidate and vol rank < 30 | Bullish → **Call Debit Spread** · Bearish → **Put Debit Spread** · Sideways → **Calendar Spread** |

**Bear calls are off by default (2026-10-14, `bear_call_enabled = False`).** A calibration study over 2019–2026 on the 12 traded tickers (`scripts/research/calibrate_pop_rv.py`, [`docs/plans/research_pop_calibration.md`](docs/plans/research_pop_calibration.md)) found short calls finished out of the money 2–6 points *less* often than their delta implied, even in down-trends, while short puts beat theirs by 9–11 points. A bearish view is therefore expressed with a put debit spread. The Strategy Profile checkbox "Sell bear call spreads" turns them back on. Iron condors and the mean-reversion spread are unchanged.

The playbook table behind rows 4–6 (trend × volatility × RSI → playbook) lives in `market_state.playbook_for`; every journal row carries `playbook` and `playbook_implemented`.

**Then the gates, in order:** RiskManager (below) → market-state strategy gate (e.g. CAUTION blocks new bull puts / call debits / CSPs) → ladder gate → stop cool-down → total-risk sizing. A rejected plan is journaled with its reason (`risk: <first failed check>`).

**Earnings-aware expiries (skill 65).** A single-stock trade must expire before its next earnings report (`earnings_buffer_days` = 1 day before). The planner — and the scanner — pick the latest weekly expiry that ends in time; only when none is at least `earnings_min_dte` (7) days out does the ticker wait until after the report (about a week a quarter). Calendars are skipped when the far leg would cross the report. ETFs are never affected. Dates come from yfinance, cached in `trade_journal/earnings_dates.json` for 12 h.

**Trend entry filters (skill 65, shadow by default).** For directional trades (bull put, call debit / bear call, put debit):
* *Relative strength* — 20/60-day return minus SPY's, ranked across the watchlist: bullish trades need percentile ≥ `rs_min_percentile` (0.50), bearish ≤ 0.50.
* *Pullback* — bullish: price above the 50-day SMA and within `pullback_max_atr` (1.0) × ATR(14) of the 20-day SMA; bearish is the mirror.

`rs_filter_mode` / `pullback_filter_mode` = `shadow` records each verdict in the journal (`raw_signal.trend_filters`) without blocking; `live` blocks with `risk: trend: …`; `off` skips the check.

**Entry pacing (skill 61). An approved plan is submitted only after the same strategy and expiry were chosen on `entry_confirm_cycles` (3) consecutive cycles, never before `no_entry_before_et` (09:45 ET), and at most `max_new_entries_per_hour` (1) per sector; a second position on a ticker is never opened the day the first was (`ladder_same_day_entry`). Entry timing (best-priced cycle of an 8-cycle window) runs in shadow by default.

**Credit vs debit economics.**
* Credit structures need positive EV with `|Δ|` as P(ITM): `C/W ≥ |Δshort| × (1 + edge_buffer)` (one formula in three files, CI-enforced).
* Debit structures (skill 59) are not required to show model EV — their edge is the trend / range thesis. Instead the debit must be ≤ **market mid × (1 + `debit_max_overpay`)** (5 %) and reward/risk ≥ 1.0. Verticals buy the |Δ|≈0.50 leg and sell one `width_grid_pct` step out (smallest debit first); calendars sell the near (≈21 DTE) and buy the far (+28 d) strike nearest spot, payoff shape from Black-Scholes rescaled to the mid.
* All pricing uses `fill_model = "natural"` (sell at the bid, buy at the ask) — the paper account filled only at natural.
* *Mid-first ladder, shadow (2026-10-16, backlog C1):* debit verticals still go out at natural, but the agent records what offering mid → cap in 4 steps (one cycle each) would have done — the saving on orders it sent, and whether over-the-cap near misses it rejected would have filled (`debit_ladder_shadow` journal rows; `debit_ladder_mode` off / shadow). Live mode comes after about a week of evidence.

**Wheel (operator-driven, skill 40).** Cash-secured puts / covered calls are screened by MCP `wheel_screen` (fundamentals, earnings, per-leg quote gate, no CSP below the 200-day average, one ticker per sector, CSP pause in CAUTION / DEFENSIVE / CAPITULATION), staged with `/propose`, and submitted by `executor_promote` (mid → halfway → bid). The agent monitors them (50 % profit, |Δ| ≥ 0.45 stop; assignment accepted) and reconciles expiries.

**Vol-band bull put (skill 70).** When no other plan is valid on SPY / QQQ / IWM and the vol rank is in [50, 80): a 0.25Δ, 14 DTE bull put up to 2 % of spot wide, judged by its own C/W floor, with a 30 % profit target; allowed in CAUTION while SPY is above its 200-day average.

**Same-day momentum (skill 72).** At 11:00, 12:30 and 14:00 ET on the paper preset (the 10:00 default slot is dropped — its confirmation only repeats the open move; one attempt each, 20-minute window) the agent buys a ≈ ATM 0DTE debit vertical, 0.68 % of spot wide, on SPY, QQQ and IWM in that order, in the direction of each one's move since 09:35 — spot from put–call parity on the option quotes — but only when the last 30 minutes moved the same way by at least 0.05 % of spot (`same_day_confirm_min`, `same_day_confirm_min_move_pct`). 1 contract, ≤ 1 % of equity each, at most 2 open (one per ticker); the entry may pay natural + max($0.03, 8 % of natural), and a debit under 15 % of the width is skipped. Target and stop at 50 % of the debit (judged at mid) act on the first cycle; same-day exits run first in the cycle with a 5-second close-ladder step; forced close at 15:25 ET (35 min before an early close). It runs outside the market-state gate and the HighIV block (nothing is held overnight); the trading halt and total-risk cap still apply. Every slot row also records the prior session's gamma wall, the age of the day's low / high and the TWAP / VWAP alignment — record-only, for the 12-21 review (backlog §17–18). Research: `research_credit_vol.md` §10–21 — the confirmation made +0.22 per $ risked vs −0.11 unconfirmed on the first 52 logged trades; dynamic entry timing and trailing exits both tested worse than the fixed slots and ±50 % exits.

**LEAPS sleeve (skill 67 §6).** After the 15:40 ET quality-at-lows scan, a `turn` / `confirmed` row buys a deep ITM LEAPS call (Δ ≈ 0.75, 9–18 months) when one contract fits `leaps_sleeve_leaps_pct` (10 %) of equity, otherwise a call debit spread within `leaps_sleeve_spread_pct` (5 %); at most 2 positions and 20 % of equity, a 30-day cool-down after an exit. Stocks need intact fundamentals and estimates and a non-fundamental drop cause; SPY, QQQ, IWM, DIA, XLF, XLE, XLK, XLV, XLI and SMH join price-only. Exits run once a day on the underlying close: 8 % under the base low, ≤ 60 DTE (spread 30), a year held, or a spread at 90 % of its width. There is no fixed profit target — on real SPY / QQQ / IWM chains 2008–2025 a +50 % premium target averaged +4 % per trade, holding with the stop +34 % (research §13). The cycle monitor, profit trail and total-risk budget leave these positions alone.

**Z-scored leadership bias.** `LEADERSHIP_ANCHORS` in `regime.py` maps each ticker to a sibling benchmark (`SPY → QQQ`, sector ETFs → SPY, …). The latest 5-min return differential is z-scored against its own ~20-bar distribution; `z > 1.5 σ` in a Bullish/Sideways regime picks Bull Put.

**VIX inter-market gate.** `^VIX` (yfinance) z-scored over ~20 5-min bars; `vix_z > +2 σ` sets `inter_market_inhibit_bullish`: no new Bull Put / Iron Condor that cycle (with bear calls enabled, it demotes them to a Bear Call instead). Mean reversion bypasses it.

**DTE and width.** Per-strategy and per-preset (skill 13): verticals / condors / mean reversion / debit (30) / calendar near (21); the adaptive scanner sweeps `dte_grid × delta_grid × width_grid_pct`. There is no single `TARGET_DTE`.

---

## Adaptive Chain Scanner

`chain_scanner.py` replaces the legacy "single point in chain space" planner with a scored sweep. For every `(DTE, target Δshort, width)` tuple in the configured grid the scanner fetches the relevant put/call chain, picks the contract closest to target Δ, picks the protective leg `width × spot` strikes away (snapped to grid), prices the spread off NBBO mids, and scores it.

**Credit pricing — `_quote_credit`.** With the default `fill_model = "natural"` (backlog §6.1): `short_bid − long_ask` — what the paper account actually fills at. With `"mid"`: `short_mid − long_mid − fill_haircut` ($0.02), conservative side when a quote is missing. Debits use the mirror, `_quote_debit` (natural: `long_ask − short_bid`).

**Score formula:**

```
POP         ≈ 1 − |Δshort|
C/W         = credit / width
EV/$risked  = (POP × C/W − (1 − POP) × (1 − C/W)) / (1 − C/W)
annualized  = EV/$risked × (365 / DTE)
```

**Hard filters before scoring:** `POP ≥ min_pop` (default 0.55), `C/W ≥ |Δshort| × (1 + edge_buffer)` — the **edge floor** (default `edge_buffer = 0.10` → 10 % over breakeven), positive net credit, both legs quoting non-zero bid/ask.

The scanner returns `[]` when nothing passes — the agent treats this as `skipped: no edge` and journals it. Annualized score breaks ties.

**Single-source-of-truth invariant.** The same `cw_floor = |Δshort| × (1 + edge_buffer)` formula appears in `chain_scanner.py`, `risk_manager.py`, and `executor.py`. `scan_invariant_check.py` AST-walks all three sites every release; the static `MIN_CREDIT_RATIO=0.33` floor is now only used when adaptive mode is disabled.

---

## Risk Management Guardrails

Every trade must pass **all eight checks** before execution:

| # | Check | Rule |
|---|---|---|
| 1 | Plan Validity | Strategy planner found valid strikes and contracts |
| 2 | Credit-to-Width | **Adaptive**: `C/W ≥ |Δshort| × (1 + edge_buffer)`. **Static**: `C/W ≥ min_credit_ratio`. **Debit plans** (skill 59): `0 < debit ≤ max_debit` (mid × (1 + overpay)) instead |
| 3 | Sold Delta | `≤ max_delta` — credit plans only (a debit spread's sold leg is a hedge; a calendar's is ATM by design) |
| 4 | Max Loss | `≤ max_risk_pct × equity` (preset; 2 % live) × market-state size multiplier, capped by the remaining total-risk budget |
| 5 | Account Type | Must be `paper` |
| 6 | Market Hours | Market must be open |
| 7 | Underlying Liquidity | `bid/ask spread < max(LIQUIDITY_MAX_SPREAD, LIQUIDITY_BPS_OF_MID × mid)`; stale quotes (`spread/mid > STALE_SPREAD_PCT`) soft-pass with a WARNING |
| 8 | Buying Power | `available BP ≥ (1 − MAX_BUYING_POWER_PCT) × equity` |

`Max Loss = (Width − Credit) × 100` for credit structures and `Debit × 100` for debit structures. The sentiment pipeline is advisory only — it can tighten constraints, never loosen them.

**Portfolio caps (skill 37).**
* **Per ticker:** up to `max_positions_per_ticker` (2) — a second position only on a later day, with an expiration ≥ `ladder_min_gap_days` (7) from the open one, and only while the open one is at or above breakeven (add to winners only). Pending orders block the ticker.
* **Stop cool-down:** after a stop on a ticker, no new entry in the same direction (bull / bear, or the same neutral structure) for the rest of that session and `stop_cooldown_sessions` (5) more; after a second same-direction stop within 20 sessions, `stop_cooldown_repeat_sessions` (10). Raised from 1 on 2026-10-26: TLT was stopped, re-entered two sessions later and stopped again.
* **Per sector:** 2 (`sector_map.py`); counts pending orders and every submission earlier in the same cycle.
* **Total open risk:** Σ max loss of open defined-risk positions ≤ `max_total_risk_pct` (default 10 %, 20 % on the paper preset) of equity; each trade is sized into what remains; Wheel legs excluded (their collateral has its own 40 %-of-equity rule) and LEAPS sleeve positions excluded (their own 20 % cap).
* **One-direction risk (2026-10-26):** Σ max loss of bullish (or bearish) positions ≤ `max_group_direction_risk_pct` (3 %) of equity within a correlated group — rates (TLT, IEF, TLH, XLU), gold (GLD, IAU, GDX, GDXJ, SLV), US equity (SPY, QQQ, DIA, IWM, XLK, SMH) — and ≤ `max_book_direction_risk_pct` (6 %) across the book. Trades are sized into the room left and blocked below one contract (`direction_risk_cap`). Grouped tickers share one hourly entry slot. Last week every entry was a bearish put debit and TLT + XLU were one bet on yields.
* **Net delta:** each cycle the book's beta-weighted, SPY-equivalent delta is measured from the legs' deltas (`trade_journal/book_delta.json`). With `net_delta_mode = "live"` (the paper account since 2026-10-27) a candidate leaning the same way as a book past `max_net_beta_delta_pct` (30 %) is blocked (`net_delta_budget`); `"shadow"` (default) only journals it as `net_delta_shadow`.

**Shadow → live (2026-10-27).** On the paper account entry timing, the profit trail, the relative-strength and pullback filters the net-delta budget and the mid-first debit ladder (offer mid and steps up to natural, ~10 s each, then the rest at natural) run **live** (custom preset overrides). Evidence per feature: backlog §14.
* **No put-debit fallback** on `put_debit_excluded_tickers` (XLY, XLK, XLI, GDX) — their option legs quote 30–90¢ wide, so the attempt always ended in `leg_spread_wide`.
* **Market state:** size multiplier and allowed families (above). Credit stress is one of its CAUTION reasons since 2026-10-27: HYG/IEF (dividend-adjusted) ≥ 2 % under its 50-day average; CAUTION is held until it is back under 1 % (skill 68).

**Macro events & implied vs realized (skill 68, live 2026-10-27).** Short-premium structures only (credit verticals, condors, butterflies, mean reversion, bounce bull put — never debits or calendars):
* *Macro event guard:* no new trade of ≤ `macro_event_max_dte` (14) days on an equity ETF whose life holds a pending `macro_event_kinds` release (`NFP`; CPI / FOMC can be added). FOMC 2015 → 2027 and CPI / NFP from the Fed and FRED calendars (`macro_calendar.py`, refreshed weekly). Backtest: jobs-report days moved SPY / QQQ / IWM / XLK / SMH 1.4–1.9× a normal day; CPI barely, FOMC not at all close-to-close; bonds / gold / utilities exempt.
* *Implied vs realized floor:* the ticker's 30-day ATM IV (yesterday's vol-surface row) must be ≥ `vrp_min_ratio` (1.0) × its 20-day realized vol. SPY 2007–2026: under 1.0 the priced ±1σ range held 77–82 % of the time, over 1.5 it held 87–88 %. Missing IV or RV never blocks.
* Every journalled plan carries `macro_next_event`, `macro_events_in_trade`, `iv_atm_30d` and `iv_rv_ratio` so the rules can be re-tested on outcomes. Tables: `docs/plans/research_macro_vrp_credit.md`.

**Kill switch & drawdown governor (skill 62).** `python -m trading_agent.trading_halt pause --reason "…"` pauses new entries; exits, stops and profit-taking keep running. The governor pauses automatically when equity is 2 % below the day's first reading or 5 % below the week's; only `… resume` lifts it.

**Daily Drawdown Circuit Breaker.** Equity drop > `DAILY_DRAWDOWN_LIMIT` (default 5 %) from the day's open → log + `os._exit(1)`.

**Liquidation Mode.** Available BP > `MAX_BUYING_POWER_PCT` (default 80 %) → Stage 2 skipped; Stage 1 continues.

**Capital Retainment Guards.** Macro Guard (skips Bull Put when `price < SMA-200`); High-IV Block (skips ALL new entries when realized-vol IV rank > 95th percentile); RSI gate (no bear call at RSI ≤ 30, no iron condor while RSI is outside [35, 65)).

**Exits.**
* *Credit spreads:* profit target 50 % of credit judged at the natural cost to close; `HARD_STOP` at 3× credit; 50 %-of-max-loss stop; `STRIKE_PROXIMITY` (within 1 % of a short strike, optional defensive roll); `DTE_SAFETY` (15:30 ET on the last trading day before expiry); regime shift.
* *Debit spreads / calendars (skill 59):* stop at 50 % of the debit; target 50 % **of the debit paid** (verticals, `debit_profit_target_basis = "debit"` since 2026-10-08; `"max_profit"` restores the old share-of-max-profit rule) or 25 % of the debit (calendars); DTE safety on the near expiry; regime exit only on a real trend change (verticals: the opposite trend; calendars: any bullish or bearish trend, never a one-cycle mean-reversion reading); calendars also close when price drifts ≥ 3 % from the strike.
* *Wheel:* 50 % of credit; CSP |Δ| ≥ 0.45 stop; otherwise assignment is accepted.
* *Same-day momentum (skill 72):* ±50 % of the debit on the first cycle (no debounce, no trail), forced close from 15:25 ET (earlier on half days) even on an implausible mark.
* *LEAPS sleeve (skill 67 §6):* once a day on the underlying close — stop 8 % under the base low, ≤ 60 DTE (spread 30), a year held, spread ≥ 90 % of width; no fixed profit target.
* *Opening window (2026-10-13):* debounced exits wait until `no_exit_before_et` (09:45 ET) so the opening auction's wide quotes cannot trigger them; immediate exits (hard stop, strike proximity, DTE safety) never wait.
* *Debounce (2026-10-16):* a debounced exit needs the same signal on 3 **consecutive** cycles — a HOLD cycle resets the count, and cycles before 09:45 ET are not counted, so the earliest debounced exit is the third cycle after 09:45. One count per position.
* Closes go out as one multi-leg order (improved, then natural price); realized P&L is computed from the actual fills. If both prices fail, the legs close one at a time — shorts first, each waiting for the previous leg's fill — and a close that finishes over two cycles books P&L over every leg (`trade_plans/partial_close_legs.json`, skill 17 §4; the 2026-10-14 QQQ stop was first journaled at −$1,195.50 instead of −$420).
* *Profit trailing (skill 30):* `profit_trail_mode` off / shadow / live — shadow (default) records what trailing would have earned.

**Position Exit Debouncing.** Non-immediate exit signals require **3 consecutive cycles** (≈ 4 min at the ~75 s cadence). Bypassed by `HARD_STOP`, `STRIKE_PROXIMITY` and `DTE_SAFETY`.

**Live Quote Refresh at Execution.** The executor re-quotes both legs right before submission and re-validates the economics-bearing checks (credit ratio or debit cap, max loss) against the live price; debit orders go at natural, credit orders one tick inside.

**Measurement (skill 60).** Entry fills are written back into the trade plans the monitor reads; every journaled plan logs a realized-volatility POP beside the delta POP (shadow, no trading effect); MCP `get_playbook_scorecard` reports win rate / expectancy / return on risk per playbook with an advisory size after 20 trades, and each playbook's entry cost vs the market mid (`entry_cost_vs_mid`, `entry_slippage_vs_mid`). Every closed position also gets a `position_excursion` journal row — its best and worst P&L while open (skill 30) — to tune targets and stops.

---

## Operations (Raspberry Pi)

Since 2026-10-07 the live agent runs on an always-on Raspberry Pi; the Mac's launchd jobs are disabled. Full setup, cutover and rollback: runbook [`08_raspberry_pi_deployment.md`](docs/runbooks/08_raspberry_pi_deployment.md).

**Services** (systemd user units in `deploy/systemd/`, linger enabled so they start at boot):

| Unit | What it does |
|---|---|
| `trading-agent.service` | The supervisor (skill 57): one agent cycle ≈ every 75 s in NYSE hours, sleeps outside them |
| `trading-agent-data-server.service` | Data server on `127.0.0.1:8765` for the MCP tools: Schwab prices, chains (with open interest), quotes, fundamentals, plus `/news`, `/research` (analyst estimates + quality-at-lows row), `/sentiment`, and the market inputs `/macro-events`, `/credit-stress`, `/vol/{ticker}`, `/gamma/{ticker}`, `/market-context` (skill 47 §3.5–3.6) |
| `trading-agent-reviewer.timer` | Daily journal review at 16:15 ET on weekdays (skill 56) |
| `trading-agent-vol-surface.timer` | 15:50 ET on weekdays (before the close): per-ticker ATM / 25-delta IV and 7/30/60-day term structure from the data server → `trade_journal/vol_surface.jsonl` (skill 66) |
| `trading-agent-gamma.timer` | 16:05 ET on weekdays (agent idle, SPY / QQQ / IWM options still trading): dealer-gamma estimate — net GEX, flip level, call / put walls — from the data server's chains with open interest → `trade_journal/gamma_exposure.jsonl`; record only. Also refreshes the FOMC / CPI / NFP calendar weekly (skill 68) |
| `trading-agent-quality-lows.timer` | 15:40 ET on weekdays: quality-at-lows scan — 52-week-low stages, revenue growth, analyst revisions, Claude's news-reading drop cause, priced LEAPS / call-spread / CSP choices → `trade_journal/quality_lows.jsonl`; then, with `leaps_sleeve_mode: live`, the LEAPS sleeve's exits and entries (skill 67 §6; nothing on half days — the market is shut by 15:40) |
| `trading-agent-brief-premarket.timer` / `trading-agent-brief-tomorrow.timer` | 09:00 ET pre-market brief and 16:20 ET plan for tomorrow on Telegram, read-only (skill 71) |
| `trading-agent-liveness.timer` | Every 5 min in session: pages if no journal row for 10 min after 09:40 ET, `/health` fails, or `/ready` says Schwab is not returning data (dead token, 2026-10-26); one page per outage plus "recovered" (skill 64) |
| `trading-agent-dashboard.service` | Streamlit dashboard (optional, off by default) |

After a reboot: `systemctl --user is-active trading-agent trading-agent-data-server trading-agent-reviewer.timer trading-agent-liveness.timer trading-agent-vol-surface.timer trading-agent-quality-lows.timer trading-agent-gamma.timer`.

**Alerts (skill 32).** Telegram: trade opens / closes (including same-day and LEAPS sleeve trades) and the end-of-day summary — sent only on NYSE trading days, after that day's close — on the main bot (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`); errors, liveness pages and orphan-leg alerts (a spread that legged out) on the error bot (`TELEGRAM_ERROR_*`). Messages are HTML-escaped; a message Telegram still rejects is resent once as plain text.

**Operator controls.**
* **Claude Code + MCP (skill 48).** `.mcp.json` starts the `trading-agent` MCP server from `myenv`: read-only tools (`list_positions` — with contracts, total max loss, mid P&L and book totals by direction and risk group; `get_market_state`, `get_quote`, `run_scan`, `get_playbook_scorecard`, …) and slash commands `/portfolio`, `/triage`, `/propose` (stages to `pending_orders/`, never submits), `/review`, `/incident`, `/taxreview`.
* **Manual close (skill 63).** `python -m trading_agent.manual_close --ticker X` previews; `--submit` closes one spread with the atomic close and journals it as `closed` with `exit_signal="manual"`. `--strategy` / `--expiration YYYY-MM-DD` pick between positions on the same ticker. Before 10:30 ET the preview suggests waiting — first-hour paper closes often go unfilled.
* **Kill switch (skill 62).** `python -m trading_agent.trading_halt pause --reason "…"` / `resume`.
* **Holdings + watchlist digest (skill 42).** Paused since 2026-10-16 with `PORTFOLIO_ALERTS_ENABLED=false` in `.env`. To turn it back on, remove the line and restart the agent outside market hours. Fix its journal dedup write first (`log_signal() got an unexpected keyword argument 'payload'`), or it can resend within its hourly window.

**After a deploy.** The supervisor starts a fresh agent process every cycle, so agent code and `STRATEGY_PRESET.json` changes apply from the next cycle; only a change to `agent_supervisor.py` itself needs `systemctl --user restart trading-agent` (outside market hours). The timers' jobs pick up new code on their next run. The MCP server Claude Code started keeps the old code until you run `/mcp` → reconnect, so `/portfolio` can show an older preset until then.

**Schwab weekly re-login (skill 16 §4).** The refresh token lasts 7 days from the browser login (refreshes don't extend it). Telegram warns when ≤ 2 days remain. Only one machine may hold or refresh the token — the refresh token rotates.

---

## Live ↔ Backtest Unified Decision Engine

The previous biggest source of drift was that the live agent ran a `(DTE × Δ × width)` adaptive sweep through `ChainScanner.scan()` while the backtester ran a homegrown σ-distance heuristic with three separate credit-pricing modes — different strike picker, different credit pricing, different EV/POP logic, no shared code. Any change on one side could silently diverge the other.

The **May 2026 backtester rewrite** (`trading_agent/backtest/`) collapses this entirely. The backtester no longer owns *any* trading logic; it is a thin replay shim that reuses the live primitives:

```
chain_scanner.py            ← pure helpers (_quote_credit, _score_candidate_with_reason)
        │
        ▼
decision_engine.decide()    ← pure scoring entrypoint (no I/O)
        │
        ├──── ChainScanner.scan()                  (live)
        └──── trading_agent.backtest.run_one_cycle (backtest)
```

`decision_engine.decide(DecisionInput) -> DecisionOutput` is a pure function with no I/O, no calendar lookups, no broker calls. It takes `ChainSlice`s in (one expiration's `{strike, delta, bid, ask, symbol}` dicts plus the DTE), runs the full `(Δ × width)` sweep, and returns ranked `SpreadCandidate`s plus a `ScanDiagnostics` block. Live (`ChainScanner.scan`) and backtest (`run_one_cycle`) both delegate to it — neither owns the scoring logic.

**Backtest package layout** (`trading_agent/backtest/`, full reference in [`docs/skills/15_backtest_live_parity.md`](docs/skills/15_backtest_live_parity.md)):

| Module | Role |
|---|---|
| `clock.py` | Calendar-aware iterator (NYSE trading days × intraday bar times). Hybrid cadence — intraday 5-min when window ≤ ~30 days, daily otherwise. |
| `historical_port.py` | `HistoricalPort` wraps `MarketDataProvider`/yfinance with a hard cursor; reading past `now_t` raises `LookaheadError`. |
| `synthetic_chain.py` | Builds a `ChainSlice` (the dict shape `decide()` expects) from `(spot, σ-proxy, preset's strike grid)`. |
| `account.py` | `SimAccount` cash + open-market-value ledger; commission $0.65/leg. |
| `sim_position.py` | Open-spread bookkeeping with **VIX-proxy IV scaling** for re-marks: `σ_t = σ_entry × (vix_t / vix_entry)`. Exit logic delegates to `PositionMonitor._check_exit`. |
| `cycle.py` | `run_one_cycle` — single PERCEIVE → CLASSIFY → PLAN → RISK → EXECUTE step calling live `decide()` / `RiskManager` / `calculate_position_qty`. |
| `runner.py` | `BacktestRunner` drives the clock, emits a `BacktestResult` (equity curve + closed trades). |
| `streamlit/backtest_ui.py` | ~475-line UI shim (down from ~4,057 pre-rewrite). Settings → run → render. |

**Drift-prevention enforcement** lives in three places:

1. **`scan_invariant_check.py`** — AST walker (CI). Asserts (a) the `|Δshort|×(1+edge_buffer)` C/W floor formula appears in `chain_scanner.py`, `risk_manager.py`, and `executor.py`; (b) no module *outside* `chain_scanner` and `decision_engine` defines `_score_candidate`, `_score_candidate_with_reason`, or `_quote_credit`; (c) `streamlit/backtest_ui.py` contains a literal `decide(` call.
2. **Cursor-bound port.** `HistoricalPort` raises `LookaheadError` if any code path tries to read a bar past `now_t`. Removes a class of "future leakage" bugs by construction.
3. **Separate journal files.** Live writes `trade_journal/signals_live.jsonl`; backtest writes `trade_journal/signals_backtest.jsonl`. The LLM analyst corpus and the live-monitor diagnostics panel deliberately read only the live file so synthetic backtest counterfactuals can't bias guardrail recommendations. `JournalKB.__init__` accepts `run_mode={"live","backtest"}`; an unknown value raises `ValueError`.

**CI checks** (`.github/workflows/ci.yml`; see `scripts/checks/README.md`). Run every one of them locally, in CI's order, before each push:

```bash
scripts/checks/run_ci_local.sh            # invariants → SDD checks → pytest → smoke checks
scripts/checks/run_ci_local.sh --quick    # the static gates only (seconds)
```

The individual steps:

```bash
python3 scripts/checks/scan_invariant_check.py                # AST invariants
python3 scripts/checks/scan_skill_quotes_match.py             # SDD §3 quotes vs source
python3 scripts/checks/scan_skill_freshness.py                # SDD footer date vs git commit date
python3 scripts/checks/build_traceability.py                  # SDD coverage matrix (CI fails if it changes)
python3 scripts/checks/scan_dryrun_isolation.py               # live code never reads the dry-run journal
pytest tests/                                                 # full suite, incl. tests/conformance/
python3 scripts/checks/run_scan_diagnostics_check.py          # ChainScanner + decide() integration
python3 scripts/checks/run_journal_split_check.py             # JournalKB run_mode split
```

All must pass before any push to `main`. The SDD steps run before the tests, so a failing SDD check also stops the test job from running at all — from 2026-10-21 to 2026-12-11 a drifted skill quote kept the unit tests out of CI for seven weeks. The three SDD checks (`scan_skill_quotes_match`, `scan_skill_freshness`, `build_traceability`) catch spec-vs-code drift at CI time — see [Spec-Driven Development](#spec-driven-development-sdd) below. (The legacy `run_unified_backtest_check.py` and `run_live_vs_backtest_parity_check.py` were retired with the May 2026 backtest rewrite — live ↔ backtest parity is now structural since the backtest package wires through `decide()` directly.)

### Backtest Pricing Model

Per-bar credit comes from a Black-Scholes synthetic chain (`bs_price` in `trading_agent/backtest/black_scholes.py`, no scipy dependency) reconstructed from the historical spot, the preset's strike grid, and an IV proxy seeded from realised σ at entry. Daily re-marks scale that IV by the VIX ratio `vix_t / vix_entry`. This is honest within a single regime; for multi-regime backtests the intraday cadence (≤ 30 days, real 5-min spot bars) gives the most faithful exits.

**Known residual drift sources (track here so they don't get rediscovered as bugs):**

1. **Bid/ask spread modelling** — synthetic chain treats mid = bid = ask. Live fills against bid/ask, so backtest credit slightly over-estimates real credit. Compensated partially by the per-leg commission ($0.65) charged on both open and close.
2. **Mean-Reversion priority** — Priority 1 of live `plan()` is not yet wired through the backtest run-loop. Vertical (Bull Put / Bear Call) and Iron Condor coverage is full.
3. **Greeks from BS, not from chain** — listed `delta` is the BS delta at the synthetic IV, not the broker-reported Greek. Near-no-op when synthetic IV ≈ implied; can pick neighbouring strikes when they diverge.

---

## Intelligence & Sentiment Layers (Optional)

Both layers are off by default. Each degrades gracefully if its dependencies aren't installed.

### Core Intelligence Layer

`Trade Executes → Journal Entry → LLM Post-Trade Analysis → Lessons → KB → Better Decisions Next Cycle → (after 20+ trades) Fine-Tune Local Model`

| Component | File | Role |
|---|---|---|
| LLM Client | `llm_client.py` | OpenAI-compatible — Ollama, LM Studio, Claude API |
| Trade Journal | `trade_journal.py` | Full lifecycle per trade: entry, execution, exit, P&L, lessons |
| Knowledge Base / RAG | `knowledge_base.py` | File-based vector store via `nomic-embed-text`; cosine search; no external DB |
| LLM Analyst | `llm_analyst.py` | Returns approve/modify/skip — **advisory only**, can't override the risk manager |
| Fine-Tuning Pipeline | `fine_tuning.py` | Exports Chat JSONL / Alpaca / DPO formats once 20+ closed trades exist |

### Calibrated probability model (skill 66, research)

`trading_agent/prob_model.py` estimates the odds behind each strategy — a short strike finishing out of the money, a debit spread paying, a condor finishing inside, a stop level touched before expiry — from the distribution of the move to expiry in realized-vol units, conditioned on **horizon, asset group (broad / sector / alt / single), trend direction, volatility regime and market state** (the agent's own regime and market-state code replayed on 2009 → daily data). Thin situations borrow from coarser ones (shrinkage, K = 100); every month is predicted only from outcomes known before it (walk-forward), then recalibrated with isotonic regression.

Result of the 2026-10-16 run (362k samples, 166 monthly folds 2013 → 2026; full report [`docs/plans/research_prob_model.md`](docs/plans/research_prob_model.md)):

| | Log loss 2013–19 | Log loss 2020 → |
|---|---|---|
| `pop_rv` (current realized-vol POP) | 0.5836 | 0.5860 |
| Drift / fat-tail correction only | 0.5714 | 0.5774 |
| **Chosen model** | **0.5677** | **0.5735** |

- Better than `pop_rv` on all 11 strategy events; better than implied odds (^VIX / ^VXN / ^GVZ) on puts, debits and touches, slightly worse on short calls and condors (implied vol carries call skew).
- VIX/VIX3M term structure and ^SKEW were tested and dropped — they made it slightly worse.
- Volatility regime matters most: a 0.75σ short put survived 86 % in high vol vs 79 % in low; a short call 77 % vs 67.5 %. Trend direction barely moves the odds.
- **Put debits rarely paid:** a finish ≥ 0.25σ lower (about a 30-day put debit's breakeven) happened ~31 % of the time in every regime — down-trend 30.9 %, CAUTION 28.8 % — vs 41–43 % from `pop_rv` and implied odds. Call debits paid 49 %. These are expiry outcomes, not trade P&L after stops and targets.

Per-ticker skew has no free history, so `trading-agent-vol-surface.timer` (`trading_agent/vol_surface.py`) records each ticker's ATM and 25-delta IV, risk reversal, butterfly and 7/30/60-day term ratios daily from 2026-10-16, reading chains through the data server only. Skew becomes a model dimension after 3–6 months of rows. **Not used for trading yet**; phase 3 journals a shadow `pop_cal` beside `pop_delta` / `pop_rv`.

```bash
python scripts/research/calibrate_prob_model.py             # full walk-forward study, rewrites the report (~4 min)
python scripts/research/calibrate_prob_model.py --quick     # 5 tickers, one variant (smoke test)
python -m trading_agent.vol_surface --dry-run --tickers SPY # print one snapshot, append nothing
```

### Quality-at-lows scan and LEAPS sleeve (skill 67)

Finds strong companies near their 52-week low for a sentiment reason and records which long-option trade fits; since 2026-11-28 the LEAPS sleeve (§6, see [Strategy Selection](#strategy-selection)) trades the turns when `leaps_sleeve_mode` is `live`. Once a day at 15:40 ET (`trading-agent-quality-lows.timer`), for the watchlist plus `QUALITY_LOWS_EXTRA_TICKERS`, plus SPY, QQQ, IWM, DIA, XLF, XLE, XLK, XLV, XLI and SMH price-only (no fundamentals, estimates or news label):

- **Stage:** `not_near_low` → `watch` (base in the bottom 10 % of the 52-week range) → `basing` (≥ 10 sessions without a new low, RSI > 40) → `turn` (close above SMA-20 with a higher low) → `confirmed` (above SMA-50); `excluded` when quality fails or the drop is fundamental.
- **Quality:** the Wheel screen with P/E ≤ 120 and beta ≤ 3 (growth names at lows have both high).
- **Growth intact:** Schwab revenue growth (`rev_change_ttm_pct`, new 2026-10-26) and net-margin direction, plus Yahoo analyst estimates (`analyst_estimates.py`: consensus EPS change over 30 / 90 days, up / down revisions, forward revenue growth, price targets, recommendation trend — no API key).
- **Drop cause:** `fundamental` (growth not intact), `sector` (the sector ETF fell ≥ 60 % as far), `sentiment`, or `unclear`.
- **Why did it drop (Claude):** for names near a low that pass quality, 30 days of news (Alpaca news API + Yahoo RSS) and the row's numbers go to Claude through the logged-in `claude` CLI, which labels the drop `sentiment` / `sector` / `fundamental` / `unclear` and cites the news items it used. Citations of items that were not sent are dropped, and a label with no valid citation becomes `unclear`. Journalled as `llm_cause` beside the rule-based cause; it does not change the stage.
- **Structure** at a turn, priced from the data server's chains: LEAPS call (Δ ≈ 0.75, 9–18 months) by default; call debit spread up to the 52-week high when implied vol > 1.3 × realized; a budget-fitting spread; a fixed-width spread (≈ 10 % of the price wide, for blue chips); a cash-secured put at the base; nothing within 14 days of earnings. Sized to 2 % of equity in premium (CSP: 15 % in cash); `affordable` names the first that fits, and `affordable_alt` the first that fits a 5 % cap (`*_alt` fields), so the two caps can be compared.
- **Shares** are priced too: fractional shares worth 7.5 % of equity, cut so a close at the stop (8 % under the base low) loses at most 1.5 %. On a ~$29k account, blue chips above about $300 (HD, MSFT, COST, LLY…) fit no option structure even at 5 % — shares are the way in (skill 67 §3.4a).

Backtest of the price signal alone (6 years, 38 tickers, stock returns): median trade +1.7 % vs SPY over the same dates, win 51 % — no edge by itself; the quality / growth / revision filters are what the shadow rows test. Details and the quality-only subset: skill 67 §3.6.

```bash
python -m trading_agent.quality_lows --dry-run              # full scan, print, append nothing
python -m trading_agent.quality_lows --report               # latest day's watch / basing / turn names
python -m trading_agent.quality_lows --dry-run --no-llm     # same, without the Claude news label
python -m trading_agent.drop_cause_llm NFLX                 # Claude's drop-cause label for one recorded name
python -m trading_agent.analyst_estimates NFLX ORCL         # analyst summary for a few tickers
python scripts/research/quality_lows_backtest.py --years 6  # price-signal backtest (~5 min)
```

### Daily journal review (skill 56)

At 16:15 ET `trading_agent.daily_reviewer_main` summarizes the day's journal (opens, closes with P&L and exit reason, rejection reasons, realized P&L, preset, the agent's `TICKERS` list and the dashboard watchlist, the market-state snapshot with its VIX zone, shadow trend-filter verdicts, alerts) and asks an LLM for observations plus at most one preset and one watchlist proposal. Proposals go to `pending_preset_updates/` for the operator — the reviewer never trades (an AST check forbids order imports). Output: `daily_reviews/<date>.json`, `/review` in Claude Code.

With `TRADING_AGENT_REVIEWER_LLM=claude_cli` (set by the Pi's reviewer unit since 2026-10-14) the review runs through the logged-in `claude` CLI (`trading_agent/claude_reviewer.py`) — no API key, no tools, no MCP servers. It keeps **one session across days** (`trade_journal/reviewer_session.json`) so each review can compare with earlier days, and rotates after 20 reviews or 60k context tokens, carrying the last 5 days' observations into the new session. ≈ 5k context tokens on day 1, growing ≈ 3k a day. Without the variable, the OpenAI-compatible client (Ollama by default) is used.

### Multi-Source Sentiment Pipeline

A `SentimentPipeline` facade (`sentiment_pipeline.py`) runs concurrently in a background thread during every cycle and delivers a `VerifiedSentimentReport` to the LLM Analyst at Phase V. Three tiers of gating prevent redundant local-LLM calls within the per-cycle budget (a cycle runs about every 75 s).

| Tier | Gate | When it fires | LLM calls |
|---|---|---|---|
| **0** | Earnings calendar short-circuit | yfinance reports a scheduled earnings date within `EARNINGS_CALENDAR_LOOKAHEAD_DAYS` (default 7) | None — deterministic `event_risk=1.0` |
| **1** | Content-hash cache | SHA-1 fingerprint over normalised evidence matches a previously-produced `VerifiedSentimentReport` | None — replays cached verified report |
| **2** | Full chain | Evidence changed — runs NewsAggregator → FinGPT specialist → reasoning verifier | FinGPT + verifier |

The cache only ever holds **post-verifier** results, so Tier 1 never weakens the no-hallucination guarantee.

**Source authority weights** (overridable via `NEWS_SOURCE_WEIGHTS_JSON`):

| Source | Weight | Auth | Captures |
|---|---|---|---|
| SEC EDGAR 8-K / 10-Q | 1.00 | None (free REST) | Material events, earnings, insider changes |
| Federal Reserve RSS | 0.95 | None | FOMC statements, rate decisions |
| Yahoo Finance | 0.70 | None | General financial news |
| Twitter / X cashtag | 0.50 | Bearer token | Breaking news, retail momentum |
| Reddit r/options, r/stocks | 0.45 | PRAW | Options-specific sentiment |
| Reddit r/wallstreetbets | 0.35 | PRAW | High-noise retail sentiment |

**FinGPT specialist** — local Ollama model returns a `SentimentReport` with `sentiment_score`, `event_risk`, `confidence`, `recommendation`, `key_themes`, `reasoning`.

**Reasoning verifier** — independent stronger model (`qwq:32b` / `deepseek-r1:32b` locally, or Claude via `VERIFIER_PROVIDER=anthropic`) cross-checks every claim in FinGPT's reasoning against raw evidence. Outputs `verified_sentiment_score`, `verified_event_risk`, `hallucination_flags`, `agreement_score`, `evidence_mapping`. Falls back to passing through the original report unchanged when unavailable.

**Lifecycle.** The pipeline owns its own single-worker `ThreadPoolExecutor` and is used as a context manager from `agent._run_cycle`:

```python
with SentimentPipeline.from_config(cfg.intelligence) as pipeline:
    for ticker in tickers:
        fut = pipeline.submit(ticker, regime, price, rsi, iv_rank, strategy)
        # ... Phase III + IV
        if not (plan.valid and verdict.approved):
            fut.cancel()             # don't waste a local LLM call
        sentiment = fut.result() if fut else None
        # ... Phase V + VI
# pool.shutdown(wait=True) here — every Future belongs to exactly one cycle
```

---

## Streamlit Dashboard

```bash
pip install "streamlit>=1.42.0" "plotly>=6.0.0" "watchdog>=3.0,<5"
streamlit run trading_agent/streamlit/app.py
```

| Tab | Features |
|---|---|
| **📡 Live Monitoring** | Agent Start / Stop / Dry-Run · cycle PID · equity · **Daily P&L (realized + unrealized)** · regime badge · **cycle-staleness beacon** · open positions · **Closed Today** + **Close Failures Today** panels · equity curve · 8-guardrail status · agent log · Strategy Profile applier · journal expander |
| **📊 Backtesting** | Date range · multi-ticker · timeframe (1Day / 5Min) · Live Quote Refresh · **Unified Decision Engine** toggle (preset selector) · simulated P&L · per-regime bars · equity + drawdown · trade log · CSV / JSON / Journal export |
| **🤖 LLM Extension** | Chat with local Ollama model (RAG over `signals_live.jsonl`) · Optimize Strategy → one-click `.env` update |
| **📊 Watchlist** | Persistent ticker watchlist (`knowledge_base/watchlist.json`) · multi-timeframe regime table (1d / 4h / 1h / 15m / 5m) · ADX strength badge · VIX-z macro strip · 4-row Plotly chart (Price + overlays / Volume / Oscillators / Trend) with 6 timeframes (5m → 1d) and indicator toggles. **Read-only — never imports `decision_engine`, `chain_scanner`, `executor`, or `risk_manager`.** |

**Refresh model.** Refresh is event-driven via `watchdog`. A single per-process `Observer` (wrapped in `@st.cache_resource`) watches `trade_journal/` and `trade_plans/`; loaders cache by `(version, mtime, size)` so unrelated reruns hit the cache and only real journal writes invalidate. Default tick is `LIVE_MONITOR_REFRESH_SECS=3` (was 30). Kill switches: `WATCHDOG_DISABLE=1` (fall back to mtime polling) and `WATCHDOG_FORCE_POLLING=1` (NFS / network mounts where inotify is unavailable).

**Broker-state gating.** Alpaca account / positions / clock fetches in the Live Monitor are TTL-cached (`BROKER_STATE_TTL_SECS=30`) and **only run when the agent loop is started** — opening Streamlit alone makes zero broker calls. A manual `↻ Refresh broker state` button is shown when the loop is stopped, for ad-hoc inspection.

### Operator surfaces (added 2026-05-06)

Three pre-live-trading visibility additions worth knowing about:

**Daily P&L tile.** The metric row's "Unrealized P&L" became "Daily P&L" — sum of unrealized from open positions PLUS realized from today's `action="closed"` rows. The split is rendered as the delta caption (`realized $+80 / unrealized $-20`). After the first close of the day the headline number now reflects true daily performance instead of just open-position drift.

**Cycle-staleness beacon.** Sits below the metric row. When the loop is running but the latest journal timestamp is more than 5 minutes old, an orange warning appears; over 10 minutes, a red error directing the operator to logs and the Stop/Start orphan-sweep path. Suppressed when the loop is stopped (the operator already knows nothing's running).

**Closed Today + Close Failures Today.** Two collapsible panels below Open Positions. **Closed Today** counts only complete fills (all legs accepted); **Close Failures Today** filters to `action="close_failed"` rows where Alpaca rejected one or more legs (PDT, uncovered, insufficient buying power) and the position is still open on the broker. The Failures panel auto-expands when any ticker is in a 60-min cooldown and renders a 🚨 manual-intervention banner with the cooldown deadline. Pre-cooldown rows show progress as `2/3` in the Streak column.

See [`docs/skills/17_close_failure_and_cooldown.md`](docs/skills/17_close_failure_and_cooldown.md), [`docs/skills/18_order_submission_idempotency.md`](docs/skills/18_order_submission_idempotency.md), and [`docs/skills/19_journal_schema.md`](docs/skills/19_journal_schema.md) for the underlying mechanics.

### Strategy Profile

The Live Monitoring tab has a Strategy Profile expander that controls the four knobs that meaningfully change credit-spread economics: short-leg |Δ|, DTE per strategy, spread-width policy, C/W floor. Picking a profile + a directional bias and clicking **Apply** writes `STRATEGY_PRESET.json`; the agent subprocess re-reads it at the start of every cycle.

| Profile | Δ-short | DTE (Vert / IC / MR) | Width | C/W floor | Risk/trade | Approx. POP |
|---|---|---|---|---|---|---|
| Conservative | 0.15 | 35 / 45 / 21 | 2.5 % × spot | 0.20 | 1 % | ~85 % |
| **Balanced** (default) | 0.25 | 21 / 35 / 14 | 1.5 % × spot | 0.30 | 2 % | ~75 % |
| Aggressive | 0.35 | 10 / 21 / 7  | $5 fixed     | 0.40 | 3 % | ~65 % |
| Custom | sliders | sliders | sliders | sliders | sliders | — |

**Directional-bias filter.** Restricts which classifier outputs the agent will trade. Fires immediately after Phase II so disallowed regimes short-circuit before sentiment / chain fetch. Mean-reversion is always allowed (the 3-σ touch override is a fear-spike signal, not a directional view).

**Where the preset is applied.** `agent.__init__` calls `load_active_preset()` and forwards the knobs into `StrategyPlanner` + `RiskManager`; `strategy._pick_expiration(kind=...)` honours the per-strategy DTE override; `strategy._pick_spread_width` honours `width_mode`; `agent._process_ticker` calls `regime_is_allowed(regime, bias)` after classify and writes `action="skipped_bias"` to the live journal on rejection.

The **Custom** profile exposes every other preset field too. Recent additions: "Earnings & trend entry filters" (skill 65), "Stop cool-down (sessions)" beside the ladder controls (skill 37), and "Mid-first ladder (C1)" with its step count and cycles per step under "Debit stop" (skill 59).

`STRATEGY_PRESET.json` is written atomically (temp + rename). Missing / malformed JSON falls back to **Balanced** (logged) so a fresh install is always operational without touching the dashboard.

### Backtest Quote Model

After the May 2026 rewrite (skill 15) the backtester no longer hits Alpaca for an "is the live quote still good?" refresh — every per-bar credit comes from the Black-Scholes synthetic chain (`trading_agent/backtest/synthetic_chain.py`) reconstructed from the historical spot, the preset's strike grid, and an IV proxy seeded from realised σ at entry. Re-marks scale that IV by the VIX ratio. This eliminates the previous `_SNAPSHOT_FRESH_DAYS` heuristic and the "is this entry too old to refresh?" gating logic; a backtest that reaches the same `(spot, σ, VIX)` triple twice deterministically produces the same credit twice.

Regression: `tests/test_backtest/test_black_scholes.py`, `tests/test_backtest/test_synthetic_chain.py`, `tests/test_backtest/test_sim_position.py`.

### Watchlist Tab

A read-only analyst surface for multi-timeframe regime monitoring. Add tickers via the input row, persist them across restarts (`knowledge_base/watchlist.json`, atomic temp+rename writes), and view each ticker's regime / ADX / IV-rank across five timeframes simultaneously.

**Multi-timeframe regime parity.** `multi_tf_regime.classify_multi_tf` reuses `RegimeClassifier._determine_regime` — the same pure rule the live agent uses on daily bars — fed intraday bars at `1d / 4h / 1h / 15m / 5m`. There is no fork of regime logic. SMA windows scale per timeframe (`(50, 200)` for 1d, `(20, 50)` for intraday). The "TF agree" column is the share of timeframes whose trend matches each ticker's longest interval — 100% means fully aligned across the stack.

**Hybrid intraday data path.** `MarketDataProvider.fetch_intraday_bars(ticker, interval)` pulls history from yfinance (chart depth: 5m/15m/30m capped at 60 days; 4h synthesised via `df.resample("4h")` from 60m) and overlays the right-most live tick from the Alpaca snapshot when available. Cached for 60s by `(ticker, interval)` so a Streamlit rerun within the refresh window is free.

**Chart panel.** A 4-row Plotly subplot stack (Price · Volume · Oscillators · Trend) with collapsible rows. Indicators include SMA-50/200, Bollinger Bands, ATR bands, full Ichimoku Kinkō Hyō (Tenkan / Kijun / Cloud), RSI(14), Stoch RSI, MACD(12,26,9), and ADX(14). All indicators are pure pandas/numpy in `watchlist_chart.py` — no `pandas-ta`, no `TA-Lib`, no `numba` (the latter has no Python 3.13+ wheels yet, which broke an earlier prototype). The ADX line on the chart and the strength badge in the table use the same `_adx_series` math so they cannot drift.

**Architectural safety.** `watchlist_ui.py` and `watchlist_chart.py` import only `market_data`, `multi_tf_regime`, `regime`, `watchlist_store`, plus `streamlit` / `plotly`. They explicitly **do not import** `decision_engine`, `chain_scanner`, `executor`, or `risk_manager` — the watchlist is a display surface and cannot influence trade decisions even by accident.

**Refresh model.** `@st.cache_data(ttl=WATCHLIST_REFRESH_SECS)` (default 60s) keyed on `(ticker, intervals_tuple, refresh_token)`. The `↻ Refresh` button bumps the token for immediate invalidation; otherwise the cache self-expires every minute so yfinance doesn't get rate-limited.

Regression: `tests/test_market_data.py::TestFetchIntradayBars`, `tests/test_multi_tf_regime.py`, `tests/test_watchlist_store.py`, `tests/test_watchlist_chart.py`.

---

## Multi-provider market data

The agent supports three market-data providers behind the `MarketDataPort` protocol, dispatched per-surface via env vars. Alpaca remains the execution broker regardless — only the **data plane** is swappable.

| Provider | Options + Greeks | Real-time NBBO | Notes |
|---|---|---|---|
| `alpaca` (default) | yes | only on paid OPRA tier (`indicative` is 15-min delayed on free) | Same creds the executor uses |
| `schwab` | yes (real-time) | yes — free for Schwab brokerage holders | OAuth 2.0; tokens rotate every 30 min, re-auth weekly |
| `yahoo` | **no** (returns `None`) | **no** | yfinance — fine for charts/regime, unsupported for the live trading surface |

**Per-surface routing.** The factory walks `MARKET_DATA_PROVIDER_<SURFACE>` → `MARKET_DATA_PROVIDER` → `alpaca`. Recognised surfaces: `LIVE` (the agent's cycle), `WATCHLIST` (the dashboard's chart + regime tab and market-open badge), `BACKTEST` (reserved). Example mixed config:

```bash
MARKET_DATA_PROVIDER=alpaca               # global default
MARKET_DATA_PROVIDER_LIVE=schwab          # agent trades on real-time Schwab quotes
MARKET_DATA_PROVIDER_WATCHLIST=alpaca     # dashboard reads Alpaca
MARKET_DATA_PROVIDER_BACKTEST=yahoo       # backtester reads yfinance
```

The watchlist tab's resolved provider is logged at startup (`MarketData factory: surface='watchlist' → provider=alpaca`).

### Schwab one-time setup

Only required if any surface is set to `schwab`.

1. Register an app at [developer.schwab.com](https://developer.schwab.com/) → "Add a new app", select "Individual Developer", set the redirect URI to `https://127.0.0.1:8182`, choose API Product = **Trader API**. Wait for the status to change to "Ready For Use".
2. Add the credentials to `.env`:
   ```
   MARKET_DATA_PROVIDER_LIVE=schwab
   SCHWAB_CLIENT_ID=<your app key>
   SCHWAB_CLIENT_SECRET=<your app secret>
   SCHWAB_REDIRECT_URI=https://127.0.0.1:8182
   ```
3. Run the one-time authorization-code exchange. The CLI reads only the shell environment, so load `.env` first:
   ```bash
   python -c "from dotenv import load_dotenv; load_dotenv('.env'); from trading_agent.schwab_oauth import main; raise SystemExit(main(['login']))"
   ```
   The CLI prints a Schwab login URL — open it in a browser logged into your Schwab account, click Approve. Schwab redirects to `https://127.0.0.1:8182/?code=…&session=…`. Your browser will show a "connection refused" page (expected — nothing's running on port 8182), but the URL bar contains the authorization code. Paste the full URL back into the same CLI prompt **within about 30 seconds** (the code expires; relaying it through chat or another machine is too slow); it extracts the code, exchanges it for tokens, and persists to `~/.schwab_tokens.json`.
4. Verify with the same one-liner and `main(['status'])`.

**Refresh-token lifetime is 7 days, counted from the browser login.** The 30-min access token refreshes silently inside the agent loop, but every 7 days you need to re-run `login`. From 2026-10-13 the agent tracks the deadline from the login itself (`refresh_days_left()`) and sends a Telegram reminder after the close when ≤ 2 days remain. Only one machine may hold the token file.

**Why a manual login at all?** OAuth's authorization-code flow requires the brokerage account holder to physically click "Approve" once. This is regulatory (data-access consent) and can't be bypassed by storing your username/password — that would violate Schwab's TOS and their API rules.

### Symbol-format note

Schwab option symbols are **space-padded** (`"AMZN  220617C03170000"`); the rest of the agent uses **compact OCC** (`"AMZN220617C03170000"`). Translation happens at the adapter boundary, so the agent always speaks compact OCC. If you ever see a padded symbol in `signals_live.jsonl` or a trade plan, that's a leak worth filing.

See [skill 16](docs/skills/16_market_data_provider_routing.md) for the deeper architectural reference.

---

## Setup & Configuration

### 1. Install

```bash
pip install -r requirements.txt

# optional sentiment-pipeline deps (each degrades gracefully if absent)
pip install praw>=7.7.0        # Reddit
pip install tweepy>=4.14.0     # Twitter / X
pip install anthropic>=0.40.0  # Claude verifier
```

### 2. Configure `.env`

A minimal `.env` is shown in [Quickstart](#quickstart). The full reference follows.

#### Core trading

| Variable | Default | Description |
|---|---|---|
| `TICKERS` | `SPY,QQQ` | Comma-separated underlyings. Live (2026-10-15): SPY QQQ IWM DIA XLF XLE TLT GLD EEM GDX META AMZN XLK XLV XLY XLI SMH XLU |
| `DRY_RUN` | `true` | Log plans; don't submit orders |
| `MODE` | `dry_run` | `live` or `dry_run` |
| `MAX_RISK_PCT` | `0.02` | Max loss per trade as fraction of equity |
| `MIN_CREDIT_RATIO` | `0.33` | Minimum credit / spread width (static mode only) |
| `MAX_DELTA` | `0.20` | Max abs delta of sold strike |
| `EDGE_BUFFER` | `0.10` | Adaptive C/W margin over breakeven; required `C/W = |Δshort| × (1 + edge_buffer)` |
| `SCAN_MODE` | `adaptive` | `adaptive` activates the scanner + Δ-aware C/W floor; `static` falls back to legacy planner |
| `DAILY_DRAWDOWN_LIMIT` | `0.05` | Kill process if equity drops > N % in one day |
| `MAX_BUYING_POWER_PCT` | `0.80` | Enter Liquidation Mode at > N % BP used |
| `LIQUIDITY_MAX_SPREAD` | `0.05` | Absolute floor of underlying bid/ask gate ($) |
| `LIQUIDITY_BPS_OF_MID` | `0.0005` | Slope of bid/ask gate (5 bps × mid). Effective threshold = `max(LIQUIDITY_MAX_SPREAD, LIQUIDITY_BPS_OF_MID × mid)` |
| `STALE_SPREAD_PCT` | `0.01` | Stale-quote threshold; soft-passes with WARNING |
| `FORCE_MARKET_OPEN` | `false` | Bypass market-hours check (paper testing) |
| `ALPACA_STOCKS_FEED` | `iex` | `iex` (free) or `sip` (paid SIP) |
| `ALPACA_OPTIONS_FEED` | `indicative` | `indicative` (free, 15-min delayed) or `opra` (paid real-time) |
| `MARKET_DATA_PROVIDER` | `alpaca` | Global default provider — `alpaca`, `schwab`, or `yahoo`. See "Multi-provider market data" below. |
| `MARKET_DATA_PROVIDER_LIVE` | _(inherits)_ | Per-surface override for the trading agent loop |
| `MARKET_DATA_PROVIDER_WATCHLIST` | _(inherits)_ | Per-surface override for the Watchlist tab + market-open badge |
| `MARKET_DATA_PROVIDER_BACKTEST` | _(inherits)_ | Reserved — backtester currently uses its own historical port |
| `PORTFOLIO_ALERTS_ENABLED` | `true` | Hourly holdings + watchlist Telegram digest (skill 42). **`false` on the Pi since 2026-10-16** (paused at the operator's request) |
| `TRADING_AGENT_VOL_SURFACE` | `trade_journal/vol_surface.jsonl` | Where the daily skew / term-structure snapshot is appended (skill 66) |
| `TRADING_AGENT_GAMMA` | `trade_journal/gamma_exposure.jsonl` | Where the daily dealer-gamma rows are appended (skill 68) |
| `TRADING_AGENT_MACRO_EVENTS` | `trade_journal/macro_events.json` | Refreshed FOMC / CPI / NFP dates, merged over the built-in table (skill 68) |
| `TRADING_AGENT_QUALITY_LOWS` | `trade_journal/quality_lows.jsonl` | Where the daily quality-at-lows shadow rows are appended (skill 67) |
| `TRADING_AGENT_ANALYST_CACHE` | `trade_journal/analyst_estimates.json` | 20-hour cache of Yahoo analyst estimates / revisions (skill 67) |
| `QUALITY_LOWS_LLM_CAUSE` | `true` | `false` skips the Claude news-reading drop-cause label in the quality-at-lows scan (skill 67 §3.6a) |
| `TRADING_AGENT_DROP_CAUSE_MODEL` | `sonnet` | Model the `claude` CLI uses for the drop-cause label (empty = the CLI default) |
| `QUALITY_LOWS_EXTRA_TICKERS` | `JNJ,LLY,PG,KO,WMT,COST,XOM,CAT,HD,UNH` | Non-watchlist names the quality-at-lows scan also screens (comma list; empty = watchlist only) |
| `SCHWAB_CLIENT_ID` / `_SECRET` / `_REDIRECT_URI` | _(empty)_ | Required when any surface is set to `schwab`. See setup walkthrough. |
| `SCHWAB_TOKEN_PATH` | `~/.schwab_tokens.json` | Where the OAuth helper persists access + refresh tokens |
| `LOG_MAX_BYTES` | `10485760` | Per-file log rotation threshold (10 MB) |
| `LOG_BACKUP_COUNT` | `7` | Rollover files retained |

#### Streamlit dashboard

| Variable | Default | Description |
|---|---|---|
| `LIVE_MONITOR_REFRESH_SECS` | `3` | Live Monitor fragment auto-refresh tick (was 30 pre-watchdog) |
| `BROKER_STATE_TTL_SECS` | `30` | TTL on cached Alpaca account/positions/clock fetches |
| `WATCHLIST_REFRESH_SECS` | `60` | TTL on per-ticker multi-timeframe classification cache (Watchlist tab) |
| `WATCHDOG_DISABLE` | `0` | Set to `1` to disable the journal `Observer` (cache keys go to mtime+size only) |
| `WATCHDOG_FORCE_POLLING` | `0` | Set to `1` for `PollingObserver` on NFS / network mounts where inotify is unavailable |

#### Core Intelligence (analyst)

| Variable | Default | Description |
|---|---|---|
| `LLM_ENABLED` | `false` | Master switch for the LLM intelligence layer |
| `LLM_PROVIDER` | `ollama` | `ollama`, `lmstudio`, `openai`, `anthropic` |
| `LLM_BASE_URL` | `http://localhost:11434` | LLM API endpoint |
| `LLM_MODEL` | `mistral` | Primary reasoning model |
| `LLM_EMBEDDING_MODEL` | `nomic-embed-text` | Embeddings model for RAG |
| `LLM_TEMPERATURE` | `0.3` | Analyst sampling temperature |
| `LLM_MAX_TOKENS` | `2048` | Analyst response cap |
| `LLM_TIMEOUT` | `60` | Analyst HTTP timeout (s) |
| `TRADE_JOURNAL_DIR` | `trade_journal` | Trade lifecycle logs |
| `KNOWLEDGE_BASE_DIR` | `knowledge_base` | RAG vector store |

All three LLM callers (analyst, FinGPT, verifier) share the same `make_llm_client(role, cfg)` factory so their parameters live in one place.

#### Sentiment pipeline

| Variable | Default | Description |
|---|---|---|
| `FINGPT_ENABLED` | `false` | Enable sentiment pipeline |
| `FINGPT_MODEL` | `qwen2.5-trading` | Ollama model for FinGPT analysis |
| `FINGPT_NEWS_LIMIT` | `10` | Max headlines from yfinance fallback |
| `FINGPT_CACHE_TTL` | `300` | FinGPT in-process cache TTL (s) |
| `FINGPT_TEMPERATURE` | `0.1` | Keep deterministic |
| `FINGPT_MAX_TOKENS` | `512` | Short JSON cap |
| `FINGPT_TIMEOUT` | `45` | HTTP timeout (s) |
| `NEWS_SOURCES` | `yahoo,sec_edgar,fed_rss` | Comma-separated source keys |
| `NEWS_LOOKBACK_HOURS` | `24` | How far back to fetch news |
| `NEWS_MAX_ITEMS_PER_SOURCE` | `20` | Items per source per cycle |
| `NEWS_CACHE_TTL` | `240` | Per-`(ticker, source)` cache TTL (s) |
| `NEWS_SOURCE_WEIGHTS_JSON` | _(empty)_ | JSON object overriding `DEFAULT_SOURCE_WEIGHTS` |
| `REDDIT_CLIENT_ID` / `_SECRET` | _(empty)_ | PRAW credentials — enables all Reddit sources |
| `REDDIT_USER_AGENT` | `TradingAgent/1.0` | PRAW user agent |
| `TWITTER_BEARER_TOKEN` | _(empty)_ | Twitter API v2 Bearer token |
| `VERIFIER_ENABLED` | `false` | Enable reasoning-model verification |
| `VERIFIER_PROVIDER` | `ollama` | `ollama` (local) or `anthropic` (cloud) |
| `VERIFIER_MODEL` | `qwq:32b` | Verifier model |
| `VERIFIER_API_KEY` | _(empty)_ | Anthropic key when `VERIFIER_PROVIDER=anthropic` |
| `VERIFIER_TEMPERATURE` | `0.15` | Low but non-zero — reasoning models benefit |
| `VERIFIER_MAX_TOKENS` | `2048` | Response cap |
| `VERIFIER_TIMEOUT` | `90` | HTTP timeout (s) — reasoning is slower |
| `EARNINGS_CALENDAR_ENABLED` | `true` | Tier-0 short-circuit |
| `EARNINGS_CALENDAR_LOOKAHEAD_DAYS` | `7` | Tier-0 firing window |
| `EARNINGS_CALENDAR_REFRESH_HOURS` | `12` | Per-ticker earnings cache freshness |
| `SENTIMENT_HASH_CACHE_SIZE` | `32` | Tier-1 LRU cap; TTL auto-scales to `max(NEWS_CACHE_TTL, FINGPT_CACHE_TTL)` |

### 3. Run

```bash
python -m trading_agent.agent              # paper trading
python -m trading_agent.agent --dry-run    # log plans, no orders
python -m trading_agent.agent --env /path/to/.env

# tests
python run_tests.py                        # full repo suite
pytest tests/ -v                           # equivalent
scripts/checks/run_ci_local.sh             # everything CI runs — use before every push
```

After-hours: exits cleanly before 9:25 AM ET, after 4:05 PM ET, and on weekends. Override with `FORCE_MARKET_OPEN=true`.

---

## Data Sources

| Source | Purpose | Auth |
|---|---|---|
| Yahoo Finance | Regime detection (SMA / RSI / BB), backtest history, `^VIX` | None |
| Alpaca Market Data | Real-time snapshots, option chains, Greeks | API key |
| Alpaca Paper API | Order execution, account equity, market clock | API key |
| SEC EDGAR | 8-K / 10-Q (sentiment pipeline) | None |
| Federal Reserve RSS | FOMC statements (sentiment pipeline) | None |
| Reddit | r/wsb, r/stocks, r/options (sentiment pipeline) | PRAW |
| Twitter / X | Cashtag stream (sentiment pipeline) | Bearer token |

---

## Project Structure

```
trading-agent/
├── .env                              # API keys + config (not committed)
├── requirements.txt
├── README.md
├── architecture_diagram.html
├── setup_intelligence.sh             # Ollama setup helper
├── run_tests.py
│
├── trading_agent/
│   ├── agent.py                      # Orchestrator: two-stage cycle, timeout guard, sentiment pipeline
│   ├── config.py                     # AppConfig + IntelligenceConfig
│   ├── ports.py                      # Hexagonal protocols: MarketDataPort, BrokerPort, SentimentReadout
│   ├── market_profile.py             # MarketProfile (TZ, session bounds, trading-day oracle)
│   ├── logger_setup.py
│   │
│   │   # ── Core Phases ──
│   ├── market_data.py                # Phase I — yfinance + Alpaca (TTL cache, parallel, split timeouts, fetch_intraday_bars)
│   ├── regime.py                     # Phase II — SMA / RSI / Bollinger / VIX-z
│   ├── multi_tf_regime.py            # Multi-timeframe regime wrapper (reuses _determine_regime, no shadow scorer)
│   ├── strategy.py                   # Phase III — strike selection, nearest-Friday DTE
│   ├── chain_scanner.py              # Phase III — adaptive (Δ × DTE × width) sweep
│   ├── decision_engine.py            # Pure scoring entrypoint shared by live + backtest
│   ├── calendar_utils.py             # NYSE trading-day oracle (lazy lru_cache)
│   ├── strategy_presets.py           # Conservative / Balanced / Aggressive presets
│   ├── risk_manager.py               # Phase IV — 8-guardrail validator
│   ├── executor.py                   # Phase VI — mleg execution + HTML report
│   ├── trade_plan_report.py
│   ├── watchlist_store.py            # Persistent JSON watchlist (atomic writes, RLock for nested CRUD)
│   │
│   │   # ── Position Management ──
│   ├── position_monitor.py
│   ├── order_tracker.py
│   ├── profit_trail.py               # Trailing profit (shadow/live) + position excursions
│   ├── fill_reconciler.py            # Writes entry fills back into trade plans
│   ├── manual_close.py               # Operator close CLI (skill 63)
│   ├── journal_reconcile.py          # Closes journal opens the broker already closed
│   │
│   │   # ── Portfolio risk & pacing ──
│   ├── market_state.py               # Whole-market risk state + playbook table (skill 58)
│   ├── debit_policy.py               # Debit / calendar / bounce constants (skill 59)
│   ├── debit_ladder.py               # Mid-first debit entry ladder, shadow (backlog C1, skill 59)
│   ├── prob_model.py                 # Calibrated probability model, walk-forward (skill 66)
│   ├── vol_surface.py                # Daily per-ticker skew / term-structure snapshot (skill 66)
│   ├── quality_lows.py               # Quality-at-lows scan: 52-week-low stages, fundamentals, priced structures (skill 67)
│   ├── leaps_sleeve.py               # LEAPS sleeve: trades the scan's turns, daily exits (skill 67 §6)
│   ├── same_day_momentum.py          # Same-day 0DTE SPY / QQQ / IWM momentum debit helpers (skill 72)
│   ├── intraday_chain_log.py         # 0–1 DTE chain snapshots for research (skill 69)
│   ├── session_brief.py              # 09:00 pre-market brief, 16:20 plan for tomorrow (skill 71)
│   ├── macro_calendar.py / macro_vol_gates.py  # FOMC/CPI/NFP dates, macro-event + IV/RV entry gates (skill 68)
│   ├── gamma_exposure.py             # Daily dealer-gamma record, SPY/QQQ/IWM (skill 68)
│   ├── analyst_estimates.py          # Analyst estimates / revisions from Yahoo, cached (skill 67)
│   ├── drop_cause_llm.py             # "Why did it drop" label from 30 days of news via the claude CLI (skill 67)
│   ├── position_caps.py              # Per-ticker ladder, per-sector, total-risk, direction-risk caps, stop cool-down (skill 37)
│   ├── book_delta.py                 # Book beta-weighted net delta + budget (skill 37, E4)
│   ├── book_view.py                  # Open book with contracts / total risk for list_positions + reviewer (F6)
│   ├── entry_filters.py              # Relative strength + pullback filters (skill 65)
│   ├── entry_confirmation.py         # Entry confirmation, rate limit, timing (skill 61)
│   ├── trading_halt.py               # Kill switch + drawdown governor (skill 62)
│   ├── playbook_scorecard.py         # Per-playbook stats, entry cost vs mid (skill 60)
│   ├── shadow_pop.py                 # Realized-vol POP beside delta POP (skill 60)
│   │
│   │   # ── Wheel ──
│   ├── wheel_policy.py / wheel_lifecycle.py / executor_promote.py / pending_orders_writer.py
│   │
│   │   # ── Ops & alerts ──
│   ├── agent_supervisor.py           # Long-running cycle wrapper (skill 57)
│   ├── liveness.py                   # Liveness watchdog (skill 64)
│   ├── telegram_notifier.py          # Telegram alerts (skill 32)
│   ├── exception_monitor.py          # Error paging + silenced-exception counts (skill 34)
│   ├── daily_reviewer.py / daily_reviewer_main.py / claude_reviewer.py   # EOD review (skill 56)
│   ├── schwab_oauth.py / market_data_schwab.py / market_data_factory.py  # Data providers (skill 16)
│   ├── mcp/                          # MCP server for Claude Code (skill 48)
│   ├── data_server/                  # Read-only data server, localhost:8765 (Schwab + news/research)
│   │
│   │   # ── Backtesting ──
│   ├── backtest/
│   │   ├── black_scholes.py         # Pure stdlib BS pricing + Greeks (no scipy)
│   │   ├── clock.py                 # NYSE-calendar iterator (intraday vs daily cadence)
│   │   ├── historical_port.py       # Cursor-bound MarketDataProvider wrapper (LookaheadError)
│   │   ├── synthetic_chain.py       # Builds ChainSlice from (spot, σ, strike grid)
│   │   ├── account.py               # SimAccount cash + open-market-value ledger
│   │   ├── sim_position.py          # Open-spread bookkeeping + VIX-proxy IV scaling
│   │   ├── cycle.py                 # run_one_cycle: PERCEIVE → CLASSIFY → PLAN → RISK → EXECUTE
│   │   └── runner.py                # BacktestRunner — drives the clock, emits BacktestResult
│   │
│   │   # ── Core Intelligence ──
│   ├── journal_kb.py                 # Always-on signal logger (live | backtest split)
│   ├── trade_journal.py              # Full-lifecycle trade logging
│   ├── knowledge_base.py             # File-based RAG vector store
│   ├── llm_client.py                 # OpenAI-compatible client + make_llm_client(role) factory
│   ├── llm_analyst.py                # Pre/post-trade LLM analysis
│   ├── fine_tuning.py                # Training data export (JSONL / Alpaca / DPO)
│   │
│   │   # ── Sentiment Pipeline ──
│   ├── sentiment_pipeline.py         # Tier-0/1/2 facade, cycle-scoped pool
│   ├── earnings_calendar.py          # Tier-0 + cached next-earnings dates for expiry choice (skill 65)
│   ├── sentiment_cache.py            # Tier-1
│   ├── news_aggregator.py            # Tier-2 — NewsItem + NewsAggregator; ticker_news (Alpaca + Yahoo RSS, 30 days) for skill 67
│   ├── fingpt_analyser.py            # Tier-2 — FinGPT specialist
│   ├── sentiment_verifier.py         # Tier-2 — Reasoning verifier
│   │
│   └── streamlit/
│       ├── app.py                    # 4-tab dashboard entrypoint
│       ├── live_monitor.py           # Live tab — broker-gated, watchdog-driven refresh
│       ├── backtest_ui.py            # Backtest tab — thin shim around trading_agent.backtest.BacktestRunner
│       ├── llm_extension.py          # LLM tab — RAG over signals_live.jsonl
│       ├── watchlist_ui.py           # Watchlist tab — multi-tf regime table + macro strip
│       ├── watchlist_chart.py        # Watchlist tab — 4-row Plotly chart, pure-pandas indicators
│       ├── file_watcher.py           # Per-process Observer + version counters
│       └── components.py
│
├── trade_journal/                    # Auto-created
│   ├── trades/
│   ├── index.json
│   ├── stats.json
│   ├── signals_live.jsonl            # Always-on live-mode signal log
│   ├── signals_backtest.jsonl        # Backtest-mode signal log (deliberately separate)
│   └── signals_*.md                  # Human-readable mirrors
│
├── trade_plans/                      # Per-ticker trade-plan files + partial_close_legs.json
├── deploy/systemd/                   # Pi services and timers
├── ops/launchd/                      # Mac launchd plists (disabled since the Pi move)
├── .claude/                          # Slash commands, subagents for Claude Code
├── scripts/checks/                   # CI + local drift gates
├── scripts/research/                 # Offline studies (POP calibration, market-state validation, calibrated probability model)
├── docs/skills/ · docs/runbooks/ · docs/plans/
├── knowledge_base/                   # RAG vector store (LLM layer) + watchlist.json (Watchlist tab)
└── logs/
```

---

## Signal Journal Format

Live cycles append one JSON object per line to `trade_journal/signals_live.jsonl`; backtests append to `trade_journal/signals_backtest.jsonl`. The two files use identical schema. When the sentiment pipeline is active each record also carries `fingpt_sentiment`, `fingpt_event_risk`, `fingpt_recommendation`, `fingpt_agreement`, `fingpt_hallucination_flags`, and `fingpt_verified_by`.

**Action values** (main ones): `dry_run`, `submitted`, `rejected`, `closed`, `close_failed`, `dry_run_close`, `warning`, `skipped_by_llm`, `skipped_existing`, `skipped_liquidation_mode`, `skipped_bias`, `skipped_rsi_gate`, `skipped_defense_first`, `skipped_pdt_blocked`, `skipped_total_risk_cap`, `skipped_entry_rate`, `skipped`, `error`, `cycle_timeout`, `daily_drawdown_circuit_breaker`, `market_state`, `trading_halt_set` / `_cleared`, `telegram_alert_sent`, `silenced_exception`, `position_reconciled`, `position_excursion`, `profit_trail_shadow`, `entry_timing_shadow`, `debit_ladder_shadow`. Full schema reference: [`docs/skills/19_journal_schema.md`](docs/skills/19_journal_schema.md).

**Material actions bypass the dedup gate** — `submitted`, `closed`, `close_failed`, `error`, `warning`, `dry_run`, `dry_run_close`, `position_excursion`, `debit_ladder_shadow`, and the alert / silenced-exception rows — so successive cycles never silently suppress them. Rejection-spam actions (`rejected`, `skipped_*`) get per-ticker dedup with periodic heartbeat rows (every 12 cycles by default).

**`close_failed`** (added 2026-05-06) tags a partial-fill close where one or more legs were rejected by Alpaca (PDT, uncovered, insufficient buying power); the position is **still open on the broker**. After 3 consecutive partial fills on a single ticker the agent enters a 60-min cooldown and the dashboard's Close Failures Today panel renders a 🚨 manual-intervention banner. See [`docs/skills/17_close_failure_and_cooldown.md`](docs/skills/17_close_failure_and_cooldown.md).

**Trend filters and earnings** (skill 65): rows for a directional plan carry `trend_filters` (`direction`, `blocked`, each check's `ok` / `reason` / metrics); single-stock rows with a report ahead carry `earnings_date` and `earnings_expiry_cap`.

**Realized P&L** is `raw_signal.net_unrealized_pl` on the `closed` row, with `pl_source` = `fill` (from broker fills), `signal_mark` (the exit-time mark, when fills are unknown) or `fill_corrected` (fixed by hand, with a `pl_correction` note). The exit-time mark is kept as `signal_mark_pl`.

**`warning`** (added 2026-05-06) is emitted by `JournalKB.log_warning(source=...)` when a vendor retry budget is exhausted — order submission timed out N times, Schwab OAuth refresh failed N times, position fetch failed N times. Carries the `client_order_id` (when applicable) so an operator can search the broker UI to confirm whether any attempt landed.

### `scan_results` block (adaptive scanner only)

When the active preset is in adaptive mode, every `plan()` invocation that runs the chain scanner also writes a `raw_signal.scan_results` block — the single source of truth for *why* the scanner picked / rejected each ticker (populated even when zero candidates pass).

```jsonc
"scan_results": {
  "scan_mode":        "adaptive",
  "side":             "bull_put",
  "edge_buffer":      0.10,
  "min_pop":          0.55,
  "candidates_total": 0,
  "selected_index":   -1,
  "top_k":            [],
  "diagnostics": {
    "grid_points_total":    16,
    "grid_points_priced":   12,
    "expirations_resolved": 4,
    "rejects_by_reason":    {"cw_below_floor": 11, "no_long_contract": 1},
    "best_near_miss": {
      "expiration":   "2026-05-15",
      "dte":          14,
      "short_strike": 590.0,
      "long_strike":  585.0,
      "short_delta":  -0.20,
      "credit":       0.95,
      "width":        5.0,
      "cw_ratio":     0.19,
      "cw_floor":     0.22,
      "pop":          0.80,
      "ev":          -0.04
    }
  }
}
```

**How to read it.** When `candidates_total == 0` the answer to *"why didn't the scanner trade?"* is in two fields: `rejects_by_reason` (which filter dominated) and `best_near_miss` (how close the chain came). If `cw_ratio` is close to `cw_floor`, one click of `EDGE_BUFFER` toward zero unblocks the trade; if they're far apart, the chain isn't paying enough — wait or skip.

**Reject-reason taxonomy** (stable string keys):

| Key | Meaning |
|---|---|
| `no_chain` | `fetch_option_chain()` returned empty for that expiration |
| `no_short_contract` | No contract matches the target Δ |
| `no_long_contract` | No protective strike at requested width (grid too sparse) |
| `non_positive_width` | Snapped width came out as 0 or negative |
| `dte_non_positive` | Resolved expiration is today or earlier |
| `pop_below_min` | `1 − |Δshort| < min_pop` (Δ-target grid too aggressive) |
| `credit_non_positive` | `bid_short − ask_long ≤ 0` |
| `credit_ge_width` | Credit ≥ width — would be a debit, not a credit |
| `cw_below_floor` | `C/W < |Δ| × (1 + edge_buffer)` — most common in thin-premium regimes |
| `leg_spread_wide` | A leg's bid-ask is wider than both `max_leg_spread_cents` and `max_leg_spread_pct_mid` of its mid (skill 29) — the most common put-debit reject on the smaller sector ETFs |
| `debit_above_fair` | Debit structures: natural debit > market mid × (1 + `debit_max_overpay`) |
| `reward_risk_below_min` | Debit verticals: (width − debit) ÷ debit < `debit_min_reward_risk` |

Debit scans also carry `diagnostics.ladder_candidate` (2026-10-16, backlog C1): the cheapest pair rejected only for `debit_above_fair` that a mid-first ladder could still trade — leg symbols, `natural`, `mid`, `cap`, `reward_risk_at_cap`. The ladder shadow tracks it (skill 59).

---

## Spec-Driven Development (SDD)

This project follows a Spec-Driven Development workflow: every architectural concept is documented as an atomic "skill" file before the corresponding code is shipped, and CI verifies the spec and code never drift apart. CI gates plus local checks and two workflow helpers enforce this mechanically (full list: [`scripts/checks/README.md`](scripts/checks/README.md)).

**Where the specs live.** Each concept is one file under `docs/skills/NN_short_name.md` (currently 64 skills, numbered 00–72). The format is fixed: theory → math → reference Python (quoted verbatim from source) → edge cases → cross-references → footer dated to the last verification. `CLAUDE.md` documents the SDLC contract; `CONTRIBUTING.md` operationalises it into commands.

**The CI gates** (`.github/workflows/ci.yml` runs all of them on every push):

| Gate | What it asserts |
|---|---|
| `scan_invariant_check.py` | AST-level architectural invariants (C/W formula parity, no shadow scorers, backtest wires through `decide()`) |
| `scan_skill_quotes_match.py` | Every skill's §3 first code-line still appears verbatim in the cited source. Catches signature drift. |
| `scan_skill_freshness.py` | Every skill's footer date ≥ the last commit date (UTC) of every cited source file. Catches forgotten footer re-stamps — any commit to a cited file, even an unrelated one, needs the skill re-checked and re-stamped (`TZ=UTC date -I`). |
| `scan_dryrun_isolation.py` | Production code never reads `signals_dryrun.jsonl`. |
| `build_traceability.py` + `git diff --exit-code` | The skill ↔ source ↔ test coverage matrix at `docs/traceability.md` is in sync with the repo. |
| `pytest tests/` (3.11 / 3.12 / 3.14) | The full suite, including `tests/conformance/` (documented math/behavior asserted against the live implementation). Runs only after the gates above pass. |

**The two workflow helpers** (run on demand, not gates):

| Script | Use case |
|---|---|
| `scripts/specify_new_feature.py NAME` | Scaffolds `docs/skills/NN_NAME.md` + `tests/conformance/test_skill_NN_NAME.py` from the template. Forces spec-first (the conformance test fails until the spec is authored). |
| `scripts/checks/check_skill_updates_for_diff.py` | Pre-commit helper. Reads the current diff, prints a checklist of which skills cite the changed source files. Wire into `.git/hooks/pre-commit` to enforce locally. |

**The coverage map.** `docs/traceability.md` is auto-generated and committed. It surfaces orphan source files (paths with no skill) and orphan skills (skills with no conformance test) — useful both for back-fill prioritisation and for sanity-checking that new code didn't escape the spec layer.

**The principle.** Specs are the source of truth. When the code says one thing and the spec says another, the question is "did the spec change?" — not "is the spec wrong?". This inversion is what makes the whole pipeline work, and what catches the kind of subtle drift that produced the 2026-05-15 GLD dashboard incident (see [skill 28's §4](docs/skills/28_position_monitor_spread_grouping.md) for that worked example).

Run all of it locally with `scripts/checks/run_ci_local.sh` before pushing. For the rationale, the war story, and the full toolchain in one place, see `CONTRIBUTING.md` Step 5.
