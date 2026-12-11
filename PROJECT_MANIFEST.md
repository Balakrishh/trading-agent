# Defined-Risk Options Agent — Project Manifest

A concise, citation-backed handoff document for cross-LLM context transfer. Every claim below is grounded in `file:line` references so a new collaborator can verify against the source instead of trusting prose.

Last verified: 2026-05-22 against repo state at HEAD.

---

## 1. Core Strategy Logic

### 1a. DTE targeting — per-strategy, dashboard-configurable, preset-driven
**There is no single `TARGET_DTE`.** DTE is one of three values controlled per-strategy via the preset system.

**Built-in presets** (`trading_agent/strategy_presets.py:142-191`):

| Preset | Vertical DTE | Iron Condor DTE | Mean Reversion DTE | Notes |
|---|---|---|---|---|
| Conservative | 35 | 45 | 21 | ~85 % POP, far-OTM |
| **Balanced (default)** | **21** | **35** | **14** | ~75 % POP, baseline |
| Aggressive | 10 | 21 | 7 | ~65 % POP, near-ATM |

Plus a **Custom slot** (`strategy_presets.py:218-232`) that starts from Balanced and applies user overrides.

**Streamlit controls** (`trading_agent/streamlit/live_monitor.py:808-820`)
- `dte_vertical` slider, range `5–60`
- `dte_iron_condor` slider, range `7–60`
- `dte_mean_reversion` slider, range `3–30`
- `dte_window_days` slider, range `1–14` — sets the ± tolerance around each target DTE
- Adaptive scan mode adds a `dte_grid` text input (`live_monitor.py:868-872`); default `(7, 14, 21, 30)` from `PresetConfig.dte_grid`.

**Persistence + hot reload** (`strategy_presets.py:1-17, 235+`)
- Active preset is serialized to `STRATEGY_PRESET.json` at the repo root.
- The agent subprocess re-reads this file at the start of every cycle (≈75 s; `AGENT_CYCLE_SLEEP_SEC`, skill 57) — changes from the dashboard apply on the next tick without restart.
- Missing / malformed file → fall back to `BALANCED` (`strategy_presets.py:199`).

**Ranges per strategy** are derived from `target_dte ± dte_window_days` (`strategy_presets.py:99-112`):
```python
dte_range_vertical       = (max(1, dte_vertical       - dte_window_days), dte_vertical       + dte_window_days)
dte_range_iron_condor    = (max(1, dte_iron_condor    - dte_window_days), dte_iron_condor    + dte_window_days)
dte_range_mean_reversion = (max(1, dte_mean_reversion - dte_window_days), dte_mean_reversion + dte_window_days)
```

**Legacy fallback only** — `trading_agent/strategy.py:122-123` defines `TARGET_DTE = 35` and `DTE_RANGE = (28, 45)` as **class-level defaults** that are used **only** when the constructor's `dte_vertical`/`dte_iron_condor`/`dte_mean_reversion` kwargs are `None` (`strategy.py:177-179`). The Streamlit dashboard always passes per-strategy values explicitly, so these class constants are not what production runs against.

If you see "50 DTE" or any single-DTE claim in older notes, that's **stale**. The live system is per-strategy and per-preset.

### 1b. Adaptive spread width formula — also preset-driven
**Floor formula** at `trading_agent/strategy.py:653-685` (`_pick_spread_width()`):

```
candidate = max(SPREAD_WIDTH, 3 × strike_grid_step, 0.025 × spot_proxy)
snapped   = grid * max(1, int(round(candidate / grid + 0.4999)))
```

- `SPREAD_WIDTH = 5.0` is the legacy floor (`strategy.py:121`).
- The `3 × grid` term keeps the wing at least three strikes wide on illiquid grids.
- The `0.025 × spot_proxy` term scales width to **2.5 % of underlying price** so a $400 SPY contract gets a $10 wing while a $40 stock gets a $1 wing.
- The final snap rounds **up** to the next grid increment via the `+ 0.4999` bias.

**Preset overrides the constants.** The dashboard exposes a width-mode radio (`pct_of_spot` vs `fixed_dollar`) at `live_monitor.py:825-847` plus a value slider:
- `pct_of_spot`: 0.5 % – 5.0 % of spot (Conservative 2.5 %, Balanced 1.5 %)
- `fixed_dollar`: $1 – $25 (Aggressive default $5)

In **adaptive scan mode**, `width_grid_pct` (default `(0.010, 0.015, 0.020, 0.025)`) is swept as part of the `(DTE × Δ × width)` cross-product, scored by `EV_per_$risked = (POP×C/W − (1−POP)×(1−C/W)) / (1−C/W)`, and the highest-EV candidate that clears the `edge_buffer` floor wins (`strategy_presets.py:43-93`).

### 1c. Relative Strength Bias (a.k.a. Leadership z-score)
Defined in `trading_agent/regime.py`, consumed in two trade-routing places.

**Definition** (`trading_agent/regime.py:138-176`)
- `RegimeAnalysis.leadership_anchor: str` — the sibling ticker we compare against (sector ETF for single names, broad-market ETF for sectors).
- `RegimeAnalysis.leadership_zscore: float` — Z-scored 5-min return differential of `(ticker - anchor)` over `LEADERSHIP_WINDOW_BARS` bars.
- `RegimeAnalysis.leadership_signal_available: bool` — **added 2026-05-02**. Distinguishes "RPC failed / no data" from "real 0 σ reading." Without this flag the UI can't tell `+0.000` (genuine) from `+0.000` (default).
- Anchor map: `LEADERSHIP_ANCHORS` at `regime.py:36-88`. 15 ETFs + 25 large-cap single names. Helper `leadership_anchor_for(ticker)` (`regime.py:91-110`) falls back to SPY for unmapped tickers.

**Bias threshold:** `|z| > 1.5 σ`.

**Consumers:**
- `trading_agent/strategy.py:268-278` — when regime is SIDEWAYS, leadership z > 1.5 σ routes to a Bull Put.
- `trading_agent/thesis_builder.py:38-65` — fires Bull Put justification text when z > 1.5.
- `trading_agent/streamlit/watchlist_ui.py` — read-only display only; no trade routing influence.

### 1d. Strategy dispatch (current as of 2026-10-15)
`StrategyPlanner.plan()` in `trading_agent/strategy.py`, first match wins: mean reversion (3-σ band) → VIX inhibit (no trade; a bear call only when `bear_call_enabled`) → leadership bias (bull put) → **oversold playbooks** (bearish + RSI < 30: bounce bull put once price reclaims the 5-day high close, else no trade) → **regime credit plan** (bull put / iron butterfly → iron condor; bearish → **put debit spread** at any volatility, since `bear_call_enabled = False` by default from 2026-10-14 — skill 59 §4, POP calibration study `docs/plans/research_pop_calibration.md`) → **low-volatility fallback** when the credit plan finds nothing (call debit / put debit / calendar). The routing table is `market_state.playbook_for(regime, vol_rank, rsi)` (skill 58); debit structures are scored in `decision_engine.decide_debit_spread` / `decide_calendar` (skill 59) and carried as `SpreadPlan` with `net_credit = −debit` and a `max_debit` cap. Strategy-name constants: `debit_policy.py` (debit / calendar / bounce), `wheel_policy.py` (CSP / covered call). Full table: README "Strategy Selection".

**Expiries end before earnings** (skill 65): `StrategyPlanner.plan` caps every single-stock leg at `next earnings − earnings_buffer_days` (scanner via `ChainScanner.max_expiration`, static / debit / calendar via `_capped`), and returns a no-trade plan only when no weekly ≥ `earnings_min_dte` fits. After planning, directional trades pass the **trend filters** (relative strength vs SPY, pullback to the 20/50-day SMA; `entry_filters.py`) — shadow by default.

Before planning, the **market risk state** (skill 58) sets a size multiplier and the allowed strategy families for the cycle; after planning, RiskManager → market-state gate → ladder gate → total-risk sizing (skill 37).

### 1e. Regime classifier (single source of truth)
- `trading_agent/regime.py:200+` — `RegimeClassifier._determine_regime(...)` is the **only** rule. The watchlist's multi-timeframe wrapper at `trading_agent/multi_tf_regime.py:_classify_intraday` reuses this exact rule on intraday bars; it does not implement a shadow scorer.
- `BOLLINGER_NARROW_THRESHOLD = 0.04` (`regime.py:199`) — Bollinger width below 4 % is classified SIDEWAYS.
- `VIX_INHIBIT_ZSCORE = 2.0` (`regime.py:117`) — VIX 5-min Δ z > 2 σ inhibits new bullish-premium openings.

### 1f. Architectural invariants (enforced by `scripts/checks/scan_invariant_check.py`)
1. **Single C/W floor formula** `|Δ|×(1+edge_buffer)` exists in `chain_scanner.py`, `risk_manager.py`, and `executor.py`.
2. **Single scoring source** — scoring primitives only in `chain_scanner.py` and `decision_engine.py`. No shadow scorers in any other module.
3. **Backtester wires through `decision_engine.decide()`** — `streamlit/backtest_ui.py` must contain at least one `decide(` call. Live and backtest paths share one decision function. See skill 15.

4. **No backtest imports in live modules** (`streamlit/*`, agent path).

A new LLM should run `python scripts/checks/scan_invariant_check.py` after any structural change. The C/W floor (invariant 1) applies to **credit** structures only; debit structures use `chain_scanner.debit_ceiling(mid, overpay)` — one source, rechecked by RiskManager and the executor.

### 1f-bis. Broker-interaction safety (added 2026-05-06)
Four runtime invariants that aren't AST-enforceable but are equally critical for live trading. See skills 17 and 18.

1. **`client_order_id` on every `POST /v2/orders`.** Generated client-side once per plan, reused across up to 2 retry attempts. Alpaca dedupes server-side so a network-blip retry can never produce a doubled position. Source: `executor.py:_submit_order_with_idempotency`.
2. **Position-fetch fails closed.** `position_monitor.fetch_open_positions` returns `Optional[List]`; `None` means "I don't know what's open." Stage 2 short-circuits on `None` to prevent duplicate submissions. 2-attempt retry with 0.5s backoff added 2026-05-06.
3. **Per-leg close books every leg (2026-10-14).** When the atomic close falls back to per-leg DELETEs, each DELETE waits for the previous leg's fill (the unfilled short buy-back made Alpaca refuse the long sale as "uncovered"), and legs closed by an unfinished close are kept in `trade_plans/partial_close_legs.json` so the cycle that finishes the spread books realized P&L over all legs. Source: `executor.py:_settle_per_leg_close`. Skill 17 §4.
4. **Partial-close zombie detection.** After `PARTIAL_CLOSE_COOLDOWN_THRESHOLD=3` consecutive partial fills on a single ticker, auto-close is suppressed for `CLOSE_COOLDOWN_MINUTES=60` and the dashboard renders a 🚨 manual-intervention banner. Pre-cooldown rows show streak (1/3, 2/3) so the lockout doesn't surprise. Source: `agent.py:_record_partial_close`, `agent.py:_journal_close_event`, `streamlit/live_monitor.py:_render_close_failures_today`.

### 1g. Strategy Profile preset system — the central control surface
`trading_agent/strategy_presets.py` bundles the four knobs that meaningfully change credit-spread economics into a single `PresetConfig` dataclass: `max_delta`, per-strategy DTE (vertical / iron condor / mean reversion), spread-width policy, C/W floor, max account risk %, directional bias, and the adaptive scan grids.

**Three built-in profiles + Custom** (`strategy_presets.py:142-197`):
- `CONSERVATIVE` — `max_delta=0.15`, vertical 35d / IC 45d / MR 21d, 2.5 % spot width, C/W ≥ 0.20, 1 % account risk
- `BALANCED` (default) — `max_delta=0.25`, vertical 21d / IC 35d / MR 14d, 1.5 % spot width, C/W ≥ 0.30, 2 % account risk
- `AGGRESSIVE` — `max_delta=0.35`, vertical 10d / IC 21d / MR 7d, $5 fixed width, C/W ≥ 0.40, 3 % account risk
- `Custom` — starts from Balanced, applies user overrides from the dashboard

**Two scan modes** (`strategy_presets.py:44-51`):
- `static` — single `(Δ, DTE, width)` point from scalar fields, C/W gated by `min_credit_ratio`. Original behaviour.
- `adaptive` — sweep grid `dte_grid × delta_grid × width_grid_pct`, score each by `EV_per_$risked`, pick the highest-scoring candidate that clears `edge_buffer` (default 10 % over breakeven), or **sit out** if none do.

**Persistence:** `STRATEGY_PRESET.json` at the repo root. Hot-reloaded by the agent subprocess every cycle (≈75 s) (`strategy_presets.py:8-12`).

**Dashboard panel:** `live_monitor.py:780+` "Strategy Profile" expander.

**Field groups added 2026-10-05** (all defaulted, in `to_summary_line()` and the Strategy-Profile panel): `fill_model` (natural pricing), `market_state_enabled`, debit / calendar / bounce playbooks (`debit_*`, `calendar_*`, `bounce_*`), Wheel (`csp_*`, `cc_*`), `max_total_risk_pct`, `max_positions_per_ticker` + `ladder_min_gap_days`. Live custom preset: 2 % per trade, 10 % total, 2 per ticker.

**Why a new LLM should care:** when changing strategy behavior, change the **preset**, not class-level constants in `strategy.py`. The constants are legacy fallbacks. The preset is the live control surface and the only thing the dashboard, the agent, and the backtester all read from.

---

## 2. Hardware & Environment Profile

### 2a. Hardware (recommendation, not enforcement)
**Live host since 2026-10-07: a Raspberry Pi** (`myrasberrypi.local`, Linux ARM64) running the agent, data server, daily reviewer and liveness watchdog as systemd user units from `deploy/systemd/` (runbook 08). The Mac's launchd jobs are disabled; only one host may run the agent or hold the Schwab token.

The runtime imposes no hardware lock. Profile guidance lives in `setup_intelligence.sh`:
- `setup_intelligence.sh:23` — "tuned for Apple Silicon Pro/Max with 64-128 GB RAM"
- `setup_intelligence.sh:172` — `PROFILE=high-mem` is for "64-128 GB unified-memory Macs, RTX 6000, etc."
- A single comment in `trading_agent/sentiment_verifier.py:23` references the user's "M5 Pro Max" — informational only.

**Treat 128 GB RAM as a profile target, not a hard prerequisite.** The live trading loop, regime classifier, and Streamlit UI run on commodity hardware. Memory pressure shows up only when running large local LLMs alongside the agent.

### 2b. LLM backend
- **Default: Ollama**, configured via `trading_agent/llm_client.py:30,42` (`provider="ollama"`).
- **Dispatch** at `llm_client.py:73-110` supports `ollama / openai / anthropic / lmstudio`.
- The sentiment verifier (`trading_agent/sentiment_verifier.py:252,332`) supports the same set with an Anthropic path when `VERIFIER_PROVIDER=anthropic`.
- **Daily reviewer (skill 56)** runs through the logged-in `claude` CLI on the Pi (`TRADING_AGENT_REVIEWER_LLM=claude_cli`, `trading_agent/claude_reviewer.py`): one session resumed across days, rotated after 20 reviews or 60k context tokens. Ollama is not installed on the Pi.
- **MLX is NOT integrated.** If a downstream LLM was told "OLLAMA/MLX backend," correct that assumption — MLX would be a new integration, not an existing one.

### 2c. Network access requirements
- Alpaca paper-api: `https://paper-api.alpaca.markets/v2` (`market_data.py:111`)
- Alpaca data: `https://data.alpaca.markets/v2` (`market_data.py:110`)
- yfinance for historical daily bars and ^VIX
- Optional: Reddit (PRAW), Twitter (Tweepy) for sentiment, configured via env vars

---

## 3. Tech Stack & Integration

### 3a. Python
- Runtime: **Python 3.10.12** (verified by `python --version` in repo root).
- CI matrix tests **3.11 and 3.12** (`.github/workflows/ci.yml:53`).
- No explicit `python_requires` floor in `requirements.txt`. New code should be 3.10+ compatible (no `match` statements with patterns added in 3.11+, no `tomllib`).

### 3b. Top-level dependencies (`requirements.txt`)
- Market data: `yfinance`, `alpaca-py`, `pandas_market_calendars`
- Numerics: `pandas`, `numpy`, `scipy`
- Config: `python-dotenv`, `requests`
- Testing: `pytest`, `pytest-mock`
- UI: `streamlit`, `plotly`, `watchdog`
- LLM (optional): `anthropic`
- Sentiment (optional): `praw`, `tweepy`

### 3c. Alpaca configuration
- **Stocks feed default: `iex`** (`market_data.py:435`, env var `ALPACA_STOCKS_FEED`).
- **Options feed default: `indicative`** (`market_data.py:646`, env var `ALPACA_OPTIONS_FEED`).
- Paper trading is the default; live URLs would need to be overridden via `alpaca_base_url`.
- IEX feed limitation: thin volume on sector ETFs (XLF, XLK, XLY, XLE, XLV, XLP, XLC, XLB, XLU, XLRE) means `get_5min_return_series` often returns `None` for these on weekends or after the open-bar-skip cut. Setting `ALPACA_STOCKS_FEED=sip` requires a paid SIP subscription.

### 3c-bis. Multi-provider market-data routing (added 2026-05-05)
The market-data plane is now hexagonal — three providers live behind the
same `MarketDataPort` Protocol and the surface chooses one via env var.
Alpaca is still the **execution broker** in every config; only the data
plane is swappable.

- `MarketDataProvider` (`market_data.py`) — Alpaca; default.
- `SchwabMarketDataProvider` (`market_data_schwab.py`) — real-time
  options + Greeks via Schwab Trader API (OAuth 2.0, 30-min access /
  7-day refresh tokens, `python -m trading_agent.schwab_oauth login`
  for the one-time consent flow).
- `YahooMarketDataProvider` (`market_data_yahoo.py`) — yfinance only;
  options return `None`, live bid/ask returns `None`.  Suitable for
  Watchlist + future Backtest surfaces.

`build_market_data_provider(...)` in `market_data_factory.py` walks
`MARKET_DATA_PROVIDER_<SURFACE>` → `MARKET_DATA_PROVIDER` → `alpaca`.
Surfaces wired through the factory: agent live cycle (`agent.py:156`,
`surface="live"`), Watchlist tab (`watchlist_ui.py:_get_data_provider`,
`surface="watchlist"`), and the dashboard's market-open badge
(`live_monitor.py:_is_market_open_cached`, `surface="live"`).  The
`_fetch_account_cached` callsite stays Alpaca-direct intentionally —
account state has no equivalent shape on Schwab/Yahoo.

See [`docs/skills/16_market_data_provider_routing.md`](docs/skills/16_market_data_provider_routing.md)
for OCC symbol translation, IV-percent normalization, and the auth
failure modes the adapter surfaces.

### 3d. Streamlit UI (4 tabs in `trading_agent/streamlit/app.py:52-73`)
1. **Live Monitoring** — `live_monitor.py`
2. **Backtesting** — `backtest_ui.py` (rewritten 2026-05-04; ~475 lines, down from ~4,057. All trading logic now lives in `trading_agent/backtest/` and reuses live primitives.)
3. **LLM Extension** — `llm_extension.py`
4. **Watchlist** — `watchlist_ui.py` (read-only analyst view, no trade routing)

The Watchlist tab is **architecturally isolated**: it does not import `decision_engine`, `chain_scanner`, `executor`, or `risk_manager`, so changes there cannot affect trade decisions.

### 3e. Backtest package — `trading_agent/backtest/` (new 2026-05-04)
A small replay harness that **wires through live primitives** instead of reimplementing them. See [`docs/skills/15_backtest_live_parity.md`](docs/skills/15_backtest_live_parity.md).

- `clock.py` — calendar-aware iterator (NYSE trading days × intraday bar times). Hybrid cadence: intraday 5-min when window ≤ ~30 days, daily otherwise (yfinance 5-min API limit).
- `historical_port.py` — `HistoricalPort` wraps `MarketDataProvider`/yfinance with a hard cursor; reading past `now_t` raises `LookaheadError`.
- `synthetic_chain.py` — builds a `ChainSlice` (the dict shape `decide()` expects) from `(spot, σ-proxy, preset's strike grid)`.
- `account.py` — `SimAccount` cash + open-market-value ledger; commission $0.65/leg.
- `sim_position.py` — open-spread bookkeeping with **VIX-proxy IV scaling** for re-marks: `σ_t = σ_entry × (vix_t / vix_entry)`. Exit logic delegates to `PositionMonitor._check_exit`.
- `cycle.py` — `run_one_cycle` runs PERCEIVE → CLASSIFY → PLAN → RISK → EXECUTE; calls live `decide()`, `RiskManager`, `calculate_position_qty`.
- `runner.py` — `BacktestRunner` drives the clock, emits a `BacktestResult` (equity curve + closed trades).

---

## 4. Resolved Technical Debt

A new LLM should **not** re-litigate any of these. Each fix has a regression test.

### 4a. Lead-z showed `+0.000` for non-ETF tickers (fixed 2026-05-02)
**Symptom:** JPM, TSLA, AAPL etc. always showed Lead-z = +0.000.
**Cause:** `LEADERSHIP_ANCHORS` only had ETFs. Non-ETF tickers fell through to `""` (empty anchor).
**Fix:** Extended `LEADERSHIP_ANCHORS` to 25 large-cap single names mapped to sector ETFs; added `leadership_anchor_for()` helper with SPY fallback (`regime.py:91-110`).
**Regression test:** `verify_consolidated_patch.py` cases `anchors_extended_with_jpm_xlf`, `anchor_for_unknown_ticker_falls_back_to_spy`.

### 4b. Lead-z couldn't distinguish "RPC failed" from "real 0 σ" (fixed 2026-05-02)
**Symptom:** After 4a, Lead-z still showed +0.000 for some tickers because the RPC was returning `None` (Alpaca IEX feed had < 2 bars after `OPEN_BAR_SKIP`, weekend, degenerate stdev).
**Cause:** `leadership_zscore` defaulted to `0.0`, indistinguishable from a real near-zero reading.
**Fix:** Added `leadership_signal_available: bool` field to `RegimeAnalysis`. Watchlist UI now renders `— (no data vs XLF)` when False, plus a top-of-table source-health banner that classifies the failure mode (systemic vs sector-only).
**Regression test:** `verify_consolidated_patch.py` cases `classify_intraday_signal_unavailable_when_rpc_returns_none`, `lead_z_health_classifies_*` (5 cases).

### 4c. Intraday `RegimeAnalysis` left macro fields at zero defaults (fixed 2026-05-02)
**Symptom:** Watchlist intraday rows showed VIX-z = 0, Lead-z = 0, IV rank = 0 even when the daily row had real values.
**Cause:** `multi_tf_regime._classify_intraday` only computed SMA/RSI/BB; the macro RPCs lived in `RegimeClassifier.classify()` only.
**Fix:** Populated `vix_zscore`, `leadership_zscore`, `iv_rank`, `inter_market_inhibit_bullish` in `_classify_intraday` (`multi_tf_regime.py:289-321`), wrapped each RPC in try/except so a single failure doesn't blank the row.

### 4d. ADX dtype crash on `replace(0, pd.NA)` (fixed)
**Symptom:** `adx_strength()` raised `pandas.errors.DataError: No numeric types to aggregate`.
**Cause:** `replace(0, pd.NA)` coerced the float Series to object dtype, breaking `.ewm().mean()`.
**Fix:** Use `np.nan` instead of `pd.NA`, force-cast with `pd.to_numeric(..., errors="coerce")` (`multi_tf_regime.py:404-412`).
**Regression test:** `verify_adx_dtype_fix.py` (4 cases).

### 4e. Wilder smoothing for ADX (fixed)
**Symptom:** ADX values disagreed with TradingView / pandas-ta reference implementations.
**Fix:** Switched to Wilder smoothing (`alpha = 1/window`, `adjust=False`) for ATR, +DI, -DI, and ADX (`multi_tf_regime.py:400-415`).

### 4f. Trend-conflict diagnostic (added 2026-05-02)
**Need:** No way to flag "long-term uptrend, short-term rolling over" patterns without changing the regime label (which would alter strategy routing and break invariants).
**Fix:** Added `sma_200_slope: float` and `trend_conflict: bool` to `RegimeAnalysis`. UI renders ⚠ next to a Bullish/Bearish label when slopes disagree. Strategy code does not read these, so the label and routing are unchanged.

### 4g. Stale-data warning (added 2026-05-02)
**Need:** Markets-closed weekends showed stale Lead-z / VIX-z without any indication.
**Fix:** Added `last_bar_ts: Optional[datetime]` to `RegimeAnalysis`. Watchlist UI computes age vs wall clock, renders ⏰ banner when stale > 30 min.
**Note:** This is "stale **data**" — different from "stale **spread**" (4h below).

### 4h. Stale spread (separate; pre-existing, not new)
`trading_agent/risk_manager.py:39,166-189` — soft-pass when relative quoted spread > `stale_spread_pct` (1 % default). This is a pre-existing risk gate, **not** a recently-fixed bug. Don't conflate it with stale-data detection.

### 4i. Alpaca 403 (clarification, not a bug)
`market_data.py:427` comment: when no `feed=` parameter is sent, Alpaca silently returns 403 for non-IEX subscribers. We always pass an explicit feed parameter, so 403 should never occur in practice. If it does, check that `ALPACA_STOCKS_FEED` is set to a feed your account has access to.

### 4j. Logging volume pass (completed)
Hot-path logs in `position_monitor.py:162-163` and `market_data.py:185-495` were demoted from INFO to DEBUG to keep the live monitor scrollable.

### 4k. Production-readiness bundle (2026-05-06)
Eight resolved issues bundled into one pre-live audit. See skills 17, 18, 19 and the updated skill 16 for the full reference; tests under `tests/test_close_cooldown.py` and `tests/test_production_readiness.py`.

- **Order-submission idempotency.** `client_order_id` UUID + 2-attempt retry on `POST /v2/orders`. Skill 18.
- **Schwab OAuth refresh hardening.** 3 attempts, exponential backoff, distinct permanent-vs-transient handling. Skill 16 §3.
- **Position fetch + batch snapshot retry.** 2 attempts with 0.5s backoff. Preserves fail-closed `None` semantics on position fetch.
- **`action="close_failed"` distinct from `action="closed"`.** Partial-fill zombies no longer count toward the "Closed Today" tile; the new "Close Failures Today" panel surfaces them. Skill 17.
- **Partial-close cooldown.** 3-strike → 60-min lockout per ticker. Cooldown timestamp embedded in the `close_failed` journal row so the dashboard can render a manual-intervention banner without log scraping. Skill 17.
- **PDT same-day `REGIME_SHIFT` suppression.** On sub-$25K accounts the agent holds same-day-opened positions overnight rather than triggering Alpaca's PDT lockout (HTTP 403 / code 40310100). Real-risk exits (`STRIKE_PROXIMITY`, `HARD_STOP`, `DTE_SAFETY`) still fire. Skill 17.
- **`action="warning"` journal row.** New `JournalKB.log_warning` helper surfaces retry exhaustion + OAuth failures to the Recent Journal Entries panel. Skill 19.
- **Daily P&L tile + staleness beacon.** `metric_row` now shows realized + unrealized (was unrealized only); a beacon below it warns at 5min / errors at 10min if the journal is stale.

---

## Regression test suite

Six standalone harnesses at `/sessions/determined-eager-goodall/verify_*.py` (run without pytest, important because the sandbox doesn't have all deps):

1. `verify_consolidated_patch.py` — 28 cases covering 4a–4g and the lead-z health banner
2. `verify_adx_dtype_fix.py` — 4 cases for 4d
3. `verify_intraday_bars.py` — 10 cases for `MarketDataProvider.fetch_intraday_bars`
4. `verify_multi_tf_regime.py` — 10 cases for the multi-TF wrapper
5. `verify_watchlist_chart.py` — 11 cases for chart indicator math
6. `verify_watchlist_store.py` — 17 cases for watchlist persistence schema

Plus the pytest suite at `tests/` (not run in the sandbox; requires CI).

Plus five CI gate scripts under `scripts/checks/` — run them all, with `pytest` and the smoke checks, in CI's order via `scripts/checks/run_ci_local.sh` before every push (the SDD gates block CI's test job when they fail):

- `scan_invariant_check.py` — the three architectural invariants (C/W floor, scoring source, decide() wiring)
- `scan_skill_freshness.py` — every cited source file's mtime ≤ the citing skill's footer date
- `scan_skill_quotes_match.py` — every `# file.py:LL-MM` code block in a skill still appears in source
- `scan_dryrun_isolation.py` — production code reads only `signals_live.jsonl`; `signals_dryrun.jsonl` is touched only by allowlisted modules (`journal_kb.py`, `agent.py`, `journal_reader.py`, migration script)
- `build_traceability.py` — regenerates `docs/traceability.md` from skill + source citations

---

## Cross-LLM handoff prompt (paste verbatim)

> I'm working on a trading agent that opens defined-risk option positions on US ETFs and large-cap single names through Alpaca's paper-trading API: credit spreads (bull put / bear call / iron condor / iron butterfly / mean-reversion), debit spreads and calendars when premium is too cheap to sell, an oversold-bounce bull put, and operator-staged Wheel legs (cash-secured puts / covered calls). Read `PROJECT_MANIFEST.md` at the repo root for the full architecture; key facts you should know before suggesting any change:
>
> - **DTE is per-strategy and preset-driven**, not a single global. The `Strategy Profile` panel in the Streamlit dashboard sets `dte_vertical`, `dte_iron_condor`, `dte_mean_reversion` independently (Balanced default: 21 / 35 / 14). Persisted to `STRATEGY_PRESET.json`, hot-reloaded every cycle (≈ 75 s; supervisor sleeps `AGENT_CYCLE_SLEEP_SEC`=60 between cycles, skill 57). The constants `TARGET_DTE = 35` / `DTE_RANGE = (28, 45)` in `strategy.py` are **legacy fallbacks only** — production never uses them. If you change strategy behavior, change the **preset** (`strategy_presets.py`), not the class-level constants.
> - **Three architectural invariants** (1) single credit-width-floor formula `|Δshort|×(1+edge_buffer)` in `chain_scanner.py` + `risk_manager.py` + `executor.py`, (2) single scoring source (`_score_candidate*` / `_quote_credit` defined only in `chain_scanner.py` and `decision_engine.py`), (3) backtester wires through `decision_engine.decide()` — `streamlit/backtest_ui.py` must contain a literal `decide(` call. Verify with `python scripts/checks/scan_invariant_check.py` after any change.
> - **Backtester is a thin replay shim.** Live trading logic lives in `decision_engine`, `risk_manager`, `executor.calculate_position_qty`, `position_monitor`. The backtest package (`trading_agent/backtest/`) only simulates the *inputs* (cursor-bound historical port, synthetic chain, sim account/position) and threads them through those live primitives. Re-marks use **VIX-proxy IV scaling**: `σ_t = σ_entry × (vix_t / vix_entry)`. See skill 15.
> - **Market risk state gates every cycle** (skill 58): NORMAL / CAUTION / DEFENSIVE / CAPITULATION / RECOVERY from SPY trend, VIX, VIX/VIX3M and breadth → size multiplier + allowed strategy families + Wheel CSP pause. Snapshot `trade_journal/market_state.json`, MCP `get_market_state`.
> - **Debit structures use a negative `net_credit`** (−debit), `max_loss` = debit × 100, a `max_debit` cap (market mid × 1.05) rechecked by RiskManager and the executor, positive Alpaca `limit_price`, and their own exits (skill 59). Credit plans go first; debit / calendar are the low-volatility fallback.
> - **Bear calls are off by default** (skill 59 §4, 2026-10-14): `bear_call_enabled = False` — a bearish ticker gets a put debit spread at any volatility and the VIX inhibit returns no trade instead of a bear call. Short calls historically finished OTM 2–6 pts less often than delta implied; short puts 9–11 pts more (`docs/plans/research_pop_calibration.md`).
> - **Earnings and trend filters** (skill 65): single-stock expiries end before the next earnings report (latest weekly that fits; wait out the report only when none is ≥ 7 DTE); directional entries record relative strength vs SPY (20/60-day, ranked across the watchlist) and a pullback check (above the 50-day SMA, ≤ 1 ATR from the 20-day) in `raw_signal.trend_filters` — `shadow` by default, `live` blocks. Watchlist since 2026-10-15: 12 + XLK XLV XLY XLI SMH XLU.
> - **Entries wait and exits trail** (skills 61, 30): an approved plan is submitted only after the same strategy + expiry on 3 consecutive cycles, not before 09:45 ET, ≤ 1 new entry per hour per sector, never a second same-ticker position the day the first opened; entry timing then picks the best-priced cycle of an 8-cycle window (shadow by default). Profit-taking can trail (`profit_trail_mode` off / shadow / live; shadow by default records what trailing would have earned). Debounced exits need the same signal on 3 consecutive cycles (a HOLD resets the count, one count per position) counted only from `no_exit_before_et` (09:45 ET); immediate exits never wait (2026-10-16). After a stop, no new same-direction entry on that ticker for the rest of the session and `stop_cooldown_sessions` (5) more, 10 after a repeat stop within 20 sessions (skill 37, 2026-10-26). Debit verticals target 50 % of the debit paid (`debit_profit_target_basis = "debit"`). Every closed position gets a `position_excursion` row (best / worst P&L while open).
> - **Mid-first debit ladder** (backlog C1, skill 59, shadow 2026-10-16, live 2026-10-27): debit verticals still go out at the natural price; `debit_ladder_mode = "shadow"` records what offering mid → cap in 4 one-cycle steps would have saved on orders sent, and whether over-the-cap near misses would have opened (`debit_ladder_shadow` journal rows); "live" (2026-10-27) offers mid and steps up to natural within the cycle.
> - **Daily reviewer inputs** (skill 56, fixed 2026-10-16): closes carry realized P&L and exit reason, `trading_universe` (TICKERS) sits beside the dashboard `watchlist`, `macro` is the market-state snapshot with a real VIX zone, plus a shadow trend-filter tally.
> - **Calibrated probability model** (skill 66, research, 2026-10-16): `prob_model.py` + `scripts/research/calibrate_prob_model.py` estimate strategy odds from the conditional distribution of the realized-vol-standardized move (horizon, asset, direction, vol regime, market regime; term structure and ^SKEW tested and dropped; hierarchical shrinkage; walk-forward). Report `docs/plans/research_prob_model.md`. `vol_surface.py` (timer 15:50 ET) records per-ticker ATM / 25-delta IV and term structure from the data server daily. Not wired into trading yet.
> - **Book-level risk** (skill 37, 2026-10-26): one-direction max loss ≤ 3 % of equity per correlated group (rates = TLT, IEF, TLH, XLU; gold; us_equity) and ≤ 6 % per book, trades sized into the room (`direction_risk_cap`); grouped tickers share an hourly entry bucket; no put-debit fallback on XLY / XLK / XLI / GDX (`put_debit_excluded_tickers`, skill 59); the book's beta-weighted net delta is measured each cycle in shadow (`book_delta.py`, `net_delta_shadow` rows). `list_positions` and the daily reviewer get contracts, total max loss, broker legs, mid P&L and book totals (`book_view.py`; `max_loss` stays per contract). Data server `/ready` probes that Schwab returns data and the liveness watchdog pages on a 503 (skills 47, 64).
> - **Shadow → live on paper** (2026-10-27, backlog §14): the Pi's custom preset runs entry timing, the profit trail, the relative-strength and pullback filters and the net-delta budget (E4, `net_delta_mode="live"` now built) and the mid-first debit ladder (`OrderExecutor._debit_ladder_probes`: mid → natural within the cycle, cancel-confirmed probes) **live**. Code defaults stay "shadow".
> - **Macro events, implied vs realized, credit stress, dealer gamma** (skill 68, live on paper 2026-10-27): short-premium structures (credit verticals, condors, butterflies, mean reversion, bounce bull put) are blocked on equity ETFs when a ≤ 14-DTE trade spans a pending jobs report (`macro_calendar.py`: FOMC 2015 → 2027, CPI / NFP from FRED, refreshed weekly) and when 30-day ATM IV (vol-surface row) < 1.0 × 20-day realized vol (`macro_vol_gates.py`); HYG/IEF credit stress ≥ 2 % (dividend-adjusted) is a market-state CAUTION reason; `gamma_exposure.py` (timer 16:05 ET) records SPY / QQQ / IWM net GEX, flip and walls — record only. Backtest `scripts/research/macro_vrp_credit_study.py`, report `docs/plans/research_macro_vrp_credit.md`. Data server `/macro-events`, `/credit-stress`, `/vol/{ticker}`, `/gamma/{ticker}`, `/market-context`; `/chain` carries `open_interest`.
> - **Exit plan by direction, debit entry filters, exit-timing fixes** (2026-11-06, backlog §15, `docs/plans/research_debit_exits.md`): put debits take profit / arm the trail at 40 % (`debit_profit_target_pct_bear`), call debits stop at 80 % (`debit_stop_loss_pct_bull`); debit verticals need the 200-day trend on their side (`trend200_filter_mode`) and a calm realized-vol rank (`vol_regime_filter_mode`, bull ≤ 80 / bear ≤ 50, the regime's `iv_rank`) — skill 65; simulated win rate 43 % → 56 %, −0.030 → +0.063 per $. Nothing closes before 09:30, DTE / earnings exits wait for 09:45, the trail skips pre-window cycles and impossible debit marks (skill 30); calendar far legs snap to the week's last trading day (skill 59). Narrower widths were a selection effect and were not built. Same day: debit exits judged at mid with a capped close ladder (`debit_exit_price`) and the ladder fit to budget (`fit_to_budget_ladder`).
> - **Volatility research, intraday chain log, vol-band bull put** (2026-11-06 → 11-09, `docs/plans/research_credit_vol.md`): on real SPY / QQQ / IWM chains, buying or selling volatility for a day or after a spike had no edge; the agent's credit scan almost never sells put spreads (the delta-aware C/W floor). Built: `intraday_chain_log.py` (skill 69) records SPY 0–1 DTE chains each cycle to `~/data/intraday_chains` (research only); the vol-band bull put (skill 70) — 0.25Δ / ~21 DTE put spread at vol rank 50–80 on SPY / QQQ / IWM when no other plan is valid, own C/W floor `min_cw`, no regime-shift exit — on paper as a forward test (+0.024 per $ in backtest, CI includes 0); `credit_strike_proximity_exit` False drops the 1 % proximity close for credit verticals.
> - **Same-day momentum debit** (2026-11-24, skill 72, `research_credit_vol.md` §10–§11): high-vol put debits and post-capitulation early entries tested and rejected; on the agent's logged 0DTE SPY quotes a ≈ATM $5 debit vertical bought with the move since 09:35 made +$1,051 / 42 trades (against the move −$1,272), and two years of model-priced hourly bars gave +0.19 per $ with prior VIX ≥ 25. Built: `same_day_momentum.py` + `TradingAgent._stage2_gates` / `_stage_same_day` — runs outside the market-state gate and HighIV block (the trading halt still applies), ≤1 contract / 1 % of equity, exits at ±50 % of the debit on the first cycle, forced close 15:25 ET; `same_day_mode` live on paper, review after 20 closes. Intraday chain log extended to QQQ / IWM. Since then (skill 72 §4, `research_credit_vol.md` §12–21): 30-minute move confirmation ≥ 0.05 % of spot, slots 11:00 / 12:30 / 14:00, SPY / QQQ / IWM with ≤ 2 open (one per ticker), width 0.68 % of spot, entry cap natural + max($0.03, 8 %), debits under 15 % of the width skipped, same-day exits first with a 5-s close-ladder step; record-only slot fields (gamma wall, day-extreme age, TWAP / VWAP alignment) for the 12-21 review. Dynamic entry timing and trailing exits were tested and rejected.
> - **Session briefs** (2026-11-09, skill 71): `session_brief.py` sends a 09:00 ET pre-market brief (state, overnight movers via the data server's new `/session-quotes`, today's events, positions vs exits, entry blocks) and a 16:20 ET plan for tomorrow to Telegram; timers `trading-agent-brief-{premarket,tomorrow}`. Read-only.
> - **Fit to budget, earnings exit, data fixes** (2026-11-01, backlog §15, `docs/plans/research_debit_entry.md`): debit verticals that miss the cycle's per-trade cap on every grid width retry narrower widths at the same long leg (`fit_to_budget_enabled`, skill 59); single-stock positions spanning the next report close in the last session before it (`earnings_exit_enabled`, `ExitSignal.EARNINGS_EXIT`, skill 65); dealer gamma uses one Black–Scholes Γ for net and flip (skill 68); `market_state_live_prices` (default off) lets the market state read today's prices (skill 58). Trend confirmation for debit spreads was tested and not built.
> - **Quality-at-lows sleeve** (skill 67, shadow, 2026-10-26): `quality_lows.py` (timer 15:40 ET) stages watchlist + extra names from near the 52-week low through a base to a turn, checks quality, Schwab revenue growth / margin direction and Yahoo analyst revisions (`analyst_estimates.py`), labels the drop cause by rule and — for names near a low that pass quality — by Claude reading 30 days of news through the `claude` CLI (`drop_cause_llm.py`, citations checked against the items sent; journal only; the data server serves the news, analyst research and stored label at `/news`, `/research`, `/sentiment` — MCP `get_news` / `get_research` / `get_sentiment`, skill 47 §3.5), and journals the LEAPS / call-spread / CSP it would buy, priced from the data server's chains and sized to 2 % of equity → `trade_journal/quality_lows.jsonl`. No order path. Backtest `scripts/research/quality_lows_backtest.py`: the price signal alone ≈ SPY on the median.
> - **Manual close** (skill 63): `python -m trading_agent.manual_close --ticker X [--submit]` closes one spread now through the agent's atomic close and journals it as `closed` with `exit_signal="manual"`; preview by default.
> - **Liveness watchdog** (skill 64): `trading-agent-liveness.timer` pages the Telegram error channel when the agent writes no journal row for 10 min in session (from 09:40 ET) or the data server stops answering; once per outage, plus a "recovered" note.
> - **Schwab login reminder** (skill 16 §4): the 7-day refresh-token clock now runs from the browser login (refreshes no longer restart it); after the close the agent pages when ≤ 2 days remain.
> - **Kill switch** (skill 62): `python -m trading_agent.trading_halt pause|resume` pauses new entries (exits keep running); the drawdown governor pauses automatically at −2 % on the day / −5 % on the week and only a human resumes.
> - **Portfolio caps** (skill 37): ≤ 2 positions per ticker (laddered: later day, expiry ≥ 7 d apart), ≤ 2 per sector counting pending orders and in-cycle submissions, total open defined risk ≤ `max_total_risk_pct` (10 %) of equity.
> - **Measurement** (skill 60): entry fills are written back into trade plans (`fill_reconciler.py`), every journaled plan logs `pop_delta` vs `pop_rv`, MCP `get_playbook_scorecard` gives per-playbook win rate / expectancy / advisory size.
> - **Watchlist tab is architecturally isolated** — it cannot affect trade decisions. Changes there are safe.
> - **Regime classifier `_determine_regime` is the single source of truth** — `multi_tf_regime._classify_intraday` reuses it; never write a shadow scorer.
> - **`RegimeAnalysis` fields are append-only with safe defaults.** Changing existing field types breaks `strategy.py` and `thesis_builder.py`. Add new fields with defaults; don't change `leadership_zscore` from `float` to `Optional[float]`.
> - **Lead-z renders `— (no data vs X)` when `leadership_signal_available=False`** — that's intentional, not a bug. Indicates Alpaca IEX feed had insufficient 5-min bars (weekend, off-hours, sector-ETF anchor on free feed).
> - **Default LLM backend is Ollama** for the analyst / sentiment layers (off in production); Anthropic / OpenAI / LM Studio are alternatives. MLX is not integrated. The **daily reviewer** runs through the `claude` CLI on the Pi (skill 56 §3.5.1): one session across days, state in `trade_journal/reviewer_session.json`; never trades.
> - **Six `verify_*.py` harnesses** at `/sessions/determined-eager-goodall/verify_*.py` — these are the regression suite the sandbox runs (no pytest deps required). Run them after any change to `regime.py`, `multi_tf_regime.py`, or `streamlit/watchlist_ui.py`.
> - **Market-data plane is hexagonal**: three providers (Alpaca / Schwab / Yahoo) sit behind the `MarketDataPort` Protocol, dispatched per-surface by `build_market_data_provider(surface=...)` in `trading_agent/market_data_factory.py`. Env-var resolution: `MARKET_DATA_PROVIDER_<SURFACE>` → `MARKET_DATA_PROVIDER` → `alpaca`. Alpaca is always the execution broker; only the data plane is swappable. Schwab uses OAuth 2.0 (30-min access tokens, 7-day refresh tokens, `python -m trading_agent.schwab_oauth login` to bootstrap). The OAuth `_refresh` retries 3× with exponential backoff on 5xx/429/network errors and short-circuits on 4xx (revoked refresh-token = re-auth required, no retries wasted). Snapshot + position fetches both retry 2× with 0.5s backoff. When changing market-data behavior, prefer extending an existing adapter over a new branch in agent code; the agent core only sees the port. Skill 16 is the canonical reference.
> - **Broker-interaction safety story.** Three runtime invariants you must not break: (1) every `POST /v2/orders` carries a `client_order_id` UUID generated client-side and reused across retries (Alpaca dedupes server-side, so a network blip can never produce a doubled position — skill 18); (2) `position_monitor.fetch_open_positions()` returns `Optional[List]` and the dedup gate fails closed on `None` to prevent duplicate submissions during a transient broker outage; (3) partial-fill close zombies are tagged `action="close_failed"` (NOT `"closed"`), counted toward a per-ticker streak, and parked in a 60-min cooldown after 3 strikes; a close that finishes over two cycles books realized P&L over every leg (`partial_close_legs.json`) — see skill 17. The dashboard's "Close Failures Today" panel auto-expands when any ticker is in active cooldown.
> - **Journal action enumeration is closed.** Stable string keys live in `journal_kb._DEDUP_BYPASS_ACTIONS` plus the action-handling code in `agent.py` and `streamlit/live_monitor.py`. Adding a new value is a coordinated change — update the bypass set if material, add UI rendering for it, document in skill 19. Today's enum: `submitted | dry_run | rejected | error | warning | closed | dry_run_close | close_failed | skipped_existing | skipped_bias | skipped_rsi_gate | skipped_defense_first | skipped_by_llm | skipped_liquidation_mode | skipped | skipped_pdt_blocked | skipped_total_risk_cap | skipped_entry_rate | cycle_timeout | daily_drawdown_circuit_breaker | defensive_roll_evaluated | telegram_alert_sent | silenced_exception | silenced_exception_paged | market_state | trading_halt_set | trading_halt_cleared | position_reconciled | profit_trail_shadow | entry_timing_shadow | position_excursion | vix_observation` (plus action-less `event` rows: `cycle_error`, `shutdown`). `position_reconciled` closes a journal open whose P&L is unrecoverable — never counted as P&L (skill 19). Skill-34 silenced-exception rows and skill-32 telegram-alert dedup rows bypass the per-ticker dedup gate so counters in the EOD recap stay accurate.
>
> Before proposing any change, grep the active invariant guards (`scan_invariant_check.py`, `run_journal_split_check.py`, `run_scan_diagnostics_check.py`) under `scripts/checks/` to understand what's protected. The two parity smoke scripts (`run_unified_backtest_check.py`, `run_live_vs_backtest_parity_check.py`) were retired 2026-05-04 with the backtest rewrite — parity is now structural via the `trading_agent/backtest/` package wiring through `decide()` directly, enforced by AST invariant #2/#3.

---

*Handoff prompt re-verified 2026-12-11 (same-day momentum state; `run_ci_local.sh` and the SDD-gates-the-tests note). Handoff prompt re-verified 2026-10-26 (book-level risk: direction / risk-group caps, longer stop cool-down, put-debit exclusions, net-delta shadow, positions with total risk, `/ready` auth probe; quality-at-lows sleeve). Earlier 2026-10-16 (consecutive exit debounce, stop cool-down, reviewer inputs, mid-first debit ladder shadow; holdings + watchlist digest paused on the Pi). Strategy sections (1d, 1f-bis), 2a/2b re-verified 2026-10-15 (earnings-aware expiries, trend filters, sector ETFs, bear calls off, opening exit window, excursions, per-leg close P&L, `claude` CLI reviewer, Pi host; skills 56–64). 1g re-verified 2026-10-05. Other sections reflect repo state at 2026-05-22. If you're reading it more than a week later, re-verify the citations — strategy parameters and dataclass fields move quickly. Recent additions (Phase-2 ops): live/dry-run journal file split, JournalReader single-source-of-truth, ExceptionMonitor paging, close-event collaborator extraction. See `docs/skills/README.md` Phase 2 table for the inventory.*
