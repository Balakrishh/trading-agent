# Same-Day Momentum Debit

> **One-line summary:** on days whose prior VIX close ≥ `same_day_min_vix` (0 = every day; the paper preset runs at 0 since 2026-11-28), buy a 0DTE ≈ATM debit vertical on SPY (paper: SPY / QQQ / IWM since 2026-12-02, ≤ 2 open) in the direction of the move since 09:35 ET at fixed entry times, and close it the same session (target / stop at 50 % of the debit, forced close 15:25 ET).
> **Source of truth:** [`trading_agent/same_day_momentum.py`](../../trading_agent/same_day_momentum.py), [`trading_agent/agent.py:2367-2535`](../../trading_agent/agent.py), [`trading_agent/position_monitor.py:1096-1130`](../../trading_agent/position_monitor.py)
> **Phase:** 2  •  **Group:** strategy / risk
> **Depends on:** `58_market_state_playbook.md`, `59_debit_spreads_calendars.md`, `62_kill_switch_drawdown_governor.md`, `69_intraday_chain_log.md`
> **Consumed by:** `agent.py` (`_stage2_gates` → `_stage_same_day`), `position_monitor.py` (`_check_same_day_exit`), `session_brief.py` (pre-market line)

---

## 1. Theory & Objective

In a high-volatility sell-off every multi-day playbook is blocked or loses (research_credit_vol.md §7–§10), so the agent sat flat for two weeks. Intraday momentum is a documented effect that is strongest on high-volatility days: the direction of the morning move tends to persist into the afternoon. A same-day debit vertical takes that direction with a defined risk (the debit) and holds nothing overnight, so the overnight-gap risk the market-state gate and the HighIV block protect against does not apply. Evidence (research_credit_vol.md §11): real logged 0DTE SPY quotes, 2026-11-09 … 11-23, momentum +$1,051 / 42 trades vs the same trade against the move −$1,272; two years of hourly SPY bars (model-priced) +0.19 per $ on days with VIX ≥ 25, losing on calm days. Small and clustered samples — a paper trial, reviewed after 20 closes.

## 2. Mathematical Formula

```text
eligible   = same_day_mode == "live" and (same_day_min_vix == 0 or VIX_close(prior session) ≥ same_day_min_vix)
             and no open position on the ticker
             and open same-day tickers (held + submitted this cycle) < same_day_max_open
tickers    = same_day_tickers or (same_day_ticker,)   — each with its own ref, slots, spots
ref        = implied spot of the first cycle at/after 09:35 ET   (median K + C_mid − P_mid)
slot       = entry time t with t ≤ now < t + same_day_entry_window_min, not used today
side       = "call" if spot > ref, "put" if spot < ref, none if equal
past       = last recorded spot ≤ now − same_day_confirm_min (else ref)
move       = (spot − past) / spot, signed + in the side's direction
confirmed  = direction(spot, past) == side and move ≥ same_day_confirm_min_move_pct
             (required when same_day_confirm_min > 0)
width      = spot × same_day_width_pct if > 0 else same_day_width
long K     = listed 0DTE strike nearest spot;  short K = nearest long ± width
debit      = ask_long − bid_short (natural);  max_debit = debit + max(same_day_debit_slippage, same_day_debit_slippage_pct × debit);
skip when debit < same_day_min_debit_pct × width;  max_loss = 100 × debit
risk pct   = min(same_day_max_risk_pct, max_loss × max_contracts × 1.10 / equity)
exits      : now ≥ min(same_day_close_et, NYSE close − 35 min) → DTE_SAFETY (immediate)
             −P&L_mid ≥ same_day_stop_pct × debit   → STOP_LOSS  (immediate)
             P&L ≥ same_day_target_pct × debit      → PROFIT_TARGET (immediate, no trail)
```

## 3. Reference Python Implementation

```python
# trading_agent/same_day_momentum.py:87-97
def due_slot(now_et: datetime, entry_times: Sequence[str], window_min: int,
             used: Sequence[str]) -> Optional[str]:
    """The entry time whose window [t, t + window_min) contains ``now_et``
    and that has not been used today, else None."""
    t = now_et.time()
    for slot in entry_times:
        start = parse_hhmm(slot)
        end = (datetime.combine(now_et.date(), start) + timedelta(minutes=int(window_min))).time()
        if slot not in used and start <= t < end:
            return slot
    return None
```

```python
# trading_agent/same_day_momentum.py:100-105
def direction(spot: float, ref: Optional[float]) -> Optional[str]:
    """"call" when price is above the 09:35 reference, "put" when below,
    None without a reference or on an exactly flat tape."""
    if not ref or not spot or spot == ref:
        return None
    return "call" if spot > ref else "put"
```

```python
# trading_agent/same_day_momentum.py:286-293
def trade_risk_pct(plan, balance: float, max_risk_pct: float, max_contracts: int) -> float:
    """Per-trade risk fraction that sizes ``plan`` to at most
    ``max_contracts`` (10 % headroom for the live re-quote) and never
    above ``max_risk_pct``."""
    if balance <= 0 or not plan.max_loss:
        return 0.0
    cap = plan.max_loss * max(1, int(max_contracts)) * 1.10 / balance
    return min(float(max_risk_pct), cap)
```

```python
# trading_agent/agent.py:2367-2397
    def _stage2_gates(self, tickers, account_balance: float, buying_power: float,
                      account_type: str, market_open: bool, monitor_results: Dict,
                      tickers_with_positions: Set[str]) -> Optional[Dict]:
        self._same_day_results: List[Dict] = []
        halt = self._trading_halt_result(account_balance, monitor_results)
        if halt is not None:
            return halt
        for tk in self.preset.same_day_ticker_list():
            # One ticker's failure must not skip the others.
            try:
                res = self._stage_same_day(account_balance, buying_power, account_type,
                                           market_open, monitor_results, tickers_with_positions,
                                           ticker=tk)
            except Exception as exc:
                logger.exception("[%s] Same-day momentum stage failed: %s", tk, exc)
                ...
            finally:
                self._set_trade_risk_pct(self._cycle_risk_pct)
            if res:
                self._same_day_results.append(res)
        skip = self._market_state_skip(tickers, account_balance, monitor_results)
        if skip is not None and self._same_day_results:
            skip["new_trades"] = list(self._same_day_results)
        return skip
```

```python
# trading_agent/position_monitor.py:1096-1130
    def _same_day_forced_close(self, spread: SpreadPosition):
        from zoneinfo import ZoneInfo
        from trading_agent.same_day_momentum import past_close
        now_et = datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)
        if past_close(now_et, self.same_day_close_et) or (
                spread.expiration and spread.expiration < now_et.date().isoformat()):
            return (ExitSignal.DTE_SAFETY, ...)
        return None

    def _check_same_day_exit(self, spread: SpreadPosition, debit_position: float):
        forced = self._same_day_forced_close(spread)
        if forced is not None:
            return forced
        loss = -spread.net_unrealized_pl
        stop = debit_position * self.same_day_stop_pct
        if loss >= stop > 0:
            return (ExitSignal.STOP_LOSS, ...)
        profit = self._profit_pl(spread)
        target = debit_position * self.same_day_target_pct
        if profit >= target > 0:
            return (ExitSignal.PROFIT_TARGET, ...)
        return (ExitSignal.HOLD, "")
```

`_check_debit_exit` calls `_same_day_forced_close` before the mark-plausibility check, so a legged-out leg (whose P&L is outside a spread's range) is still closed at the cut-off.

Preset fields (`strategy_presets.py`, all defaulted, `same_day_mode="off"`): `same_day_ticker` SPY, `same_day_min_vix` 25, `same_day_entry_times_et` 10:00 / 11:00 / 12:30 / 14:00, `same_day_entry_window_min` 20, `same_day_width` $5, `same_day_target_pct` / `same_day_stop_pct` 0.50, `same_day_close_et` 15:25, `same_day_max_risk_pct` 0.01, `same_day_max_contracts` 1, `same_day_debit_slippage` $0.03 (2026-11-28; 0–0.25), `same_day_confirm_min` 30 (2026-11-28; 0–120, 0 = off), `same_day_tickers` () = (`same_day_ticker`,), `same_day_max_open` 1 (1–5), `same_day_width_pct` 0.0 (0–0.05; 0 = dollar width) (all 2026-12-02), `same_day_debit_slippage_pct` 0.0 and `same_day_min_debit_pct` 0.0 (0–0.5, 0 = off; both 2026-12-03), `same_day_close_wait_s` 15.0 (1–30 s; 2026-12-06), `same_day_confirm_min_move_pct` 0.0 (0–0.01 of spot; 2026-12-06). Summary tag ` • SameDay SPY VIX≥25 @… TP50%/SL50% close 15:25 ≤1c 1.0% slip $0.03 confirm 30m` (with the 2026-12-03 fields `slip $0.03/8% min debit 15%W`, ` close wait 5s` when not 15, and `confirm 30m≥0.05%` with a minimum move; `any VIX` at floor 0; with several tickers ` • SameDay SPY,QQQ,IWM any VIX ≤2 open @… 0.68% wide …`); Streamlit panel "Same-day momentum debit" (VIX slider from 0; tickers comma list, max open, width % of spot, slippage % of debit, min debit share of width, close wait per ladder step, confirm minimum move).

## 4. Edge Cases / Guardrails

- **Stale last price after a gap** — the quote feed showed Friday's 689.81 at 09:32 on 2026-11-23 while options priced ~721. Spot is the option-implied median K + C − P, never `get_current_price` (which also falls back to the prior close when the snapshot fails).
- **No reference price** (agent started after 09:35) — the first cycle records it; entries use it from then on. A slot with no move (spot == ref) is skipped and consumed.
- **One attempt per slot** — the slot is marked used before any check, so a rejected or skipped slot never retries in the next cycle; state is a temp + rename JSON sentinel (`trade_journal/same_day_state.json`, env `TRADING_AGENT_SAME_DAY`) keyed by ET date; unreadable or stale → fresh.
- **Prior VIX unavailable** — `prior_vix_close` returns None → the slot is skipped (`skipped_same_day`, "prior VIX close unavailable") — unless `same_day_min_vix` is 0, which trades every day and ignores VIX.
- **VIX floor 0 on paper (2026-11-28)** — on the logged 0DTE quotes (2026-11-09 … 11-27, 52 trades at natural fills) the rule made −$225 / 24 trades on days with prior VIX ≥ 25 (1 of 7 days up) and +$989 / 28 on calmer days (6 of 7 up) — the reverse of the two-year model (§11). Too few days to settle it, so the paper preset trades every day to collect both regimes; review after 20 closes.
- **Existing SPY position or pending order** — skipped; a submitted same-day order adds SPY to the cycle's dedup set, so the regular pipeline cannot stack an SPY order that cycle. The cap set only holds a ticker at its per-ticker cap (2), so the stage also checks `_holds_ticker` (any open position on the ticker after this cycle's closes; a deferred close still counts) — 2026-11-25 14:00 opened while a legged-out 708 call was held.
- **Hourly entry limit** — same-day submissions do not count toward `max_new_entries_per_hour` (`submissions_since(exclude_playbooks=…)`; skill 61): on 2026-11-25 each same-day entry blocked QQQ / IWM / DIA for an hour (~256 skips).
- **Move confirmation (2026-11-28)** — a slot trades only when the last `same_day_confirm_min` minutes moved the same way as the move since 09:35 (`price_minutes_ago` + `confirmed`); otherwise `skipped_same_day`, "last 30 min down against the call move since 09:35". Logged 0DTE quotes, 52 trades: +0.22 per $ when they agree, −0.11 when not, in both VIX regimes (research_credit_vol.md §12). Every cycle from 09:35 appends `[HH:MM:SS, implied spot]` to the state's `spots`; with nothing that old (the 10:00 slot looks back to 09:30) the 09:35 reference is the past price, so the 10:00 slot always confirms — the research's rule. The paper preset drops the 10:00 slot (2026-11-30: `same_day_entry_times_et` 11:00 / 12:30 / 14:00): there the confirmation repeats the open move, and 10 years of SPY 30-minute bars show the first 30 minutes do not predict 10:00 → close (down days close under 10:00 48 %; research_credit_vol.md §15). A flat recent move does not confirm. After an agent restart mid-session the history starts at the restart; the first lookbacks then use the reference. Every slot row carries `confirm_min`, `price_confirm_ago`, `confirmed` — also with the check off (0), for comparison — and, from 2026-12-06, `recent_move_pct` and `confirm_min_move_pct`.
- **Minimum confirming move (2026-12-06)** — `same_day_confirm_min_move_pct` (0.0005 = 0.05 % on the paper preset) requires the recent move to be at least that share of spot (`recent_move` + `confirmed(…, min_move)`); smaller moves skip with "last 30 min +0.028% with the call move since 09:35, below the 0.05% minimum". Below ~0.05 % the sign is noise: the live agent read 12-04 11:00 SPY as +0.027 %, the replay a few seconds away as −0.048 %, and both 12-04 11:00 trades lost. Replay of the live rules (93 slots, research_credit_vol.md §19): win rate and return per $ rise with the move's size (0–0.05 %: 57 %, +0.10; > 0.20 %: 91 %, +0.44); a 0.05 % minimum keeps the total (+$1,983 vs +$1,946) on 35 trades instead of 38, 0.10 % is close (+$1,928 on 32). Off when the confirmation is off (`same_day_confirm_min` 0). A move against the trade keeps the old reason text. Re-check 0.05 vs 0.10 % at the 12-21 review.
- **Day extreme, recorded only (2026-12-07)** — every slot row (traded or skipped) carries `day_extreme` (the day's low for a put, high for a call, from the state's `spots` up to now, current price included), `day_extreme_age_min` (minutes since it was *first* set — a retest of the same price does not refresh it) and `day_extreme_dist_pct` (the current price's distance from it, share of price, ≥ 0) via `sdm.day_extreme(side, st.spots, now)`. Empty (no keys) without a side or usable prices; unparseable, non-positive and later rows are ignored. After a mid-session restart the history starts at the restart, so the age can be too short. No rule uses it. Why: on 12-07 both 14:00 put debits entered 0.09 % (SPY) / 0.19 % (QQQ) above a low set ~60 min earlier that held, and lost −$47 / −$30. Replay of the live rules (39 trades, research_credit_vol.md §20): extreme ≤ 15 min old 95 % win +0.50 per $; 31–60 min 3 trades, all losers; > 60 min 73 %, +0.29. Skipping extremes older than 30 min: +0.51 per $ on 26 trades vs +0.39 on 39 (total +$1,829 vs +$2,062). Too few stale trades to act on; decide at the 12-21 review (backlog §18).
- **Average price levels, recorded only (2026-12-11)** — every slot row also carries `twap_since_ref` (mean of the state's recorded prices since 09:35) with `twap_aligned`, and `session_vwap` (Σ typical price × volume / Σ volume over today's 5-minute bars from 09:30 ET, from `data_provider.fetch_intraday_bars(tk, "5m", lookback_days=1)`) with `vwap_aligned` — True when spot is above the level for a call, below for a put; equal is not aligned (`sdm.average_levels`). None without a side, prices, bars or volume; a failed bars fetch logs a warning and the slot trades without it; yesterday's and pre-market bars are ignored. No rule uses them. Replay (45 trades, the time-weighted average only — the chain log has no volume; research_credit_vol.md §21): spot on the trade's side +0.33 per $ vs +0.30 for all, skipping 4 of 45. Decide at the 12-21 review (backlog §18).
- **Gamma wall, recorded only (2026-12-01)** — every slot row (traded or skipped) carries `gamma_date`, `gamma_wall`, `gamma_wall_room` from `sdm.gamma_wall(gamma_exposure.latest_rows(), …)`: the prior session's call wall for a call, put wall for a put (skill 68); room > 0 = wall still ahead in dollars, ≤ 0 = already through. All None without a row dated on or before today, or when the read fails (logged warning; the slot trades without it). The open alert's exit line ends with `call wall $740 ($1.82 ahead)` (`sdm.wall_text`). No rule uses it: 10 years of SPY bars show no effect from room to ordinary levels (prior-day high / low / close, opening range, session extremes; trades beyond every level did slightly better), and the logged quotes hold only 20 wall trades, one with the wall within $3 ahead (research_credit_vol.md §16). Review after ~30 trades: skip when the wall is < ~$2 ahead, or sell the strike at the wall.
- **Exits stay at 50 % / 50 % (2026-11-28)** — on the 34 confirmed slots, no target made +0.28 per $ at a 44 % win rate and trailing exits +0.16 … +0.23 (weaker in the second half), against +0.22 at 68 % for the fixed target (research_credit_vol.md §13). Revisit at ~100 trades.
- **Overlapping strikes** — consecutive slots can share a strike (703/708 then 708/713); grouping claims complete plans first (skill 28 §4), so the newer spread keeps both legs.
- **Total risk cap** — skipped when less than one trade's risk (`same_day_max_risk_pct` × equity) is left under `max_total_risk_pct`; the submitted risk counts toward the regular pipeline's budget the same cycle.
- **Market state / HighIV** — not consulted (the stage runs before `_market_state_skip`, outside `_process_ticker`); the kill switch / drawdown governor (skill 62) runs first and still pauses it.
- **Sizing** — `trade_risk_pct` caps the per-trade fraction to `max_contracts` contracts with 10 % headroom; the RiskManager and executor use that fraction (restored to the cycle's value in `finally`). Live debit above `max_debit` (planned natural + the larger of `same_day_debit_slippage` $0.03 and `same_day_debit_slippage_pct` × natural) is rejected by the executor's recheck; with no allowance 2 of the first 6 live slots were rejected on a 1–2 cent move (11-25 11:00 $1.81 vs $1.79, 11-27 10:00 $1.63 vs $1.62). `max_loss` and sizing stay at the natural (the 10 % sizing headroom covers it).
- **Wide 0DTE quotes** — each leg must pass the scanner's gate (`max_leg_spread_cents` / `max_leg_spread_pct_mid`), else `leg_spread_wide`.
- **Exits** — target / stop act on the first cycle (no 3-cycle debounce: a 0DTE moves too far in 10 minutes); no profit trail; no regime-shift exit (a call debit is often opened against a bearish daily regime); forced close from 15:25 ET as DTE_SAFETY. Alpaca stops SPY 0DTE opening orders at 15:30 ET and auto-liquidates expiring broad-ETF positions from ~15:45 ET, which leaves several cycles to retry a failed close. The generic DTE safety never fires on the expiry day itself — only this rule closes a 0DTE.
- **Stop cool-down** — a same-day stop does not start the 5-session cool-down for SPY (close rows carry `playbook`; `_stops_from` skips them).
- **Stage failure** — any exception is logged, recorded with the exception monitor, and the cycle carries on with the regular pipeline.
- **Entry counter before the entry gates (2026-11-25)** — the stage submits before `_begin_entry_gates` creates the hourly entry counter; `_count_entry` creates it when missing, and the open alert is sent before the count, so a counter error can never swallow the alert.
- **Entry cap and minimum debit (2026-12-03)** — a fixed $0.03 over the planned natural cancelled both SPY slots on 12-03 while SPY ran ($1.29 → $1.35 at 11:00, $0.76 → $0.81 at 12:30); the logged chains show both would have reached the +50 % target. The cap is now natural + max($0.03, `same_day_debit_slippage_pct` × natural) — 0.08 on the paper preset ($1.39, $0.82). The dollar floor still applies to cheap debits. `max_loss` and sizing stay at the natural, inside `trade_risk_pct`'s 10 % headroom. A debit below `same_day_min_debit_pct` of the width (0.15 on paper) means the long strike is already out of the money, usually late in the day, and a few cents of noise reach the 50 % stop. In the live-rule replay on the logged chains (11-09 → 12-03, 54 slots), debits under 15 % of width won 2 of 7 (+0.07 per $) vs 85 % (+0.46 per $) at 25–35 %; the 12-03 IWM 12:30 slot ($0.28 on $2, −$14) and an 11-27 IWM $0.01 slot are examples. `build_plan` returns `valid=False` ("same-day: debit $0.28 is 14% of the $2 width (min 15%)"); the RiskManager rejects it, the row is journalled `rejected`, the slot is spent and the attempt counts toward neither `same_day_max_open` nor the open risk of the total-risk cap (`_entered`, skill 37). A debit exactly at the floor trades. Small sample and a replay rosier than live (85 % vs ~55 % wins) — re-check both with the 12-21 replay.
- **Close speed (2026-12-06)** — on 12-04 SPY and QQQ hit their targets in the same 12:40 cycle. Exits ran one after another: QQQ's mid-first profit ladder (`close_min_profit`, skill 59 §4) waited `CLOSE_FILL_WAIT_S` 15 s per rung, filled nothing in 50 s and deferred, and only then did SPY's close start — +$81 at the signal, +$43 filled. Two changes: `TradingAgent._exit_order` runs same-day positions first in the exit loop (otherwise the order is unchanged), and `_prepare_close` sets `SpreadPosition.close_wait_s` (append-only) from `same_day_close_wait_s` on same-day positions — 5 s on the paper preset, so a 4-rung ladder takes ≈ 20 s instead of ≈ 60 s. The wait applies to every same-day close (target, stop ladder, forced close); 0 / unset keeps the executor default. Two same-day closes in one cycle still run one after another — the second waits at most one short ladder.
- **More tickers (2026-12-02)** — the paper preset trades SPY, QQQ and IWM (`same_day_tickers`), to collect trades faster than SPY alone (7 closes in 6 sessions). `_stage2_gates` runs `_stage_same_day(…, ticker=tk)` per ticker, each in its own try/except (one ticker's chain failure does not skip the others). Each ticker has its own state sentinel (`sdm.state_path`: SPY keeps `same_day_state.json`, others `same_day_state_QQQ.json`), so references, slots and spots never mix. The three move together — most days all three take the same side and win or lose together, so 3 trades are worth roughly 1.3 independent ones — hence `same_day_max_open` 2: `_same_day_open` (tickers with an explicitly same-day position left after this cycle's closes) plus this cycle's submitted or dry-run attempts; a rejected attempt does not count. Tickers run in list order, so SPY takes the first place in a slot and IWM is the one usually capped (`skipped_same_day`, "same-day cap: 2 open (max 2)"; the logged chains still let the replay score it). Width scales with spot (`same_day_width_pct` 0.0068 ≈ SPY $5, QQQ ~$4.5 → nearest strike, IWM ~$1.9 → $2). Each ticker's gamma wall comes from its own skill-68 row (SPY / QQQ / IWM). QQQ / IWM have daily 0DTE expiries and the same Alpaca 0DTE cut-offs as SPY. Review with the 12-21 QQQ / IWM replay (research_credit_vol.md §14).
- **Early-close days (2026-11-24)** — `effective_close(day, close_et)` caps the forced close at `CLOSE_MARGIN_MIN` (35) minutes before the NYSE close from `calendar_utils.session_close_et`: 12:25 on the Friday after Thanksgiving (13:00 close), so the 12:30 / 14:00 slots never open and a position is closed before the bell. A calendar failure keeps `same_day_close_et`; the pre-market brief shows the day's real close time.

## 5. Cross-References

- `68_macro_events_vrp_credit_gamma.md` — the daily call / put walls recorded on each slot row.
- `58_market_state_playbook.md` — the gate this stage deliberately sits outside.
- `59_debit_spreads_calendars.md` — debit plan shape, executor debit recheck and close ladder reused here.
- `62_kill_switch_drawdown_governor.md` — the halt that still applies.
- `69_intraday_chain_log.md` — the real 0DTE quotes behind the research (SPY, QQQ, IWM from 2026-11-24).
- `docs/plans/research_credit_vol.md` §14 — QQQ / IWM / DIA: no better than SPY once priced at their own vol; the replay scripts take `--ticker` for the rerun at ~15–20 logged days.
- `30_profit_target_management.md` — the trail the same-day playbook skips.
- `docs/plans/research_credit_vol.md` §11 — the evidence and its limits.

---

*Last verified against repo HEAD on 2026-12-11.*
