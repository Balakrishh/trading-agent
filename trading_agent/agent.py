"""
The Trading Agent Orchestrator
================================
Runs a two-stage cycle:

  STAGE 1 — MONITOR existing positions
    → Fetch open positions from Alpaca
    → Classify current regime for each underlying
    → Evaluate exit signals (stop-loss, profit-target, regime-shift)
    → Close spreads that trigger an exit signal

  STAGE 2 — OPEN new positions (the original four-phase loop)
    I.   PERCEIVE   — fetch market data
    II.  CLASSIFY   — determine regime
    III. PLAN       — select strategy and strikes
    IV.  ACT        — validate risk, execute or log

Cycle design notes
------------------
• Cadence: the supervisor sleeps AGENT_CYCLE_SLEEP_SEC (default 60 s)
  between cycles and a cycle takes ~35 s, so one runs about every 95 s
  in session (76 cycles 14:00–16:00 ET on 2026-11-06). Older notes said
  5 minutes — that was the original cron cadence.
• run_cycle() is wrapped in a 270-second (4.5 min) hard-timeout guard.
  If the cycle has not completed by then, a TIMEOUT event is logged to
  JournalKB and the guard calls shutdown.hard_exit(1) so the cron
  scheduler can cleanly launch the next run without a zombie process.

• All historical price data is pre-fetched in parallel via
  prefetch_historical_parallel() before the per-ticker loop begins.

• All current prices are fetched in a single batch API call via
  fetch_batch_snapshots() before the per-ticker loop.

• JournalKB.log_signal() is called for EVERY ticker on EVERY cycle
  regardless of LLM enablement, execution mode, or failure type.

Week 3-4 modularization
-----------------------
Several concerns previously inlined in this file were extracted:

  • market_hours.py  — NYSE trading-hours guard
  • daily_state.py   — DailyStateStore + drawdown + debounce policy
  • thesis_builder.py — raw_signal thesis dict
  • shutdown.py      — graceful vs hard exit paths, signal handlers
  • file_locks.py    — locked appends + atomic JSON writes
  • logger_setup.py  — now uses RotatingFileHandler

The TradingAgent class is a thin orchestrator over those modules.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from trading_agent.config import AppConfig, load_config
from trading_agent.journal_kb import JournalKB
from trading_agent.logger_setup import setup_logging
from trading_agent.market_data import MarketDataProvider, InsufficientDataError
from trading_agent.ports import (
    MarketDataPort,
    ExecutionPort,
    PositionsPort,
    OrdersPort,
)
from trading_agent.regime import Regime, RegimeClassifier, RegimeAnalysis
# Skill 36 (item 4): RSI gate + regime_is_allowed moved into TickerFilters.
from trading_agent.strategy import StrategyPlanner, SpreadPlan
from trading_agent.strategy_presets import (
    PresetConfig,
    load_active_preset,
)
from trading_agent.risk_manager import RiskManager, RiskVerdict
from trading_agent.defensive_roll_evaluator import (
    RollDecision,
    RollEvalInputs,
    evaluate_defensive_roll,
)
from trading_agent.executor import OrderExecutor
from trading_agent.telegram_notifier import TelegramNotifier, leg_strikes
from trading_agent.journal_reader import JournalReader
from trading_agent.position_monitor import (
    PositionMonitor, ExitSignal, SpreadPosition, IMMEDIATE_EXIT_SIGNALS,
    CALENDAR_EXIT_SIGNALS, REGULAR_OPEN_ET,
    remark_positions_at_mid, attach_wheel_short_deltas, load_trade_plans,
)
from trading_agent.order_tracker import OrderTracker
from trading_agent.llm_client import LLMClient, LLMConfig
from trading_agent.trade_journal import TradeJournal
from trading_agent.knowledge_base import KnowledgeBase
from trading_agent.llm_analyst import LLMAnalyst, AnalystDecision
from trading_agent.fingpt_analyser import FinGPTAnalyser, SentimentReport
from trading_agent.news_aggregator import NewsAggregator
from trading_agent.sentiment_verifier import SentimentVerifier, VerifiedSentimentReport
from trading_agent.sentiment_pipeline import SentimentPipeline

# --- Week 3-4 extractions ---
from trading_agent.market_hours import (
    EASTERN,
    is_within_market_hours as _is_within_market_hours,
    market_window_str,
)
from trading_agent.daily_state import (
    DailyStateStore,
    check_daily_drawdown,
    reset_exit_vote,
    tally_exit_vote,
)
from trading_agent.thesis_builder import build_thesis
from trading_agent import market_state
from trading_agent import shutdown as _shutdown

logger = logging.getLogger(__name__)

# Kill the process if a cycle takes longer than this (seconds).
# The external scheduler (cron / APScheduler) will start the next run cleanly.
CYCLE_TIMEOUT_SECONDS = 270   # 4 min 30 sec

# Number of consecutive cycles an exit signal must repeat before acting.
EXIT_DEBOUNCE_REQUIRED = 3

# Stale-order policy.
#
# An open limit order whose age (since Alpaca's `created_at`) exceeds this
# threshold is cancelled at the start of every cycle — the next planning
# pass will re-price against fresh quotes.  Set high enough to give a
# midday combo a fair shot at filling, low enough to recover before
# theta has chewed through the original limit.
STALE_ORDER_MAX_AGE_MIN = 15

# ── Pattern Day Trading (PDT) threshold ─────────────────────────────────
# Alpaca enforces FINRA's PDT rule on accounts below this equity
# threshold: 4+ "day trades" (open + close same security same day) in
# a 5-day window triggers a 90-day flag that blocks further day trades.
# At $5K, a same-day open + REGIME_SHIFT close is exactly this pattern,
# producing the "trade denied due to pattern day trading protection"
# 403 we hit on 2026-05-06.  Below this threshold, suppress same-day
# REGIME_SHIFT exits and hold overnight; STRIKE_PROXIMITY / HARD_STOP
# / DTE_SAFETY still fire because those are real risk events that
# justify the PDT hit.
PDT_EQUITY_THRESHOLD = 25_000.0

# ── Partial-close cooldown ──────────────────────────────────────────────
# When ``executor.close_spread`` returns ``fill_status="partial"`` the
# position is in zombie state — some legs closed, some rejected by
# Alpaca.  Naive retry on every cycle (5 min) generates spam and never
# converges (the Alpaca-side block doesn't lift on its own).  After
# this many consecutive partial fills, suppress further auto-close
# attempts for ``CLOSE_COOLDOWN_MINUTES`` and require manual
# intervention.  See 2026-05-06 SPY zombie incident.
PARTIAL_CLOSE_COOLDOWN_THRESHOLD = 3
CLOSE_COOLDOWN_MINUTES = 60

# ── Hard cap on positions per underlying ────────────────────────────────────
# Belt-and-suspenders against the dedup gate failing — if anything lets the
# cycle slip a duplicate plan past ``_tickers_with_open_orders`` /
# ``fetch_open_positions``, this cap is the final stop.  Pre-2026-05-13 the
# dedup gate only filtered tickers whose positions reported ``signal=HOLD``,
# which silently allowed Stage 2 to fire for tickers whose positions had
# triggered exit signals (profit_target, regime_shift, etc.) but hadn't yet
# closed — see the 2026-05-12 GLD dedup-gate-bypass incident.
#
# Counting actual broker positions (any signal) and capping at 1 closes both
# failure modes structurally.  Set ``MAX_POSITIONS_PER_TICKER>1`` only if you
# explicitly want stacked spreads on a single underlying.
MAX_POSITIONS_PER_TICKER = 1

# Per-sector position cap. Imported alongside ``MAX_POSITIONS_PER_TICKER``
# from ``trading_agent.sector_map``. The cap is enforced in Stage 1.5
# (right after position fetch) — any ticker whose sector already has
# ``MAX_POSITIONS_PER_SECTOR`` filled spreads is added to
# ``tickers_with_positions`` so Stage 2 skips it. Prevents
# over-concentration when the trading universe has multiple tickers in
# the same sector (e.g., XLF + KRE both Financials).
from trading_agent.sector_map import (  # noqa: E402
    MAX_POSITIONS_PER_SECTOR,
    sector_for,
)

# OCC option symbol → underlying root.  Format ROOT(1-6) + YYMMDD(6) +
# C/P(1) + STRIKE*1000(8).  Used both for stale-order cancel scoping
# and open-order dedup, so identical to the dashboard helper in
# streamlit/live_monitor.py.
_OCC_RE = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")


def _root_from_occ(symbol: str) -> str:
    """Return the OCC root (e.g. ``GOOG260508P00337500`` → ``GOOG``)
    or the empty string if the symbol can't be parsed."""
    if not symbol:
        return ""
    m = _OCC_RE.match(symbol)
    return m.group(1) if m else ""



def _eod_session_due(now_et: datetime) -> bool:
    """True when ``now_et`` falls on an NYSE session day at or after its
    close (13:00 on a half day). Weekends and holidays → False. A calendar
    failure falls back to "a weekday from 16:00"."""
    try:
        from trading_agent.calendar_utils import session_close_et
        close = session_close_et(now_et.date())
    except Exception as exc:                                    # noqa: BLE001, skill-34-exempt — fall back to the weekday rule
        logger.warning("EOD: NYSE calendar unavailable (%s) — weekday 16:00 rule", exc)
        return now_et.weekday() < 5 and now_et.hour >= 16
    return close is not None and now_et.time() >= close


def _holds_ticker(monitor_results: Dict, ticker: str) -> bool:
    """Any open same-day position on ``ticker`` left after this cycle's
    closes. The per-ticker cap set only blocks a ticker at its cap, so the
    same-day stage (one position at a time, skill 72) checks this too —
    2026-11-25 14:00 opened while a legged-out SPY call was held. Other
    playbooks (a LEAPS sleeve SPY call held for months) do not block it."""
    held = sum(1 for p in (monitor_results or {}).get("positions") or []
               if p.get("underlying") == ticker
               and p.get("playbook", "same_day_momentum") == "same_day_momentum")
    closed = sum(1 for c in (monitor_results or {}).get("closed") or []
                 if isinstance(c, dict) and c.get("underlying") == ticker
                 and not c.get("deferred")
                 and c.get("playbook", "same_day_momentum") == "same_day_momentum")
    return held > closed


def _same_day_open(monitor_results: Dict) -> int:
    """Tickers with an open same-day position after this cycle's closes —
    the ``same_day_max_open`` cap counts these (skill 72 §4 "More tickers")."""
    tks = {p.get("underlying") for p in (monitor_results or {}).get("positions") or []
           if p.get("playbook") == "same_day_momentum"}
    return sum(1 for t in tks if _holds_ticker(monitor_results, t))

class TradingAgent:
    """
    Autonomous defined-risk options agent (credit / debit spreads, calendars,
    bounce bull put; Wheel legs staged by the operator).

    Lifecycle::
        agent = TradingAgent.from_env()
        results = agent.run_cycle()
    """

    def __init__(self, config: AppConfig):
        self.config = config

        # ── Cycle singleton lock ────────────────────────────────────────
        # Only one cycle may run at a time per agent instance. The
        # Streamlit watchdog observer + auto-refresh + scheduled timer
        # can all fire simultaneously; on 2026-05-06 nine cycles
        # started within 38 seconds of each other after Schwab began
        # feeding chains successfully, and two of them raced to submit
        # SPY Bear Call spreads only 2 seconds apart (orders 462b61ba
        # and 9d271dc7 — same strikes, doubled risk).
        #
        # ``_cycle_lock.acquire(blocking=False)`` at the top of
        # ``run_cycle`` makes the second concurrent caller short-
        # circuit cleanly instead of running a full duplicate cycle.
        # Non-reentrant: if a cycle internally calls run_cycle (it
        # shouldn't), the second call returns the skip result.
        self._cycle_lock = threading.Lock()

        # ── Partial-close cooldown — journal-derived ───────────────────
        # Pre-2026-05-13 the cooldown state lived in two in-memory
        # dicts on this instance.  That broke in production because
        # the cycle subprocess exits after each cycle and the dicts
        # reset to empty — the streak never accumulated across cycles
        # and the cooldown never engaged.  See the 2026-05-13 XLF/GLD
        # post-mortem.
        #
        # State is now derived on every read from the journal's
        # ``close_failed`` and ``closed`` rows.  See
        # ``_close_failed_streak_within_window`` for the derivation
        # and ``_close_cooldown_minutes_remaining`` / ``_journal_close_event``
        # for the readers.  No instance dicts needed.

        # MarketDataProvider now satisfies both MarketDataPort and
        # AccountPort (its get_account_info/is_market_open methods no
        # longer accept base_url — the adapter owns its endpoint).
        #
        # The factory routes between Alpaca / Schwab / Yahoo based on
        # the surface tag and per-surface env vars. The agent's main
        # cycle is the LIVE surface, so it looks up
        # MARKET_DATA_PROVIDER_LIVE first, then MARKET_DATA_PROVIDER,
        # then defaults to Alpaca. Schwab gives retail brokerage
        # holders real-time options data without Alpaca's OPRA tier;
        # Alpaca remains the execution broker either way.
        from trading_agent.market_data_factory import build_market_data_provider
        self.data_provider: MarketDataPort = build_market_data_provider(
            alpaca_api_key=config.alpaca.api_key,
            alpaca_secret_key=config.alpaca.secret_key,
            alpaca_data_url=config.alpaca.data_url,
            alpaca_base_url=config.alpaca.base_url,
            surface="live",
        )

        # Load the active Strategy-Profile preset (Conservative / Balanced /
        # Aggressive / Custom) chosen via the Streamlit dashboard. The preset
        # bundles max_delta + per-strategy DTE + width policy + C/W floor +
        # max-risk %, plus the directional-bias filter. Falls back to BALANCED
        # if STRATEGY_PRESET.json is missing or malformed (logged at info-level).
        # Each subprocess re-reads the file on init, so dashboard changes apply
        # on the next 5-min cycle without restarting the loop.
        self.preset: PresetConfig = load_active_preset()
        logger.info("Strategy preset → %s", self.preset.to_summary_line())

        # Risk knobs come from the preset; everything else stays from the
        # AppConfig env-loaded baseline (liquidity floors, margin, etc).
        max_delta        = self.preset.max_delta
        min_credit_ratio = self.preset.min_credit_ratio
        max_risk_pct     = self.preset.max_risk_pct
        # Skill 58: the market risk-state size multiplier scales this base
        # each cycle on BOTH RiskManager and the executor's sizer.
        self._base_max_risk_pct = max_risk_pct
        self._cycle_risk_pct = max_risk_pct     # base × market-state multiplier
        self._market_state = None

        # ── .env-vs-preset mismatch warning ──────────────────────────────
        # Pre-2026-05-06 the executor read ``config.trading.max_risk_pct``
        # (.env) while the RiskManager read ``preset.max_risk_pct`` — when
        # the two disagreed, trades passed the risk gate at one budget
        # then got sized at another, breaking the C/W floor invariant.
        # The fix routes BOTH through the preset; this warning surfaces
        # the silent override that previously caused operator confusion
        # ("I changed MAX_RISK_PCT in .env, why isn't anything different?").
        env_risk = config.trading.max_risk_pct
        if abs(env_risk - max_risk_pct) > 1e-6:
            logger.warning(
                "MAX_RISK_PCT mismatch: .env=%.4f vs STRATEGY_PRESET.json=%.4f. "
                "The PRESET wins (it's the live control surface; .env is a "
                "fallback for tests predating the preset system). Edit the "
                "Strategy Profile panel in the dashboard, or set "
                "STRATEGY_PRESET.json:max_risk_pct directly to change risk "
                "sizing. Setting .env:MAX_RISK_PCT alone has no effect on "
                "live trading.",
                env_risk, max_risk_pct,
            )

        self.regime_classifier = RegimeClassifier(self.data_provider)
        self.strategy_planner = StrategyPlanner(
            data_provider=self.data_provider,
            max_delta=max_delta,
            min_credit_ratio=min_credit_ratio,
            dte_vertical=self.preset.dte_vertical,
            dte_iron_condor=self.preset.dte_iron_condor,
            dte_mean_reversion=self.preset.dte_mean_reversion,
            dte_window_days=self.preset.dte_window_days,
            width_mode=self.preset.width_mode,
            width_value=self.preset.width_value,
            preset=self.preset,
        )
        # Skill 65: keep single-stock expiries before the next earnings date.
        from trading_agent.earnings_calendar import next_earnings_date
        self.strategy_planner.earnings_lookup = next_earnings_date
        self._trend_rs: Dict[str, Dict] = {}
        self._trend_eval: Dict[str, Dict] = {}
        self.risk_manager = RiskManager(
            max_risk_pct=max_risk_pct,
            min_credit_ratio=min_credit_ratio,
            max_delta=max_delta,
            liquidity_max_spread=config.trading.liquidity_max_spread,
            liquidity_bps_of_mid=config.trading.liquidity_bps_of_mid,
            stale_spread_pct=config.trading.stale_spread_pct,
            max_buying_power_pct=config.trading.max_buying_power_pct,
            margin_multiplier=config.trading.margin_multiplier,
            # Adaptive mode: replace the static C/W floor with a Δ-aware one —
            # same formula the scanner uses: |Δshort| × (1 + edge_buffer).
            delta_aware_floor=(self.preset.scan_mode == "adaptive"),
            edge_buffer=self.preset.edge_buffer,
        )
        # The three broker-facing adapters are typed as ports so the
        # agent core never reaches into vendor-specific internals.  The
        # concrete classes still satisfy these Protocols via structural
        # typing — no inheritance required.
        self.executor: ExecutionPort = OrderExecutor(
            api_key=config.alpaca.api_key,
            secret_key=config.alpaca.secret_key,
            base_url=config.alpaca.base_url,
            trade_plan_dir=config.logging.trade_plan_dir,
            dry_run=config.trading.dry_run,
            data_provider=self.data_provider,   # for live quote refresh on execution
            # CRITICAL: must match the values passed to RiskManager above
            # — the executor's position sizer uses these to compute qty,
            # and a mismatch with the validator means trades pass the
            # risk gate at one budget and get sized at another (breaking
            # the C/W floor invariant).  Pre-2026-05-06 these read from
            # config.trading (.env), but the RiskManager read from the
            # preset; the two diverged whenever the operator changed
            # one without the other.  Now both route through the preset.
            max_risk_pct=max_risk_pct,                           # shared w/ RiskManager #4
            min_credit_ratio=min_credit_ratio,                   # shared w/ RiskManager #2
            # Adaptive mode: live-credit recheck + 1-tick haircut both use the
            # same Δ-aware floor RiskManager is enforcing, so a scanner-picked
            # plan can never be vetoed at execution time by a stale static
            # floor.  Mirrors the kwargs passed to RiskManager above.
            delta_aware_floor=(self.preset.scan_mode == "adaptive"),
            edge_buffer=self.preset.edge_buffer,
        )
        # Live mid-first debit ladder (backlog C1, skill 59 §3, 2026-10-27).
        if hasattr(self.executor, "debit_ladder_live"):
            self.executor.debit_ladder_live = (
                str(getattr(self.preset, "debit_ladder_mode", "off")) == "live")
            self.executor.debit_ladder_steps = max(1, int(getattr(self.preset, "debit_ladder_steps", 4)))
        self.position_monitor: PositionsPort = PositionMonitor(
            api_key=config.alpaca.api_key,
            secret_key=config.alpaca.secret_key,
            base_url=config.alpaca.base_url,
            # Profit-take threshold comes from the preset (skill 30). 50% is
            # the Balanced default; Conservative rides to 60%, Aggressive
            # banks at 40%. A mismatch between agent.py and the
            # PositionMonitor default would silently apply the wrong rule.
            profit_target_pct=self.preset.profit_target_pct,
            # §6.1: profit target judged at the cost to close at natural.
            profit_target_basis=self.preset.fill_model,
            # Skill 59: debit spread / calendar exit thresholds.
            debit_profit_target_pct=self.preset.debit_profit_target_pct,
            debit_stop_loss_pct=self.preset.debit_stop_loss_pct,
            debit_profit_target_basis=self.preset.debit_profit_target_basis,
            calendar_profit_target_pct=self.preset.calendar_profit_target_pct,
            calendar_max_strike_drift_pct=self.preset.calendar_max_strike_drift_pct,
            # 2026-11-01: close single-stock positions before a report they span.
            earnings_exit_enabled=self.preset.earnings_exit_enabled,
            earnings_exit_sessions=self.preset.earnings_exit_sessions,
            # 2026-11-06: debit target at mid, closed with a mid-first ladder.
            debit_exit_price=self.preset.debit_exit_price,
            debit_exit_max_giveback=self.preset.debit_exit_max_giveback,
            # 2026-11-06: put debits take profit earlier, call debits stop wider.
            debit_profit_target_pct_bear=self.preset.debit_profit_target_pct_bear,
            debit_stop_loss_pct_bull=self.preset.debit_stop_loss_pct_bull,
            # 2026-11-09: optional skip of the 1 % strike-proximity close.
            credit_strike_proximity_exit=self.preset.credit_strike_proximity_exit,
            # 2026-11-15: vol-band puts take profit at their own target.
            vol_band_profit_target_pct=self.preset.vol_band_put_profit_target_pct,
            # 2026-11-24 (skill 72): same-day momentum debit exits.
            same_day_target_pct=self.preset.same_day_target_pct,
            same_day_stop_pct=self.preset.same_day_stop_pct,
            same_day_close_et=self.preset.same_day_close_et,
        )
        if hasattr(self.position_monitor, "earnings_lookup"):
            from trading_agent.earnings_calendar import next_earnings_date as _ned
            self.position_monitor.earnings_lookup = _ned
        self.order_tracker: OrdersPort = OrderTracker(
            api_key=config.alpaca.api_key,
            secret_key=config.alpaca.secret_key,
            base_url=config.alpaca.base_url,
        )

        # JournalKB writes signals.jsonl + signals.md into the same
        # trade_journal/ directory — no extra folder needed.
        journal_dir = (
            config.intelligence.journal_dir
            if config.intelligence and config.intelligence.journal_dir
            else "trade_journal"
        )
        # Dry-run uses a SEPARATE journal file (skill 19 §1 decoupling).
        # Pre-2026-05-21 dry-run wrote into ``signals_live.jsonl`` with
        # a ``mode="DRY-RUN"`` tag; three readers (EOD recap, realized
        # P&L tile, _render_closed_today) forgot to filter and produced
        # the -$2,860 phantom-loss family of bugs. Now:
        #   live cycles → signals_live.jsonl
        #   dry-run     → signals_dryrun.jsonl
        # Production consumers (Telegram EOD, dashboard P&L tile) read
        # only signals_live.jsonl → dry-run pollution is structurally
        # impossible, not "carefully defended against".
        is_dry = bool(config.trading.dry_run)
        journal_run_mode = "dryrun" if is_dry else "live"
        self.journal_kb = JournalKB(
            journal_dir, run_mode=journal_run_mode, dry_run=is_dry,
        )
        logger.info(
            "Journal stream: %s (file: %s)",
            journal_run_mode, self.journal_kb.jsonl_path,
        )

        # ── Telegram alerter (skill 32, opt-in via env) ──────────────
        # No-op when TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are unset,
        # so existing installs without an env tweak see no behavioral
        # change. Only fires for operator-actionable events (PDT block,
        # close-cooldown engagement, post-close open failure).
        self.telegram = TelegramNotifier()
        # ── Exception monitor (skill 34) ─────────────────────────────
        # Operator visibility into silently-swallowed exceptions. Every
        # ``except Exception`` block in the agent should call
        # ``self._exception_monitor.record(...)`` so the failure is
        # journalled + (once per day per source) paged to the operator
        # via the Telegram error channel. Tests can inject a stub.
        from trading_agent.exception_monitor import (
            ExceptionMonitor, set_global_monitor,
        )
        self._exception_monitor = ExceptionMonitor(
            journal_kb=self.journal_kb,
            telegram=self.telegram,
        )
        # Register globally so modules constructed BEFORE the agent
        # (market_data_schwab, schwab_oauth, etc.) can fetch the same
        # monitor via ``get_global_monitor()`` and instrument their
        # except blocks without needing constructor injection.
        set_global_monitor(self._exception_monitor)
        if self.telegram.is_active:
            logger.info("Telegram alerter active (operator notifications enabled)")
        else:
            logger.debug(
                "Telegram alerter inactive — set TELEGRAM_BOT_TOKEN + "
                "TELEGRAM_CHAT_ID to enable operator notifications"
            )

        # ── Close-event collaborators (skill 35) ──────────────────────
        # Skill 35 decoupling. Pre-2026-05-22 _journal_close_event was
        # a ~300-line method that combined journal write, cooldown
        # bookkeeping, PDT detection, and three Telegram dispatches.
        # The four collaborators below isolate each concern; the
        # writer orchestrates them and is the only object _journal_
        # close_event delegates to. Tests can instantiate the writer
        # with stub collaborators — no MagicMock(spec=TradingAgent).
        from trading_agent.close_event_collaborators import (
            PartialFillCooldown, PdtBlockDetector,
            CloseAlertNotifier, CloseJournalWriter,
        )
        self._cooldown = PartialFillCooldown(
            journal_kb=self.journal_kb,
            threshold=PARTIAL_CLOSE_COOLDOWN_THRESHOLD,
            window_min=CLOSE_COOLDOWN_MINUTES,
        )
        self._pdt_detector = PdtBlockDetector(journal_kb=self.journal_kb)
        self._close_alerts = CloseAlertNotifier(
            send_alert=self._send_telegram_alert,
            telegram=self.telegram,
        )
        self._close_writer = CloseJournalWriter(
            journal_kb=self.journal_kb,
            cooldown=self._cooldown,
            pdt_detector=self._pdt_detector,
            alerts=self._close_alerts,
            price_lookup=self._cached_price,
        )

        # ── Per-ticker filter pipeline (skill 36, item 4) ─────────────
        # Pre-2026-05-22 the three early-return filters (directional
        # bias, RSI gate, high-IV block) were ~120 lines inlined at the
        # top of _process_ticker. Now constructor-injected so each
        # filter is testable in isolation. See skill 36.
        from trading_agent.ticker_filters import TickerFilters
        self._ticker_filters = TickerFilters(
            journal_kb=self.journal_kb,
            preset=self.preset,
        )

        # ── VIX regime monitor (skill 40, 2026-06-03) ─────────────────
        # Pages the operator when the volatility environment changes
        # (Normal → Elevated, Low → Compressed, etc.). Critical
        # operator-facing signal in quiet markets: lets the operator
        # know WHEN to expect the agent to start trading again, instead
        # of staring at silence on no-trade days.
        from trading_agent.vix_regime_monitor import VixRegimeMonitor
        self._vix_monitor = VixRegimeMonitor(
            data_provider=self.data_provider,
            journal_kb=self.journal_kb,
            telegram=self.telegram,
        )

        # Daily state store (drawdown + exit debounce)
        self.daily_state = DailyStateStore(config.logging.trade_plan_dir)

        # Register graceful-shutdown handlers so SIGTERM (docker stop,
        # systemctl stop, cron cancel) flushes the journal + logs
        # instead of losing the in-flight write buffer.
        _shutdown.install_signal_handlers(journal=self.journal_kb)

        # Intelligence layer (LLM + RAG + Journal) — optional
        self.llm_analyst = self._init_intelligence(config)

        # Tiered sentiment pipeline (news → FinGPT → verifier) behind a
        # single facade.  The facade owns a cycle-scoped ThreadPoolExecutor
        # so the worker is always drained on cycle exit — no more
        # instance-lifetime pool surviving a SIGTERM mid-call.  Short
        # circuits (earnings calendar, content-hash cache) live inside
        # the facade, not the agent, so the orchestration call site
        # stays trivial.
        # Short-circuit when the intelligence layer is fully disabled so we
        # don't pay the SentimentPipeline factory cost (transitively imports
        # NewsAggregator + FinGPTAnalyser + EarningsCalendar) for tests and
        # rule-only deployments. Was a measurable per-test hit because every
        # `TradingAgent(...)` instantiation triggered the factory.
        intel_cfg = config.intelligence
        intel_disabled = (
            intel_cfg is None
            or not getattr(intel_cfg, "enabled", False)
        )
        self.sentiment_pipeline: Optional[SentimentPipeline] = (
            None if intel_disabled
            else SentimentPipeline.from_config(intel_cfg)
        )
        # Back-compat handles — a few tests and journal helpers still
        # reach for these instance attributes by name.  Expose the
        # underlying components without reintroducing ownership.
        self.fingpt_analyser: Optional[FinGPTAnalyser] = (
            self.sentiment_pipeline.fingpt if self.sentiment_pipeline else None
        )
        self.news_aggregator: Optional[NewsAggregator] = (
            self.sentiment_pipeline.news_aggregator if self.sentiment_pipeline else None
        )
        self.sentiment_verifier: Optional[SentimentVerifier] = (
            self.sentiment_pipeline.verifier if self.sentiment_pipeline else None
        )

    def _init_intelligence(self, config: AppConfig):
        """Initialize the LLM intelligence layer if enabled."""
        intel_cfg = config.intelligence
        if not intel_cfg or not intel_cfg.enabled:
            logger.info("Intelligence layer DISABLED — rule-based mode only")
            return None

        try:
            llm_config = LLMConfig(
                provider=intel_cfg.llm_provider,
                base_url=intel_cfg.llm_base_url,
                model=intel_cfg.llm_model,
                embedding_model=intel_cfg.llm_embedding_model,
                api_key=intel_cfg.llm_api_key,
                temperature=intel_cfg.llm_temperature,
            )
            llm_client = LLMClient(llm_config)
            journal = TradeJournal(journal_dir=intel_cfg.journal_dir)
            kb = KnowledgeBase(
                kb_dir=intel_cfg.knowledge_base_dir,
                embed_fn=llm_client.embed,
            )
            analyst = LLMAnalyst(
                llm_client=llm_client,
                journal=journal,
                knowledge_base=kb,
                enabled=True,
            )
            logger.info(
                "Intelligence layer ENABLED — model=%s, provider=%s",
                intel_cfg.llm_model, intel_cfg.llm_provider,
            )
            return analyst

        except Exception as exc:  # noqa: skill-34-exempt — intelligence layer is optional; cycle falls back to rule-based
            logger.warning(
                "Failed to initialize intelligence layer: %s — "
                "continuing in rule-based mode",
                exc,
            )
            return None

    # Sentiment pipeline construction lives in
    # ``SentimentPipeline.from_config`` (wired once in __init__).  The
    # per-cycle call site is `_with_sentiment_pipeline()` below, which
    # context-manages the facade's background pool.

    @classmethod
    def from_env(cls, env_path: str = None) -> "TradingAgent":
        """Factory: create agent from environment / .env file."""
        config = load_config(env_path)
        setup_logging(config.logging.log_level, config.logging.log_dir)
        return cls(config)

    # ==================================================================
    # Main cycle — public entry point
    # ==================================================================

    def run_cycle(self) -> Dict:
        """
        Execute one full cycle with a hard timeout guard.

        If the cycle exceeds CYCLE_TIMEOUT_SECONDS the guard logs a
        TIMEOUT event to JournalKB and terminates the process so the
        scheduler can launch the next run cleanly.

        Concurrency
        -----------
        Singleton via ``self._cycle_lock``.  Only one cycle runs at a
        time per agent instance.  Concurrent callers (Streamlit's
        watchdog observer + auto-refresh + scheduled timer all firing
        on the same tick) get a fast-path "skip" result without
        starting a second cycle, so the dedup gate never sees a
        race-window where Alpaca hasn't yet listed an in-flight order.
        """
        # ── Singleton acquire (non-blocking) ─────────────────────────────
        if not self._cycle_lock.acquire(blocking=False):
            logger.info(
                "run_cycle skipped — another cycle is already in progress; "
                "this trigger is dropped to prevent duplicate submissions.")
            return {
                "status": "skipped_concurrent",
                "reason": "another cycle already in progress",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        try:
            return self._run_cycle_with_timeout_guard()
        finally:
            self._cycle_lock.release()

    def _run_cycle_with_timeout_guard(self) -> Dict:
        """Inner: timeout guard + exception handling, original body of
        ``run_cycle`` before the singleton wrapper was added."""
        # --- Timeout guard -----------------------------------------------
        def _on_timeout():
            reason = (
                f"Cycle TIMEOUT after {CYCLE_TIMEOUT_SECONDS}s "
                "— killing process to unblock scheduler"
            )
            logger.error(reason)
            self.journal_kb.log_cycle_error(
                "cycle_timeout",
                {"timeout_seconds": CYCLE_TIMEOUT_SECONDS},
            )
            # Use hard_exit — process may be hung on a syscall or
            # deadlocked on a mutex; clean teardown is unsafe.
            _shutdown.hard_exit(1, reason=reason)

        timer = threading.Timer(CYCLE_TIMEOUT_SECONDS, _on_timeout)
        timer.daemon = True
        timer.start()
        # -----------------------------------------------------------------

        cycle_start = time.monotonic()
        # Cycle-scope the sentiment pipeline's worker pool so its thread
        # is drained cleanly on every exit path — including SIGTERM and
        # uncaught exceptions.  The nullcontext fallback covers the
        # case where intelligence is disabled entirely.
        pipeline_ctx: contextlib.AbstractContextManager = (
            self.sentiment_pipeline
            if self.sentiment_pipeline is not None
            else contextlib.nullcontext()
        )
        try:
            with pipeline_ctx:
                result = self._run_cycle_impl()
        except Exception as exc:
            logger.exception("CYCLE FAILED with unhandled exception: %s", exc)
            self.journal_kb.log_cycle_error(
                str(exc), {"tickers": self.config.trading.tickers},
            )
            # Skill 34: page operator on the error channel. A top-level
            # cycle crash means NO trading happens this minute; if it's
            # sticky, no trading happens at all. Dedup'd by (exc_class,
            # source) per UTC day so a sustained outage still pages
            # exactly once.
            try:
                self._exception_monitor.record(
                    source="agent._run_cycle_impl",
                    exc=exc,
                    message=(
                        f"Cycle crashed with {type(exc).__name__}: {exc}. "
                        f"Tickers: {self.config.trading.tickers}"
                    ),
                )
            except Exception:                                     # noqa: BLE001, skill-34-exempt — monitor wrap; skill 34 §4 never propagate
                pass
            result = {
                "status": "error",
                "reason": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        finally:
            timer.cancel()

        elapsed = time.monotonic() - cycle_start
        logger.info(
            "Cycle completed in %.1fs / %ds budget",
            elapsed, CYCLE_TIMEOUT_SECONDS,
        )
        if elapsed > CYCLE_TIMEOUT_SECONDS * 0.8:
            logger.warning(
                "Cycle used %.0f%% of time budget — consider "
                "reducing ticker count or increasing interval",
                100 * elapsed / CYCLE_TIMEOUT_SECONDS,
            )
        return result

    # ==================================================================
    # Cycle implementation
    # ==================================================================

    def _maybe_log_intraday_chains(self) -> None:
        """Skill 69 — append the near-expiry chain snapshot when due."""
        try:
            from trading_agent import intraday_chain_log
            intraday_chain_log.maybe_log(self.preset, self.data_provider, datetime.now(EASTERN))
        except Exception as exc:                                # noqa: BLE001, skill-34-exempt — research logging must never break a cycle
            logger.warning("Intraday chain log failed: %s", exc)

    def _run_cycle_impl(self) -> Dict:
        """Core cycle logic — called inside run_cycle()'s timeout guard."""
        # --- After-hours shutdown guard -----------------------------------
        # Exit cleanly (code 0) when invoked outside NYSE market hours so
        # that a cron scheduler does not waste cycles on a closed market.
        # Set FORCE_MARKET_OPEN=true (or force_market_open=True in config)
        # to bypass this check in tests or paper-trading outside hours.
        if not self.config.trading.force_market_open and not _is_within_market_hours():
            now_et = datetime.now(EASTERN)
            reason = (
                f"Outside NYSE market hours "
                f"({now_et.strftime('%A %H:%M ET')}) — shutting down cleanly"
            )
            logger.info(reason)
            self.journal_kb.log_cycle_error(
                "after_hours_shutdown",
                {
                    "local_time_et": now_et.isoformat(),
                    "market_window": market_window_str(),
                },
            )
            # ── EOD Telegram recap (skill 32 §3.8) ─────────────────────
            # Best-effort, deduped to once per trading day, only fires
            # AFTER today's market close. A failure inside this helper
            # never blocks graceful_exit — the alert is paging, not
            # business-critical.
            try:
                self._maybe_send_eod_summary()
            except Exception as exc:                            # noqa: BLE001, skill-34-exempt — EOD recap is best-effort at shutdown; agent already exiting
                logger.warning("EOD summary attempt failed: %s", exc)
            self._maybe_warn_schwab_reauth()
            # graceful_exit: we decided to stop; logs + journal are healthy.
            _shutdown.graceful_exit(0, reason="after_hours_shutdown", context={
                "local_time_et": now_et.isoformat(),
            })
        # ------------------------------------------------------------------

        logger.info("=" * 70)
        logger.info(
            "TRADING CYCLE START — %s",
            datetime.now(timezone.utc).isoformat(),
        )
        logger.info(
            "Tickers: %s | Mode: %s | Dry-run: %s",
            self.config.trading.tickers,
            self.config.trading.mode,
            self.config.trading.dry_run,
        )
        logger.info("=" * 70)

        # Pre-flight: fetch account info
        account = self.data_provider.get_account_info()
        if not account:
            msg = "Cannot fetch account info — aborting cycle."
            logger.error(msg)
            self.journal_kb.log_cycle_error(msg)
            return {
                "status": "error",
                "reason": "Account info unavailable",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        account_balance = float(account.get("equity", 0))
        account_buying_power = float(account.get("buying_power", account_balance))
        account_type = "paper" if "paper" in self.config.alpaca.base_url else "live"
        market_open = self.data_provider.is_market_open()

        logger.info(
            "Account: balance=$%s, buying_power=$%s, type=%s, market_open=%s",
            f"{account_balance:,.2f}",
            f"{account_buying_power:,.2f}",
            account_type, market_open,
        )
        logger.info("Schedule interval: %s", self.config.trading.schedule_interval)

        # --- Daily Drawdown Circuit Breaker ---
        if check_daily_drawdown(
            self.daily_state,
            current_equity=account_balance,
            drawdown_limit=self.config.trading.daily_drawdown_limit,
            journal_kb=self.journal_kb,
        ):
            reason = (
                f"Daily drawdown limit "
                f"({self.config.trading.daily_drawdown_limit * 100:.0f}%) "
                f"exceeded — stopping all trading"
            )
            logger.critical(reason)
            # graceful_exit: drawdown is a decided policy stop, not a hang.
            _shutdown.graceful_exit(1, reason="daily_drawdown_breaker", context={
                "equity": account_balance,
                "limit_pct": self.config.trading.daily_drawdown_limit * 100,
            })

        # --- Liquidation Mode Check ---
        liquidation_mode = self._check_liquidation_mode(
            account_balance, account_buying_power)
        if liquidation_mode:
            logger.warning(
                "LIQUIDATION MODE: buying power >%.0f%% used — "
                "closing positions only, no new trades",
                self.config.trading.max_buying_power_pct * 100,
            )

        # ------------------------------------------------------------------
        # Pre-fetch data for all tickers in parallel (5-min optimisation)
        # ------------------------------------------------------------------
        tickers = self.config.trading.tickers
        logger.info("Pre-fetching market data for %d ticker(s)…", len(tickers))
        self.data_provider.prefetch_historical_parallel(tickers)
        self.data_provider.fetch_batch_snapshots(tickers)

        # Skill 40 — VIX regime check. Best-effort; never blocks cycle.
        # Fires a Telegram alert on zone transitions so the operator
        # knows when conditions become favorable (or unfavorable) for
        # credit spreads. The monitor self-dedupes to once-per-zone-
        # transition per UTC day.
        self._vix_monitor.check_and_alert()

        # Skill 42 — Hourly portfolio review (long-term evaluator
        # digest). Folded into the spread agent's
        # cycle so the pi's existing loop owns BOTH workloads — no
        # separate cron / Cowork scheduled task needed.
        #
        # Cheap minute-of-hour gate runs first: only fire on cycles
        # where the wall clock minute is in [30, 34] — about three ~95 s
        # cycles per hour; the body-hash dedup keeps it to one message.
        # Everything else
        # (market-hours, env opt-out, body-hash dedup) is enforced
        # inside run_scheduler so the in-cycle invocation behaves
        # IDENTICALLY to the standalone CLI.
        self._maybe_run_portfolio_review()
        self._maybe_log_intraday_chains()          # skill 69 — research data, no orders

        # ------------------------------------------------------------------
        # Stage 1: MONITOR existing positions
        # ------------------------------------------------------------------
        logger.info("=" * 70)
        logger.info("STAGE 1 — MONITOR EXISTING POSITIONS")
        logger.info("=" * 70)

        monitor_results = self._stage_monitor(account_balance)

        # ── Per-ticker + per-sector position-cap dedup (item 5) ────────
        # Extracted to trading_agent/position_caps.py so the cap logic
        # is testable in isolation. The function returns the union of
        # tickers blocked by either cap, plus per-ticker/per-sector
        # counts for the log + dashboards.
        from trading_agent.position_caps import compute_position_cap_dedup_set
        (
            tickers_with_positions,
            positions_per_ticker,
            positions_per_sector,
            sectors_at_cap,
        ) = compute_position_cap_dedup_set(
            monitor_results, tickers,
            sector_for=sector_for,
            max_positions_per_ticker=self._max_per_ticker(),
            max_positions_per_sector=MAX_POSITIONS_PER_SECTOR,
        )
        if positions_per_ticker:
            logger.info(
                "Open positions snapshot — %s (cap: %d/ticker, "
                "%d/sector); sectors at cap: %s",
                {t: n for t, n in sorted(positions_per_ticker.items())},
                self._max_per_ticker(),
                MAX_POSITIONS_PER_SECTOR,
                sorted(sectors_at_cap) or "[]",
            )

        # ------------------------------------------------------------------
        # Stage 1.5: Stale-order maintenance
        # ------------------------------------------------------------------
        # Cancel stuck limits that have been on the book longer than
        # STALE_ORDER_MAX_AGE_MIN so the next planning pass can re-price
        # against a fresh mid.  Then collect the tickers of every
        # remaining open order and union them into tickers_with_positions
        # — the original dedup only blocked tickers with FILLED spreads,
        # which let the cycle stack identical limit orders on top of an
        # unfilled one (root cause of the duplicate-GOOG issue).
        try:
            self._cancel_stale_orders(tickers)
        except Exception as exc:  # noqa: skill-34-exempt — stale-order maintenance is best-effort; next cycle retries
            logger.warning("Stale-order maintenance failed: %s", exc)

        try:
            tickers_with_open_orders = self._tickers_with_open_orders()
            if tickers_with_open_orders:
                logger.info(
                    "Open orders pending fill on: %s — these tickers will "
                    "be skipped in Stage 2 to avoid duplicate submissions",
                    sorted(tickers_with_open_orders),
                )
                tickers_with_positions |= tickers_with_open_orders
                # A pending order will become a position: count it toward
                # its sector cap too (2026-10-05 sector-cap fix).
                for t in sorted(tickers_with_open_orders - set(positions_per_ticker)):
                    tickers_with_positions |= self._register_open(
                        t, tickers, positions_per_ticker, positions_per_sector)
        except Exception as exc:  # noqa: skill-34-exempt — open-order dedup is best-effort; next cycle retries
            logger.warning("Open-order dedup failed: %s", exc)

        # ------------------------------------------------------------------
        # Stage 2: OPEN new positions
        # ------------------------------------------------------------------
        logger.info("=" * 70)
        logger.info("STAGE 2 — OPEN NEW POSITIONS")
        logger.info("=" * 70)

        # ── Fail-closed dedup gate ──────────────────────────────────────
        # If Stage 1 couldn't read open positions from the broker (RPC
        # failure — Connection reset, timeout, 5xx), we don't actually
        # know what's already on the book.  In that state, opening new
        # positions is a duplicate-submission risk: on 2026-05-05 a
        # 100ms TCP reset led to a duplicate DIA Iron Condor.  Skip
        # the new-trade loop entirely and try again next cycle when
        # the broker call recovers.  Stage 1's exit/close path already
        # short-circuited (no spreads to evaluate), so this is purely
        # about not adding new exposure under uncertainty.
        if monitor_results.get("fetch_failed"):
            logger.warning(
                "STAGE 2 SKIPPED — broker position fetch failed in "
                "Stage 1.  Refusing to open new positions until the "
                "next cycle confirms current account state.  This is "
                "the fail-closed dedup gate; transient broker outages "
                "should not cause duplicate orders.")
            self.journal_kb.log_cycle_error(
                "stage2_skipped_position_fetch_failed",
                {"reason": "broker_position_fetch_returned_none"},
            )
            return {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "account_balance": account_balance,
                "monitor": monitor_results,
                "new_trades": [],
                "order_summary": {
                    "open_orders": {"total": 0},
                    "recent_fills": {"total": 0},
                    "skipped_reason": "stage2_skipped_position_fetch_failed",
                },
            }

        # ── Market risk state (skill 58) ────────────────────────────────
        # Whole-market overlay computed once per cycle. CAPITULATION
        # (size multiplier 0) blocks every new entry; exits ran in Stage 1.
        # Kill switch / drawdown governor (skill 62), then the market risk
        # state (skill 58): either may skip Stage 2; exits already ran.
        stage2_skip = self._stage2_gates(tickers, account_balance, account_buying_power, account_type,
                                         market_open, monitor_results, tickers_with_positions)
        if stage2_skip is not None:
            return stage2_skip

        risk_used, risk_budget = self._total_risk_state(monitor_results, account_balance)
        # Entry confirmation + hourly entry limit (2026-10-05).
        self._begin_entry_gates()
        # Backlog §6.7 laddering inputs (read by the gate in _process_ticker).
        from trading_agent.position_caps import open_expirations, open_pls
        self._open_expirations = open_expirations(monitor_results)
        self._open_pls = open_pls(monitor_results)
        # E6 direction budgets and the E4 book-delta reading (2026-10-26).
        from trading_agent.position_caps import direction_exposure
        self._direction_exposure = direction_exposure(monitor_results)
        self._book_delta_update(account_balance)
        self._opened_today = self._tickers_opened_today()

        new_trade_results = list(self._same_day_results)
        for ticker in tickers:
            # Check for shutdown between tickers so a SIGTERM mid-cycle
            # stops the loop cleanly at the next safe point.
            if _shutdown.shutdown_requested():
                logger.warning(
                    "Shutdown requested — aborting ticker loop at %s", ticker)
                break

            if ticker in tickers_with_positions:
                # tickers_with_positions includes BOTH filled spreads
                # (Stage 1) and pending limit orders (Stage 1.5 dedup),
                # so this branch covers both.  The journal reason is
                # kept generic to avoid log churn for a single string.
                logger.info(
                    "[%s] Already has an open spread or pending order — skipping",
                    ticker,
                )
                self.journal_kb.log_signal(
                    ticker=ticker,
                    action="skipped_existing",
                    price=self._cached_price(ticker),
                    raw_signal={"reason": "Existing open position or pending order"},
                )
                new_trade_results.append({
                    "ticker": ticker,
                    "status": "skipped",
                    "reason": "Existing open position or pending order",
                })
                continue

            if liquidation_mode:
                self.journal_kb.log_signal(
                    ticker=ticker,
                    action="skipped_liquidation_mode",
                    price=self._cached_price(ticker),
                    raw_signal={"reason": "Liquidation Mode — buying power exhausted"},
                )
                new_trade_results.append({
                    "ticker": ticker,
                    "status": "skipped",
                    "reason": "Liquidation Mode",
                })
                continue

            skip = (self._entry_rate_gate(ticker)
                    or self._total_risk_gate(ticker, risk_used, risk_budget, account_balance))
            if skip is not None:
                new_trade_results.append(skip)
                continue

            try:
                result = self._process_ticker(
                    ticker, account_balance, account_buying_power,
                    account_type, market_open,
                )
                new_trade_results.append(result)
                if self._entered(result):
                    risk_used += self._submitted_risk(result)
                    from trading_agent.position_caps import add_exposure
                    add_exposure(self._direction_exposure, ticker,
                                 str(result.get("strategy") or ""), self._submitted_risk(result))
                    self._count_entry(ticker)
                    self._consume_entry(ticker, result)
                    self._open_expirations.setdefault(ticker, []).append(
                        str(result.get("expiration", "")))
                    self._opened_today.add(ticker)
                    tickers_with_positions |= self._register_open(
                        ticker, tickers, positions_per_ticker, positions_per_sector)
            except InsufficientDataError as exc:
                # Expected condition — ticker has too little history for a
                # reliable SMA-200 classification. Log as a warning and
                # skip cleanly; this is not an error worth paging on.
                logger.warning("[%s] Skipped — %s", ticker, exc)
                new_trade_results.append({
                    "ticker": ticker,
                    "status": "skipped",
                    "reason": f"insufficient_data: {exc}",
                })
            except Exception as exc:
                logger.exception("[%s] Unhandled error: %s", ticker, exc)
                self.journal_kb.log_error(
                    ticker=ticker,
                    error=str(exc),
                    price=self._cached_price(ticker),
                )
                # Skill 34: page operator on the error channel. A ticker
                # that always crashes here silently drops out of the
                # watchlist — operator needs to know which one + why.
                # Dedup'd by (exc_class, source) per UTC day so 1
                # broken ticker pages once, not every cycle.
                try:
                    self._exception_monitor.record(
                        source="agent._process_ticker",
                        exc=exc,
                        ticker=ticker,
                        message=(
                            f"Per-ticker unhandled {type(exc).__name__} "
                            f"on {ticker}: {exc}"
                        ),
                    )
                except Exception:                                 # noqa: BLE001, skill-34-exempt — monitor wrap; skill 34 §4 never propagate
                    pass
                new_trade_results.append({
                    "ticker": ticker,
                    "status": "error",
                    "reason": str(exc),
                })

        self._set_trade_risk_pct(self._cycle_risk_pct)
        self._finish_entry_gates()

        # ------------------------------------------------------------------
        # Order status summary
        # ------------------------------------------------------------------
        order_summary = self._check_order_statuses()

        logger.info("=" * 70)
        logger.info(
            "TRADING CYCLE COMPLETE — %d tickers processed",
            len(new_trade_results),
        )
        self._print_summary(new_trade_results)
        logger.info("=" * 70)

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "account_balance": account_balance,
            "monitor": monitor_results,
            "new_trades": new_trade_results,
            "order_summary": order_summary,
        }

    # ==================================================================
    # Stage 1: Position monitoring
    # ==================================================================

    def _reconcile_wheel_expirations(self) -> None:
        """Skill 40 §2.9 — once per day, journal expired Wheel legs as
        assigned / called away / expired worthless (wheel_lifecycle)."""
        try:
            from pathlib import Path
            from trading_agent.journal_reader import JournalReader
            from trading_agent.positions_provider import AlpacaPositionsProvider
            from trading_agent.wheel_lifecycle import reconcile
            from zoneinfo import ZoneInfo

            reconcile(
                journal_reader=JournalReader(self.journal_kb.jsonl_path),
                positions_provider=AlpacaPositionsProvider(
                    self.config.alpaca.api_key, self.config.alpaca.secret_key,
                    self.config.alpaca.base_url),
                journal_kb=self.journal_kb,
                today=datetime.now(ZoneInfo("America/New_York")).date(),
                sentinel=Path(self.journal_kb.journal_dir) / ".wheel_reconcile_date",
            )
        except Exception as exc:                                  # noqa: BLE001, skill-34-exempt — reconcile is best-effort; retried next cycle
            logger.warning("Wheel expiry reconcile failed: %s", exc)

    @staticmethod
    def _publish_valuations(spreads, underlying_prices: Dict[str, float]) -> None:
        """Skill 50 — publish the monitor's own valuation so /triage reads
        the same mid P&L the exit rules just used (not a second feed)."""
        try:
            from trading_agent.position_snapshot import build_snapshot, write_snapshot
            write_snapshot(build_snapshot(spreads, underlying_prices))
        except Exception as exc:                                  # noqa: BLE001, skill-34-exempt — snapshot is a read-side convenience
            logger.warning("Position valuation snapshot not written: %s", exc)

    def _stage_monitor(self, account_balance: float) -> Dict:
        """
        Fetch positions, classify regimes, evaluate exit signals,
        and close spreads that need closing.

        Return-shape contract
        ---------------------
        Always returns a dict with keys ``total_spreads`` (int),
        ``positions`` (list), ``closed`` (list).  When the broker
        position fetch fails, the dict additionally carries
        ``fetch_failed=True`` so the calling cycle can fail closed
        on Stage 2 (don't open new positions when we don't know what
        already exists).  An empty broker response (``[]``) is
        distinct from a failed RPC (``None``) — the former returns
        ``fetch_failed=False`` (clean slate), the latter
        ``fetch_failed=True`` (unknown state).
        """
        self._reconcile_wheel_expirations()
        positions = self.position_monitor.fetch_open_positions()

        if positions is None:
            # RPC failed — propagate the unknown state up so Stage 2
            # can short-circuit. Don't conflate with "no positions."
            logger.warning(
                "Position fetch failed — Stage 2 will skip new entries "
                "this cycle to avoid duplicate-submission bugs.")
            # Surface to operator via journal so the dashboard's
            # Recent Journal Entries panel shows the connectivity
            # blip without requiring a log scrape.  Bypasses dedup
            # so successive cycles all surface the issue (warnings
            # are material — see _DEDUP_BYPASS_ACTIONS).
            try:
                self.journal_kb.log_warning(
                    source="position_monitor",
                    message=(
                        "Broker position fetch failed (retries "
                        "exhausted) — Stage 2 entries skipped this "
                        "cycle to prevent duplicate submission. The "
                        "dedup gate is failing closed by design."
                    ),
                )
            except Exception as exc:                              # noqa: BLE001, skill-34-exempt — journal-warning write is best-effort; primary log path covers operator
                logger.warning("Failed to journal position-fetch warning: %s", exc)
            return {"total_spreads": 0, "positions": [], "closed": [],
                    "fetch_failed": True}

        if not positions:
            logger.info("No open option positions found.")
            self._apply_profit_trail([])   # broker confirms none: settle tracked positions
            # Broker confirms a flat book: publish an empty snapshot so the
            # last cycle's rows don't linger as "broker_only" (2026-11-09).
            self._publish_valuations([], {})
            return {"total_spreads": 0, "positions": [], "closed": [],
                    "fetch_failed": False}

        # Skill 44 §4 — value legs at quote mid, not Alpaca's last-trade
        # mark, so bid/ask noise doesn't trip stops. Legs without a usable
        # quote keep the broker mark.
        self._share_deltas = {}
        try:
            quotes = self.data_provider.fetch_option_quotes(
                [p.symbol for p in positions])
            positions = remark_positions_at_mid(positions, quotes or {})
            # E4: leg deltas from the same quotes (no extra call).
            from trading_agent.book_delta import share_deltas
            self._share_deltas = share_deltas(positions, quotes or {})
        except Exception as exc:                                  # noqa: BLE001, skill-34-exempt — re-mark is best-effort; broker marks remain valid
            logger.warning("Mid re-mark failed (%s) — using broker marks", exc)

        trade_plans = self._load_trade_plans()
        spreads = self.position_monitor.group_into_spreads(positions, trade_plans)
        self._alert_orphan_legs(spreads)
        if not spreads:
            logger.info("Could not match positions to any trade plans.")
            return {"total_spreads": 0, "positions": [], "closed": []}

        # Skill 40 §2.9 — live |Δ| for Wheel legs so the CSP delta stop can fire.
        attach_wheel_short_deltas(spreads, self.data_provider.fetch_option_chain)

        underlyings = {s.underlying for s in spreads}
        current_regimes: Dict = {}
        underlying_prices: Dict[str, float] = {}
        for ticker in underlyings:
            try:
                analysis = self.regime_classifier.classify(ticker)
                current_regimes[ticker] = analysis.regime
                logger.info(
                    "[%s] Current regime: %s",
                    ticker, analysis.regime.value,
                )
            except Exception as exc:  # noqa: skill-34-exempt — regime classify falls back to neutral inside the try
                logger.warning("[%s] Could not classify regime: %s", ticker, exc)
            price = self._cached_price(ticker)
            if price > 0:
                underlying_prices[ticker] = price

        spreads = self.position_monitor.evaluate(
            spreads, current_regimes, underlying_prices)
        spreads = self._apply_profit_trail(spreads)

        self._publish_valuations(spreads, underlying_prices)

        # ── PDT same-day-open detection ─────────────────────────────────
        # Build the set of tickers with action="submitted" today (UTC).
        # Used below to suppress REGIME_SHIFT exits on small accounts so
        # we don't trip pattern-day-trading protection.  See the SPY
        # zombie-close incident on 2026-05-06.
        same_day_tickers = self._tickers_opened_today()
        pdt_restricted = account_balance < PDT_EQUITY_THRESHOLD
        if pdt_restricted and same_day_tickers:
            logger.info(
                "PDT-restricted account ($%.2f < $25K). Same-day-open "
                "tickers: %s. REGIME_SHIFT exits will be suppressed for "
                "these (real-risk exits like STRIKE_PROXIMITY still fire).",
                account_balance, sorted(same_day_tickers),
            )

        # ── PDT-aware DTE cap (skill 33) ─────────────────────────────
        # When sub-$25K, cap each strategy's DTE at preset.pdt_dte_cap
        # so the planner picks shorter expirations. Reduces overnight
        # drift risk for positions that can't be closed same-day. When
        # the account is at-or-above the PDT threshold, restore the
        # preset's original DTE (no cap). Called every cycle so an
        # intraday balance transition adjusts the planner reactively.
        cap = self.preset.pdt_dte_cap if pdt_restricted else None
        try:
            self.strategy_planner.apply_pdt_dte_cap(cap)
            if pdt_restricted:
                logger.info(
                    "PDT DTE cap engaged — vertical/IC/mean-reversion "
                    "capped at %d days (was preset value).",
                    cap,
                )
        except Exception as exc:                                # noqa: BLE001, skill-34-exempt — PDT DTE cap is opportunistic; preset DTE used unchanged
            logger.warning(
                "apply_pdt_dte_cap raised — preset DTE unchanged: %s", exc,
            )

        # Reactive PDT-block set (skill 17 §4). Read journal once per
        # cycle for tickers whose close attempt earlier today was rejected
        # by Alpaca with code 40310100. Subsequent same-day attempts on
        # these tickers will short-circuit in the close loop below — no
        # speculative suppression, only after a real broker response.
        pdt_blocked_today = self._pdt_blocked_today_tickers()
        if pdt_blocked_today:
            logger.info(
                "PDT-blocked-today tickers (Alpaca confirmed code 40310100): "
                "%s. Auto-close suppressed for these until UTC midnight.",
                sorted(pdt_blocked_today),
            )

        closed = []
        for spread in self._exit_order(spreads):
            if self._should_exit_spread(spread):
                # ── Cooldown guard ────────────────────────────────────────
                # If this ticker has hit PARTIAL_CLOSE_COOLDOWN_THRESHOLD
                # consecutive partial fills, park further auto-closes for
                # CLOSE_COOLDOWN_MINUTES.  Naive retry is hopeless on
                # zombie partial-fill states (Alpaca's reason — PDT,
                # uncovered, buying-power — doesn't lift on its own; the
                # operator has to manually clean up via the broker UI).
                cooldown_left = self._close_cooldown_minutes_remaining(
                    spread.underlying)
                if cooldown_left > 0:
                    streak, _ = self._close_failed_streak_within_window(
                        spread.underlying)
                    logger.warning(
                        "[%s] Close cooldown active — %d min remaining "
                        "(%d consecutive partial fills). Skipping retry. "
                        "Manually close the position on Alpaca's UI to "
                        "clear the zombie state.",
                        spread.underlying, cooldown_left,
                        streak,
                    )
                    continue

                # ── PDT REGIME_SHIFT suppression ────────────────────────
                # On a sub-$25K account, opening AND closing the same
                # ticker on the same day counts as a "day trade" under
                # FINRA's PDT rule — Alpaca rejects with code 40310100
                # (`pattern day trading protection`).  Hold overnight
                # and let tomorrow's cycle close it without the same-day
                # day-trade flag.  Real-risk exits (STRIKE_PROXIMITY,
                # HARD_STOP, DTE_SAFETY) still fire because those are
                # worth the PDT hit — UNLESS Alpaca has actually
                # confirmed the PDT block via API response earlier
                # today (see next gate).
                if (pdt_restricted
                        and spread.underlying in same_day_tickers
                        and spread.exit_signal == ExitSignal.REGIME_SHIFT):
                    logger.warning(
                        "[%s] PDT-suppressed REGIME_SHIFT exit — position "
                        "opened today, account equity $%.2f < $25K PDT "
                        "threshold. Holding overnight to avoid day-trade "
                        "flag. Will reconsider on next session's cycle.",
                        spread.underlying, account_balance,
                    )
                    continue

                # ── Reactive PDT-block suppression (skill 17 §4) ─────────
                # Skip the close attempt ONLY when Alpaca has already
                # responded with code 40310100 (pattern day trading
                # protection) on this ticker earlier today. The flag
                # was written by ``_journal_close_event`` after the
                # first failed attempt; the helper reads the journal
                # and looks for a same-UTC-day pdt_blocked_today marker.
                # This is REACTIVE — we don't speculatively gate based
                # on PDT-restriction + same-day-open. The first close
                # attempt always proceeds; only AFTER seeing the broker
                # respond with PDT do we stop retrying. Reduces API
                # spam from 18+ failed close attempts per day per
                # stuck position (observed in pi-diagnostics 2026-05-20)
                # down to a single attempt + clean journal record.
                if spread.underlying in pdt_blocked_today:
                    self.journal_kb.log_signal(
                        ticker=spread.underlying,
                        action="skipped_pdt_blocked",
                        price=self._cached_price(spread.underlying),
                        raw_signal={
                            "reason": (
                                "Alpaca returned code 40310100 (pattern "
                                "day trading protection) earlier today. "
                                "Subsequent close attempts suppressed "
                                "until UTC midnight."
                            ),
                            "exit_signal": spread.exit_signal.value,
                            "exit_reason": spread.exit_reason,
                            "account_balance": account_balance,
                            "spread_strategy": spread.strategy_name,
                        },
                        notes=(
                            f"skipped_pdt_blocked: {spread.strategy_name}, "
                            f"{spread.exit_signal.value} — broker confirmed "
                            f"PDT block earlier today"
                        ),
                    )
                    logger.warning(
                        "[%s] Auto-close suppressed — Alpaca confirmed PDT "
                        "block earlier today (code 40310100). Position is "
                        "at risk (%s: %s) but retrying is futile until "
                        "UTC midnight. Manual close via Alpaca UI accepts "
                        "the day-trade flag if intervention is needed.",
                        spread.underlying,
                        spread.exit_signal.value,
                        spread.exit_reason,
                    )
                    continue

                # ── Defensive-roll dispatcher (skill 31) ─────────────────
                # When STRIKE_PROXIMITY would otherwise just close at a loss,
                # try evaluating a defensive roll (close + reopen further-OTM).
                # _maybe_defensive_roll returns a result dict if the roll
                # ran (success or failure — already journalled), else None
                # if the roll was declined and we should fall through to
                # the normal close path. The six-predicate evaluator (skill 31)
                # ensures the roll only fires when it's economically positive.
                if (spread.exit_signal == ExitSignal.STRIKE_PROXIMITY
                        and self.preset.defensive_roll_enabled):
                    roll_outcome = self._maybe_defensive_roll(
                        spread, account_balance,
                    )
                    if roll_outcome is not None:
                        closed.append(roll_outcome)
                        continue

                # Capture pre-close state for the audit-trail journal entry —
                # spread.legs may be partially populated after close_spread()
                # mutates leg statuses, so snapshot what the user is paying
                # for now.
                close_context = {
                    "strategy":       spread.strategy_name,
                    "exit_signal":    spread.exit_signal.value,
                    "exit_reason":    spread.exit_reason,
                    "exit_immediate": spread.exit_signal in IMMEDIATE_EXIT_SIGNALS,
                    "net_unrealized_pl": float(getattr(spread, "net_unrealized_pl", 0) or 0),
                    "original_credit":   float(getattr(spread, "original_credit", 0) or 0),
                    "max_loss":          float(getattr(spread, "max_loss", 0) or 0),
                    "spread_width":      float(getattr(spread, "spread_width", 0) or 0),
                    "expiration":        getattr(spread, "expiration", "") or "",
                    "short_strikes":     list(getattr(spread, "short_strikes", []) or []),
                    "regime_at_close":   (current_regimes.get(spread.underlying).value
                                          if current_regimes.get(spread.underlying) is not None
                                          else "unknown"),
                    "origin":            getattr(spread, "origin", "trade_plan"),
                }
                if self.config.trading.dry_run:
                    logger.info(
                        "[%s] DRY RUN — would close %s (%s: %s)",
                        spread.underlying, spread.strategy_name,
                        spread.exit_signal.value, spread.exit_reason,
                    )
                    closed.append({
                        "underlying": spread.underlying,
                        "signal": spread.exit_signal.value,
                        "reason": spread.exit_reason,
                        "action": "dry_run_close",
                    })
                    self._journal_close_event(
                        spread, close_context, leg_results=[],
                        fill_status="dry_run", dry_run=True,
                    )
                else:
                    self._prepare_close(spread)
                    result = self.executor.close_spread(spread)
                    closed.append(result)
                    if isinstance(result, dict) and result.get("deferred"):
                        # Nothing filled down to the floor: still open, not
                        # a failed close — the next cycle re-evaluates.
                        logger.info("[%s] Profit close not filled down to $%.2f profit — "
                                    "holding, retry next cycle", spread.underlying,
                                    spread.close_min_profit or 0.0)
                        continue
                    leg_results = result.get("leg_results", []) if isinstance(result, dict) else []
                    # Realized P&L from the actual close fill when known;
                    # the exit-signal mark is kept for comparison (skill 17).
                    close_context["signal_mark_pl"] = close_context["net_unrealized_pl"]
                    realized = result.get("realized_pl") if isinstance(result, dict) else None
                    if realized is not None:
                        close_context["net_unrealized_pl"] = float(realized)
                        close_context["close_fill_debit"] = result.get("fill_debit")
                        close_context["pl_source"] = "fill"
                    else:
                        close_context["pl_source"] = "signal_mark"
                    fill_status = (
                        "complete" if (isinstance(result, dict) and result.get("all_closed"))
                        else "partial"
                    )
                    # ── Cooldown bookkeeping ──────────────────────────────
                    # IMPORTANT: do this BEFORE journaling so the row can
                    # capture the resulting cooldown state.  On a complete
                    # close, clear any prior partial-fill state so the
                    # next opening of this ticker starts fresh.  On a
                    # partial fill, increment the per-ticker counter; if
                    # it reaches PARTIAL_CLOSE_COOLDOWN_THRESHOLD, park
                    # the ticker in a cooldown window so the cycle stops
                    # hammering the broker with hopeless retries.  The
                    # cooldown timestamp is then surfaced in the journal
                    # row so the dashboard can render a manual-
                    # intervention warning banner without re-deriving the
                    # state from log scraping.
                    if fill_status == "complete":
                        self._clear_close_cooldown(spread.underlying)
                    else:
                        self._record_partial_close(spread.underlying)
                    self._journal_close_event(
                        spread, close_context, leg_results=leg_results,
                        fill_status=fill_status, dry_run=False,
                    )

                if self.llm_analyst:
                    self._learn_from_close(spread)

        summary = self.position_monitor.summary(spreads)
        summary["closed"] = closed
        return summary

    # ==================================================================
    # Defensive roll (skill 31)
    # ==================================================================

    def _maybe_defensive_roll(self, spread, account_balance: float
                              ) -> Optional[Dict]:
        """Run the six-predicate evaluator and execute the roll if all pass.

        Skill 31 §3 — orchestrates the close-then-open atomic sequence.

        Returns:
          * ``Dict`` if the roll ran (whether it succeeded, partially
            failed, or got declined post-predicate) — caller adds to
            ``closed`` list and skips the normal close path
          * ``None`` if the evaluator declined OR an upstream step
            (regime classify / plan / risk) failed — caller falls
            through to the normal close path, which closes the
            threatened spread at the STRIKE_PROXIMITY signal

        All outcomes are journalled inside this method — caller doesn't
        need to add a separate journal call.
        """
        ticker = spread.underlying
        cur_price = self._cached_price(ticker)
        if cur_price <= 0:
            logger.warning(
                "[%s] Defensive-roll declined — no cached price; "
                "falling through to normal close.", ticker)
            return None

        # ── Build candidate ─────────────────────────────────────────
        # Re-run the planner so the candidate uses the current chain
        # and current regime. If the regime has flipped (e.g. the
        # underlying broke through what was sideways into bearish),
        # the planner returns a different strategy and the evaluator's
        # SAME-DIRECTION predicate will reject — that's the correct
        # behaviour (we don't want to roll a bull put into a bear
        # call mid-defense).
        try:
            analysis = self.regime_classifier.classify(ticker)
            new_plan = self.strategy_planner.plan(ticker, analysis)
        except Exception as exc:
            logger.warning(
                "[%s] Defensive-roll: plan attempt crashed (%s) — "
                "falling through to normal close.", ticker, exc)
            # Skill 34: roll-attempt crash is risk-bearing — operator
            # should know which subsystem broke (regime / planner).
            self._exception_monitor.record(
                source="agent._maybe_defensive_roll/plan",
                exc=exc, ticker=ticker,
            )
            return None

        if not getattr(new_plan, "valid", False):
            logger.info(
                "[%s] Defensive-roll: planner returned no valid candidate "
                "— falling through to normal close.", ticker)
            self.journal_kb.log_signal(
                ticker=ticker, action="defensive_roll_evaluated",
                price=cur_price,
                raw_signal={
                    "decision": "skip_no_candidate",
                    "reason": "planner returned no valid candidate",
                    "exit_signal": spread.exit_signal.value,
                },
            )
            return None

        # ── Compute evaluator inputs ────────────────────────────────
        # debit_to_close estimated from unrealized P&L. For a credit
        # spread opened at $X credit currently showing $Y loss, the
        # debit to close ≈ X + Y per spread. Crude but conservative —
        # the predicate compares against new credit which is also
        # a planner estimate.
        original_credit_per_spread = float(
            getattr(spread, "original_credit", 0.0) or 0.0
        )
        unrealized_per_spread = float(
            getattr(spread, "net_unrealized_pl_per_spread",
                    getattr(spread, "net_unrealized_pl", 0.0) or 0.0)
        )
        debit_to_close = max(
            0.0, original_credit_per_spread - unrealized_per_spread
        )

        # DTE remaining
        from datetime import date as _date
        try:
            exp = spread.expiration  # "YYYY-MM-DD"
            exp_date = _date.fromisoformat(exp)
            dte = max(0, (exp_date - _date.today()).days)
        except (ValueError, TypeError):
            dte = 0

        # The threatened-spread's short strike is the one closest to spot.
        short_strikes = list(getattr(spread, "short_strikes", []) or [])
        if not short_strikes:
            logger.warning(
                "[%s] Defensive-roll: no short_strikes recorded on "
                "spread; falling through.", ticker)
            return None
        closest_short = min(
            short_strikes, key=lambda k: abs(cur_price - k)
        )

        # New short leg delta — from the new plan's "sell" legs.
        new_sell_legs = [l for l in new_plan.legs if l.action == "sell"]
        if not new_sell_legs:
            logger.info(
                "[%s] Defensive-roll: new plan has no sell legs — "
                "falling through.", ticker)
            return None
        new_short_delta = max(abs(l.delta) for l in new_sell_legs)

        roll_inputs = RollEvalInputs(
            spot=cur_price,
            short_strike=closest_short,
            dte=dte,
            strategy_name=spread.strategy_name,
            debit_to_close=debit_to_close,
            current_roll_count=0,    # MVP: budget enforced per-position-id
                                     # via journal lookup is a follow-up.
                                     # max_defensive_rolls_per_position=1
                                     # still bounds total rolls in steady
                                     # state because a successful roll
                                     # opens a NEW position with no roll
                                     # history.
            new_short_delta=new_short_delta,
            new_strategy_name=new_plan.strategy_name,
            new_projected_credit=float(new_plan.net_credit),
            new_spread_width=float(new_plan.spread_width),
            new_cw_ratio=float(new_plan.credit_to_width_ratio),
            roll_trigger_min_pct=self.preset.roll_trigger_min_pct,
            roll_trigger_max_pct=self.preset.roll_trigger_max_pct,
            min_dte_for_roll=self.preset.min_dte_for_roll,
            max_defensive_rolls_per_position=(
                self.preset.max_defensive_rolls_per_position
            ),
            edge_buffer=self.preset.edge_buffer,
        )

        decision = evaluate_defensive_roll(roll_inputs)
        eval_payload = {
            "decision":                decision.value,
            "spot":                    cur_price,
            "short_strike":            closest_short,
            "proximity_pct":           roll_inputs.proximity_pct(),
            "dte":                     dte,
            "debit_to_close":          debit_to_close,
            "new_strategy":            new_plan.strategy_name,
            "new_credit":              float(new_plan.net_credit),
            "new_cw_ratio":            float(new_plan.credit_to_width_ratio),
            "new_short_delta":         new_short_delta,
            "preset_trigger_band":     [
                self.preset.roll_trigger_min_pct,
                self.preset.roll_trigger_max_pct,
            ],
            "preset_min_dte":          self.preset.min_dte_for_roll,
        }

        if decision != RollDecision.ROLL:
            # Predicate failed — journal the decision and fall through
            # to the normal close.
            self.journal_kb.log_signal(
                ticker=ticker, action="defensive_roll_evaluated",
                price=cur_price, raw_signal=eval_payload,
            )
            logger.info(
                "[%s] Defensive-roll declined (%s) — falling through "
                "to normal close at STRIKE_PROXIMITY.",
                ticker, decision.value,
            )
            return None

        # ── All six predicates passed — run the roll ────────────────
        # Build a RiskVerdict for the new plan so the executor's
        # standard live-or-dry-run submission path handles broker calls.
        try:
            verdict: RiskVerdict = self.risk_manager.evaluate(
                new_plan, account_balance, "margin", True,
                self.config.trading.force_market_open,
            )
        except Exception as exc:
            logger.warning(
                "[%s] Defensive-roll: risk check crashed (%s) — "
                "falling through to normal close.", ticker, exc)
            self.journal_kb.log_signal(
                ticker=ticker, action="defensive_roll_evaluated",
                price=cur_price,
                raw_signal={**eval_payload,
                            "post_eval_error": f"risk_check: {exc}"},
            )
            # Skill 34: risk-manager crash is operator-actionable
            self._exception_monitor.record(
                source="agent._maybe_defensive_roll/risk_check",
                exc=exc, ticker=ticker,
            )
            return None

        if not verdict.approved:
            logger.info(
                "[%s] Defensive-roll: new plan REJECTED at risk gate (%s) "
                "— falling through to normal close.",
                ticker, verdict.summary,
            )
            self.journal_kb.log_signal(
                ticker=ticker, action="defensive_roll_evaluated",
                price=cur_price,
                raw_signal={**eval_payload,
                            "post_eval_risk_rejection": verdict.summary},
            )
            return None

        logger.info(
            "[%s] Defensive-roll ROLL — closing threatened spread + "
            "opening %s @ short Δ-%.2f for $%.2f credit (was $%.2f, "
            "C/W %.3f)",
            ticker, new_plan.strategy_name, new_short_delta,
            new_plan.net_credit, original_credit_per_spread,
            new_plan.credit_to_width_ratio,
        )

        roll_result = self.executor.roll_position_defensive(spread, verdict)

        # Journal the outcome under one canonical action so the
        # dashboard / traceability can attribute it.
        action_map = {
            "roll_completed":     "defensive_roll_completed",
            "roll_dry_run":       "defensive_roll_dry_run",
            "roll_close_failed":  "defensive_roll_close_failed",
            "roll_open_failed":   "defensive_roll_open_failed",
        }
        outcome_status = roll_result.get("status", "roll_open_failed")
        journal_action = action_map.get(outcome_status, "defensive_roll_open_failed")

        self.journal_kb.log_signal(
            ticker=ticker, action=journal_action,
            price=cur_price,
            raw_signal={
                **eval_payload,
                "roll_status":     outcome_status,
                "close_all_ok":    bool(
                    (roll_result.get("close_result") or {}).get("all_closed")
                ),
                "open_status":     (
                    (roll_result.get("open_result") or {}).get("status")
                    if roll_result.get("open_result") else None
                ),
                "from_short_strikes": short_strikes,
                "from_expiration":    spread.expiration,
                "to_short_delta":     new_short_delta,
                "to_expiration":      getattr(new_plan, "expiration", ""),
            },
            exec_status=outcome_status,
            notes=(
                f"Defensive roll {outcome_status}; "
                f"close_ok={(roll_result.get('close_result') or {}).get('all_closed')}"
            ),
        )

        # Operator alert (skill 32) — CRITICAL case: close filled but
        # open failed, leaving us flat. Always-on (no dedup): this is
        # a once-per-position emergency that the operator MUST see.
        if outcome_status == "roll_open_failed":
            open_reason = (
                ((roll_result.get("open_result") or {}).get("reason"))
                or "unspecified — see executor log"
            )
            # Item 6: typed wrapper — no send_fn=... indirection.
            self._close_alerts.notify_roll_open_failed(
                ticker=ticker,
                strategy=spread.strategy_name,
                reason=str(open_reason),
            )

        return {
            "underlying":  ticker,
            "signal":      spread.exit_signal.value,
            "action":      journal_action,
            "roll_status": outcome_status,
            "result":      roll_result,
        }

    def _journal_close_event(self, spread, ctx: Dict,
                             leg_results: List[Dict], fill_status: str,
                             dry_run: bool) -> None:
        """
        Emit a structured close-attempt row to ``signals_live.jsonl``.

        Action mapping (added 2026-05-06)
        ---------------------------------
        Pre-fix every close attempt — complete OR partial-fill zombie —
        was tagged ``action="closed"``.  That made the dashboard's
        "Closed Today" tile lie: a SPY position that hit the partial-
        fill loop 11 times produced 11 ``closed`` rows even though the
        position was still open on the broker side.  Operators saw
        "11 closed today" and panicked.

        Now the action depends on ``fill_status``:

          * ``complete`` / ``dry_run``  → ``action="closed"``
            (the position is gone from the broker; exit attribution is
            valid; "Closed Today" can count it.)
          * ``partial`` / anything else → ``action="close_failed"``
            (the position is still open; one or more legs were rejected
            by Alpaca — typically PDT, uncovered, or insufficient
            buying power; "Close Failures" tile counts these
            separately so the operator can intervene.)

        Why this exists
        ---------------
        Pre-2026-05-06 the agent logged exit signals only to
        ``logs/trading_agent.log`` (rolling Python log).  The
        ``signals_live.jsonl`` journal — which feeds the dashboard's
        Risk Guardrail grid, the Latest Trades panel, and any future
        replay tooling — only had ``submitted`` / ``rejected`` /
        ``skipped_*`` rows.  Closed positions effectively "disappeared"
        from the dashboard's view: they vanished from Open Positions
        when the broker reported them gone, but no journal row
        explained why.  This helper closes the gap so every close has
        an audit-trail entry with the exit signal as justification.

        Schema
        ------
        ::

          action: "closed" | "close_failed"
          notes:
              "closed: <Strategy>, P&L=<±$X>, <exit_reason>"
                                         (fill_status=complete/dry_run)
              "close_failed: <Strategy>, <exit_reason>, partial fill"
                                         (fill_status=partial)
          raw_signal:
              {strategy, exit_signal, exit_reason, exit_immediate,
               net_unrealized_pl, original_credit, max_loss,
               spread_width, expiration, short_strikes,
               regime_at_close, origin,
               leg_close_results: [{symbol, status}, ...],
               fill_status: "complete" | "partial" | "failed" | "dry_run",
               mode: "live" | "dry_run"}
        """
        # Skill 35: delegate to CloseJournalWriter. Behavior identical
        # to the pre-2026-05-22 ~300-line inline implementation; the
        # extraction is mechanical, not semantic. The full row-
        # construction + cooldown + PDT + alert logic lives in
        # trading_agent/close_event_collaborators.py.
        self._close_writer.write(
            spread, ctx,
            leg_results=leg_results,
            fill_status=fill_status,
            dry_run=dry_run,
        )

    # ==================================================================
    # PDT + partial-close cooldown helpers
    # ==================================================================

    # ── Skill 19 §1.2: journal queries delegate to JournalReader ─────────
    # Pre-2026-05-22 both methods opened signals_live.jsonl directly with
    # their own filter logic. Now they're one-line shims to JournalReader
    # so the read path is consolidated and tested in one place.

    def _tickers_opened_today(self) -> Set[str]:
        """Skill 17 §4: underlyings that submitted a new spread today (UTC)."""
        from trading_agent.journal_reader import JournalReader
        jsonl_path = getattr(self.journal_kb, "jsonl_path", None)
        if not jsonl_path:
            return set()
        return JournalReader(jsonl_path).tickers_opened_today_utc()

    def _telegram_alert_already_sent_today(self, ticker: str,
                                            alert_type: str) -> bool:
        """Skill 32 §3.4: dedup gate — has this alert already fired today?"""
        from trading_agent.journal_reader import JournalReader
        jsonl_path = getattr(self.journal_kb, "jsonl_path", None)
        if not jsonl_path:
            # Fail-open: prefer one extra alert over a missed alert.
            return False
        return JournalReader(jsonl_path).telegram_alert_sent_today_utc(
            ticker=ticker, alert_type=alert_type,
        )

    def _send_telegram_alert(self, ticker: str, alert_type: str,
                              send_fn, **payload) -> None:
        """Helper that combines dedup + send + journal write.

        ``send_fn`` is a bound method on ``self.telegram``. Returns
        nothing — failures are logged but never propagate. On
        success, writes a journal row so the same
        ``(ticker, alert_type, UTC date)`` won't re-fire today.

        Ticker propagation (2026-05-21 hotfix). Five of the six
        ``notify_*`` methods take ``ticker`` as a required first
        positional/named arg; the sixth (``notify_eod_summary``)
        uses ``ticker="__eod__"`` as a sentinel and doesn't accept
        it in its signature. We introspect ``send_fn``'s parameters
        and pass ``ticker=ticker`` only when the signature accepts
        it. Pre-hotfix the helper called ``send_fn(**payload)``
        unconditionally — ``notify_position_closed("DIA", ...)``
        failed with ``TypeError: missing 1 required positional
        argument: 'ticker'`` on every real close. Caught by the
        exception handler, silently lost the alert. See pi
        2026-05-21 09:34:19 trace.
        """
        if not self.telegram.is_active:
            return
        if self._telegram_alert_already_sent_today(ticker, alert_type):
            logger.debug(
                "[%s] Telegram %s alert already sent today — skipping",
                ticker, alert_type,
            )
            return
        try:
            import inspect
            try:
                sig_params = inspect.signature(send_fn).parameters
            except (TypeError, ValueError):
                sig_params = {}
            call_kwargs = dict(payload)
            if "ticker" in sig_params:
                call_kwargs["ticker"] = ticker
            ok = send_fn(**call_kwargs)
        except Exception as exc:                                # noqa: BLE001
            # Skill 34: surface to operator instead of dying quietly.
            # This is exactly the except block that swallowed the
            # ticker-drop TypeError for 2 days unnoticed.
            self._exception_monitor.record(
                source=f"agent._send_telegram_alert/{alert_type}",
                exc=exc,
                ticker=ticker,
            )
            return
        if not ok:
            # Notifier already logged the failure detail — don't journal
            # a fake-success row that would block legitimate retries.
            return
        try:
            # EOD-specific dedup-date fix (skill 32 §3.8, 2026-05-23):
            # the EOD alert_type embeds the ET trading session date
            # ("eod_summary:YYYY-MM-DD"). Use that embedded date for
            # alert_date so the dedup gate matches across the UTC
            # midnight boundary. Without this, an EOD that fires at
            # 4 PM ET (writes alert_date=UTC-today) and a re-fire at
            # 8 PM ET (looks up alert_date=UTC-today, which is now
            # NEXT day's UTC date) miss each other → double-send.
            # All other alert types stay UTC-keyed.
            if alert_type.startswith("eod_summary:"):
                dedup_date = alert_type.split(":", 1)[1]
            else:
                dedup_date = datetime.now(timezone.utc).date().isoformat()
            self.journal_kb.log_signal(
                ticker=ticker,
                action="telegram_alert_sent",
                price=self._cached_price(ticker),
                raw_signal={
                    "alert_type": alert_type,
                    "alert_date": dedup_date,
                    **{k: v for k, v in payload.items()
                       if isinstance(v, (str, int, float, bool))},
                },
                notes=f"telegram_alert_sent: {alert_type}",
            )
        except Exception as exc:                                # noqa: BLE001, skill-34-exempt — alert sent OK; dedup-row write loss is a non-event
            # Journal write failure here means dedup will be lossy for
            # this ticker today — but the alert DID go out, so the
            # operator isn't blind. Log + continue.
            logger.warning(
                "[%s] Telegram alert sent but journal-dedup write failed: %s",
                ticker, exc,
            )

    def _build_eod_summary(self) -> Dict:
        """Aggregate today's journal rows into the EOD recap payload.

        Skill 19 §1.2 + skill 32 §3.8. Pre-2026-05-21 this method
        opened the journal directly and applied its own filters,
        which drifted from sibling readers (dashboard tile,
        _render_closed_today) and produced the -$2,976 phantom
        recap bug. Now delegates to ``JournalReader`` so all
        three consumers see the same view of "today's activity".
        Filter changes happen once, in the reader.

        Returns the existing dict shape so ``_maybe_send_eod_summary``
        and the notify_eod_summary kwargs don't need to change.
        Never raises — partial data is better than no alert.
        """
        result: Dict = {
            "opens_today": [],
            "closes_today": [],
            "realized_pl_today": 0.0,
            "cycles_today": 0,
            "errors_today": 0,
            "last_balance": 0.0,
            "starting_balance": None,
            "stuck_tickers": [],
        }
        try:
            jsonl_path = getattr(self.journal_kb, "jsonl_path", None)
            if not jsonl_path:
                return result
            reader = JournalReader(jsonl_path)
            # closes_today returns ClosedTrade dataclasses; convert
            # to the dict shape notify_eod_summary expects.
            for c in reader.closes_today():
                result["closes_today"].append({
                    "ticker": c.ticker,
                    "strategy": c.strategy,
                    "exit_signal": c.exit_signal,
                    "realized_pl": c.realized_pl,
                })
                result["realized_pl_today"] += c.realized_pl
            for o in reader.opens_today():
                result["opens_today"].append({
                    "ticker": o.ticker,
                    "strategy": o.strategy,
                    "credit": o.credit,
                })
            result["cycles_today"] = reader.cycle_minute_count_today()
            result["errors_today"] = reader.error_count_today()
            start_bal, last_bal = reader.account_balance_today_endpoints()
            result["starting_balance"] = start_bal
            result["last_balance"] = last_bal or 0.0
            result["stuck_tickers"] = [
                {"ticker": s.ticker, "reason": s.reason}
                for s in reader.stuck_positions()
            ]
            # Skill 34 — silenced exceptions recap. Lets the operator
            # see at end-of-day what failed quietly during the session.
            result["silenced_exceptions"] = [
                {
                    "source": s.source,
                    "exc_class": s.exc_class,
                    "count": s.count,
                    "last_message": s.last_message,
                    "ticker": s.ticker,
                }
                for s in reader.silenced_exceptions_today()
            ]
            # Skill 32 §3.8.1 (2026-05-28) — reject-reason breakdown.
            # On a no-trade day, the operator sees WHY every candidate
            # got rejected (RSI gate, EV gate, high-IV block, etc.)
            # instead of silence. List of (reason_text, count) tuples.
            result["reject_reasons"] = reader.reject_reasons_today(top_n=10)
        except Exception as exc:                                # noqa: BLE001
            # Skill 34: a journal-read failure here means the EOD
            # recap silently degrades to "no closes today" — the
            # exact failure mode that hides the -$2,976 phantom-recap
            # bug. Page operator so they spot-check.
            self._exception_monitor.record(
                source="agent._build_eod_summary",
                exc=exc,
            )
        return result

    def _maybe_run_portfolio_review(self) -> None:
        """Skill 42 — invoke the portfolio alert scheduler in-cycle.

        Called from ``_run_cycle_impl`` after the VIX regime check.
        The ~95 s cycle hits the [:30, :34] minute window about three
        times an hour — the cheap gate; the body-hash dedup below sends
        at most one message. Everything
        else — market-hours weekday/time-of-day check, env opt-out,
        body-hash dedup against the journal — lives inside
        ``portfolio_alert_scheduler.run_scheduler`` so the in-cycle
        path produces identical behavior to the standalone CLI
        (``python -m trading_agent.portfolio_alert_scheduler``).

        Failures are caught + journalled via ExceptionMonitor so a
        flaky chain fetch or a Telegram outage never blanks the
        credit-spread cycle.
        """
        # Minute-of-hour gate: fire on cycles where wall clock is
        # 30..34 (about three ~95 s cycles an hour; dedup sends once).
        try:
            from datetime import datetime as _dt
            from datetime import timezone as _tz
            now_utc = _dt.now(_tz.utc)
        except Exception:                                        # noqa: BLE001, skill-34-exempt — datetime constructors rarely fail
            return
        if not (30 <= now_utc.minute < 35):
            return

        try:
            from trading_agent.portfolio_alert_scheduler import (
                build_default_deps,
                run_scheduler,
            )
            deps = build_default_deps()
            result = run_scheduler(deps=deps, now=now_utc)
            if result.sent:
                logger.info(
                    "[portfolio-review] sent (recs=%d holdings=%d "
                    "body_hash=%s chars=%d)",
                    result.rec_count, result.holdings_count,
                    result.body_hash, result.body_chars,
                )
            else:
                logger.debug(
                    "[portfolio-review] skipped: %s", result.skipped_reason,
                )
        except Exception as exc:                                 # noqa: BLE001
            self._exception_monitor.record(
                source="agent._maybe_run_portfolio_review",
                exc=exc,
            )

    # Warn this many days before the Schwab refresh token dies. Two days
    # so at least one after-close check lands inside the window whatever
    # the login time of day (skill 16 §4).
    SCHWAB_REAUTH_WARN_DAYS = 2.0

    def _maybe_warn_schwab_reauth(self) -> None:
        """Page once a day when the weekly Schwab browser login is due.

        Reads the token cache only (never calls Schwab). No Schwab
        config or no token file → silent: the install doesn't use Schwab.
        """
        try:
            from trading_agent.schwab_oauth import SchwabOAuth
            days_left = SchwabOAuth.from_env().refresh_days_left()
        except Exception:                                       # noqa: BLE001, skill-34-exempt — Schwab not configured; nothing to warn about
            return
        if days_left is None or days_left > self.SCHWAB_REAUTH_WARN_DAYS:
            return
        self._send_telegram_alert(
            "__schwab__", "schwab_reauth_due",
            self.telegram.notify_schwab_reauth_due,
            days_left=round(days_left, 2),
        )

    def _alert_orphan_legs(self, spreads) -> None:
        """Skill 28 §4: one Telegram alert per ticker per day when a
        plan-matched spread has legs missing at the broker."""
        for sp in spreads:
            if getattr(sp, "legs_missing", 0) > 0:
                self._send_telegram_alert(
                    sp.underlying, "orphan_legs", self.telegram.notify_orphan_legs,
                    strategy=sp.strategy_name, missing=sp.legs_missing,
                    legs=", ".join(sorted(l.symbol for l in sp.legs)))

    def _maybe_send_eod_summary(self) -> None:
        """Fire the end-of-day Telegram recap once per trading day.

        Skill 32 §3.8 — called from the after-hours shutdown path. Only
        sends:
          * when the Telegram alerter is configured (env-gated, same as
            every other notify_*)
          * on an NYSE trading day, AFTER that day's close in ET (16:00,
            13:00 on a half day) — ``_eod_session_due`` (2026-11-28: the
            supervisor's 12-hour wake-ups on weekends and holidays sent
            "End-of-Day Summary — Saturday" recaps)
          * when no eod_summary alert has been journalled for THIS
            ET trading date (dedup helper compares UTC dates, but
            we want ET trading-session uniqueness — see hotfix note)
          * when today's journal contains at least one open or close
            (no trades → no summary worth sending)

        EOD-specific dedup (2026-05-21 hotfix). Wednesday's recap
        fires at 23:41 ET Wed = 03:41 UTC Thu — the journal row
        records ``alert_date=2026-05-21`` (UTC). Without further
        handling, Thursday's intended recap at 16:43 ET Thu =
        20:43 UTC also computes ``today_iso=2026-05-21`` (UTC)
        → false dedup match → Thursday's recap silently
        suppressed. Fix: embed the ET trading session date into
        the ``alert_type`` string so Wed and Thu use distinct
        dedup keys regardless of UTC alignment.
        """
        if not self.telegram.is_active:
            return
        try:
            now_et = datetime.now(EASTERN)
        except Exception:                                       # noqa: BLE001, skill-34-exempt — timezone unavailable on weird systems; EOD skip is safe
            return
        if not _eod_session_due(now_et):
            return
        # ET trading session date embedded in the alert_type so the
        # dedup helper (which already matches by alert_type) treats
        # each trading day as a unique key. Wed's row is
        # alert_type="eod_summary:2026-05-20"; Thu's intended row
        # is "eod_summary:2026-05-21" — no collision possible.
        trading_session_date = now_et.date().isoformat()
        eod_alert_type = f"eod_summary:{trading_session_date}"
        if self._telegram_alert_already_sent_today(
            ticker="__eod__", alert_type=eod_alert_type,
        ):
            return

        summary = self._build_eod_summary()
        # Send EOD recap UNCONDITIONALLY when the agent ran today
        # (cycles_today > 0). Pre-2026-05-28 a "no opens AND no
        # closes" day was treated as "nothing to recap" and silently
        # skipped — but operators reported the silence reads identical
        # to "the system is broken." On a zero-trade day the operator
        # still needs to know: did the agent run? what blocked every
        # candidate? was it RSI gate, EV gate, IV block, or something
        # else?
        #
        # The notify_eod_summary builder includes a "Top reject
        # reasons" section when opens+closes are empty so the operator
        # gets attribution even on a quiet day.
        if summary.get("cycles_today", 0) == 0:
            # Agent didn't run today at all — no telemetry to report.
            # This is the genuine "nothing happened" case (weekend,
            # outage, etc). Skip the message.
            return

        # Skill 40 — surface current VIX + zone in the EOD recap. Best-
        # effort; None if VIX unavailable. Renders as "VIX 14.32 (Low)".
        vix_snapshot = None
        try:
            cur = self._vix_monitor.current()
            if cur is not None:
                vix_level, zone = cur
                vix_snapshot = (float(vix_level), zone.name)
        except Exception:  # noqa: skill-34-exempt — EOD recap is best-effort at shutdown; agent already exiting
            pass

        # Item 6: typed wrapper — no send_fn=... indirection.
        self._close_alerts.notify_eod_summary(
            alert_type=eod_alert_type,
            date_label=now_et.strftime("%A %Y-%m-%d"),
            account_balance=float(summary["last_balance"] or 0.0),
            starting_balance=summary["starting_balance"],
            opens_today=summary["opens_today"],
            closes_today=summary["closes_today"],
            realized_pl_today=summary["realized_pl_today"],
            unrealized_pl_today=0.0,
            cycles_today=summary["cycles_today"],
            errors_today=summary["errors_today"],
            stuck_tickers=summary["stuck_tickers"],
            silenced_exceptions=summary.get("silenced_exceptions") or [],
            reject_reasons=summary.get("reject_reasons") or [],
            vix_snapshot=vix_snapshot,
        )

    # ── Skill 35: shims delegating to extracted collaborators ────────────
    # Body removed in 2026-05-22 refactor; behavior preserved via the
    # PartialFillCooldown / PdtBlockDetector instances constructed in
    # __init__. Public method names retained so call sites in this file +
    # streamlit/components.py don't have to change.

    def _pdt_blocked_today_tickers(self) -> Set[str]:
        return self._pdt_detector.blocked_tickers_today()

    def _close_failed_streak_within_window(
        self, ticker: str, window_min: int = CLOSE_COOLDOWN_MINUTES,
    ) -> Tuple[int, Optional[datetime]]:
        # window_min kwarg is preserved for API compatibility but the
        # cooldown is constructed with CLOSE_COOLDOWN_MINUTES so callers
        # that pass a different window should also be migrated.
        return self._cooldown.streak_within_window(ticker)

    def _close_cooldown_minutes_remaining(self, ticker: str) -> int:
        return self._cooldown.minutes_remaining(ticker)

    def _record_partial_close(self, ticker: str) -> None:
        self._cooldown.log_partial_close(ticker)

    def _clear_close_cooldown(self, ticker: str) -> None:
        self._cooldown.log_close_success(ticker)

    def _load_trade_plans(self) -> List[Dict]:
        """Load trade plans from the plan directory (``load_trade_plans``)."""
        return load_trade_plans(self.config.logging.trade_plan_dir)

    # ==================================================================
    # Stage 2: New trade entry
    # ==================================================================

    @staticmethod
    def _stage2_skip(account_balance: float, monitor_results: Dict, reason: str) -> Dict:
        """Result dict for a cycle whose Stage 2 (new entries) is skipped."""
        return {"timestamp": datetime.now(timezone.utc).isoformat(),
                "account_balance": account_balance, "monitor": monitor_results,
                "new_trades": [],
                "order_summary": {"open_orders": {"total": 0}, "recent_fills": {"total": 0},
                                  "skipped_reason": reason}}

    def _stage2_gates(self, tickers, account_balance: float, buying_power: float,
                      account_type: str, market_open: bool, monitor_results: Dict,
                      tickers_with_positions: Set[str]) -> Optional[Dict]:
        """Kill switch / drawdown governor (skill 62), then the same-day
        momentum stage (skill 72 — it runs outside the market-state gate:
        nothing is held overnight), then the market risk state (skill 58).
        Returns the Stage 2 skip result, else None; same-day results are
        left in ``self._same_day_results`` for the cycle's trade list."""
        self._same_day_results: List[Dict] = []
        halt = self._trading_halt_result(account_balance, monitor_results)
        if halt is not None:
            return halt
        for tk in self.preset.same_day_ticker_list():
            # One ticker's failure must not skip the others (skill 72 §4 "More tickers").
            try:
                res = self._stage_same_day(account_balance, buying_power, account_type,
                                           market_open, monitor_results, tickers_with_positions,
                                           ticker=tk)
            except Exception as exc:
                logger.exception("[%s] Same-day momentum stage failed: %s", tk, exc)
                self._exception_monitor.record(source="agent._stage_same_day", exc=exc,
                                               message=f"same-day stage {tk} {type(exc).__name__}: {exc}")
                res = None
            finally:
                self._set_trade_risk_pct(self._cycle_risk_pct)
            if res:
                self._same_day_results.append(res)
        skip = self._market_state_skip(tickers, account_balance, monitor_results)
        if skip is not None and self._same_day_results:
            skip["new_trades"] = list(self._same_day_results)
        return skip

    def _stage_same_day(self, balance: float, buying_power: float, account_type: str,
                        market_open: bool, monitor_results: Dict,
                        tickers_with_positions: Set[str],
                        ticker: Optional[str] = None) -> Optional[Dict]:
        """Same-day momentum debit (skill 72) on ``ticker`` (default: the
        first of ``same_day_ticker_list()``): at most one attempt per entry
        slot, only while the prior VIX close ≥ ``same_day_min_vix``; buys the
        0DTE vertical in the direction of the move since 09:35 ET."""
        pre = self.preset
        if str(getattr(pre, "same_day_mode", "off")) != "live":
            return None
        from trading_agent import same_day_momentum as sdm
        now = self._now_et()
        tk = str(ticker or pre.same_day_ticker_list()[0])
        today = now.date().isoformat()
        state_fp = sdm.state_path(tk)
        st = sdm.load_state(now.date(), state_fp)
        if sdm.past_close(now, pre.same_day_close_et) or now.time() < sdm.REF_TIME_ET:
            return None
        calls = self.data_provider.fetch_option_chain(tk, today, "call") or []
        puts = self.data_provider.fetch_option_chain(tk, today, "put") or []
        spot = sdm.implied_spot(calls, puts)
        if spot is None:
            logger.info("[%s] same-day: no 0DTE chain for %s — skipping", tk, today)
            return None
        st.spots.append([now.strftime("%H:%M:%S"), round(spot, 2)])
        if st.open_ref is None:
            st.open_ref = round(spot, 2)
            logger.info("[%s] same-day: reference price %.2f recorded", tk, spot)
        sdm.save_state(st, state_fp)
        slot = sdm.due_slot(now, pre.same_day_entry_times_et, pre.same_day_entry_window_min,
                            st.slots_used)
        if slot is None:
            return None
        st.slots_used.append(slot)                 # one attempt per slot, whatever the outcome
        sdm.save_state(st, state_fp)
        vix = sdm.prior_vix_close(now.date())
        side = sdm.direction(spot, st.open_ref)
        reason = self._same_day_skip_reason(tk, vix, side, monitor_results, balance,
                                            tickers_with_positions)
        confirm_min = int(getattr(pre, "same_day_confirm_min", 0) or 0)
        past = sdm.price_minutes_ago(st.spots, now, confirm_min or 30, fallback=st.open_ref)
        min_move = float(getattr(pre, "same_day_confirm_min_move_pct", 0.0) or 0.0)
        recent_ok = sdm.confirmed(side, spot, past, min_move)
        move = sdm.recent_move(side, spot, past)
        if not reason and confirm_min > 0 and not recent_ok:
            if move is not None and move > 0:
                reason = (f"last {confirm_min} min {move:+.3%} with the {side} move since "
                          f"09:35, below the {min_move:.2%} minimum")
            else:
                reason = (f"last {confirm_min} min {sdm.direction(spot, past) or 'flat'} "
                          f"against the {side} move since 09:35")
        ctx = {"playbook": sdm.PLAYBOOK, "slot": slot, "prior_vix": vix,
               "open_ref": st.open_ref, "spot": round(spot, 2), "side": side,
               "confirm_min": confirm_min, "price_confirm_ago": past, "confirmed": recent_ok,
               "recent_move_pct": None if move is None else round(move, 6),
               "confirm_min_move_pct": min_move,
               **sdm.day_extreme(side, st.spots, now)}
        bars = None
        try:
            fetch = getattr(self.data_provider, "fetch_intraday_bars", None)
            bars = fetch(tk, "5m", lookback_days=1) if fetch else None
        except Exception as exc:  # noqa: BLE001, skill-34-exempt — record-only field; the slot trades without it
            logger.warning("[%s] same-day: intraday bars for VWAP unavailable: %s", tk, exc)
        ctx.update(sdm.average_levels(side, spot, st.spots, bars, now.date()))
        try:
            from trading_agent import gamma_exposure
            ctx.update(sdm.gamma_wall(gamma_exposure.latest_rows(), tk, side, spot, now.date()))
        except Exception as exc:  # noqa: BLE001, skill-34-exempt — record-only field; the slot trades without it
            logger.warning("[%s] same-day: gamma wall unavailable: %s", tk, exc)
        if reason:
            logger.info("[%s] same-day %s slot skipped: %s", tk, slot, reason)
            self.journal_kb.log_signal(ticker=tk, action="skipped_same_day", price=spot,
                                       raw_signal={**ctx, "reason": reason})
            return {"ticker": tk, "status": "skipped", "reason": f"same-day: {reason}"}
        plan = sdm.build_plan(ticker=tk, expiration=today, side=side, spot=spot,
                              contracts=calls if side == "call" else puts,
                              width=float(pre.same_day_width_for(spot)), regime="same_day",
                              max_leg_cents=float(pre.max_leg_spread_cents),
                              max_leg_pct=float(pre.max_leg_spread_pct_mid),
                              slippage=float(pre.same_day_debit_slippage),
                              slippage_pct=float(pre.same_day_debit_slippage_pct),
                              min_debit_pct=float(pre.same_day_min_debit_pct))
        self._set_trade_risk_pct(sdm.trade_risk_pct(plan, balance, pre.same_day_max_risk_pct,
                                                    pre.same_day_max_contracts))
        verdict = self.risk_manager.evaluate(
            plan, balance, account_type, market_open, self.config.trading.force_market_open,
            underlying_bid_ask=self.data_provider.get_underlying_bid_ask(tk),
            account_buying_power=buying_power)
        logger.info("[%s] same-day %s slot: %s (VIX prior %.1f, %.2f vs ref %.2f)",
                    tk, slot, plan.reasoning if plan.valid else plan.rejection_reason,
                    vix if vix is not None else float("nan"), spot, st.open_ref)
        exec_result = self.executor.execute(verdict)
        self.journal_kb.log_signal(
            ticker=tk, action=str(exec_result.get("status", "unknown")), price=spot,
            exec_status=str(exec_result.get("status", "")),
            raw_signal={**ctx, **plan.to_dict(), "risk_verdict": verdict.summary,
                        "checks_failed": list(verdict.checks_failed), "execution": exec_result,
                        "run_id": exec_result.get("run_id", ""),
                        "order_id": exec_result.get("order_id", ""),
                        "contracts": exec_result.get("qty") or 1})
        if exec_result.get("status") in ("submitted", "dry_run"):
            # Not counted toward the hourly entry limit: the same-day
            # playbook has its own slots (2026-11-28).
            tickers_with_positions.add(tk)
            self._same_day_alert(plan, slot, sdm.wall_text(side, ctx))
        return {"ticker": tk, "strategy": plan.strategy_name, "plan_valid": plan.valid,
                "risk_approved": verdict.approved, "max_loss": plan.max_loss,
                "expiration": plan.expiration, "execution": exec_result, "playbook": sdm.PLAYBOOK}

    def _same_day_alert(self, plan, slot: str, wall: str = "") -> None:
        """Telegram "position opened" for a same-day entry. The slot goes in
        the expiration text: the alert dedups on ticker + expiration per
        day, and up to four same-day SPY entries share one expiry. ``wall``
        (``sdm.wall_text``) is appended to the exit line."""
        from trading_agent import same_day_momentum as sdm
        try:
            pre = self.preset
            cut = sdm.effective_close(date.fromisoformat(str(plan.expiration)), pre.same_day_close_et)
            self._close_alerts.notify_position_opened(
                ticker=plan.ticker, strategy=plan.strategy_name, regime="same-day momentum",
                net_credit=float(plan.net_credit or 0.0), max_loss=float(plan.max_loss or 0.0),
                spread_width=float(plan.spread_width or 0.0),
                expiration=f"{plan.expiration} ({slot} slot)",
                short_strikes=leg_strikes(plan.legs, "sell"),
                long_strikes=leg_strikes(plan.legs, "buy"),
                exits=(f"target +{pre.same_day_target_pct:.0%} / stop −{pre.same_day_stop_pct:.0%}"
                       f" · closes by {cut.strftime('%H:%M') if cut else pre.same_day_close_et} ET"
                       + (f" · {wall}" if wall else "")),
                thesis=plan.reasoning)
        except Exception as exc:  # noqa: skill-34-exempt — alert is best-effort; the order and journal row exist
            logger.warning("[%s] same-day open alert not sent: %s", plan.ticker, exc)

    def _same_day_skip_reason(self, tk: str, vix: Optional[float], side: Optional[str],
                              monitor_results: Dict, balance: float,
                              tickers_with_positions: Set[str]) -> str:
        """Why this slot does not trade, or "" when it may."""
        pre = self.preset
        floor = float(pre.same_day_min_vix)
        if floor > 0 and vix is None:
            return "prior VIX close unavailable"
        if floor > 0 and vix < floor:
            return f"prior VIX close {vix:.1f} < {floor:g}"
        if side is None:
            return "no move since the 09:35 reference"
        if tk in tickers_with_positions or _holds_ticker(monitor_results, tk):
            return "existing position or pending order"
        cap = int(getattr(pre, "same_day_max_open", 1) or 1)
        n_open = _same_day_open(monitor_results) + sum(
            1 for r in getattr(self, "_same_day_results", None) or [] if self._entered(r))
        if n_open >= cap:
            return f"same-day cap: {n_open} open (max {cap})"
        used, budget = self._total_risk_state(monitor_results, balance)
        if budget - used < balance * float(pre.same_day_max_risk_pct):
            return f"total risk cap (${used:.0f} of ${budget:.0f} used)"
        return ""

    def _market_state_skip(self, tickers, account_balance: float,
                           monitor_results: Dict) -> Optional[Dict]:
        """Classify the market (skill 58); CAPITULATION (size × 0) skips
        Stage 2. Returns the skip result, else None."""
        self._update_market_state(tickers, account_balance)
        ms_state = self._market_state
        if ms_state is None or ms_state.gate.size_multiplier > 0:
            return None
        logger.warning("STAGE 2 SKIPPED — market state %s (%s). No new entries.",
                       ms_state.state, "; ".join(ms_state.reasons))
        return self._stage2_skip(account_balance, monitor_results,
                                 f"market_state_{ms_state.state}")

    def _trading_halt_result(self, account_balance: float, monitor_results: Dict) -> Optional[Dict]:
        """Kill switch + drawdown governor (backlog §9, trading_halt.py).
        Returns the Stage 2 skip result while new entries are paused, else
        None. Exits already ran in Stage 1 and are never paused here."""
        from trading_agent import trading_halt as th
        try:
            state = th.load()
            state, tripped = th.govern(
                state, account_balance, datetime.now(timezone.utc),
                float(getattr(self.preset, "halt_daily_loss_pct", 0.0) or 0.0),
                float(getattr(self.preset, "halt_weekly_loss_pct", 0.0) or 0.0))
            th.save(state)
        except Exception as exc:  # noqa: skill-34-exempt — a broken halt file must not stop exits; entries continue
            logger.warning("Trading-halt check failed: %s", exc)
            return None
        if tripped:
            logger.critical("DRAWDOWN GOVERNOR — new entries paused: %s", tripped)
            self.journal_kb.log_signal(ticker="__halt__", action="trading_halt_set",
                                       price=0.0, raw_signal=dataclasses.asdict(state))
            try:
                self.telegram.notify_trading_halt(f"Drawdown governor: {tripped}")
            except Exception as exc:  # noqa: skill-34-exempt — alert is best-effort; the pause is already saved
                logger.warning("Halt alert not sent: %s", exc)
        if not state.paused:
            return None
        logger.warning("STAGE 2 SKIPPED — new entries paused (%s, by %s). Exits continue.",
                       state.reason, state.set_by)
        return self._stage2_skip(account_balance, monitor_results, "trading_halt")

    def _update_market_state(self, tickers, account_balance: float = 0.0) -> None:
        """Skill 58: classify the market once per cycle, scale max_risk_pct
        on the RiskManager and the executor, and persist the snapshot read
        by the MCP ``get_market_state`` tool and ``wheel_screen``. The
        previous state is read back from the snapshot (the process restarts
        every cycle), which is what lets RECOVERY follow DEFENSIVE."""
        if not getattr(self.preset, "market_state_enabled", False):
            self._market_state = None
            self._apply_risk_multiplier(1.0)
            return
        prior = market_state.read_state()
        prior_state = prior.get("state") if prior else None
        try:
            universe = list(market_state.breadth_universe(tickers))
            spots, today = self._market_state_spots(universe)
            inputs = market_state.compute_inputs(
                lambda t: self.data_provider.fetch_historical_prices(t, period_days=200),
                universe,
                market_state.yfinance_level,
                market_state.yfinance_adjusted_history,
                live_spots=spots, today=today,
            )
            result = market_state.classify_market_state(inputs, prior_state)
        except Exception as exc:
            logger.warning("Market state unavailable (%s) — failing safe to CAUTION", exc)
            self._exception_monitor.record(
                source="agent._update_market_state", exc=exc,
                message="market state classification failed — CAUTION fallback")
            result = market_state.classify_market_state(
                market_state.MarketInputs(), prior_state)
        self._market_state = result
        self._apply_risk_multiplier(result.gate.size_multiplier)
        logger.info("MARKET STATE: %s (size ×%.1f) — %s", result.state,
                    result.gate.size_multiplier, "; ".join(result.reasons))
        try:
            market_state.write_state(result, extra={"account_balance": account_balance})
        except OSError as exc:
            logger.warning("Market state snapshot write failed: %s", exc)
        if result.state != prior_state:
            try:
                self.journal_kb.log_signal(
                    ticker="__market__", action="market_state",
                    price=result.inputs.spy_price or 0.0,
                    raw_signal={**result.to_dict(), "prior_state": prior_state},
                )
            except Exception as exc:  # noqa: skill-34-exempt — state-change journal row is best-effort; snapshot already written
                logger.warning("Market state journal row failed: %s", exc)

    def _market_state_spots(self, universe):
        """(ticker → live price, today ET) during the session when
        ``preset.market_state_live_prices`` is on, so the state reads today's
        prices; ({}, None) when off, outside the session or when the quote
        call fails — the state then uses the daily closes (prior session)."""
        from trading_agent.market_hours import is_within_market_hours
        if not getattr(self.preset, "market_state_live_prices", False) or not is_within_market_hours():
            return {}, None
        syms = list(dict.fromkeys(["SPY", *universe]))
        try:
            batch = getattr(self.data_provider, "fetch_batch_snapshots", None)
            spots = (batch(syms) if batch else
                     {t: self.data_provider.get_current_price(t) for t in syms})
        except Exception as exc:  # noqa: skill-34-exempt — daily closes still classify; logged
            logger.warning("Market state: live prices unavailable (%s) — using daily closes", exc)
            return {}, None
        return {t: float(p) for t, p in (spots or {}).items() if p}, self._now_et().date()

    def _apply_risk_multiplier(self, mult: float) -> None:
        self._cycle_risk_pct = self._base_max_risk_pct * mult
        self._set_trade_risk_pct(self._cycle_risk_pct)

    def _shadow_pop_fields(self, plan, analysis) -> Dict:
        """Backlog §3 / §6.8 shadow log: delta POP vs realized-vol POP for
        the journaled plan. No trading effect. ``shadow_pop_available`` is
        set only when the realized-vol inputs were read successfully."""
        if not getattr(plan, "legs", None):
            return {}
        from datetime import date as _date
        from trading_agent.shadow_pop import realized_vol, shadow_pop
        out: Dict = {"shadow_pop_available": False}
        sigma = None
        try:
            df = self.data_provider.fetch_historical_prices(plan.ticker, period_days=200)
            sigma = realized_vol([float(x) for x in df["Close"].dropna().tolist()])
            out["shadow_pop_available"] = sigma is not None
        except Exception as exc:  # noqa: skill-34-exempt — shadow log only; never affects trading
            logger.debug("[%s] shadow POP history unavailable: %s", plan.ticker, exc)
        try:
            dte = max(1, (_date.fromisoformat(plan.expiration) - _date.today()).days)
        except (TypeError, ValueError):
            dte = 1
        out.update(shadow_pop(plan, float(analysis.current_price or 0.0), sigma, dte))
        out["rv_20d"] = round(sigma, 4) if sigma is not None else None
        return out

    # ── Macro events + implied vs realized (skill 68, 2026-10-27) ───────

    def _realized_vol_20d(self, ticker: str) -> Optional[float]:
        """20-day realized vol from the daily history (cached per cycle)."""
        cache = self.__dict__.setdefault("_rv20_cache", {})
        if ticker not in cache:
            from trading_agent.shadow_pop import realized_vol
            try:
                df = self.data_provider.fetch_historical_prices(ticker, period_days=200)
                cache[ticker] = realized_vol([float(x) for x in df["Close"].dropna().tolist()])
            except Exception as exc:  # noqa: skill-34-exempt — missing input never blocks (vrp_available=False)
                logger.debug("[%s] realized vol unavailable: %s", ticker, exc)
                cache[ticker] = None
        return cache[ticker]

    @staticmethod
    def _now_et() -> datetime:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)

    @staticmethod
    def _plan_expiry(plan) -> Optional[date]:
        """Latest leg expiry (a calendar's far leg) or the plan's own."""
        from trading_agent.strategy import StrategyPlanner
        days = [StrategyPlanner._leg_expiry(l.symbol) for l in (getattr(plan, "legs", None) or [])]
        days = [d for d in days if d is not None]
        if days:
            return max(days)
        try:
            return date.fromisoformat(str(plan.expiration))
        except (TypeError, ValueError):
            return None

    def _macro_vol_block(self, ticker: str, plan) -> Optional[str]:
        """Skill 68 gates for short-premium plans: a pending macro release
        inside a short trade, or implied vol too cheap vs realized."""
        from trading_agent import macro_vol_gates as mvg
        if not mvg.is_short_premium(plan.strategy_name):
            return None
        now = self._now_et()
        exp = self._plan_expiry(plan)
        if exp is not None and getattr(self.preset, "macro_event_guard_enabled", False):
            reason = mvg.macro_event_failure(
                ticker, plan.strategy_name, exp, now,
                tuple(getattr(self.preset, "macro_event_kinds", ()) or ()),
                int(getattr(self.preset, "macro_event_max_dte", 0)))
            if reason:
                return reason
        min_ratio = float(getattr(self.preset, "vrp_min_ratio", 0.0) or 0.0)
        if min_ratio > 0:
            return mvg.vrp_failure(plan.strategy_name, mvg.latest_atm_iv(ticker, now.date()),
                                   self._realized_vol_20d(ticker), min_ratio)
        return None

    def _macro_vol_fields(self, plan) -> Dict:
        """Journal context: next macro release, releases inside the trade,
        30-day ATM IV and IV / RV20 — for every plan with legs."""
        if not getattr(plan, "legs", None):
            return {}
        from trading_agent import macro_vol_gates as mvg
        try:
            now = self._now_et()
            return mvg.context_fields(
                plan.ticker, self._plan_expiry(plan), now,
                mvg.latest_atm_iv(plan.ticker, now.date()), self._realized_vol_20d(plan.ticker))
        except Exception as exc:  # noqa: skill-34-exempt — journal context only
            logger.debug("[%s] macro/vol context unavailable: %s", plan.ticker, exc)
            return {}

    # ── Entry gates (2026-10-05) ─────────────────────────────────────────

    def _begin_entry_gates(self) -> None:
        """Load the entry-confirmation candidates and count this hour's
        submissions (journal) for the rate limit."""
        from trading_agent.entry_confirmation import EntryConfirmations
        self._entry_confirm = EntryConfirmations(
            int(getattr(self.preset, "entry_confirm_cycles", 1))).begin()
        self._entry_plans = {}
        self._entries_by_scope: Dict[str, int] = {}
        self._recent_stops: List[Tuple[str, str, date]] = []
        jsonl_path = getattr(self.journal_kb, "jsonl_path", None)
        if isinstance(jsonl_path, str) and jsonl_path:
            from trading_agent.journal_reader import JournalReader
            reader = JournalReader(jsonl_path)
            from trading_agent.same_day_momentum import PLAYBOOK as SAME_DAY
            for tk, _ in reader.submissions_since(1.0, exclude_playbooks=(SAME_DAY,)):
                self._count_entry(tk)
            self._recent_stops = self._stops_from(reader)
        trading = getattr(getattr(self, "config", None), "trading", None)
        self._trend_rs = self._relative_strength_map(list(getattr(trading, "tickers", None) or []))
        self._trend_eval = {}
        self._ladder = None
        if str(getattr(self.preset, "debit_ladder_mode", "off")) == "shadow":
            from trading_agent.debit_ladder import LadderShadow
            self._ladder = LadderShadow()

    # ── Trend entry filters (skill 65) ──────────────────────────────────

    def _daily_bars(self, ticker: str) -> Dict[str, List[float]]:
        df = self.data_provider.fetch_historical_prices(ticker, period_days=200)
        return {k.lower(): [float(x) for x in df[k].dropna().tolist()]
                for k in ("Close", "High", "Low")}

    def _relative_strength_map(self, tickers: List[str]) -> Dict[str, Dict]:
        """{ticker: {"score", "percentile"}} — 20/60-day return vs SPY,
        ranked across the watchlist. Empty when the filter is off or SPY
        history is unavailable. SPY itself is not ranked (its score vs
        itself is always 0) and carries ``benchmark: True``."""
        from trading_agent.entry_filters import RS_BENCHMARK, relative_strength, rs_percentiles
        if not tickers or str(getattr(self.preset, "rs_filter_mode", "off")) == "off":
            return {}
        try:
            bench = self._daily_bars(RS_BENCHMARK)["close"]
        except Exception as exc:  # noqa: skill-34-exempt — filter input only; missing data never blocks
            logger.warning("Relative strength unavailable (%s history: %s)", RS_BENCHMARK, exc)
            return {}
        scores: Dict[str, Optional[float]] = {}
        for t in tickers:
            if t == RS_BENCHMARK:
                continue
            try:
                scores[t] = relative_strength(self._daily_bars(t)["close"], bench)
            except Exception as exc:  # noqa: skill-34-exempt — filter input only; missing data never blocks
                logger.debug("[%s] relative strength unavailable: %s", t, exc)
                scores[t] = None
        pct = rs_percentiles(scores)
        out = {t: {"score": scores.get(t), "percentile": pct.get(t)} for t in tickers}
        if RS_BENCHMARK in out:
            out[RS_BENCHMARK]["benchmark"] = True
        return out

    def _market_gate_block(self, plan, analysis) -> Optional[str]:
        """Skill 58 gate, except a vol-band put in CAUTION on a ticker above
        its SMA-200 when ``vol_band_put_in_caution`` is on (2026-11-12)."""
        block = market_state.gate_failure(
            self._market_state, plan.strategy_name,
            [l.option_type for l in plan.legs if l.action == "sell"])
        if (block and getattr(plan, "playbook", "") == "vol_band_put"
                and bool(getattr(self.preset, "vol_band_put_in_caution", False))
                and getattr(self._market_state, "state", None) == "CAUTION"):
            price = float(getattr(analysis, "current_price", 0.0) or 0.0)
            sma200 = float(getattr(analysis, "sma_200", 0.0) or 0.0)
            if price > 0 and sma200 > 0 and price > sma200:
                logger.info("[%s] vol-band put allowed in CAUTION (%.2f > SMA-200 %.2f)",
                            plan.ticker, price, sma200)
                return None
        return block

    def _trend_filter_block(self, ticker: str, plan, analysis) -> Optional[str]:
        """Evaluate the trend filters for a valid, approved plan; journal
        the verdict and return a failed-check text only in live mode."""
        from trading_agent import entry_filters
        bars = None
        if str(getattr(self.preset, "pullback_filter_mode", "off")) != "off":
            try:
                bars = self._daily_bars(ticker)
            except Exception as exc:  # noqa: skill-34-exempt — filter input only; missing data never blocks
                logger.debug("[%s] daily bars unavailable for pullback check: %s", ticker, exc)
        ev = entry_filters.evaluate(
            plan.strategy_name, self.preset,
            price=float(getattr(analysis, "current_price", 0.0) or 0.0),
            rs=self._trend_rs.get(ticker), bars=bars,
            sma200=getattr(analysis, "sma_200", None),
            iv_rank=getattr(analysis, "iv_rank", None))
        if ev is None:
            return None
        self._trend_eval[ticker] = ev.to_journal_dict()
        if getattr(plan, "playbook", "") == "vol_band_put":
            return None      # journaled only — the playbook was tested without these filters
        return ev.block

    # ── Cool-down after a stop (2026-10-16) ─────────────────────────────

    @staticmethod
    def _stops_from(reader) -> List[Tuple[str, str, date]]:
        """(ticker, strategy, ET date) of stop-type closes in the last five
        weeks — long enough for the repeat-stop window (20 sessions)."""
        from zoneinfo import ZoneInfo
        from trading_agent.position_caps import STOP_EXIT_SIGNALS
        out = []
        for c in reader.closes_since(35):
            if c.exit_signal not in STOP_EXIT_SIGNALS or c.playbook == "same_day_momentum":
                continue      # skill 72: a same-day stop says nothing about the multi-day trade
            try:
                ts = datetime.fromisoformat(c.timestamp_utc.replace("Z", "+00:00"))
            except (TypeError, ValueError):
                continue
            out.append((c.ticker, c.strategy, ts.astimezone(ZoneInfo("America/New_York")).date()))
        return out

    def _stop_cooldown_block(self, ticker: str, plan) -> Optional[str]:
        """Reason a new entry is blocked by a recent same-direction stop on
        ``ticker`` (``stop_cooldown_sessions``), else None."""
        from zoneinfo import ZoneInfo
        from trading_agent.position_caps import stop_cooldown_failure
        return stop_cooldown_failure(
            ticker, plan.strategy_name,
            datetime.now(ZoneInfo("America/New_York")).date(),
            getattr(self, "_recent_stops", []) or [],
            int(getattr(self.preset, "stop_cooldown_sessions", 0)),
            repeat_sessions=int(getattr(self.preset, "stop_cooldown_repeat_sessions", 0)),
            repeat_window=int(getattr(self.preset, "stop_cooldown_repeat_window", 20)))

    def _direction_risk_block(self, ticker: str, plan, balance: float) -> Optional[str]:
        """E6: block when the trade's group / book direction has less room
        than one contract's max loss; otherwise size the trade into the
        room (never up). None when allowed."""
        from trading_agent.position_caps import direction_risk_failure
        reason, room = direction_risk_failure(
            ticker, plan.strategy_name, float(plan.max_loss or 0.0), float(balance or 0.0),
            getattr(self, "_direction_exposure", {}) or {},
            float(getattr(self.preset, "max_group_direction_risk_pct", 0.0)),
            float(getattr(self.preset, "max_book_direction_risk_pct", 0.0)))
        if reason is None and room is not None and balance > 0:
            current = float(getattr(self.executor, "max_risk_pct",
                                    getattr(self.risk_manager, "max_risk_pct", 1.0)))
            if room / balance < current:
                logger.info("[%s] direction room $%.0f — trade risk %.2f%% → %.2f%%",
                            ticker, room, 100 * current, 100 * room / balance)
                self._set_trade_risk_pct(room / balance)
        return reason

    def _book_delta_update(self, account_balance: float) -> None:
        """E4: SPY-equivalent net delta of the book from this cycle's leg
        deltas, betas from cached daily history; stored for the shadow
        verdicts and read-only tools. Best-effort."""
        self._book_delta_pct = None
        if str(getattr(self.preset, "net_delta_mode", "off")) == "off":
            return
        try:
            from zoneinfo import ZoneInfo
            from trading_agent import book_delta as bd
            deltas = getattr(self, "_share_deltas", {}) or {}
            spy = self.data_provider.fetch_historical_prices("SPY", period_days=200)
            spy_c = [float(x) for x in spy["Close"]] if spy is not None and len(spy) else []
            spots, betas = {}, {}
            for u in deltas:
                h = self.data_provider.fetch_historical_prices(u, period_days=200)
                c = [float(x) for x in h["Close"]] if h is not None and len(h) else []
                spots[u] = self._cached_price(u) or (c[-1] if c else None)
                betas[u] = bd.beta_from_closes(c, spy_c)
            reading = bd.book_reading(deltas, spots, betas, float(account_balance or 0.0))
            day = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
            bd.record_reading(reading, day)
            self._book_delta_pct = reading["pct_of_equity"]
            logger.info("Book net delta: SPY-equivalent $%.0f (%s of equity)%s",
                        reading["spy_equiv_dollars"],
                        "n/a" if reading["pct_of_equity"] is None else f"{reading['pct_of_equity']:+.1%}",
                        f"; no delta for {reading['unknown']}" if reading["unknown"] else "")
        except Exception as exc:                                  # noqa: BLE001, skill-34-exempt — shadow measurement only
            logger.warning("Book net delta unavailable (%s)", exc)

    def _net_delta_gate(self, ticker: str, plan) -> Optional[str]:
        """E4 net-delta budget. ``live`` (2026-10-27): block a candidate
        that leans the same way as a book already past
        ``max_net_beta_delta_pct``. ``shadow``: journal it (once per ticker
        + strategy a day) and allow. An unknown book reading never blocks."""
        mode = str(getattr(self.preset, "net_delta_mode", "off"))
        if mode not in ("shadow", "live"):
            return None
        try:
            from zoneinfo import ZoneInfo
            from trading_agent import book_delta as bd
            cand = bd.plan_share_delta(plan)
            reason = bd.shadow_verdict(getattr(self, "_book_delta_pct", None), cand,
                                       float(getattr(self.preset, "max_net_beta_delta_pct", 0.0)))
            if reason and mode == "live":
                return reason
            day = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
            if reason and bd.first_shadow_today(f"{ticker}|{plan.strategy_name}", day):
                logger.info("[%s] net-delta shadow: %s", ticker, reason)
                self.journal_kb.log_signal(
                    ticker=ticker, action="net_delta_shadow", price=self._cached_price(ticker),
                    raw_signal={"strategy": plan.strategy_name, "reason": reason,
                                "book_pct": self._book_delta_pct, "candidate_share_delta": cand,
                                "budget_pct": float(getattr(self.preset, "max_net_beta_delta_pct", 0.0))})
        except Exception as exc:                                  # noqa: BLE001, skill-34-exempt — a failed reading never blocks
            logger.warning("[%s] net-delta check failed (%s)", ticker, exc)
        return None

    def _entry_scope_key(self, ticker: str) -> str:
        """Bucket for the hourly entry limit: the ticker's sector, or one
        global bucket (``entry_rate_scope``)."""
        if str(getattr(self.preset, "entry_rate_scope", "global")) == "sector":
            # E6: a correlated-risk group (rates = TLT + XLU …) shares one
            # bucket, so XLU waits an hour after a TLT entry.
            from trading_agent.position_caps import risk_group_for
            group = risk_group_for(ticker)
            return f"group:{group}" if group else sector_for(ticker)
        return "__all__"

    def _count_entry(self, ticker: str) -> None:
        # The same-day stage (skill 72) submits before _begin_entry_gates
        # creates the counter (2026-11-25: AttributeError after a fill).
        if not hasattr(self, "_entries_by_scope"):
            self._entries_by_scope = {}
        key = self._entry_scope_key(ticker)
        self._entries_by_scope[key] = self._entries_by_scope.get(key, 0) + 1

    def _finish_entry_gates(self) -> None:
        """End of Stage 2: advance shadow entry timing and the debit ladder
        shadow, persist candidates."""
        self._advance_entry_timing_shadow()
        self._advance_debit_ladder_shadow()
        try:
            self._entry_confirm.save()
        except OSError as exc:
            logger.warning("Entry-confirmation state not saved: %s", exc)

    def _consume_entry(self, ticker: str, result: Dict) -> None:
        """Clear the ticker's candidate after a submission; in shadow timing
        mode hand the filled plan to the timing tracker."""
        from trading_agent.entry_confirmation import TimingParams
        qty = int(((result or {}).get("execution") or {}).get("qty") or 1)
        self._entry_confirm.consumed(
            ticker, plan=self._entry_plans.pop(ticker, None), qty=qty,
            shadow=str(getattr(self.preset, "entry_timing_mode", "off")) == "shadow",
            params=TimingParams.from_preset(self.preset))

    def _advance_entry_timing_shadow(self) -> None:
        """Shadow timing: re-quote filled entries and journal resolved
        ``entry_timing_shadow`` outcomes. Never affects trading."""
        tracker = getattr(self, "_entry_confirm", None)
        if tracker is None or not (tracker.timing or tracker.resolved):
            return
        from trading_agent.entry_confirmation import TimingParams
        try:
            outcomes = tracker.advance_shadow(self.data_provider.fetch_option_quotes,
                                              TimingParams.from_preset(self.preset))
        except Exception as exc:  # noqa: skill-34-exempt — shadow log only; never affects trading
            logger.warning("Entry-timing shadow skipped: %s", exc)
            return
        for o in outcomes:
            logger.info("[%s] entry timing (shadow): %s — %s", o["ticker"], o["decision"], o["reason"])
            self.journal_kb.log_signal(ticker=o["ticker"], action="entry_timing_shadow",
                                       price=0.0, raw_signal=o)

    # ── Mid-first debit ladder, shadow (backlog C1, skill 59 §3) ───────

    def _debit_ladder_observe(self, ticker: str, plan, exec_result: Dict,
                              scan_results: Optional[Dict]) -> None:
        """Start a shadow tracker for a debit order sent at natural, or for
        the scanner's best over-the-cap near miss when no plan came out.
        Never affects trading."""
        ladder = getattr(self, "_ladder", None)
        if ladder is None:
            return
        from trading_agent.debit_ladder import LadderParams
        params = LadderParams.from_preset(self.preset)
        try:
            if (exec_result or {}).get("status") == "submitted":
                limit = exec_result.get("limit_price")
                ladder.start_submitted(ticker, plan, int(exec_result.get("qty") or 1),
                                       abs(limit) if limit else None, params)
            elif not plan.valid:
                cand = ((scan_results or {}).get("diagnostics") or {}).get("ladder_candidate")
                if cand:
                    ladder.start_unlocked(ticker, cand.get("strategy") or plan.strategy_name, cand, params)
        except Exception as exc:  # noqa: skill-34-exempt — shadow log only; never affects trading
            logger.warning("[%s] Debit ladder shadow not started: %s", ticker, exc)

    def _advance_debit_ladder_shadow(self) -> None:
        """Re-quote tracked debit ladders and journal resolved
        ``debit_ladder_shadow`` rows. Never affects trading."""
        ladder = getattr(self, "_ladder", None)
        if ladder is None:
            return
        from trading_agent.debit_ladder import LadderParams
        try:
            rows = ladder.advance(self.data_provider.fetch_option_quotes,
                                  LadderParams.from_preset(self.preset))
            ladder.save()
        except Exception as exc:  # noqa: skill-34-exempt — shadow log only; never affects trading
            logger.warning("Debit ladder shadow skipped: %s", exc)
            return
        for row in rows:
            ticker = row["ticker"]
            logger.info("[%s] debit ladder (shadow, %s): %s", ticker, row["kind"],
                        f"step {row['fill_step'] + 1} at ${row['ladder_debit']:.2f}"
                        if row["filled"] else "no fill up to the cap")
            self.journal_kb.log_signal(ticker=ticker, action="debit_ladder_shadow",
                                       price=0.0, raw_signal=row)

    def _entry_rate_gate(self, ticker: str) -> Optional[Dict]:
        """Skip result when ``max_new_entries_per_hour`` submissions already
        went out in the last hour in this ticker's scope — its sector by
        default (``entry_rate_scope``) — 0 = no limit."""
        limit = int(getattr(self.preset, "max_new_entries_per_hour", 0) or 0)
        scope = self._entry_scope_key(ticker)
        used = int((getattr(self, "_entries_by_scope", None) or {}).get(scope, 0))
        if limit <= 0 or used < limit:
            return None
        logger.info("[%s] Entry rate limit — %d/%d entries in the last hour (%s)",
                    ticker, used, limit, scope)
        self.journal_kb.log_signal(
            ticker=ticker, action="skipped_entry_rate", price=self._cached_price(ticker),
            raw_signal={"reason": "entry_rate_limit", "entries_last_hour": used, "limit": limit,
                        "scope": scope})
        return {"ticker": ticker, "status": "skipped", "reason": "Entry rate limit"}

    def _entry_confirmation_block(self, ticker: str, plan) -> Optional[str]:
        """Failed-check text while ``plan`` is not yet confirmed on enough
        consecutive cycles, or before the ET entry window opens; None when
        the order may go out."""
        from trading_agent.entry_confirmation import before_entry_window
        tracker = getattr(self, "_entry_confirm", None)
        if tracker is None:
            return None
        conf = tracker.observe(ticker, plan)
        not_before = str(getattr(self.preset, "no_entry_before_et", "") or "")
        if not_before and before_entry_window(datetime.now(timezone.utc), not_before):
            return f"entry_window (no entries before {not_before} ET)"
        if not conf.confirmed:
            logger.info("[%s] %s", ticker, conf.reason)
            return f"entry_confirming ({conf.count}/{conf.required})"
        if str(getattr(self.preset, "entry_timing_mode", "off")) == "live":
            from trading_agent.entry_confirmation import TimingParams, timing_decision
            decision, reason = timing_decision(conf.history, conf.required,
                                               TimingParams.from_preset(self.preset))
            logger.info("[%s] %s", ticker, reason)
            if decision == "wait":
                return "entry_timing_wait"
            if decision == "skip":
                tracker.consumed(ticker)          # start over; never chase
                return "entry_timing_skip"
        self._entry_plans[ticker] = plan
        return None

    # ── Trailing profit (2026-10-05, profit_trail.py) ────────────────────

    def _apply_profit_trail(self, spreads):
        """Arm / trail profit-taking per ``preset.profit_trail_mode``.
        live: replaces the close-at-target with the trail's decision;
        shadow: leaves exits alone and prices closed winners until the trail
        would have closed, journaling ``profit_trail_shadow``. Stops are
        never touched. Every position (Wheel and trail-off included) also
        gets its best / worst P&L tracked, journalled as
        ``position_excursion`` on close (backlog D2). Best-effort: any
        failure leaves the signals as-is."""
        mode = str(getattr(self.preset, "profit_trail_mode", "off"))
        trail_on = mode in ("shadow", "live")
        from trading_agent import profit_trail as pt
        from trading_agent.entry_confirmation import before_entry_window
        # 2026-11-06: opening / pre-open quotes are not marks — before the
        # exit window nothing is recorded (a fake pre-open peak would arm
        # the trail and close a winner at 09:45 on "giveback").
        not_before = str(getattr(self.preset, "no_exit_before_et", "") or "") or REGULAR_OPEN_ET
        if before_entry_window(datetime.now(timezone.utc), not_before):
            return spreads
        try:
            params = pt.TrailParams.from_preset(self.preset)
            states = pt.load_states()
            seen = set()
            for s in spreads:
                if not s.legs:
                    continue
                if not self.position_monitor.debit_mark_plausible(s):
                    logger.info("[%s] Trail skipped: mark $%.2f outside the spread's range",
                                s.underlying, s.net_unrealized_pl)
                    seen.add(pt.position_key(l.symbol for l in s.legs))
                    continue
                kind, basis, target = self.position_monitor.profit_basis(s)
                key = pt.position_key(l.symbol for l in s.legs)
                seen.add(key)
                st = states.get(key) or pt.TrailState(
                    key=key, ticker=s.underlying, strategy=s.strategy_name,
                    kind=kind, expiration=s.expiration)
                st.legs = [{"symbol": l.symbol, "qty": int(l.qty),
                            "avg_entry": float(l.avg_entry_price)} for l in s.legs]
                pt.track_excursion(st, self.position_monitor._profit_pl(s),
                                   natural=getattr(s, "net_natural_pl", None))
                # skill 72: no trail; skill 67 §6: the LEAPS sleeve runs its own exits
                same_day = getattr(s, "playbook", "") in ("same_day_momentum", "quality_lows")
                if kind == "wheel" or not trail_on or same_day:   # excursion only (backlog D2)
                    st.last_pl = round(self.position_monitor._profit_pl(s), 2)
                    states[key] = st
                    continue
                st, decision, reason = pt.evaluate(
                    st, self.position_monitor._profit_pl(s), basis=basis, target=target,
                    params=params, dte=pt.days_to(s.expiration))
                states[key] = st
                if mode == "live" and s.exit_signal in (ExitSignal.HOLD, ExitSignal.PROFIT_TARGET):
                    if decision in pt.CLOSE_DECISIONS:
                        s.exit_signal, s.exit_reason = ExitSignal.PROFIT_TARGET, reason
                    elif decision == pt.HOLD_ARMED:
                        s.exit_signal, s.exit_reason = ExitSignal.HOLD, reason
                    if decision != pt.HOLD_UNARMED:
                        logger.info("[%s] %s", s.underlying, reason)
                elif mode == "shadow" and decision in pt.CLOSE_DECISIONS and st.shadow_exit_pl is None:
                    st.shadow_exit_pl, st.shadow_reason = st.last_pl, reason
            self._advance_trail_ghosts(states, seen, mode, params)
            pt.save_states(states)
        except Exception as exc:  # noqa: skill-34-exempt — trail is an overlay; exits fall back to the monitor's signals
            logger.warning("Profit trail skipped this cycle: %s", exc)
        return spreads

    def _advance_trail_ghosts(self, states, seen, mode: str, params) -> None:
        """Positions that closed for real: drop them, except armed winners in
        shadow mode, which keep being priced until the trail would have
        closed; then journal actual vs trail P&L."""
        from trading_agent import profit_trail as pt
        for key, st in list(states.items()):
            if key in seen:
                continue
            if not st.ghost:
                st.ghost = True
                st.actual_exit_pl = self._realized_close_pl(st)
                self.journal_kb.log_signal(
                    ticker=st.ticker, action="position_excursion", price=0.0,
                    raw_signal=pt.excursion_row(st, st.actual_exit_pl),
                    notes=(f"position_excursion: max ${st.max_pl} / min ${st.min_pl}, "
                           f"exit ${st.actual_exit_pl}"))
            if mode != "shadow" or not st.armed:
                del states[key]
                continue
            if st.shadow_exit_pl is None:
                dte = pt.days_to(st.expiration)
                quotes = self.data_provider.fetch_option_quotes([l["symbol"] for l in st.legs]) or {}
                pl = pt.ghost_profit(st.legs, quotes)
                if pl is not None:
                    st, decision, reason = pt.evaluate(st, pl, basis=st.basis, target=st.target,
                                                       params=params, dte=dte)
                    if decision in pt.CLOSE_DECISIONS:
                        st.shadow_exit_pl, st.shadow_reason = pl, reason
                if st.shadow_exit_pl is None and dte is not None and dte < 0:
                    st.shadow_exit_pl, st.shadow_reason = st.last_pl, "expired while trailing"
            if st.shadow_exit_pl is not None:
                self.journal_kb.log_signal(
                    ticker=st.ticker, action="profit_trail_shadow", price=0.0,
                    raw_signal={"strategy": st.strategy, "expiration": st.expiration,
                                "actual_exit_pl": st.actual_exit_pl,
                                "trail_exit_pl": st.shadow_exit_pl,
                                "trail_minus_actual": (None if st.actual_exit_pl is None
                                                       else round(st.shadow_exit_pl - st.actual_exit_pl, 2)),
                                "peak_pl": st.peak_pl, "reason": st.shadow_reason})
                del states[key]

    def _realized_close_pl(self, st) -> Optional[float]:
        """Realized P&L of the real close of a trailed position (journal),
        else the last natural P&L the trail saw."""
        jsonl_path = getattr(self.journal_kb, "jsonl_path", None)
        if isinstance(jsonl_path, str) and jsonl_path:
            from trading_agent.journal_reader import JournalReader
            for c in reversed(JournalReader(jsonl_path).closes_since(3)):
                if (c.ticker, c.strategy, c.expiration) == (st.ticker, st.strategy, st.expiration):
                    return c.realized_pl
        return st.last_pl

    def _max_per_ticker(self) -> int:
        """PresetConfig.max_positions_per_ticker (§6.7), legacy constant fallback."""
        return int(getattr(getattr(self, "preset", None), "max_positions_per_ticker",
                           MAX_POSITIONS_PER_TICKER))

    def _ladder_block(self, ticker: str, expiration: str) -> Optional[str]:
        """Backlog §6.7: reason a 2nd+ position on ``ticker`` is not allowed
        (same-day entry, or expiry within the ladder gap), else None."""
        from trading_agent.position_caps import ladder_failure
        return ladder_failure(ticker, expiration,
                              getattr(self, "_open_expirations", {}) or {},
                              getattr(self, "_opened_today", set()) or set(),
                              int(getattr(self.preset, "ladder_min_gap_days", 7)),
                              open_pls=getattr(self, "_open_pls", {}) or {},
                              require_profit=bool(getattr(self.preset, "ladder_requires_profit", False)))

    def _register_open(self, ticker, tickers, per_ticker, per_sector):
        """Count a new position / pending order toward the per-ticker and
        per-sector caps; returns the tickers now blocked (skill 37)."""
        from trading_agent.position_caps import register_open
        return register_open(ticker, tickers, per_ticker, per_sector,
                             sector_for=sector_for,
                             max_positions_per_ticker=self._max_per_ticker(),
                             max_positions_per_sector=MAX_POSITIONS_PER_SECTOR)

    @staticmethod
    def _exit_order(spreads) -> List:
        """Same-day (0DTE) positions first, otherwise unchanged (2026-12-04,
        skill 72 §4): their marks move in seconds, and every close before
        them can hold the cycle for a full ladder (12-04: QQQ's unfilled
        ladder held SPY's target close 50 s, +$81 at the signal → +$43)."""
        from trading_agent.same_day_momentum import PLAYBOOK
        return sorted(spreads, key=lambda s: getattr(s, "playbook", "") != PLAYBOOK)

    def _prepare_close(self, spread) -> None:
        """Per-position close settings the executor reads."""
        from trading_agent.same_day_momentum import PLAYBOOK
        if spread.exit_signal == ExitSignal.PROFIT_TARGET:
            # Skill 59 §4 (2026-11-06): a mid-judged debit exit ladders
            # from mid and may give back only so much.
            spread.close_min_profit = self.position_monitor.debit_close_floor(spread)
        if getattr(spread, "playbook", "") == PLAYBOOK:
            wait = float(getattr(self.preset, "same_day_close_wait_s", 0) or 0)
            spread.close_wait_s = wait if wait > 0 else None

    def _total_risk_state(self, monitor_results: Dict, account_balance: float):
        """(open defined risk $, total budget $) for the total-risk cap."""
        from trading_agent.position_caps import open_defined_risk
        pct = float(getattr(self.preset, "max_total_risk_pct", 1.0))
        used, budget = open_defined_risk(monitor_results), pct * account_balance
        # Only this cycle's same-day orders that went out: a rejected attempt
        # (e.g. the live debit over the cap) adds no risk (2026-12-03).
        used += sum(self._submitted_risk(r) for r in getattr(self, "_same_day_results", None) or []
                    if self._entered(r))
        logger.info("Open defined risk $%.2f of $%.2f budget (%.0f%% of equity)",
                    used, budget, 100 * pct)
        return used, budget

    def _total_risk_gate(self, ticker: str, risk_used: float, risk_budget: float,
                         account_balance: float) -> Optional[Dict]:
        """Skip result when the total-risk budget is spent; otherwise size
        this trade into what remains and return None."""
        remaining = risk_budget - risk_used
        if remaining > 0 and account_balance > 0:
            self._set_trade_risk_pct(min(self._cycle_risk_pct, remaining / account_balance))
            return None
        logger.info("[%s] Total risk cap reached ($%.2f ≥ $%.2f) — skipping",
                    ticker, risk_used, risk_budget)
        self.journal_kb.log_signal(
            ticker=ticker, action="skipped_total_risk_cap",
            price=self._cached_price(ticker),
            raw_signal={"reason": "total_risk_cap", "risk_used": round(risk_used, 2),
                        "risk_budget": round(risk_budget, 2)})
        return {"ticker": ticker, "status": "skipped", "reason": "Total risk cap"}

    @staticmethod
    def _entered(result: Optional[Dict]) -> bool:
        """True when a stage result sent an order (live or dry run)."""
        return ((result or {}).get("execution") or {}).get("status") in ("submitted", "dry_run")

    @staticmethod
    def _submitted_risk(result: Dict) -> float:
        """Max loss ($) a just-submitted trade adds: per-contract × qty."""
        qty = int((result.get("execution") or {}).get("qty") or 1)
        return float(result.get("max_loss") or 0.0) * qty

    def _set_trade_risk_pct(self, pct: float) -> None:
        """Per-trade max_risk_pct on BOTH the RiskManager and the executor
        sizer, so validation and sizing never disagree."""
        self.risk_manager.max_risk_pct = pct
        if hasattr(self.executor, "max_risk_pct"):
            self.executor.max_risk_pct = pct

    def _process_ticker(self, ticker: str, balance: float,
                        buying_power: float,
                        acct_type: str, market_open: bool) -> Dict:
        """Full four-phase pipeline for a single ticker (+ LLM Phase V)."""
        logger.info("-" * 50)
        logger.info("[%s] Phase I  — PERCEIVE", ticker)

        # Liquidity check on underlying
        underlying_bid_ask = self.data_provider.get_underlying_bid_ask(ticker)

        logger.info("[%s] Phase II — CLASSIFY", ticker)
        analysis: RegimeAnalysis = self.regime_classifier.classify(ticker)

        # ── Skill 36 (item 4): early-return filter pipeline ─────────────
        # Delegates the three early-return checks (directional bias,
        # RSI gate, high-IV block) to TickerFilters. Same journal-row
        # writes, same return shapes — pure mechanical extraction.
        # If the RSI gate produces a regime override, the result
        # carries an analysis_override that replaces the local
        # ``analysis`` for the rest of the cycle.
        filter_res = self._ticker_filters.evaluate(ticker, analysis)
        if filter_res is not None:
            if filter_res.analysis_override is not None:
                analysis = filter_res.analysis_override
            if filter_res.result.get("status") == "skipped":
                return filter_res.result

        # Launch tiered sentiment pipeline (Tier-0 earnings → Tier-1 cache →
        # Tier-2 FinGPT + verifier) in the background immediately after
        # Phase II so it runs concurrently with Phase III + IV, adding
        # near-zero wall-clock latency when the Tier-0/1 short-circuit
        # applies (the common case once the cache is warm).
        fingpt_future: Optional[Future] = None
        if self.sentiment_pipeline is not None:
            fingpt_future = self.sentiment_pipeline.submit(
                ticker,
                analysis.regime.value,
                analysis.current_price,
                analysis.rsi_14,
                getattr(analysis, "iv_rank", 0.0),
                self._regime_to_strategy(analysis.regime),
            )

        logger.info(
            "[%s] Phase III — PLAN (%s → %s)",
            ticker, analysis.regime.value,
            self._regime_to_strategy(analysis.regime),
        )
        # Fit to budget (2026-11-01): debit verticals narrow their width to
        # the cycle's per-trade cap (market-state multiplier applied).
        self.strategy_planner.max_loss_budget = round(
            balance * float(self.risk_manager.max_risk_pct), 2) if balance > 0 else None
        plan: SpreadPlan = self.strategy_planner.plan(ticker, analysis)

        # Snapshot adaptive-scan results immediately so the next ticker's
        # plan() call doesn't overwrite ``last_scan_candidates`` before
        # we get a chance to journal them.  Returns None in static mode.
        scan_results = self._snapshot_scan_results()

        logger.info("[%s] Phase IV — RISK CHECK", ticker)
        verdict: RiskVerdict = self.risk_manager.evaluate(
            plan, balance, acct_type, market_open,
            self.config.trading.force_market_open,
            underlying_bid_ask=underlying_bid_ask,
            account_buying_power=buying_power,
        )
        # Skill 58: the market risk state may forbid this strategy family
        # (e.g. no new bull puts in CAUTION). Recorded as a failed check so
        # the journal reason reads "risk: market_state_<STATE>_blocks_…".
        if plan.valid and verdict.approved:
            block = (self._market_gate_block(plan, analysis)
                     or self._ladder_block(ticker, plan.expiration)
                     or self._stop_cooldown_block(ticker, plan)
                     or self._direction_risk_block(ticker, plan, balance)
                     or self._macro_vol_block(ticker, plan)
                     or self._trend_filter_block(ticker, plan, analysis)
                     or self._entry_confirmation_block(ticker, plan))
            if not block:
                block = self._net_delta_gate(ticker, plan)
            if block:
                logger.info("[%s] %s", ticker, block)
                verdict = dataclasses.replace(
                    verdict, approved=False,
                    checks_failed=list(verdict.checks_failed) + [block],
                    summary=f"{verdict.summary} | {block}")

        # Resolve tiered sentiment pipeline result (earnings → cache →
        # FinGPT + verifier).  Timeout is 60s: news fetching adds
        # ~5-15s on top of inference; the Tier-0/1 short-circuits
        # return in <100 ms so the typical case is effectively free.
        #
        # Efficiency gate: if Phase III/IV produced no tradeable
        # candidate (invalid plan or risk rejection), the sentiment
        # readout is not consumed downstream — cancel the future to
        # skip the LLM calls entirely.
        sentiment: Optional[VerifiedSentimentReport] = None
        if fingpt_future is not None:
            if not (plan.valid and verdict.approved):
                # Best-effort cancellation — if the worker has already
                # begun the LLM call, it'll finish; we just drop the
                # result.  Either way we don't block the cycle.
                fingpt_future.cancel()
                logger.debug(
                    "[%s] No tradeable candidate — sentiment future dropped",
                    ticker,
                )
            else:
                try:
                    sentiment = fingpt_future.result(timeout=60)
                except Exception as exc:  # noqa: skill-34-exempt — fail-open PDT derivation: extra close attempt ≪ blocked legitimate close
                    logger.warning(
                        "[%s] Sentiment pipeline future failed: %s",
                        ticker, exc,
                    )

        # Phase V: LLM Analysis (if enabled)
        llm_decision = None
        if self.llm_analyst and plan.valid and verdict.approved:
            logger.info("[%s] Phase V  — LLM ANALYSIS", ticker)
            llm_decision = self.llm_analyst.analyze_trade(
                ticker, analysis, plan, verdict, sentiment=sentiment)

            if llm_decision.action == "skip":
                logger.warning(
                    "[%s] LLM SKIPPED trade (confidence=%.2f): %s",
                    ticker, llm_decision.confidence,
                    llm_decision.reasoning[:150],
                )

                self._log_signal(
                    ticker, "skipped_by_llm", analysis, plan, verdict,
                    llm_decision, exec_result=None,
                    scan_results=scan_results,
                )

                return {
                    "ticker": ticker,
                    "regime": analysis.regime.value,
                    "strategy": plan.strategy_name,
                    "plan_valid": plan.valid,
                    "risk_approved": verdict.approved,
                    "llm_decision": "skip",
                    "llm_reasoning": llm_decision.reasoning,
                    "llm_confidence": llm_decision.confidence,
                    "execution": {"status": "skipped_by_llm"},
                    "analysis": self._analysis_dict(analysis),
                }

        # Execute trade
        logger.info("[%s] Phase VI — EXECUTE", ticker)
        exec_result = self.executor.execute(verdict)

        # ── Surface executor errors as journal warnings ─────────────────
        # status="error" means retries were exhausted on a transport-level
        # failure (timeout, connection reset).  The order MAY have landed
        # at Alpaca despite the timeout — the client_order_id makes
        # duplicate submission impossible, but the operator still needs
        # to confirm whether ANY attempt succeeded.  Surface this
        # explicitly in the journal so the dashboard's Recent Journal
        # Entries panel shows the warning + the client_order_id to
        # search for in the broker UI.
        if isinstance(exec_result, dict) and exec_result.get("status") == "error":
            err_msg = exec_result.get("error", "unknown")
            client_order_id = exec_result.get("client_order_id", "n/a")
            attempts = exec_result.get("retry_attempts", 1)
            try:
                self.journal_kb.log_warning(
                    source="executor",
                    ticker=ticker,
                    message=(
                        f"Order submission failed after {attempts} "
                        f"attempt(s): {err_msg}. Search Alpaca for "
                        f"client_order_id={client_order_id} to confirm "
                        f"whether the order ever landed (the broker "
                        f"dedupes duplicates by this key)."
                    ),
                    context={
                        "client_order_id": client_order_id,
                        "retry_attempts": attempts,
                        "strategy": plan.strategy_name,
                    },
                )
            except Exception as exc:                              # noqa: BLE001, skill-34-exempt — executor-warning journal write is best-effort
                logger.warning(
                    "[%s] Failed to journal executor warning: %s",
                    ticker, exc,
                )

        # Journal the trade (if LLM enabled)
        if (self.llm_analyst and llm_decision
                and exec_result.get("status") in ("submitted", "dry_run")):
            try:
                entry = self.llm_analyst.create_journal_entry(
                    ticker, analysis, plan, verdict, llm_decision)
                entry.order_status = exec_result.get("status", "")
                entry.order_id = exec_result.get("order_id", "")
                trade_id = self.llm_analyst.journal.open_trade(entry)
                exec_result["trade_journal_id"] = trade_id
            except Exception as exc:  # noqa: skill-34-exempt — trade-journal open is best-effort; primary signals journal still covers
                logger.warning("[%s] Failed to journal trade: %s", ticker, exc)

        # Always log to JournalKB
        self._log_signal(
            ticker, exec_result.get("status", "unknown"),
            analysis, plan, verdict, llm_decision, exec_result,
            scan_results=scan_results,
        )
        self._debit_ladder_observe(ticker, plan, exec_result, scan_results)

        result = {
            "ticker": ticker,
            "regime": analysis.regime.value,
            "strategy": plan.strategy_name,
            "plan_valid": plan.valid,
            "risk_approved": verdict.approved,
            "max_loss": plan.max_loss,          # per contract — total-risk cap
            "expiration": plan.expiration,      # ladder gate (§6.7)
            "execution": exec_result,
            "analysis": self._analysis_dict(analysis),
        }

        if llm_decision:
            result["llm_decision"] = llm_decision.action
            result["llm_confidence"] = llm_decision.confidence
            result["llm_reasoning"] = llm_decision.reasoning
            result["llm_warnings"] = llm_decision.warnings

        if sentiment:
            # Use the SentimentReadout surface (verified_* fields exposed
            # as plain attribute aliases) so the journal emits
            # identical keys regardless of which pipeline tier produced
            # the result (earnings short-circuit, cache hit, or full
            # FinGPT + verifier chain).
            result["fingpt_sentiment"] = sentiment.sentiment_score
            result["fingpt_event_risk"] = sentiment.event_risk
            result["fingpt_recommendation"] = sentiment.recommendation
            result["fingpt_themes"] = sentiment.key_themes
            result["fingpt_agreement"] = sentiment.agreement_score
            result["fingpt_hallucination_flags"] = sentiment.hallucination_flags
            result["fingpt_verified_by"] = sentiment.verifier_model

        return result

    # ==================================================================
    # JournalKB signal helper
    # ==================================================================

    # ------------------------------------------------------------------
    # Adaptive-scan journal helper
    # ------------------------------------------------------------------

    # Top-K candidates persisted per cycle.  10 is enough to reconstruct
    # the scanner's decision (best + a few near-misses) without bloating
    # signals.jsonl on a 12-ticker, 4-grid sweep.
    _SCAN_JOURNAL_TOPK = 10

    def _snapshot_scan_results(self) -> Optional[Dict]:
        """
        Capture the planner's most recent scanner output as a journal-safe
        dict, or return ``None`` when the planner is in static mode.

        MUST be called immediately after ``strategy_planner.plan(...)`` —
        the next plan() invocation resets ``last_scan_candidates`` and
        the snapshot would otherwise reflect a different ticker.

        The returned shape is::

            {
              "side":           "bull_put" | "bear_call",
              "scan_mode":      "adaptive",
              "edge_buffer":    0.10,
              "min_pop":        0.55,
              "candidates_total": 8,
              "selected_index":  0,             # index into the K below
              "top_k": [ <SpreadCandidate.to_journal_dict()>, ... ],
              "diagnostics": {
                  "grid_points_total":    16,
                  "grid_points_priced":   12,
                  "expirations_resolved": 4,
                  "rejects_by_reason":    {"cw_below_floor": 11, ...},
                  "best_near_miss":       {<SpreadCandidate-like dict>}
              }
            }

        ``selected_index`` is 0 when the scanner picked a candidate
        (top-of-list) and -1 when no candidate cleared the floor.

        The ``diagnostics`` block is the actionable answer to *"why didn't
        the scanner pass?"*. ``best_near_miss`` is the single highest-EV
        candidate that failed only the C/W floor — quoting it lets the
        user see "the closest we came was C/W=0.18, needed 0.22" without
        digging through trading_agent.log.
        """
        planner = self.strategy_planner
        if not getattr(planner, "is_adaptive", False):
            return None
        candidates = list(getattr(planner, "last_scan_candidates", []) or [])
        side = getattr(planner, "last_scan_side", None)
        diagnostics = getattr(planner, "last_scan_diagnostics", None)
        # No scan ran this ticker (e.g. iron condor or mean-reversion path
        # in adaptive preset — those still use the static builders today).
        if not candidates and side is None and diagnostics is None:
            return None
        top_k = candidates[: self._SCAN_JOURNAL_TOPK]
        block: Dict = {
            "scan_mode":        "adaptive",
            "side":             side,
            "edge_buffer":      float(getattr(self.preset, "edge_buffer", 0.10)),
            "min_pop":          float(getattr(self.preset, "min_pop", 0.55)),
            "candidates_total": len(candidates),
            "selected_index":   0 if candidates else -1,
            "top_k":            [c.to_journal_dict() for c in top_k],
        }
        if diagnostics is not None:
            block["diagnostics"] = diagnostics
        return block

    def _log_signal(
        self,
        ticker: str,
        action: str,
        analysis: "RegimeAnalysis",
        plan: "SpreadPlan",
        verdict: "RiskVerdict",
        llm_decision: Optional["AnalystDecision"],
        exec_result: Optional[Dict],
        *,
        scan_results: Optional[Dict] = None,
    ) -> None:
        """Build raw_signal dict and write to JournalKB."""
        thesis = build_thesis(analysis, plan, verdict)

        raw: Dict = {
            # ``mode`` distinguishes dry-run cycles from live cycles within
            # the same signals_live.jsonl stream.  The dashboard uses this
            # to scope its "latest verdict" guardrail panel to the active
            # mode so a stale LIVE row doesn't display while DRY-RUN is
            # selected (or vice-versa).  Legacy rows without this field
            # are treated as LIVE for filtering — see
            # streamlit/live_monitor.py:_guardrail_status_from_journal.
            "mode": "DRY-RUN" if self.config.trading.dry_run else "LIVE",
            "regime": analysis.regime.value,
            "strategy": plan.strategy_name,
            "plan_valid": plan.valid,
            # Valid plan vetoed by RiskManager → the first failed check is
            # the reason (pre-2026-10-05 these rows had None and showed as
            # "(no reason recorded)" in the reject histogram).
            "rejection_reason": (
                plan.rejection_reason if not plan.valid
                else (f"risk: {verdict.checks_failed[0]}"
                      if not verdict.approved and verdict.checks_failed else None)
            ),
            "risk_approved": verdict.approved,
            "net_credit": plan.net_credit if plan.valid else None,
            "max_loss": plan.max_loss if plan.valid else None,
            "credit_to_width_ratio": (
                plan.credit_to_width_ratio if plan.valid else None
            ),
            "spread_width": plan.spread_width if plan.valid else None,
            "expiration": plan.expiration if plan.valid else None,
            "sma_50": analysis.sma_50,
            "sma_200": analysis.sma_200,
            "rsi_14": analysis.rsi_14,
            "mean_reversion_signal": getattr(analysis, "mean_reversion_signal", False),
            "mean_reversion_direction": getattr(analysis, "mean_reversion_direction", ""),
            "leadership_anchor": getattr(analysis, "leadership_anchor", ""),
            "leadership_zscore": getattr(analysis, "leadership_zscore", 0.0),
            "leadership_raw_diff": getattr(analysis, "leadership_raw_diff", 0.0),
            "vix_zscore": getattr(analysis, "vix_zscore", 0.0),
            "inter_market_inhibit_bullish": getattr(
                analysis, "inter_market_inhibit_bullish", False),
            "account_balance": verdict.account_balance,
            "checks_passed": verdict.checks_passed,
            "checks_failed": verdict.checks_failed,
            "llm_decision": llm_decision.action if llm_decision else None,
            "llm_confidence": llm_decision.confidence if llm_decision else None,
            "order_id": (
                exec_result.get("order_id") if exec_result else None
            ),
            "run_id": exec_result.get("run_id") if exec_result else None,
            # Contracts submitted (2026-10-05) — the playbook scorecard
            # needs it for return on risk; spread rows lacked it before.
            "contracts": exec_result.get("qty") if exec_result else None,
            "thesis": thesis,
        }

        # Skill 58: whole-market state + the playbook this ticker's trend ×
        # volatility × RSI calls for (implemented=False → a tool we lack).
        ms_state = getattr(self, "_market_state", None)
        if ms_state is not None:
            raw["market_state"] = ms_state.state
            raw["market_size_multiplier"] = ms_state.gate.size_multiplier
        pb = market_state.playbook_for(
            analysis.regime.value, getattr(analysis, "iv_rank", None),
            analysis.rsi_14)
        raw["playbook"] = pb.name
        raw["playbook_implemented"] = pb.implemented
        raw.update(self._shadow_pop_fields(plan, analysis))
        raw.update(self._macro_vol_fields(plan))
        # Live debit ladder (C1): probes, fills and the saving vs natural.
        if exec_result and exec_result.get("ladder"):
            raw["debit_ladder"] = exec_result["ladder"]
        # Skill 65: trend filter verdicts (shadow or live) for this plan.
        trend = getattr(self, "_trend_eval", {}).get(ticker)
        if trend is not None and plan.valid:
            raw["trend_filters"] = trend
        earnings = getattr(self.strategy_planner, "earnings_fields", None)
        if callable(earnings):
            raw.update(earnings(ticker))

        # Adaptive-scan diagnostics: top-K candidates + selected pick. Only
        # set when the planner ran the scanner this cycle; static mode emits
        # nothing so the journal stays compact.
        if scan_results is not None:
            raw["scan_results"] = scan_results

        exec_status = exec_result.get("status") if exec_result else action

        try:
            self.journal_kb.log_signal(
                ticker=ticker,
                action=action,
                price=analysis.current_price,
                raw_signal=raw,
                exec_status=exec_status,
            )
        except Exception as exc:  # noqa: skill-34-exempt — JournalKB log is best-effort here; close itself already happened
            logger.warning("[%s] JournalKB log failed: %s", ticker, exc)

        # ── Position-opened alert (skill 32 §3.6) ────────────────────
        # Fire once when a submission to Alpaca succeeds. action="submitted"
        # is the canonical "we have a new live position" journal row;
        # action="dry_run" fires the same alert so paper-flow operators
        # still see the lifecycle. action="rejected" / "skip" do NOT
        # alert (the position never existed).
        #
        # Dedup gate: pi-deploy 2026-05-20 hotfix. In DRY-RUN mode the
        # planner re-emits the same trade plan every cycle as long as
        # the regime + chain math agrees, journaling action="dry_run"
        # repeatedly for the same notional position. Dedup key uses
        # ticker + expiration + UTC date so a real same-day re-open
        # (different expiration) still alerts but the same dry-run
        # plan being re-emitted cycle after cycle does not.
        if action in ("submitted", "dry_run") and plan.valid:
            short_strikes_str = leg_strikes(plan.legs, "sell")
            exp_str = str(plan.expiration or "")
            # Item 6: typed wrapper — no send_fn=... indirection.
            self._close_alerts.notify_position_opened(
                ticker=ticker,
                strategy=plan.strategy_name,
                regime=analysis.regime.value,
                net_credit=float(plan.net_credit or 0.0),
                max_loss=float(plan.max_loss or 0.0),
                spread_width=float(plan.spread_width or 0.0),
                expiration=exp_str,
                short_strikes=short_strikes_str,
                long_strikes=leg_strikes(plan.legs, "buy"),
                thesis=str(thesis or ""),
            )

    # ==================================================================
    # Risk guardrail helpers (delegated to daily_state module)
    # ==================================================================

    @staticmethod
    def _exit_vote_key(spread) -> str:
        """Debounce key: one vote count per position, so two laddered
        positions on a ticker never share (or reset) each other's count."""
        return "|".join(str(getattr(spread, f, "") or "")
                        for f in ("underlying", "expiration", "strategy_name"))

    def _should_exit_spread(self, spread: SpreadPosition) -> bool:
        """
        3-cycle debounce guard for non-immediate exit signals.

        Immediate signals (HARD_STOP, STRIKE_PROXIMITY, DTE_SAFETY) bypass
        debounce and return True immediately.  All other signals require
        the SAME signal on 3 consecutive cycles (skill 30 §4):

        * a HOLD cycle resets the count (2026-10-16 — before, a HOLD left
          it standing, so the QQQ stop on 2026-10-14 fired on three
          one-cycle touches at 09:32, 09:37 and 09:57);
        * before ``preset.no_exit_before_et`` (09:45 ET) no votes are
          counted at all, so a confirmed exit needs three cycles of
          post-open quotes (2026-10-16 — before, votes cast in the
          opening's wide quotes fired on the first cycle at 09:45).
        """
        key = self._exit_vote_key(spread)
        if spread.exit_signal == ExitSignal.HOLD:
            reset_exit_vote(self.daily_state, key)
            return False

        # 2026-11-06: the agent runs from 09:25 ET (session buffer); an
        # order sent before the 09:30 bell is priced off pre-open quotes
        # (AMZN read −$1,275 on a $460 spread at 09:25 on 10-20). Nothing
        # closes before the bell, and the calendar-fact signals (DTE
        # safety, earnings exit) also wait for the exit window — only the
        # mark-based emergencies (hard stop, strike proximity) skip it.
        from trading_agent.entry_confirmation import before_entry_window
        now_utc = datetime.now(timezone.utc)
        if before_entry_window(now_utc, REGULAR_OPEN_ET):
            reset_exit_vote(self.daily_state, key)
            logger.info("[%s] Exit signal %s before the %s ET bell — not acted on",
                        spread.underlying, spread.exit_signal.value, REGULAR_OPEN_ET)
            return False
        not_before = str(getattr(self.preset, "no_exit_before_et", "") or "")
        if (spread.exit_signal in CALENDAR_EXIT_SIGNALS and not_before
                and before_entry_window(now_utc, not_before)):
            logger.info("[%s] %s waits for the %s ET exit window",
                        spread.underlying, spread.exit_signal.value, not_before)
            return False

        from trading_agent.position_monitor import SAME_DAY_PLAYBOOK
        if (spread.exit_signal in IMMEDIATE_EXIT_SIGNALS
                or getattr(spread, "playbook", "") == SAME_DAY_PLAYBOOK):
            # Skill 72: a same-day position's target / stop act at once — a
            # 3-cycle wait is 5–15 minutes of a 0DTE's life.
            logger.warning(
                "[%s] IMMEDIATE exit signal %s — bypassing debounce",
                spread.underlying, spread.exit_signal.value,
            )
            return True

        if not_before and before_entry_window(now_utc, not_before):
            reset_exit_vote(self.daily_state, key)
            logger.info(
                "[%s] Exit signal %s before %s ET — not counted "
                "(opening quotes too wide)",
                spread.underlying, spread.exit_signal.value, not_before,
            )
            return False

        count = tally_exit_vote(
            self.daily_state,
            ticker=key,
            signal_val=spread.exit_signal.value,
            required=EXIT_DEBOUNCE_REQUIRED,
        )

        if count >= EXIT_DEBOUNCE_REQUIRED:
            logger.warning(
                "[%s] Exit signal %s confirmed after %d cycles — acting",
                spread.underlying, spread.exit_signal.value, count,
            )
            return True

        logger.info(
            "[%s] Exit signal %s vote %d/%d — debouncing",
            spread.underlying, spread.exit_signal.value,
            count, EXIT_DEBOUNCE_REQUIRED,
        )
        return False

    def _check_liquidation_mode(self, equity: float,
                                buying_power: float) -> bool:
        """
        Returns True if buying power usage exceeds the configured threshold,
        signalling the agent should close positions rather than open new ones.
        """
        if equity <= 0:
            logger.warning("Equity <= 0 (%.2f) — Emergency Liquidation Mode", equity)
            return True
        initial_bp = equity * self.config.trading.margin_multiplier
        pct_used = 1.0 - (buying_power / initial_bp)
        limit = self.config.trading.max_buying_power_pct
        if pct_used > limit:
            logger.warning(
                "Buying power %.1f%% used (limit=%.0f%%) — Liquidation Mode",
                pct_used * 100, limit * 100,
            )
            self.journal_kb.log_cycle_error(
                "liquidation_mode_activated",
                {
                    "buying_power_used_pct": round(pct_used * 100, 1),
                    "limit_pct": limit * 100,
                    "equity": equity,
                    "buying_power": buying_power,
                },
            )
            return True
        return False

    # ==================================================================
    # Open-order dedup + stale-order maintenance
    # ==================================================================

    def _tickers_with_open_orders(self) -> Set[str]:
        """
        Return the set of underlying tickers that currently have at least
        one open (pending-fill) order on Alpaca.

        For multi-leg orders the broker's top-level ``symbol`` is empty,
        so we recover the underlying by parsing the OCC root from each
        leg.  Equity / single-leg orders carry the underlying directly.
        """
        out: Set[str] = set()
        try:
            open_orders = self.order_tracker.fetch_open_orders()
        except Exception as exc:
            logger.warning("Could not fetch open orders for dedup: %s", exc)
            # Skill 34: if the broker order tracker is down, our dedup
            # gate fails open and we may re-submit on a ticker that
            # already has a pending leg. Page the operator.
            try:
                self._exception_monitor.record(
                    source="agent._tickers_with_open_orders",
                    exc=exc,
                    message=(
                        f"Order-tracker fetch failed during dedup: "
                        f"{exc}. Risk: duplicate submissions until "
                        f"the broker recovers."
                    ),
                )
            except Exception:                                     # noqa: BLE001, skill-34-exempt — monitor wrap; skill 34 §4 never propagate
                pass
            return out

        for o in open_orders:
            top = (o.symbol or "").upper().strip()
            if top:
                # Equity / single-leg: top-level symbol is the ticker
                # (e.g. "SPY") — keep it as-is unless it's an OCC string.
                root = _root_from_occ(top) or top
                if root:
                    out.add(root)
            for leg in (o.legs or []):
                root = _root_from_occ((leg.get("symbol") or "").upper())
                if root:
                    out.add(root)
        return out

    def _cancel_stale_orders(self, agent_tickers: List[str]) -> None:
        """
        Cancel limit orders that have been on the broker's book longer
        than ``STALE_ORDER_MAX_AGE_MIN`` minutes.

        Scoping
        -------
        Only orders whose underlying matches one of ``agent_tickers``
        are cancelled — this keeps any manual trade you placed on a
        ticker the agent doesn't manage off the chopping block.  Orders
        younger than the threshold are also untouched, so a manual
        order placed in the last 15 minutes is safe.

        Why this matters
        ----------------
        The executor submits at the planning-time mid with
        ``time_in_force="day"`` and never re-prices.  On a 7-DTE put
        spread the achievable credit erodes minute by minute as theta
        drains, so an unfilled limit becomes structurally un-fillable.
        Cancelling and re-planning is the only way to keep the limit
        anywhere near the live mid.
        """
        try:
            open_orders = self.order_tracker.fetch_open_orders()
        except Exception as exc:
            logger.warning("Could not fetch open orders for stale check: %s", exc)
            # Skill 34: if order tracker fetch keeps failing, stale
            # limit orders accumulate and eventually the broker
            # rejects new submissions. Operator should know.
            try:
                self._exception_monitor.record(
                    source="agent._cancel_stale_orders",
                    exc=exc,
                    message=(
                        f"Order-tracker fetch failed during stale-"
                        f"order maintenance: {exc}. Risk: stale "
                        f"limits accumulate at broker."
                    ),
                )
            except Exception:                                     # noqa: BLE001, skill-34-exempt — monitor wrap; skill 34 §4 never propagate
                pass
            return

        if not open_orders:
            return

        ticker_set = {t.upper() for t in (agent_tickers or [])}
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=STALE_ORDER_MAX_AGE_MIN)
        cancelled = 0

        for o in open_orders:
            # Recover the underlying.  Multi-leg orders have empty
            # top-level symbol; fall back to the first leg's OCC root.
            roots = set()
            top = (o.symbol or "").upper().strip()
            if top:
                roots.add(_root_from_occ(top) or top)
            for leg in (o.legs or []):
                r = _root_from_occ((leg.get("symbol") or "").upper())
                if r:
                    roots.add(r)
            if not roots & ticker_set:
                continue   # not on a ticker the agent manages

            # Parse Alpaca's RFC3339 created_at.  It's already UTC.
            created_raw = o.created_at or ""
            if not created_raw:
                continue
            try:
                created = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
            except ValueError:
                logger.debug("Order %s: unparseable created_at %r — skipping",
                             o.order_id, created_raw)
                continue
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if created > cutoff:
                continue   # younger than the threshold

            age_min = (datetime.now(timezone.utc) - created).total_seconds() / 60.0
            logger.warning(
                "[%s] Cancelling stale order %s (age %.1f min > %d min) — "
                "next cycle will re-price",
                next(iter(roots & ticker_set)), o.order_id, age_min,
                STALE_ORDER_MAX_AGE_MIN,
            )
            if self.order_tracker.cancel_order(o.order_id):
                cancelled += 1

        if cancelled:
            self.journal_kb.log_cycle_error(
                "stale_orders_cancelled",
                {
                    "count": cancelled,
                    "max_age_minutes": STALE_ORDER_MAX_AGE_MIN,
                },
            )

    # ==================================================================
    # Order status check
    # ==================================================================

    def _reconcile_entry_fills(self) -> None:
        """Backlog §2: write actual multi-leg entry fills into the trade
        plans the monitor reads (``fill_reconciler.py``)."""
        if self.config.trading.dry_run:
            return
        from trading_agent.executor import OrderExecutor
        from trading_agent.fill_reconciler import reconcile_fills
        try:
            counts = reconcile_fills(
                self.config.logging.trade_plan_dir,
                get_order=self.order_tracker.get_order_by_id,
                record_fill=lambda path, run, fill: OrderExecutor._record_fill_credit(
                    path, run, None, fill),
                mark_unfilled=OrderExecutor._mark_run_unfilled)
            if counts["recorded"] or counts["unfilled"]:
                logger.info("Entry fills reconciled: %s", counts)
        except Exception as exc:  # noqa: skill-34-exempt — fill reconciliation is best-effort; next cycle retries
            logger.warning("Entry-fill reconciliation failed: %s", exc)

    def _check_order_statuses(self) -> Dict:
        """Fetch recent orders and log a summary."""
        self._reconcile_entry_fills()
        try:
            open_orders = self.order_tracker.fetch_open_orders()
            recent_fills = self.order_tracker.fetch_recent_fills(limit=10)

            open_summary = self.order_tracker.summarize_orders(open_orders)
            fill_summary = self.order_tracker.summarize_orders(recent_fills)

            logger.info(
                "Open orders: %d | Recent fills: %d",
                open_summary["total"], fill_summary["total"],
            )

            return {
                "open_orders": open_summary,
                "recent_fills": fill_summary,
            }
        except Exception as exc:  # noqa: skill-34-exempt — order-status fetch is best-effort; returns error dict to caller
            logger.warning("Could not check order statuses: %s", exc)
            return {"error": str(exc)}

    # ==================================================================
    # Helpers
    # ==================================================================

    def _cached_price(self, ticker: str) -> float:
        """Return cached price for *ticker* or 0.0 if unavailable.

        Delegates to the MarketDataPort.get_cached_price method so the
        agent never reaches into adapter-private caches.  Pre-week-5-6
        this poked ``data_provider._snapshot_cache`` and
        ``_price_cache`` directly, which was the classic "leaky
        abstraction" symptom the port refactor eliminates.
        """
        price = self.data_provider.get_cached_price(ticker)
        return float(price) if price is not None else 0.0

    def _check_daily_drawdown(self, current_equity: float) -> bool:
        """Thin wrapper for tests / legacy callers.

        The canonical implementation is
        :func:`trading_agent.daily_state.check_daily_drawdown`, which
        was extracted during the week 3-4 refactor.  This method keeps
        the pre-refactor instance-method shape so existing integration
        tests (and anyone who held on to the previous surface) don't
        have to rewire.  All real policy lives in daily_state.
        """
        return check_daily_drawdown(
            self.daily_state,
            current_equity=current_equity,
            drawdown_limit=self.config.trading.daily_drawdown_limit,
            journal_kb=self.journal_kb,
        )

    def _learn_from_close(self, spread: SpreadPosition):
        """Run post-trade LLM analysis when a spread is closed."""
        try:
            recent = self.llm_analyst.journal.get_trades_by_ticker(
                spread.underlying, limit=5)
            for trade in recent:
                if (trade.strategy_name == spread.strategy_name
                        and not trade.timestamp_closed):
                    self.llm_analyst.journal.close_trade(
                        trade_id=trade.trade_id,
                        exit_signal=spread.exit_signal.value,
                        exit_reason=spread.exit_reason,
                        realized_pl=spread.net_unrealized_pl,
                    )
                    trade = self.llm_analyst.journal.get_trade(trade.trade_id)
                    if trade:
                        self.llm_analyst.analyze_outcome(trade)
                        # Back-fill the outcome into the KB document so
                        # future RAG searches return outcome-labelled results
                        self.llm_analyst.knowledge_base.update_trade_outcome(
                            trade_id=trade.trade_id,
                            outcome_label=trade.outcome_label,
                            realized_pl=trade.realized_pl,
                            exit_signal=trade.exit_signal,
                            exit_reason=trade.exit_reason,
                            updated_text=trade.to_embedding_text(),
                        )
                    break
        except Exception as exc:  # noqa: skill-34-exempt — post-trade LLM learning is non-critical; trade itself succeeded
            logger.warning(
                "[%s] Post-trade learning failed: %s",
                spread.underlying, exc,
            )

    @staticmethod
    def _regime_to_strategy(regime) -> str:
        return {
            Regime.BULLISH: "Bull Put Spread",
            Regime.BEARISH: "Bear Call Spread",
            Regime.SIDEWAYS: "Iron Condor",
            Regime.MEAN_REVERSION: "Mean Reversion Spread",
        }.get(regime, "Unknown")

    @staticmethod
    def _analysis_dict(analysis: "RegimeAnalysis") -> Dict:
        return {
            "price": analysis.current_price,
            "sma_50": analysis.sma_50,
            "sma_200": analysis.sma_200,
            "rsi": analysis.rsi_14,
            "reasoning": analysis.reasoning,
        }

    def _print_summary(self, results: List[Dict]):
        """Log a human-readable summary table."""
        logger.info(
            "\n%-6s | %-10s | %-18s | %-8s | %-10s | %s",
            "Ticker", "Regime", "Strategy", "Valid", "Risk OK", "Status",
        )
        logger.info("-" * 80)
        for r in results:
            logger.info(
                "%-6s | %-10s | %-18s | %-8s | %-10s | %s",
                r.get("ticker", "?"),
                r.get("regime", "?"),
                r.get("strategy", "?"),
                r.get("plan_valid", "?"),
                r.get("risk_approved", "?"),
                r.get("execution", {}).get("status", r.get("status", "?")),
            )


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

def main():
    """Run a single trading cycle from the command line."""
    import argparse
    parser = argparse.ArgumentParser(
        description="Autonomous Options Trading Agent")
    parser.add_argument("--env", type=str, default=None,
                        help="Path to .env file")
    parser.add_argument("--dry-run", action="store_true",
                        help="Override: force dry-run mode")
    args = parser.parse_args()

    agent = TradingAgent.from_env(args.env)
    if args.dry_run:
        agent.executor.dry_run = True

    results = agent.run_cycle()
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
