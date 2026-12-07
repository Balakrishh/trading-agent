"""
Phase IV — ACT
Submits validated credit-spread orders to Alpaca's paper trading API.
Also handles dry-run logging and trade-plan persistence.

Single-file persistence model
------------------------------
Each ticker gets ONE persistent file:  trade_plans/{TICKER}.json

The file contains a "state_history" array so every run is preserved
without cluttering the directory.  Only the last MAX_HISTORY entries
are kept.  Old timestamped files (trade_plan_{TICKER}_{TS}.json) are
left untouched for backward compatibility with the position monitor.

File structure::

    {
      "ticker":        "AAPL",
      "created":       "2026-04-01T15:00:00+00:00",
      "last_updated":  "2026-04-01T15:58:00+00:00",
      "state_history": [
        {
          "run_id":       "20260401_155800",
          "timestamp":    "2026-04-01T15:58:00+00:00",
          "trade_plan":   { ... },
          "risk_verdict": { ... },
          "mode":         "dry_run",
          "order_result": { ... }   // appended after submission
        },
        ...
      ]
    }
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import requests

from trading_agent.chain_scanner import _leg_spread_too_wide
from trading_agent.market_data import ALPACA_TIMEOUT_LONG
from trading_agent.strategy import SpreadPlan
from trading_agent.risk_manager import RiskVerdict


# ── Order-submission retry policy ───────────────────────────────────────────
# How many POST /v2/orders attempts before giving up.  At 2 attempts with
# the default 15s timeout, worst-case latency is ~31s plus ORDER_RETRY_BACKOFF_S
# of sleep — well inside the cycle's 270s hard guard.  Each attempt re-uses
# the SAME client_order_id (see ``_submit_order_with_idempotency``) so a
# retry of an order Alpaca already accepted collapses server-side instead
# of producing a duplicate.
ORDER_RETRY_ATTEMPTS = 2
# Brief sleep between order POST retries.  Kept short because the next
# 5-min cycle is only 300s away — we'd rather skip and let the operator
# inspect the broker than block the cycle for 30+ seconds.
ORDER_RETRY_BACKOFF_S = 1.0

# ── Atomic multi-leg close (skill 17 §3) ────────────────────────────────────
# close_spread() first tries ONE mleg order for all legs — no legging risk —
# at a price halfway between mid and natural, then at natural (marketable).
# Each attempt waits up to CLOSE_FILL_WAIT_S for a fill. Worst case ≈ 2 ×
# 15s, inside the cycle's 270s guard. Per-leg DELETE is the last resort.
CLOSE_FILL_WAIT_S = 15.0
CLOSE_POLL_INTERVAL_S = 1.0
# Legs closed by an unfinished per-leg close count toward the realized P&L
# of the cycle that finishes it only within this window; older entries
# (the rest was closed by hand) are ignored.
PARTIAL_LEDGER_MAX_AGE_DAYS = 3
# ── Mid-first debit entry ladder, live (backlog C1, skill 59 §3) ─────────
# Each probe below natural waits this long for a fill before it is
# cancelled and the next (higher) price is tried; whatever is left goes
# out at natural as before. 3 probes ≈ 30 s inside the 270 s cycle guard.
ENTRY_LADDER_WAIT_S = 10.0
_ORDER_TERMINAL_FAIL = {"canceled", "cancelled", "rejected", "expired",
                        "done_for_day", "stopped", "suspended"}

if TYPE_CHECKING:
    from trading_agent.market_data import MarketDataProvider

logger = logging.getLogger(__name__)

MAX_HISTORY = 200   # max state_history entries kept per ticker


# ----------------------------------------------------------------------
# Position-sizing primitive — single source of truth
# ----------------------------------------------------------------------
#
# Lifted out of OrderExecutor as a module-level free function so the
# backtester (``trading_agent/backtest/account.py``) can import the
# *exact* same sizing math the live executor uses, with no risk of
# drift.  ``OrderExecutor._calculate_qty`` now delegates here.  This
# keeps the live↔backtest sizing parity invariant honest by construction
# — there is one definition, period.
def _limit_or_none(value) -> Optional[float]:
    """An order payload's ``limit_price`` (string) as a float, else None."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def realized_pl_from_close(legs, fill_debit: float) -> Optional[float]:
    """Realized P&L of a fully closed position from broker entry prices.

    entry credit (per share) = Σ short-leg avg_entry − Σ long-leg avg_entry
    realized = (entry credit − close debit) × 100 × contracts

    Uses the broker's ``avg_entry_price`` per leg (signed by qty), so it
    reflects the actual entry fill, not the trade plan's estimate.
    Returns None when any leg lacks an entry price — the caller then
    keeps the signal-time mark. 2026-10-01: SPY IC journalled −$64 (mid
    mark at the exit signal) while the real result was −$176 (entry 0.48
    credit, close 0.59 debit, 16 contracts).
    """
    try:
        qtys = {abs(int(leg.qty)) for leg in legs}
        if len(qtys) != 1 or 0 in qtys:
            return None
        credit = 0.0
        for leg in legs:
            avg = getattr(leg, "avg_entry_price", None)
            if avg is None:
                return None
            credit += float(avg) if int(leg.qty) < 0 else -float(avg)
        return round((credit - float(fill_debit)) * 100 * qtys.pop(), 2)
    except (TypeError, ValueError, AttributeError):
        return None


def legs_realized_pl(closed_legs: List[Dict]) -> Optional[float]:
    """Realized P&L summed leg by leg: Σ (close fill − avg entry) × qty × 100.

    ``closed_legs`` are ``{"qty", "avg_entry_price", "fill_price"}`` dicts
    (qty signed: short < 0). Used when a spread closes leg by leg,
    possibly over several cycles. Returns None when any leg lacks an
    entry or a fill price. 2026-10-14: QQQ 756/772 call debit closed its
    short leg (+$775) one cycle and its long leg (−$1,195.50) the next;
    the journal booked only the second leg, −$1,195.50, instead of −$420.
    """
    if not closed_legs:
        return None
    total = 0.0
    try:
        for leg in closed_legs:
            entry, fill = leg.get("avg_entry_price"), leg.get("fill_price")
            if entry is None or fill is None:
                return None
            total += (float(fill) - float(entry)) * int(leg["qty"]) * 100
    except (TypeError, ValueError, KeyError):
        return None
    return round(total, 2)


def close_order_prices(legs, quotes: Dict) -> Optional[Tuple[float, float, List[Dict]]]:
    """Per-share net debit to close ``legs`` at mid and at natural, plus
    the mleg legs payload. Positive = pay a debit, negative = receive a
    credit (Alpaca's limit_price sign). Short legs buy back at the ask,
    long legs sell at the bid. None when any leg lacks a two-sided quote.
    Shared by the atomic close and the operator close preview (skill 63).
    """
    natural = mid = 0.0
    payload: List[Dict] = []
    for leg in legs:
        q = quotes.get(leg.symbol)
        if not q or float(q.get("bid", 0)) <= 0 or float(q.get("ask", 0)) <= 0:
            return None
        bid, ask = float(q["bid"]), float(q["ask"])
        if leg.qty < 0:      # short → buy to close, pay the ask
            natural += ask
            mid += (bid + ask) / 2
            payload.append({"symbol": leg.symbol, "ratio_qty": "1",
                            "side": "buy", "position_intent": "buy_to_close"})
        else:                # long → sell to close, receive the bid
            natural -= bid
            mid -= (bid + ask) / 2
            payload.append({"symbol": leg.symbol, "ratio_qty": "1",
                            "side": "sell", "position_intent": "sell_to_close"})
    return mid, natural, payload


STOP_LADDER_STEPS = 3


def _close_wait(spread) -> Optional[float]:
    """Per-rung close wait set on the position (same-day, skill 72 §4);
    None = ``CLOSE_FILL_WAIT_S``."""
    w = getattr(spread, "close_wait_s", None)
    if isinstance(w, (int, float)) and not isinstance(w, bool) and w > 0:
        return float(w)
    return None


def _is_debit_stop(spread) -> bool:
    """A debit spread / calendar closing on its plain stop (not a hard stop
    or strike-proximity emergency)."""
    from trading_agent.debit_policy import DEBIT_STRATEGIES
    sig = getattr(getattr(spread, "exit_signal", None), "value", "")
    return sig == "stop_loss" and getattr(spread, "strategy_name", "") in DEBIT_STRATEGIES


def stop_ladder_attempts(mid: float, natural: float,
                         steps: int = STOP_LADDER_STEPS) -> List[Tuple[str, float]]:
    """Close prices for a debit stop (2026-11-06, docs/plans/
    research_debit_stress.md): mid, then evenly up to natural — on real
    2008–2025 SPY / QQQ quotes closing at natural instead of halfway cost
    ~0.025 per $ risked. The per-leg fallback still follows when none
    fills (a stop must get out). Signed like Alpaca's limit_price."""
    from trading_agent.debit_ladder import ladder_prices
    prices = ladder_prices(mid, natural, steps)
    prices[-1] = max(prices[-1], _cent_up(natural))   # the last step must not ask more than natural
    return [(f"mleg_stop_{i}", p) for i, p in enumerate(prices)]


def _cent_up(x: float) -> float:
    """Round a signed close price up to the cent (toward paying more /
    receiving less — the side that fills)."""
    return math.ceil(round(x * 100, 6)) / 100


def _keeps_live_position(entry: Dict) -> bool:
    """A submitted, still-valid run whose expiration has not long passed —
    the position monitor matches open legs to it (``group_into_spreads``)."""
    tp = entry.get("trade_plan") or {}
    return ((entry.get("order_result") or {}).get("status") == "submitted"
            and tp.get("valid") is not False)


def trim_plan_history(history: List[Dict], today, keep: int = None,
                      settle_days: int = 7) -> List[Dict]:
    """Keep the most recent ``keep`` (MAX_HISTORY) runs, but never evict a
    submitted run whose position may still be open (expiration ≥ today −
    ``settle_days``). 2026-10-07: GLD is re-planned every cycle (laddering),
    so its 2026-10-05 entry was pushed out of the last 200 runs in under a
    day; the monitor then inferred the position from its legs as 1 contract
    instead of 2 — stop and target at half their intended levels."""
    keep = MAX_HISTORY if keep is None else keep
    if len(history) <= keep:
        return history
    from datetime import date as _date, timedelta as _td
    cutoff = today - _td(days=settle_days)

    def live(e):
        if not _keeps_live_position(e):
            return False
        try:
            return _date.fromisoformat(str((e.get("trade_plan") or {}).get("expiration"))) >= cutoff
        except ValueError:
            return True                      # unknown expiry: keep (safer than losing it)
    recent = history[-keep:]
    recent_ids = {id(e) for e in recent}
    pinned = [e for e in history[:-keep] if live(e) and id(e) not in recent_ids]
    return pinned + recent


def calculate_position_qty(plan: SpreadPlan, account_balance: float,
                           max_risk_pct: float,
                           live_credit: Optional[float] = None) -> int:
    """
    Size contracts so the position's total max loss stays within the
    same budget the RiskManager validated against (``max_risk_pct ×
    equity`` — guardrail #4).

    ::

        credit                 = live_credit if provided else plan.net_credit
        max_loss_per_contract  = (spread_width − credit) × 100
        qty                    = floor(max_risk_pct × equity
                                       / max_loss_per_contract)

    Parameters
    ----------
    plan
        The validated ``SpreadPlan`` whose contracts are being sized.
    account_balance
        Current equity (live = Alpaca account balance; backtest =
        ``SimAccount.equity``).
    max_risk_pct
        Per-trade ceiling expressed as a fraction of equity.  Must
        match the value the RiskManager used when approving the plan
        (typically ``RiskManager.max_risk_pct`` or
        ``preset.max_risk_pct``) — otherwise sizing and the guardrail
        would diverge.
    live_credit
        When provided, overrides ``plan.net_credit`` — used at
        submission time to size off the haircut credit the order will
        actually carry, not the stale planning credit.

    Returns
    -------
    int
        Number of contracts.  **0** when no integer quantity fits
        inside the budget (e.g. a single contract's max loss alone
        exceeds the ceiling, or inputs are non-positive).  The caller
        MUST treat 0 as "abort submission" — never silently floor to 1,
        which would otherwise bypass the guardrail.
    """
    credit = live_credit if live_credit is not None else plan.net_credit
    if credit < 0:
        # Debit structure (skill 59): net credit is −debit and the debit
        # is all a long spread / calendar can lose.
        max_loss_per_contract = -credit * 100
    else:
        max_loss_per_contract = (plan.spread_width - credit) * 100
    if max_loss_per_contract <= 0 or account_balance <= 0:
        return 0
    max_risk_dollars = account_balance * max_risk_pct
    return int(max_risk_dollars // max_loss_per_contract)


class OrderExecutor:
    """
    Fires multi-leg option orders to Alpaca Paper API, or writes
    them to a per-ticker JSON plan file in dry-run mode.
    """

    # Warn if the live credit deviates from the plan by more than this fraction
    PRICE_DRIFT_WARN_PCT = 0.10   # 10 %

    # Standard option NBBO tick size for limit orders >= $0.05 ($0.01 for
    # penny pilot below $3, but our credit spreads always price above that).
    # Submitting at mid - 1 tick lets the order land aggressively enough to
    # actually fill instead of camping at the un-fillable mid.
    OPTION_TICK = 0.05

    # When live quote refresh fails and we fall back to the synthetic
    # plan.net_credit, apply this haircut before submitting. Synthetic
    # credit comes from Black-Scholes pricing, which assumes zero
    # bid-ask spread; real markets always discount that mid by at least
    # 10-15% on the bid side. Without the haircut the limit lands at an
    # un-fillable price and the order sits open until day-end (Alpaca
    # returns DAY-tif orders). The haircut still has to clear the C/W
    # floor — `_recheck_live_economics` runs after this and rejects the
    # submission if the post-haircut credit drops below the floor.
    FALLBACK_HAIRCUT_PCT = 0.15   # 15 %

    def __init__(self, api_key: str, secret_key: str,
                 base_url: str = "https://paper-api.alpaca.markets/v2",
                 trade_plan_dir: str = "trade_plans",
                 dry_run: bool = True,
                 data_provider: Optional["MarketDataProvider"] = None,
                 max_risk_pct: float = 0.02,
                 min_credit_ratio: float = 0.33,
                 *,
                 delta_aware_floor: bool = False,
                 edge_buffer: float = 0.10):
        self.api_key = api_key
        self.secret_key = secret_key
        self.base_url = base_url
        self.trade_plan_dir = trade_plan_dir
        self.dry_run = dry_run
        self.data_provider = data_provider   # used for live quote refresh
        # Same ceilings the RiskManager enforces as guardrails #2 and #4.
        # Sizing AND the live-credit re-check share these so planning-time
        # validation and execution-time validation never drift apart.
        self.max_risk_pct = max_risk_pct
        self.min_credit_ratio = min_credit_ratio
        # When True, the live-credit recheck and the haircut guard use a
        # delta-aware floor (|Δshort_max|×(1+edge_buffer)) instead of the
        # static ``min_credit_ratio``. Mirrors RiskManager so an adaptive
        # plan never gets rejected at exec time by a stale static floor.
        self.delta_aware_floor = delta_aware_floor
        self.edge_buffer = edge_buffer
        # Live debit ladder (skill 59 §3): set by the agent from the preset
        # (``debit_ladder_mode == "live"`` / ``debit_ladder_steps``).
        self.debit_ladder_live = False
        self.debit_ladder_steps = 4
        os.makedirs(self.trade_plan_dir, exist_ok=True)

    def _headers(self) -> Dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, verdict: RiskVerdict) -> Dict:
        """
        Execute a trade plan that has passed risk checks.
        Returns a result dict with order details or dry-run log.
        """
        plan = verdict.plan

        # Save the plan (always) — returns (filepath, run_id)
        plan_path, run_id = self._save_plan(plan, verdict)

        if not verdict.approved:
            logger.warning("[%s] Trade REJECTED by risk manager — skipping.",
                           plan.ticker)
            return {
                "status": "rejected",
                "reason": verdict.summary,
                "plan_file": plan_path,
                "run_id": run_id,
            }

        if self.dry_run:
            logger.info("[%s] DRY RUN — trade plan written to %s",
                        plan.ticker, plan_path)
            return {
                "status": "dry_run",
                "plan_file": plan_path,
                "run_id": run_id,
                "plan": plan.to_dict(),
            }

        # Live paper execution
        return self._submit_order(plan, plan_path, run_id, verdict.account_balance)

    # ------------------------------------------------------------------
    # Alpaca order submission
    # ------------------------------------------------------------------

    def _calculate_qty(self, plan: SpreadPlan, account_balance: float,
                       live_credit: Optional[float] = None) -> int:
        """
        Thin instance-bound delegator to the module-level
        :func:`calculate_position_qty` — kept on the class so existing
        callers (and the unit-test suite that mocks ``executor`` instances)
        continue to work unchanged.

        The math is documented on :func:`calculate_position_qty`.  The
        live executor and the backtest's ``SimAccount`` import the same
        free function so sizing is computed by exactly one piece of code.
        """
        return calculate_position_qty(
            plan, account_balance, self.max_risk_pct, live_credit
        )

    def _recheck_live_economics(self, plan: SpreadPlan,
                                live_credit: float,
                                account_balance: float) -> Tuple[bool, str]:
        """
        Re-validate the two economics-bearing guardrails against live bid/ask.

        Between planning (Phase III) and execution (Phase VI) the net credit
        can drift materially with the book.  Only the market-independent
        checks (market-open, account-type, buying-power, underlying
        liquidity) stay valid; ``credit_to_width_ratio`` and ``max_loss``
        must be recomputed from ``live_credit`` and re-validated against
        the same thresholds the RiskManager uses:

          * guardrail #2  — credit / width  ≥  C/W floor
              - static mode:    ``min_credit_ratio``
              - adaptive mode:  ``|Δshort_max| × (1 + edge_buffer)``
                (mirrors RiskManager Check 2 so a scanner-picked plan
                never trips a stale static floor at execution time)
          * guardrail #4  — max_loss (per contract) ≤ ``max_risk_pct × equity``

        Returns
        -------
        (ok, reason)
            ``ok`` is True when both checks pass; ``reason`` is empty on
            success, else a short human-readable "live_credit_risk: ..."
            string describing the first failure.
        """
        from trading_agent.debit_policy import is_debit_plan
        if is_debit_plan(plan):
            return self._recheck_live_debit(plan, live_credit, account_balance)

        width = plan.spread_width
        if width <= 0:
            return (False,
                    f"live_credit_risk: spread_width {width} is non-positive")

        # Resolve C/W floor — must match RiskManager Check 2 exactly so
        # planning-time validation and execution-time recheck never drift.
        if self.delta_aware_floor and plan.legs:
            short_legs = [l for l in plan.legs if l.action == "sell"]
            short_max_delta = (max(abs(l.delta) for l in short_legs)
                               if short_legs else 0.0)
            cw_floor = short_max_delta * (1.0 + self.edge_buffer)
            floor_label = (f"|Δ|×(1+edge)={short_max_delta:.3f}×"
                           f"{1+self.edge_buffer:.2f}={cw_floor:.4f}")
        else:
            cw_floor = self.min_credit_ratio
            floor_label = f"{self.min_credit_ratio}"
        if getattr(plan, "min_cw", None) is not None:     # mirrors RiskManager Check 2
            cw_floor = float(plan.min_cw)
            floor_label = f"{cw_floor:g} ({plan.playbook} floor)"

        live_ratio = live_credit / width
        if live_ratio < cw_floor:
            return (False,
                    f"live_credit_risk: credit/width {live_ratio:.4f} < "
                    f"{floor_label} "
                    f"(live_credit=${live_credit:.2f}, width=${width:.2f}, "
                    f"planning ratio was {plan.credit_to_width_ratio:.4f})")

        live_max_loss = (width - live_credit) * 100
        max_allowed = account_balance * self.max_risk_pct
        if live_max_loss > max_allowed:
            return (False,
                    f"live_credit_risk: max_loss ${live_max_loss:.2f} > "
                    f"{self.max_risk_pct*100:.0f}% × ${account_balance:,.2f} "
                    f"(=${max_allowed:.2f}) "
                    f"(live_credit=${live_credit:.2f}, "
                    f"planning max_loss was ${plan.max_loss:.2f})")

        return (True, "")

    def _recheck_live_debit(self, plan: SpreadPlan, live_net: float,
                            account_balance: float) -> Tuple[bool, str]:
        """Skill 59: a debit plan's live debit must stay within the
        scorer's ``max_debit`` cap and its max loss (the debit) within
        ``max_risk_pct × equity``. ``live_net`` is the signed net credit."""
        debit = -live_net
        cap = plan.max_debit
        if debit <= 0:
            return (False, f"live_debit_risk: live net {live_net:.2f} is not a debit")
        if cap is None or debit > cap:
            return (False, f"live_debit_risk: debit ${debit:.2f} > cap "
                           f"{'n/a' if cap is None else f'${cap:.2f}'} "
                           f"(planned ${-plan.net_credit:.2f})")
        max_allowed = account_balance * self.max_risk_pct
        if debit * 100 > max_allowed:
            return (False, f"live_debit_risk: max_loss ${debit * 100:.2f} > "
                           f"{self.max_risk_pct*100:.0f}% × ${account_balance:,.2f} "
                           f"(=${max_allowed:.2f})")
        return (True, "")

    def _submit_order(self, plan: SpreadPlan, plan_path: str,
                      run_id: str, account_balance: float = 0.0) -> Dict:
        """
        Submit a multi-leg option order to Alpaca.
        Uses POST /v2/orders with order_class='mleg'.

        Alpaca mleg payload format (from API docs):
        - Top-level: type, time_in_force, order_class, qty, limit_price
        - Legs array: symbol, ratio_qty (string), side, position_intent
        - limit_price: string, NEGATIVE for credit, POSITIVE for debit
        - No top-level 'side' field for mleg orders
        """
        legs_payload = []
        for leg in plan.legs:
            if leg.action == "sell":
                position_intent = "sell_to_open"
                side = "sell"
            else:
                position_intent = "buy_to_open"
                side = "buy"

            legs_payload.append({
                "symbol": leg.symbol,
                "ratio_qty": "1",
                "side": side,
                "position_intent": position_intent,
            })

        # Refresh bid/ask from live market right before sending the order.
        # The option chain was fetched during Phase III (planning); by now
        # seconds-to-minutes may have passed.  Use fresh quotes so the
        # limit_price reflects what the market is actually offering.
        live_credit = self._refresh_limit_price(plan)
        if live_credit is None:
            # Quote fetch failed → apply FALLBACK_HAIRCUT_PCT to the
            # synthetic plan credit so the limit price is more aligned
            # with what a real market maker is willing to pay. The
            # original behaviour (use plan.net_credit verbatim) priced
            # too rich and orders sat open at the limit until DAY-tif
            # expiry. The post-haircut credit is still re-validated
            # against the C/W floor below — a haircut that breaches
            # the floor causes the submission to be rejected, not
            # silently downgraded.
            haircut_credit = round(
                plan.net_credit * (1.0 - self.FALLBACK_HAIRCUT_PCT), 2)
            logger.warning(
                "[%s] Quote refresh failed — applying %.0f%% fallback "
                "haircut: planned $%.2f → submit $%.2f (so the limit "
                "lands closer to typical bid).",
                plan.ticker, self.FALLBACK_HAIRCUT_PCT * 100,
                plan.net_credit, haircut_credit)
            live_credit = haircut_credit
        elif (getattr(plan, "ladder_only", False) and self.debit_ladder_live
              and live_credit < 0 and plan.max_debit and -live_credit > plan.max_debit):
            # Ladder fit (skill 59 §3): natural is still over the cap — buy
            # only inside it, mid → cap; never at natural.
            return self._submit_ladder_only(plan, plan_path, run_id, legs_payload,
                                            account_balance, natural=-live_credit)
        else:
            drift = abs(live_credit - plan.net_credit)
            drift_pct = drift / abs(plan.net_credit) if plan.net_credit else 0
            if drift_pct > self.PRICE_DRIFT_WARN_PCT:
                logger.warning(
                    "[%s] Credit drifted %.1f%% since planning "
                    "(plan=$%.2f → live=$%.2f)",
                    plan.ticker, drift_pct * 100,
                    plan.net_credit, live_credit)
            else:
                logger.info("[%s] Live credit $%.2f (plan was $%.2f)",
                            plan.ticker, live_credit, plan.net_credit)

        # Re-validate the economics-bearing guardrails against LIVE credit.
        # The RiskManager approved this plan at planning time using
        # plan.net_credit; if the bid/ask has drifted materially the
        # credit-to-width or max-loss checks may no longer hold.  The
        # other guardrails (market-open, paper, buying-power, underlying
        # liquidity) are environment-dependent and haven't changed.
        ok, recheck_reason = self._recheck_live_economics(
            plan, live_credit, account_balance)
        if not ok:
            logger.error("[%s] Live-credit risk recheck FAILED — %s. "
                         "Aborting order submission.",
                         plan.ticker, recheck_reason)
            result = {
                "status": "rejected",
                "reason": recheck_reason,
                "plan_file": plan_path,
                "run_id": run_id,
            }
            self._append_to_plan(plan_path, run_id, {"order_result": result})
            return result

        # ------------------------------------------------------------------
        # 1-tick "fill haircut": mid-quote credit limits almost never fill
        # in practice — the market makers want a penny, and on a 7-DTE
        # spread theta drains the mid past our static limit within hours.
        # Try shaving one tick ($0.05) off the credit so the limit lands
        # below mid; only do so if the haircut credit still passes the
        # economics floors (C/W ratio + max-loss).  If the haircut breaks
        # the floor, fall back to mid with a warning so we don't violate
        # risk guardrails just to chase a fill.
        # ------------------------------------------------------------------
        haircut_credit = round(live_credit - self.OPTION_TICK, 2)
        submit_credit = live_credit
        if live_credit < 0:
            # Debit (skill 59): the live value is already the natural
            # price (pay the long ask, receive the short bid) — what paper
            # fills at. Paying a tick more would only add cost.
            logger.info("[%s] Debit order at natural $%.2f (cap $%.2f)",
                        plan.ticker, -live_credit, plan.max_debit or 0.0)
        elif haircut_credit > 0:
            ok_haircut, haircut_reason = self._recheck_live_economics(
                plan, haircut_credit, account_balance)
            if ok_haircut:
                submit_credit = haircut_credit
                logger.info(
                    "[%s] Applying 1-tick fill haircut: limit credit "
                    "$%.2f (live mid $%.2f − $%.2f tick)",
                    plan.ticker, submit_credit, live_credit,
                    self.OPTION_TICK)
            else:
                logger.warning(
                    "[%s] 1-tick haircut would breach guardrails (%s) — "
                    "submitting at live mid $%.2f instead. Order may not "
                    "fill quickly.",
                    plan.ticker, haircut_reason, live_credit)
        else:
            logger.warning(
                "[%s] Live credit $%.2f too small to apply 1-tick "
                "haircut without going non-positive — submitting at mid.",
                plan.ticker, live_credit)

        # Alpaca sign convention: credit → negative limit_price, debit →
        # positive. ``submit_credit`` is signed (negative for a debit).
        limit_price_value = -submit_credit if submit_credit < 0 else -abs(submit_credit)
        limit_price_value = round(limit_price_value, 2)

        # Size off the credit we're ACTUALLY submitting (post-haircut).
        # qty must reflect the economics on the wire, not the un-haircut
        # mid, so risk sizing stays consistent with what fills.
        qty = self._calculate_qty(plan, account_balance, live_credit=submit_credit)
        if qty < 1:
            max_loss_per_contract = (-submit_credit * 100 if submit_credit < 0
                                     else (plan.spread_width - submit_credit) * 100)
            max_risk_dollars = account_balance * self.max_risk_pct
            reason = (
                f"qty=0: max_loss_per_contract ${max_loss_per_contract:.2f} "
                f"> sizing budget ${max_risk_dollars:.2f} "
                f"({self.max_risk_pct*100:.0f}% × ${account_balance:,.2f}) "
                f"(submit_credit=${submit_credit:.2f})"
            )
            logger.error(
                "[%s] Position sizing produced qty=0 — %s. Aborting order "
                "submission rather than silently flooring to 1 contract.",
                plan.ticker, reason)
            result = {
                "status": "rejected",
                "reason": reason,
                "plan_file": plan_path,
                "run_id": run_id,
            }
            self._append_to_plan(plan_path, run_id, {"order_result": result})
            return result

        logger.info(
            "[%s] Position size: %d contract(s) "
            "(max_risk_pct=%.0f%%, equity=$%.2f)",
            plan.ticker, qty, self.max_risk_pct * 100, account_balance)

        # Live mid-first ladder for debit verticals (skill 59 §3, C1).
        ladder = None
        if submit_credit < 0 and self.debit_ladder_live:
            from trading_agent.debit_ladder import LADDER_STRATEGIES
            if plan.strategy_name in LADDER_STRATEGIES:
                ladder = self._debit_ladder_probes(plan, plan_path, run_id, legs_payload,
                                                   qty, natural=-submit_credit)
                if ladder.get("final") is not None:
                    return ladder["final"]
                if ladder["remaining"] < qty:
                    logger.info("[%s] Ladder filled %d of %d — rest at natural",
                                plan.ticker, qty - ladder["remaining"], qty)
                qty = ladder["remaining"]

        # ── Idempotency key ───────────────────────────────────────────────
        # Generate ONCE per plan.  Re-used across every retry of THIS POST
        # so that if Alpaca accepted the first request but the response
        # was lost on the wire, the second POST collapses server-side
        # instead of producing a duplicate spread.  The key is also
        # written into the trade_plan_*.json so an operator can search
        # `client_order_id=<uuid>` in the broker UI to confirm whether a
        # specific submission ever landed.
        client_order_id = f"ta-{run_id[:8]}-{uuid.uuid4().hex[:12]}"

        order_payload = {
            "type": "limit",
            "time_in_force": "day",
            "order_class": "mleg",
            "qty": str(qty),
            "limit_price": str(limit_price_value),
            "client_order_id": client_order_id,
            "legs": legs_payload,
        }

        logger.info("[%s] Submitting %s order to Alpaca (client_order_id=%s): %s",
                     plan.ticker, plan.strategy_name, client_order_id,
                     json.dumps(order_payload, indent=2))

        result = self._submit_order_with_idempotency(
            plan=plan,
            plan_path=plan_path,
            run_id=run_id,
            order_payload=order_payload,
            client_order_id=client_order_id,
        )
        if ladder is not None:
            filled = ladder["summary"]["filled_qty"]
            if result.get("status") != "submitted" and filled:
                # The probes filled part of the order but natural failed:
                # report what is really open so the journal matches the broker.
                last = ladder["summary"]["probes"][-1]
                result = {**result, "status": "submitted", "order_id": last["order_id"],
                          "natural_error": result.get("error")}
                ladder["qty"] = filled
            result = {**result, "qty": ladder["qty"], "ladder": ladder["summary"]}
        return result

    # ------------------------------------------------------------------
    # Live mid-first debit ladder (backlog C1, skill 59 §3)
    # ------------------------------------------------------------------

    def _mid_debit(self, plan: SpreadPlan) -> Optional[float]:
        """Net mid debit per share from fresh leg quotes, else None."""
        try:
            quotes = self.data_provider.fetch_option_quotes([l.symbol for l in plan.legs]) or {}
        except Exception as exc:                                  # noqa: BLE001, skill-34-exempt — no mid → no ladder, natural as before
            logger.warning("[%s] Ladder quote fetch failed (%s)", plan.ticker, exc)
            return None
        mid = 0.0
        for leg in plan.legs:
            q = quotes.get(leg.symbol) or {}
            bid, ask = q.get("bid"), q.get("ask")
            if bid is None or ask is None or ask <= 0:
                return None
            m = (float(bid) + float(ask)) / 2
            mid += m if leg.action == "buy" else -m
        return round(mid, 4) if mid > 0 else None

    def _order_fill(self, order_id: str) -> Tuple[str, int, Optional[float]]:
        """(status, filled qty, average fill price) of an order."""
        try:
            resp = requests.get(f"{self.base_url}/orders/{order_id}",
                                headers=self._headers(), timeout=ALPACA_TIMEOUT_LONG)
            resp.raise_for_status()
            body = resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Order %s status check failed: %s", order_id, exc)
            return "unknown", 0, None
        filled = int(float(body.get("filled_qty") or 0))
        avg = body.get("filled_avg_price")
        return str(body.get("status", "unknown")), filled, (abs(float(avg)) if avg else None)

    def _submit_ladder_only(self, plan: SpreadPlan, plan_path: str, run_id: str,
                            legs_payload: List[Dict], account_balance: float,
                            natural: float) -> Dict:
        """Ladder-fit plan (skill 59 §3, 2026-11-06): size and recheck at
        the fair-price cap, ladder mid → cap (the cap included), send
        nothing at natural. Unfilled → ``rejected`` (``ladder_unfilled``);
        partly filled → ``submitted`` for the filled qty."""
        cap = float(plan.max_debit)

        def done(result):
            self._append_to_plan(plan_path, run_id, {"order_result": result})
            return result
        ok, why = self._recheck_live_economics(plan, -cap, account_balance)
        if not ok:
            return done({"status": "rejected", "reason": why, "plan_file": plan_path,
                         "run_id": run_id})
        qty = self._calculate_qty(plan, account_balance, live_credit=-cap)
        if qty < 1:
            return done({"status": "rejected", "plan_file": plan_path, "run_id": run_id,
                         "reason": f"qty=0: ladder cap ${cap:.2f} × 100 over the sizing budget"})
        logger.info("[%s] Ladder fit: natural $%.2f > cap $%.2f — laddering %d from mid to the cap",
                    plan.ticker, natural, cap, qty)
        ladder = self._debit_ladder_probes(plan, plan_path, run_id, legs_payload, qty,
                                           natural=cap, include_top=True)
        if ladder.get("final") is not None:
            return ladder["final"]
        summary = ladder["summary"]
        if summary["filled_qty"]:
            last = summary["probes"][-1]
            return done({"status": "submitted", "order_id": last["order_id"], "plan_file": plan_path,
                         "run_id": run_id, "qty": summary["filled_qty"],
                         "limit_price": last["price"], "ladder": summary})
        mid = "n/a" if summary["mid"] is None else f"${summary['mid']:.2f}"
        return done({"status": "rejected", "plan_file": plan_path, "run_id": run_id,
                     "ladder": summary,
                     "reason": (f"ladder_unfilled: no fill from mid {mid} to cap ${cap:.2f} "
                                f"(natural ${natural:.2f})")})

    def _debit_ladder_probes(self, plan: SpreadPlan, plan_path: str, run_id: str,
                             legs_payload: List[Dict], qty: int, natural: float,
                             include_top: bool = False) -> Dict:
        """Offer the debit at mid and at evenly spaced steps up to (not
        including) natural — or including it with ``include_top`` (ladder
        fit passes the cap as ``natural``) — ``ENTRY_LADDER_WAIT_S`` each; cancel an unfilled
        probe before trying the next. Returns ``{"remaining", "qty",
        "summary", "final"}``: ``final`` is the result to return when the
        ladder filled everything, or when a cancel could not be confirmed
        (that probe may still fill — nothing more is sent, so the position
        can never double). Otherwise the caller sends ``remaining`` at
        natural as before."""
        from trading_agent.debit_ladder import ladder_prices
        out = {"remaining": qty, "qty": qty, "final": None,
               "summary": {"natural": round(natural, 2), "mid": None, "probes": [],
                           "filled_qty": 0, "avg_fill": None, "saving_usd": 0.0}}
        mid = self._mid_debit(plan)
        if mid is None or mid >= natural:
            return out
        out["summary"]["mid"] = round(mid, 2)
        probes = [p for p in ladder_prices(mid, natural, self.debit_ladder_steps)
                  if include_top or p < round(natural, 2) - 1e-9]
        cost = 0.0

        def settle():
            n = out["summary"]["filled_qty"]
            if n:
                out["summary"]["avg_fill"] = round(cost / n, 4)
                out["summary"]["saving_usd"] = round((natural * n - cost) * 100, 2)

        for price in probes:
            cid = f"ta-{run_id[:8]}-l{len(out['summary']['probes'])}-{uuid.uuid4().hex[:8]}"
            payload = {"type": "limit", "time_in_force": "day", "order_class": "mleg",
                       "qty": str(out["remaining"]), "limit_price": f"{price:.2f}",
                       "client_order_id": cid, "legs": legs_payload}
            logger.info("[%s] Ladder probe: %d @ $%.2f (mid $%.2f, natural $%.2f)",
                        plan.ticker, out["remaining"], price, mid, natural)
            res = self._submit_order_with_idempotency(plan=plan, plan_path=plan_path, run_id=run_id,
                                                      order_payload=payload, client_order_id=cid)
            if res.get("status") != "submitted":
                break                                   # broker refused: the natural path decides
            self._await_fill(res["order_id"], wait_s=ENTRY_LADDER_WAIT_S)
            status, filled, avg = self._order_fill(res["order_id"])
            filled = min(filled, out["remaining"])
            out["summary"]["probes"].append({"price": price, "status": status, "filled": filled,
                                             "order_id": res["order_id"]})
            if filled:
                cost += (avg if avg is not None else price) * filled
                out["remaining"] -= filled
                out["summary"]["filled_qty"] += filled
            if out["remaining"] == 0 or (status != "filled" and status not in _ORDER_TERMINAL_FAIL):
                # All filled — or the cancel was not confirmed: stop here.
                settle()
                if out["remaining"]:
                    logger.warning("[%s] Ladder probe %s not confirmed cancelled (%s) — "
                                   "sending nothing more", plan.ticker, res["order_id"], status)
                else:
                    logger.info("[%s] Ladder filled %d @ avg $%.2f vs natural $%.2f (saved $%.2f)",
                                plan.ticker, qty, out["summary"]["avg_fill"], natural,
                                out["summary"]["saving_usd"])
                out["final"] = {**res, "qty": qty, "limit_price": price, "ladder": out["summary"]}
                return out
        settle()
        return out

    def _submit_order_with_idempotency(
        self, plan: SpreadPlan, plan_path: str, run_id: str,
        order_payload: Dict, client_order_id: str,
    ) -> Dict:
        """
        POST the order with up to ORDER_RETRY_ATTEMPTS attempts, re-using
        the same client_order_id so the broker collapses duplicates.

        Why this matters
        ----------------
        Without an idempotency key, a network blip after Alpaca accepts
        the order — but before we read the 200 response — produces a
        ConnectTimeout / ReadTimeout on our side.  A naive retry then
        submits a SECOND identical spread, doubling exposure.  Alpaca
        treats ``client_order_id`` as a server-side dedup key: a second
        request with the same ID returns the original order instead of
        creating a new one.

        Retry conditions
        ----------------
        We retry only on transient transport errors that DIDN'T produce
        a successful HTTP response — connection timeouts, read timeouts,
        connection reset.  4xx responses (validation, insufficient
        buying power, PDT) are NOT retried — they're permanent at the
        broker level.

        Failure surface
        ---------------
        After all attempts exhaust we return ``status="error"`` with the
        client_order_id and ``retry_attempts`` count so the operator can
        confirm with the broker whether ANY attempt landed (the broker
        UI accepts ``client_order_id`` as a search filter).
        """
        last_error: Optional[str] = None
        last_resp_body = None

        for attempt in range(1, ORDER_RETRY_ATTEMPTS + 1):
            resp_body = None
            try:
                resp = requests.post(
                    f"{self.base_url}/orders",
                    headers=self._headers(),
                    json=order_payload,
                    timeout=ALPACA_TIMEOUT_LONG,
                )

                try:
                    resp_body = resp.json()
                except Exception:  # noqa: skill-34-exempt — broker response body parse fallback; raw text already captured
                    resp_body = resp.text

                # 4xx is permanent at the broker — don't retry.  The
                # broker has already evaluated and rejected the order
                # (validation, buying power, PDT) and a retry will be
                # rejected the same way.  raise_for_status produces a
                # RequestException that we catch in the 4xx branch
                # below (and bail out).
                resp.raise_for_status()

                order_id = (resp_body.get("id", "unknown")
                            if isinstance(resp_body, dict) else "unknown")
                logger.info(
                    "[%s] Order SUBMITTED (attempt %d/%d) — ID: %s "
                    "(client_order_id=%s)",
                    plan.ticker, attempt, ORDER_RETRY_ATTEMPTS,
                    order_id, client_order_id,
                )

                result = {
                    "status": "submitted",
                    "qty": int(order_payload.get("qty") or 0),
                    # Signed as sent (debit > 0); the C1 ladder shadow
                    # compares against it (2026-10-16).
                    "limit_price": _limit_or_none(order_payload.get("limit_price")),
                    "order_id": order_id,
                    "client_order_id": client_order_id,
                    "retry_attempts": attempt,
                    "plan_file": plan_path,
                    "run_id": run_id,
                    "alpaca_response": resp_body,
                }
                self._append_to_plan(plan_path, run_id, {"order_result": result})
                return result

            except requests.RequestException as exc:
                last_error = str(exc)
                last_resp_body = resp_body

                # Pull the broker error detail into the log so the operator
                # can tell apart "Alpaca rejected for buying power" from
                # "the connection timed out".
                if resp_body is not None:
                    logger.error(
                        "[%s] Alpaca response body (attempt %d/%d): %s",
                        plan.ticker, attempt, ORDER_RETRY_ATTEMPTS, resp_body,
                    )
                    last_error += f" | Alpaca detail: {resp_body}"
                elif hasattr(exc, "response") and exc.response is not None:
                    try:
                        detail = exc.response.json()
                        logger.error(
                            "[%s] Alpaca response body (attempt %d/%d): %s",
                            plan.ticker, attempt, ORDER_RETRY_ATTEMPTS, detail,
                        )
                        last_error += f" | Alpaca detail: {detail}"
                    except Exception:  # noqa: skill-34-exempt — broker response body parse fallback; raw text already captured
                        raw = exc.response.text
                        logger.error(
                            "[%s] Alpaca raw response (attempt %d/%d): %s",
                            plan.ticker, attempt, ORDER_RETRY_ATTEMPTS, raw,
                        )
                        last_error += f" | Alpaca raw: {raw}"

                # Permanent-error short-circuit: a 4xx HTTP response means
                # Alpaca evaluated the order and refused it.  Retrying with
                # the same payload (same client_order_id) will not change
                # the answer.  Skip directly to the failure return below.
                resp_obj = getattr(exc, "response", None)
                if resp_obj is not None and 400 <= resp_obj.status_code < 500:
                    logger.error(
                        "[%s] Order rejected by Alpaca (HTTP %d, attempt %d/%d) "
                        "— permanent at broker level, NOT retrying. "
                        "client_order_id=%s",
                        plan.ticker, resp_obj.status_code, attempt,
                        ORDER_RETRY_ATTEMPTS, client_order_id,
                    )
                    break

                # Transient transport error — retry with the SAME
                # client_order_id so any duplicate submission collapses
                # server-side at Alpaca.
                if attempt < ORDER_RETRY_ATTEMPTS:
                    logger.warning(
                        "[%s] Transient order POST failure (attempt %d/%d): "
                        "%s. Retrying in %.1fs with same client_order_id=%s "
                        "(broker will dedupe if it already accepted).",
                        plan.ticker, attempt, ORDER_RETRY_ATTEMPTS,
                        exc, ORDER_RETRY_BACKOFF_S, client_order_id,
                    )
                    time.sleep(ORDER_RETRY_BACKOFF_S)
                    continue

        # All attempts exhausted (or 4xx short-circuit).  Surface a
        # detailed error result so the operator can search Alpaca by
        # client_order_id to confirm whether the order ever landed.
        logger.error(
            "[%s] Order FAILED after %d attempt(s): %s "
            "(client_order_id=%s — search Alpaca to confirm whether ANY "
            "attempt landed)",
            plan.ticker, ORDER_RETRY_ATTEMPTS, last_error, client_order_id,
        )
        # Skill 34: page operator on the error channel. Order submission
        # failures are state-divergence risk: a 4xx is permanent
        # (buying-power, PDT, validation) and a 5xx after exhausting
        # retries needs operator triage via the client_order_id.
        try:
            from trading_agent.exception_monitor import get_global_monitor
            mon = get_global_monitor()
            if mon is not None:
                mon.record(
                    source="executor.submit_order",
                    ticker=plan.ticker,
                    message=(
                        f"Order FAILED after {ORDER_RETRY_ATTEMPTS} "
                        f"attempt(s) on {plan.ticker}: {last_error}. "
                        f"client_order_id={client_order_id} — search "
                        f"Alpaca to confirm whether ANY attempt landed."
                    ),
                )
        except Exception:                                         # noqa: BLE001, skill-34-exempt — monitor wrap; skill 34 §4 never propagate
            pass
        result = {
            "status": "error",
            "error": last_error or "unknown error",
            "client_order_id": client_order_id,
            "retry_attempts": ORDER_RETRY_ATTEMPTS,
            "plan_file": plan_path,
            "run_id": run_id,
        }
        self._append_to_plan(plan_path, run_id, {"order_error": result})
        return result

    def _refresh_limit_price(self, plan: SpreadPlan) -> Optional[float]:
        """
        Fetch live bid/ask for the plan's leg symbols and recalculate
        net credit using the same bid-for-sold / ask-for-bought convention
        used during planning.

        Returns the fresh net credit, or None if the fetch fails.
        """
        if self.data_provider is None:
            return None

        symbols = [leg.symbol for leg in plan.legs]
        quotes = self.data_provider.fetch_option_quotes(symbols)
        if not quotes:
            return None

        # Identify sold vs bought legs and recalculate credit
        total_credit = 0.0
        for leg in plan.legs:
            q = quotes.get(leg.symbol)
            if q is None:
                logger.warning("[%s] No live quote for %s — aborting refresh",
                               plan.ticker, leg.symbol)
                return None
            if leg.action == "sell":
                total_credit += q["bid"]   # receive the bid
            else:
                total_credit -= q["ask"]   # pay the ask

        return round(total_credit, 2)

    # ------------------------------------------------------------------
    # Single-leg open — Wheel CSP / covered call (skill 40 §2.9)
    # ------------------------------------------------------------------

    def execute_single_leg(self, plan: SpreadPlan, *, qty: int = 1,
                           account_balance: float = 0.0,
                           max_leg_spread_cents: float = 0.15,
                           max_leg_spread_pct_mid: float = 0.05) -> Dict:
        """Open one option with a limit order and wait for the fill: sell
        to open (Wheel CSP / covered call) or, since 2026-11-28, buy to
        open (a LEAPS call, skill 67 §6 — the buy side mirrors every step
        toward the ask, and the fill is recorded as a debit).

        Caller (``executor_promote`` / the LEAPS sleeve) has already run
        its own checks (collateral / share coverage / sleeve budget).
        Prices from live quotes: first at mid, then halfway mid→bid, then
        at the bid (buy: →ask, at the ask). The bid attempt runs
        only while the live quote still passes the skill-29 width gate
        (``max_leg_spread_*``, same thresholds as the screener) — on a
        quote that widened after screening, conceding to the bid would
        give away a large share of the premium (2026-09-30: VZ $43P
        0.21/0.36 went unfilled at 0.28 and 0.25 on the paper account).
        Each attempt waits up to ``CLOSE_FILL_WAIT_S`` and is cancelled
        if unfilled. Returns
        ``status="filled"`` only on a confirmed fill — an unfilled day
        order must never be journalled as an open position (the
        expiry reconciler would later book its credit as profit).
        """
        if len(plan.legs) != 1 or plan.legs[0].action not in ("sell", "buy"):
            raise ValueError("execute_single_leg expects exactly one leg")
        leg = plan.legs[0]
        buying = leg.action == "buy"
        verdict = RiskVerdict(
            approved=True, plan=plan, account_balance=account_balance,
            max_allowed_loss=plan.max_loss * qty,
            checks_passed=["leaps sleeve checks" if buying else "wheel promote checks"],
            checks_failed=[],
            summary=f"{plan.strategy_name} single-leg open",
        )
        plan_path, run_id = self._save_plan(plan, verdict)
        if self.dry_run:
            return {"status": "dry_run", "plan_file": plan_path, "run_id": run_id,
                    "plan": plan.to_dict()}

        bid, ask = leg.bid, leg.ask
        if self.data_provider is not None:
            try:
                q = (self.data_provider.fetch_option_quotes([leg.symbol]) or {}).get(leg.symbol)
                if q and float(q.get("bid", 0)) > 0 and float(q.get("ask", 0)) >= float(q["bid"]):
                    bid, ask = float(q["bid"]), float(q["ask"])
            except Exception as exc:                          # noqa: BLE001, skill-34-exempt — stale plan quote is the fallback
                logger.warning("[%s] Live quote refresh failed (%s) — using plan quote",
                               plan.ticker, exc)
        if bid <= 0 or (buying and ask <= 0):
            return {"status": "rejected", "reason": f"no bid for {leg.symbol}",
                    "plan_file": plan_path, "run_id": run_id}
        mid = (bid + ask) / 2
        far = ask if buying else bid                          # the side we concede toward
        prices = [round(mid, 2), round((mid + far) / 2, 2)]
        if _leg_spread_too_wide(bid, ask, max_leg_spread_cents, max_leg_spread_pct_mid):
            logger.warning("[%s] Live quote %.2f/%.2f too wide — skipping the %s attempt",
                           plan.ticker, bid, ask, "ask" if buying else "bid")
        else:
            prices.append(round(far, 2))
        if buying and plan.max_debit:
            prices = [p for p in prices if p <= float(plan.max_debit) + 1e-9]
            if not prices:
                return {"status": "rejected", "plan_file": plan_path, "run_id": run_id,
                        "reason": f"live mid {mid:.2f} above the cap {float(plan.max_debit):.2f}"}
        side, intent = ("buy", "buy_to_open") if buying else ("sell", "sell_to_open")
        last: Dict = {}
        for i, price in enumerate(dict.fromkeys(prices)):     # dedupe, keep order
            cid = f"ta-{run_id[:8]}-{uuid.uuid4().hex[:12]}"
            payload = {
                "symbol": leg.symbol, "qty": str(qty), "side": side,
                "type": "limit", "limit_price": f"{price:.2f}",
                "time_in_force": "day", "position_intent": intent,
                "client_order_id": cid,
            }
            logger.info("[%s] Submitting %s %s %s @ %.2f (attempt %d)",
                        plan.ticker, plan.strategy_name, intent.replace("_", "-"),
                        leg.symbol, price, i + 1)
            last = self._submit_order_with_idempotency(
                plan=plan, plan_path=plan_path, run_id=run_id,
                order_payload=payload, client_order_id=cid)
            if last.get("status") != "submitted":
                return last
            status = self._await_fill(last["order_id"])
            if status == "filled":
                fill = self._order_fill_price(last["order_id"]) or price
                self._record_fill_credit(plan_path, run_id, plan, -fill if buying else fill)
                return {**last, "status": "filled", "limit_price": price,
                        "fill_price": fill, "qty": qty,
                        "plan_file": plan_path, "run_id": run_id}
            if status not in _ORDER_TERMINAL_FAIL:
                return {**last, "status": "unresolved", "order_state": status,
                        "plan_file": plan_path, "run_id": run_id}
        self._mark_run_unfilled(plan_path, run_id)
        return {**last, "status": "unfilled", "plan_file": plan_path, "run_id": run_id}

    def _order_fill_price(self, order_id: str) -> Optional[float]:
        """``filled_avg_price`` of a filled order; None if unavailable."""
        try:
            resp = requests.get(f"{self.base_url}/orders/{order_id}",
                                headers=self._headers(), timeout=ALPACA_TIMEOUT_LONG)
            resp.raise_for_status()
            raw = resp.json().get("filled_avg_price")
            return float(raw) if raw not in (None, "") else None
        except (requests.RequestException, ValueError, TypeError) as exc:
            logger.warning("Fill price lookup for %s failed: %s", order_id, exc)
            return None

    @staticmethod
    def _update_run_trade_plan(plan_path: str, run_id: str, mutate) -> bool:
        """Apply ``mutate(trade_plan_dict)`` to this run's state_history entry
        and write the file atomically (temp+rename). Best-effort: returns
        False on any failure — the broker state is the source of truth."""
        from pathlib import Path
        try:
            fp = Path(plan_path)
            doc = json.loads(fp.read_text())
            entry = next((e for e in reversed(doc.get("state_history", []))
                          if e.get("run_id") == run_id), None)
            if entry is None or not isinstance(entry.get("trade_plan"), dict):
                logger.warning("No trade-plan entry %s in %s to update", run_id, plan_path)
                return False
            mutate(entry["trade_plan"])
            doc["last_updated"] = datetime.now(timezone.utc).isoformat()
            tmp = fp.with_suffix(fp.suffix + ".tmp")
            tmp.write_text(json.dumps(doc, indent=2))
            tmp.replace(fp)
            return True
        except (OSError, ValueError) as exc:
            logger.error("Failed to update trade plan %s run %s: %s", plan_path, run_id, exc)
            return False

    @classmethod
    def _record_fill_credit(cls, plan_path: str, run_id: str, plan: SpreadPlan,
                            fill: float) -> bool:
        """Rewrite the run's trade-plan economics from the actual fill.

        The plan is saved before submission with the *estimated* credit;
        the position monitor reads ``net_credit`` from this entry for the
        50 % profit target. 2026-09-30: VZ $43P filled at 0.21 but the
        monitor used the 0.26 estimate (target $13 instead of $10.50).
        """
        def mutate(tp):
            width = float(tp.get("spread_width") or getattr(plan, "spread_width", 0.0) or 0.0)
            tp["estimated_net_credit"] = tp.get("net_credit")
            tp["net_credit"] = round(fill, 2)
            tp["credit_to_width_ratio"] = round(fill / width, 4) if width else 0.0
            if fill < 0:
                # Debit structure (skill 59): the debit is the max loss.
                tp["max_loss"] = round(-fill * 100, 2)
            elif float(tp.get("max_loss") or 0.0) > 0:
                tp["max_loss"] = round((width - fill) * 100, 2)
        return cls._update_run_trade_plan(plan_path, run_id, mutate)

    @classmethod
    def _mark_run_unfilled(cls, plan_path: str, run_id: str) -> bool:
        """Invalidate a run whose every attempt was cancelled unfilled.

        ``group_into_spreads`` walks entries oldest-first and skips
        ``valid is False``. Without this, an earlier unfilled run for the
        same contract claims the live position's legs with its estimate
        (2026-09-30: VZ run 20260930_135925 shadowed the filled run)."""
        def mutate(tp):
            tp["valid"] = False
            tp["rejection_reason"] = "unfilled: order cancelled / expired with nothing filled"
        return cls._update_run_trade_plan(plan_path, run_id, mutate)

    # ------------------------------------------------------------------
    # Close positions
    # ------------------------------------------------------------------

    def close_spread(self, spread) -> Dict:
        """
        Close an open credit spread.

        Preferred path — one atomic mleg order (``_close_spread_mleg``):
        all legs fill together or not at all, priced from live quotes
        (halfway mid→natural, then natural). On 2026-07-02 the per-leg
        path filled the short but failed the long, turning a ~$135 stop
        into -$837. Skipped when there is no data provider, any leg lacks
        a quote, or leg quantities are unequal (already-partial position).

        Fallback — DELETE /v2/positions/{symbol} for each leg individually.

        Leg ordering — close shorts before longs
        ----------------------------------------
        Alpaca evaluates "is the account uncovered?" between each leg
        DELETE.  If we close the long-call hedge first, the remaining
        short call becomes momentarily *naked*, and Alpaca rejects with
        ``account not eligible to trade uncovered option contracts``
        (or "insufficient buying power for cash-secured put" on a
        put-side leg).

        On 2026-05-06 this produced a flurry of red ERROR lines mid-
        close — the legs eventually closed (the executor retries until
        Alpaca accepts) but the log was noisy and the operator couldn't
        tell at a glance whether the close had succeeded.

        Sorting legs ascending by qty puts shorts (qty<0) first, longs
        (qty>0) last.  Each intermediate state then has *more* longs
        than shorts (or equal), so the account is never naked and
        Alpaca accepts each DELETE on the first try.
        """
        mleg = self._close_spread_mleg(spread)
        if mleg is not None:
            return mleg

        ordered_legs = sorted(
            spread.legs,
            key=lambda leg: getattr(leg, "qty", 0),
        )
        results = []
        closed_now = []
        for leg in ordered_legs:
            res = self._close_single_leg(leg.symbol)
            results.append(res)
            if res.get("status") != "closed":
                continue
            # Wait for this leg's market order to fill before the next
            # DELETE: on 2026-10-14 the QQQ long call was refused ("not
            # eligible to trade uncovered option contracts") because the
            # short buy-back was still working when its DELETE arrived.
            body = res.get("response")
            order_id = body.get("id") if isinstance(body, dict) else None
            closed_now.append({
                "symbol": leg.symbol,
                "qty": int(getattr(leg, "qty", 0) or 0),
                "avg_entry_price": getattr(leg, "avg_entry_price", None),
                "order_id": order_id,
                "fill_price": self._await_leg_fill(order_id) if order_id else None,
            })

        all_ok = all(r.get("status") == "closed" for r in results)
        summary = {
            "action": "close_spread",
            "underlying": spread.underlying,
            "strategy": spread.strategy_name,
            "signal": spread.exit_signal.value,
            "reason": spread.exit_reason,
            "leg_results": results,
            "all_closed": all_ok,
            "close_method": "per_leg",
        }
        summary.update(self._settle_per_leg_close(spread, closed_now, all_ok))

        if all_ok:
            logger.info("[%s] Spread CLOSED successfully (%s)",
                        spread.underlying, spread.exit_signal.value)
        else:
            logger.warning("[%s] Spread close PARTIAL — some legs failed",
                           spread.underlying)

        return summary

    # ── Leg-by-leg close ledger (skill 17 §4) ─────────────────────────
    # Legs closed in a cycle that did not close the whole spread are kept
    # in ``partial_close_legs.json`` so the cycle that closes the rest can
    # book the realized P&L of every leg, not only the last ones.

    def _partial_ledger_path(self):
        from pathlib import Path
        return Path(self.trade_plan_dir) / "partial_close_legs.json"

    def _load_partial_ledger(self) -> Dict:
        try:
            data = json.loads(self._partial_ledger_path().read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_partial_ledger(self, data: Dict) -> None:
        fp = self._partial_ledger_path()
        try:
            fp.parent.mkdir(parents=True, exist_ok=True)
            tmp = fp.with_suffix(fp.suffix + ".tmp")
            tmp.write_text(json.dumps(data, indent=2))
            tmp.replace(fp)
        except OSError as exc:
            logger.warning("Could not write %s: %s", fp, exc)

    @staticmethod
    def _partial_key(spread) -> str:
        return f"{spread.underlying}|{getattr(spread, 'expiration', '') or ''}"

    def _settle_per_leg_close(self, spread, closed_now: List[Dict],
                              all_ok: bool) -> Dict:
        """Ledger bookkeeping for a per-leg close. On a partial close,
        remember the legs that did close. On the close that finishes the
        spread, add the legs closed in earlier cycles and return
        ``realized_pl`` over all of them (absent when any fill or entry
        price is unknown — the caller then keeps the signal mark)."""
        key = self._partial_key(spread)
        ledger = self._load_partial_ledger()
        current = {getattr(leg, "symbol", None) for leg in spread.legs}
        cutoff = (datetime.now(timezone.utc)
                  - timedelta(days=PARTIAL_LEDGER_MAX_AGE_DAYS)).isoformat()
        earlier = [leg for leg in ledger.get(key, [])
                   if leg.get("symbol") not in current
                   and str(leg.get("closed_at", "")) >= cutoff]
        now = datetime.now(timezone.utc).isoformat()
        for leg in closed_now:
            leg["closed_at"] = now
        if not all_ok:
            if closed_now:
                ledger[key] = earlier + closed_now
                self._save_partial_ledger(ledger)
            return {}
        for leg in earlier:
            if leg.get("fill_price") is None and leg.get("order_id"):
                leg["fill_price"] = self._order_fill_price(leg["order_id"])
        if key in ledger:
            ledger.pop(key)
            self._save_partial_ledger(ledger)
        realized = legs_realized_pl(earlier + closed_now)
        out: Dict = {"closed_legs": earlier + closed_now}
        if realized is not None:
            out["realized_pl"] = realized
        return out

    def _await_leg_fill(self, order_id: str) -> Optional[float]:
        """Poll a per-leg market close until it fills; return its fill
        price, or None after ``CLOSE_FILL_WAIT_S`` (never cancels — the
        position DELETE is a market order that should fill)."""
        url = f"{self.base_url}/orders/{order_id}"
        deadline = time.monotonic() + CLOSE_FILL_WAIT_S
        while True:
            try:
                resp = requests.get(url, headers=self._headers(),
                                    timeout=ALPACA_TIMEOUT_LONG)
                resp.raise_for_status()
                body = resp.json()
                if body.get("status") == "filled":
                    raw = body.get("filled_avg_price")
                    return float(raw) if raw not in (None, "") else None
                if body.get("status") in _ORDER_TERMINAL_FAIL:
                    return None
            except (requests.RequestException, ValueError, TypeError) as exc:
                logger.debug("Leg close order %s poll failed: %s", order_id, exc)
            if time.monotonic() >= deadline:
                return None
            time.sleep(CLOSE_POLL_INTERVAL_S)

    def close_spread_atomic(self, spread) -> Optional[Dict]:
        """Close with the atomic mleg order only — never the per-leg
        fallback. The operator close CLI (skill 63) uses this so a
        manual close can never leg out; ``None`` means nothing filled
        and the position is unchanged."""
        return self._close_spread_mleg(spread)

    def _close_spread_mleg(self, spread) -> Optional[Dict]:
        """Close all legs with one mleg limit order. Returns the
        ``close_spread`` summary on a full fill, or None to fall back to
        the per-leg path (no quotes, unequal qty, or no fill after both
        price attempts). A partially-filled qty is safe to fall back on:
        mleg fills keep every leg at equal remaining qty, and DELETE
        closes whatever remains.
        """
        legs = list(getattr(spread, "legs", []) or [])
        if self.data_provider is None or not legs:
            return None
        qtys = {abs(int(getattr(leg, "qty", 0) or 0)) for leg in legs}
        if len(qtys) != 1 or 0 in qtys:
            logger.warning("[%s] Unequal leg qty %s — skipping atomic close",
                           spread.underlying, sorted(qtys))
            return None
        qty = qtys.pop()

        try:
            quotes = self.data_provider.fetch_option_quotes(
                [leg.symbol for leg in legs]) or {}
        except Exception as exc:                                  # noqa: BLE001, skill-34-exempt — quote miss falls back to per-leg close
            logger.warning("[%s] Close quote fetch failed (%s) — per-leg close",
                           spread.underlying, exc)
            return None

        priced = close_order_prices(legs, quotes)
        if priced is None:
            logger.warning("[%s] No usable quote for every leg — per-leg close",
                           spread.underlying)
            return None
        mid, natural, legs_payload = priced

        # Alpaca sign convention: positive limit_price = net debit.
        attempts = [("mleg_improved", round((mid + natural) / 2, 2)),
                    ("mleg_natural", round(natural, 2))]
        floor = getattr(spread, "close_min_profit", None)
        if floor is not None:
            attempts = self._close_ladder_attempts(spread, legs, qty, mid, natural, float(floor))
            if not attempts:
                return self._close_deferred(spread, legs, mid, natural, None)
        elif _is_debit_stop(spread):
            attempts = stop_ladder_attempts(mid, natural)
        for method, price in attempts:
            if method == "mleg_natural" and price == attempts[0][1]:
                continue         # natural == improved; nothing new to try
            order = self._submit_close_order(spread, legs_payload, qty, price)
            if order is None:
                continue
            status = self._await_fill(order["id"], wait_s=_close_wait(spread))
            if status == "filled":
                fill_debit = self._order_fill_price(order["id"])
                if fill_debit is None:
                    fill_debit = price
                elif price < 0 < fill_debit:
                    # Net-credit close (a debit spread or calendar, skill
                    # 59): keep the signed convention realized_pl uses.
                    fill_debit = -fill_debit
                realized = realized_pl_from_close(legs, fill_debit)
                logger.info("[%s] Spread CLOSED atomically (%s) %s @ %.2f debit "
                            "(fill %.2f, realized %s)",
                            spread.underlying, spread.exit_signal.value,
                            method, price, fill_debit,
                            "n/a" if realized is None else f"${realized:.2f}")
                return {
                    "action": "close_spread",
                    "underlying": spread.underlying,
                    "strategy": spread.strategy_name,
                    "signal": spread.exit_signal.value,
                    "reason": spread.exit_reason,
                    "leg_results": [{"status": "closed", "symbol": leg.symbol,
                                     "order_id": order["id"]} for leg in legs],
                    "all_closed": True,
                    "close_method": method,
                    "limit_price": price,
                    "mid_debit": round(mid, 4),
                    "natural_debit": round(natural, 4),
                    "fill_debit": fill_debit,
                    "realized_pl": realized,
                }
            if status not in _ORDER_TERMINAL_FAIL:
                # Cancel unconfirmed — the order may still be live. Any
                # further close (another mleg or per-leg DELETE) could
                # double-close and open a reversed position. Stop here;
                # the agent journals close_failed and retries next cycle.
                logger.error("[%s] Atomic close order %s in state %r after "
                             "cancel — NOT falling back to avoid a double "
                             "close", spread.underlying, order["id"], status)
                return {
                    "action": "close_spread",
                    "underlying": spread.underlying,
                    "strategy": spread.strategy_name,
                    "signal": spread.exit_signal.value,
                    "reason": spread.exit_reason,
                    "leg_results": [{"status": "unresolved", "symbol": leg.symbol,
                                     "order_id": order["id"]} for leg in legs],
                    "all_closed": False,
                    "close_method": "mleg_unresolved",
                    "limit_price": price,
                }
        if floor is not None:
            return self._close_deferred(spread, legs, mid, natural, attempts[-1][1])
        logger.warning("[%s] Atomic close unfilled at improved and natural "
                       "prices — falling back to per-leg close",
                       spread.underlying)
        return None

    def _close_ladder_attempts(self, spread, legs, qty: int, mid: float, natural: float,
                               min_profit: float) -> List[Tuple[str, float]]:
        """Mid-first close ladder for a mid-judged debit profit exit (skill
        59 §4, 2026-11-06): ``debit_ladder_steps`` prices from mid toward
        natural, none worse than the price that still realizes
        ``min_profit``. Empty when even mid misses it."""
        from trading_agent.debit_ladder import ladder_prices
        entry = realized_pl_from_close(legs, 0.0)          # = entry credit × 100 × qty
        if entry is None or qty <= 0:
            return [("mleg_natural", round(natural, 2))]
        worst = (entry - min_profit) / (100.0 * qty)       # highest close debit allowed
        top = min(natural, worst)
        if top < mid - 1e-9:
            return []
        prices = ladder_prices(mid, top, max(2, int(self.debit_ladder_steps)))
        if natural <= worst + 1e-9:
            # ladder_prices rounds its top down — for a close that asks a
            # cent more than natural; round natural toward the fill, capped
            # at the floor's price.
            prices[-1] = max(prices[-1], min(_cent_up(natural), math.floor(round(worst * 100, 6)) / 100))
        return [(f"mleg_ladder_{i}", p) for i, p in enumerate(prices)]

    @staticmethod
    def _close_deferred(spread, legs, mid: float, natural: float,
                        last_price: Optional[float]) -> Dict:
        """Result of a ladder close that filled nothing: the position is
        untouched and stays open (no per-leg fallback — a profit exit is
        never urgent)."""
        logger.info("[%s] Ladder close unfilled (mid %.2f, natural %.2f, last %s) — "
                    "holding for the next cycle", spread.underlying, mid, natural,
                    "n/a" if last_price is None else f"{last_price:.2f}")
        return {
            "action": "close_spread",
            "underlying": spread.underlying,
            "strategy": spread.strategy_name,
            "signal": spread.exit_signal.value,
            "reason": spread.exit_reason,
            "leg_results": [{"status": "open", "symbol": leg.symbol} for leg in legs],
            "all_closed": False,
            "deferred": True,
            "close_method": "mleg_ladder_unfilled",
            "limit_price": last_price,
            "mid_debit": round(mid, 4),
            "natural_debit": round(natural, 4),
        }

    def _submit_close_order(self, spread, legs_payload, qty: int,
                            price: float) -> Optional[Dict]:
        if len(legs_payload) == 1:
            # Single-leg (Wheel CSP / covered call / LEAPS call): plain limit
            # order — Alpaca's mleg class needs ≥ 2 legs. A plain order's
            # limit is always positive: the mleg sign convention (negative =
            # net credit) made a long leg's sell-to-close "-3.76", rejected
            # with HTTP 422 (2026-11-25, the legged-out 708 call).
            leg = legs_payload[0]
            payload = {
                "symbol": leg["symbol"],
                "qty": str(qty),
                "side": leg["side"],
                "type": "limit",
                "limit_price": f"{abs(price):.2f}",
                "time_in_force": "day",
                "position_intent": leg["position_intent"],
                "client_order_id": f"ta-close-{uuid.uuid4().hex[:12]}",
            }
        else:
            payload = {
                "type": "limit",
                "time_in_force": "day",
                "order_class": "mleg",
                "qty": str(qty),
                "limit_price": f"{price:.2f}",
                "client_order_id": f"ta-close-{uuid.uuid4().hex[:12]}",
                "legs": legs_payload,
            }
        try:
            resp = requests.post(f"{self.base_url}/orders", headers=self._headers(),
                                 json=payload, timeout=ALPACA_TIMEOUT_LONG)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning("[%s] Atomic close order rejected @ %.2f: %s",
                           spread.underlying, price, exc)
            return None

    def _await_fill(self, order_id: str, wait_s: Optional[float] = None) -> str:
        """Poll until filled / terminal / timeout (``wait_s``, default
        ``CLOSE_FILL_WAIT_S`` read at call time). On timeout, cancel and
        return the post-cancel status — a fill can race the cancel."""
        url = f"{self.base_url}/orders/{order_id}"
        deadline = time.monotonic() + (CLOSE_FILL_WAIT_S if wait_s is None else wait_s)
        status = "unknown"
        while True:
            try:
                resp = requests.get(url, headers=self._headers(),
                                    timeout=ALPACA_TIMEOUT_LONG)
                resp.raise_for_status()
                status = str(resp.json().get("status", "unknown"))
            except (requests.RequestException, ValueError) as exc:
                logger.debug("Close order %s poll failed: %s", order_id, exc)
            if status == "filled" or status in _ORDER_TERMINAL_FAIL:
                return status
            if time.monotonic() >= deadline:
                break
            time.sleep(CLOSE_POLL_INTERVAL_S)
        try:
            requests.delete(url, headers=self._headers(), timeout=ALPACA_TIMEOUT_LONG)
            resp = requests.get(url, headers=self._headers(),
                                timeout=ALPACA_TIMEOUT_LONG)
            resp.raise_for_status()
            status = str(resp.json().get("status", "unknown"))
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Close order %s cancel/check failed: %s", order_id, exc)
        return status

    def roll_position_defensive(self, spread, new_verdict: "RiskVerdict") -> Dict:
        """Atomic defensive roll: close + open in one operation.

        Skill 31 §3 — sequence the two halves so the position is never
        doubled (would happen on open-then-close) and so an open
        failure leaves the account flat-but-recoverable (would be
        doubled-naked on open-then-close failure).

        Sequence:

          1. ``close_spread(spread)`` — sorted-by-qty leg DELETEs.
             Same machinery that fires on PROFIT_TARGET / STOP_LOSS.
          2. If ``all_closed`` is False, abort — the open half is
             skipped so we don't pile a new spread on top of a
             stuck-partial close. The next cycle's STRIKE_PROXIMITY
             re-evaluation will retry the close on its own.
          3. ``execute(new_verdict)`` — standard live-or-dry-run order
             submission.
          4. If the open fails after a clean close, log ``CRITICAL``
             — position is flat (no exposure), but the operator must
             know a roll was attempted and the new spread never
             entered.

        Returns a dict with three blocks:

          * ``status`` ∈ {"roll_completed", "roll_close_failed",
                          "roll_open_failed", "roll_dry_run"}
          * ``close_result`` — verbatim ``close_spread`` return value
          * ``open_result`` — verbatim ``execute`` return value (or
                              ``None`` if the close failed and the
                              open was never attempted)
        """
        underlying = getattr(spread, "underlying", "?")
        logger.info("[%s] Defensive-roll START — closing threatened spread "
                    "before opening replacement", underlying)

        close_result = self.close_spread(spread)
        if not close_result.get("all_closed"):
            logger.warning(
                "[%s] Defensive-roll aborted — close half PARTIAL; "
                "refusing to open replacement on top of stuck legs",
                underlying,
            )
            return {
                "status": "roll_close_failed",
                "close_result": close_result,
                "open_result": None,
            }

        # Close succeeded. Open the replacement spread via the same
        # live-or-dry-run execute() path so the new position lands in
        # the same trade_plans/ directory and is journalled identically
        # to an organic open.
        try:
            open_result = self.execute(new_verdict)
        except Exception as exc:                                  # noqa: BLE001
            # Open submission crashed — close already filled, so we
            # are FLAT (not doubled or naked). The operator must be
            # alerted so they can decide whether to re-open manually.
            logger.critical(
                "[%s] Defensive-roll: CLOSE FILLED but OPEN CRASHED — "
                "position is FLAT, no replacement entered. "
                "Investigate executor logs for the underlying cause: %s",
                underlying, exc,
            )
            # Skill 34: page operator on the error channel. FLAT-after-
            # roll is operationally serious — they need to decide whether
            # to re-open manually before the next session opens.
            try:
                from trading_agent.exception_monitor import get_global_monitor
                mon = get_global_monitor()
                if mon is not None:
                    mon.record(
                        source="executor.defensive_roll_open",
                        exc=exc,
                        ticker=underlying,
                        message=(
                            f"Defensive-roll: CLOSE FILLED but OPEN "
                            f"CRASHED on {underlying} — position is FLAT, "
                            f"no replacement entered. {exc}"
                        ),
                    )
            except Exception:                                     # noqa: BLE001, skill-34-exempt — monitor wrap; skill 34 §4 never propagate
                pass
            return {
                "status": "roll_open_failed",
                "close_result": close_result,
                "open_result": {"status": "error", "reason": str(exc)},
            }

        open_status = open_result.get("status")
        if open_status in ("submitted", "dry_run"):
            logger.info("[%s] Defensive-roll COMPLETE — close + %s",
                        underlying, open_status)
            return {
                "status": ("roll_dry_run" if open_status == "dry_run"
                           else "roll_completed"),
                "close_result": close_result,
                "open_result": open_result,
            }

        # Open returned rejected / error — same CRITICAL recovery path
        # as the exception branch above.
        logger.critical(
            "[%s] Defensive-roll: CLOSE FILLED but OPEN returned %r — "
            "position is FLAT. Reason: %s",
            underlying, open_status, open_result.get("reason"),
        )
        return {
            "status": "roll_open_failed",
            "close_result": close_result,
            "open_result": open_result,
        }

    def _close_single_leg(self, symbol: str) -> Dict:
        """DELETE /v2/positions/{symbol} — close a single option leg."""
        url = f"{self.base_url}/positions/{symbol}"
        resp_body = None
        try:
            resp = requests.delete(url, headers=self._headers(), timeout=ALPACA_TIMEOUT_LONG)
            try:
                resp_body = resp.json()
            except Exception:  # noqa: skill-34-exempt — broker close response body parse fallback; raw text already captured
                resp_body = resp.text
            resp.raise_for_status()
            logger.info("Closed position: %s", symbol)
            return {"status": "closed", "symbol": symbol, "response": resp_body}

        except requests.RequestException as exc:
            error_msg = str(exc)
            if resp_body is not None:
                logger.error("Close %s response: %s", symbol, resp_body)
                error_msg += f" | Detail: {resp_body}"
            logger.error("Failed to close position %s: %s", symbol, error_msg)
            # Skill 34: page operator on the error channel. A failed
            # close can leave the position past profit-target / stop /
            # expiration — operator needs to know within minutes, not
            # at EOD.
            try:
                from trading_agent.exception_monitor import get_global_monitor
                mon = get_global_monitor()
                if mon is not None:
                    mon.record(
                        source="executor.close_position",
                        exc=exc,
                        ticker=symbol,
                        message=(
                            f"Close failed on {symbol}: {error_msg}. "
                            f"Position remains open at broker — manual "
                            f"intervention may be required."
                        ),
                    )
            except Exception:                                     # noqa: BLE001, skill-34-exempt — monitor wrap; skill 34 §4 never propagate
                pass
            return {"status": "error", "symbol": symbol, "error": error_msg}

    # ------------------------------------------------------------------
    # Plan file management  — single persistent file per ticker
    # ------------------------------------------------------------------

    def _save_plan(self, plan: SpreadPlan,
                   verdict: RiskVerdict) -> tuple[str, str]:
        """
        Persist the trade plan + risk verdict to a single per-ticker file.

        Returns
        -------
        (filepath, run_id)
        """
        now = datetime.now(timezone.utc)
        run_id = now.strftime("%Y%m%d_%H%M%S")
        ts = now.isoformat()

        filepath = os.path.join(self.trade_plan_dir,
                                f"trade_plan_{plan.ticker}.json")

        # Load existing file or initialise fresh
        try:
            with open(filepath) as fh:
                persistent = json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError):
            persistent = {
                "ticker": plan.ticker,
                "created": ts,
                "state_history": [],
            }

        entry = {
            "run_id": run_id,
            "timestamp": ts,
            "trade_plan": plan.to_dict(),
            "risk_verdict": {
                "approved": verdict.approved,
                "account_balance": verdict.account_balance,
                "max_allowed_loss": verdict.max_allowed_loss,
                "checks_passed": verdict.checks_passed,
                "checks_failed": verdict.checks_failed,
                "summary": verdict.summary,
            },
            "mode": "dry_run" if self.dry_run else "live",
        }

        persistent["last_updated"] = ts
        persistent["state_history"].append(entry)

        persistent["state_history"] = trim_plan_history(
            persistent["state_history"], now.date())

        with open(filepath, "w") as fh:
            json.dump(persistent, fh, indent=2)

        logger.info("Trade plan saved to %s (run_id=%s, history=%d)",
                    filepath, run_id, len(persistent["state_history"]))

        # Auto-generate companion HTML report
        try:
            from trading_agent.trade_plan_report import generate_report
            html_path = generate_report(filepath)
            logger.debug("HTML report updated: %s", html_path)
        except Exception as exc:  # noqa: skill-34-exempt — trade-plan-report HTML generation is cosmetic; trade itself complete
            logger.debug("HTML report generation skipped: %s", exc)

        return filepath, run_id

    def _append_to_plan(self, filepath: str, run_id: str, data: Dict) -> None:
        """
        Merge *data* into the state_history entry matching *run_id*.
        Falls back to updating the last entry if run_id is not found.
        """
        try:
            with open(filepath) as fh:
                persistent = json.load(fh)

            history = persistent.get("state_history", [])
            target = next(
                (e for e in reversed(history) if e.get("run_id") == run_id),
                history[-1] if history else None,
            )
            if target is not None:
                target.update(data)

            persistent["last_updated"] = datetime.now(timezone.utc).isoformat()

            with open(filepath, "w") as fh:
                json.dump(persistent, fh, indent=2)

        except Exception as exc:  # noqa: skill-34-exempt — plan file update is best-effort; trade outcome already journaled
            logger.error("Failed to update plan file %s: %s", filepath, exc)
