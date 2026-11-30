"""LEAPS sleeve — trade the quality-at-lows turns (skill 67 §6, 2026-11-28).

The quality-at-lows scan (``quality_lows``) finds strong companies — and,
price-only, broad / sector ETFs — near a 52-week low and follows them
through a base to a confirmed turn. This module turns those rows into
positions, once a day in the scan's own timer (15:40 ET):

* entry — a ``turn`` / ``confirmed`` row (not sector-capped, no earnings
  inside the blackout, not labelled "fundamental" by the news read) buys a
  deep ITM LEAPS call (Δ ≈ 0.75, 9–18 months) when one contract fits
  ``leaps_sleeve_leaps_pct`` of equity, else the call debit spread (up to
  the 52-week high, or the widest that fits) within
  ``leaps_sleeve_spread_pct``; at most ``leaps_sleeve_max_positions`` open
  and ``leaps_sleeve_max_total_pct`` of equity in premium;
* exits — on the underlying close: 8 % below the base low (stop), the
  option inside 60 DTE (spread 30), a year held, or a spread worth ≥ 90 %
  of its width. No fixed profit target: on real SPY / QQQ / IWM chains
  (2008–2025, research_credit_vol.md §13) a +50 % premium target made a
  mean +4 % per trade against +34 % held with the stop.

The cycle monitor holds these positions (``SLEEVE_PLAYBOOK``) and the
spread agent's total-risk budget leaves them out; this sleeve has its own.
State (the stop and entry data per position) is a temp + rename JSON file.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from trading_agent.telegram_notifier import leg_strikes

logger = logging.getLogger(__name__)

PLAYBOOK = "quality_lows"            # == position_monitor.SLEEVE_PLAYBOOK
STATE_PATH = Path(os.environ.get("TRADING_AGENT_LEAPS_SLEEVE", "trade_journal/leaps_sleeve_state.json"))
LEAPS = "leaps_call"
SPREADS = ("call_debit_spread", "call_debit_spread_fit_alt", "call_debit_spread_fit")


@dataclass(frozen=True)
class SleeveExits:
    stop_below_base: float = 0.08     # = QualityLowsConfig.stop_below_base
    leaps_exit_dte: int = 60          # theta speeds up inside ~2 months
    spread_exit_dte: int = 30
    max_hold_days: int = 365
    spread_take_pct_of_width: float = 0.90   # little left to earn above this
    reentry_cooldown_days: int = 30   # after a sleeve exit, the ticker waits


DEFAULT_EXITS = SleeveExits()


def _exit_line(kind: str, stop: float, ex: SleeveExits = DEFAULT_EXITS) -> str:
    """The exit plan for the position-opened alert (skill 32 §3.6)."""
    if kind == LEAPS:
        return (f"close below ${stop:,.2f} · ≤ {ex.leaps_exit_dte} DTE · "
                f"{ex.max_hold_days} days held · no profit target")
    return (f"close below ${stop:,.2f} · {ex.spread_take_pct_of_width:.0%} of width · "
            f"≤ {ex.spread_exit_dte} DTE · {ex.max_hold_days} days held")


@dataclass
class SleevePosition:
    ticker: str
    structure: str                    # "leaps_call" | one of SPREADS
    symbols: List[str]
    contracts: int
    cost: float                       # total debit paid, $
    entry_date: str
    expiration: str
    stop: float                       # underlying close that exits
    width: float = 0.0                # spread width ($ per share); 0 for LEAPS
    entry_spot: float = 0.0
    run_id: str = ""
    stage: str = ""


@dataclass
class SleeveState:
    positions: Dict[str, SleevePosition]
    exits: Dict[str, str]             # ticker → ISO date of the last sleeve exit


def load_state(path: Optional[Path] = None) -> SleeveState:
    """A missing file is an empty sleeve; an unreadable one raises — the
    stops live here, so it must not silently start over."""
    p = path or STATE_PATH
    try:
        raw = json.loads(p.read_text())
    except FileNotFoundError:
        return SleeveState({}, {})
    except (OSError, ValueError) as exc:
        logger.error("LEAPS sleeve state unreadable (%s) — fix %s before the next run", exc, p)
        raise
    return SleeveState({k: SleevePosition(**v) for k, v in (raw.get("positions") or {}).items()},
                       dict(raw.get("exits") or {}))


def save_state(state: SleeveState, path: Optional[Path] = None) -> None:
    p = path or STATE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps({"positions": {k: asdict(v) for k, v in state.positions.items()},
                               "exits": state.exits}, indent=1))
    tmp.replace(p)


def cooling(state: SleeveState, today: date, cfg: SleeveExits = None) -> set:
    cfg = cfg or DEFAULT_EXITS
    return {t for t, d in state.exits.items()
            if (today - date.fromisoformat(d)).days < cfg.reentry_cooldown_days}


# ── Pure decisions ────────────────────────────────────────────────────

def candidates(rows: List[Dict[str, Any]], held: set) -> List[Dict[str, Any]]:
    """Today's tradeable rows, confirmed before turn, strongest revisions first."""
    out = []
    for r in rows:
        llm = (r.get("llm_cause") or {}).get("label") if isinstance(r.get("llm_cause"), dict) else None
        if (r.get("stage") in ("turn", "confirmed") and not r.get("sector_capped")
                and r.get("structure") not in (None, "wait_earnings")
                and llm != "fundamental" and r.get("ticker") not in held and r.get("quotes")):
            out.append(r)
    rank = {"confirmed": 0, "turn": 1}
    return sorted(out, key=lambda r: (rank[r["stage"]],
                                      -((r.get("estimates") or {}).get("eps_next_year_rev_30d_pct") or 0.0),
                                      r["ticker"]))


def pick(row: Dict[str, Any], equity: float, leaps_pct: float, spread_pct: float,
         room: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The structure to buy and its contract count, or None. LEAPS first
    unless the scan chose the spread (implied vol rich vs realized); each
    budget is also capped by ``room`` (what is left of the sleeve total)."""
    quotes = row.get("quotes") or {}

    def sized(kind, pct):
        q = quotes.get(kind) or {}
        cost = float(q.get("cost_per_contract") or 0.0)
        if cost <= 0 or not q.get("legs"):
            return None
        if kind != LEAPS and float(q.get("reward_risk") or 0.0) < 1.0:
            return None
        budget = equity * pct if room is None else min(equity * pct, room)
        n = int(budget // cost)
        return {"kind": kind, "quote": q, "contracts": n, "cost": round(n * cost, 2)} if n >= 1 else None

    order = ([LEAPS] + list(SPREADS)) if row.get("structure") == LEAPS else (list(SPREADS) + [LEAPS])
    for kind in order:
        got = sized(kind, leaps_pct if kind == LEAPS else spread_pct)
        if got:
            return got
    return None


def exit_reason(pos: SleevePosition, close: Optional[float], today: date,
                spread_value: Optional[float] = None,
                cfg: SleeveExits = DEFAULT_EXITS) -> Optional[str]:
    """Why ``pos`` closes today, or None. ``spread_value`` is the spread's
    mark per share (None when unknown)."""
    if close is not None and close <= pos.stop:
        return f"stop: close {close:.2f} ≤ {pos.stop:.2f} (base low − {cfg.stop_below_base:.0%})"
    dte = (date.fromisoformat(pos.expiration) - today).days
    limit = cfg.leaps_exit_dte if pos.structure == LEAPS else cfg.spread_exit_dte
    if dte <= limit:
        return f"dte: {dte} days to expiry ≤ {limit}"
    held = (today - date.fromisoformat(pos.entry_date)).days
    if held >= cfg.max_hold_days:
        return f"time: held {held} days"
    if pos.width and spread_value is not None and spread_value >= cfg.spread_take_pct_of_width * pos.width:
        return f"near max: spread {spread_value:.2f} ≥ {cfg.spread_take_pct_of_width:.0%} of the {pos.width:g} width"
    return None


def build_plan(row: Dict[str, Any], choice: Dict[str, Any]):
    """SpreadPlan for the executor: one buy leg (LEAPS) or buy / sell calls."""
    from trading_agent.debit_policy import KIND_TO_STRATEGY
    from trading_agent.strategy import SpreadLeg, SpreadPlan
    q, kind = choice["quote"], choice["kind"]
    legs = []
    for i, lg in enumerate(q["legs"]):
        bid, ask = float(lg["bid"]), float(lg["ask"])
        legs.append(SpreadLeg(symbol=lg["symbol"], strike=float(lg["strike"]),
                              action="buy" if i == 0 else "sell", option_type="call",
                              delta=float(lg.get("delta") or 0.0), theta=0.0,
                              bid=bid, ask=ask, mid=round((bid + ask) / 2, 4)))
    per = float(q["cost_per_contract"]) / 100
    width = float(q.get("width") or 0.0)
    pf = row["price"]
    name = "Long Call" if kind == LEAPS else KIND_TO_STRATEGY["call_debit"]
    reasoning = (f"LEAPS sleeve {row['stage']} off the 52-week low: {row['ticker']} {pf['close']:.2f}, "
                 f"base low {pf['base_low']:.2f}, 52w {pf['low_52w']:.2f}–{pf['high_52w']:.2f}; "
                 f"{'price-only ETF' if row.get('cause') == 'etf' else 'fundamentals intact'}; "
                 f"{name} exp {q['expiration']} at ${per:.2f}.")
    return SpreadPlan(
        ticker=row["ticker"], strategy_name=name, regime="quality_lows", legs=legs,
        spread_width=width, net_credit=-per, max_loss=round(per * 100, 2),
        credit_to_width_ratio=round(-per / width, 4) if width else 0.0,
        expiration=q["expiration"], reasoning=reasoning,
        max_debit=round(per * 1.02 + 0.005, 2), playbook=PLAYBOOK)


# ── The daily pass ────────────────────────────────────────────────────

@dataclass
class Deps:
    """I/O seams; tests replace them."""
    preset: Any
    executor: Any                     # OrderExecutor (execute / execute_single_leg / close_spread*)
    monitor: Any                      # PositionMonitor (fetch_open_positions / group_into_spreads)
    load_plans: Callable[[], List[Dict[str, Any]]]
    equity: Callable[[], Optional[float]]
    market_open: Callable[[], bool]
    halted: Callable[[], bool]
    log_signal: Callable[..., None]   # JournalKB.log_signal
    notify_open: Callable[..., Any] = lambda **kw: None
    notify_close: Callable[..., Any] = lambda **kw: None
    risk_manager: Optional[Callable[[float], Any]] = None   # pct → RiskManager
    close: Callable[[str], Optional[float]] = lambda t: None  # last close when the scan has no row


def run(rows: List[Dict[str, Any]], deps: Deps, today: Optional[date] = None,
        state_path: Optional[Path] = None, cfg: SleeveExits = DEFAULT_EXITS) -> Dict[str, Any]:
    """Exits first, then entries. Returns what happened, for the log."""
    pre = deps.preset
    out: Dict[str, Any] = {"exits": [], "entries": [], "skipped": []}
    if str(getattr(pre, "leaps_sleeve_mode", "off")) != "live":
        return out
    today = today or date.today()
    if not deps.market_open():
        logger.info("LEAPS sleeve: market closed — no orders (exits retry tomorrow)")
        out["skipped"].append("market closed")
        return out
    positions = deps.monitor.fetch_open_positions()
    if positions is None:
        logger.warning("LEAPS sleeve: broker positions unavailable — skipping")
        out["skipped"].append("positions unavailable")
        return out
    st = load_state(state_path)
    state = st.positions
    spreads = {s.underlying: s for s in deps.monitor.group_into_spreads(positions, deps.load_plans())
               if getattr(s, "playbook", "") == PLAYBOOK}
    closes = {r["ticker"]: (r.get("price") or {}).get("close") for r in rows}
    _manage(st, spreads, closes, deps, today, cfg, out)
    save_state(st, state_path)
    _enter(rows, st, deps, today, out, cfg)
    save_state(st, state_path)
    return out


def _manage(st: SleeveState, spreads, closes, deps, today, cfg, out) -> None:
    from trading_agent.position_monitor import ExitSignal
    state = st.positions
    for tk, pos in list(state.items()):
        sp = spreads.get(tk)
        if sp is None:
            logger.warning("LEAPS sleeve: %s %s no longer held at the broker — dropping it", tk, pos.symbols)
            deps.log_signal(ticker=tk, action="sleeve_position_missing", price=0.0,
                            raw_signal={"playbook": PLAYBOOK, **asdict(pos)})
            del state[tk]
            continue
        close = closes.get(tk)
        if close is None:
            close = deps.close(tk)
        value = None
        if pos.width:
            mv = sum(float(getattr(l, "market_value", 0.0) or 0.0) for l in sp.legs)
            value = mv / (100 * max(1, pos.contracts))
        why = exit_reason(pos, close, today, value, cfg)
        if why is None:
            continue
        kind = why.split(":")[0]
        sp.exit_signal = {"stop": ExitSignal.STOP_LOSS, "near max": ExitSignal.PROFIT_TARGET}.get(
            kind, ExitSignal.DTE_SAFETY)
        sp.exit_reason = f"LEAPS sleeve {why}"
        res = deps.executor.close_spread_atomic(sp)
        if res is None and kind in ("stop", "dte"):
            res = deps.executor.close_spread(sp)        # must go: per-leg fallback
        if not (isinstance(res, dict) and res.get("all_closed")):
            logger.warning("LEAPS sleeve: %s close not filled (%s) — retry tomorrow", tk, why)
            out["exits"].append({"ticker": tk, "reason": why, "status": "unfilled"})
            continue
        realized = res.get("realized_pl")
        if realized is None:
            realized = round(sp.net_unrealized_pl, 2)
        deps.log_signal(
            ticker=tk, action="closed", price=float(close or 0.0),
            exec_status=f"closed_{sp.exit_signal.value}",
            notes=f"closed: {sp.strategy_name}, P&L=${realized:.2f}, {sp.exit_signal.value}",
            raw_signal={"strategy": sp.strategy_name, "exit_signal": sp.exit_signal.value,
                        "exit_reason": sp.exit_reason, "net_unrealized_pl": realized,
                        "original_credit": -pos.cost / (100 * pos.contracts),
                        "max_loss": pos.cost / pos.contracts, "spread_width": pos.width,
                        "expiration": pos.expiration, "playbook": PLAYBOOK, "pl_source": "fill",
                        "fill_status": "complete", "mode": "LIVE", "entry_date": pos.entry_date,
                        "close_result": res})
        deps.notify_close(ticker=tk, strategy=sp.strategy_name, exit_signal=sp.exit_signal.value,
                          exit_reason=sp.exit_reason, realized_pl=float(realized),
                          original_credit=-pos.cost / (100 * pos.contracts),
                          max_loss=pos.cost / pos.contracts)
        out["exits"].append({"ticker": tk, "reason": why, "realized_pl": realized})
        del state[tk]
        st.exits[tk] = today.isoformat()


def _enter(rows, st: SleeveState, deps, today, out, cfg) -> None:
    pre = deps.preset
    state = st.positions
    if deps.halted():
        out["skipped"].append("trading halt")
        return
    equity = deps.equity()
    if not equity or equity <= 0:
        out["skipped"].append("equity unavailable")
        return
    max_pos = int(pre.leaps_sleeve_max_positions)
    room = float(pre.leaps_sleeve_max_total_pct) * equity - sum(p.cost for p in state.values())
    for row in candidates(rows, set(state) | cooling(st, today, cfg)):
        if len(state) >= max_pos:
            out["skipped"].append(f"{row['ticker']}: {max_pos} positions open")
            continue
        choice = pick(row, equity, float(pre.leaps_sleeve_leaps_pct), float(pre.leaps_sleeve_spread_pct),
                      room)
        if not choice:
            out["skipped"].append(f"{row['ticker']}: nothing fits (room ${room:.0f})")
            deps.log_signal(ticker=row["ticker"], action="skipped_leaps_sleeve", price=row["price"]["close"],
                            raw_signal={"playbook": PLAYBOOK, "reason": "nothing fits",
                                        "room": round(room, 2), "stage": row["stage"]})
            continue
        plan = build_plan(row, choice)
        res = _execute(plan, choice, equity, deps)
        status = str(res.get("status", "unknown"))
        filled = status in ("filled", "submitted")
        deps.log_signal(
            ticker=row["ticker"], action="submitted" if filled else f"leaps_sleeve_{status}",
            price=row["price"]["close"], exec_status=status,
            raw_signal={**plan.to_dict(), "playbook": PLAYBOOK, "structure": choice["kind"],
                        "contracts": choice["contracts"], "cost": choice["cost"], "stage": row["stage"],
                        "cause": row.get("cause"), "execution": res, "run_id": res.get("run_id", ""),
                        "order_id": res.get("order_id", "")})
        if not filled:
            out["entries"].append({"ticker": row["ticker"], "status": status})
            continue
        q = choice["quote"]
        state[row["ticker"]] = SleevePosition(
            ticker=row["ticker"], structure=choice["kind"], symbols=[l["symbol"] for l in q["legs"]],
            contracts=int(res.get("qty") or choice["contracts"]), cost=choice["cost"],
            entry_date=today.isoformat(), expiration=q["expiration"],
            stop=round(row["price"]["base_low"] * (1 - DEFAULT_EXITS.stop_below_base), 2),
            width=float(q.get("width") or 0.0), entry_spot=float(row["price"]["close"]),
            run_id=str(res.get("run_id", "")), stage=row["stage"])
        room -= choice["cost"]
        deps.notify_open(ticker=row["ticker"], strategy=plan.strategy_name, regime="LEAPS sleeve",
                         net_credit=float(plan.net_credit), max_loss=float(choice["cost"]),
                         spread_width=float(plan.spread_width), expiration=plan.expiration,
                         short_strikes=leg_strikes(plan.legs, "sell"), long_strikes=leg_strikes(plan.legs, "buy"),
                         exits=_exit_line(choice["kind"], state[row["ticker"]].stop),
                         thesis=plan.reasoning)
        out["entries"].append({"ticker": row["ticker"], "structure": choice["kind"],
                               "contracts": choice["contracts"], "cost": choice["cost"]})


def _execute(plan, choice, equity: float, deps) -> Dict[str, Any]:
    """LEAPS: one buy leg (limit mid → ask, capped at ``max_debit``).
    Spread: the RiskManager + executor debit path, sized to the contracts
    chosen (10 % headroom for the live re-quote)."""
    if choice["kind"] == LEAPS:
        return deps.executor.execute_single_leg(plan, qty=int(choice["contracts"]), account_balance=equity)
    pct = min(float(deps.preset.leaps_sleeve_spread_pct),
              choice["cost"] * 1.10 / equity if equity else 0.0)
    rm = deps.risk_manager(pct) if deps.risk_manager else None
    if rm is None:
        return {"status": "rejected", "reason": "no risk manager"}
    verdict = rm.evaluate(plan, equity, "paper", True, False)
    if not verdict.approved:
        return {"status": "rejected", "reason": "; ".join(verdict.checks_failed)}
    old = deps.executor.max_risk_pct
    try:
        deps.executor.max_risk_pct = pct
        return deps.executor.execute(verdict)
    finally:
        deps.executor.max_risk_pct = old


def run_live(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Trade today's scan rows when ``leaps_sleeve_mode`` is live: builds
    the broker / journal / alert seams for ``run``. Called by
    ``quality_lows.main`` after the rows are recorded. This module is one of
    the files allowed to import the order executor (skill 55 §4)."""
    from trading_agent.strategy_presets import load_active_preset
    pre = load_active_preset()
    if str(getattr(pre, "leaps_sleeve_mode", "off")) != "live":
        return None
    from trading_agent import trading_halt
    from trading_agent.quality_lows import _bars
    from trading_agent.config import load_config
    from trading_agent.executor import OrderExecutor
    from trading_agent.journal_kb import JournalKB
    from trading_agent.market_data_factory import build_market_data_provider
    from trading_agent.market_hours import is_within_market_hours
    from trading_agent.position_monitor import PositionMonitor, load_trade_plans
    from trading_agent.risk_manager import RiskManager
    from trading_agent.telegram_notifier import TelegramNotifier
    config = load_config()
    a, t = config.alpaca, config.trading
    provider = build_market_data_provider(alpaca_api_key=a.api_key, alpaca_secret_key=a.secret_key,
                                          alpaca_data_url=a.data_url, alpaca_base_url=a.base_url,
                                          surface="live")
    executor = OrderExecutor(api_key=a.api_key, secret_key=a.secret_key, base_url=a.base_url,
                             trade_plan_dir=config.logging.trade_plan_dir, dry_run=t.dry_run,
                             data_provider=provider, max_risk_pct=float(pre.leaps_sleeve_spread_pct))
    monitor = PositionMonitor(api_key=a.api_key, secret_key=a.secret_key, base_url=a.base_url)
    journal = JournalKB("trade_journal", run_mode="dryrun" if t.dry_run else "live", dry_run=t.dry_run)
    tg = TelegramNotifier()

    def equity():
        acct = provider.get_account_info() or {}
        try:
            return float(acct.get("equity"))
        except (TypeError, ValueError):
            return None

    def last_close(tk):
        b = _bars(tk)
        return float(b[2][-1]) if b and b[2] else None

    deps = Deps(
        preset=pre, executor=executor, monitor=monitor,
        load_plans=lambda: load_trade_plans(config.logging.trade_plan_dir),
        equity=equity, market_open=lambda: is_within_market_hours(),
        halted=lambda: trading_halt.load().paused, log_signal=journal.log_signal,
        notify_open=(lambda **kw: tg.notify_position_opened(**kw)) if tg.is_active else (lambda **kw: None),
        notify_close=(lambda **kw: tg.notify_position_closed(**kw)) if tg.is_active else (lambda **kw: None),
        risk_manager=lambda pct: RiskManager(
            max_risk_pct=pct, liquidity_max_spread=t.liquidity_max_spread,
            liquidity_bps_of_mid=t.liquidity_bps_of_mid, stale_spread_pct=t.stale_spread_pct,
            max_buying_power_pct=t.max_buying_power_pct, margin_multiplier=t.margin_multiplier),
        close=last_close)
    out = run(rows, deps)
    logger.info("LEAPS sleeve: %s", json.dumps(out, default=str)[:2000])
    return out
