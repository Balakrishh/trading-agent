"""2026-11-28 — LEAPS sleeve: trading the quality-at-lows turns (skill 67 §6)."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import trading_agent.executor as executor_mod
from trading_agent import leaps_sleeve as ls
from trading_agent.executor import OrderExecutor
from trading_agent.position_caps import open_defined_risk
from trading_agent.position_monitor import ExitSignal, PositionMonitor, SpreadPosition
from trading_agent.strategy_presets import PRESETS, _coerce_overrides

PRE = replace(PRESETS["balanced"], leaps_sleeve_mode="live")
TODAY = date(2026, 11, 30)
LEAP = "NFLX271217C00050000"


def _row(ticker="NFLX", stage="confirmed", structure="leaps_call", leaps_cost=1840.0,
         spread_cost=569.0, rr=2.1, **kw):
    quotes = {
        "leaps_call": {"expiration": "2027-12-17", "dte": 382, "cost_per_contract": leaps_cost,
                       "legs": [{"symbol": LEAP, "strike": 50.0, "bid": 18.0, "ask": 18.4, "delta": 0.76}]},
        "call_debit_spread_fit_alt": {
            "expiration": "2027-03-19", "dte": 109, "cost_per_contract": spread_cost, "width": 17.5,
            "reward_risk": rr,
            "legs": [{"symbol": "NFLX270319C00065000", "strike": 65.0, "bid": 7.0, "ask": 7.2, "delta": 0.6},
                     {"symbol": "NFLX270319C00082500", "strike": 82.5, "bid": 1.5, "ask": 1.6, "delta": 0.25}]},
    }
    row = {"date": TODAY.isoformat(), "ticker": ticker, "stage": stage, "structure": structure,
           "cause": "sentiment", "quotes": quotes,
           "price": {"close": 66.0, "base_low": 61.4, "low_52w": 61.39, "high_52w": 105.0}}
    row.update(kw)
    return row


# ── pure decisions ─────────────────────────────────────────────────────────

def test_pick_leaps_when_it_fits_ten_percent():
    got = ls.pick(_row(), 28_500.0, 0.10, 0.05)
    assert got["kind"] == "leaps_call" and got["contracts"] == 1 and got["cost"] == 1840.0


def test_pick_falls_back_to_the_spread_at_five_percent():
    got = ls.pick(_row(leaps_cost=4575.0), 28_500.0, 0.10, 0.05)
    assert got["kind"] == "call_debit_spread_fit_alt" and got["contracts"] == 2 and got["cost"] == 1138.0


def test_iv_rich_rows_prefer_the_spread():
    assert ls.pick(_row(structure="call_debit_spread"), 28_500.0, 0.10, 0.05)["kind"] != "leaps_call"


def test_nothing_fits_or_poor_reward_risk():
    assert ls.pick(_row(leaps_cost=4575.0, spread_cost=2000.0), 28_500.0, 0.10, 0.05) is None
    assert ls.pick(_row(leaps_cost=4575.0, rr=0.8), 28_500.0, 0.10, 0.05) is None


def test_pick_respects_the_sleeve_room():
    got = ls.pick(_row(), 28_500.0, 0.10, 0.05, room=1200.0)          # LEAPS $1,840 > room
    assert got["kind"] == "call_debit_spread_fit_alt" and got["contracts"] == 2
    assert ls.pick(_row(), 28_500.0, 0.10, 0.05, room=400.0) is None


@pytest.mark.parametrize("structure, close, exp, entry, value, want", [
    ("leaps_call", 56.0, "2027-12-17", "2026-11-30", None, "stop"),
    ("leaps_call", 70.0, "2027-01-15", "2026-06-01", None, "dte"),          # 46 days left
    ("leaps_call", 70.0, "2027-12-17", "2025-11-29", None, "time"),
    ("call_debit_spread_fit_alt", 70.0, "2027-03-19", "2026-11-30", 16.0, "near max"),
    ("call_debit_spread_fit_alt", 70.0, "2026-12-26", "2026-11-30", 5.0, "dte"),   # 26 ≤ 30
    ("leaps_call", 70.0, "2027-12-17", "2026-11-30", None, None),
])
def test_exit_reason(structure, close, exp, entry, value, want):
    pos = ls.SleevePosition(ticker="NFLX", structure=structure, symbols=[LEAP], contracts=1, cost=1840.0,
                            entry_date=entry, expiration=exp, stop=56.49,
                            width=17.5 if structure != "leaps_call" else 0.0)
    got = ls.exit_reason(pos, close, TODAY, value)
    assert (got.split(":")[0] if got else None) == want


def test_no_fixed_profit_target_on_leaps():
    """research_credit_vol.md §13: a +50 % premium target made +4 % mean vs
    +34 % held — a big winner is not closed for gaining."""
    pos = ls.SleevePosition(ticker="NFLX", structure="leaps_call", symbols=[LEAP], contracts=1,
                            cost=1840.0, entry_date="2026-11-30", expiration="2027-12-17", stop=56.49)
    assert ls.exit_reason(pos, 140.0, TODAY) is None


def test_candidates():
    rows = [_row("A", stage="turn"), _row("B"), _row("C", stage="watch"), _row("D", sector_capped=True),
            _row("E", structure="wait_earnings"), _row("F", llm_cause={"label": "fundamental"}),
            _row("G")]
    assert [r["ticker"] for r in ls.candidates(rows, {"G"})] == ["B", "A"]


def test_build_plan_shapes():
    p = ls.build_plan(_row(), ls.pick(_row(), 28_500.0, 0.10, 0.05))
    assert p.strategy_name == "Long Call" and [l.action for l in p.legs] == ["buy"]
    assert p.net_credit == -18.4 and p.max_loss == 1840.0 and p.playbook == ls.PLAYBOOK
    assert p.max_debit == pytest.approx(18.77, abs=0.01)
    s = ls.build_plan(_row(), ls.pick(_row(leaps_cost=9e9), 28_500.0, 0.10, 0.05))
    assert s.strategy_name == "Call Debit Spread" and [l.action for l in s.legs] == ["buy", "sell"]
    assert s.spread_width == 17.5


# ── the daily pass ─────────────────────────────────────────────────────────

class _Exec:
    def __init__(self):
        self.opened, self.closed, self.max_risk_pct = [], [], 0.05

    def execute_single_leg(self, plan, qty=1, account_balance=0.0):
        self.opened.append((plan, qty))
        return {"status": "filled", "qty": qty, "run_id": "r1", "order_id": "o1", "fill_price": 18.3}

    def execute(self, verdict):
        self.opened.append((verdict.plan, None))
        return {"status": "submitted", "qty": 2, "run_id": "r2", "order_id": "o2"}

    def close_spread_atomic(self, sp):
        self.closed.append(sp)
        return {"all_closed": True, "realized_pl": -650.0}

    def close_spread(self, sp):
        return self.close_spread_atomic(sp)


def _deps(rows_positions=(), spreads=(), equity=28_500.0, market_open=True, halted=False, pre=PRE):
    rows = []
    sent = []
    ex = _Exec()
    mon = SimpleNamespace(fetch_open_positions=lambda: list(rows_positions),
                          group_into_spreads=lambda pos, plans: list(spreads))
    d = ls.Deps(preset=pre, executor=ex, monitor=mon, load_plans=lambda: [], equity=lambda: equity,
                market_open=lambda: market_open, halted=lambda: halted,
                log_signal=lambda **kw: rows.append(kw),
                notify_open=lambda **kw: sent.append(("open", kw)),
                notify_close=lambda **kw: sent.append(("close", kw)),
                risk_manager=lambda pct: SimpleNamespace(
                    evaluate=lambda *a, **k: SimpleNamespace(approved=True, plan=a[0], checks_failed=[])))
    return d, ex, rows, sent


def test_run_opens_a_leaps_and_records_the_stop(tmp_path):
    d, ex, rows, sent = _deps()
    out = ls.run([_row()], d, TODAY, tmp_path / "s.json")
    assert out["entries"] == [{"ticker": "NFLX", "structure": "leaps_call", "contracts": 1, "cost": 1840.0}]
    st = ls.load_state(tmp_path / "s.json")
    pos = st.positions["NFLX"]
    assert pos.stop == pytest.approx(61.4 * 0.92, abs=0.01) and pos.symbols == [LEAP]
    sub = rows[-1]
    assert sub["action"] == "submitted" and sub["raw_signal"]["playbook"] == ls.PLAYBOOK
    assert sent[0][0] == "open" and sent[0][1]["regime"] == "LEAPS sleeve"
    assert sent[0][1]["short_strikes"] == "—" and sent[0][1]["long_strikes"].endswith("C")
    assert sent[0][1]["exits"] == "close below $56.49 · ≤ 60 DTE · 365 days held · no profit target"


def test_exit_line_spread():
    assert ls._exit_line("call_spread", 100.0) == "close below $100.00 · 90% of width · ≤ 30 DTE · 365 days held"


def test_run_spread_path_restores_executor_risk(tmp_path):
    d, ex, rows, _ = _deps()
    ls.run([_row(leaps_cost=9e9)], d, TODAY, tmp_path / "s.json")
    assert ex.opened[0][0].strategy_name == "Call Debit Spread" and ex.max_risk_pct == 0.05
    assert ls.load_state(tmp_path / "s.json").positions["NFLX"].width == 17.5


@pytest.mark.parametrize("kw, why", [
    (dict(market_open=False), "market closed"), (dict(halted=True), "trading halt"),
    (dict(equity=None), "equity unavailable"),
])
def test_run_gates(tmp_path, kw, why):
    d, ex, _, _ = _deps(**kw)
    out = ls.run([_row()], d, TODAY, tmp_path / "s.json")
    assert why in out["skipped"] and not ex.opened


def test_mode_off_does_nothing(tmp_path):
    d, ex, _, _ = _deps(pre=replace(PRE, leaps_sleeve_mode="off"))
    assert ls.run([_row()], d, TODAY, tmp_path / "s.json") == {"exits": [], "entries": [], "skipped": []}


def test_max_positions_and_total_budget(tmp_path):
    d, ex, _, _ = _deps(pre=replace(PRE, leaps_sleeve_max_positions=1))
    out = ls.run([_row("A"), _row("B")], d, TODAY, tmp_path / "s.json")
    assert len(ex.opened) == 1 and any("1 positions open" in s for s in out["skipped"])
    d, ex, _, _ = _deps(pre=replace(PRE, leaps_sleeve_max_total_pct=0.05))     # $1,425 room
    ls.run([_row(leaps_cost=1840.0, spread_cost=569.0)], d, TODAY, tmp_path / "t.json")
    assert ex.opened[0][0].strategy_name == "Call Debit Spread"            # LEAPS too big for the room


def _held(tmp_path, **pos):
    st = ls.SleeveState({"NFLX": ls.SleevePosition(
        ticker="NFLX", structure="leaps_call", symbols=[LEAP], contracts=1, cost=1840.0,
        entry_date="2026-10-01", expiration="2027-12-17", stop=56.49, **pos)}, {})
    ls.save_state(st, tmp_path / "s.json")
    sp = SpreadPosition(underlying="NFLX", strategy_name="Long Call",
                        legs=[SimpleNamespace(symbol=LEAP, market_value=1200.0)], original_credit=-18.4,
                        max_loss=1840.0, spread_width=0.0, net_unrealized_pl=-640.0,
                        expiration="2027-12-17", playbook=ls.PLAYBOOK)
    return sp


def test_stop_closes_journals_and_cools_down(tmp_path):
    sp = _held(tmp_path)
    d, ex, rows, sent = _deps(rows_positions=[object()], spreads=[sp])
    out = ls.run([_row(price={"close": 55.0, "base_low": 61.4, "low_52w": 55.0, "high_52w": 105.0})],
                 d, TODAY, tmp_path / "s.json")
    assert ex.closed == [sp] and sp.exit_signal == ExitSignal.STOP_LOSS
    closed = [r for r in rows if r["action"] == "closed"][0]
    assert closed["raw_signal"]["net_unrealized_pl"] == -650.0 and closed["raw_signal"]["playbook"] == ls.PLAYBOOK
    st = ls.load_state(tmp_path / "s.json")
    assert "NFLX" not in st.positions and st.exits == {"NFLX": TODAY.isoformat()}
    assert out["exits"][0]["realized_pl"] == -650.0 and not ex.opened     # cooling down: no re-entry
    assert any(s[0] == "close" for s in sent)


def test_position_gone_at_broker_is_dropped(tmp_path):
    _held(tmp_path)
    d, ex, rows, _ = _deps(rows_positions=[], spreads=[])
    ls.run([], d, TODAY, tmp_path / "s.json")
    assert ls.load_state(tmp_path / "s.json").positions == {}
    assert rows[0]["action"] == "sleeve_position_missing"


def test_missing_scan_row_uses_the_close_seam(tmp_path):
    sp = _held(tmp_path)
    d, ex, _, _ = _deps(rows_positions=[object()], spreads=[sp])
    d.close = lambda t: 50.0
    ls.run([], d, TODAY, tmp_path / "s.json")
    assert ex.closed == [sp]


def test_broker_unavailable_skips(tmp_path):
    d, ex, _, _ = _deps()
    d.monitor.fetch_open_positions = lambda: None
    assert "positions unavailable" in ls.run([_row()], d, TODAY, tmp_path / "s.json")["skipped"]


def test_unreadable_state_raises(tmp_path):
    (tmp_path / "s.json").write_text("{nope")
    with pytest.raises(ValueError):
        ls.load_state(tmp_path / "s.json")


# ── the rest of the agent leaves sleeve positions alone ───────────────────

def test_cycle_monitor_holds_sleeve_positions():
    mon = PositionMonitor(api_key="x", secret_key="x", post_fill_grace_seconds=0)
    sp = SpreadPosition(underlying="NFLX", strategy_name="Long Call", legs=[], original_credit=-18.4,
                        max_loss=1840.0, spread_width=0.0, net_unrealized_pl=-1500.0,
                        expiration="2026-12-01", playbook=ls.PLAYBOOK)
    sig, why = mon._check_exit(sp, {}, 60.0)
    assert sig == ExitSignal.HOLD and "LEAPS sleeve" in why
    assert mon.summary([sp])["positions"][0]["playbook"] == ls.PLAYBOOK


def test_sleeve_premium_is_outside_the_agent_risk_budget():
    mr = {"positions": [{"strategy": "Long Call", "max_loss": 1840.0, "contracts": 1, "playbook": ls.PLAYBOOK},
                        {"strategy": "Bull Put Spread", "max_loss": 300.0, "contracts": 1, "playbook": ""}]}
    assert open_defined_risk(mr) == 300.0


def test_sleeve_spy_call_does_not_block_same_day():
    from trading_agent.agent import _holds_ticker
    mr = {"positions": [{"underlying": "SPY", "playbook": ls.PLAYBOOK}], "closed": []}
    assert not _holds_ticker(mr, "SPY")
    assert _holds_ticker({"positions": [{"underlying": "SPY", "playbook": "same_day_momentum"}]}, "SPY")


# ── executor: buy to open, close a long leg ───────────────────────────────

def _resp(body):
    r = MagicMock()
    r.json.return_value = body
    r.raise_for_status.return_value = None
    r.content = b"x"
    return r


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(executor_mod, "CLOSE_FILL_WAIT_S", 0.0)
    monkeypatch.setattr(executor_mod.time, "sleep", lambda s: None)


def _buy(tmp_path, statuses, quotes, fill_avg=None):
    dp = MagicMock()
    dp.fetch_option_quotes.return_value = quotes
    ex = OrderExecutor("k", "s", trade_plan_dir=str(tmp_path), dry_run=False, data_provider=dp)
    plan = ls.build_plan(_row(), ls.pick(_row(), 28_500.0, 0.10, 0.05))
    posts = iter([_resp({"id": f"o{i}"}) for i in range(4)])
    bodies = [{"status": s} for s in statuses]
    if statuses and statuses[-1] == "filled":
        bodies.append({"status": "filled", "filled_avg_price": fill_avg})
    gets = iter([_resp(b) for b in bodies])
    with patch.object(executor_mod.requests, "post", side_effect=lambda *a, **k: next(posts)) as post, \
         patch.object(executor_mod.requests, "get", side_effect=lambda *a, **k: next(gets)), \
         patch.object(executor_mod.requests, "delete", return_value=_resp({})):
        return ex.execute_single_leg(plan, qty=1, account_balance=28_500), post


def test_buy_to_open_ladders_toward_the_ask(tmp_path, fast):
    res, post = _buy(tmp_path, ["new", "canceled", "new", "canceled", "filled"],
                     {LEAP: {"bid": 18.0, "ask": 18.4}}, fill_avg="18.4")
    bodies = [c.kwargs["json"] for c in post.call_args_list]
    assert [b["side"] for b in bodies] == ["buy"] * 3 and bodies[0]["position_intent"] == "buy_to_open"
    assert [float(b["limit_price"]) for b in bodies] == [18.2, 18.3, 18.4]
    assert res["status"] == "filled" and res["fill_price"] == 18.4
    doc = json.loads((tmp_path / "trade_plan_NFLX.json").read_text())
    tp = doc["state_history"][-1]["trade_plan"]
    assert tp["net_credit"] == -18.4 and tp["max_loss"] == 1840.0 and tp["playbook"] == ls.PLAYBOOK


def test_buy_never_pays_above_the_cap(tmp_path, fast):
    """The live ask jumped to 19.5 (cap 18.77): only prices ≤ the cap go out."""
    res, post = _buy(tmp_path, [], {LEAP: {"bid": 18.9, "ask": 19.5}})
    assert post.call_count == 0 and res["status"] == "rejected" and "above the cap" in res["reason"]
    res, post = _buy(tmp_path, ["new", "canceled", "new", "canceled"], {LEAP: {"bid": 18.2, "ask": 19.0}})
    prices = [float(c.kwargs["json"]["limit_price"]) for c in post.call_args_list]
    assert prices == [18.6] and res["status"] == "unfilled"     # halfway 18.8 and the ask are over 18.77


def test_long_single_leg_close_sends_a_positive_limit(tmp_path, fast):
    """2026-11-25: the lone 708 call's sell-to-close went out at -3.76 → 422."""
    dp = MagicMock()
    dp.fetch_option_quotes.return_value = {LEAP: {"bid": 30.0, "ask": 30.4}}
    ex = OrderExecutor("k", "s", trade_plan_dir=str(tmp_path), dry_run=False, data_provider=dp)
    spread = SimpleNamespace(underlying="NFLX", strategy_name="Long Call", exit_signal=ExitSignal.DTE_SAFETY,
                             exit_reason="t", original_credit=-18.4, contracts_open=1,
                             legs=[SimpleNamespace(symbol=LEAP, qty=1)])
    with patch.object(executor_mod.requests, "post", return_value=_resp({"id": "c1"})) as post, \
         patch.object(executor_mod.requests, "get", return_value=_resp({"status": "filled"})), \
         patch.object(executor_mod.requests, "delete") as delete:
        res = ex.close_spread_atomic(spread)
    body = post.call_args.kwargs["json"]
    assert res["all_closed"] and body["side"] == "sell" and body["position_intent"] == "sell_to_close"
    assert float(body["limit_price"]) > 0
    delete.assert_not_called()


# ── preset ─────────────────────────────────────────────────────────────────

def test_preset_validation_and_tag():
    ok = {"leaps_sleeve_mode": "live", "leaps_sleeve_leaps_pct": 0.10, "leaps_sleeve_spread_pct": 0.05,
          "leaps_sleeve_max_positions": 2, "leaps_sleeve_max_total_pct": 0.2}
    assert _coerce_overrides(ok) == ok
    assert _coerce_overrides({"leaps_sleeve_mode": "shadow", "leaps_sleeve_leaps_pct": 0.9,
                              "leaps_sleeve_max_positions": -1}) == {}
    assert "LEAPS sleeve 10%/spread 5% ≤2 total 20%" in PRE.to_summary_line()
    assert "LEAPS sleeve" not in PRESETS["balanced"].to_summary_line()


def test_etfs_are_price_only(monkeypatch):
    """No company fundamentals for SPY: quality / growth / cause pass by
    definition and no fundamentals / estimates call is made."""
    from trading_agent import quality_lows as ql
    pf = {"close": 600.0, "high_52w": 700.0, "low_52w": 580.0, "range_pos": 0.17, "base_low": 585.0,
          "base_range_pos": 0.04, "pct_above_low": 3.4, "drawdown_pct": -14.0, "sessions_since_low": 15,
          "higher_low": True, "sma20": 595.0, "sma50": 598.0, "rsi14": 52.0, "atr_narrowing": True,
          "rv30": 0.2}
    monkeypatch.setattr(ql, "price_features", lambda *a, **k: pf)
    called = []
    deps = ql.Deps(bars=lambda t: ([1.0], [1.0], [1.0]),
                   fundamentals=lambda t: called.append(t) or {},
                   estimates=lambda t, s: called.append(t) or None,
                   days_to_earnings=lambda t, d: None, get=None, equity=28_500.0)
    row = ql.evaluate_ticker("SPY", TODAY, deps, {})
    assert row["stage"] == "confirmed" and row["cause"] == "etf" and row["quality_ok"] and not called
    assert not ql.wants_llm_label(row)
