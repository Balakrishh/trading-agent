"""2026-11-24 — same-day momentum debit playbook (skill 72, research_credit_vol.md §11)."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from trading_agent import same_day_momentum as sdm
from trading_agent.agent import TradingAgent
from trading_agent.executor import calculate_position_qty
from trading_agent.journal_reader import ClosedTrade
from trading_agent.position_monitor import ExitSignal, PositionMonitor, SpreadPosition
from trading_agent.regime import Regime
from trading_agent.risk_manager import RiskManager
from trading_agent.strategy_presets import PRESETS, _coerce_overrides

PRE = replace(PRESETS["balanced"], same_day_mode="live")


def _chain(opt, spot=720.0, half=0.01):
    """A synthetic 0DTE chain: intrinsic + a little time value, 1c wide."""
    out = []
    for k in range(700, 741):
        intr = max(0.0, (spot - k) if opt == "call" else (k - spot))
        mid = intr + max(0.05, 2.0 - 0.15 * abs(spot - k))
        d = 0.5 + (spot - k) / 40 if opt == "call" else -(0.5 + (k - spot) / 40)
        out.append({"symbol": f"SPY261124{opt[0].upper()}{k}", "strike": float(k),
                    "bid": round(mid - half, 2), "ask": round(mid + half, 2),
                    "delta": max(-0.99, min(0.99, d))})
    return out


# ── pure helpers ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("hhmm, used, want", [
    ("09:59", [], None), ("10:00", [], "10:00"), ("10:19", [], "10:00"), ("10:20", [], None),
    ("10:05", ["10:00"], None), ("12:40", [], "12:30"), ("14:10", ["10:00"], "14:00"),
])
def test_due_slot(hhmm, used, want):
    now = datetime(2026, 11, 24, *map(int, hhmm.split(":")))
    assert sdm.due_slot(now, PRE.same_day_entry_times_et, 20, used) == want


def test_direction():
    assert sdm.direction(721.0, 718.0) == "call"
    assert sdm.direction(715.0, 718.0) == "put"
    assert sdm.direction(718.0, 718.0) is None
    assert sdm.direction(718.0, None) is None


def test_implied_spot_reads_parity_not_the_last_price():
    """2026-11-23 09:32: the quote's last price was Friday's 689.81 while the
    options priced ~721 — parity on the option quotes gives the live level."""
    got = sdm.implied_spot(_chain("call", 721.0), _chain("put", 721.0))
    assert got == pytest.approx(721.0, abs=0.05)
    assert sdm.implied_spot([], _chain("put")) is None


def test_build_plan_call_and_put():
    p = sdm.build_plan(ticker="SPY", expiration="2026-11-24", side="call", spot=720.2,
                       contracts=_chain("call"), width=5.0)
    assert p.valid and p.playbook == sdm.PLAYBOOK and p.strategy_name == "Call Debit Spread"
    assert [l.strike for l in p.legs] == [720.0, 725.0] and [l.action for l in p.legs] == ["buy", "sell"]
    assert p.net_credit < 0 and p.max_debit == pytest.approx(-p.net_credit)
    assert p.max_loss == pytest.approx(-p.net_credit * 100)
    q = sdm.build_plan(ticker="SPY", expiration="2026-11-24", side="put", spot=719.8,
                       contracts=_chain("put"), width=5.0)
    assert q.valid and [l.strike for l in q.legs] == [720.0, 715.0] and q.strategy_name == "Put Debit Spread"


@pytest.mark.parametrize("contracts, why", [
    ([], "no 0DTE chain"),
    (_chain("call", half=0.40), "leg_spread_wide"),
])
def test_build_plan_rejects(contracts, why):
    p = sdm.build_plan(ticker="SPY", expiration="2026-11-24", side="call", spot=720.0,
                       contracts=contracts, width=5.0)
    assert not p.valid and why in p.rejection_reason and p.playbook == sdm.PLAYBOOK


def test_risk_pct_sizes_to_one_contract():
    p = sdm.build_plan(ticker="SPY", expiration="2026-11-24", side="call", spot=720.0,
                       contracts=_chain("call"), width=5.0)
    pct = sdm.trade_risk_pct(p, 28533.0, 0.01, 1)
    assert pct <= 0.01
    assert calculate_position_qty(p, 28533.0, pct) == 1
    cheap = replace(p, net_credit=-0.80, max_loss=80.0, max_debit=0.80)
    assert calculate_position_qty(cheap, 28533.0, sdm.trade_risk_pct(cheap, 28533.0, 0.01, 1)) == 1
    assert sdm.trade_risk_pct(p, 0.0, 0.01, 1) == 0.0


def test_prior_vix_close():
    hist = {date(2026, 11, 20): 35.9, date(2026, 11, 23): 26.6, date(2026, 11, 24): 28.9}
    assert sdm.prior_vix_close(date(2026, 11, 24), lambda: hist) == pytest.approx(26.6)
    assert sdm.prior_vix_close(date(2026, 11, 20), lambda: hist) is None

    def boom():
        raise RuntimeError("no network")
    assert sdm.prior_vix_close(date(2026, 11, 24), boom) is None


def test_state_round_trip_and_day_reset(tmp_path):
    fp = tmp_path / "s.json"
    st = sdm.load_state(date(2026, 11, 24), fp)
    st.open_ref, st.slots_used = 718.0, ["10:00"]
    sdm.save_state(st, fp)
    assert not (tmp_path / "s.json.tmp").exists()
    again = sdm.load_state(date(2026, 11, 24), fp)
    assert again.open_ref == 718.0 and again.slots_used == ["10:00"]
    assert sdm.load_state(date(2026, 11, 25), fp).slots_used == []          # new day, fresh
    fp.write_text("{not json")
    assert sdm.load_state(date(2026, 11, 24), fp).open_ref is None          # unreadable, fresh


# ── exits ──────────────────────────────────────────────────────────────────

def _pos(pl, playbook=sdm.PLAYBOOK, strategy="Call Debit Spread"):
    return SpreadPosition(underlying="SPY", strategy_name=strategy, legs=[], original_credit=-2.50,
                          max_loss=250.0, spread_width=5.0, net_unrealized_pl=pl,
                          expiration="2099-01-01", playbook=playbook)


def _mon(close_et="15:25"):
    return PositionMonitor(api_key="x", secret_key="x", post_fill_grace_seconds=0,
                           debit_exit_price="mid", same_day_close_et=close_et)


@pytest.fixture
def before_close(monkeypatch):
    monkeypatch.setattr(sdm, "past_close", lambda now, close_et: False)


@pytest.mark.parametrize("pl, want", [
    (130.0, ExitSignal.PROFIT_TARGET), (-130.0, ExitSignal.STOP_LOSS), (40.0, ExitSignal.HOLD),
])
def test_same_day_target_and_stop(pl, want, before_close):
    assert _mon()._check_exit(_pos(pl), {}, 720.0)[0] == want


def test_no_regime_exit(before_close):
    """A call debit opened against a bearish daily regime holds."""
    assert _mon()._check_exit(_pos(10.0), {"SPY": Regime.BEARISH}, 720.0)[0] == ExitSignal.HOLD


def test_forced_close(monkeypatch):
    monkeypatch.setattr(sdm, "past_close", lambda now, close_et: True)
    sig, why = _mon()._check_exit(_pos(40.0), {}, 720.0)
    assert sig == ExitSignal.DTE_SAFETY and "Same-day close" in why
    # An ordinary call debit is unaffected by the same-day rules.
    assert _mon()._check_exit(_pos(40.0, playbook=""), {}, 720.0)[0] != ExitSignal.DTE_SAFETY


def test_same_day_stop_does_not_start_a_cooldown():
    rows = [ClosedTrade("SPY", "Call Debit Spread", "stop_loss", "", -130.0, "2026-11-24",
                        "2026-11-24T16:00:00Z", playbook=sdm.PLAYBOOK),
            ClosedTrade("SPY", "Call Debit Spread", "stop_loss", "", -130.0, "2026-12-18",
                        "2026-11-24T17:00:00Z")]
    got = TradingAgent._stops_from(SimpleNamespace(closes_since=lambda days: rows))
    assert len(got) == 1


# ── the agent stage ────────────────────────────────────────────────────────

class _Journal:
    def __init__(self):
        self.rows = []

    def log_signal(self, **kw):
        self.rows.append(kw)


def _agent(tmp_path, monkeypatch, *, now=datetime(2026, 11, 24, 10, 5), vix=27.0, spot=722.0,
           ref=718.0, preset=PRE, status="submitted", gamma=None):
    monkeypatch.setattr(sdm, "STATE_PATH", tmp_path / "same_day.json")
    from trading_agent import gamma_exposure
    monkeypatch.setattr(gamma_exposure, "latest_rows", lambda path=None: gamma or {})
    monkeypatch.setattr(sdm, "prior_vix_close", lambda today, history=None: vix)
    if ref is not None:
        sdm.save_state(sdm.SameDayState(day=now.date().isoformat(), open_ref=ref))
    sent = []
    risk_pcts = []

    class Exec:
        def execute(self, verdict):
            sent.append(verdict)
            return {"status": status if verdict.approved else "rejected", "qty": 1, "run_id": "r1"}

    rm = RiskManager(max_risk_pct=0.02)
    me = SimpleNamespace(
        preset=preset, _now_et=lambda: now, journal_kb=_Journal(), executor=Exec(), risk_manager=rm,
        config=SimpleNamespace(trading=SimpleNamespace(force_market_open=False)),
        data_provider=SimpleNamespace(
            fetch_option_chain=lambda tk, exp, opt: _chain(opt, spot),
            get_underlying_bid_ask=lambda tk: (spot - 0.01, spot + 0.01)),
        _total_risk_state=lambda mr, bal: (0.0, 0.2 * bal),
        _count_entry=lambda tk: None,
    )
    me.alerts = []
    me._close_alerts = SimpleNamespace(notify_position_opened=lambda **kw: me.alerts.append(kw))
    me._same_day_alert = TradingAgent._same_day_alert.__get__(me)
    me._set_trade_risk_pct = lambda pct: (risk_pcts.append(pct), setattr(rm, "max_risk_pct", pct))
    me._same_day_skip_reason = TradingAgent._same_day_skip_reason.__get__(me)
    me._entered = TradingAgent._entered
    me.sent, me.risk_pcts = sent, risk_pcts
    return me


def _run(me, held=None):
    held = set() if held is None else held
    res = TradingAgent._stage_same_day(me, 28533.0, 28533.0, "paper", True, {}, held)
    return res, held


def test_stage_buys_in_the_direction_of_the_move(tmp_path, monkeypatch):
    me = _agent(tmp_path, monkeypatch)
    res, held = _run(me)
    assert res["execution"]["status"] == "submitted" and res["strategy"] == "Call Debit Spread"
    assert me.sent[0].approved and me.sent[0].plan.playbook == sdm.PLAYBOOK
    assert "SPY" in held and me.risk_pcts[-1] <= 0.01
    assert sdm.load_state(date(2026, 11, 24)).slots_used == ["10:00"]
    row = me.journal_kb.rows[-1]
    assert row["raw_signal"]["playbook"] == sdm.PLAYBOOK and row["raw_signal"]["prior_vix"] == 27.0
    assert len(me.alerts) == 1 and me.alerts[0]["expiration"] == "2026-11-24 (10:00 slot)"
    a = me.alerts[0]
    assert a["net_credit"] < 0 and a["long_strikes"].endswith("C") and a["short_strikes"].endswith("C")
    assert a["exits"] == "target +50% / stop −50% · closes by 15:25 ET"
    # Same slot, next cycle: no second attempt.
    assert _run(me)[0] is None


def test_stage_records_gamma_wall(tmp_path, monkeypatch):
    rows = {"SPY": {"date": "2026-11-23", "call_wall": 725.0, "put_wall": 710.0}}
    me = _agent(tmp_path, monkeypatch, gamma=rows)
    _run(me)
    sig = me.journal_kb.rows[-1]["raw_signal"]
    assert (sig["gamma_date"], sig["gamma_wall"], sig["gamma_wall_room"]) == ("2026-11-23", 725.0, 3.0)
    assert me.alerts[0]["exits"].endswith(" · call wall $725 ($3.00 ahead)")


def test_stage_without_gamma_still_trades(tmp_path, monkeypatch):
    me = _agent(tmp_path, monkeypatch)
    res, _ = _run(me)
    sig = me.journal_kb.rows[-1]["raw_signal"]
    assert res["execution"]["status"] == "submitted" and sig["gamma_wall"] is None
    assert "wall" not in me.alerts[0]["exits"]


@pytest.mark.parametrize("side, spot, date_, want", [
    ("call", 738.18, "2026-11-30", ("2026-11-30", 740.0, 1.82)),
    ("put", 728.0, "2026-11-30", ("2026-11-30", 730.0, -2.0)),     # through the put wall
    ("call", 738.18, "2026-12-02", (None, None, None)),           # a row from the future
    (None, 738.18, "2026-11-30", (None, None, None)),
])
def test_gamma_wall(side, spot, date_, want):
    rows = {"SPY": {"date": date_, "call_wall": 740.0, "put_wall": 730.0}}
    got = sdm.gamma_wall(rows, "SPY", side, spot, date(2026, 12, 1))
    assert (got["gamma_date"], got["gamma_wall"], got["gamma_wall_room"]) == want
    assert sdm.gamma_wall({}, "SPY", "call", spot, date(2026, 12, 1))["gamma_wall"] is None


def test_wall_text():
    assert sdm.wall_text("call", {"gamma_wall": 740.0, "gamma_wall_room": 1.82}) == "call wall $740 ($1.82 ahead)"
    assert sdm.wall_text("put", {"gamma_wall": 730.0, "gamma_wall_room": -2.0}) == "put wall $730 ($2.00 through)"
    assert sdm.wall_text("call", {"gamma_wall": None, "gamma_wall_room": None}) == ""


def test_stage_put_side(tmp_path, monkeypatch):
    res, _ = _run(_agent(tmp_path, monkeypatch, spot=712.0, ref=718.0))
    assert res["strategy"] == "Put Debit Spread"


@pytest.mark.parametrize("kw, held, reason", [
    (dict(vix=22.0), set(), "prior VIX close 22.0 < 25"),
    (dict(vix=None), set(), "prior VIX close unavailable"),
    (dict(spot=718.0), set(), "no move"),
    ({}, {"SPY"}, "existing position"),
])
def test_stage_skips(tmp_path, monkeypatch, kw, held, reason):
    me = _agent(tmp_path, monkeypatch, **kw)
    res, _ = _run(me, held)
    assert res["status"] == "skipped" and reason in res["reason"] and not me.sent and not me.alerts
    assert me.journal_kb.rows[-1]["action"] == "skipped_same_day"


@pytest.mark.parametrize("kw", [
    dict(preset=replace(PRE, same_day_mode="off")),
    dict(now=datetime(2026, 11, 24, 9, 32)),        # before the 09:35 reference
    dict(now=datetime(2026, 11, 24, 10, 40)),       # between slots
    dict(now=datetime(2026, 11, 24, 15, 26)),       # past the close time
])
def test_stage_does_nothing(tmp_path, monkeypatch, kw):
    me = _agent(tmp_path, monkeypatch, **kw)
    assert _run(me)[0] is None and not me.sent and not me.journal_kb.rows


def test_reference_recorded_on_first_cycle(tmp_path, monkeypatch):
    me = _agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 9, 36), ref=None, spot=716.0)
    assert _run(me)[0] is None
    assert sdm.load_state(date(2026, 11, 24)).open_ref == pytest.approx(716.0, abs=0.05)


# ── preset ─────────────────────────────────────────────────────────────────

def test_summary_tag_and_validation():
    assert "SameDay SPY VIX≥25" in PRE.to_summary_line()
    assert "SameDay" not in PRESETS["balanced"].to_summary_line()
    ok = _coerce_overrides({"same_day_mode": "live", "same_day_entry_times_et": ["10:00", "13:00"],
                            "same_day_close_et": "15:00", "same_day_stop_pct": 0.4})
    assert ok["same_day_entry_times_et"] == ("10:00", "13:00") and ok["same_day_stop_pct"] == 0.4
    bad = _coerce_overrides({"same_day_mode": "shadow", "same_day_close_et": "3pm",
                             "same_day_target_pct": 1.5, "same_day_entry_times_et": ["25:00"]})
    assert bad == {}


def test_close_rows_carry_the_playbook():
    from trading_agent.journal_reader import JournalReader
    rec = {"ticker": "SPY", "timestamp": "2026-11-24T16:00:00Z",
           "raw_signal": {"strategy": "Call Debit Spread", "exit_signal": "stop_loss",
                          "playbook": sdm.PLAYBOOK}}
    assert JournalReader._closed_from_row(json.loads(json.dumps(rec))).playbook == sdm.PLAYBOOK


def test_same_day_exit_skips_the_debounce(monkeypatch, tmp_path):
    from trading_agent import entry_confirmation
    from trading_agent.daily_state import DailyStateStore
    monkeypatch.setattr(entry_confirmation, "before_entry_window", lambda now, hhmm: False)
    me = SimpleNamespace(daily_state=DailyStateStore(str(tmp_path)), preset=PRE,
                         _exit_vote_key=TradingAgent._exit_vote_key)
    pos = _pos(130.0)
    pos.exit_signal = ExitSignal.PROFIT_TARGET
    assert TradingAgent._should_exit_spread(me, pos) is True          # first cycle
    plain = _pos(130.0, playbook="")
    plain.exit_signal = ExitSignal.PROFIT_TARGET
    assert TradingAgent._should_exit_spread(me, plain) is False       # vote 1 of 3


def test_premarket_brief_line():
    from trading_agent import session_brief as sb
    base = dict(today=date(2026, 11, 24), preset=PRE)
    hot = sb.build_premarket(dict(base, market_state={"state": "DEFENSIVE", "inputs": {"vix": 26.6},
                                                      "gate": {"allowed_strategies": []}}))
    assert "Same-day momentum (SPY 0DTE" in hot and "VIX 26.6 ≥ 25" in hot
    calm = sb.build_premarket(dict(base, market_state={"state": "NORMAL", "inputs": {"vix": 17.0},
                                                       "gate": {"allowed_strategies": []}}))
    assert "VIX 17.0 < 25 — no trades" in calm


@pytest.mark.parametrize("day, want", [
    (date(2026, 11, 25), "15:25"),     # full session: the configured time
    (date(2026, 11, 27), "12:25"),     # Friday after Thanksgiving closes 13:00
    (date(2026, 11, 26), "15:25"),     # holiday: no session, keep the configured time
])
def test_effective_close_follows_early_closes(day, want):
    assert sdm.effective_close(day, "15:25").strftime("%H:%M") == want


def test_half_day_blocks_late_entries_and_forces_the_close():
    assert sdm.past_close(datetime(2026, 11, 27, 12, 26), "15:25")
    assert not sdm.past_close(datetime(2026, 11, 27, 12, 24), "15:25")
    assert not sdm.past_close(datetime(2026, 11, 25, 14, 30), "15:25")


def test_effective_close_survives_a_calendar_failure(monkeypatch):
    from trading_agent import calendar_utils

    def boom(d):
        raise RuntimeError("calendar down")
    monkeypatch.setattr(calendar_utils, "session_close_et", boom)
    assert sdm.effective_close(date(2026, 11, 27), "15:25").strftime("%H:%M") == "15:25"


def test_brief_shows_the_half_day_close():
    from trading_agent import session_brief as sb
    txt = sb.build_premarket(dict(today=date(2026, 11, 27), preset=PRE,
                                  market_state={"state": "DEFENSIVE", "inputs": {"vix": 26.4},
                                                "gate": {"allowed_strategies": []}}))
    assert "closes by 12:25" in txt


def test_stage_alerts_without_the_entry_counter(tmp_path, monkeypatch):
    """2026-11-25: the stage ran before _begin_entry_gates created the
    hourly counter and raised after the order was submitted, so the open
    alert never went out. Since 2026-11-28 the stage does not count toward
    the hourly limit at all; _count_entry still creates a missing counter."""
    me = _agent(tmp_path, monkeypatch)
    me._count_entry = lambda tk: pytest.fail("same-day entries are not rate-limited")
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted" and len(me.alerts) == 1
    bare = SimpleNamespace(_entry_scope_key=lambda tk: "__all__")
    TradingAgent._count_entry(bare, "SPY")
    assert bare._entries_by_scope == {"__all__": 1}


# ── 5. more tickers (2026-12-02, skill 72 §4 "More tickers") ──────────────

MULTI = replace(PRE, same_day_tickers=("SPY", "QQQ", "IWM"), same_day_max_open=2,
                same_day_width_pct=0.0068)


def test_ticker_list_width_and_tag():
    assert PRE.same_day_ticker_list() == ("SPY",)
    assert MULTI.same_day_ticker_list() == ("SPY", "QQQ", "IWM")
    assert PRE.same_day_width_for(275.0) == 5.0
    assert MULTI.same_day_width_for(275.0) == pytest.approx(1.87)
    assert MULTI.same_day_width_for(0.0) == 5.0
    tag = MULTI.to_summary_line()
    assert "SameDay SPY,QQQ,IWM" in tag and "≤2 open" in tag and "0.68% wide" in tag
    assert "open" not in PRE._same_day_tag().split("SameDay SPY")[1].split("@")[0]


def test_multi_ticker_validation():
    ok = _coerce_overrides({"same_day_tickers": ["spy", " qqq"], "same_day_max_open": 2,
                            "same_day_width_pct": 0.0068})
    assert ok == {"same_day_tickers": ("SPY", "QQQ"), "same_day_max_open": 2,
                  "same_day_width_pct": 0.0068}
    assert _coerce_overrides({"same_day_tickers": "SPY", "same_day_max_open": 0,
                              "same_day_width_pct": 0.2}) == {}
    assert _coerce_overrides({"same_day_tickers": ["SPY", ""], "same_day_max_open": True}) == {}


def test_state_path_per_ticker(tmp_path, monkeypatch):
    monkeypatch.setattr(sdm, "STATE_PATH", tmp_path / "same_day_state.json")
    assert sdm.state_path("SPY") == tmp_path / "same_day_state.json"
    assert sdm.state_path("QQQ") == tmp_path / "same_day_state_QQQ.json"


def test_same_day_open_counts_only_same_day_positions():
    from trading_agent.agent import _same_day_open
    mr = {"positions": [{"underlying": "QQQ", "playbook": sdm.PLAYBOOK},
                        {"underlying": "SPY", "playbook": "quality_lows"},
                        {"underlying": "XLF", "playbook": ""}], "closed": []}
    assert _same_day_open(mr) == 1
    assert _same_day_open({**mr, "closed": [{"underlying": "QQQ"}]}) == 0
    assert _same_day_open({}) == 0


def test_stage_on_another_ticker_keeps_its_own_state_and_width(tmp_path, monkeypatch):
    me = _agent(tmp_path, monkeypatch, preset=MULTI)
    sdm.save_state(sdm.SameDayState(day="2026-11-24", open_ref=718.0), sdm.state_path("QQQ"))
    res = TradingAgent._stage_same_day(me, 28533.0, 28533.0, "paper", True, {}, set(), ticker="QQQ")
    assert res["ticker"] == "QQQ" and res["execution"]["status"] == "submitted"
    assert me.sent[0].plan.spread_width == 5.0               # 722 × 0.68 % ≈ 4.91 → nearest strike
    assert sdm.load_state(date(2026, 11, 24), sdm.state_path("QQQ")).slots_used == ["10:00"]
    assert sdm.load_state(date(2026, 11, 24)).slots_used == []          # SPY untouched


@pytest.mark.parametrize("held, this_cycle", [
    ({"positions": [{"underlying": "QQQ", "playbook": sdm.PLAYBOOK}], "closed": []}, []),
    ({}, [{"ticker": "IWM", "execution": {"status": "submitted"}}]),
])
def test_cap_counts_held_and_this_cycle(tmp_path, monkeypatch, held, this_cycle):
    me = _agent(tmp_path, monkeypatch, preset=replace(MULTI, same_day_max_open=1))
    me._same_day_results = this_cycle
    res = TradingAgent._stage_same_day(me, 28533.0, 28533.0, "paper", True, held, set())
    assert res["status"] == "skipped" and "same-day cap: 1 open (max 1)" in res["reason"]
    assert not me.sent


def test_cap_ignores_rejected_attempts(tmp_path, monkeypatch):
    me = _agent(tmp_path, monkeypatch, preset=replace(MULTI, same_day_max_open=1))
    me._same_day_results = [{"ticker": "IWM", "execution": {"status": "rejected"}}]
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted"


def test_stage2_runs_every_ticker_and_survives_one_failure():
    calls, recorded, pcts = [], [], []

    def stage(*a, ticker=None):
        calls.append(ticker)
        if ticker == "QQQ":
            raise RuntimeError("chain down")
        return {"ticker": ticker, "status": "skipped"}

    me = SimpleNamespace(
        preset=MULTI, _stage_same_day=stage, _cycle_risk_pct=0.02,
        _trading_halt_result=lambda bal, mr: None,
        _market_state_skip=lambda tks, bal, mr: None,
        _set_trade_risk_pct=pcts.append,
        _exception_monitor=SimpleNamespace(record=lambda **kw: recorded.append(kw)))
    assert TradingAgent._stage2_gates(me, [], 1000.0, 1000.0, "paper", True, {}, set()) is None
    assert calls == ["SPY", "QQQ", "IWM"] and len(recorded) == 1 and "QQQ" in recorded[0]["message"]
    assert [r["ticker"] for r in me._same_day_results] == ["SPY", "IWM"] and pcts == [0.02] * 3


# ── 6. Entry cap as a share of the debit; minimum debit (2026-12-03) ───────

def _pair(long_bid, long_ask, short_bid, short_ask, k=738.0, w=5.0):
    return [{"symbol": f"SPY261203C{k:g}", "strike": k, "bid": long_bid, "ask": long_ask, "delta": 0.5},
            {"symbol": f"SPY261203C{k + w:g}", "strike": k + w, "bid": short_bid, "ask": short_ask,
             "delta": 0.2}]


def _plan(contracts, **kw):
    return sdm.build_plan(ticker="SPY", expiration="2026-12-03", side="call", spot=738.0,
                          contracts=contracts, width=5.0, **kw)


@pytest.mark.parametrize("chain, live, cap_old, cap_new", [
    # 12-03 11:00: planned $1.29, live $1.35 — cancelled at +3¢, fills at +8 %.
    (_pair(2.00, 2.02, 0.73, 0.75), 1.35, 1.32, 1.39),
    # 12-03 12:30: planned $0.76, live $0.81.
    (_pair(1.00, 1.02, 0.26, 0.28), 0.81, 0.79, 0.82),
])
def test_debit_cap_takes_the_larger_of_dollars_and_percent(chain, live, cap_old, cap_new):
    from trading_agent.executor import OrderExecutor
    ex = SimpleNamespace(max_risk_pct=0.01)
    old = _plan(chain, slippage=0.03)
    new = _plan(chain, slippage=0.03, slippage_pct=0.08)
    assert old.max_debit == pytest.approx(cap_old) and new.max_debit == pytest.approx(cap_new)
    assert new.max_loss == old.max_loss                      # max loss stays at the natural
    assert not OrderExecutor._recheck_live_debit(ex, old, -live, 28800.0)[0]
    assert OrderExecutor._recheck_live_debit(ex, new, -live, 28800.0) == (True, "")


def test_debit_cap_keeps_the_dollar_floor_on_cheap_debits():
    p = _plan(_pair(0.30, 0.32, 0.01, 0.02), slippage=0.03, slippage_pct=0.08)
    assert p.max_debit == pytest.approx(0.31 + 0.03)


@pytest.mark.parametrize("min_pct, valid", [(0.0, True), (0.15, True), (0.152, True), (0.16, False)])
def test_min_debit_share_of_width(min_pct, valid):
    p = _plan(_pair(1.00, 1.02, 0.26, 0.28), min_debit_pct=min_pct)   # $0.76 on $5 = 15.2 %
    assert p.valid is valid
    if not valid:
        assert "debit $0.76 is 15% of the $5 width (min 16%)" in p.rejection_reason
        assert p.playbook == sdm.PLAYBOOK


def test_min_debit_rejects_the_12_03_iwm_slot():
    p = sdm.build_plan(ticker="IWM", expiration="2026-12-03", side="call", spot=276.65,
                       contracts=_pair(0.40, 0.41, 0.13, 0.14, k=277.0, w=2.0), width=1.88,
                       min_debit_pct=0.15)
    assert not p.valid and "14% of the $2 width" in p.rejection_reason


def test_stage_passes_the_new_fields_and_a_cheap_slot_is_rejected(tmp_path, monkeypatch):
    me = _agent(tmp_path, monkeypatch, preset=replace(PRE, same_day_min_debit_pct=0.49,
                                                      same_day_debit_slippage_pct=0.08))
    res, held = _run(me)
    assert res["execution"]["status"] == "rejected" and not me.sent[0].approved
    assert "of the $5 width (min 49%)" in me.sent[0].plan.rejection_reason
    assert "SPY" not in held
    assert sdm.load_state(date(2026, 11, 24)).slots_used == ["10:00"]   # the slot is spent


def test_min_debit_and_slippage_pct_tag_and_validation():
    pre = replace(PRE, same_day_debit_slippage_pct=0.08, same_day_min_debit_pct=0.15)
    assert "slip $0.03/8% min debit 15%W" in pre.to_summary_line()
    assert "min debit" not in PRE.to_summary_line() and "slip $0.03 " in PRE.to_summary_line()
    ok = _coerce_overrides({"same_day_debit_slippage_pct": 0.08, "same_day_min_debit_pct": 0.15})
    assert ok == {"same_day_debit_slippage_pct": 0.08, "same_day_min_debit_pct": 0.15}
    assert _coerce_overrides({"same_day_debit_slippage_pct": 0.6, "same_day_min_debit_pct": -0.1}) == {}
    assert _coerce_overrides({"same_day_min_debit_pct": True}) == {}


# ── 7. Open-risk bookkeeping counts only orders that went out (2026-12-03) ──

def test_total_risk_counts_only_sent_same_day_orders(monkeypatch):
    """12-03 11:00: SPY's order was cancelled by the live debit check, yet
    the next ticker saw "Open defined risk $129.00"."""
    from trading_agent import position_caps
    monkeypatch.setattr(position_caps, "open_defined_risk", lambda mr: 100.0)
    me = SimpleNamespace(preset=SimpleNamespace(max_total_risk_pct=0.2),
                         _submitted_risk=TradingAgent._submitted_risk, _entered=TradingAgent._entered)
    me._same_day_results = [
        {"ticker": "SPY", "max_loss": 129.0, "execution": {"status": "rejected"}},
        {"ticker": "QQQ", "max_loss": 149.0, "execution": {"status": "submitted", "qty": 1}},
        {"ticker": "IWM", "max_loss": 58.0, "execution": {"status": "dry_run", "qty": 2}},
        {"ticker": "DIA", "status": "skipped", "reason": "same-day: cap"},
    ]
    assert TradingAgent._total_risk_state(me, {}, 10_000.0) == (100.0 + 149.0 + 116.0, 2_000.0)
    me._same_day_results = None
    assert TradingAgent._total_risk_state(me, {}, 10_000.0) == (100.0, 2_000.0)


@pytest.mark.parametrize("result, want", [
    ({"execution": {"status": "submitted"}}, True), ({"execution": {"status": "dry_run"}}, True),
    ({"execution": {"status": "rejected"}}, False), ({"status": "skipped"}, False), (None, False),
])
def test_entered(result, want):
    assert TradingAgent._entered(result) is want


# ── 8. Same-day closes: first in the cycle, short ladder waits (2026-12-04) ─

def test_same_day_exits_run_first_and_keep_the_rest_in_order():
    a, b, c, d = (_pos(0.0, playbook=p) for p in ("", sdm.PLAYBOOK, "vol_band_put", sdm.PLAYBOOK))
    for s, tk in zip((a, b, c, d), "ABCD"):
        s.underlying = tk
    assert [s.underlying for s in TradingAgent._exit_order([a, b, c, d])] == ["B", "D", "A", "C"]
    assert TradingAgent._exit_order([]) == []


@pytest.mark.parametrize("playbook, signal, wait, want_wait", [
    (sdm.PLAYBOOK, ExitSignal.PROFIT_TARGET, 5.0, 5.0),
    (sdm.PLAYBOOK, ExitSignal.STOP_LOSS, 5.0, 5.0),          # stops ladder too
    (sdm.PLAYBOOK, ExitSignal.STOP_LOSS, 0.0, None),
    ("", ExitSignal.PROFIT_TARGET, 5.0, None),                # other playbooks keep 15 s
])
def test_prepare_close_sets_the_wait_on_same_day_only(playbook, signal, wait, want_wait):
    me = SimpleNamespace(preset=replace(PRE, same_day_close_wait_s=wait),
                         position_monitor=SimpleNamespace(debit_close_floor=lambda s: 34.75))
    pos = _pos(80.0, playbook=playbook)
    pos.exit_signal = signal
    TradingAgent._prepare_close(me, pos)
    assert pos.close_wait_s == want_wait
    assert pos.close_min_profit == (34.75 if signal == ExitSignal.PROFIT_TARGET else None)


def test_executor_waits_the_position_s_close_wait_per_rung():
    from tests.test_mid_exit_ladder_fit import _closer, _closing
    e, b = _closer()
    waits = []
    e._await_fill = lambda oid, wait_s=None: (waits.append(wait_s), "canceled")[1]
    s = _closing(102.5)
    s.close_wait_s = 5.0
    e._close_spread_mleg(s)
    assert waits and set(waits) == {5.0}
    waits.clear()
    e._close_spread_mleg(_closing(102.5))                     # unset → executor default
    assert waits and set(waits) == {None}


@pytest.mark.parametrize("value, want", [(5, 5.0), (2.5, 2.5), (None, None), (0, None),
                                         (-1, None), (True, None), ("5", None)])
def test_close_wait_reads_only_a_positive_number(value, want):
    from trading_agent.executor import _close_wait
    assert _close_wait(SimpleNamespace(close_wait_s=value)) == want
    assert _close_wait(object()) is None


def test_close_wait_tag_and_validation():
    assert "close wait" not in PRE.to_summary_line()
    assert "close wait 5s" in replace(PRE, same_day_close_wait_s=5.0).to_summary_line()
    assert _coerce_overrides({"same_day_close_wait_s": 5}) == {"same_day_close_wait_s": 5}
    for bad in (0, 0.5, 31, True, "5"):
        assert _coerce_overrides({"same_day_close_wait_s": bad}) == {}
