"""2026-11-28 — fixes from the first week of the same-day playbook (skill 72, skill 28 §4).

2026-11-25: an older same-day plan (703/708 calls, already closed) claimed
the long 708 of the newer 708/713 spread; the 713 short was then stopped
out alone and the 708 long sat unmanaged until Alpaca's 15:45
auto-liquidation. The 14:00 slot opened while that leg was held, and
two slots were rejected on a 1–2 cent move.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import json

import pytest

from trading_agent import same_day_momentum as sdm
from trading_agent.agent import TradingAgent, _holds_ticker
from trading_agent.journal_reader import JournalReader
from trading_agent.position_monitor import ExitSignal, PositionMonitor, PositionSnapshot
from trading_agent.strategy_presets import PRESETS, _coerce_overrides

from tests.test_same_day_momentum import PRE, _agent, _chain, _run

C703, C708, C713 = "SPY261125C00703000", "SPY261125C00708000", "SPY261125C00713000"


def _leg(symbol, qty, pl=0.0):
    return PositionSnapshot(symbol=symbol, qty=qty, side="long" if qty > 0 else "short",
                            avg_entry_price=1.0, current_price=1.0, market_value=100.0 * qty,
                            cost_basis=100.0 * qty, unrealized_pl=pl, unrealized_plpc=0.0,
                            asset_class="us_option")


def _plan(long_sym, short_sym, debit, ts):
    return {"timestamp": ts, "risk_verdict": {"approved": True},
            "trade_plan": {"ticker": "SPY", "strategy": "Call Debit Spread", "valid": True,
                           "net_credit": -debit, "max_loss": debit * 100, "spread_width": 5.0,
                           "expiration": "2026-11-25", "playbook": sdm.PLAYBOOK,
                           "legs": [{"symbol": long_sym, "action": "buy", "strike": 1.0},
                                    {"symbol": short_sym, "action": "sell", "strike": 2.0}]}}


PLANS = [_plan(C703, C708, 2.11, "2026-11-25T15:00:25Z"),     # 10:00, closed at 10:46
         _plan(C708, C713, 1.59, "2026-11-25T17:30:42Z")]     # 12:30, held


def _mon():
    return PositionMonitor(api_key="x", secret_key="x", post_fill_grace_seconds=0,
                           debit_exit_price="mid")


# ── 1. pairing ─────────────────────────────────────────────────────────────

def test_the_full_match_wins_over_an_older_partial_plan():
    got = _mon().group_into_spreads([_leg(C708, 1, 50.0), _leg(C713, -1, -20.0)], PLANS)
    assert len(got) == 1
    sp = got[0]
    assert {l.symbol for l in sp.legs} == {C708, C713}
    assert sp.original_credit == -1.59 and sp.legs_missing == 0 and sp.playbook == sdm.PLAYBOOK
    assert sp.net_unrealized_pl == 30.0


def test_plan_order_does_not_matter():
    got = _mon().group_into_spreads([_leg(C708, 1), _leg(C713, -1)], list(reversed(PLANS)))
    assert len(got) == 1 and got[0].original_credit == -1.59


def test_a_legged_out_spread_is_flagged(caplog):
    got = _mon().group_into_spreads([_leg(C708, 1)], PLANS[1:])
    assert len(got) == 1 and got[0].legs_missing == 1
    assert "orphan leg" in caplog.text


def test_two_full_spreads_sharing_no_leg_both_match():
    plans = PLANS + [_plan("SPY261125C00716000", "SPY261125C00721000", 1.66, "2026-11-25T19:01:42Z")]
    legs = [_leg(C708, 1), _leg(C713, -1), _leg("SPY261125C00716000", 1),
            _leg("SPY261125C00721000", -1)]
    got = _mon().group_into_spreads(legs, plans)
    assert sorted(s.original_credit for s in got) == [-1.66, -1.59]
    assert all(s.legs_missing == 0 for s in got)


def test_forced_close_fires_on_an_implausible_mark(monkeypatch):
    """The lone 708 call's P&L ($393) is outside a $5 spread's range; the
    old order (plausibility first) held it past 15:25."""
    monkeypatch.setattr(sdm, "past_close", lambda now, close_et: True)
    sp = _mon().group_into_spreads([_leg(C708, 1, 393.5)], PLANS[1:])[0]
    sp.expiration = "2099-01-01"
    assert _mon()._check_exit(sp, {}, 716.0)[0] == ExitSignal.DTE_SAFETY


def test_implausible_mark_still_holds_before_the_close(monkeypatch):
    monkeypatch.setattr(sdm, "past_close", lambda now, close_et: False)
    sp = _mon().group_into_spreads([_leg(C708, 1, 393.5)], PLANS[1:])[0]
    sp.expiration = "2099-01-01"
    assert _mon()._check_exit(sp, {}, 716.0)[0] == ExitSignal.HOLD


def test_orphan_alert_once_per_spread():
    sent = []
    me = SimpleNamespace(telegram=SimpleNamespace(notify_orphan_legs=None),
                         _send_telegram_alert=lambda tk, kind, fn, **kw: sent.append((tk, kind, kw)))
    spreads = _mon().group_into_spreads([_leg(C708, 1), _leg("SPY261125C00716000", 1),
                                         _leg("SPY261125C00721000", -1)],
                                        PLANS[1:] + [_plan("SPY261125C00716000", "SPY261125C00721000",
                                                           1.66, "t")])
    TradingAgent._alert_orphan_legs(me, spreads)
    assert sent == [("SPY", "orphan_legs", {"strategy": "Call Debit Spread", "missing": 1,
                                            "legs": C708})]


# ── 3. slippage ────────────────────────────────────────────────────────────

def test_build_plan_slippage_raises_only_the_cap():
    base = sdm.build_plan(ticker="SPY", expiration="2026-11-25", side="call", spot=720.0,
                          contracts=_chain("call"), width=5.0)
    slip = sdm.build_plan(ticker="SPY", expiration="2026-11-25", side="call", spot=720.0,
                          contracts=_chain("call"), width=5.0, slippage=0.03)
    assert slip.max_debit == pytest.approx(base.max_debit + 0.03)
    assert slip.max_loss == base.max_loss and slip.net_credit == base.net_credit


def test_live_recheck_accepts_two_cents_with_the_allowance():
    """2026-11-25 11:00: planned $1.79, live $1.81 → rejected at slippage 0."""
    from trading_agent.executor import OrderExecutor
    plan = SimpleNamespace(max_debit=1.79 + 0.03, net_credit=-1.79)
    ex = SimpleNamespace(max_risk_pct=0.01)
    assert OrderExecutor._recheck_live_debit(ex, plan, -1.81, 28533.0)[0]
    assert not OrderExecutor._recheck_live_debit(ex, plan, -1.83, 28533.0)[0]
    tight = SimpleNamespace(max_debit=1.79, net_credit=-1.79)
    assert not OrderExecutor._recheck_live_debit(ex, tight, -1.81, 28533.0)[0]


def test_stage_passes_the_preset_slippage(tmp_path, monkeypatch):
    me = _agent(tmp_path, monkeypatch, preset=replace(PRE, same_day_debit_slippage=0.05))
    _run(me)
    plan = me.sent[0].plan
    assert plan.max_debit == pytest.approx(plan.max_loss / 100 + 0.05)


def test_slippage_and_vix_validation_and_tag():
    assert _coerce_overrides({"same_day_debit_slippage": 0.03, "same_day_min_vix": 0}) == {
        "same_day_debit_slippage": 0.03, "same_day_min_vix": 0}
    assert _coerce_overrides({"same_day_debit_slippage": 0.5, "same_day_min_vix": -1}) == {}
    assert "slip $0.03" in PRE.to_summary_line()
    assert "SameDay SPY any VIX" in replace(PRE, same_day_min_vix=0.0).to_summary_line()


# ── 4. one position at a time, own rate limit ──────────────────────────────

def test_holds_ticker():
    mr = {"positions": [{"underlying": "SPY"}], "closed": []}
    assert _holds_ticker(mr, "SPY") and not _holds_ticker(mr, "QQQ")
    assert not _holds_ticker({**mr, "closed": [{"underlying": "SPY"}]}, "SPY")
    assert _holds_ticker({**mr, "closed": [{"underlying": "SPY", "deferred": True}]}, "SPY")
    assert not _holds_ticker({}, "SPY")


def test_stage_skips_while_a_position_below_the_cap_is_held(tmp_path, monkeypatch):
    """2026-11-25 14:00 opened while the legged-out 708 call was held: the
    per-ticker cap is 2, so SPY was not in the dedup set."""
    me = _agent(tmp_path, monkeypatch)
    res = TradingAgent._stage_same_day(me, 28533.0, 28533.0, "paper", True,
                                       {"positions": [{"underlying": "SPY"}], "closed": []}, set())
    assert res["status"] == "skipped" and "existing position" in res["reason"] and not me.sent


@pytest.mark.parametrize("vix", [None, 12.0])
def test_vix_floor_zero_trades_every_day(tmp_path, monkeypatch, vix):
    me = _agent(tmp_path, monkeypatch, vix=vix, preset=replace(PRE, same_day_min_vix=0.0))
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted"


def test_vix_floor_still_applies_when_set(tmp_path, monkeypatch):
    res, _ = _run(_agent(tmp_path, monkeypatch, vix=None))
    assert res["status"] == "skipped" and "unavailable" in res["reason"]


def test_same_day_submissions_do_not_count_toward_the_hourly_limit(tmp_path):
    now = datetime.now(timezone.utc)
    rows = [{"action": "submitted", "ticker": "SPY", "timestamp": (now - timedelta(minutes=5)).isoformat(),
             "raw_signal": {"playbook": sdm.PLAYBOOK}},
            {"action": "submitted", "ticker": "QQQ", "timestamp": (now - timedelta(minutes=9)).isoformat(),
             "raw_signal": {"playbook": ""}}]
    fp = tmp_path / "signals.jsonl"
    fp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    r = JournalReader(str(fp))
    assert [t for t, _ in r.submissions_since(1.0)] == ["SPY", "QQQ"]
    assert [t for t, _ in r.submissions_since(1.0, exclude_playbooks=(sdm.PLAYBOOK,))] == ["QQQ"]
