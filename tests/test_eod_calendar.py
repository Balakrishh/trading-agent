"""2026-11-28 — end-of-day summary and session end follow the NYSE calendar.

The supervisor wakes the agent every 12 h when the market is shut; each
wake ran the EOD path, which sent "End-of-Day Summary — Saturday" (and
Sunday, Thanksgiving) recaps. On the 13:00 half day (2026-11-27) the agent
cycled until 16:05 and that day's recap never went out.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, time as dtime

import pytest

from trading_agent.agent import _eod_session_due
from trading_agent.market_hours import EASTERN, is_within_market_hours, session_close_boundary
from trading_agent.market_profile import US_MARKET_PROFILE


def _et(text):
    return datetime.fromisoformat(text).replace(tzinfo=EASTERN)


@pytest.mark.parametrize("when, due", [
    ("2026-11-28 04:05", False),   # Saturday
    ("2026-11-29 16:05", False),   # Sunday
    ("2026-11-26 16:05", False),   # Thanksgiving
    ("2026-11-27 12:59", False),   # half day, before the 13:00 close
    ("2026-11-27 13:05", True),
    ("2026-11-25 15:59", False),
    ("2026-11-25 16:05", True),
    ("2026-11-30 04:05", False),   # Monday pre-market
])
def test_eod_due_only_after_a_session_close(when, due):
    assert _eod_session_due(_et(when)) is due


def test_eod_falls_back_to_the_weekday_rule(monkeypatch):
    import trading_agent.calendar_utils as cu
    monkeypatch.setattr(cu, "session_close_et", lambda d: (_ for _ in ()).throw(RuntimeError("x")))
    assert _eod_session_due(_et("2026-11-25 16:05"))
    assert not _eod_session_due(_et("2026-11-28 16:05"))


@pytest.mark.parametrize("when, inside", [
    ("2026-11-27 12:59", True), ("2026-11-27 13:05", True), ("2026-11-27 13:06", False),
    ("2026-11-27 15:00", False), ("2026-11-25 16:05", True), ("2026-11-25 16:06", False),
    ("2026-11-26 11:00", False), ("2026-11-30 09:25", True),
])
def test_half_day_session_ends_at_the_real_close(when, inside):
    assert is_within_market_hours(_et(when)) is inside


def test_profile_without_session_close_keeps_the_fixed_window():
    plain = replace(US_MARKET_PROFILE, session_close=None)
    assert is_within_market_hours(_et("2026-11-27 15:00"), plain)
    assert session_close_boundary(_et("2026-11-27 15:00"), plain) is None


def test_session_close_failure_keeps_the_fixed_window():
    def boom(d):
        raise RuntimeError("calendar down")
    broken = replace(US_MARKET_PROFILE, session_close=boom)
    assert is_within_market_hours(_et("2026-11-27 15:00"), broken)


def test_eod_summary_not_sent_on_saturday(monkeypatch):
    from types import SimpleNamespace
    import trading_agent.agent as agent_mod
    from trading_agent.agent import TradingAgent

    class _Now:
        @staticmethod
        def now(tz=None):
            return _et("2026-11-28 04:05")
    monkeypatch.setattr(agent_mod, "datetime", _Now)
    built = []
    me = SimpleNamespace(telegram=SimpleNamespace(is_active=True),
                         _telegram_alert_already_sent_today=lambda **kw: False,
                         _build_eod_summary=lambda: built.append(1) or {"cycles_today": 5})
    TradingAgent._maybe_send_eod_summary(me)
    assert built == []
