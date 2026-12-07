"""2026-11-28 — same-day move confirmation (skill 72 §4, research_credit_vol.md §12).

On the logged 0DTE quotes (2026-11-09 … 11-27, 52 trades at natural) the
momentum debit made +0.22 per $ when the last 30 minutes moved the same
way as the move since 09:35, −0.11 when they disagreed.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime

import pytest

from trading_agent import same_day_momentum as sdm
from trading_agent.strategy_presets import _coerce_overrides

from tests.test_same_day_momentum import PRE, _agent, _run

NOW = datetime(2026, 11, 24, 10, 5)


def test_price_minutes_ago():
    spots = [["09:35:10", 718.0], ["09:36:30", 719.0], ["bad", "x"], ["09:40:00", 720.5]]
    assert sdm.price_minutes_ago(spots, datetime(2026, 11, 24, 10, 10), 30) == 720.5
    assert sdm.price_minutes_ago(spots, datetime(2026, 11, 24, 10, 7), 30) == 719.0
    assert sdm.price_minutes_ago(spots, NOW, 30, fallback=718.0) == 718.0      # nothing ≤ 09:35
    assert sdm.price_minutes_ago([], NOW, 30) is None


@pytest.mark.parametrize("side, spot, past, ok", [
    ("call", 722.0, 720.0, True), ("call", 722.0, 723.0, False), ("call", 722.0, 722.0, False),
    ("put", 714.0, 716.0, True), ("put", 714.0, 713.0, False), ("call", 722.0, None, False),
    (None, 722.0, 720.0, False),
])
def test_confirmed(side, spot, past, ok):
    assert sdm.confirmed(side, spot, past) is ok


def _with_history(me, rows):
    st = sdm.load_state(NOW.date())
    st.spots = rows
    sdm.save_state(st)
    return me


def test_stage_skips_when_the_last_30_minutes_disagree(tmp_path, monkeypatch):
    """Up since 09:35 (718 → 722) but down from 724 thirty minutes ago —
    the shape of the 11-25 11:00 slot (the replay lost $104 on it)."""
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5)),
                       [["10:30:00", 724.0]])
    res, _ = _run(me)
    assert res["status"] == "skipped" and "against the call move" in res["reason"] and not me.sent
    row = me.journal_kb.rows[-1]["raw_signal"]
    assert row["confirmed"] is False and row["price_confirm_ago"] == 724.0 and row["confirm_min"] == 30


def test_stage_trades_when_they_agree(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5)),
                       [["10:30:00", 720.0]])
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted"
    assert me.journal_kb.rows[-1]["raw_signal"]["confirmed"] is True


def test_ten_oclock_slot_looks_back_to_the_reference(tmp_path, monkeypatch):
    """10:00 − 30 min is before 09:35: the 09:35 reference is the past price."""
    res, _ = _run(_agent(tmp_path, monkeypatch))
    assert res["execution"]["status"] == "submitted"


def test_confirmation_off_trades_and_still_logs(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5),
                              preset=replace(PRE, same_day_confirm_min=0)),
                       [["10:30:00", 724.0]])
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted"
    row = me.journal_kb.rows[-1]["raw_signal"]
    assert row["confirmed"] is False and row["confirm_min"] == 0


def test_every_cycle_records_the_price(tmp_path, monkeypatch):
    me = _agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 10, 40))       # between slots
    assert _run(me)[0] is None
    spots = sdm.load_state(date(2026, 11, 24)).spots
    assert len(spots) == 1 and spots[0][0] == "10:40:00"


def test_old_state_files_load(tmp_path):
    fp = tmp_path / "s.json"
    fp.write_text('{"day": "2026-11-24", "open_ref": 718.0, "slots_used": ["10:00"]}')
    st = sdm.load_state(date(2026, 11, 24), fp)
    assert st.spots == [] and st.slots_used == ["10:00"]


def test_preset_confirm_validation_and_tag():
    assert _coerce_overrides({"same_day_confirm_min": 45}) == {"same_day_confirm_min": 45}
    assert _coerce_overrides({"same_day_confirm_min": -5}) == {}
    assert _coerce_overrides({"same_day_confirm_min": 30.5}) == {}
    assert "confirm 30m" in PRE.to_summary_line()
    assert "confirm" not in replace(PRE, same_day_confirm_min=0).to_summary_line()


# ── Minimum confirming move (2026-12-06, research_credit_vol.md §19) ───────

@pytest.mark.parametrize("side, spot, past, want", [
    ("call", 722.0, 720.0, 2 / 722), ("put", 714.0, 716.0, 2 / 714),
    ("call", 722.0, 723.0, -1 / 722), ("call", 722.0, None, None), (None, 722.0, 720.0, None),
])
def test_recent_move(side, spot, past, want):
    got = sdm.recent_move(side, spot, past)
    assert got == (None if want is None else pytest.approx(want))


@pytest.mark.parametrize("side, spot, past, min_move, ok", [
    # 12-04 11:00 SPY put: +0.027 % with the move — confirmed before, not with 0.05 %.
    ("put", 730.19, 730.39, 0.0, True), ("put", 730.19, 730.39, 0.0005, False),
    # 12-04 12:30 SPY put: +0.235 %.
    ("put", 730.56, 732.28, 0.0005, True),
    ("call", 722.0, 721.638, 0.0005, True),                   # 0.0501 % passes
    ("call", 722.0, 723.0, 0.0005, False), ("call", 722.0, 722.0, 0.0, False),
])
def test_confirmed_with_a_minimum_move(side, spot, past, min_move, ok):
    assert sdm.confirmed(side, spot, past, min_move) is ok


def test_stage_skips_a_confirmation_below_the_minimum(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5),
                              preset=replace(PRE, same_day_confirm_min_move_pct=0.0005)),
                       [["10:30:00", 721.8]])                         # +0.028 % with the call move
    res, _ = _run(me)
    assert res["status"] == "skipped" and not me.sent
    assert "last 30 min +0.028% with the call move since 09:35, below the 0.05% minimum" in res["reason"]
    row = me.journal_kb.rows[-1]["raw_signal"]
    assert row["confirmed"] is False and row["confirm_min_move_pct"] == 0.0005
    assert row["recent_move_pct"] == pytest.approx(0.2 / 722, abs=1e-6)


def test_stage_trades_a_confirmation_above_the_minimum(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5),
                              preset=replace(PRE, same_day_confirm_min_move_pct=0.0005)),
                       [["10:30:00", 720.0]])                         # +0.28 %
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted"
    assert me.journal_kb.rows[-1]["raw_signal"]["confirmed"] is True


def test_against_the_move_keeps_the_old_reason(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5),
                              preset=replace(PRE, same_day_confirm_min_move_pct=0.0005)),
                       [["10:30:00", 724.0]])
    res, _ = _run(me)
    assert "last 30 min put against the call move since 09:35" in res["reason"]


def test_minimum_move_off_when_confirmation_is_off(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5),
                              preset=replace(PRE, same_day_confirm_min=0,
                                             same_day_confirm_min_move_pct=0.0005)),
                       [["10:30:00", 721.8]])
    assert _run(me)[0]["execution"]["status"] == "submitted"


def test_min_move_validation_and_tag():
    assert _coerce_overrides({"same_day_confirm_min_move_pct": 0.0005}) == {"same_day_confirm_min_move_pct": 0.0005}
    for bad in (-0.0001, 0.02, True, "0.0005"):
        assert _coerce_overrides({"same_day_confirm_min_move_pct": bad}) == {}
    assert "confirm 30m≥0.05%" in replace(PRE, same_day_confirm_min_move_pct=0.0005).to_summary_line()
    assert "≥" not in PRE._same_day_tag().split("confirm")[1]
    assert "confirm" not in replace(PRE, same_day_confirm_min=0,
                                    same_day_confirm_min_move_pct=0.0005).to_summary_line()
