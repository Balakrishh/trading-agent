"""Same-day day-extreme journal fields (skill 72 §4 "Day extreme",
research_credit_vol.md §20) — record-only, no trading decision reads them."""
from __future__ import annotations

from datetime import datetime

import pytest

from trading_agent import same_day_momentum as sdm
from tests.test_same_day_confirmation import _with_history
from tests.test_same_day_momentum import _agent, _run

NOW = datetime(2026, 12, 7, 14, 0)


def test_put_side_uses_the_day_low_first_set():
    """The 12-07 14:00 SPY shape: low 719.13 at 13:02, retested, entry at 719.93."""
    rows = [["09:35:00", 724.79], ["13:02:00", 719.13], ["13:30:00", 720.82],
            ["13:40:00", 719.13], ["14:00:00", 719.93]]
    got = sdm.day_extreme("put", rows, NOW)
    assert got["day_extreme"] == 719.13
    assert got["day_extreme_age_min"] == 58.0              # the first time, not the retest
    assert got["day_extreme_dist_pct"] == pytest.approx(0.80 / 719.93, abs=1e-6)


def test_call_side_uses_the_day_high():
    rows = [["09:35:00", 700.0], ["11:00:00", 705.0], ["13:59:30", 704.0]]
    got = sdm.day_extreme("call", rows, NOW)
    assert got == {"day_extreme": 705.0, "day_extreme_age_min": 180.0,
                   "day_extreme_dist_pct": pytest.approx(1.0 / 704.0, abs=1e-6)}


def test_a_fresh_extreme_has_age_zero_and_no_distance():
    got = sdm.day_extreme("put", [["10:00:00", 720.0], ["14:00:00", 718.0]], NOW)
    assert got["day_extreme_age_min"] == 0.0 and got["day_extreme_dist_pct"] == 0.0


@pytest.mark.parametrize("side, rows", [
    (None, [["10:00:00", 720.0]]),                          # flat tape: no side
    ("put", []),                                            # no prices yet
    ("put", [["bad", 720.0], ["10:00:00", "x"], ["10:00:00"], ["10:00:00", 0]]),
    ("put", [["14:30:00", 715.0]]),                         # only prices after now
])
def test_empty_without_a_side_or_usable_prices(side, rows):
    assert sdm.day_extreme(side, rows, NOW) == {}


def test_later_rows_are_ignored():
    rows = [["10:00:00", 720.0], ["13:00:00", 719.0], ["14:30:00", 700.0]]
    assert sdm.day_extreme("put", rows, NOW)["day_extreme"] == 719.0


def test_stage_journals_the_day_extreme(tmp_path, monkeypatch):
    """Call move to spot 722 at 11:05; the high 722.5 was set at 10:50."""
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5)),
                       [["10:30:00", 720.0], ["10:50:00", 722.5]])
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted"      # record-only: still trades
    row = me.journal_kb.rows[-1]["raw_signal"]
    assert row["day_extreme"] == 722.5 and row["day_extreme_age_min"] == 15.0
    assert row["day_extreme_dist_pct"] == pytest.approx(0.5 / 722, abs=1e-6)


def test_skipped_slots_journal_it_too(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5)),
                       [["10:30:00", 724.0]])               # last 30 min against the move
    res, _ = _run(me)
    assert res["status"] == "skipped"
    row = me.journal_kb.rows[-1]["raw_signal"]
    assert row["day_extreme"] == 724.0 and row["day_extreme_age_min"] == 35.0
