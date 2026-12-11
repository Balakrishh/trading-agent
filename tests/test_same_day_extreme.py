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


# ── TWAP / session VWAP (2026-12-11, research_credit_vol.md §21) ──────────

import pandas as pd  # noqa: E402


def _bars(rows):
    """rows: (UTC timestamp, high, low, close, volume)."""
    idx = pd.to_datetime([r[0] for r in rows], utc=True)
    return pd.DataFrame({"Open": [r[3] for r in rows], "High": [r[1] for r in rows],
                         "Low": [r[2] for r in rows], "Close": [r[3] for r in rows],
                         "Volume": [r[4] for r in rows]}, index=idx)


def test_vwap_uses_todays_regular_session_bars_only():
    bars = _bars([("2026-12-10 20:55", 700, 700, 700, 9e9),     # yesterday 15:55 ET
                  ("2026-12-11 14:25", 800, 800, 800, 9e9),     # 09:25 ET pre-market
                  ("2026-12-11 14:30", 711, 709, 710, 100),     # typical 710
                  ("2026-12-11 14:35", 713, 711, 712, 300)])    # typical 712
    got = sdm.average_levels("call", 711.5, [["09:35:00", 709.0], ["10:00:00", 711.0]],
                             bars, datetime(2026, 12, 11).date())
    assert got["session_vwap"] == pytest.approx(711.5)
    assert got["vwap_aligned"] is False                        # equal is not above
    assert got["twap_since_ref"] == 710.0 and got["twap_aligned"] is True


def test_put_side_alignment():
    got = sdm.average_levels("put", 705.0, [["09:35:00", 708.0], ["10:00:00", 706.0]])
    assert got["twap_since_ref"] == 707.0 and got["twap_aligned"] is True
    assert got["session_vwap"] is None and got["vwap_aligned"] is None


@pytest.mark.parametrize("bars", [None, pd.DataFrame(), "garbage",
                                  _bars([("2026-12-11 15:00", 711, 709, 710, 0)])])
def test_vwap_none_without_usable_bars(bars):
    got = sdm.average_levels("call", 711.0, [["09:35:00", 709.0]], bars,
                             datetime(2026, 12, 11).date())
    assert got["session_vwap"] is None and got["vwap_aligned"] is None
    assert got["twap_since_ref"] == 709.0


def test_no_side_or_prices():
    got = sdm.average_levels(None, 711.0, [])
    assert got == {"twap_since_ref": None, "twap_aligned": None,
                   "session_vwap": None, "vwap_aligned": None}


def test_stage_journals_vwap_from_the_provider(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5)),
                       [["10:30:00", 720.0]])
    me.data_provider.fetch_intraday_bars = lambda tk, iv, lookback_days=None: _bars(
        [("2026-11-24 14:30", 721, 719, 720, 100)])
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted"
    row = me.journal_kb.rows[-1]["raw_signal"]
    assert row["session_vwap"] == 720.0 and row["vwap_aligned"] is True     # spot 722, call
    assert row["twap_aligned"] is True


def test_stage_trades_when_the_bars_fetch_fails(tmp_path, monkeypatch):
    me = _with_history(_agent(tmp_path, monkeypatch, now=datetime(2026, 11, 24, 11, 5)),
                       [["10:30:00", 720.0]])

    def boom(*a, **k):
        raise RuntimeError("pricehistory down")
    me.data_provider.fetch_intraday_bars = boom
    res, _ = _run(me)
    assert res["execution"]["status"] == "submitted"
    row = me.journal_kb.rows[-1]["raw_signal"]
    assert row["session_vwap"] is None and row["twap_since_ref"] is not None
