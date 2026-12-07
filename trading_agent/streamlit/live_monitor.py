"""
live_monitor.py — Live Monitoring tab.

This tab is the single entry point for the trading agent.
It can Start / Stop the agent loop directly, shows real-time
account metrics, open positions, equity curve, guardrail status,
and the recent signal journal.

Agent loop design
-----------------
The agent runs in a subprocess (not a thread) so that the
270-second os._exit(1) timeout guard in run_cycle() cannot kill
the Streamlit dashboard process. Each cycle is launched as:

    python -m trading_agent.agent --env .env

State is persisted in three files:
    AGENT_RUNNING  — sentinel file; presence = agent should keep looping
    AGENT_PID      — PID of the current cycle subprocess
    AGENT_LOG      — last 200 lines of agent stdout/stderr
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
import signal
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import streamlit as st

from trading_agent.streamlit.components import (
    GUARDRAIL_NAMES,
    equity_curve_chart,
    format_ts,
    guardrail_grid,
    metric_row,
    positions_table,
    sector_regime_strip,
    ungrouped_legs_table,
)
from trading_agent.strategy_presets import (
    AGGRESSIVE,
    BALANCED,
    CONSERVATIVE,
    PRESET_FILE,
    PRESETS,
    PresetConfig,
    load_active_preset,
    save_active_preset,
)


_OCC_RE = re.compile(r"^([A-Z]{1,6})(\d{6})([CP])(\d{8})$")


def _parse_occ(symbol: str) -> Dict[str, str]:
    """
    Parse an OCC option symbol → underlying, expiration, type, strike.

    OCC format: ROOT(1-6) + YYMMDD(6) + C/P(1) + STRIKE*1000(8)
    Example:  SPY260516P00450000 → SPY, 2026-05-16, Put, 450.00

    Returns the raw symbol as fallback `underlying` if parsing fails.
    """
    m = _OCC_RE.match(symbol or "")
    if not m:
        return {
            "underlying":  symbol or "",
            "expiration": "",
            "type":       "",
            "strike":     "",
        }
    root, ymd, cp, strike = m.groups()
    return {
        "underlying":  root,
        "expiration": f"20{ymd[0:2]}-{ymd[2:4]}-{ymd[4:6]}",
        "type":        "Call" if cp == "C" else "Put",
        "strike":      f"{int(strike) / 1000:.2f}",
    }

# ---------------------------------------------------------------------------
# File-based state paths (relative to repo root)
# ---------------------------------------------------------------------------
# Live agent writes ``signals_live.jsonl`` (Phase 3 of the live↔backtest
# unification — backtests write ``signals_backtest.jsonl`` instead so
# the two streams never mingle in this dashboard or in the LLM corpus).
# Legacy ``signals.jsonl`` is read as a fallback so existing on-disk
# journal history is still surfaced after the rename.
JOURNAL_PATH        = Path("trade_journal/signals_live.jsonl")
LEGACY_JOURNAL_PATH = Path("trade_journal/signals.jsonl")
PAUSE_FLAG     = Path("PAUSED")
AGENT_RUNNING  = Path("AGENT_RUNNING")   # sentinel: agent loop is active
AGENT_PID      = Path("AGENT_PID")       # PID of the running cycle process
AGENT_LOG      = Path("AGENT_LOG")       # rolling log tail
DRY_RUN_FLAG   = Path("DRY_RUN_MODE")   # sentinel: inject DRY_RUN + FORCE_MARKET_OPEN

# Auto-refresh cadence for the live-monitor fragment. Was 30s before the
# watchdog-backed cache landed; now each rerun is O(1) on quiet ticks
# (cache hit → zero disk I/O), so we can poll aggressively for
# near-real-time UX. Override with LIVE_MONITOR_REFRESH_SECS env var if
# you're on a slow filesystem and want to back off.
REFRESH_INTERVAL   = int(os.environ.get("LIVE_MONITOR_REFRESH_SECS", "3"))
CYCLE_INTERVAL_SEC = 300  # 5-minute trading cycle

# Keyword fragments for mapping journal check strings → guardrail slots.
# These must match the EXACT strings written by ``risk_manager.evaluate``
# in lower-case.  Each fragment matched marks the row as belonging to
# that guardrail slot.  When extending: drop the fragment in
# lower-case and grep risk_manager.py to confirm the string actually
# appears.  Examples that motivated each fragment:
#   slot 0 (Plan Validity):       "Plan is structurally valid" / "Plan invalid: …"
#   slot 1 (Credit/Width):        "Credit/Width ratio 0.34 ≥ …"
#   slot 2 (Delta):               "Sold 480.0 |Δ|=0.180 ≤ 0.25"  (UNICODE Δ)
#   slot 3 (Max Loss):            "Max loss $200 ≤ 2% of …"
#   slot 4 (Paper Account):       "Account type is PAPER" / "Account type is 'live' — must be 'paper'"
#   slot 5 (Market Open):         "Market is currently OPEN" / "Market is currently CLOSED"
#   slot 6 (Bid/Ask Spread):      "Underlying bid/ask spread $0.02 < $0.05"
#   slot 7 (Buying Power):        "Buying power 40.0% used ≤ 80% limit"
_GUARDRAIL_KEYWORDS: List[List[str]] = [
    ["plan invalid", "plan is structurally valid"],
    ["credit/width", "credit ratio"],
    ["|δ|", "delta"],
    ["max loss"],
    ["account type"],
    ["market is currently"],
    ["bid/ask spread", "underlying spread"],
    ["buying power"],
]


# Per-guardrail regexes for extracting the headline numbers from the
# verbose check strings written by ``risk_manager.evaluate``.  Each
# pattern targets the SAME message format the risk manager writes today
# (see risk_manager.py:95-225).  If the format changes you must update
# the regex AND keep the contract — the dashboard relies on this to
# show "$200 ≤ $2000" instead of the raw "Max loss $200 ≤ 2% of …".
# Credit/Width is special — risk_manager writes two flavours of the
# floor label depending on whether delta-aware floors are enabled:
#   static:       "Credit/Width ratio 0.3400 ≥ 0.2"
#   delta-aware:  "Credit/Width ratio 0.3400 ≥ |Δ|×(1+edge)=0.180×1.10=0.1980"
# A single greedy regex either eats the floor (in static mode) or grabs
# the wrong number (the |Δ| value, not the final floor) in delta-aware
# mode.  Split into a head regex that locks in ratio+operator, then
# extract the LAST float from the remaining tail — works for both cases.
_RX_CW_HEAD  = re.compile(r"ratio\s+([0-9.]+)\s*([≥<])")
_RX_FLOAT    = re.compile(r"[0-9]+\.[0-9]+")
_RX_DELTA    = re.compile(r"\|Δ\|=([0-9.]+)\s*([≤>])\s*([0-9.]+)")
_RX_MAXLOSS  = re.compile(r"Max loss\s+\$([0-9.,]+)\s*([≤>])[^=]*=\$([0-9.,]+)")
_RX_BP       = re.compile(r"Buying power\s+([0-9.]+)%\s+used\s+([≤>])\s+([0-9.]+)%")
_RX_SPREAD   = re.compile(r"spread\s+\$([0-9.]+)\s*(<|>=)\s*\$([0-9.]+)")
_RX_STALE    = re.compile(r"=\s*([0-9.]+)%\s*>\s*stale threshold")
_RX_PAPER_F  = re.compile(r"is\s+'([^']+)'")


def _compact_for(name: str, state: str, detail: str) -> str:
    """Distill a verbose risk-manager check string into a value-bearing
    chip ≤ ~16 chars for the grid cell.

    Returns ``""`` when there's nothing useful to show (e.g. the cell
    has no data at all — the renderer falls back to just the emoji).
    The verbatim ``detail`` is still surfaced via the cell hover, so
    nothing is lost; the chip is for at-a-glance scanning.

    Examples (input → output)::

        Plan Validity / ok   "Plan is structurally valid"           → "valid"
        Credit/Width / ok    "Credit/Width ratio 0.3400 ≥ 0.20"     → "0.34 ≥ 0.20"
        Delta / ok           "Sold 480.0 |Δ|=0.180 ≤ 0.25"          → "Δ=0.18 ≤ 0.25"
        Max Loss / fail      "Max loss $5000 > 2% of $100,000 (=$2000)"
                                                                   → "$5000 > $2000"
        Paper / fail         "Account type is 'live' — must be …"   → "live"
        Market Open / warn   "Market is currently OPEN (FORCED — …)" → "FORCED"
        Bid/Ask / ok         "Underlying bid/ask spread $0.0200 < $0.0500 …"
                                                                   → "$0.02 < $0.05"
        Buying Power / ok    "Buying power 40.0% used ≤ 80% limit"  → "40% ≤ 80%"
    """
    if not detail or detail == "—":
        return ""

    if name == "Plan Validity":
        if state == "ok":
            return "valid"
        # detail looks like "Plan invalid: <reason>" — strip prefix
        return detail.removeprefix("Plan invalid: ")[:14] or "invalid"

    if name == "Credit/Width Ratio":
        m = _RX_CW_HEAD.search(detail)
        if m:
            ratio, op = m.group(1), m.group(2)
            try:
                ratio_short = f"{float(ratio):.2f}"
            except ValueError:
                ratio_short = ratio
            # Floor is the LAST float after the operator — handles both
            # the static floor ("0.2") and the delta-aware floor whose
            # final term is the computed product ("|Δ|×(1+edge)=…=0.1980").
            tail_text = detail[m.end():]
            floats = _RX_FLOAT.findall(tail_text)
            floor_short = ""
            if floats:
                try:
                    floor_short = f"{float(floats[-1]):.2f}"
                except ValueError:
                    floor_short = floats[-1]
            tail = f" {op} {floor_short}" if floor_short else f" {op}"
            return f"{ratio_short}{tail}"
        return ""

    if name == "Delta ≤ Max Delta":
        m = _RX_DELTA.search(detail)
        if m:
            d, op, lim = m.group(1), m.group(2), m.group(3)
            return f"Δ={float(d):.2f} {op} {lim}"
        return ""

    if name == "Max Loss ≤ 2% Equity":
        m = _RX_MAXLOSS.search(detail)
        if m:
            loss, op, allowed = m.group(1), m.group(2), m.group(3)
            return f"${loss} {op} ${allowed}"
        return ""

    if name == "Paper Account":
        if state == "ok":
            return "PAPER"
        m = _RX_PAPER_F.search(detail)
        return m.group(1) if m else "non-paper"

    if name == "Market Open":
        if state == "warn":
            return "FORCED"
        if state == "fail":
            return "CLOSED"
        return "OPEN"

    if name == "Bid/Ask Spread":
        if "STALE" in detail:
            m = _RX_STALE.search(detail)
            return f"STALE {m.group(1)}%" if m else "STALE"
        m = _RX_SPREAD.search(detail)
        if m:
            spread, op, floor = m.group(1), m.group(2), m.group(3)
            try:
                spread_short = f"${float(spread):.2f}"
                floor_short  = f"${float(floor):.2f}"
            except ValueError:
                spread_short, floor_short = f"${spread}", f"${floor}"
            disp_op = "≥" if op == ">=" else op
            return f"{spread_short} {disp_op} {floor_short}"
        return ""

    if name == "Buying Power ≤ 80%":
        m = _RX_BP.search(detail)
        if m:
            used, op, lim = m.group(1), m.group(2), m.group(3)
            return f"{float(used):.0f}% {op} {lim}%"
        return ""

    return ""


# ---------------------------------------------------------------------------
# Agent loop — runs in a background daemon thread inside the dashboard process
# ---------------------------------------------------------------------------

def _safe_read_text(fp: Path) -> str:
    """``Path.read_text`` that tolerates non-UTF-8 bytes.

    The agent-managed log files (``AGENT_LOG``, ``PAUSE_FLAG``,
    ``AGENT_PID``) are written by a chain of producers — Python's
    logging module, subprocess stdout pipes, sentinel writes — and very
    occasionally a stray non-UTF-8 byte (a Windows-1252 character from
    a vendor SDK trace, an emoji that got width-clipped, etc.) sneaks
    through. The default ``Path.read_text()`` raises ``UnicodeDecodeError``
    on such bytes and crashes the entire dashboard render. We replace
    bad bytes with U+FFFD instead so the log stays readable and the
    dashboard never goes down because of a single corrupt character.
    """
    try:
        return fp.read_text(encoding="utf-8", errors="replace")
    except (OSError, FileNotFoundError):
        return ""


def _append_log(line: str, max_lines: int = 200) -> None:
    """Append one line to AGENT_LOG, keeping only the last max_lines lines.

    Read uses ``_safe_read_text`` so a corrupt byte in the existing log
    can't lose the whole rolling buffer the way the previous strict-UTF-8
    decode + bare ``except: pass`` did. The write is always strict UTF-8
    (``write_text`` defaults), which means a malformed byte gets replaced
    by U+FFFD on the next read-then-rewrite cycle and self-heals.
    """
    try:
        existing = _safe_read_text(AGENT_LOG).splitlines() if AGENT_LOG.exists() else []
        existing.append(line.rstrip())
        AGENT_LOG.write_text(
            "\n".join(existing[-max_lines:]) + "\n",
            encoding="utf-8", errors="replace",
        )
    except Exception:
        pass


def _run_one_cycle(dry_run: bool = False) -> int:
    """
    Spawn a single agent cycle as a child process.

    Parameters
    ----------
    dry_run : bool
        When True, injects DRY_RUN=true and FORCE_MARKET_OPEN=true into the
        subprocess environment so the full agent pipeline runs — regime
        classification, option chain fetching, risk checks — but no orders
        are submitted to Alpaca. Useful for after-hours simulation.

    Returns the process exit code (0 = success, non-zero = error/timeout).
    """
    repo_root = Path(__file__).resolve().parents[2]
    cmd = [sys.executable, "-m", "trading_agent.agent"]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root) + os.pathsep + env.get("PYTHONPATH", "")

    if dry_run:
        env["DRY_RUN"] = "true"
        env["FORCE_MARKET_OPEN"] = "true"

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        # Force UTF-8 with replace on the subprocess stdout pipe so a
        # stray non-UTF-8 byte from a vendor SDK trace, an emoji
        # mid-line-buffer, or a Windows-1252 character can't propagate
        # to AGENT_LOG and crash the dashboard render. Without this
        # the default locale-encoding choice on macOS sometimes lets
        # bytes like 0x80 (€ in CP1252) slip into the log and trigger
        # UnicodeDecodeError when the live-monitor tab tries to render.
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(repo_root),
        env=env,
    )
    AGENT_PID.write_text(str(proc.pid))

    for line in proc.stdout:
        _append_log(line)

    proc.wait()
    if AGENT_PID.exists():
        AGENT_PID.unlink(missing_ok=True)
    return proc.returncode


def _agent_loop() -> None:
    """
    Background thread: run trading cycles every CYCLE_INTERVAL_SEC seconds
    while AGENT_RUNNING sentinel file exists.

    Sleeps 1 second between ticks so the loop reacts quickly to a Stop request.
    """
    _append_log(f"[{_now()}] Agent loop started (PID {os.getpid()})")

    while AGENT_RUNNING.exists():
        if PAUSE_FLAG.exists():
            _append_log(f"[{_now()}] PAUSED — skipping cycle")
            time.sleep(5)
            continue

        is_dry = DRY_RUN_FLAG.exists()
        mode_label = "DRY-RUN" if is_dry else "LIVE"
        _append_log(f"[{_now()}] --- Cycle start [{mode_label}] ---")
        rc = _run_one_cycle(dry_run=is_dry)
        _append_log(f"[{_now()}] --- Cycle end [{mode_label}] (exit={rc}) ---")

        # Wait CYCLE_INTERVAL_SEC, checking every second for a stop/pause signal
        for _ in range(CYCLE_INTERVAL_SEC):
            if not AGENT_RUNNING.exists():
                break
            time.sleep(1)

    _append_log(f"[{_now()}] Agent loop stopped")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Start / Stop helpers
# ---------------------------------------------------------------------------

def _is_loop_running() -> bool:
    """True if the background loop thread is alive (checks sentinel file)."""
    return AGENT_RUNNING.exists()


def _is_dry_run_mode() -> bool:
    return DRY_RUN_FLAG.exists()


# ---------------------------------------------------------------------------
# Orphan-agent sweep — process singleton enforcement
# ---------------------------------------------------------------------------
# Pre-2026-05-06 the dashboard's Start/Stop relied entirely on the
# AGENT_RUNNING sentinel + a daemon-thread inside Streamlit. Three
# silent failure modes:
#   1. Stop only removed the sentinel — the in-flight 18-second cycle
#      subprocess kept running, so a quick Stop→Start spawned a 2nd
#      subprocess overlapping the first.
#   2. Streamlit auto-reload (code change) killed the daemon thread but
#      reparented the cycle subprocess to init — orphan keeps running,
#      next Streamlit boot's auto-revive spawns ANOTHER subprocess on
#      top.
#   3. Opening a NEW browser session never checked for orphans from a
#      previous session.
#
# Result on 2026-05-06: 3 concurrent agent processes each running their
# own 5-min cycle loop, each submitting on the same ticker because their
# threading.Lock instances couldn't see each other.
#
# Fix: ``_sweep_orphan_agents`` runs at every Start and at session
# boot.  It (a) terminates AGENT_PID's subprocess if alive, (b)
# pkill-sweeps any stragglers matching the agent.py command line, and
# (c) clears stale sentinels so the new agent starts from a clean slate.

def _pid_is_alive(pid: int) -> bool:
    """Return True iff ``pid`` is a live process owned by us.

    Uses ``os.kill(pid, 0)`` — sends no signal, just checks deliverability.
    """
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists but we can't signal it — still treat as alive
        # so we don't accidentally stack a duplicate on top.
        return True
    except Exception:                                       # noqa: BLE001
        return False


def _terminate_pid(pid: int, timeout: float = 5.0) -> bool:
    """SIGTERM, wait up to ``timeout`` seconds, SIGKILL if still alive.

    Returns True if the process is gone after the call.
    """
    import signal
    if not _pid_is_alive(pid):
        return True
    try:
        os.kill(pid, signal.SIGTERM)
    except Exception:                                       # noqa: BLE001
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_is_alive(pid):
            return True
        time.sleep(0.1)
    # Last resort.
    try:
        os.kill(pid, signal.SIGKILL)
    except Exception:                                       # noqa: BLE001
        pass
    time.sleep(0.2)
    return not _pid_is_alive(pid)


def _ancestor_pids() -> Set[int]:
    """
    Return the set of ancestor PIDs of the current process, walking
    up the process tree via ``/proc/<pid>/stat``.

    Used by :func:`_sweep_other_streamlit_processes` to exclude the
    process tree we live in from the kill list (we don't want to
    commit suicide by SIGTERM'ing our own Streamlit parent).
    """
    ancestors: Set[int] = set()
    pid = os.getpid()
    while True:
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as fh:
                # Format: "<pid> (<cmd>) <state> <ppid> ..."
                # The cmd field can contain spaces, so split from the right.
                line = fh.read()
                rparen = line.rfind(")")
                tail = line[rparen + 2:].split()
                ppid = int(tail[1])
        except (FileNotFoundError, IndexError, ValueError, OSError):
            break
        if ppid <= 1 or ppid in ancestors:
            break
        ancestors.add(ppid)
        pid = ppid
    return ancestors


def _sweep_other_streamlit_processes() -> List[int]:
    """
    Kill OTHER ``streamlit run`` processes serving this dashboard —
    not our own Streamlit parent.

    Added 2026-05-13 after the post-mortem on the previous day's
    two-Streamlit ghost-process incident.  The agent-only sweep
    matched ``trading_agent.agent`` command lines, which caught
    orphan cycle subprocesses but NOT stale Streamlit processes
    whose daemon threads kept spawning new cycles.  Two Streamlit
    processes meant two independent 5-minute schedulers — every
    cycle racing with itself.

    Matching strategy:
      * pgrep ``streamlit run trading_agent/streamlit/app.py`` —
        the canonical entry-point invocation.
      * Exclude ``os.getpid()`` (the Python script running this
        function — wouldn't match anyway, but defensive).
      * Exclude every PID in our ancestor chain via /proc/<pid>/stat
        (the parent Streamlit process and its grandparents).  We
        absolutely never want to SIGTERM ourselves.

    Returns the list of PIDs we successfully signaled.  Errors are
    swallowed; the orphan-sweep callers don't treat Streamlit kill
    failures as fatal.
    """
    own = os.getpid()
    ancestors = _ancestor_pids() | {own}

    killed: List[int] = []
    try:
        r = subprocess.run(
            ["pgrep", "-f", "streamlit run.*trading_agent.streamlit.app"],
            capture_output=True, text=True, timeout=3,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return killed
    if r.returncode not in (0, 1):
        return killed

    pids = [
        int(ln) for ln in r.stdout.split()
        if ln.strip().isdigit()
    ]
    targets = [pid for pid in pids if pid not in ancestors]
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
            killed.append(pid)
        except (ProcessLookupError, PermissionError):
            pass

    # Brief settle + SIGKILL escalation for anything that didn't terminate.
    if killed:
        time.sleep(0.5)
        for pid in killed[:]:
            if _pid_is_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
    return killed


def _sweep_orphan_agents() -> Dict[str, Any]:
    """
    Hard-kill any orphan agent subprocesses, orphan Streamlit
    processes, and clear stale sentinels.

    Called at:
      * Start Agent button (so a stacked previous session can't survive)
      * Streamlit session boot (so a fresh browser tab starts clean)
      * Auto-revive (so we don't pile a new subprocess on an orphan)

    Sweep order
    -----------
    1. AGENT_PID file → SIGTERM (5s grace) → SIGKILL.  This is the most
       recent cycle subprocess if any.
    2. ``pkill -f agent.py`` for any straggler.  Matches command lines
       like ``python -m trading_agent.agent`` or ``python agent.py``.
       Filtered to only the user's own processes (-u $USER).
    3. ``_sweep_other_streamlit_processes()`` — kill ANOTHER Streamlit
       running the same dashboard if one exists (not us).  Added
       2026-05-13 — without this, a second Streamlit's daemon thread
       keeps spawning cycles in parallel forever.
    4. Remove AGENT_RUNNING / AGENT_PID / PAUSE_FLAG sentinels so the
       next Start writes them fresh.

    Returns a dict suitable for surfacing in the dashboard banner:
      ``{"killed_pids": [int, ...], "swept": int,
         "streamlit_killed_pids": [int, ...], "errors": [str, ...]}``.
    """
    killed: List[int] = []
    errors: List[str] = []

    # Step 1: terminate the tracked AGENT_PID subprocess if alive.
    if AGENT_PID.exists():
        try:
            tracked_pid = int(AGENT_PID.read_text().strip())
        except (OSError, ValueError) as exc:
            errors.append(f"AGENT_PID unreadable: {exc}")
            tracked_pid = -1
        if tracked_pid > 0 and _pid_is_alive(tracked_pid):
            if _terminate_pid(tracked_pid):
                killed.append(tracked_pid)
            else:
                errors.append(f"failed to terminate PID {tracked_pid}")

    # Step 2: pkill-sweep any straggler agent.py processes.
    # We TWO-PHASE the kill:
    #   (a) SIGTERM via pkill — gives the cycle a chance to clean up
    #   (b) Verify via pgrep that no matches remain
    #   (c) If matches survive → SIGKILL via pkill -9
    # Without the verify+escalate step, a single pkill TERM that races
    # the cycle's signal handler can leave straggler processes alive.
    swept = 0

    # ``-u`` filters to the current user — but only if we can reliably
    # determine who that is.  USER env var is sometimes unset under
    # systemd/launchd/Streamlit's process tree; fall back to numeric
    # uid in that case.  If neither resolves, drop the -u filter
    # entirely (acceptable on a single-tenant dev box).
    user_arg: List[str] = []
    user = os.environ.get("USER", "").strip()
    if user:
        user_arg = ["-u", user]
    else:
        try:
            uid = os.getuid()                               # noqa: SLF001
            user_arg = ["-u", str(uid)]
        except AttributeError:                              # Windows
            user_arg = []

    pkill_match = "trading_agent.agent"
    pgrep_match = pkill_match

    def _pkill(signal_arg: Optional[str] = None) -> Optional[int]:
        """Returns pkill's exit code or None on FileNotFoundError."""
        cmd = ["pkill"] + ([signal_arg] if signal_arg else []) + user_arg + [
            "-f", pkill_match,
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            return r.returncode
        except FileNotFoundError:
            return None

    def _pgrep_count() -> int:
        try:
            r = subprocess.run(
                ["pgrep"] + user_arg + ["-f", pgrep_match],
                capture_output=True, text=True, timeout=3,
            )
            if r.returncode in (0, 1):
                lines = [ln for ln in r.stdout.split("\n") if ln.strip().isdigit()]
                # Filter out our own Streamlit process so we don't
                # commit suicide if the Streamlit command line happens
                # to contain trading_agent.agent (it shouldn't, but
                # belt-and-braces).
                own_pid = os.getpid()
                return sum(1 for ln in lines if int(ln) != own_pid)
        except FileNotFoundError:
            return -1
        except Exception:                                   # noqa: BLE001
            return -1
        return 0

    # Phase (a) — SIGTERM first.
    rc = _pkill(None)
    if rc is None:
        errors.append("pkill not available — relying on AGENT_PID-tracked kill only")
    elif rc not in (0, 1):
        errors.append(f"pkill TERM exited {rc}")
    else:
        swept = 1 if rc == 0 else 0

    # Phase (b)+(c) — verify and escalate.
    if rc == 0:
        # We killed at least one — give them ~2s to exit cleanly,
        # then verify and SIGKILL if any survived.
        time.sleep(0.5)
        survivors = _pgrep_count()
        deadline = time.monotonic() + 2.0
        while survivors > 0 and time.monotonic() < deadline:
            time.sleep(0.2)
            survivors = _pgrep_count()
        if survivors > 0:
            kill_rc = _pkill("-9")
            if kill_rc is not None and kill_rc not in (0, 1):
                errors.append(f"pkill -9 exited {kill_rc}, {survivors} stragglers")
            time.sleep(0.3)
            final = _pgrep_count()
            if final > 0:
                errors.append(f"{final} agent.py processes survived even SIGKILL")

    # Step 3: kill any OTHER Streamlit processes running this app.
    # See _sweep_other_streamlit_processes for the why — two-Streamlit
    # ghost incident on 2026-05-13.
    streamlit_killed: List[int] = []
    try:
        streamlit_killed = _sweep_other_streamlit_processes()
    except Exception as exc:                                # noqa: BLE001
        errors.append(f"Streamlit sweep failed: {exc}")

    # Step 4: clear stale sentinels so the new agent boots clean.
    for sentinel in (AGENT_RUNNING, AGENT_PID, PAUSE_FLAG):
        sentinel.unlink(missing_ok=True)

    return {
        "killed_pids": killed,
        "swept": swept,
        "streamlit_killed_pids": streamlit_killed,
        "errors": errors,
    }


def _start_agent(dry_run: bool = False) -> None:
    """Write sentinels and launch the loop in a daemon thread.

    Always runs an orphan sweep first to enforce the process singleton
    invariant (see ``_sweep_orphan_agents``).  Without this, clicking
    Start while a previous Streamlit session's subprocess was still
    alive produced concurrent cycles that submitted duplicate orders.
    """
    sweep = _sweep_orphan_agents()
    if sweep["killed_pids"]:
        _append_log(
            f"[{_now()}] Killed orphan agent PID(s) "
            f"{sweep['killed_pids']} before Start"
        )
    if sweep["swept"]:
        _append_log(f"[{_now()}] pkill sweep removed straggler agent.py processes")
    if sweep.get("streamlit_killed_pids"):
        _append_log(
            f"[{_now()}] Killed stale Streamlit PID(s) "
            f"{sweep['streamlit_killed_pids']} before Start "
            "(prevents two-launcher ghost cycles — see 2026-05-13 post-mortem)"
        )
    if sweep["errors"]:
        _append_log(f"[{_now()}] Sweep errors: {sweep['errors']}")

    AGENT_RUNNING.write_text(_now())
    if dry_run:
        DRY_RUN_FLAG.write_text(_now())
    else:
        DRY_RUN_FLAG.unlink(missing_ok=True)
    t = threading.Thread(target=_agent_loop, daemon=True, name="agent-loop")
    t.start()
    st.session_state["_agent_thread"] = t


def _ensure_loop_alive_if_intended() -> bool:
    """Self-heal a zombie sentinel after a Streamlit auto-reload.

    The agent loop runs in a ``daemon=True`` thread inside the Streamlit
    process. When Streamlit's file watcher detects a code change it
    restarts the Python process — daemon threads die with the old
    process, but the on-disk ``AGENT_RUNNING`` sentinel survives. The
    new process then boots into a "looks running but isn't" state:
    the dashboard shows the Stop-Agent button and "ACTIVE [LIVE]"
    status because the sentinel exists, but no cycle subprocess ever
    spawns (the thread that would call ``_run_one_cycle`` is dead).

    This helper runs at the top of ``render_live_monitor`` and:
      1. If the sentinel says we should be running, AND
      2. No live thread is recorded in ``st.session_state``, OR the
         recorded thread is no longer alive,
      → restarts the loop in a fresh daemon thread, preserving the
        existing dry-run flag.

    Returns True iff the loop was just revived (lets the caller surface
    a one-shot info banner so the user knows what happened).
    """
    if not AGENT_RUNNING.exists():
        return False  # User has stopped — nothing to revive.

    existing = st.session_state.get("_agent_thread")
    if existing is not None and existing.is_alive():
        return False  # Already healthy — leave it alone.

    # Zombie state: sentinel says run, no live thread → revive.
    # CRITICAL: kill any orphan cycle subprocess from the prior process
    # incarnation BEFORE spawning a new daemon thread. Without this
    # sweep the Streamlit auto-reload path produced duplicate cycles
    # (orphan subprocess + new revived loop both running concurrently).
    sweep = _sweep_orphan_agents()
    if sweep["killed_pids"] or sweep["swept"]:
        _append_log(
            f"[{_now()}] Auto-revive: swept orphans before reviving "
            f"(killed={sweep['killed_pids']}, pkill_match={sweep['swept']})"
        )
    # The sweep cleared AGENT_RUNNING — re-write it so the loop knows
    # to keep looping.  DRY_RUN_FLAG isn't touched by the sweep.
    AGENT_RUNNING.write_text(_now())
    dry_run = DRY_RUN_FLAG.exists()
    t = threading.Thread(target=_agent_loop, daemon=True, name="agent-loop")
    t.start()
    st.session_state["_agent_thread"] = t
    _append_log(
        f"[{_now()}] Auto-revived agent loop after process restart "
        f"(dry_run={dry_run}). Sentinel was set but the thread had died."
    )
    return True


def _render_singleton_pill() -> str:
    """
    Return a Markdown suffix indicating how many agent processes are alive.

    Returns
    -------
    str
        ``""`` when pgrep is unavailable (e.g. Windows) — silent.
        ``" · ✓ 1 process"`` when exactly one cycle subprocess is alive.
        ``" · ⚠ N processes — orphans detected"`` when >1 (visible warning
        the operator should ▶ Stop and ▶ Start to trigger the sweep).
        ``""`` when zero processes (normal STOPPED state — no point
        showing "0 processes" in the pill since the banner already says
        STOPPED).

    Why a count, not just a boolean
    --------------------------------
    Pre-2026-05-06 the dashboard's "Stop" left orphan subprocesses
    alive and a casual operator had no signal that anything was wrong.
    The pill is the always-on visible verification — if the singleton
    invariant ever breaks again, the warning is right there in the
    status banner instead of buried in the agent log.
    """
    try:
        result = subprocess.run(
            ["pgrep", "-f", "trading_agent.agent"],
            capture_output=True, text=True, timeout=2,
        )
    except (FileNotFoundError, Exception):                  # noqa: BLE001
        return ""
    if result.returncode not in (0, 1):
        return ""
    own_pid = os.getpid()
    pids = [int(ln) for ln in result.stdout.split("\n")
            if ln.strip().isdigit() and int(ln) != own_pid]
    n = len(pids)
    if n == 0:
        return ""
    if n == 1:
        return " · ✓ singleton (1 process)"
    return (
        f" · ⚠ **{n} processes detected** — click Stop then Start to "
        "re-enforce the singleton (orphan sweep)"
    )


def _sweep_orphans_at_session_boot() -> Optional[Dict[str, Any]]:
    """One-time sweep on Streamlit session boot — fresh-browser entrypoint.

    Called at the top of ``render_live_monitor`` exactly once per
    Streamlit session (gated by ``st.session_state``).  When a user
    opens a new browser tab to the dashboard, we want them to land on
    a clean, single-process state regardless of what was running
    before — even if a previous session left orphan subprocesses
    running because of a Streamlit auto-reload, an OS-level crash, or
    a manual ``pkill streamlit``.

    Behaviour
    ---------
    * If AGENT_RUNNING is set AND the recorded AGENT_PID is alive →
      respect operator intent, leave the running agent alone, return
      ``None``.  This is the common "user just reopened the dashboard"
      case.
    * If AGENT_RUNNING is set BUT the recorded AGENT_PID is dead (or
      missing) → treat as orphan state, sweep, return the sweep result
      so the caller can flash a banner.
    * If AGENT_RUNNING is not set → sweep stragglers anyway (defensive)
      and return the sweep result if anything was killed.

    Returns the sweep dict on action, or ``None`` if no action was taken.
    """
    if st.session_state.get("_session_boot_sweep_done"):
        return None
    st.session_state["_session_boot_sweep_done"] = True

    # CRITICAL: leave the agent alone if ANY of these signals indicate
    # it's healthy.  Pre-2026-05-06 this only checked AGENT_RUNNING +
    # AGENT_PID, which produced a destructive bug: between cycles,
    # AGENT_PID is *absent* (the cycle subprocess finished, the next
    # one is 5 minutes away), so the boot sweep saw "RUNNING but no
    # PID alive" → treated it as orphan → deleted AGENT_RUNNING →
    # the daemon-thread loop's ``while AGENT_RUNNING.exists():``
    # silently exited and the agent stopped without any user action.
    #
    # Health checks (any one is sufficient to skip the sweep):
    #   1. AGENT_PID is alive → cycle subprocess in flight, definitely
    #      healthy.
    #   2. The daemon-thread reference in session_state is alive →
    #      we're in a 5-min between-cycle gap, the loop will tick
    #      again on schedule.
    #   3. The agent log was modified in the last LOOP_HEALTH_WINDOW
    #      seconds — across-process signal so even after a Streamlit
    #      auto-reload (which kills the daemon thread + clears
    #      session_state), a recently-active log proves the loop was
    #      ticking.  This catches the auto-reload-during-cycle case.
    #
    # If any signal says "healthy", return None and DO NOT sweep.
    if AGENT_RUNNING.exists():
        # Signal 1: live cycle subprocess.
        if AGENT_PID.exists():
            try:
                pid = int(AGENT_PID.read_text().strip())
                if pid > 0 and _pid_is_alive(pid):
                    return None
            except (OSError, ValueError):
                pass
        # Signal 2: live daemon thread.
        existing_thread = st.session_state.get("_agent_thread")
        if existing_thread is not None and existing_thread.is_alive():
            return None
        # Signal 3: recently-active log file.  10 minutes covers two
        # 5-min cycle intervals so a single missed cycle (e.g. a long
        # data fetch) doesn't trip the sweep.
        try:
            log_path = Path("logs") / "trading_agent.log"
            if log_path.exists():
                age_sec = time.time() - log_path.stat().st_mtime
                if age_sec < 10 * 60:
                    return None
        except Exception:                                   # noqa: BLE001
            pass

    # No health signal → genuine orphan state.  Sweep, clear sentinels,
    # surface a banner so the operator knows what was cleaned up.
    sweep = _sweep_orphan_agents()
    if sweep["killed_pids"] or sweep["swept"]:
        _append_log(
            f"[{_now()}] Session boot: swept orphans "
            f"(killed={sweep['killed_pids']}, pkill_match={sweep['swept']})"
        )
        return sweep
    return None


def _stop_agent() -> None:
    """Remove sentinel AND terminate the in-flight cycle subprocess.

    Pre-2026-05-06 this only removed the sentinel and trusted the
    daemon-thread loop to exit "soon".  In practice a Stop was followed
    by an in-flight 18-second cycle continuing to run; if the user
    clicked Start in the meantime, two cycles overlapped.  Now we also
    SIGTERM the AGENT_PID-tracked subprocess so Stop is genuinely
    synchronous from the operator's POV — when the function returns,
    no more order submissions can happen for the previous run.
    """
    AGENT_RUNNING.unlink(missing_ok=True)
    _append_log(f"[{_now()}] Stop requested from dashboard")

    # Terminate the in-flight cycle subprocess (if any) so a quick
    # Stop→Start can't overlap.
    if AGENT_PID.exists():
        try:
            pid = int(AGENT_PID.read_text().strip())
        except (OSError, ValueError):
            pid = -1
        if pid > 0 and _pid_is_alive(pid):
            if _terminate_pid(pid, timeout=5):
                _append_log(f"[{_now()}] Terminated in-flight cycle PID {pid}")
            else:
                _append_log(f"[{_now()}] FAILED to terminate cycle PID {pid}")
        AGENT_PID.unlink(missing_ok=True)


def _kill_current_cycle() -> None:
    """SIGKILL the running cycle subprocess immediately (emergency only)."""
    if AGENT_PID.exists():
        try:
            pid = int(AGENT_PID.read_text().strip())
            os.kill(pid, 9)
            _append_log(f"[{_now()}] SIGKILL sent to PID {pid}")
        except Exception as exc:
            _append_log(f"[{_now()}] Kill failed: {exc}")
        AGENT_PID.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def _get_config():
    try:
        from trading_agent.config import load_config
        return load_config()
    except Exception:
        return None


def _empty_journal_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["timestamp", "account_balance", "ticker", "action",
                 "regime", "mode", "checks_passed", "checks_failed",
                 "notes", "reason",
                 "rsi_14", "sma_50", "sma_200", "scan_results",
                 "raw_signal"]
    )


@st.cache_data(show_spinner=False)
def _parse_journal_df(path: str, version: int, mtime: float, size: int) -> pd.DataFrame:
    """
    Parse *path* into the dashboard's canonical DataFrame shape.

    The cache key is ``(path, version, mtime, size)``:
      • ``version`` is bumped by the watchdog observer on each modify/create,
        so unrelated Streamlit reruns hit the cache (zero I/O).
      • ``mtime`` + ``size`` are belt-and-suspenders for environments where
        watchdog isn't running (WATCHDOG_DISABLE=1, NFS without polling, etc.)
        — they still detect changes, just lazily on next call.
    The ``version`` arg is unused inside the function but is part of the
    cache signature; do not remove.
    """
    del version  # marker only — see docstring
    rows = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    rs = rec.get("raw_signal", {}) or {}
                    action = rec.get("action", "") or ""
                    notes_raw = rec.get("notes", "") or ""
                    reason = (rs.get("reason") or "").strip()
                    # ``notes`` is supposed to be a human-readable
                    # description of what happened. The agent's
                    # ``log_signal`` for some action types (notably
                    # ``skipped_existing``) writes notes equal to the
                    # action label itself ("skipped_existing"), which is
                    # a useless duplicate — the meaningful explanation
                    # lives in ``raw_signal.reason`` (e.g. "Existing
                    # open position or pending order"). Promote the
                    # reason whenever notes is missing or just echoes
                    # the action label, so the journal table actually
                    # tells the operator WHY a cycle was skipped.
                    if reason and (
                        not notes_raw or notes_raw.strip() == action
                    ):
                        notes = reason
                    else:
                        notes = notes_raw
                    rows.append({
                        "timestamp":       pd.to_datetime(rec.get("timestamp")),
                        "account_balance": rs.get("account_balance", 0) or 0,
                        "ticker":          rec.get("ticker", ""),
                        "action":          action,
                        "regime":          rs.get("regime", "unknown"),
                        # Empty string on legacy rows that pre-date the mode
                        # field — _guardrail_status_from_journal treats those
                        # as LIVE so historical data isn't silently filtered out.
                        "mode":            rs.get("mode", "") or "",
                        "checks_passed":   rs.get("checks_passed") or [],
                        "checks_failed":   rs.get("checks_failed") or [],
                        "notes":           notes,
                        # Keep the raw reason as a separate column so the
                        # guardrail grid's SKIPPED branch can use it without
                        # re-parsing the JSON or guessing whether ``notes``
                        # was promoted. Empty string on rows that don't have
                        # a reason field (most rejected / submitted rows).
                        "reason":          reason,
                        "rsi_14":          rs.get("rsi_14", 0) or 0,
                        "sma_50":          rs.get("sma_50", 0) or 0,
                        "sma_200":         rs.get("sma_200", 0) or 0,
                        # IVRank — 1-year percentile of current IV. Promoted
                        # to a top-level column (2026-05-15) so the guardrail
                        # grid can annotate each ticker with its IV regime
                        # (skill 04). ``None`` when the regime classifier
                        # couldn't compute IVRank (e.g. chain fetch failed
                        # or insufficient history). The grid renders ``—``
                        # in that case rather than a misleading "0.0".
                        "iv_rank":         rs.get("iv_rank"),
                        # Adaptive-scanner block. Empty dict on legacy
                        # records so downstream rendering can do truthiness
                        # checks without KeyError; populated dict on new
                        # records.
                        "scan_results":    rs.get("scan_results") or {},
                        # Full raw_signal payload preserved as a column
                        # (added 2026-05-06) so consumers like the Open
                        # Positions "Why" lookup and the "Closed Today"
                        # expander can read fields the parser doesn't
                        # explicitly project (expiration, thesis,
                        # credit_to_width_ratio, exit_signal, P&L, etc).
                        # Pre-2026-05-06 the parser only kept a handful
                        # of explicit columns so any new consumer was
                        # silently reading None and producing blank
                        # cells / all-zero panels.
                        "raw_signal":      rs,
                    })
                except (json.JSONDecodeError, KeyError):
                    continue
    except FileNotFoundError:
        return _empty_journal_df()
    del mtime, size  # silence linters — already captured in cache key

    if not rows:
        return _empty_journal_df()
    df = pd.DataFrame(rows)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _load_journal_df() -> pd.DataFrame:
    """
    Resolve the active journal path (live → legacy fallback), register
    it with the watchdog observer, and return the parsed DataFrame from
    the version-keyed cache.
    """
    # Prefer the new live-only file, fall back to legacy ``signals.jsonl``
    # so the dashboard keeps surfacing pre-rename history. Once the agent
    # has written one cycle to the new path, this naturally converges.
    if JOURNAL_PATH.exists():
        path = JOURNAL_PATH
    elif LEGACY_JOURNAL_PATH.exists():
        path = LEGACY_JOURNAL_PATH
    else:
        return _empty_journal_df()

    # Lazy watchdog import — module-level import would force watchdog
    # to be installed even for non-Streamlit users of this file.
    try:
        from trading_agent.streamlit import file_watcher
        version = file_watcher.watch(path)
    except Exception:
        version = 0   # graceful degrade: cache key falls back to mtime+size

    try:
        stat = os.stat(path)
        mtime, size = stat.st_mtime, stat.st_size
    except FileNotFoundError:
        return _empty_journal_df()

    return _parse_journal_df(str(path), version, mtime, size)


def _scanner_diagnostics_from_journal(
    df: pd.DataFrame, lookback_rows: int = 200,
) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
    """
    Project scanner output from ``signals.jsonl`` into three render-ready
    pieces: per-ticker latest verdict, aggregate reject-reason histogram,
    and per-side candidate counts.

    The latest-per-ticker frame answers *"what did the scanner find on the
    most recent cycle for SPY/QQQ/...?"* — one row per ticker with the
    near-miss credit/EV gap. The histogram answers *"across the last N
    cycles, which filter is rejecting most candidates?"* — telling you
    whether to lower edge_buffer (cw_below_floor dominates) or widen the
    Δ grid (pop_below_min dominates).
    """
    cols = ["ticker", "side", "candidates", "selected", "edge_buffer",
            "min_pop", "grid_total", "grid_priced", "top_reject",
            "top_reject_count", "near_miss_credit", "near_miss_cw",
            "near_miss_floor", "near_miss_ev", "timestamp"]
    empty = pd.DataFrame(columns=cols)
    if df.empty or "scan_results" not in df.columns:
        return empty, {}, {}

    # Restrict to records that actually carry scan_results — older
    # legacy records will silently fall out.
    has_scan = df[df["scan_results"].apply(lambda x: isinstance(x, dict) and bool(x))]
    if has_scan.empty:
        return empty, {}, {}
    has_scan = has_scan.tail(lookback_rows)

    latest_rows: Dict[str, Dict] = {}        # ticker → latest row dict
    reject_hist: Dict[str, int] = {}         # reason → count across window
    side_counts: Dict[str, int] = {}         # side  → candidates_total sum

    for _, rec in has_scan.iterrows():
        sr = rec["scan_results"] or {}
        diag = sr.get("diagnostics") or {}
        side = sr.get("side") or "—"
        side_counts[side] = side_counts.get(side, 0) + int(sr.get("candidates_total") or 0)

        for reason, count in (diag.get("rejects_by_reason") or {}).items():
            reject_hist[reason] = reject_hist.get(reason, 0) + int(count)

        nm = diag.get("best_near_miss") or {}
        rejects = diag.get("rejects_by_reason") or {}
        if rejects:
            top_r, top_c = max(rejects.items(), key=lambda kv: kv[1])
        else:
            top_r, top_c = "—", 0
        latest_rows[rec["ticker"]] = {
            "ticker":           rec["ticker"],
            "side":             side,
            "candidates":       int(sr.get("candidates_total") or 0),
            "selected":         int(sr.get("selected_index") or -1),
            "edge_buffer":      float(sr.get("edge_buffer") or 0.0),
            "min_pop":          float(sr.get("min_pop") or 0.0),
            "grid_total":       int(diag.get("grid_points_total") or 0),
            "grid_priced":      int(diag.get("grid_points_priced") or 0),
            "top_reject":       top_r,
            "top_reject_count": top_c,
            "near_miss_credit": float(nm.get("credit") or 0.0) if nm else 0.0,
            "near_miss_cw":     float(nm.get("cw_ratio") or 0.0) if nm else 0.0,
            "near_miss_floor":  float(nm.get("cw_floor") or 0.0) if nm else 0.0,
            "near_miss_ev":     float(nm.get("ev") or 0.0) if nm else 0.0,
            "timestamp":        rec["timestamp"],
        }

    latest_df = pd.DataFrame(list(latest_rows.values()), columns=cols)
    if not latest_df.empty:
        latest_df.sort_values("timestamp", ascending=False, inplace=True)
        latest_df.reset_index(drop=True, inplace=True)
    return latest_df, reject_hist, side_counts


def _render_closed_today(journal_df: pd.DataFrame) -> None:
    """
    Render the "Closed Today" expander above Open Positions.

    Skill 19 §1.2 decoupling pass #2 (2026-05-21). Source of truth is
    ``JournalReader.closes_today()`` — the same call used by the
    dashboard's realized-P&L tile and the EOD Telegram recap.
    Pre-decoupling, each of those three consumers opened the journal
    independently and applied its own filter; they drifted and the
    -$2,976 EOD phantom recap was the canonical failure (dashboard
    already had the dry-run filter, EOD did not). Now there's one
    reader; filter changes happen once.

    ``journal_df`` is kept in the signature for backward compat but
    is not used — the reader hits the journal file directly. This
    keeps the contract narrow: the reader is the source of truth
    for "what closed today", not the dashboard's possibly-stale
    cached dataframe.
    """
    del journal_df  # not used — reader hits the file directly
    from trading_agent.journal_reader import JournalReader
    closes = JournalReader(str(JOURNAL_PATH)).closes_today()
    if not closes:
        return

    # Reverse-chronological so the latest close appears at the top.
    closes = sorted(closes, key=lambda c: c.timestamp_utc, reverse=True)

    rows = []
    net_pl = 0.0
    for c in closes:
        net_pl += c.realized_pl
        rows.append({
            "Closed (ET)":  format_ts(c.timestamp_utc, with_tz=False),
            "Ticker":       c.ticker,
            "Strategy":     c.strategy,
            "Exit Signal":  c.exit_signal,
            "P&L ($)":      f"{'+' if c.realized_pl >= 0 else ''}{c.realized_pl:.2f}",
            "Reason":       c.exit_reason[:80],
            "Fill":         "complete",
        })

    label = (f"🚪 Closed Today ({len(rows)} exit"
             f"{'s' if len(rows) != 1 else ''}, net P&L "
             f"{'+' if net_pl >= 0 else ''}${net_pl:,.2f})")
    # Collapsed by default — Open Positions is the primary anchor; the
    # closes panel is a click-to-audit secondary view.
    with st.expander(label, expanded=False):
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
        if net_pl != 0:
            st.caption(
                f"Running total: {len(rows)} close{'s' if len(rows) != 1 else ''} "
                f"today · net P&L "
                f"{'+' if net_pl >= 0 else ''}${net_pl:,.2f}"
            )


def _render_stuck_position_banner(journal_df: pd.DataFrame,
                                  held_tickers: Optional[set] = None) -> None:
    """Render a red banner at the top of Open Positions when any
    position is currently stuck in a manual-intervention state.

    Skill 32 §3.5 — aggregates two failure modes:

      1. ``pdt_blocked_today`` markers from same-UTC-day close_failed
         rows (Alpaca returned code 40310100 — see skill 17 §4)
      2. ``close_cooldown_until`` rows with future deadlines (3+
         consecutive partial-fill rejections — see skill 17 §1)

    The banner shows ticker, time-since-detection, recommended
    manual action. Suppressed when no stuck positions exist (clean
    state renders nothing, no scrollbar churn).

    Reads from the journal — same source of truth the agent's
    suppression gates use, so what the banner says == what the
    agent is actually doing.
    """
    if journal_df.empty:
        return

    # Per-ticker latest stuck-state lookup. We scan all today's rows
    # and keep the most recent close_failed per ticker, then check
    # its markers. Cheaper than scanning twice for two state types.
    today_utc = datetime.now(timezone.utc).date()
    df = journal_df.copy()
    if "ticker" in df.columns:
        df = df[df["ticker"].notna()
                & (df["ticker"].astype(str).str.strip() != "")]
    if df.empty or "action" not in df.columns:
        return
    df = df[df["action"] == "close_failed"]
    if df.empty:
        return
    df = df.sort_values("timestamp")
    df = df[df["timestamp"].dt.tz_convert("UTC").dt.date == today_utc]
    if df.empty:
        return
    latest_per_ticker = df.drop_duplicates("ticker", keep="last")

    pdt_rows: List[Tuple[str, pd.Timestamp, Dict]] = []
    cooldown_rows: List[Tuple[str, pd.Timestamp, datetime, Dict]] = []
    now_utc = datetime.now(timezone.utc)
    for _, r in latest_per_ticker.iterrows():
        ticker = r.get("ticker", "")
        ts = r.get("timestamp")
        rs = r.get("raw_signal") or {}
        if not isinstance(rs, dict):
            continue
        # PDT-blocked: rs.pdt_blocked_today=True AND date matches today
        if (rs.get("pdt_blocked_today") and
                rs.get("pdt_blocked_date") ==
                today_utc.isoformat()):
            pdt_rows.append((ticker, ts, rs))
            continue
        # Cooldown active: rs.close_cooldown_until is a future ISO ts
        cooldown_until_str = rs.get("close_cooldown_until")
        if cooldown_until_str:
            try:
                cooldown_until = datetime.fromisoformat(cooldown_until_str)
                if cooldown_until.tzinfo is None:
                    cooldown_until = cooldown_until.replace(
                        tzinfo=timezone.utc
                    )
                if cooldown_until > now_utc:
                    cooldown_rows.append((ticker, ts, cooldown_until, rs))
            except (ValueError, TypeError):
                pass

    if not pdt_rows and not cooldown_rows:
        return

    # Render a single contiguous red banner. Use raw HTML rather than
    # st.error() so we can lay out multiple bullet rows with consistent
    # styling and not waste vertical space.
    lines: List[str] = [
        "<div style='background:#ffebee; border-left:4px solid #b71c1c; "
        "padding:12px 16px; border-radius:6px; margin:8px 0;'>"
        "<div style='font-weight:600; color:#b71c1c; font-size:1.05em; "
        "margin-bottom:8px;'>"
        "🚨 Position(s) need manual intervention</div>"
        "<div style='font-size:0.92em; color:#3e0000;'>"
    ]

    for ticker, ts, rs in pdt_rows:
        strategy = rs.get("strategy", "?")
        exit_signal = rs.get("exit_signal", "?")
        time_str = (
            pd.Timestamp(ts).tz_convert("UTC").strftime("%H:%M UTC")
            if ts is not None else "?"
        )
        lines.append(
            f"<div style='margin-bottom:6px;'>"
            f"<b>{ticker}</b> — PDT block (Alpaca code 40310100) at "
            f"{time_str} · {strategy} · {exit_signal}<br>"
            f"<span style='color:#7a1f1f;'>"
            f"&nbsp;&nbsp;Auto-close suppressed until UTC midnight. "
            f"To intervene now: <b>close manually in Alpaca UI</b> "
            f"(accepts a day-trade flag).</span>"
            f"</div>"
        )

    for ticker, ts, cooldown_until, rs in cooldown_rows:
        strategy = rs.get("strategy", "?")
        streak = rs.get("partial_close_streak", "?")
        threshold = rs.get("partial_close_threshold", "?")
        mins_left = max(
            0, int((cooldown_until - now_utc).total_seconds() // 60)
        )
        failed_legs_str = rs.get("close_cooldown_reason", "")[:80]
        lines.append(
            f"<div style='margin-bottom:6px;'>"
            f"<b>{ticker}</b> — Close cooldown engaged "
            f"({streak}/{threshold} partial fills) · {strategy}<br>"
            f"<span style='color:#7a1f1f;'>"
            f"&nbsp;&nbsp;Auto-close paused for <b>{mins_left} min</b>. "
            f"<b>Close manually in Alpaca UI</b> to clear the zombie "
            f"state and resume agent operation.</span>"
            f"</div>"
        )

    lines.append("</div></div>")
    st.markdown("".join(lines), unsafe_allow_html=True)


def _render_close_failures_today(journal_df: pd.DataFrame) -> None:
    """
    Render the "Close Failures Today" expander above Open Positions.

    Source of truth: journal rows where ``action == "close_failed"``
    and the timestamp is today (UTC).  These rows are written by
    ``agent.py:_journal_close_event`` when ``executor.close_spread``
    returns ``fill_status="partial"`` — typically because Alpaca
    rejected one or more legs with codes like:

      * ``40310000`` "account not eligible to trade uncovered option contracts"
      * ``40310100`` "trade denied due to pattern day trading protection"
      * Insufficient buying power on a small (sub-$25K) account.

    These rows mean **the position is still open on the broker**.
    Repeated close_failed entries for the same ticker indicate a
    "zombie" partial-fill state that the agent will park into a
    cooldown after PARTIAL_CLOSE_COOLDOWN_THRESHOLD attempts.

    Behavior
    --------
    * If no close failures today → hidden (no empty section).
    * If ≥1 → collapsible expander with the most recent attempt per
      ticker, plus a "retry count" so the operator knows when the
      cooldown will engage.  The full retry stream is in the journal
      tab below.
    """
    if journal_df is None or journal_df.empty:
        return
    if "action" not in journal_df.columns:
        return

    failures = journal_df[journal_df["action"] == "close_failed"].copy()
    if failures.empty:
        return

    today_utc = pd.Timestamp.utcnow().normalize()
    failures = failures[pd.to_datetime(failures["timestamp"], utc=True)
                        >= today_utc]
    if failures.empty:
        return

    failures = failures.sort_values("timestamp", ascending=False)

    # Group by ticker for compactness — show count + the most recent
    # attempt's reason.  The full per-attempt stream is still
    # available in the Recent Journal Entries panel.
    #
    # Cooldown surfacing
    # ------------------
    # When the most-recent ``close_failed`` row carries
    # ``close_cooldown_until``, the agent has parked the ticker into
    # the manual-intervention cooldown window (3 partial fills +
    # 60-min lockout).  Surface the deadline in the table column AND
    # render a warning banner above so the operator can't miss it.
    # Tickers in cooldown are flagged with 🚨; pre-cooldown rows
    # show the streak (e.g. "2/3") so the operator can see they're
    # one partial fill away from the lockout.
    rows = []
    cooldown_warnings: List[Tuple[str, str]] = []  # (ticker, until-ISO)
    now_utc = pd.Timestamp.utcnow()
    for ticker, group in failures.groupby("ticker", sort=False):
        latest = group.iloc[0]
        rs = latest.get("raw_signal") or {}
        if not isinstance(rs, dict):
            rs = {}
        leg_results = rs.get("leg_close_results") or []
        failed_legs = [
            lr.get("symbol", "?")
            for lr in leg_results
            if isinstance(lr, dict) and lr.get("status") != "closed"
        ]
        # Streak / threshold from the agent's bookkeeping.
        streak = rs.get("partial_close_streak")
        threshold = rs.get("partial_close_threshold")
        cooldown_until_str = rs.get("close_cooldown_until")
        cooldown_until = None
        if cooldown_until_str:
            try:
                cooldown_until = pd.to_datetime(cooldown_until_str, utc=True)
            except Exception:                                    # noqa: BLE001
                cooldown_until = None
        cooldown_active = (
            cooldown_until is not None and cooldown_until > now_utc
        )
        if cooldown_active:
            cooldown_warnings.append(
                (ticker, format_ts(cooldown_until))
            )

        # Build the streak cell — "🚨 cooldown until …" if locked,
        # "2/3" if pre-lockout, "—" if the producer doesn't carry the
        # field (legacy row before this surface was added). Formatted
        # in ET via format_ts() so it lines up with the operator's
        # market-hours frame of reference (Pi clock + log lines are ET).
        if cooldown_active:
            streak_cell = (
                f"🚨 cooldown until {format_ts(cooldown_until)}"
            )
        elif isinstance(streak, (int, float)) and isinstance(threshold, (int, float)):
            streak_cell = f"{int(streak)}/{int(threshold)}"
        else:
            streak_cell = "—"

        rows.append({
            "Last Attempt (ET)": format_ts(latest["timestamp"], with_tz=False),
            "Ticker":       ticker,
            "Strategy":     rs.get("strategy", ""),
            "Exit Signal":  rs.get("exit_signal", ""),
            "Retries":      int(len(group)),
            "Streak":       streak_cell,
            "Failed Legs":  ", ".join(failed_legs)[:80] if failed_legs else "—",
            "Reason":       (rs.get("exit_reason") or "")[:80],
        })

    label = (f"⚠️ Close Failures Today ({len(rows)} ticker"
             f"{'s' if len(rows) != 1 else ''}, "
             f"{int(len(failures))} attempt"
             f"{'s' if len(failures) != 1 else ''}"
             f"{', 🚨 ' + str(len(cooldown_warnings)) + ' in cooldown' if cooldown_warnings else ''})")
    # Auto-expand if any ticker is in active cooldown — that's a
    # manual-intervention signal that shouldn't be hidden behind a
    # click.  Otherwise stay collapsed by default (symmetric with
    # "Closed Today").
    with st.expander(label, expanded=bool(cooldown_warnings)):
        # Bright warning banner per cooldown'd ticker — operator should
        # see this even if they don't read the table.
        for ticker, until_str in cooldown_warnings:
            st.error(
                f"🚨 **{ticker} is in 60-min auto-close cooldown until "
                f"{until_str}.** The position is still open on the "
                "broker. The executor will NOT retry until the "
                "deadline passes. Manually flat the position on the "
                "Alpaca UI to clear the zombie state — naive retry is "
                "hopeless because Alpaca's reason (PDT / uncovered / "
                "insufficient buying power) doesn't lift on its own."
            )
        st.caption(
            "These positions are **still open** on the broker — the "
            "executor's DELETE was rejected (typically PDT, uncovered, "
            "or insufficient buying power).  The agent parks each "
            "ticker into a 60-min cooldown after 3 consecutive partial "
            "fills; the **Streak** column shows progress toward the "
            "lockout.  Until then, manually flat the position on "
            "Alpaca's UI to clear the zombie state."
        )
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)


def _render_cycle_staleness_beacon(
    journal_df: pd.DataFrame, loop_running: bool,
) -> None:
    """
    Render an at-a-glance health check based on the journal's most
    recent entry age.

    Why this exists
    ---------------
    A silently-dead agent process looks identical to a healthy one
    between 5-min cycles.  The orphan sweep catches a process that
    crashed AND failed to clean up its sentinel — but a process that
    simply hung in the middle of an LLM call or a Schwab fetch keeps
    the sentinel alive while making no progress.  The journal is the
    single source of truth for "the cycle actually finished" because
    every cycle writes at LEAST one row (skipped, submitted, rejected,
    error — they all journal).  Therefore:

      * journal mtime newer than 5 min  → healthy cycle cadence
      * 5-10 min old                    → late, surface a warning
      * 10+ min old                     → almost certainly stalled,
                                           surface an error

    Suppression
    -----------
    * ``loop_running=False``: operator stopped the agent on purpose;
      a stale journal is expected and rendering a warning would
      generate alarm fatigue.
    * Empty journal: brand-new install before any cycle has fired.

    UI shape
    --------
    A single ``st.warning`` / ``st.error`` line (no expander) sitting
    below the metric row so the operator can't miss it.  Carries the
    age in minutes + the wall-clock timestamp of the last entry +
    a "check logs" hint.
    """
    if not loop_running:
        return
    if journal_df is None or journal_df.empty:
        return
    if "timestamp" not in journal_df.columns:
        return

    try:
        latest_ts = pd.to_datetime(journal_df["timestamp"], utc=True).max()
        if pd.isna(latest_ts):
            return
        now = pd.Timestamp.utcnow()
        age_sec = (now - latest_ts).total_seconds()
    except Exception:                                            # noqa: BLE001
        return

    age_min = age_sec / 60.0
    # Show the latest-event time as a full ET timestamp so an operator
    # eyeballing the beacon at 09:30 the next morning can tell the
    # "last entry was 18:02 yesterday" from "last entry was 09:02
    # today" — pre-2026-05-15 this was HH:MM:SS UTC only.
    when = format_ts(latest_ts)

    # Thresholds match the comment above.  Tighter than the 270s
    # cycle hard-guard so a single hung cycle still surfaces — we
    # don't want to wait until the second hang before warning.
    if age_min >= 10.0:
        st.error(
            f"🛑 **Agent appears stalled — last journal entry was "
            f"{age_min:.1f} min ago** (at {when}). The 5-min cycle "
            "should have fired by now. Check `logs/trading_agent.log` "
            "for the last cycle's output, then **Stop** and **Start** "
            "the agent to recover. The orphan sweep on Start will "
            "kill any hung subprocess."
        )
    elif age_min >= 5.0:
        st.warning(
            f"⏰ Last journal entry was {age_min:.1f} min ago "
            f"(at {when}). One cycle may have skipped — keep an eye "
            "on the next 5-min mark. If it doesn't recover, restart."
        )


def _render_scanner_diagnostics_panel(journal_df: pd.DataFrame) -> None:
    """
    Render the "Adaptive Scanner Diagnostics" expander. No-op-friendly:
    when no records carry ``scan_results`` the panel renders an info
    message instead of disappearing — so users running an older agent
    binary aren't left wondering why the panel is empty.
    """
    with st.expander("🔬 Adaptive Scanner Diagnostics", expanded=False):
        if journal_df.empty:
            st.info("No journal entries yet.")
            return

        latest_df, reject_hist, side_counts = _scanner_diagnostics_from_journal(
            journal_df, lookback_rows=200,
        )
        if latest_df.empty:
            st.info(
                "No `scan_results` in the recent journal. The agent may be "
                "running in static-mode (set `SCAN_MODE=adaptive` in the "
                "Strategy Profile to enable the scanner) or you haven't "
                "completed a cycle since upgrading to the diagnostics build."
            )
            return

        # ── Top: per-ticker latest verdict ─────────────────────────────
        st.caption(
            "Latest scanner verdict per ticker (most recent cycle). "
            "**Near-miss** = the highest-EV candidate that *only* failed "
            "the C/W floor — closing the gap between **near_miss_cw** and "
            "**near_miss_floor** is the lever (lower `EDGE_BUFFER`, or wait)."
        )
        # Format floats compactly without copying the full df.
        display = latest_df.copy()
        for col, fmt in (
            ("edge_buffer",      "{:.2%}"),
            ("min_pop",          "{:.2%}"),
            ("near_miss_cw",     "{:.4f}"),
            ("near_miss_floor",  "{:.4f}"),
            ("near_miss_ev",     "{:+.4f}"),
            ("near_miss_credit", "${:.2f}"),
        ):
            display[col] = display[col].apply(
                lambda v, f=fmt: (f.format(v) if v else "—")
            )
        # Drop the timestamp column from the visible table (keeps the row
        # narrow); we display recency implicitly via sort order.
        visible_cols = [c for c in latest_df.columns if c != "timestamp"]
        st.dataframe(
            display[visible_cols],
            width='stretch',
            hide_index=True,
        )

        # ── Bottom: aggregate reject histogram + side counts ──────────
        col_h, col_s = st.columns([3, 1])
        with col_h:
            st.caption("Reject reasons across the last 200 cycles "
                       "(higher = more candidates rejected by that filter).")
            if reject_hist:
                hist_df = pd.DataFrame(
                    sorted(reject_hist.items(), key=lambda kv: -kv[1]),
                    columns=["reason", "count"],
                )
                st.bar_chart(hist_df.set_index("reason"))
            else:
                st.caption("(No rejects recorded — every cycle passed.)")
        with col_s:
            st.caption("Total candidates by side (last 200 cycles).")
            if side_counts:
                side_df = pd.DataFrame(
                    sorted(side_counts.items(), key=lambda kv: -kv[1]),
                    columns=["side", "candidates"],
                )
                st.dataframe(side_df, width='stretch', hide_index=True)
            else:
                st.caption("—")


def _guardrail_grid_from_journal(
    df: pd.DataFrame,
    *,
    current_mode: Optional[str] = None,
    window_minutes: int = 10,
    held_tickers: Optional[set] = None,
) -> List[Dict]:
    """One row per ticker for the most recent cycle.

    The "most recent cycle" is defined as every journal row within
    ``window_minutes`` of the latest timestamp (after filtering by
    ``current_mode``).  We then keep the last row per ticker so a
    ticker that was journaled twice in the same cycle (e.g. once as
    ``rejected`` then once on a retry) shows the most recent verdict.

    Each result dict has the shape::

        {
          "ticker":    str,
          "timestamp": pd.Timestamp,
          "regime":    str,
          "approved":  bool,
          "cells":     List[{"name": str, "state": str, "detail": str}],
        }

    where ``state`` is one of ``"ok" | "warn" | "fail"`` — the same
    contract as :func:`guardrail_cards` so the renderer can colour
    cells uniformly.

    The grid is ordered alphabetically by ticker for stable presentation
    across cycles (sorting by approved/state would make the table jump
    around as guardrail outcomes flip from cycle to cycle).
    """
    if df.empty:
        return []
    if current_mode is not None and "mode" in df.columns:
        # Case-insensitive comparison — pre-2026-05-07 the journal had a
        # mix of "LIVE" (from _log_signal) and "live" (from
        # _journal_close_event) for the same conceptual mode, and a
        # strict equality filter dropped close rows from the LIVE view.
        # That broke the supersede-PENDING-on-close logic below because
        # close events vanished from the df before the lookup ran.
        # Both writers now emit uppercase, but rows journaled before the
        # fix still exist on disk; normalising on read keeps them
        # readable.  fillna("") then replace("", "LIVE") preserves the
        # legacy "no-mode-tag means LIVE" interpretation for rows that
        # pre-date the mode field entirely.
        normalised = (df["mode"].fillna("").astype(str)
                      .str.upper().replace("", "LIVE"))
        target = current_mode.upper()
        df = df[normalised == target]
        if df.empty:
            return []

    # Drop orphan event-only rows (cycle_error / after_hours_shutdown
    # entries) before computing the latest cycle timestamp. Those rows
    # have no ticker/action/checks_passed and otherwise drag max_ts
    # forward — producing a phantom "blank-ticker ✅APPROVED" row in
    # the grid because drop_duplicates("ticker") collapses all the
    # null-ticker rows into one and the cells default to ok when both
    # checks_passed and checks_failed are empty.
    if "ticker" in df.columns:
        df = df[df["ticker"].notna() & (df["ticker"].astype(str).str.strip() != "")]
        if df.empty:
            return []

    df = df.sort_values("timestamp")
    max_ts = df["timestamp"].max()
    cutoff = max_ts - pd.Timedelta(minutes=window_minutes)
    latest = df[df["timestamp"] >= cutoff]
    latest = latest.drop_duplicates("ticker", keep="last")

    # Build a per-ticker lookup of "the most recent submitted entry
    # trade" from the FULL journal (not just the latest cycle window).
    # Used to substitute meaningful entry-trade details into rows where
    # the latest action was ``skipped_existing`` — the user wants to
    # see what was true *when the open position was opened*, not a
    # blank "we skipped this cycle because the position exists".
    #
    # Stale-PENDING fix (2026-05-07)
    # ------------------------------
    # An entry trade is "current" only until the position is closed.
    # If a ``closed`` (or ``close_failed`` zombie eventually resolved)
    # row appears for the same ticker AFTER the entry trade, the
    # position is gone and the entry-trade lookup must NOT treat the
    # ticker as having a current position.  Without this filter the
    # grid renders ⏳ PENDING for tickers whose orders closed days ago
    # — the entry trade is still in the journal, and the ticker isn't
    # in held_tickers (because the position is closed), so the
    # ``skipped → not-held → PENDING`` branch fires forever.  Filtering
    # out superseded entries fixes the lie.
    last_entry_by_ticker: Dict[str, pd.Series] = {}
    if "action" in df.columns:
        # Latest closed-event timestamp per ticker.  Both ``closed`` and
        # ``close_failed`` are considered terminal: a partial-fill
        # zombie that subsequently completes will produce a follow-up
        # ``closed`` row whose timestamp wins, so this is safe.
        # ``close_failed`` rows on their own (no eventual ``closed``)
        # mean the position is still open at the broker — we treat
        # those as terminal-for-our-purposes too because the agent
        # cooldown will block further auto-closes anyway, and
        # rendering PENDING for them would also be misleading
        # (the position is held, not pending; held_tickers will
        # carry it correctly into the HOLDING branch).
        terminal_actions = ("closed", "close_failed")
        last_close_ts: Dict[str, pd.Timestamp] = {}
        terminal = df[df["action"].isin(terminal_actions)]
        if not terminal.empty:
            for ticker, grp in terminal.groupby("ticker"):
                last_close_ts[ticker] = grp["timestamp"].max()

        # An "entry trade" is a row whose action contains "submitted"
        # (the agent emits ``action="submitted"`` after a successful
        # Alpaca POST /v2/orders). Fall back to "approved" rows if no
        # submitted exists, which catches dry-run cycles where the
        # risk manager signed off but no real order was placed.
        candidate_actions = ["submitted", "approved"]
        entries = df[df["action"].isin(candidate_actions)]
        if not entries.empty:
            for ticker, grp in entries.groupby("ticker"):
                latest_entry = grp.sort_values("timestamp").iloc[-1]
                # Skip the entry if a terminal event came after it —
                # the position has been closed since.
                close_ts = last_close_ts.get(ticker)
                if close_ts is not None and close_ts >= latest_entry["timestamp"]:
                    continue
                last_entry_by_ticker[ticker] = latest_entry

    rows: List[Dict] = []
    for _, r in latest.iterrows():
        action = (r.get("action") or "").lower()
        ticker = r["ticker"]

        # Status taxonomy — derived from the journal's ``action`` field,
        # which is the single source of truth for the END outcome of
        # the cycle. We deliberately do NOT infer status from
        # ``checks_failed`` alone, because a trade can be:
        #
        #   * approved by the risk manager (checks_failed = []) AND
        #     subsequently rejected by the executor downstream
        #     (live-credit recheck failure, qty=0 sizing, fill error,
        #     Alpaca POST error). In that case the journal logs
        #     ``action="rejected"`` even though every individual
        #     guardrail passed. Treating those as APPROVED would
        #     blatantly contradict the journal.
        #
        # Status values:
        #   "approved" — action="submitted" (risk approved AND order placed)
        #   "rejected" — action="rejected"  (regardless of checks_failed
        #                content — could be pre- OR post-approval)
        #   "holding"  — action starts with "skipped" AND the ticker is
        #                actually in held_tickers AND there's an entry
        #                trade in the journal to substitute checks from
        #   "skipped"  — action starts with "skipped" but one of the
        #                holding preconditions is missing
        #   (legacy)   — falls back to checks-based heuristic for any
        #                action label we don't recognise
        if action.startswith("skipped"):
            entry = last_entry_by_ticker.get(ticker)
            ticker_is_actually_held = (
                held_tickers is None or ticker in held_tickers
            )

            # ``skipped_existing`` is special. It's the agent's pre-flight
            # dedup gate firing because ``_tickers_with_open_orders()`` /
            # ``fetch_open_positions()`` saw something at the broker
            # RIGHT NOW.  The action itself is the oracle — we don't
            # need a journal entry trade to confirm, because the agent
            # IS the journaler and would never emit ``skipped_existing``
            # without seeing existing state.
            #
            # Sub-states for skipped_existing:
            #   * held → HOLDING  (the position is filled, live)
            #   * not held → PENDING  (open order on the book, not
            #                          yet filled — typical when a
            #                          limit was placed today and the
            #                          mid hasn't moved enough)
            #
            # The journal entry trade still feeds per-cell detail when
            # available; absence falls back to em-dash cells.  XLF
            # 2026-05-07 incident: position closed yesterday, fresh
            # order placed (manually or via stale-survival), today's
            # cycle correctly emits skipped_existing — pre-fix the
            # supersede filter dropped the entry trade and the grid
            # rendered SKIPPED instead of PENDING, hiding the open
            # order from the operator.
            if action == "skipped_existing":
                if ticker_is_actually_held:
                    status = "holding"
                else:
                    status = "pending"
                if entry is not None:
                    src = entry
                    passed_list: List[str] = src.get("checks_passed") or []
                    failed_list: List[str] = src.get("checks_failed") or []
                    display_timestamp = src["timestamp"]
                    display_regime = src.get("regime") or ""
                else:
                    passed_list = []
                    failed_list = []
                    display_timestamp = r["timestamp"]
                    display_regime = r.get("regime") or ""
            else:
                # All other skipped_* actions are FILTER skips (rsi_gate,
                # bias, defense_first, by_llm, liquidation_mode).  These
                # don't imply broker state — they imply the agent's
                # internal gate rejected this cycle's trade attempt.
                # Sub-states require an unsuperseded entry trade:
                #
                #   1. holding  — entry trade exists AND ticker is held
                #   2. pending  — entry trade exists but ticker is NOT held
                #   3. skipped  — no entry trade (or superseded by a close)
                #
                # The ``last_entry_by_ticker`` lookup already filters
                # out entries that have a ``closed`` / ``close_failed``
                # event after them (skill 17), which keeps the
                # dashboard honest about positions that have been
                # closed since.  See the SPY 2026-05-07 PENDING bug.
                if entry is not None:
                    src = entry
                    passed_list = src.get("checks_passed") or []
                    failed_list = src.get("checks_failed") or []
                    display_timestamp = src["timestamp"]
                    display_regime = src.get("regime") or ""
                    if ticker_is_actually_held:
                        status = "holding"
                    else:
                        status = "pending"
                else:
                    status = "skipped"
                    passed_list = []
                    failed_list = []
                    display_timestamp = r["timestamp"]
                    display_regime = r.get("regime") or ""
        else:
            passed_list = r.get("checks_passed") or []
            failed_list = r.get("checks_failed") or []
            display_timestamp = r["timestamp"]
            display_regime = r.get("regime") or ""
            # Trust the action field — this is what the agent ACTUALLY
            # decided, after all gates including any post-approval
            # executor-side rejections. ``submitted`` means risk manager
            # approved AND the order was successfully placed at Alpaca.
            # ``rejected`` means SOMETHING blocked the trade — we don't
            # claim approved just because the risk-manager checks
            # happen to all pass. The cells below still render based
            # on the per-check passed/failed strings (so individual
            # cells can show ✅ where checks did pass), but the overall
            # verdict cell honours the journal's action.
            if action == "submitted":
                status = "approved"
            elif action == "rejected":
                status = "rejected"
            elif action == "closed":
                # Position-monitor exit fired (strike_proximity / profit_target
                # / hard_stop / regime_shift / dte_safety / expired). The grid
                # row carries the exit-signal label as the verdict and the
                # P&L + reason as the per-cell tooltip.  See
                # ``agent.py:_journal_close_event`` for the schema.
                status = "closed"
            elif action == "close_failed":
                # Executor's DELETE was rejected by Alpaca (PDT,
                # uncovered, insufficient buying power) — the position
                # is still open on the broker.  Surface this as a
                # distinct verdict so it doesn't get conflated with a
                # successful close OR a regular approval.  See the
                # close-failed action in agent.py:_journal_close_event.
                status = "close_failed"
            else:
                # Legacy / unknown action label — fall back to the
                # checks-based heuristic for backward compatibility.
                status = "rejected" if failed_list else "approved"

        # When the row is in SKIPPED status, every cell gets the same
        # neutral em-dash detail (the risk manager didn't run, so we
        # have nothing factual to claim per-guardrail). The detail
        # string surfaces the ACTUAL reason from the journal row's
        # ``reason`` column whenever it's populated — typically
        # "Existing open position or pending order" for skipped_existing
        # rows, or whatever the agent's gate logged for skipped_bias /
        # skipped_defense_first / skipped_rsi_gate. Fallback to a
        # generic message preserves behaviour on legacy rows that
        # pre-date the parser's notes/reason promotion.
        skip_detail: str = "Skipped — agent short-circuited before risk check"
        if status == "skipped":
            j_reason = (r.get("reason") or "").strip() if hasattr(r, "get") else ""
            if not j_reason:
                # Fallback to notes (which may have been promoted by
                # _parse_journal_df when reason was empty in the source).
                j_reason = (r.get("notes") or "").strip() if hasattr(r, "get") else ""
            if j_reason:
                skip_detail = f"Skipped — {j_reason}"

        cells: List[Dict] = []
        for idx, keywords in enumerate(_GUARDRAIL_KEYWORDS):
            state = "ok"
            detail = "—"
            for fcheck in failed_list:
                if any(kw in fcheck.lower() for kw in keywords):
                    state = "fail"
                    detail = fcheck[:80]
                    break
            if state == "ok":
                for pcheck in passed_list:
                    if any(kw in pcheck.lower() for kw in keywords):
                        detail = pcheck[:80]
                        break
            # Same FORCED contract as the legacy 8-card panel — see
            # risk_manager.py:155 and _guardrail_status_from_journal.
            if state == "ok" and "FORCED" in detail:
                state = "warn"
            # SKIPPED rows: replace state + detail with the row-level
            # skip context. Every cell gets the same neutral em-dash on
            # grey + the same hover tooltip with the actual reason.
            # We only enter this branch when there's no entry trade to
            # substitute from — the risk manager truly didn't run, so
            # per-guardrail claims would be misleading.
            #
            # HOLDING and PENDING rows already had their cells
            # populated from the entry trade's checks_passed list above
            # (see the ``passed_list = src.get(...)`` substitution in
            # the skipped-action branch); the cells render identically
            # to APPROVED. Only the verdict cell + palette change to
            # communicate filled vs unfilled vs skipped.
            if status == "skipped":
                state = "skipped"
                detail = skip_detail
            name = GUARDRAIL_NAMES[idx]
            cells.append({
                "name":    name,
                "state":   state,
                "detail":  detail,
                # ``summary`` is the value-bearing chip rendered inside
                # the cell next to the emoji.  ``detail`` is still the
                # full string, surfaced via the cell hover.
                "summary": _compact_for(name, state, detail),
            })
        # Pull IVRank from the row's raw_signal (or the promoted
        # ``iv_rank`` top-level column if the parser projected it).
        # Used by the grid renderer to annotate each ticker with its
        # current IV regime — high IVRank means premium is paying,
        # low IVRank means the chain isn't worth a C/W shot today.
        display_iv_rank = None
        if hasattr(r, "get"):
            display_iv_rank = r.get("iv_rank")
        if display_iv_rank is None:
            _rs_payload = r.get("raw_signal") if hasattr(r, "get") else {}
            if isinstance(_rs_payload, dict):
                display_iv_rank = _rs_payload.get("iv_rank")

        rows.append({
            "ticker":    ticker,
            "timestamp": display_timestamp,
            "regime":    display_regime,
            "iv_rank":   display_iv_rank,
            # Backward-compat: legacy callers expect a boolean
            # ``approved`` field. APPROVED, HOLDING, and PENDING all
            # represent positions where the risk manager signed off —
            # the only difference is whether the order has filled
            # (HOLDING) or is still on the book (PENDING). SKIPPED
            # (no entry-trade history) and REJECTED count as not-approved.
            "approved":  status in ("approved", "holding", "pending"),
            "status":    status,
            #            ^^^ "approved" | "rejected" | "holding"
            #                | "pending" | "skipped"
            "cells":     cells,
        })
    rows.sort(key=lambda r: r["ticker"])
    return rows


def _guardrail_status_from_journal(
    df: pd.DataFrame,
    *,
    current_mode: Optional[str] = None,
) -> List[Dict]:
    """Project the latest journal row's checks into 8 guardrail cards.

    ``current_mode`` (``"LIVE"`` or ``"DRY-RUN"``) filters the journal so
    cross-mode verdicts don't bleed through after the operator switches
    modes.  When None we fall back to the last row regardless of mode
    (preserves behaviour for callers that don't yet know the active
    mode).  Rows from before this column was introduced have
    ``mode == ""`` and are treated as LIVE for filtering.

    Each result dict carries ``state`` ∈ {"ok","warn","fail"}.  The
    dry-run forced-market-open pass is mapped to ``"warn"`` via the
    "FORCED" substring contract written by ``risk_manager.py:155``.
    """
    defaults = [
        {"name": n, "passed": True, "state": "ok", "detail": "No data"}
        for n in GUARDRAIL_NAMES
    ]
    if df.empty:
        return defaults

    if current_mode is not None and "mode" in df.columns:
        # Case-insensitive normalisation — see the same comment block in
        # _guardrail_grid_from_journal for the journal mixed-case
        # rationale.  Mirror it here so the legacy 8-card path doesn't
        # silently drop close rows when filtering by mode.
        normalised = (df["mode"].fillna("").astype(str)
                      .str.upper().replace("", "LIVE"))
        target = current_mode.upper()
        scoped = df[normalised == target]
        if scoped.empty:
            return defaults
        last = scoped.iloc[-1]
    else:
        last = df.iloc[-1]

    passed_list: List[str] = last.get("checks_passed") or []
    failed_list: List[str] = last.get("checks_failed") or []

    results = []
    for idx, keywords in enumerate(_GUARDRAIL_KEYWORDS):
        passed = True
        detail = "OK"
        for fcheck in failed_list:
            if any(kw in fcheck.lower() for kw in keywords):
                passed = False
                detail = fcheck[:70]
                break
        if passed:
            for pcheck in passed_list:
                if any(kw in pcheck.lower() for kw in keywords):
                    detail = pcheck[:70]
                    break
        # "Passed but synthetic" — keyed off the FORCED substring written
        # by risk_manager when force_market_open=True overrode a closed
        # market.  Card flips amber so the operator sees that the OK is
        # courtesy of the dry-run override, not a true open market.
        if passed and "FORCED" in detail:
            state = "warn"
        else:
            state = "ok" if passed else "fail"
        results.append({
            "name": GUARDRAIL_NAMES[idx],
            "passed": passed,
            "state": state,
            "detail": detail,
        })
    return results


# TTL for broker-state caching. Account + position data only changes when
# orders fill, which is bounded by the agent's 5-min cycle — so 30 s is
# fresh enough for the dashboard while cutting Alpaca API calls and the
# associated "Fetched N positions" log spam by ~10× (vs the 3 s fragment
# refresh interval). Override with BROKER_STATE_TTL_SECS env var.
BROKER_STATE_TTL_SECS = int(os.environ.get("BROKER_STATE_TTL_SECS", "30"))


@st.cache_resource
def _broker_fetch_marker() -> Dict:
    """Process-wide flag that records "the dashboard has fetched broker
    state at least once since this Streamlit process started".

    Lives in ``@st.cache_resource`` (NOT ``@st.cache_data`` and NOT
    ``st.session_state``) on purpose — those two scopes either die on
    Streamlit's ``cache_data.clear()`` or on browser reload (new
    session). ``cache_resource`` is process-scoped and survives both.

    Once set, ``render_live_monitor`` routes every render through the
    cached broker-fetch path. The ``ttl=30s`` on those cache_data
    decorators absorbs fragment ticks (cache hit = microseconds, no
    Alpaca call), so we still poll Alpaca at the same rate as before —
    but a page reload no longer blanks the Open-Positions table.
    """
    return {"activated": False}


@st.cache_data(ttl=BROKER_STATE_TTL_SECS, show_spinner=False)
def _fetch_account_cached(api_key: str, secret_key: str,
                          data_url: str, base_url: str) -> Dict:
    """Cached Alpaca account fetch. Cache key is the credential tuple so
    multiple environments (paper / live) cache independently.

    NOTE: this call is intentionally NOT routed through the
    market-data factory.  ``get_account_info`` is an *AccountPort*
    operation — it returns Alpaca-specific account state (equity,
    buying power, paper-vs-live flag) that has no equivalent shape on
    Schwab or Yahoo, and the executor talks to Alpaca regardless of
    which market-data provider is selected.  Hard-wiring Alpaca here
    keeps the broker-state cache reliable.
    """
    try:
        from trading_agent.market_data import MarketDataProvider
        provider = MarketDataProvider(
            alpaca_api_key=api_key,
            alpaca_secret_key=secret_key,
            alpaca_data_url=data_url,
            alpaca_base_url=base_url,
        )
        return provider.get_account_info() or {}
    except Exception as exc:
        # Re-raise so the wrapper can surface it via st.warning — caching
        # an exception would silently hide the warning for TTL seconds.
        raise RuntimeError(str(exc))


def _fetch_account(config) -> Dict:
    try:
        return _fetch_account_cached(
            config.alpaca.api_key,
            config.alpaca.secret_key,
            config.alpaca.data_url,
            config.alpaca.base_url,
        )
    except Exception as exc:
        st.warning(f"Account fetch failed: {exc}")
        return {}


def _fetch_spreads(config) -> Tuple[List[Dict], List[Dict]]:
    """
    Return (spreads, ungrouped_legs).

    `spreads` are option positions that matched a local `trade_plan_*.json`
    and were aggregated by `PositionMonitor.group_into_spreads`.

    `ungrouped_legs` are option legs in the broker account that did NOT
    match any local trade plan — typically positions opened outside the
    agent or runs whose plan files were rotated/deleted. They are still
    real money in the account, so we surface them rather than silently
    dropping them.
    """
    try:
        return _fetch_spreads_cached(
            config.alpaca.api_key,
            config.alpaca.secret_key,
            config.alpaca.base_url,
            str(config.logging.trade_plan_dir),
        )
    except Exception as exc:
        st.warning(f"Position fetch failed: {exc}")
        return [], []


@st.cache_data(ttl=BROKER_STATE_TTL_SECS, show_spinner=False)
def _fetch_spreads_cached(
    api_key: str, secret_key: str, base_url: str, trade_plan_dir: str,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Cached Alpaca position fetch + spread grouping. Cache key is the
    credential tuple + trade_plan_dir, so different paper/live envs and
    different plan directories cache independently. TTL bounds Alpaca
    API calls to ``BROKER_STATE_TTL_SECS`` (default 30 s) regardless of
    how often the dashboard fragment reruns — kills the 'Fetched N
    positions' log spam without sacrificing freshness.
    """
    from trading_agent.position_monitor import PositionMonitor
    monitor = PositionMonitor(
        api_key=api_key,
        secret_key=secret_key,
        base_url=base_url,
    )
    positions = monitor.fetch_open_positions()

    trade_plans: List[Dict] = []
    plan_dir = Path(trade_plan_dir)
    if plan_dir.exists():
        for fp in plan_dir.glob("trade_plan_*.json"):
            try:
                data = json.loads(fp.read_text())
                for entry in data.get("state_history", []):
                    # Append the FULL envelope (containing both
                    # ``trade_plan`` and ``risk_verdict``), not just the
                    # inner plan.  ``group_into_spreads`` will unwrap via
                    # ``_extract_inner_plan`` and use ``risk_verdict``
                    # to skip plans the risk manager rejected — without
                    # the envelope, a rejected plan whose legs overlap
                    # the actually-submitted plan claims those legs and
                    # the dashboard shows the rejected plan's economics
                    # (mis-attributed credit + max_loss). Pre-2026-05-15
                    # this stripped to ``entry["trade_plan"]`` only, so
                    # the risk-verdict filter never fired for the UI
                    # path — see the GLD 2026-05-15 incident where the
                    # dashboard showed cr=$1.75 / -60% instead of the
                    # real cr=$1.95 / -54%.
                    if entry.get("trade_plan"):
                        trade_plans.append(entry)
            except Exception:
                pass

    spread_objs = monitor.group_into_spreads(positions, trade_plans)

    # ``group_into_spreads`` now folds in inferred spreads for legs whose
    # trade_plan_*.json was rotated out of state_history (or never
    # existed). Each SpreadPosition carries an ``origin`` field —
    # "trade_plan" or "inferred" — that we surface in the table so the
    # operator can tell at a glance which positions have full plan
    # context vs which were reconstructed from leg structure.
    spreads = [
        {
            "underlying":        s.underlying,
            "strategy_name":     s.strategy_name,
            "original_credit":   s.original_credit,
            "net_unrealized_pl": s.net_unrealized_pl,
            "expiration":        s.expiration,
            "exit_signal":       s.exit_signal.value,
            "origin":            getattr(s, "origin", "trade_plan"),
        }
        for s in spread_objs
    ]

    # Pure leftovers — broker has these symbols but inference couldn't
    # parse them into a spread (e.g. malformed OCC symbol, unsupported
    # leg combination). These are rare; we still surface them so the
    # user knows something exists at the broker that the dashboard
    # can't classify.
    matched_symbols = {leg.symbol for s in spread_objs for leg in s.legs}
    ungrouped_legs = []
    for p in positions:
        if p.symbol in matched_symbols:
            continue
        occ = _parse_occ(p.symbol)
        ungrouped_legs.append(
            {
                "symbol":          p.symbol,
                "underlying":      occ["underlying"],
                "expiration":      occ["expiration"],
                "type":            occ["type"],
                "strike":          occ["strike"],
                "qty":             p.qty,
                "side":            p.side,
                "avg_entry_price": p.avg_entry_price,
                "current_price":   p.current_price,
                "unrealized_pl":   p.unrealized_pl,
            }
        )

    return spreads, ungrouped_legs


@st.cache_data(ttl=BROKER_STATE_TTL_SECS, show_spinner=False)
def _is_market_open_cached(api_key: str, secret_key: str,
                           data_url: str, base_url: str) -> Optional[bool]:
    """
    Cached market-open check for the dashboard's badge.

    Routed through the factory so the answer comes from whichever
    provider the operator selected for the LIVE surface.  Alpaca uses
    its `/clock` endpoint; Schwab uses `/markets?markets=equity`;
    Yahoo falls back to a Mon-Fri 9:30-16:00 ET heuristic.  Keeps the
    badge honest when MARKET_DATA_PROVIDER_LIVE != alpaca.
    """
    from trading_agent.market_data_factory import build_market_data_provider
    provider = build_market_data_provider(
        alpaca_api_key=api_key,
        alpaca_secret_key=secret_key,
        alpaca_data_url=data_url,
        alpaca_base_url=base_url,
        surface="live",
    )
    return provider.is_market_open()


def _is_market_open(config) -> Optional[bool]:
    try:
        return _is_market_open_cached(
            config.alpaca.api_key,
            config.alpaca.secret_key,
            config.alpaca.data_url,
            config.alpaca.base_url,
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Auto-refresh (non-blocking)
# ---------------------------------------------------------------------------

def _auto_refresh(interval_secs: int = REFRESH_INTERVAL) -> None:
    now = time.time()
    last = st.session_state.get("_live_last_refresh", 0)
    elapsed = now - last
    remaining = max(0, int(interval_secs - elapsed))
    if elapsed >= interval_secs:
        st.session_state["_live_last_refresh"] = now
    else:
        st.caption(f"Auto-refreshing in {remaining}s…")
        time.sleep(1)
        st.rerun()


# ---------------------------------------------------------------------------
# Strategy-Profile panel
# ---------------------------------------------------------------------------
#
# The panel writes ``STRATEGY_PRESET.json`` (next to AGENT_RUNNING) when
# the user clicks Apply.  The agent subprocess re-reads that file at the
# start of every cycle (see ``agent.TradingAgent.__init__`` →
# ``load_active_preset``), so changes take effect on the next 5-min tick
# without restarting the loop.
#
# Layout: two top-level selectboxes (risk profile + directional bias)
# plus an expander that's only meaningful when profile == "custom".

_PROFILE_OPTIONS:    List[str] = ["conservative", "balanced", "aggressive", "custom"]
_PROFILE_LABELS: Dict[str, str] = {
    "conservative": "Conservative — ~85% POP, low risk, fewer trades",
    "balanced":     "Balanced — ~75% POP, recommended baseline",
    "aggressive":   "Aggressive — ~65% POP, fat credits, gamma-sensitive",
    "custom":       "Custom — tune every knob yourself",
}

_BIAS_OPTIONS:    List[str] = ["auto", "bullish_only", "bearish_only", "neutral_only"]
_BIAS_LABELS: Dict[str, str] = {
    "auto":         "Auto — trade whatever regime classifier reports",
    "bullish_only": "Bullish only — Bull Puts + Iron Condors + MR",
    "bearish_only": "Bearish only — Bear Calls + Iron Condors + MR",
    "neutral_only": "Neutral only — Iron Condors + MR (no directional)",
}


def _parse_grid(text: str, kind: str) -> Optional[tuple]:
    """
    Parse a comma-separated grid string into a sorted unique tuple.

    ``kind`` is one of ``"int"`` (DTE values) or ``"float"`` (Δ / width %).
    Returns ``None`` on malformed input — caller should fall back to the
    seed value rather than persisting garbage.
    """
    out = []
    for tok in (text or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = int(tok) if kind == "int" else float(tok)
        except ValueError:
            return None
        out.append(v)
    if not out:
        return None
    return tuple(sorted(set(out)))


def _custom_inputs(seed: PresetConfig) -> Dict:
    """Render the Custom-mode override widgets and return a dict of values."""
    st.caption(
        "Custom overrides start from the **Balanced** baseline. Only the "
        "fields you change are persisted; everything else stays on the default."
    )

    c1, c2 = st.columns(2)
    with c1:
        max_delta = st.slider(
            "Max short-leg |Δ|", 0.05, 0.45, float(seed.max_delta), 0.01,
            help="0.15 ≈ 85% POP · 0.25 ≈ 75% POP · 0.35 ≈ 65% POP",
            key="cust_max_delta",
        )
        min_credit_ratio = st.slider(
            "Credit/Width floor", 0.10, 0.50, float(seed.min_credit_ratio), 0.05,
            help="Reject spreads whose credit / width is below this floor.",
            key="cust_min_cw",
        )
        max_risk_pct = st.slider(
            "Max account risk per trade (%)",
            0.5, 10.0, float(seed.max_risk_pct) * 100, 0.5,
            help="Hard cap on max-loss as a fraction of account equity. "
                 "Values >5% are aggressive — a 3-loser streak can draw "
                 "the account down >25%.",
            key="cust_max_risk",
        ) / 100.0
        dte_window_days = st.slider(
            "DTE window ± (days)", 1, 14, int(seed.dte_window_days), 1,
            key="cust_dte_window",
        )
    with c2:
        dte_vertical = st.slider(
            "Vertical (Bull Put / Bear Call) DTE",
            5, 60, int(seed.dte_vertical), 1,
            key="cust_dte_v",
        )
        dte_iron_condor = st.slider(
            "Iron Condor DTE", 7, 60, int(seed.dte_iron_condor), 1,
            key="cust_dte_ic",
        )
        dte_mean_reversion = st.slider(
            "Mean-Reversion DTE", 3, 30, int(seed.dte_mean_reversion), 1,
            key="cust_dte_mr",
        )

    st.markdown("**Spread-width policy**")
    wc1, wc2 = st.columns(2)
    with wc1:
        width_mode = st.radio(
            "Width mode",
            options=["pct_of_spot", "fixed_dollar"],
            index=0 if seed.width_mode == "pct_of_spot" else 1,
            format_func=lambda v: "% of spot" if v == "pct_of_spot" else "Fixed $",
            horizontal=True,
            key="cust_width_mode",
        )
    with wc2:
        if width_mode == "pct_of_spot":
            width_value = st.slider(
                "Width (% of spot)", 0.5, 5.0,
                float(seed.width_value) * 100 if seed.width_mode == "pct_of_spot"
                else 1.5,
                0.1, key="cust_width_pct",
            ) / 100.0
        else:
            width_value = st.slider(
                "Width ($)", 1.0, 25.0,
                float(seed.width_value) if seed.width_mode == "fixed_dollar"
                else 5.0,
                0.5, key="cust_width_usd",
            )

    # ── Adaptive scan grids — only meaningful when scan_mode == "adaptive",
    #    but always shown so a user can pre-stage a Custom payload.
    with st.expander(
        "Adaptive scan grids (only used when Scan Mode = Adaptive)",
        expanded=False,
    ):
        st.caption(
            "The chain scanner sweeps the cross-product of these three grids "
            "and picks the highest-EV candidate. Empty an entry to fall back "
            "to the preset default. Comma-separated."
        )
        min_pop = st.slider(
            "Min POP (annualised score floor)", 0.30, 0.85,
            float(seed.min_pop), 0.05,
            help="Drop candidates whose POP (≈ 1 − |Δshort|) is below this.",
            key="cust_min_pop",
        )
        gc1, gc2, gc3 = st.columns(3)
        with gc1:
            dte_grid_text = st.text_input(
                "DTE grid (days)",
                value=", ".join(str(d) for d in seed.dte_grid),
                key="cust_dte_grid",
                help="e.g. 7, 14, 21, 30",
            )
        with gc2:
            delta_grid_text = st.text_input(
                "Δ grid (|short delta|)",
                value=", ".join(f"{d:g}" for d in seed.delta_grid),
                key="cust_delta_grid",
                help="e.g. 0.20, 0.25, 0.30, 0.35",
            )
        with gc3:
            width_grid_text = st.text_input(
                "Width grid (% of spot)",
                value=", ".join(f"{w:g}" for w in seed.width_grid_pct),
                key="cust_width_grid",
                help="e.g. 0.010, 0.015, 0.020, 0.025",
            )

        # ── Per-leg liquidity gate (skill 29, added 2026-05-15) ──────
        # AND-of-two-thresholds: reject a leg ONLY if its bid-ask is
        # > X cents absolute AND > Y% of mid. Penny options stay
        # tradable on XLF; GLD-style wide-spread chains are filtered.
        st.markdown("**Per-leg liquidity gate** *(skill 29)*")
        gl1, gl2 = st.columns(2)
        with gl1:
            max_leg_spread_cents = st.slider(
                "Max leg bid-ask (cents)",
                0.05, 1.00,
                float(getattr(seed, "max_leg_spread_cents", 0.15)),
                0.05, key="cust_leg_cents",
                help="Reject if (ask − bid) > this AND % of mid is also "
                     "over the relative cap below. 0.15 = 15¢ — catches "
                     "GLD's 25–35¢ option spreads without blocking SPY's "
                     "5–10¢ spreads.",
            )
        with gl2:
            max_leg_spread_pct_mid = st.slider(
                "Max leg bid-ask (% of mid)",
                0.01, 0.30,
                float(getattr(seed, "max_leg_spread_pct_mid", 0.05)),
                0.01, key="cust_leg_pct",
                help="Reject if (ask − bid) / mid > this AND absolute cap "
                     "above is also exceeded. 0.05 = 5% — catches GLD's "
                     "5–8% per-leg spreads without rejecting XLF's "
                     "penny-cheap-but-fractionally-wide options.",
            )
        fill_model = st.selectbox(
            "Fill model (credit / EV / profit-target pricing)",
            ["natural", "mid"],
            index=0 if getattr(seed, "fill_model", "natural") == "natural" else 1,
            key="cust_fill_model",
            help="natural = sell at the bid, buy at the ask — what the paper "
                 "account actually fills at (week 1: 3 of 3 fills). mid = "
                 "legacy NBBO mid minus a 2¢ haircut (optimistic).",
        )
        market_state_enabled = st.checkbox(
            "Market risk-state gates (skill 58)",
            value=bool(getattr(seed, "market_state_enabled", True)),
            key="cust_market_state_enabled",
            help="Classify the whole market each cycle (NORMAL / CAUTION / "
                 "DEFENSIVE / CAPITULATION / RECOVERY) and gate new entries: "
                 "position-size multiplier, allowed strategies, Wheel CSP "
                 "pause. Exits are never gated.",
        )
        market_state_live_prices = st.checkbox(
            "Market state on today's prices",
            value=bool(getattr(seed, "market_state_live_prices", False)),
            key="cust_market_state_live_prices",
            help="Append the live price to the daily closes so SPY trend and breadth "
                 "read today instead of yesterday's close. Off = thresholds as validated "
                 "on daily closes.",
        )

        # ── Profit-target management (skill 30, added 2026-05-19) ──────
        # Close any position once unrealized P&L ≥ X × initial credit.
        # 50% is the industry-standard "manage winners early" rule —
        # captures most theta with less late-cycle gamma exposure and
        # recycles capital ~2× per trade vs. holding to expiration.
        st.markdown("**Profit-take threshold** *(skill 30)*")
        profit_target_pct = st.slider(
            "Close at X% of initial credit",
            0.20, 0.85,
            float(getattr(seed, "profit_target_pct", 0.50)),
            0.05, key="cust_profit_target",
            help="0.50 = close at 50% of credit (industry standard). "
                 "Lower → more turnover, less per-trade $; higher → ride "
                 "winners further but more exposure to late-cycle gamma. "
                 "Sweep this in the backtester to find the optimum for "
                 "your universe.",
        )

        # ── Iron Butterfly (skill 45, added 2026-07-06) ─────────────────
        # 4-leg strategy with both shorts at ATM. Collects ~2× the credit
        # of an IC at the same DTE because the shorts sit at |Δ|≈0.5
        # instead of far OTM. Profit zone is narrower (only [K−C, K+C])
        # so use it when you expect pin-precision + IV mean-reversion.
        # Ships DISABLED — flip the checkbox to opt in per-preset.
        st.markdown("**Iron Butterfly** *(skill 45)*")
        ib_enabled = st.checkbox(
            "Enable Iron Butterfly on sideways-regime tickers",
            value=bool(getattr(seed, "iron_butterfly_enabled", False)),
            key="cust_ib_enabled",
            help="When ON, the planner tries an Iron Butterfly first "
                 "on sideways-regime tickers; if no positive-EV "
                 "candidate exists it falls back to Iron Condor. "
                 "Ships OFF by default — flip to true once you're ready "
                 "to test in the current regime.",
        )
        ib_min_pop = st.slider(
            "IB min POP (profit-zone / wing floor)",
            0.20, 0.85,
            float(getattr(seed, "iron_butterfly_min_pop", 0.40)),
            0.05, key="cust_ib_min_pop",
            help="Drop IB candidates whose POP (≈ 2C / W) is below this. "
                 "0.40 = the trade collects ≥ 40% of wing width as credit. "
                 "Lower → more IB attempts, riskier structural profile.",
        )
        ib_gc1, ib_gc2 = st.columns(2)
        with ib_gc1:
            ib_dte_grid_text = st.text_input(
                "IB DTE grid (days)",
                value=", ".join(str(d) for d in getattr(
                    seed, "iron_butterfly_dte_grid", (21, 30, 45),
                )),
                key="cust_ib_dte_grid",
                help="e.g. 21, 30, 45 — favors LONGER DTE than verticals "
                     "because the profit zone widens with credit collected.",
            )
        with ib_gc2:
            ib_wing_grid_text = st.text_input(
                "IB wing-width grid (% of spot)",
                value=", ".join(f"{w:g}" for w in getattr(
                    seed, "iron_butterfly_wing_width_pct",
                    (0.020, 0.030, 0.040),
                )),
                key="cust_ib_wing_grid",
                help="e.g. 0.020, 0.030, 0.040 — wider than vertical "
                     "widths so the profit zone [K−C, K+C] is meaningfully "
                     "wide even at modest credit.",
            )

        max_total_risk_pct = st.slider(
            "Max TOTAL open risk (% of equity)", 0.03, 0.30,
            float(getattr(seed, "max_total_risk_pct", 0.10)), 0.01,
            key="cust_max_total_risk_pct",
            help="Σ max loss of all open defined-risk positions (Wheel legs "
                 "excluded). New trades are sized into what remains; at the "
                 "cap no new spreads open.")

        # ── Wheel (skill 40 §3.3) ───────────────────────────────────────
        st.markdown("**Wheel — cash-secured puts / covered calls** *(skill 40)*")
        wh1, wh2, wh3, wh4 = st.columns(4)
        with wh1:
            csp_max_delta = st.slider("CSP max |Δ|", 0.10, 0.45,
                                      float(getattr(seed, "csp_max_short_delta", 0.30)), 0.01,
                                      key="cust_csp_max_delta")
            cc_max_delta = st.slider("CC max |Δ|", 0.10, 0.45,
                                     float(getattr(seed, "cc_max_short_delta", 0.30)), 0.01,
                                     key="cust_cc_max_delta")
        with wh2:
            csp_dte_lo, csp_dte_hi = st.slider(
                "CSP DTE band", 7, 90, tuple(getattr(seed, "csp_dte_band", (21, 60))),
                key="cust_csp_dte_band")
            cc_dte_lo, cc_dte_hi = st.slider(
                "CC DTE band", 7, 90, tuple(getattr(seed, "cc_dte_band", (30, 60))),
                key="cust_cc_dte_band")
        with wh3:
            csp_k_lo, csp_k_hi = st.slider(
                "CSP strike band (× spot)", 0.70, 1.00,
                tuple(getattr(seed, "csp_strike_band", (0.85, 0.97))), 0.01,
                key="cust_csp_strike_band")
            iv_min = st.slider("Min IV rank (CSP & CC)", 0.0, 0.8,
                               float(getattr(seed, "csp_min_iv_rank", 0.25)), 0.05,
                               key="cust_wheel_iv_min")
        with wh4:
            csp_sma200 = st.checkbox(
                "No CSP below 200-day avg",
                value=bool(getattr(seed, "csp_require_above_sma200", True)),
                key="cust_csp_sma200",
                help="Fails closed: no CSP when the 200-day average is unknown.")
            csp_per_sector = st.number_input(
                "CSP tickers per sector", 0, 5, int(getattr(seed, "csp_max_per_sector", 1)), 1,
                key="cust_csp_per_sector", help="0 = no sector limit.")

        lad1, lad2 = st.columns(2)
        with lad1:
            max_per_ticker = st.number_input(
                "Max positions per ticker (ladder)", 1, 4,
                int(getattr(seed, "max_positions_per_ticker", 2)), 1,
                key="cust_max_per_ticker",
                help="1 = one position per underlying. ≥2 lets the agent ladder "
                     "expirations: later day, expiry ≥ the gap below from the others.")
        with lad2:
            ladder_gap = st.number_input(
                "Ladder min expiry gap (days)", 1, 60,
                int(getattr(seed, "ladder_min_gap_days", 7)), 1, key="cust_ladder_gap")
            ladder_winners = st.checkbox(
                "Add to winners only", value=bool(getattr(seed, "ladder_requires_profit", True)),
                key="cust_ladder_winners",
                help="A second position on a ticker only while the open one is at or above breakeven.")
            stop_cooldown = st.number_input(
                "Stop cool-down (sessions)", 0, 20,
                int(getattr(seed, "stop_cooldown_sessions", 5)), 1, key="cust_stop_cooldown",
                help="After a stop on a ticker, no new entry in the same direction for the rest "
                     "of that session and this many more. 0 = off.")
            stop_cooldown_repeat = st.number_input(
                "Cool-down after a repeat stop (sessions)", 0, 40,
                int(getattr(seed, "stop_cooldown_repeat_sessions", 10)), 1,
                key="cust_stop_cooldown_repeat",
                help="When the stop is the second same-direction stop on the ticker within "
                     "the window below, block this long instead (TLT, 2026-10-15 and 10-22).")
            stop_cooldown_window = st.number_input(
                "Repeat-stop window (sessions)", 1, 60,
                int(getattr(seed, "stop_cooldown_repeat_window", 20)), 1,
                key="cust_stop_cooldown_window")

        # ── Correlated-risk groups + book direction (E6 / E4, skill 37) ──
        st.markdown("**Direction risk** *(skill 37)* — rates = TLT, IEF, TLH, XLU; "
                    "gold = GLD, IAU, GDX, GDXJ, SLV; us_equity = SPY, QQQ, DIA, IWM, XLK, SMH")
        dr1, dr2 = st.columns(2)
        with dr1:
            max_group_dir = st.slider(
                "Max one-direction loss per group", 0.0, 0.10,
                float(getattr(seed, "max_group_direction_risk_pct", 0.03)), 0.005,
                key="cust_group_dir_risk",
                help="Σ max loss of bullish (or bearish) positions in one correlated group, "
                     "share of equity. New trades are sized into what is left. 0 = off.")
            net_delta_mode = st.selectbox(
                "Book net-delta budget", ["shadow", "live", "off"],
                index=["shadow", "live", "off"].index(getattr(seed, "net_delta_mode", "shadow")),
                key="cust_net_delta_mode",
                help="shadow: journal candidates a net-delta cap would block (net_delta_shadow) · "
                     "live: block a candidate leaning the same way as a book past the budget.")
        with dr2:
            max_book_dir = st.slider(
                "Max one-direction loss, whole book", 0.0, 0.20,
                float(getattr(seed, "max_book_direction_risk_pct", 0.06)), 0.005,
                key="cust_book_dir_risk", help="0 = off.")
            max_net_delta = st.slider(
                "Net-delta budget (SPY-equivalent, share of equity)", 0.0, 1.0,
                float(getattr(seed, "max_net_beta_delta_pct", 0.30)), 0.05,
                key="cust_net_delta_budget")
        put_debit_excluded = st.text_input(
            "No put-debit fallback on (comma list)",
            ",".join(getattr(seed, "put_debit_excluded_tickers", ("XLY", "XLK", "XLI", "GDX"))),
            key="cust_put_debit_excluded",
            help="Tickers whose option legs quote too wide for put debits (backlog E7), "
                 "or whose put debits lost on real quotes (SPY, QQQ — 2026-11-06).")
        debit_excluded = st.text_input(
            "No debit spread at all on (comma list)",
            ",".join(getattr(seed, "debit_excluded_tickers", ()) or ()),
            key="cust_debit_excluded",
            help="Neither call nor put debits (IWM lost under every rule on real 2008–2025 quotes).")

        # ── Entry confirmation + trailing profit (skills 61, 30) ─────────
        st.markdown("**Drawdown governor** *(skill 62)* — pauses new entries; exits keep running; only you resume")
        hg1, hg2 = st.columns(2)
        with hg1:
            halt_daily = st.slider("Pause entries at daily loss", 0.0, 0.10,
                                   float(getattr(seed, "halt_daily_loss_pct", 0.02)), 0.005,
                                   key="cust_halt_daily", help="0 = off.")
        with hg2:
            halt_weekly = st.slider("Pause entries at weekly loss", 0.0, 0.20,
                                    float(getattr(seed, "halt_weekly_loss_pct", 0.05)), 0.01,
                                    key="cust_halt_weekly", help="0 = off.")
        st.markdown("**Entry confirmation and trailing profit** *(skills 61, 30)*")
        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            entry_confirm_cycles = st.number_input(
                "Confirm entry over N cycles", 1, 10,
                int(getattr(seed, "entry_confirm_cycles", 3)), 1, key="cust_entry_confirm",
                help="Same ticker, strategy and expiry on N consecutive cycles (~75 s apart) "
                     "before an order goes out. 1 = order on the first cycle.")
        with ec2:
            no_entry_before = st.text_input(
                "No new entries before (ET)", str(getattr(seed, "no_entry_before_et", "09:45")),
                key="cust_no_entry_before", help="HH:MM, e.g. 09:45. Empty = no window.")
            no_exit_before = st.text_input(
                "No debounced exits before (ET)", str(getattr(seed, "no_exit_before_et", "09:45")),
                key="cust_no_exit_before",
                help="HH:MM. Profit target, regime shift, delta / debit stops wait until then; "
                     "hard stop, strike proximity and DTE safety never wait. Empty = no window.")
        with ec3:
            max_entries_hour = st.number_input(
                "Max new entries per hour", 0, 10,
                int(getattr(seed, "max_new_entries_per_hour", 1)), 1, key="cust_entries_hour",
                help="0 = no limit.")
            entry_rate_scope = st.selectbox(
                "Count the hourly limit", ["sector", "global"],
                index=0 if getattr(seed, "entry_rate_scope", "sector") == "sector" else 1,
                key="cust_entry_rate_scope",
                help="sector: each sector gets its own hourly allowance · global: one "
                     "allowance for the whole watchlist.")
        et1, et2, et3, et4 = st.columns(4)
        with et1:
            entry_timing_mode = st.selectbox(
                "Entry timing", ["shadow", "live", "off"],
                index=["shadow", "live", "off"].index(getattr(seed, "entry_timing_mode", "shadow")),
                key="cust_entry_timing",
                help="After confirmation, wait for the best-priced cycle. shadow: enter at "
                     "confirmation and record what timing would have saved · live: timing "
                     "decides · off: enter at confirmation.")
        with et2:
            entry_max_wait = st.number_input("Max wait (cycles)", 1, 20,
                                             int(getattr(seed, "entry_max_wait_cycles", 8)), 1,
                                             key="cust_entry_max_wait")
        with et3:
            entry_best_tol = st.slider("Counts as best within", 0.0, 0.05,
                                       float(getattr(seed, "entry_best_tolerance_pct", 0.01)), 0.005,
                                       key="cust_entry_best_tol")
        with et4:
            entry_chase = st.slider("Don't chase beyond", 0.0, 0.10,
                                    float(getattr(seed, "entry_chase_limit_pct", 0.03)), 0.01,
                                    key="cust_entry_chase",
                                    help="At max wait, skip if the price is this much worse "
                                         "than at confirmation.")
        tr1, tr2, tr3, tr4 = st.columns(4)
        with tr1:
            trail_mode = st.selectbox(
                "Trailing profit", ["shadow", "live", "off"],
                index=["shadow", "live", "off"].index(getattr(seed, "profit_trail_mode", "shadow")),
                key="cust_trail_mode",
                help="shadow: close at the target as before, record what trailing would have "
                     "earned · live: trailing decides · off: close at the target.")
        with tr2:
            trail_giveback = st.slider("Give back from peak", 0.10, 0.50,
                                       float(getattr(seed, "trail_giveback_pct", 0.25)), 0.05,
                                       key="cust_trail_giveback")
            trail_dte = st.number_input("Close trailing trades at DTE ≤", 0, 21,
                                        int(getattr(seed, "trail_max_hold_dte", 7)), 1,
                                        key="cust_trail_dte")
        with tr3:
            trail_credit_floor = st.slider("Credit: lock at least (% of credit)", 0.10, 0.60,
                                           float(getattr(seed, "trail_credit_floor_pct", 0.40)), 0.05,
                                           key="cust_trail_floor")
            trail_credit_ceiling = st.slider("Credit: bank at (% of credit)", 0.50, 0.95,
                                             float(getattr(seed, "trail_credit_ceiling_pct", 0.75)), 0.05,
                                             key="cust_trail_credit_ceiling")
        with tr4:
            trail_debit_ceiling = st.slider("Debit: bank at (% of max profit)", 0.50, 1.00,
                                            float(getattr(seed, "trail_debit_ceiling_pct", 0.90)), 0.05,
                                            key="cust_trail_debit_ceiling")
            trail_cal_ceiling = st.slider("Calendar: bank at (% of debit)", 0.20, 1.00,
                                          float(getattr(seed, "trail_calendar_ceiling_pct", 0.40)), 0.05,
                                          key="cust_trail_cal_ceiling")

        # ── Earnings-aware expiries + trend entry filters (skill 65) ──
        st.markdown("**Earnings & trend entry filters** *(skill 65)*")
        tf1, tf2, tf3, tf4 = st.columns(4)
        _modes = ["shadow", "live", "off"]
        with tf1:
            earnings_guard = st.checkbox(
                "Expire before earnings",
                value=bool(getattr(seed, "earnings_guard_enabled", True)),
                key="cust_earnings_guard",
                help="Single stocks: pick the latest weekly expiry that ends before the next "
                     "earnings report; wait until after it only when none is far enough out.")
            earnings_buffer = st.number_input(
                "Days before the report", 0, 7, int(getattr(seed, "earnings_buffer_days", 1)), 1,
                key="cust_earnings_buffer")
            earnings_min_dte = st.number_input(
                "Shortest DTE allowed", 1, 30, int(getattr(seed, "earnings_min_dte", 7)), 1,
                key="cust_earnings_min_dte")
            earnings_exit = st.checkbox(
                "Close before earnings",
                value=bool(getattr(seed, "earnings_exit_enabled", True)),
                key="cust_earnings_exit",
                help="Close a single-stock position whose life spans the next report "
                     "during the last sessions before it (Wheel legs exempt).")
            earnings_exit_sessions = st.number_input(
                "Sessions before the report", 1, 5,
                int(getattr(seed, "earnings_exit_sessions", 1)), 1,
                key="cust_earnings_exit_sessions")
        with tf2:
            rs_mode = st.selectbox(
                "Relative strength filter", _modes,
                index=_modes.index(getattr(seed, "rs_filter_mode", "shadow")),
                key="cust_rs_mode",
                help="20/60-day return vs SPY, ranked across the watchlist. shadow: record "
                     "only · live: block bullish trades on laggards and bearish trades on leaders.")
            rs_min_pct = st.slider(
                "Bullish needs percentile ≥", 0.0, 1.0,
                float(getattr(seed, "rs_min_percentile", 0.5)), 0.05, key="cust_rs_min_pct",
                help="Bearish trades need ≤ 1 − this.")
        with tf3:
            pullback_mode = st.selectbox(
                "Pullback filter", _modes,
                index=_modes.index(getattr(seed, "pullback_filter_mode", "shadow")),
                key="cust_pullback_mode",
                help="Bullish: price above the 50-day SMA and not stretched above the 20-day "
                     "(mirror for bearish). shadow: record only · live: block.")
        with tf4:
            pullback_max_atr = st.slider(
                "Max stretch from 20-day SMA (ATR)", 0.25, 3.0,
                float(getattr(seed, "pullback_max_atr", 1.0)), 0.25, key="cust_pullback_atr")
        tf5, tf6, tf7, tf8 = st.columns(4)
        with tf5:
            trend200_mode = st.selectbox(
                "200-day trend filter (debit spreads)", _modes,
                index=_modes.index(getattr(seed, "trend200_filter_mode", "shadow")),
                key="cust_trend200_mode",
                help="Call debits need price above the 200-day SMA, put debits below it.")
        with tf6:
            vol_regime_mode = st.selectbox(
                "Volatility-regime filter (debit spreads)", _modes,
                index=_modes.index(getattr(seed, "vol_regime_filter_mode", "shadow")),
                key="cust_vol_regime_mode",
                help="Realized-vol rank (the regime's iv_rank) at or under the cap below.")
        with tf7:
            vol_bull_max = st.slider(
                "Bullish needs vol rank ≤", 10.0, 100.0,
                float(getattr(seed, "vol_regime_bull_max_rank", 80.0)), 5.0, key="cust_vol_bull_max")
        with tf8:
            vol_bear_max = st.slider(
                "Bearish needs vol rank ≤", 10.0, 100.0,
                float(getattr(seed, "vol_regime_bear_max_rank", 50.0)), 5.0, key="cust_vol_bear_max")

        # ── Intraday chain log (skill 69) — research data, no orders ─
        st.markdown("**Intraday option-chain log** *(skill 69 — research data, no orders)*")
        il1, il2, il3, il4 = st.columns(4)
        with il1:
            intraday_log_mode = st.selectbox(
                "Log near-expiry chains", ["off", "on"],
                index=["off", "on"].index(getattr(seed, "intraday_chain_log_mode", "off")),
                key="cust_intraday_log_mode",
                help="Appends each cycle's 0–1 DTE chain to ~/data/intraday_chains "
                     "for same-day backtests (INTRADAY_CHAIN_DIR overrides).")
        with il2:
            intraday_log_tickers = st.text_input(
                "Tickers", ",".join(getattr(seed, "intraday_chain_log_tickers", ("SPY",))),
                key="cust_intraday_log_tickers")
        with il3:
            intraday_log_dte = st.number_input(
                "Max DTE", 0, 5, int(getattr(seed, "intraday_chain_log_max_dte", 1)),
                key="cust_intraday_log_dte")
        with il4:
            intraday_log_band = st.slider(
                "Strikes within ± of spot", 0.01, 0.10,
                float(getattr(seed, "intraday_chain_log_band_pct", 0.04)), 0.01,
                key="cust_intraday_log_band")

        # ── Vol-band bull put + credit proximity exit (research_credit_vol.md) ─
        st.markdown("**Vol-band bull put** *(2026-11-09 — when no other plan is valid)*")
        vb1, vb2, vb3, vb4 = st.columns(4)
        with vb1:
            vol_band_on = st.checkbox(
                "Sell vol-band bull puts", bool(getattr(seed, "vol_band_put_enabled", False)),
                key="cust_vol_band_on",
                help="0.25Δ / ~21 DTE put spread while the vol rank is inside the band; "
                     "no delta-aware C/W floor, no regime-shift exit.")
            vol_band_caution = st.checkbox(
                "…also in CAUTION when above SMA-200",
                bool(getattr(seed, "vol_band_put_in_caution", False)),
                key="cust_vol_band_caution",
                help="The market-state gate otherwise blocks bull puts in CAUTION. "
                     "Half size (the CAUTION multiplier) still applies.")
            credit_prox = st.checkbox(
                "Close credit verticals within 1 % of a short strike",
                bool(getattr(seed, "credit_strike_proximity_exit", True)),
                key="cust_credit_prox",
                help="Off: bull puts / bear calls rely on the max-loss and 3× credit stops "
                     "(also turns off defensive rolls for them). Condors keep the rule.")
        with vb2:
            vol_band_tickers = st.text_input(
                "Tickers", ",".join(getattr(seed, "vol_band_put_tickers", ("SPY", "QQQ", "IWM"))),
                key="cust_vol_band_tickers")
            vol_band_dte = st.number_input(
                "Target DTE", 7, 45, int(getattr(seed, "vol_band_put_dte", 21)), key="cust_vol_band_dte")
        with vb3:
            vol_band_rank = st.slider(
                "Vol rank band", 0.0, 100.0,
                (float(getattr(seed, "vol_band_put_min_rank", 50.0)),
                 float(getattr(seed, "vol_band_put_max_rank", 80.0))), 5.0, key="cust_vol_band_rank")
            vol_band_delta = st.slider(
                "Short |Δ|", 0.10, 0.35, float(getattr(seed, "vol_band_put_short_delta", 0.25)), 0.01,
                key="cust_vol_band_delta")
        with vb4:
            vol_band_width = st.slider(
                "Max width (share of spot)", 0.005, 0.05,
                float(getattr(seed, "vol_band_put_width_pct", 0.02)), 0.005, key="cust_vol_band_width")
            vol_band_min_cw = st.slider(
                "Min credit / width", 0.0, 0.40, float(getattr(seed, "vol_band_put_min_cw", 0.10)), 0.01,
                key="cust_vol_band_min_cw")
            vol_band_tp = st.slider(
                "Profit target (share of credit; 0 = shared target)", 0.0, 0.9,
                float(getattr(seed, "vol_band_put_profit_target_pct", None) or 0.0), 0.05,
                key="cust_vol_band_tp",
                help="2026-11-15: 14 DTE + 30 % beat 21 DTE + 50 % on normal-vol days "
                     "(research_credit_vol.md §9).")

        # ── Same-day momentum debit (skill 72) ────────────────────────
        st.markdown("**Same-day momentum debit** *(2026-11-24 — 0DTE, closed the same day)*")
        sd1, sd2, sd3, sd4 = st.columns(4)
        with sd1:
            same_day_on = st.checkbox(
                "Trade same-day momentum (live)", getattr(seed, "same_day_mode", "off") == "live",
                key="cust_same_day_on",
                help="Prior VIX close ≥ the floor: buy a 0DTE ≈ATM vertical in the direction of "
                     "the move since 09:35 at each entry time; outside the market-state gate "
                     "and the HighIV block (nothing held overnight). research_credit_vol.md §11.")
            same_day_ticker = st.text_input(
                "Tickers (comma)", ",".join(getattr(seed, "same_day_tickers", ())
                                            or (str(getattr(seed, "same_day_ticker", "SPY")),)),
                key="cust_same_day_ticker",
                help="Each ticker has its own 09:35 reference and slots (skill 72 §4, More tickers).")
            same_day_max_open = st.number_input(
                "Max open at once", 1, 5, int(getattr(seed, "same_day_max_open", 1)), 1,
                key="cust_same_day_max_open",
                help="Across all same-day tickers — SPY / QQQ / IWM usually move together.")
        with sd2:
            same_day_vix = st.slider(
                "Min prior VIX close (0 = every day)", 0.0, 40.0,
                float(getattr(seed, "same_day_min_vix", 25.0)), 1.0,
                key="cust_same_day_vix")
            same_day_times = st.text_input(
                "Entry times ET", ",".join(getattr(seed, "same_day_entry_times_et",
                                                   ("10:00", "11:00", "12:30", "14:00"))),
                key="cust_same_day_times")
        with sd3:
            same_day_width = st.number_input(
                "Width $", 1.0, 10.0, float(getattr(seed, "same_day_width", 5.0)), 1.0,
                key="cust_same_day_width")
            same_day_width_pct = st.number_input(
                "Width % of spot (0 = use Width $)", 0.0, 0.05,
                float(getattr(seed, "same_day_width_pct", 0.0)), 0.0001, format="%.4f",
                key="cust_same_day_width_pct",
                help="0.0068 ≈ SPY $5; IWM at $275 → $2.")
            same_day_tp_sl = st.slider(
                "Target / stop (share of debit)", 0.1, 1.0,
                (float(getattr(seed, "same_day_stop_pct", 0.5)),
                 float(getattr(seed, "same_day_target_pct", 0.5))), 0.05, key="cust_same_day_tp_sl",
                help="Left handle: stop; right handle: target.")
        with sd4:
            same_day_close = st.text_input(
                "Forced close ET", str(getattr(seed, "same_day_close_et", "15:25")),
                key="cust_same_day_close",
                help="Alpaca stops SPY 0DTE opening orders at 15:30 and auto-liquidates ~15:45.")
            same_day_risk = st.slider(
                "Max risk per trade (share of equity)", 0.0025, 0.02,
                float(getattr(seed, "same_day_max_risk_pct", 0.01)), 0.0025, key="cust_same_day_risk")
            same_day_slip = st.number_input(
                "Entry slippage $ over planned debit", 0.0, 0.25,
                float(getattr(seed, "same_day_debit_slippage", 0.03)), 0.01,
                key="cust_same_day_slip",
                help="The executor rejects a live debit above planned natural + the larger "
                     "of this and the % below.")
            same_day_slip_pct = st.number_input(
                "Entry slippage % of planned debit", 0.0, 0.5,
                float(getattr(seed, "same_day_debit_slippage_pct", 0.0)), 0.01,
                key="cust_same_day_slip_pct",
                help="0.08 = 8 % of the debit ($1.29 → cap $1.39). 0 = dollars only.")
            same_day_min_debit = st.number_input(
                "Min debit (share of width)", 0.0, 0.5,
                float(getattr(seed, "same_day_min_debit_pct", 0.0)), 0.01,
                key="cust_same_day_min_debit",
                help="Skip a slot whose debit is below this share of the width "
                     "(0.15: $0.28 on $2 is skipped). 0 = off.")
            same_day_confirm = st.number_input(
                "Confirm minutes (0 = off)", 0, 120,
                int(getattr(seed, "same_day_confirm_min", 30)), 5,
                key="cust_same_day_confirm",
                help="Enter only when the last N minutes moved the same way as the move "
                     "since 09:35 (research_credit_vol.md §12).")
            same_day_confirm_move = st.number_input(
                "Confirm minimum move (share of spot)", 0.0, 0.01,
                float(getattr(seed, "same_day_confirm_min_move_pct", 0.0)), 0.0001,
                format="%.4f", key="cust_same_day_confirm_move",
                help="0.0005 = the last N minutes must move ≥ 0.05 % with the trade "
                     "(research_credit_vol.md §19). 0 = any move in the right direction.")
            same_day_close_wait = st.number_input(
                "Close wait per ladder step (s)", 1.0, 30.0,
                float(getattr(seed, "same_day_close_wait_s", 15.0)), 1.0,
                key="cust_same_day_close_wait",
                help="Seconds each close order waits before the next price; same-day "
                     "exits also run first in the cycle. 15 = the executor default.")

        # ── LEAPS sleeve (skill 67 §6) ────────────────────────────────
        st.markdown("**LEAPS sleeve** *(skill 67 §6 — quality stocks and ETFs at 52-week lows)*")
        ls1, ls2, ls3 = st.columns(3)
        with ls1:
            leaps_on = st.checkbox(
                "LEAPS sleeve live",
                value=str(getattr(seed, "leaps_sleeve_mode", "off")) == "live",
                key="cust_leaps_on",
                help="Once a day (15:40 ET) buy a deep ITM LEAPS call — or a call debit spread "
                     "when it does not fit — at a confirmed turn off a 52-week low. Exits on "
                     "underlying closes: base stop, ≤ 60 DTE (spread 30), a year held.")
            leaps_max_pos = st.number_input(
                "Max open positions", 0, 10, int(getattr(seed, "leaps_sleeve_max_positions", 2)), 1,
                key="cust_leaps_max_pos")
        with ls2:
            leaps_pct = st.slider(
                "LEAPS premium per position", 0.02, 0.20,
                float(getattr(seed, "leaps_sleeve_leaps_pct", 0.10)), 0.01, key="cust_leaps_pct")
            leaps_spread_pct = st.slider(
                "Spread debit per position", 0.01, 0.10,
                float(getattr(seed, "leaps_sleeve_spread_pct", 0.05)), 0.01, key="cust_leaps_spread_pct")
        with ls3:
            leaps_total = st.slider(
                "Sleeve total (share of equity)", 0.05, 0.40,
                float(getattr(seed, "leaps_sleeve_max_total_pct", 0.20)), 0.01, key="cust_leaps_total")

        # ── Macro events + implied vs realized (skill 68) ─────────────
        st.markdown("**Macro events & implied vs realized** *(skill 68 — short premium only)*")
        mv1, mv2, mv3 = st.columns(3)
        with mv1:
            macro_guard = st.checkbox(
                "Macro event guard",
                value=bool(getattr(seed, "macro_event_guard_enabled", True)),
                key="cust_macro_guard",
                help="No new short-premium trade on an equity ETF whose life holds a "
                     "pending release of the chosen kinds (bonds / metals exempt).")
            macro_kinds = st.multiselect(
                "Releases", ["NFP", "CPI", "FOMC"],
                default=list(getattr(seed, "macro_event_kinds", ("NFP",))),
                key="cust_macro_kinds",
                help="Backtest: jobs-report days moved equity ETFs 1.4–1.9×; CPI barely; "
                     "FOMC not at all close-to-close.")
        with mv2:
            macro_max_dte = st.number_input(
                "Only trades of ≤ DTE", 1, 60, int(getattr(seed, "macro_event_max_dte", 14)), 1,
                key="cust_macro_max_dte",
                help="One event day is ~10 % of a 21-session trade's variance but 25–40 % of "
                     "a 5-session one.")
        with mv3:
            vrp_min = st.slider(
                "Min 30d ATM IV / 20d realized", 0.0, 2.0,
                float(getattr(seed, "vrp_min_ratio", 1.0)), 0.05, key="cust_vrp_min",
                help="0 = off. SPY: under 1.0 the ±1σ range held 77–82 % of the time, "
                     "over 1.5 it held 87–88 %.")

        # ── Debit structures + bounce bull put (skill 59) ─────────────
        st.markdown("**Debit spreads, calendars, bounce bull put** *(skill 59)*")
        db_c1, db_c2, db_c3 = st.columns(3)
        with db_c1:
            debit_enabled = st.checkbox(
                "Debit spreads (trend + low vol)",
                value=bool(getattr(seed, "debit_spreads_enabled", True)),
                key="cust_debit_enabled")
        with db_c2:
            calendar_enabled = st.checkbox(
                "Calendars (sideways + low vol)",
                value=bool(getattr(seed, "calendar_enabled", True)),
                key="cust_calendar_enabled")
        with db_c3:
            bounce_enabled = st.checkbox(
                "Bounce bull put (oversold + stabilised)",
                value=bool(getattr(seed, "bounce_bull_put_enabled", True)),
                key="cust_bounce_enabled")
            bear_call_enabled = st.checkbox(
                "Sell bear call spreads",
                value=bool(getattr(seed, "bear_call_enabled", False)),
                key="cust_bear_call_enabled",
                help="Off (default): bearish tickers buy put debit spreads instead. "
                     "2019–2026: short calls survived 2–6 pts less often than implied odds.")
        db_d1, db_d2, db_d3, db_d4 = st.columns(4)
        with db_d1:
            dte_debit = st.number_input(
                "Debit DTE", 7, 90, int(getattr(seed, "dte_debit", 30)), 1,
                key="cust_dte_debit")
            dte_cal_near = st.number_input(
                "Calendar near DTE", 7, 60, int(getattr(seed, "dte_calendar_near", 21)), 1,
                key="cust_dte_cal_near")
        with db_d2:
            debit_long_delta = st.slider(
                "Debit long |Δ|", 0.30, 0.70,
                float(getattr(seed, "debit_long_delta", 0.50)), 0.05,
                key="cust_debit_long_delta",
                help="Bought leg; the sold leg sits one width-grid step further out.")
            cal_gap = st.number_input(
                "Calendar gap (days)", 7, 90, int(getattr(seed, "calendar_gap_days", 28)), 1,
                key="cust_cal_gap")
        with db_d3:
            debit_overpay = st.slider(
                "Max overpay vs model", 0.0, 0.20,
                float(getattr(seed, "debit_max_overpay", 0.05)), 0.01,
                key="cust_debit_overpay",
                help="Debit ≤ market mid × (1 + this) — the liquidity cost you "
                     "accept. Natural fills sit above mid, so 0 rejects almost "
                     "everything.")
        with db_d4:
            debit_min_rr = st.slider(
                "Min reward ÷ risk", 0.5, 3.0,
                float(getattr(seed, "debit_min_reward_risk", 1.0)), 0.1,
                key="cust_debit_min_rr")
            bounce_lookback = st.number_input(
                "Bounce lookback (days)", 2, 20, int(getattr(seed, "bounce_lookback_days", 5)), 1,
                key="cust_bounce_lookback")
        db_e1, db_e2, db_e3, db_e4 = st.columns(4)
        with db_e1:
            debit_tp = st.slider(
                "Debit TP (%)", 0.2, 0.9,
                float(getattr(seed, "debit_profit_target_pct", 0.50)), 0.05,
                key="cust_debit_tp")
            _tp_bases = ["debit", "max_profit"]
            debit_tp_basis = st.radio(
                "Debit TP measured on", _tp_bases,
                index=_tp_bases.index(getattr(seed, "debit_profit_target_basis", "debit")
                                      if getattr(seed, "debit_profit_target_basis", "debit")
                                      in _tp_bases else "debit"),
                format_func={"debit": "cost (debit paid)", "max_profit": "max profit"}.get,
                horizontal=True, key="cust_debit_tp_basis")
            debit_tp_bear = st.slider(
                "Put debit TP (% · 0 = same)", 0.0, 0.9,
                float(getattr(seed, "debit_profit_target_pct_bear", None) or 0.0), 0.05,
                key="cust_debit_tp_bear",
                help="Bearish debit spreads take profit / arm the trail here (sim: 40 %).")
        with db_e2:
            debit_sl = st.slider(
                "Debit stop (% of debit)", 0.2, 0.9,
                float(getattr(seed, "debit_stop_loss_pct", 0.50)), 0.05,
                key="cust_debit_sl")
            debit_sl_bull = st.slider(
                "Call debit stop (% · 0 = same)", 0.0, 1.0,
                float(getattr(seed, "debit_stop_loss_pct_bull", None) or 0.0), 0.05,
                key="cust_debit_sl_bull",
                help="Bullish debit spreads' stop (sim: 80 %).")
            _ladder_modes = ["shadow", "live", "off"]
            debit_ladder_mode = st.selectbox(
                "Mid-first ladder (C1)", _ladder_modes,
                index=_ladder_modes.index(getattr(seed, "debit_ladder_mode", "shadow")
                                          if getattr(seed, "debit_ladder_mode", "shadow")
                                          in _ladder_modes else "shadow"),
                key="cust_debit_ladder_mode",
                help="shadow: orders still go out at natural; record what offering mid → "
                     "cap in steps would have saved, and which rejected near misses it "
                     "would have opened. live: offer mid and steps up to natural, ~10 s "
                     "each, then send the rest at natural.")
            debit_ladder_steps = st.number_input(
                "Ladder steps", 1, 8, int(getattr(seed, "debit_ladder_steps", 4)), 1,
                key="cust_debit_ladder_steps")
            debit_ladder_step_cycles = st.number_input(
                "Cycles per step", 1, 5, int(getattr(seed, "debit_ladder_step_cycles", 1)), 1,
                key="cust_debit_ladder_cycles")
            fit_to_budget = st.checkbox(
                "Fit to budget",
                value=bool(getattr(seed, "fit_to_budget_enabled", True)),
                key="cust_fit_to_budget",
                help="When every grid width costs more than the per-trade cap (halved in "
                     "CAUTION), try narrower widths at the same long delta.")
            fit_to_budget_ladder = st.checkbox(
                "…or ladder an in-budget width to its cap",
                value=bool(getattr(seed, "fit_to_budget_ladder", True)),
                key="cust_fit_to_budget_ladder",
                help="Live ladder only: an in-budget width that failed just the fair-price "
                     "check is offered mid → cap, never at natural.")
            debit_exit_mid = st.checkbox(
                "Debit exits judged at mid",
                value=getattr(seed, "debit_exit_price", "natural") == "mid",
                key="cust_debit_exit_mid",
                help="Profit target / trail on the mid P&L; the close ladders from mid "
                     "and gives back at most the share below of the mid profit.")
            debit_exit_giveback = st.slider(
                "Max give-back on a mid exit", 0.1, 0.9,
                float(getattr(seed, "debit_exit_max_giveback", 0.5)), 0.05,
                key="cust_debit_exit_giveback")
        with db_e3:
            cal_tp = st.slider(
                "Calendar TP (% of debit)", 0.1, 0.6,
                float(getattr(seed, "calendar_profit_target_pct", 0.25)), 0.05,
                key="cust_cal_tp")
        with db_e4:
            cal_drift = st.slider(
                "Calendar: close when price drifts from strike", 0.01, 0.10,
                float(getattr(seed, "calendar_max_strike_drift_pct", 0.03)), 0.005,
                key="cust_cal_drift")
            cal_type = st.selectbox(
                "Calendar option type", ["call", "put"],
                index=0 if getattr(seed, "calendar_option_type", "call") == "call" else 1,
                key="cust_cal_type")

    payload = {
        "max_delta":          max_delta,
        "dte_vertical":       dte_vertical,
        "dte_iron_condor":    dte_iron_condor,
        "dte_mean_reversion": dte_mean_reversion,
        "dte_window_days":    dte_window_days,
        "width_mode":         width_mode,
        "width_value":        width_value,
        "min_credit_ratio":   min_credit_ratio,
        "max_risk_pct":       max_risk_pct,
        "min_pop":            min_pop,
        "max_leg_spread_cents":   max_leg_spread_cents,
        "max_leg_spread_pct_mid": max_leg_spread_pct_mid,
        "fill_model":             fill_model,
        "market_state_enabled":   market_state_enabled,
        "market_state_live_prices": bool(market_state_live_prices),
        "profit_target_pct":  profit_target_pct,
        # Iron Butterfly knobs (skill 45).
        "iron_butterfly_enabled":       ib_enabled,
        "debit_spreads_enabled":        debit_enabled,
        "calendar_enabled":             calendar_enabled,
        "bounce_bull_put_enabled":      bounce_enabled,
        "bear_call_enabled":            bool(bear_call_enabled),
        "dte_debit":                    int(dte_debit),
        "debit_long_delta":             debit_long_delta,
        "debit_max_overpay":            debit_overpay,
        "debit_ladder_mode":            debit_ladder_mode,
        "debit_ladder_steps":           int(debit_ladder_steps),
        "fit_to_budget_enabled":        bool(fit_to_budget),
        "fit_to_budget_ladder":         bool(fit_to_budget_ladder),
        "debit_exit_price":             "mid" if debit_exit_mid else "natural",
        "debit_exit_max_giveback":      float(debit_exit_giveback),
        "debit_ladder_step_cycles":     int(debit_ladder_step_cycles),
        "debit_min_reward_risk":        debit_min_rr,
        "debit_profit_target_pct":      debit_tp,
        "debit_profit_target_basis":    debit_tp_basis,
        "debit_profit_target_pct_bear": (float(debit_tp_bear) or None),
        "debit_stop_loss_pct_bull":     (float(debit_sl_bull) or None),
        "debit_stop_loss_pct":          debit_sl,
        "dte_calendar_near":            int(dte_cal_near),
        "calendar_gap_days":            int(cal_gap),
        "calendar_option_type":         cal_type,
        "calendar_profit_target_pct":   cal_tp,
        "bounce_lookback_days":         int(bounce_lookback),
        "max_total_risk_pct":           max_total_risk_pct,
        "csp_max_short_delta":          csp_max_delta,
        "cc_max_short_delta":           cc_max_delta,
        "csp_dte_band":                 [int(csp_dte_lo), int(csp_dte_hi)],
        "cc_dte_band":                  [int(cc_dte_lo), int(cc_dte_hi)],
        "csp_strike_band":              [float(csp_k_lo), float(csp_k_hi)],
        "csp_min_iv_rank":              iv_min,
        "cc_min_iv_rank":               iv_min,
        "csp_require_above_sma200":     csp_sma200,
        "csp_max_per_sector":           int(csp_per_sector),
        "max_positions_per_ticker":     int(max_per_ticker),
        "ladder_min_gap_days":          int(ladder_gap),
        "ladder_requires_profit":       bool(ladder_winners),
        "stop_cooldown_sessions":       int(stop_cooldown),
        "stop_cooldown_repeat_sessions": int(stop_cooldown_repeat),
        "stop_cooldown_repeat_window":  int(stop_cooldown_window),
        "max_group_direction_risk_pct": max_group_dir,
        "max_book_direction_risk_pct":  max_book_dir,
        "net_delta_mode":               net_delta_mode,
        "max_net_beta_delta_pct":       max_net_delta,
        "debit_excluded_tickers":       [t.strip().upper() for t in debit_excluded.split(",")
                                         if t.strip()],
        "put_debit_excluded_tickers":   [t.strip().upper() for t in put_debit_excluded.split(",")
                                         if t.strip()],
        "calendar_max_strike_drift_pct": cal_drift,
        "halt_daily_loss_pct":          halt_daily,
        "halt_weekly_loss_pct":         halt_weekly,
        "entry_confirm_cycles":         int(entry_confirm_cycles),
        "no_entry_before_et":           no_entry_before.strip(),
        "no_exit_before_et":            no_exit_before.strip(),
        "max_new_entries_per_hour":     int(max_entries_hour),
        "entry_rate_scope":             entry_rate_scope,
        "entry_timing_mode":            entry_timing_mode,
        "entry_max_wait_cycles":        int(entry_max_wait),
        "entry_best_tolerance_pct":     entry_best_tol,
        "entry_chase_limit_pct":        entry_chase,
        "profit_trail_mode":            trail_mode,
        "trail_giveback_pct":           trail_giveback,
        "trail_credit_floor_pct":       trail_credit_floor,
        "trail_credit_ceiling_pct":     trail_credit_ceiling,
        "trail_debit_ceiling_pct":      trail_debit_ceiling,
        "trail_calendar_ceiling_pct":   trail_cal_ceiling,
        "trail_max_hold_dte":           int(trail_dte),
        "earnings_guard_enabled":       bool(earnings_guard),
        "earnings_buffer_days":         int(earnings_buffer),
        "earnings_min_dte":             int(earnings_min_dte),
        "earnings_exit_enabled":        bool(earnings_exit),
        "earnings_exit_sessions":       int(earnings_exit_sessions),
        "macro_event_guard_enabled":    bool(macro_guard),
        "macro_event_kinds":            list(macro_kinds),
        "macro_event_max_dte":          int(macro_max_dte),
        "vrp_min_ratio":                float(vrp_min),
        "rs_filter_mode":               rs_mode,
        "rs_min_percentile":            rs_min_pct,
        "pullback_filter_mode":         pullback_mode,
        "pullback_max_atr":             pullback_max_atr,
        "trend200_filter_mode":         trend200_mode,
        "vol_regime_filter_mode":       vol_regime_mode,
        "vol_regime_bull_max_rank":     float(vol_bull_max),
        "vol_regime_bear_max_rank":     float(vol_bear_max),
        "intraday_chain_log_mode":      intraday_log_mode,
        "intraday_chain_log_tickers":   [t.strip().upper() for t in intraday_log_tickers.split(",")
                                         if t.strip()] or ["SPY"],
        "intraday_chain_log_max_dte":   int(intraday_log_dte),
        "intraday_chain_log_band_pct":  float(intraday_log_band),
        "credit_strike_proximity_exit": bool(credit_prox),
        "vol_band_put_enabled":         bool(vol_band_on),
        "vol_band_put_tickers":         [t.strip().upper() for t in vol_band_tickers.split(",")
                                         if t.strip()],
        "vol_band_put_min_rank":        float(vol_band_rank[0]),
        "vol_band_put_max_rank":        float(vol_band_rank[1]),
        "vol_band_put_dte":             int(vol_band_dte),
        "vol_band_put_short_delta":     float(vol_band_delta),
        "vol_band_put_width_pct":       float(vol_band_width),
        "vol_band_put_min_cw":          float(vol_band_min_cw),
        "vol_band_put_in_caution":      bool(vol_band_caution),
        "vol_band_put_profit_target_pct": float(vol_band_tp) or None,
        "same_day_mode":                "live" if same_day_on else "off",
        "same_day_ticker":              (same_day_ticker.split(",")[0].strip().upper() or "SPY"),
        "same_day_tickers":             [t.strip().upper() for t in same_day_ticker.split(",") if t.strip()],
        "same_day_max_open":            int(same_day_max_open),
        "same_day_width_pct":           float(same_day_width_pct),
        "same_day_min_vix":             float(same_day_vix),
        "same_day_entry_times_et":      [t.strip() for t in same_day_times.split(",") if t.strip()],
        "same_day_width":               float(same_day_width),
        "same_day_stop_pct":            float(same_day_tp_sl[0]),
        "same_day_target_pct":          float(same_day_tp_sl[1]),
        "same_day_close_et":            same_day_close.strip(),
        "same_day_max_risk_pct":        float(same_day_risk),
        "same_day_debit_slippage":      float(same_day_slip),
        "same_day_debit_slippage_pct":  float(same_day_slip_pct),
        "same_day_min_debit_pct":       float(same_day_min_debit),
        "same_day_confirm_min":         int(same_day_confirm),
        "same_day_close_wait_s":        float(same_day_close_wait),
        "same_day_confirm_min_move_pct": float(same_day_confirm_move),
        "leaps_sleeve_mode":            "live" if leaps_on else "off",
        "leaps_sleeve_leaps_pct":       float(leaps_pct),
        "leaps_sleeve_spread_pct":      float(leaps_spread_pct),
        "leaps_sleeve_max_positions":   int(leaps_max_pos),
        "leaps_sleeve_max_total_pct":   float(leaps_total),
        "iron_butterfly_min_pop":       ib_min_pop,
    }
    # Only persist grids when they parse cleanly — silently fall back to
    # seed value otherwise so a malformed text box doesn't poison the file.
    parsed_dte    = _parse_grid(dte_grid_text,    "int")
    parsed_delta  = _parse_grid(delta_grid_text,  "float")
    parsed_width  = _parse_grid(width_grid_text,  "float")
    if parsed_dte:    payload["dte_grid"]      = parsed_dte
    if parsed_delta:  payload["delta_grid"]    = parsed_delta
    if parsed_width:  payload["width_grid_pct"] = parsed_width
    # Iron Butterfly grids (skill 45) — same fall-back-on-parse-fail
    # discipline as the vertical grids so a hand-edit typo doesn't
    # poison STRATEGY_PRESET.json.
    parsed_ib_dte  = _parse_grid(ib_dte_grid_text,  "int")
    parsed_ib_wing = _parse_grid(ib_wing_grid_text, "float")
    if parsed_ib_dte:  payload["iron_butterfly_dte_grid"]        = parsed_ib_dte
    if parsed_ib_wing: payload["iron_butterfly_wing_width_pct"]  = parsed_ib_wing
    return payload


def render_strategy_profile_panel() -> None:
    """
    Two-row Strategy-Profile selector + Apply button.

    Reads the current preset from ``STRATEGY_PRESET.json`` (or the
    BALANCED default when the file is missing) and writes the next
    selection back atomically. Hot-applied on the next cycle.
    """
    current = load_active_preset()
    is_loop_running = AGENT_RUNNING.exists()

    # Defensive: ``to_short_summary()`` was added 2026-05-06.  When
    # Streamlit hot-reloads after a code edit it can keep old class
    # bindings alive in @st.cache_resource — a PresetConfig instance
    # constructed from the OLD class won't have the new method.  Fall
    # back to to_summary_line() so the dashboard renders cleanly even
    # in that transient state; a hard refresh (Cmd+Shift+R) clears it.
    try:
        _expander_label = f"Strategy Profile — {current.to_short_summary()}"
    except AttributeError:
        _expander_label = f"Strategy Profile — {current.to_summary_line()}"

    with st.expander(
        # Concise label for the collapsed state — the verbose
        # ``to_summary_line()`` runs ~180 chars and was hard to scan.
        # Full detail still surfaces inside the expander body.
        _expander_label,
        # User preference: keep configuration grids collapsed by default.
        # The summary line in the header is enough to know what's active
        # at a glance; expand only when tweaking.
        expanded=False,
    ):
        st.markdown(
            "Pick a risk profile + directional bias. Changes are written to "
            "`STRATEGY_PRESET.json` and applied **on the next cycle** — no "
            "restart needed. The active preset drives Δ-short, DTE per "
            "strategy, spread width, C/W floor, and the % of equity at risk."
        )

        col_p, col_b = st.columns(2)

        # Decide the index to show as currently-selected.  If the file says
        # "custom", that's preserved; otherwise lookup the current preset's
        # name in the canonical option list.
        try:
            saved_payload = (
                json.loads(PRESET_FILE.read_text())
                if PRESET_FILE.exists() else {}
            )
        except (json.JSONDecodeError, OSError):
            saved_payload = {}

        profile_default = (
            saved_payload.get("profile", current.name)
            if saved_payload.get("profile") in _PROFILE_OPTIONS
            else current.name
        )
        bias_default = current.directional_bias

        with col_p:
            profile = st.selectbox(
                "Risk profile",
                options=_PROFILE_OPTIONS,
                index=_PROFILE_OPTIONS.index(profile_default),
                format_func=lambda v: _PROFILE_LABELS[v],
                key="strat_profile",
            )
        with col_b:
            bias = st.selectbox(
                "Directional bias",
                options=_BIAS_OPTIONS,
                index=_BIAS_OPTIONS.index(bias_default),
                format_func=lambda v: _BIAS_LABELS[v],
                key="strat_bias",
            )

        # ── Scan-mode overlay row ────────────────────────────────────────
        # Static  → planner uses fixed (Δ, DTE, width) preset values.
        # Adaptive → ChainScanner sweeps (DTE × Δ × width) grid and picks
        # the highest-EV candidate that clears |Δshort|×(1+edge_buffer).
        # Both RiskManager and the executor's live-credit recheck switch
        # to the same Δ-aware floor when adaptive is selected, so the
        # planner / risk / exec floors never drift.
        col_s, col_e = st.columns(2)
        scan_default = saved_payload.get("scan_mode") or current.scan_mode
        if scan_default not in ("static", "adaptive"):
            scan_default = "static"
        edge_default = saved_payload.get("edge_buffer", current.edge_buffer)
        with col_s:
            scan_mode = st.radio(
                "Scan mode",
                options=["static", "adaptive"],
                index=0 if scan_default == "static" else 1,
                format_func=lambda v: (
                    "Static — fixed Δ/DTE/width" if v == "static"
                    else "Adaptive — chain scanner picks best EV"
                ),
                horizontal=True,
                key="strat_scan_mode",
                help="Adaptive replaces the static preset triple with a "
                     "(DTE × Δ × width) grid sweep, scoring each candidate "
                     "by per-dollar-risked EV. Floor becomes "
                     "|Δshort|×(1+edge_buffer) so it stays above breakeven "
                     "for whatever Δ the scanner picks.",
            )
        with col_e:
            edge_buffer = st.slider(
                "Edge buffer (over breakeven C/W)",
                0.0, 0.50, float(edge_default), 0.01,
                disabled=(scan_mode != "adaptive"),
                help="Required C/W = |Δshort| × (1 + edge_buffer). "
                     "10% is a reasonable default — drops to 5% in tight "
                     "tape, raise to 20%+ if you want to demand more cushion "
                     "before taking the trade.",
                key="strat_edge_buffer",
            )

        # ── Profit-take overlay row (skill 30) ───────────────────────────
        # Top-level slider that overlays on top of whichever profile is
        # chosen — same pattern as scan_mode / edge_buffer. Lets an
        # operator A/B test 30/40/50/60/70% in the backtester against
        # the built-in preset defaults (Conservative 0.60, Balanced 0.50,
        # Aggressive 0.40) without falling into the Custom profile.
        # Persisted as a top-level overlay in STRATEGY_PRESET.json.
        profit_default = saved_payload.get(
            "profit_target_pct", current.profit_target_pct
        )
        try:
            profit_default = float(profit_default)
        except (TypeError, ValueError):
            profit_default = current.profit_target_pct
        # Clamp to slider range so a previously-saved out-of-range value
        # doesn't crash the widget.
        profit_default = max(0.20, min(0.85, profit_default))
        profit_target_pct = st.slider(
            "Profit-take threshold (close at X% of initial credit)",
            0.20, 0.85, profit_default, 0.05,
            key="strat_profit_target",
            help="Industry-standard 50% closes winners before late-cycle "
                 "gamma chews them up. Lower (30–40%) recycles capital "
                 "faster; higher (60–70%) rides winners further. Per-preset "
                 "defaults: Conservative 60%, Balanced 50%, Aggressive 40%. "
                 "Set here to override on any preset without switching to "
                 "Custom — saved as a top-level overlay in STRATEGY_PRESET.json.",
        )

        # Preview line for the chosen built-in.
        if profile in PRESETS:
            preview = PRESETS[profile]
            mode_tag = ("ADAPTIVE scan" if scan_mode == "adaptive"
                        else "STATIC scan")
            st.caption(
                f"Selected preset → {preview.description}  · {mode_tag} "
                f"(edge buffer {edge_buffer:.2f}, "
                f"profit-take {profit_target_pct:.0%})"
            )

        # Custom overrides — only meaningful when profile == "custom".
        custom_payload: Optional[Dict] = None
        if profile == "custom":
            seed = current if current.name == "custom" else BALANCED
            custom_payload = _custom_inputs(seed)

        # Apply / status row
        ac1, ac2 = st.columns([1, 3])
        with ac1:
            apply_clicked = st.button(
                "💾 Apply", type="primary", width='stretch',
                key="strat_apply",
            )
        with ac2:
            if is_loop_running:
                st.caption(
                    "Agent is running — changes apply on the **next cycle** "
                    "(no restart, no current-cycle interruption)."
                )
            else:
                st.caption(
                    "Agent is stopped — the new preset will load on the "
                    "first cycle when you click ▶ Start Agent."
                )

        if apply_clicked:
            try:
                save_active_preset(
                    profile=profile,
                    directional_bias=bias,
                    custom=custom_payload,
                    scan_mode=scan_mode,
                    edge_buffer=edge_buffer,
                    profit_target_pct=profit_target_pct,
                )
                st.toast(
                    f"Saved profile=**{profile}**, bias=**{bias}**, "
                    f"scan=**{scan_mode}** (edge {edge_buffer:.2f}), "
                    f"profit-take **{profit_target_pct:.0%}** — "
                    "active on next cycle.",
                    icon="✅",
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save preset: {exc}")


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

@st.fragment(run_every=REFRESH_INTERVAL)
def render_live_monitor() -> None:
    """Render the Live Monitoring tab — single entry point for the trading agent."""

    # ── Session-boot orphan sweep ─────────────────────────────────────────
    # Runs exactly once per Streamlit session.  If a previous session's
    # cycle subprocess survived a crash or auto-reload (orphan reparented
    # to init), or AGENT_RUNNING is set but AGENT_PID points to a dead
    # process, this sweep cleans it up so the dashboard always lands on
    # a single-process state.  See ``_sweep_orphans_at_session_boot``.
    boot_sweep = _sweep_orphans_at_session_boot()

    # ── Self-heal a zombie agent loop ─────────────────────────────────────
    # Streamlit's file watcher restarts the Python process on code edits,
    # killing the daemon thread that runs the agent loop while leaving
    # the AGENT_RUNNING sentinel on disk. Without this check the UI shows
    # "ACTIVE [LIVE]" / "Stop Agent" but no cycle subprocess ever spawns
    # because there's no live thread to call ``_run_one_cycle``. See
    # ``_ensure_loop_alive_if_intended`` for the full rationale.
    revived = _ensure_loop_alive_if_intended()

    loop_running  = _is_loop_running()
    cycle_running = AGENT_PID.exists()
    dry_mode      = _is_dry_run_mode()

    # ── Header row ────────────────────────────────────────────────────────
    st.subheader("Live Portfolio Monitor")

    if boot_sweep is not None:
        # A previous session left orphan agent processes alive and we
        # cleaned them up before this dashboard rendered.  Surface what
        # happened so the operator knows why the previous "Stop" didn't
        # fully take and what state we're in now.
        killed = boot_sweep.get("killed_pids", [])
        swept_match = boot_sweep.get("swept", 0)
        bits = []
        if killed:
            bits.append(f"terminated PID(s) {killed}")
        if swept_match:
            bits.append("pkill cleared straggler agent.py processes")
        detail = "; ".join(bits) if bits else "cleared stale sentinels"
        st.warning(
            f"🧹 Cleaned up orphan agent state on session boot — {detail}. "
            "You're on a clean single-process baseline. Click **Start Agent** "
            "to begin a fresh cycle."
        )

    if revived:
        # Surface what just happened so the user understands why their UI
        # says "Stop" but the most-recent log line is timestamped before
        # this rerun — the loop was sleeping behind a dead thread until
        # this render call woke it back up.
        st.warning(
            "🔄 Agent loop was auto-revived after a Streamlit code reload. "
            "Cycle activity will resume on the next tick. If you didn't "
            "expect this — click **Stop Agent** to halt cleanly, then "
            "Start again."
        )

    # ── Strategy profile panel (first — pick risk + bias BEFORE starting) ─
    render_strategy_profile_panel()

    # ── Dry Run toggle (most prominent choice — pick BEFORE starting) ─────
    with st.expander(
        "Dry Run Mode — simulate after hours without real orders",
        # User preference: collapsed by default. The toggle inside is a
        # niche option that only matters once per session, so it
        # shouldn't take vertical space when not in use.
        expanded=False,
    ):
        dry_col, info_col = st.columns([1, 2])
        with dry_col:
            new_dry = st.toggle(
                "Enable Dry Run",
                value=dry_mode,
                disabled=loop_running,
                help="Can only be changed while the agent is stopped.",
                key="dry_run_toggle",
            )
            if not loop_running and new_dry != dry_mode:
                if new_dry:
                    DRY_RUN_FLAG.write_text(_now())
                else:
                    DRY_RUN_FLAG.unlink(missing_ok=True)
                st.rerun()

        with info_col:
            if new_dry or dry_mode:
                st.info(
                    "**Dry Run is ON.** The agent will:\n"
                    "- Run the full pipeline: real market data, option chains, "
                    "regime classification, all 8 risk guardrails\n"
                    "- Bypass the market-hours check (`FORCE_MARKET_OPEN=true`) "
                    "so you can simulate after hours\n"
                    "- Log every decision to `signals.jsonl` as `action: dry_run` — "
                    "no orders submitted to Alpaca\n\n"
                    "**Perfect for after-hours review:** see exactly what the agent "
                    "would trade tonight using today's closing prices and live Greeks."
                )
            else:
                st.info(
                    "**Dry Run is OFF — LIVE mode.** Orders are submitted to Alpaca "
                    "when all risk guardrails pass. The market-hours check is enforced "
                    "(`9:25 AM – 4:05 PM ET` only).\n\n"
                    "Enable Dry Run to simulate the full pipeline after hours "
                    "without risking capital."
                )

    # ── Agent control buttons ──────────────────────────────────────────────
    btn_cols = st.columns([2, 2, 2, 1])

    with btn_cols[0]:
        if loop_running:
            if st.button("⏹ Stop Agent", type="secondary", width='stretch'):
                _stop_agent()
                st.toast("Stop requested — current cycle will finish then halt.", icon="⏹")
                st.rerun()
        else:
            label = "▶ Start (Dry Run)" if dry_mode else "▶ Start Agent"
            btn_type = "secondary" if dry_mode else "primary"
            if st.button(label, type=btn_type, width='stretch'):
                _start_agent(dry_run=dry_mode)
                mode = "DRY-RUN" if dry_mode else "LIVE"
                st.toast(f"Agent loop started [{mode}]!", icon="▶")
                st.rerun()

    with btn_cols[1]:
        if PAUSE_FLAG.exists():
            if st.button("▶ Resume", width='stretch'):
                PAUSE_FLAG.unlink(missing_ok=True)
                st.toast("Agent resumed.", icon="▶")
                st.rerun()
        else:
            if st.button("⏸ Pause", width='stretch', disabled=not loop_running):
                PAUSE_FLAG.write_text(_now())
                st.toast("Agent paused — no new orders until resumed.", icon="⏸")
                st.rerun()

    with btn_cols[2]:
        run_once_label = "⚡ Run Once (Dry)" if dry_mode else "⚡ Run Once"
        if st.button(run_once_label, width='stretch', disabled=cycle_running):
            if not loop_running:
                _is_dry = dry_mode

                def _one_shot(is_dry=_is_dry):
                    mode = "DRY-RUN" if is_dry else "LIVE"
                    _append_log(f"[{_now()}] --- One-shot cycle start [{mode}] ---")
                    rc = _run_one_cycle(dry_run=is_dry)
                    _append_log(f"[{_now()}] --- One-shot cycle end [{mode}] (exit={rc}) ---")

                t = threading.Thread(target=_one_shot, daemon=True)
                t.start()
                mode = "dry-run" if dry_mode else "live"
                st.toast(f"Running one {mode} cycle now…", icon="⚡")
                st.rerun()

    with btn_cols[3]:
        if st.button("🔴", width='stretch',
                     help="SIGKILL the running cycle immediately (emergency)",
                     disabled=not cycle_running):
            _kill_current_cycle()
            st.toast("Cycle killed.", icon="🔴")
            st.rerun()

    # ── Status banner ──────────────────────────────────────────────────────
    mode_badge = " · DRY RUN" if dry_mode else " · LIVE"
    # Process-singleton verification — counts live agent.py processes
    # via the same pgrep pattern the orphan sweep uses.  Renders inline
    # with the status banner so the operator can confirm at a glance
    # that exactly one agent is running (or see the warning if multiple).
    singleton_pill = _render_singleton_pill()
    if loop_running and cycle_running:
        pid = AGENT_PID.read_text().strip() if AGENT_PID.exists() else "?"
        if dry_mode:
            st.warning(f"Agent is **RUNNING [DRY RUN]** — cycle in progress (PID {pid}) — no orders will be placed{singleton_pill}")
        else:
            st.success(f"Agent is **RUNNING [LIVE]** — cycle in progress (PID {pid}){singleton_pill}")
    elif loop_running:
        if dry_mode:
            st.warning(f"Agent is **ACTIVE [DRY RUN]{mode_badge}** — waiting for next cycle — no orders will be placed{singleton_pill}")
        else:
            st.success(f"Agent is **ACTIVE [LIVE]** — waiting for next cycle{singleton_pill}")
    elif PAUSE_FLAG.exists():
        st.warning(
            f"Agent is **PAUSED** since {_safe_read_text(PAUSE_FLAG)[:19]} UTC. "
            f"Click ▶ Resume to continue.{singleton_pill}"
        )
    else:
        if dry_mode:
            st.info(f"Agent is **STOPPED** · Dry Run mode is armed — click ▶ Start (Dry Run) to simulate.{singleton_pill}")
        else:
            st.error(f"Agent is **STOPPED** — click ▶ Start Agent to begin live trading.{singleton_pill}")

    st.divider()

    # ── Load live data ─────────────────────────────────────────────────────
    config = _get_config()
    journal_df = _load_journal_df()

    equity = 0.0
    total_pnl = 0.0
    spreads: List[Dict] = []
    ungrouped_legs: List[Dict] = []

    # ── Broker-state fetch gating ─────────────────────────────────────────
    # Goal: don't hammer Alpaca during idle, but ALSO don't blank the
    # Open-Positions table the moment the user reloads the page.
    #
    # Original design: only call ``_fetch_spreads`` when the agent loop
    # is running OR a one-shot ``_bm_force_refresh`` flag is set. That
    # was great for log-spam reduction but broke two ways:
    #   1. Auto-refresh fragment ticks ~3 s later wiped the
    #      just-displayed spreads (the flag is a one-shot).
    #   2. A browser reload creates a fresh ``st.session_state``, so
    #      any session-scoped snapshot dies on F5 → "No open positions"
    #      reappears even when the broker has filled positions.
    #
    # Fix: track "did the user ask for broker data at least once since
    # this Streamlit process started" via ``_broker_fetch_marker``,
    # which is backed by ``@st.cache_resource`` (process-scoped — it
    # survives session resets). Once that marker is set, EVERY render
    # routes through ``_fetch_spreads_cached``. The 30 s
    # ``@st.cache_data`` TTL on that function absorbs fragment ticks
    # (cache hit = microseconds, no Alpaca call), so we hit Alpaca at
    # most ~once per 30 s — same rate as before — while the displayed
    # data stays continuous across reloads, fragment ticks, and
    # tab-switches within the TTL window.
    fetch_broker_now = st.session_state.pop("_bm_force_refresh", False)
    marker = _broker_fetch_marker()
    if fetch_broker_now or loop_running:
        marker["activated"] = True

    should_fetch_broker = bool(config) and (
        loop_running or fetch_broker_now or marker["activated"]
    )
    if should_fetch_broker:
        account = _fetch_account(config)
        equity = float(account.get("equity") or 0)
        spreads, ungrouped_legs = _fetch_spreads(config)
        # Compute total Unrealized P&L by SUMMING what's actually shown
        # in the Open Positions table. The previous version read
        # ``account.unrealized_pl`` directly from Alpaca's /v2/account
        # endpoint, but that field is unreliable for option positions
        # on paper accounts — Alpaca consistently reports 0 even when
        # individual leg snapshots have correct unrealized_pl values.
        # Summing per-spread (+ per-leg for any unclassified) gives a
        # number that always matches the table the user is looking at.
        # Falls back to the broker's account-level field only if our
        # local sum is exactly zero — covers the edge case of an
        # account holding only long stock with no option spreads.
        total_pnl = (
            sum(float(s.get("net_unrealized_pl") or 0) for s in spreads)
            + sum(float(L.get("unrealized_pl") or 0) for L in ungrouped_legs)
        )
        if total_pnl == 0.0:
            total_pnl = float(account.get("unrealized_pl") or 0)

    if equity == 0.0 and not journal_df.empty:
        nonzero = journal_df[journal_df["account_balance"] > 0]["account_balance"]
        if not nonzero.empty:
            equity = nonzero.iloc[-1]

    # ── Market Lean (50-cycle regime mode) ────────────────────────────
    # Take the mode regime across the last 50 *classified* journal rows.
    # Surfaced on the metric row as a summary aggregation — the decision
    # engine uses each ticker's OWN per-ticker regime, never this rolled-up
    # value. Pre-2026-05-15 this was labelled "Dominant Regime" which read
    # as if it were a global gate; relabelled to "Market Lean" so the
    # operator doesn't conflate the rollup with the actual decision input.
    # We exclude rows whose regime field is empty / "unknown" because
    # those are predominantly ``skipped_existing`` entries — the agent
    # skips a ticker before classification fires when it already has an
    # open position or pending order, so no regime label is recorded.
    # Once you hold positions on 3+ tickers (typical), those skip rows
    # outnumber the genuinely-classified rejected/submitted rows in any
    # 20-row window and would push the mode to "unknown" — exactly the
    # UI bug we're fixing here.
    #
    # Widening the window from 20 → 50 also helps so a single cycle's
    # batch of skip rows doesn't dominate the count when classification
    # rows from earlier cycles are still relevant context.
    regime = "unknown"
    if not journal_df.empty:
        recent = journal_df.tail(50)
        valid = recent[
            recent["regime"].notna()
            & (recent["regime"] != "")
            & (recent["regime"] != "unknown")
        ]
        if not valid.empty:
            regime = valid["regime"].value_counts().idxmax()

    # The countdown is only meaningful when the background loop is alive
    # — otherwise nothing is going to fire when the wall clock hits zero.
    # Pass ``None`` so ``metric_row`` renders "—" + a "Stopped" chip instead
    # of a misleading "290s" timer.
    if loop_running:
        now = datetime.now()
        cycle_secs: Optional[int] = max(
            0,
            CYCLE_INTERVAL_SEC - (now.minute * 60 + now.second) % CYCLE_INTERVAL_SEC,
        )
    else:
        cycle_secs = None

    # ── Realized P&L from today's closes ───────────────────────────────────
    # Skill 19 §1.2 decoupling pass #2 — delegated to JournalReader so
    # the dashboard tile, the EOD Telegram recap, and _render_closed_today
    # all see the same answer. Pre-2026-05-21 each had its own filter
    # logic and they drifted; the -$2,976 EOD phantom recap was the
    # canonical failure (dashboard tile already had the dry-run filter,
    # EOD builder didn't).
    realized_today = 0.0
    try:
        from trading_agent.journal_reader import JournalReader
        realized_today = JournalReader(str(JOURNAL_PATH)).realized_pl_today()
    except Exception as exc:                                 # noqa: BLE001
        # Defensive: if the journal is unreadable or schema drifts,
        # render the unrealized-only tile rather than crash the
        # dashboard.
        logger.warning("Realized-P&L compute failed: %s", exc)
        realized_today = 0.0

    # ── Metrics row ────────────────────────────────────────────────────────
    metric_row(equity, total_pnl, regime, cycle_secs,
               realized_pnl=realized_today)

    # ── Cycle staleness beacon ────────────────────────────────────────────
    # If the latest journal entry is older than 5 minutes, the agent
    # may be in trouble — a cycle takes ~30-60s and fires every 5 min,
    # so a fresh journal row should appear at most ~6 min after the
    # previous one.  Render a clear orange/red banner when stale.  The
    # beacon is suppressed when the loop is stopped (the operator
    # already knows nothing's running) and on a brand-new install
    # (empty journal).  See _sweep_orphan_agents for the complementary
    # process-side health check.
    _render_cycle_staleness_beacon(journal_df, loop_running)

    # ── Stuck-position banner (skill 32 §3.5) ─────────────────────────
    # Aggregates PDT-blocked + close-cooldown state into one prominent
    # red banner so the operator sees the manual-intervention need
    # the moment they open the dashboard, without scrolling. Reads
    # the same journal markers the agent's gates use, so what the
    # banner says == what the agent is actually doing.
    _render_stuck_position_banner(journal_df, held_tickers=None)

    st.divider()

    # ── Open positions ─────────────────────────────────────────────────────
    op_hdr_col, op_btn_col = st.columns([4, 1])
    with op_hdr_col:
        st.subheader("Open Positions")
    with op_btn_col:
        # Manual one-off broker pull — useful when the agent is stopped
        # but the operator wants to peek at live broker state. Sets a
        # session-state flag that the next fragment-tick consumes.
        if not loop_running and st.button(
            "↻ Refresh broker state",
            key="bm_force_refresh_btn",
            help=(
                "Hit Alpaca once for the latest positions + account "
                "equity. While the agent is stopped, broker state is "
                "not auto-polled (no signal to monitor)."
            ),
        ):
            st.session_state["_bm_force_refresh"] = True
            # Clear the cached fetches so the manual click definitely
            # round-trips to Alpaca rather than serving the TTL cache.
            try:
                _fetch_account_cached.clear()
                _fetch_spreads_cached.clear()
            except Exception:
                pass
            st.rerun()
    if not should_fetch_broker:
        st.caption(
            "ℹ️ Agent stopped — broker positions not auto-polled. "
            "Click **↻ Refresh broker state** above for a one-off "
            "snapshot, or **Start Agent** to resume polling."
        )
    # Pass journal_df so the table can add the "Why" column + entry-
    # justification expander pulling thesis + risk-manager checks from
    # the matching submitted entry trade for each open spread.
    positions_table(spreads, journal_df=journal_df)

    # Origin breakdown — concise inline summary so the operator can tell
    # at a glance how many spreads have full trade-plan context vs were
    # reconstructed from leg structure (still tradeable; just less rich
    # exit-rule context).
    n_matched = sum(1 for s in spreads if s.get("origin") == "trade_plan")
    n_inferred = sum(1 for s in spreads if s.get("origin") == "inferred")
    if n_inferred > 0:
        st.caption(
            f"📋 {n_matched} spread(s) matched to a `trade_plan_*.json`, "
            f"{n_inferred} **inferred** from broker leg structure (no "
            "matching plan — likely an older fill whose plan history "
            "was rotated out, or opened manually). Inferred rows still "
            "compute live P&L from leg snapshots; their `original_credit` "
            "is recovered from each leg's `avg_entry_price`."
        )

    # Truly malformed legs (failed OCC parse, etc.) still surface as a
    # last-resort fallback so nothing on the broker is silently hidden.
    if ungrouped_legs:
        st.caption(
            f"⚠️ Unclassifiable legs ({len(ungrouped_legs)}) — broker "
            "positions whose OCC symbol couldn't be parsed or whose leg "
            "combination doesn't fit a known spread shape."
        )
        ungrouped_legs_table(ungrouped_legs)

    # ── Closed Today (collapsed by default) ───────────────────────────────
    # Lists every spread the position-monitor closed today via an exit
    # signal (strike_proximity / profit_target / hard_stop / regime_shift
    # / dte_safety / expired) along with the realised P&L and the exit
    # justification.  Sourced from journal rows where action="closed" —
    # written by ``agent.py:_journal_close_event`` (added 2026-05-06).
    # Sits below Open Positions so the live broker state stays the
    # operator's primary anchor; closes are a secondary audit-trail
    # view.  If no closes happened today the expander is hidden
    # entirely so the operator doesn't see an empty section.
    _render_closed_today(journal_df)

    # ── Close Failures Today (collapsed by default) ───────────────────────
    # Same source — but filters to action="close_failed" rows that are
    # written when the executor's DELETE was rejected by Alpaca (PDT,
    # uncovered, insufficient buying power).  These positions are still
    # open on the broker.  Hidden when there are zero failures, so the
    # absence of the panel is itself a positive signal.
    _render_close_failures_today(journal_df)
    st.divider()

    # ── Equity curve (collapsed by default per user preference) ───────────
    equity_df = journal_df[journal_df["account_balance"] > 0].copy()
    if not equity_df.empty:
        with st.expander("📈 Equity Curve", expanded=False):
            st.plotly_chart(equity_curve_chart(equity_df), width='stretch')

    # ── Guardrail status (always expanded per user preference) ────────────
    # Per-ticker × per-guardrail grid for the latest cycle (mode-scoped).
    # Each cell carries the value-bearing chip (e.g. "0.34 ≥ 0.20",
    # "$200 ≤ $2000", "FORCED") computed by ``_compact_for`` so the
    # operator can see WHY a check passed/failed without hovering.
    # Hover the cell for the verbatim risk-manager string.  The legacy
    # single-row 8-card panel was removed because the grid now carries
    # strictly more information for every ticker in the cycle.
    active_mode = "DRY-RUN" if dry_mode else "LIVE"
    # Build the held-tickers set from the same broker fetch that drives
    # the Open Positions table — single source of truth. Passed to the
    # guardrail grid so a ticker can only show as "🔒 HOLDING" when its
    # position genuinely exists at the broker right now. Without this
    # cross-check, a ticker whose limit order was submitted earlier and
    # then cancelled (stale-order maintenance / DAY-tif expiry / manual
    # cancel) would keep showing HOLDING for the rest of the day even
    # though nothing is actually open.
    held_tickers = {s.get("underlying", "") for s in spreads}
    held_tickers.discard("")  # defensive — drop any blank symbols
    with st.expander(
        f"🛡️ Risk Guardrail Status — Latest Cycle [{active_mode}]",
        expanded=True,
    ):
        # Sector-lean strip (added 2026-05-15). Renders above the
        # per-ticker grid so the operator gets the rolled-up picture
        # first — useful for spotting "all financials bullish, but
        # XLF idiosyncratically sideways" patterns that the row-by-row
        # grid would otherwise force you to assemble in your head.
        # Computed off the LATEST classified row per ticker, grouped
        # by sector via trading_agent.sector_map.
        sector_regime_strip(journal_df)

        # Read the active preset's max_risk_pct so the Max-Loss column
        # header reflects the actual budget (e.g. "≤ 5% Equity" instead
        # of the hardcoded legacy "≤ 2% Equity").  Defensive try/except —
        # a missing or malformed STRATEGY_PRESET.json must not crash the
        # dashboard render; the helper falls back to the legacy label.
        try:
            _grid_max_risk_pct = float(load_active_preset().max_risk_pct)
        except Exception:                                    # noqa: BLE001
            _grid_max_risk_pct = None
        guardrail_grid(
            _guardrail_grid_from_journal(
                journal_df,
                current_mode=active_mode,
                held_tickers=held_tickers,
            ),
            max_risk_pct=_grid_max_risk_pct,
        )

    # ── SMA drift caption (Market OPEN/CLOSED moved to page header) ───────
    # The OPEN/CLOSED status now lives as a coloured badge in the
    # top-right of the page header (rendered in app.py), so it's always
    # visible from any tab without taking vertical space here. We keep
    # only the SMA50/SMA200 drift + RSI line as a compact one-line
    # caption, which is genuinely scrollable context that isn't
    # redundant with the header badge.
    if not journal_df.empty:
        last = journal_df.iloc[-1]
        sma50, sma200, rsi = last.get("sma_50", 0), last.get("sma_200", 0), last.get("rsi_14", 0)
        if sma50 and sma200:
            drift = (sma50 - sma200) / sma200 * 100
            st.caption(
                f"Last signal — SMA50/SMA200 drift: {drift:+.2f}%  |  "
                f"RSI-14: {rsi:.1f}"
            )
    st.divider()

    # ── Agent log expander ─────────────────────────────────────────────────
    # User preference: collapsed by default. The log is a verbose debug
    # tool; users who need it can click open. Default-collapse keeps the
    # important panels above the fold.
    with st.expander("Agent Log (last 50 lines)", expanded=False):
        if AGENT_LOG.exists():
            # _safe_read_text handles the rare case where a non-UTF-8
            # byte slips into the log (e.g. a Windows-1252 char from a
            # vendor SDK trace). The previous strict ``read_text()``
            # crashed the entire dashboard render with
            # ``UnicodeDecodeError`` when this happened.
            lines = _safe_read_text(AGENT_LOG).splitlines()
            log_text = "\n".join(lines[-50:])
            st.code(log_text, language="text")
        else:
            st.caption("No log yet — start the agent to see output here.")

    # ── Adaptive scanner diagnostics ───────────────────────────────────────
    # Surfaces the per-ticker scan_results block written by the agent so
    # users can see why candidates are being rejected even when zero
    # trades fire (e.g. cw_below_floor with edge_buffer too tight).
    _render_scanner_diagnostics_panel(journal_df)

    # ── Journal expander ───────────────────────────────────────────────────
    # User preference: ALWAYS expanded. Journal entries are the operator's
    # primary signal stream — what the agent decided this cycle, why
    # candidates were rejected, what got submitted. They want this open
    # at all times so they can scroll through cycle history without
    # clicking.
    with st.expander("Recent Journal Entries", expanded=True):
        if journal_df.empty:
            st.info(
                "No journal entries found at "
                "trade_journal/signals_live.jsonl "
                "(or legacy trade_journal/signals.jsonl)."
            )
        else:
            # Filter out orphan event-only rows (cycle_error /
            # after_hours_shutdown entries written by the stale-order
            # canceller and the after-hours guard). They have no
            # ticker/action and otherwise pollute the table with
            # rows full of blanks + regime="unknown". A separate caption
            # below counts them so the operator still sees the activity.
            display_df = journal_df
            n_orphans = 0
            if "ticker" in display_df.columns:
                has_ticker = display_df["ticker"].notna() & (
                    display_df["ticker"].astype(str).str.strip() != ""
                )
                n_orphans = int((~has_ticker).sum())
                display_df = display_df[has_ticker]

            cols = ["timestamp", "ticker", "action", "regime", "notes"]
            cols = [c for c in cols if c in display_df.columns]
            st.dataframe(
                display_df[cols].tail(100).iloc[::-1],
                width='stretch',
                hide_index=True,
            )
            if n_orphans:
                st.caption(
                    f"ℹ️ Hiding {n_orphans} agent-event row(s) "
                    "(after-hours shutdown / stale-order cancellation "
                    "logs) that have no ticker/action context."
                )

    # ── Manual refresh ─────────────────────────────────────────────────────
    # Note: auto-refresh is handled by @st.fragment(run_every=REFRESH_INTERVAL)
    # above. Do NOT call _auto_refresh() here — it would add an extra
    # time.sleep+rerun loop that triggers full-page reruns every second,
    # breaking other tabs (especially the backtesting sidebar).
    st.divider()
    col_r1, col_r2 = st.columns([5, 1])
    with col_r1:
        st.caption(f"Auto-refreshes every {REFRESH_INTERVAL}s via fragment")
    with col_r2:
        if st.button("Refresh Now"):
            st.rerun()


# =====================================================================
# Mobile essentials dashboard (routed via ?view=mobile)
# =====================================================================
#
# Architecture: a single-column compact render path that REPLACES the
# full desktop dashboard when the user visits /?view=mobile. Same
# Streamlit process, same data sources, same cached primitives — only
# the UI layer differs. The full dashboard is still one URL change
# away (a footer link strips the query param).
#
# Design constraints (informed by Apple HIG + Material touch targets):
#   - Single column throughout — no st.columns() splits that would
#     collapse poorly on a 375 px viewport.
#   - All buttons sized for ≥44 px touch targets; primary actions
#     (Start/Stop) bumped to 56 px via inline CSS for thumb reach.
#   - No broker fetch on first load — populate from journal so the
#     page opens in <500 ms on a slow phone connection. The user can
#     tap "🔄 Refresh broker" to force a live position pull.
#   - No charts, no guardrail grid, no settings, no per-tab navigation.
#     If the operator needs that detail, they switch to desktop view.
#
# Routed from app.py via:
#     if st.query_params.get("view") == "mobile":
#         render_mobile_dashboard()
#         st.stop()
#
# Lives at the end of live_monitor.py rather than its own module
# because it shares >80% of its data-fetching with the desktop render
# (journal loading, spread fetching, agent state, action buttons) and
# splitting it out would mean duplicating those imports + constants.

def render_mobile_dashboard() -> None:
    """Compact single-column dashboard for on-the-go phone monitoring.

    Renders only the fields the operator needs to glance at while
    away from a desktop:
      • Agent state (▶ running / ⏹ stopped / ⏸ paused) + last cycle
        timestamp (ET) with a freshness color
      • Portfolio equity (from journal's last non-zero ``account_balance``)
      • Day P&L (today's realised + unrealised sum)
      • Open positions count + compact per-position list
      • Last 5 journal events
      • Big touch-friendly Start / Stop / Refresh buttons
      • Footer link back to the desktop view

    Does NOT render: charts, guardrail grid, preset config, scanner
    diagnostics, close-failure panel, or anything that needs more
    than a glance to interpret. The operator escalates to desktop
    view for those.
    """
    # ── Mobile-specific CSS overrides (touch targets, single-column) ──
    # Streamlit's default button height is ~38 px — below Apple's 44 px
    # minimum touch target. Bump primary buttons to 56 px. Hide the
    # market-status badge wrapper that was added for the desktop header
    # (we render our own pill inline).
    st.markdown(
        """
        <style>
        /* Force everything mobile-first regardless of viewport */
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.5rem !important;
        }
        [data-testid="stHorizontalBlock"] > div {
            width: 100% !important;
        }
        .block-container,
        [data-testid="stAppViewBlockContainer"] {
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-top: 0.5rem !important;
            max-width: 600px !important;
        }
        /* Big touch-friendly buttons (56 px primary, 44 px secondary) */
        .stButton > button {
            min-height: 56px !important;
            font-size: 1.05rem !important;
            font-weight: 600 !important;
        }
        /* Compact metric tiles — fit 3 in a phone screen */
        [data-testid="stMetricValue"] {
            font-size: 1.4rem !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.8rem !important;
            opacity: 0.7 !important;
        }
        /* Hide sidebar toggle on mobile — there's no sidebar here */
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── Live state ─────────────────────────────────────────────────────
    loop_running = _is_loop_running()
    dry_mode = _is_dry_run_mode()
    paused = PAUSE_FLAG.exists()

    # ── Header pill (Title + Market status in one line) ────────────────
    try:
        from trading_agent.market_hours import is_within_market_hours
        market_open = is_within_market_hours()
    except Exception:
        market_open = None
    if market_open is True:
        mkt_bg, mkt_label = "#1b8a3a", "🟢 OPEN"
    elif market_open is False:
        mkt_bg, mkt_label = "#a62a2a", "🔴 CLOSED"
    else:
        mkt_bg, mkt_label = "#5a5a5a", "⚪ UNKNOWN"

    st.markdown(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;
                    margin-bottom:0.5rem">
          <h2 style="margin:0;font-size:1.3rem">📈 Trading Agent</h2>
          <span style="background:{mkt_bg};color:#fff;padding:0.3rem 0.6rem;
                       border-radius:6px;font-weight:600;font-size:0.8rem">
            {mkt_label}
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Agent status pill ──────────────────────────────────────────────
    if paused:
        agent_bg, agent_label, agent_emoji = "#f57c00", "PAUSED", "⏸"
    elif loop_running and dry_mode:
        agent_bg, agent_label, agent_emoji = "#1976d2", "DRY-RUN", "🧪"
    elif loop_running:
        agent_bg, agent_label, agent_emoji = "#1b8a3a", "RUNNING (LIVE)", "▶"
    else:
        agent_bg, agent_label, agent_emoji = "#666", "STOPPED", "⏹"

    st.markdown(
        f"""
        <div style="background:{agent_bg};color:#fff;padding:0.7rem 1rem;
                    border-radius:8px;text-align:center;font-weight:600;
                    font-size:1.1rem;margin-bottom:1rem">
          {agent_emoji} Agent {agent_label}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Load journal once (single read, used by all panels below) ──────
    journal_df = _load_journal_df()

    # ── Equity + Day P&L + Position count ──────────────────────────────
    equity = 0.0
    if not journal_df.empty and "account_balance" in journal_df.columns:
        nonzero = journal_df[journal_df["account_balance"] > 0]["account_balance"]
        if not nonzero.empty:
            equity = float(nonzero.iloc[-1])

    # Today's realised P&L from closed events
    today_str = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    realized_pl = 0.0
    if not journal_df.empty and "action" in journal_df.columns:
        closed_today = journal_df[
            (journal_df["action"] == "closed")
            & (journal_df["timestamp"].astype(str).str.startswith(today_str))
        ]
        for _, r in closed_today.iterrows():
            rs = r.get("raw_signal") or {}
            if isinstance(rs, dict):
                realized_pl += float(rs.get("net_unrealized_pl") or 0.0)

    # Open positions (use the cached broker fetch — same 30 s TTL as desktop)
    spreads: List[Dict] = []
    try:
        config = _get_config()
        spreads, _ = _fetch_spreads(config)
    except Exception:
        spreads = []
    unrealized_pl = sum(float(s.get("net_unrealized_pl") or 0.0) for s in spreads)
    total_pl = realized_pl + unrealized_pl

    # Three metric tiles (stacked single-column by the @media CSS above)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Equity", f"${equity:,.0f}")
    with m2:
        pl_sign = "+" if total_pl >= 0 else ""
        st.metric("Day P&L", f"{pl_sign}${total_pl:,.0f}",
                  delta=f"{pl_sign}${unrealized_pl:,.0f} unreal.",
                  delta_color="off")
    with m3:
        st.metric("Open Positions", str(len(spreads)))

    # ── Compact positions list (NOT a table — phones can't scroll wide) ─
    if spreads:
        st.markdown("**Open Positions**")
        for s in spreads:
            ticker = s.get("underlying", "?")
            strat = s.get("strategy_name", "?")
            credit = float(s.get("original_credit", 0)) * 100
            pl = float(s.get("net_unrealized_pl", 0))
            pct = (pl / credit * 100) if credit else 0.0
            pl_color = "#1b8a3a" if pl >= 0 else "#c62828"
            sign = "+" if pl >= 0 else ""
            st.markdown(
                f"""
                <div style="border:1px solid #e0e0e0;border-radius:8px;
                            padding:0.6rem 0.8rem;margin-bottom:0.4rem">
                  <div style="display:flex;justify-content:space-between;
                              align-items:baseline">
                    <span style="font-weight:600;font-size:1rem">
                      {ticker} <span style="color:#777;font-weight:400;
                                            font-size:0.85rem">· {strat}</span>
                    </span>
                    <span style="color:{pl_color};font-weight:600">
                      {sign}${pl:.0f} <span style="font-size:0.85rem;opacity:0.8">
                        ({sign}{pct:.0f}%)</span>
                    </span>
                  </div>
                  <div style="color:#888;font-size:0.78rem;margin-top:0.2rem">
                    credit ${credit:.0f} · exp {s.get('expiration','')[:10]}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No open positions.")

    # ── Last 5 journal events (excluding skip-noise) ───────────────────
    if not journal_df.empty and "action" in journal_df.columns:
        noise = {"skipped_existing", "skipped_rsi_gate",
                 "skipped_defense_first", "skipped_bias"}
        recent = journal_df[~journal_df["action"].isin(noise)].copy()
        recent = recent.sort_values("timestamp", ascending=False).head(5)
        if not recent.empty:
            st.markdown("**Recent activity**")
            for _, r in recent.iterrows():
                action = r.get("action", "?")
                ticker = r.get("ticker", "")
                ts_str = format_ts(r["timestamp"])
                # Color-code the action emoji
                emoji_map = {
                    "submitted": "📥", "closed": "📤", "close_failed": "⚠️",
                    "rejected": "🚫", "warning": "⚠️", "error": "❌",
                }
                emoji = emoji_map.get(action, "•")
                notes = (r.get("notes") or "")[:60]
                st.markdown(
                    f"""
                    <div style="border-left:3px solid #e0e0e0;
                                padding:0.3rem 0.7rem;margin-bottom:0.3rem">
                      <div style="font-size:0.85rem">
                        {emoji} <b>{ticker}</b> {action}
                      </div>
                      <div style="color:#888;font-size:0.72rem">
                        {ts_str} · {notes}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ── Cycle staleness beacon (mobile-compact version) ────────────────
    if loop_running and not journal_df.empty:
        try:
            latest_ts = pd.to_datetime(journal_df["timestamp"], utc=True).max()
            age_min = (pd.Timestamp.utcnow() - latest_ts).total_seconds() / 60.0
            if age_min < 6:
                age_color, age_emoji = "#1b8a3a", "🟢"
            elif age_min < 15:
                age_color, age_emoji = "#f57c00", "🟡"
            else:
                age_color, age_emoji = "#c62828", "🔴"
            st.markdown(
                f"""
                <div style="color:{age_color};font-size:0.85rem;text-align:center;
                            margin:0.5rem 0">
                  {age_emoji} Last cycle: {format_ts(latest_ts)} ({age_min:.1f} min ago)
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception:
            pass

    st.markdown("---")

    # ── Big touch-friendly action buttons ──────────────────────────────
    # All buttons go to 56 px via the CSS injected at the top of this
    # function. Single column — each button gets its own row.
    if loop_running:
        if st.button("⏹ Stop Agent", type="secondary", width="stretch"):
            _stop_agent()
            st.toast("Stop requested.", icon="⏹")
            st.rerun()
    else:
        if st.button("▶ Start Agent", type="primary", width="stretch"):
            _start_agent(dry_run=False)
            st.toast("Agent started.", icon="▶")
            st.rerun()

    if st.button("🔄 Refresh", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    # ── Footer: back to desktop view ───────────────────────────────────
    st.markdown(
        """
        <div style="text-align:center;margin-top:1.5rem;padding-bottom:1rem">
          <a href="?" style="color:#1976d2;text-decoration:none;
                            font-size:0.85rem">
            🖥 → Desktop view
          </a>
        </div>
        """,
        unsafe_allow_html=True,
    )
