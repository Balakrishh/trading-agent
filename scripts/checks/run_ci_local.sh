#!/usr/bin/env bash
# run_ci_local.sh — every step of .github/workflows/ci.yml, in the same order.
#
# Run from the repo root before every push:
#     scripts/checks/run_ci_local.sh            # all CI steps
#     scripts/checks/run_ci_local.sh --quick    # skip pytest and the smoke checks
#     PYTHON=myenv/bin/python scripts/checks/run_ci_local.sh
#
# Exits non-zero on the first failing step and names it. The traceability
# step regenerates docs/traceability.md exactly as CI does; if that changes
# the file, commit the result. Keep this list in step with ci.yml.
set -uo pipefail

PY="${PYTHON:-python3}"
QUICK=0
[[ "${1:-}" == "--quick" ]] && QUICK=1
cd "$(git rev-parse --show-toplevel)" || exit 1

step() {
    local name="$1"; shift
    printf '== %s\n' "$name"
    if ! "$@"; then
        printf '\nFAIL: %s\n' "$name" >&2
        exit 1
    fi
}

traceability_current() {
    "$PY" scripts/checks/build_traceability.py >/dev/null || return 1
    if ! git diff --quiet -- docs/traceability.md; then
        echo "docs/traceability.md is stale — commit the regenerated file." >&2
        return 1
    fi
}

# job: invariants
step "Drift-prevention invariants (AST)"    "$PY" scripts/checks/scan_invariant_check.py
# job: sdd_checks
step "SDD — §3 quotes still match source"   "$PY" scripts/checks/scan_skill_quotes_match.py
step "SDD — skill footers vs cited-source"  "$PY" scripts/checks/scan_skill_freshness.py
step "SDD — traceability matrix is current" traceability_current
step "SDD — dry-run/live journal isolation" "$PY" scripts/checks/scan_dryrun_isolation.py

if [[ $QUICK -eq 0 ]]; then
    # job: tests (CI runs it on Python 3.11, 3.12 and 3.14)
    step "Pytest (full suite)"               "$PY" -m pytest tests/ -q --maxfail=10
    step "Smoke check — scan diagnostics"    "$PY" scripts/checks/run_scan_diagnostics_check.py
    step "Smoke check — journal split"       "$PY" scripts/checks/run_journal_split_check.py
fi

echo
echo "All CI steps passed$([[ $QUICK -eq 1 ]] && echo ' (quick: pytest and smoke checks skipped)')."
