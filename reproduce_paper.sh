#!/usr/bin/env bash
# Reviewer check of the M2 paper assets. No GPU, no credentialed data; about one minute on a laptop CPU.
#
# 1. Runs the regression tests of the verifier (typed-number allow-list and reviewer mode).
# 2. Runs verify_assets_v3.py in reviewer mode: checks the SHA-256 of every frozen evidence file in this repository,
#    replays every recorded number from those files, and checks that each printed value is in the macro files and tables.
#
# The MC-MED evidence (results/revision_v2/evidence/ph3_*.json) and the main-manuscript sources are not in this
# repository. The verifier names the skipped files and ends with "PASS (...; partial, reviewer mode)": the MC-MED
# numbers are checked against the tables and macro files, but are not re-read from their withheld sources.
#
# Usage:  bash reproduce_paper.sh        (set PYTHON=/path/to/python to choose the interpreter)
set -euo pipefail
PY="${PYTHON:-$(command -v python3 || command -v python)}"
cd "$(dirname "$0")/mimic4ed-benchmark-main/src/revision_v2/paper_v2"

echo "== 1/2 regression tests of the verifier"
"$PY" -W ignore -m unittest test_verify_v3_allowlist test_verify_v3_reviewer

echo
echo "== 2/2 verifier, reviewer mode"
"$PY" verify_assets_v3.py --reviewer
