#!/usr/bin/env bash
# All project checks in one call:
#   1. unit tests of the trajectory layer + contract scoring (no GPU);
#   2. verify_all: baseline reproduction, trajectory layer on both baselines, package/script
#      agreement, and "the audited dinov3 worktree is untouched".
# PYTHONDONTWRITEBYTECODE is exported for the whole tree: no tool may leave __pycache__ inside
# the read-only dinov3 worktree (heredoc scripts ignore sys.dont_write_bytecode set too late).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY="${PY:-/root/miniconda3/envs/dyh312_env/bin/python}"
"$PY" -m unittest scripts.test_trajectory_layer || exit 1
"$PY" scripts/verify_all.py || exit 1
