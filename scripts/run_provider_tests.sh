#!/usr/bin/env bash
set -eu

exec uv run --no-sync pytest "$@" -m "${INSTRUCTOR_LIVE_TESTS:?Missing live provider selector}" \
  -n auto -rs --tb=short --junitxml="$RUNNER_TEMP/provider-evidence-${PROVIDER_REPORT:-initial}.xml"
