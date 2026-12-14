#!/usr/bin/env bash
set -eu

# Providers run in parallel jobs. Stop this job on its first failed case.
exec uv run --no-sync pytest "$@" -m "llm(provider='${INSTRUCTOR_LIVE_PROVIDER:?Missing provider}')" \
  -x -rs --tb=short --junitxml="$RUNNER_TEMP/provider.xml"
