#!/usr/bin/env bash
set -euo pipefail

retry_failures=false
if [[ "${1:-}" == "--retry-failures" ]]; then
  retry_failures=true
  shift
fi

run_tests() {
  local report="$1"
  shift
  uv run --no-sync pytest "$@" -n auto -rs --tb=short \
    --junitxml="$RUNNER_TEMP/provider-evidence-$report.xml"
}

status=0
run_tests initial "$@" || status=$?
if [[ "$status" == 5 ]]; then
  echo "::error::No configured provider tests were collected."
  exit "$status"
fi
if [[ "$status" == 1 && "$retry_failures" == true ]]; then
  if python -m scripts.provider_test_evidence --reports "$RUNNER_TEMP" --credit-only; then
    echo "::error::Anthropic credit exhausted. The live checks failed and need a funded account."
    exit "$status"
  fi
  echo "Retrying only failed live-provider tests once."
  run_tests retry "$@" --last-failed
else
  exit "$status"
fi
