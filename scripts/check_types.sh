#!/usr/bin/env bash
# Check the installed interpreter and the full supported platform range.
set -euo pipefail
cd "$(dirname "$0")/.."
check=(uv run --no-sync ty check --error-on-warning "$@")
native=$(uv run --no-sync python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
"${check[@]}" --python-version "$native"
for version in 3.10 3.14 3.15; do
  "${check[@]}" --python-version "$version" --python-platform all
done
