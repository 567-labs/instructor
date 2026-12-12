#!/usr/bin/env bash
# Keep the pip requirements in sync without resolving a second dependency set.
set -euo pipefail
cd "$(dirname "$0")/.."
pins=$(uv export --offline --locked --default-index https://pypi.org/simple \
    --no-default-groups --no-emit-project --no-hashes --no-annotate --no-header)
content="# Generated from uv.lock by bash scripts/core_requirements.sh --write
$pins"
case "$*" in
    --write) printf '%s\n' "$content" > requirements.txt ;;
    "") diff -u requirements.txt - <<< "$content" ;;
    *) echo "Usage: bash scripts/core_requirements.sh [--write]" >&2; exit 2 ;;
esac
