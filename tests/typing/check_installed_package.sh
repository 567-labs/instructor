#!/usr/bin/env bash
set -euo pipefail
export PACKAGE_EXTRAS=typing
exec "$(dirname "$0")/../packaging/check_package.sh"
