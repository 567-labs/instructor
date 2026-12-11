#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
python="${PACKAGE_PYTHON:-3.11}"
# Check both providers for a cold locked install without fetching or compiling dependencies.
UV_PROJECT_ENVIRONMENT="$tmp_dir/locked" uv sync --project "$repo_root" --python "$python" \
    --frozen --dry-run --no-default-groups --no-install-project --no-build --extra openai --extra anthropic
# Build once from the sdist, then install exactly what each user requested.
uv build --out-dir "$tmp_dir/dist" "$repo_root"
if [[ "${PACKAGE_EXTRAS:-}" == profiles ]]; then
    # Check release metadata once in CI without installing verifier dependencies in the consumer environments.
    uv run --isolated --no-project --python '>=3.11' --with packaging==25.0 python -I \
        "$repo_root/scripts/verify_release_artifacts.py" "$tmp_dir/dist" --source "$repo_root"
fi
wheels=("$tmp_dir"/dist/*.whl)
cp "$repo_root/tests/packaging/contract.py" "$tmp_dir/contract.py"
cd "$tmp_dir"
unset PYTHONPATH OPENAI_API_KEY OPENAI_ADMIN_KEY OPENAI_ORG_ID OPENAI_PROJECT_ID ANTHROPIC_API_KEY

constraints=()
if [ "${PACKAGE_SDK:-latest}" = minimum ]; then
    constraints=("openai==2.0.0" "pydantic==2.8.0")
fi
profiles=("${PACKAGE_EXTRAS:-legacy}")
case "${profiles[0]}" in
    profiles) profiles=("" openai anthropic openai,anthropic vertexai cli legacy) ;;
    typing) profiles=("" openai anthropic) ;;
esac

check=(.venv/bin/python -I -Werror::DeprecationWarning -Werror::PendingDeprecationWarning -Werror::FutureWarning)
for extras in "${profiles[@]}"; do
    uv venv --clear --python "$python" .venv
    uv pip install --python .venv/bin/python "${wheels[0]}${extras:+[$extras]}" "${constraints[@]}"
    uv pip check --python .venv/bin/python
    case "$extras" in
        "") consumer=lean_core ;;
        openai) consumer=test_installed_package ;;
        anthropic) consumer=anthropic_only ;;
        *) consumer="" ;;
    esac
    if [[ -n "$consumer" ]]; then
        cp "$repo_root/tests/typing/$consumer.py" .
        # Keep ty itself out of the environment under test.
        UV_PROJECT_ENVIRONMENT="$tmp_dir/checker" uv run --project "$repo_root" --frozen --only-group types \
            ty check --python "$tmp_dir/.venv/bin/python" --error-on-warning "$consumer.py"
    fi
    "${check[@]}" "$repo_root/tests/packaging/cold.py"
    "${check[@]}" contract.py core "$extras"
    if [[ $extras == *openai* || $extras == *legacy* ]]; then
        "${check[@]}" contract.py openai
    fi
    if [[ $extras == *anthropic* ]]; then
        "${check[@]}" contract.py anthropic
    fi
    if [[ $extras == *cli* || $extras == *legacy* ]]; then
        for command in "" files batch usage docs; do
            .venv/bin/instructor ${command:+"$command"} --help >/dev/null
        done
    elif .venv/bin/instructor --help >cli.log 2>&1; then
        echo 'Missing CLI dependencies should give an install hint' >&2
        exit 1
    else
        grep -F 'instructor[cli]' cli.log
    fi
done
