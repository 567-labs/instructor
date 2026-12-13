# Contributing to Instructor

Start with the [repository map](docs/repository-overview.md) and [request flow](docs/architecture.md).

## Code of Conduct

Treat people with respect, give constructive feedback and keep discussion focused on the contribution.

## Getting Started

### Environment Setup

<!-- --8<-- [start:setup] -->
Fork and clone [Instructor](https://github.com/567-labs/instructor). Install
[uv](https://docs.astral.sh/uv/getting-started/installation/) and run these
commands from the checkout. Python 3.11 matches the CI job that combines
branch coverage.

```bash
uv sync --locked --python 3.11 --extra dev --group lint
uv run --no-sync pytest -m "not llm" tests/v2/test_registry.py
uv run --no-sync ruff check instructor tests
```

Use `uv run --no-sync` to keep the selected environment. See [Testing](#testing)
for the full offline suite and [Contributing to Evals](#contributing-to-evals) for live tests.

To run the repository's pre-commit hooks locally, install the pinned tool.

```bash
uv tool install --python 3.11 --with "virtualenv>=21.14.9" "pre-commit==4.7.0"
pre-commit install
```
<!-- --8<-- [end:setup] -->

### Dependency Management

Keep provider SDKs optional. After changing dependencies, run `uv lock`
and `bash scripts/core_requirements.sh --write`. Review the lockfile and
core pip requirements together. See the [contributor tools](scripts/README.md)
for pre-commit checks.

### Working with Optional Dependencies

<!-- --8<-- [start:provider-support] -->
Follow the [gateway and native provider checklists](https://github.com/567-labs/instructor/blob/main/instructor/v2/README.md#adding-a-chat-compatible-gateway).
The [provider manifest](https://github.com/567-labs/instructor/blob/main/instructor/v2/core/provider_specs.py)
declares prefixes, SDK extras and modes.

### Fixing an existing adapter

Reproduce the failure with a synthetic reply. Keep expected hosts, credentials
and payloads independent of the manifest. Check both the string factory and
the SDK wrapper in sync and async calls. For shared behavior, add one
assertion to the handler tests. Run a focused check without an API key.

```bash
uv run --no-sync pytest -q tests/v2/test_handlers_parametrized.py -k anthropic
```

### Updating supported modes and models

Update model examples and source links by hand. Regenerate the marked
tables and exports after changing provider rules. Omit `--write` to check
for drift. Use the `sdk-tests` group for these checks.

```bash
uv run --no-sync python -m scripts.provider_reference --write
uv run --no-sync pytest tests/v2/test_provider_specs.py tests/docs/test_current_provider_guides.py
```
<!-- --8<-- [end:provider-support] -->

## How to Contribute

<!-- --8<-- [start:workflow] -->
### Reporting Bugs

Report bugs on [our issue tracker](https://github.com/567-labs/instructor/issues). Include the following.

1. A clear, descriptive title
2. A description of the failure with these details
   - The `response_model` you are using
   - Synthetic `messages` that reproduce the problem without exposing private data
   - The `model` you are using
   - Steps to reproduce the bug
   - The expected behavior and what went wrong
   - Your environment (Python version, OS, package versions)

### Feature Requests

In your feature request, describe the following.

1. The problem your feature would solve
2. How your solution would work
3. Alternatives you've considered
4. Examples of how the feature would be used

### Pull Requests

1. **Create a Pull Request** from your fork to the main repository.
2. **Fill out the PR template** with details about your changes.
3. Include a regression test and changelog entry for changes in behavior. Address review feedback.
4. **Wait for CI checks** to pass.
5. Once approved, a maintainer will merge your PR.

### Writing Documentation

Use the following checklist when updating a guide.

1. Documentation is written in Markdown format in the `docs/` directory
2. When creating new markdown files, add them to `mkdocs.yml` under the appropriate section
3. Follow the existing hierarchy and structure
4. Use a grade 10 reading level (simple, clear language)
5. Include runnable examples with complete imports, the SDK extra, model ID and any required options
6. Add links to related documentation

### Contributing to Evals

Mark live tests with `pytest.mark.llm`. They can incur charges. Follow the
[live test guide](https://github.com/567-labs/instructor/blob/main/tests/llm/README.md)
to preview cases offline, select a provider and opt in to paid Decisions calls.
In CI, store keys as GitHub secrets. A configured job fails if a required
case is missing, a request fails or a test skips unexpectedly.
<!-- --8<-- [end:workflow] -->

## Code Style Guidelines

<!-- --8<-- [start:style] -->
CI limits both McCabe and cognitive complexity to 6 per function in `instructor/`
and `tests/`. Ruff counts decision paths. Complexipy gives extra weight to nested
control flow. Prefer a shared rule, an early return or a parameterized test to
another special case.
Use Ruff for formatting and ty to check the return type inferred from `response_model`.

### Conventional Comments

Use [Conventional Comments](https://conventionalcomments.org/) to distinguish
blocking issues from suggestions.

### Conventional Commits

Use [Conventional Commits](https://www.conventionalcommits.org/) for commits
and PR titles. Mark breaking changes with `!` and explain how to migrate.
<!-- --8<-- [end:style] -->

## Testing

<!-- --8<-- [start:checks] -->
For the full offline checks on Python 3.11, use the same three disjoint
groups as CI. These commands run from the repository root on a POSIX shell.

```bash
uv sync --locked --python 3.11 --group sdk-tests --group lint
uv run --no-sync ruff check .
uvx --no-build complexipy@9.0.0 --isolated --no-ignore --failed --max-complexity-allowed 6 --cache-dir .cache/complexipy instructor tests
uv run --no-sync ruff format --check .
scripts/check_types.sh
for group in focused core v2; do
    COVERAGE_FILE=".coverage.$group" uv run --no-sync python -m scripts.run_unit_tests "$group" || exit 1
done
uv run --no-sync coverage combine .coverage.focused .coverage.core .coverage.v2
uv run --no-sync python -m scripts.ci_test_plan --verify-coverage .coverage
uv run --no-sync coverage report --show-missing --skip-covered --fail-under=100
uv sync --locked --extra dev --extra docs --extra google-genai --extra sqlmodel --extra writer
uv run --no-sync pytest -Werror::DeprecationWarning -Werror::PendingDeprecationWarning -Werror::FutureWarning tests/docs
uv run --no-sync mkdocs build --strict
```

The [focused tests](https://github.com/567-labs/instructor/blob/main/tests/v2/README.md)
must cover at least 90% of statements on each tested Python version. The combined
Python 3.11 run must cover every measured statement and branch.

To embed a runnable script, put `--8<-- "examples/path/sample.py"` inside
a Python fence and format the script with Ruff. See the
[provider guide template](https://github.com/567-labs/instructor/blob/main/docs/templates/provider_template.md).
To format a page's inline code offline, run
`uv run --no-sync pytest tests/docs/test_examples.py -k getting-started --update-examples`.
Live execution of selected concepts examples requires `--run-doc-examples`.
<!-- --8<-- [end:checks] -->

## Branch and Release Process

- `main` branch is the development branch
- Releases are tagged with version numbers
- We follow [Semantic Versioning](https://semver.org/)

### Deprecation warnings

Check legacy modes with `tests.v2._modes.mode_warning` and deprecated helpers
with `pytest.warns(DeprecationWarning, match=...)`. Document the replacement
in the [migration guide](docs/integrations/deprecations.md).

### Installed-package compatibility

Run `PACKAGE_PYTHON=3.11 tests/packaging/check_package.sh` with uv installed.
This builds an sdist, builds its wheel, and installs the wheel in a temporary
environment outside the checkout. It checks dependency consistency, the typing
marker, public imports and selected extras without making provider requests.

| Setting | Coverage |
| --- | --- |
| `PACKAGE_EXTRAS=profiles` | Core, OpenAI, Anthropic, both SDKs, Vertex AI, CLI and legacy in separate installs |
| `PACKAGE_EXTRAS=typing` | Type checks for core, OpenAI and OpenRouter, Anthropic, and Google in isolated installs |
| `PACKAGE_EXTRAS=legacy,google-genai` | The default legacy profile plus Google Gen AI |
| `PACKAGE_SDK=minimum` | Minimum compatible dependencies, including isolated SDK installs |

See the [workflow](.github/workflows/package-compatibility.yml) for Python versions and profiles.

### GitHub release and PyPI publication are separate

`scheduled-release.yml` creates a GitHub release only when explicitly dispatched
with `publish=true`, using `github.token`. [GitHub suppresses downstream workflow
runs for release events created with that token](https://docs.github.com/en/actions/concepts/security/github_token).
Therefore it does **not** trigger `python-publish.yml`, which listens only for
`release: published`. A successful GitHub release job is not evidence of a PyPI
upload. Check both workflow runs and registry state.

The handoff needs a separately reviewed change that preserves publication approval,
tested artifact identity, and duplicate-publication protection. Do not create test
tags/releases or broaden permissions to exercise it. Until then, an approved manual
release process must explicitly account for event authentication and the tested
attached artifacts.

## Using Cursor for PR Creation

Follow the rules in `.cursor/rules/`, review the generated changes and
run the same checks. If Cursor wrote your pull request, include
`This PR was written by [Cursor](https://cursor.com)` in the description.

## License

By contributing to Instructor, you agree to license your contributions
under the project's [MIT License](LICENSE).
