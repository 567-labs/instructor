# Contributing to Instructor

Start with the [architecture guide](docs/architecture.md) and
[repository map](docs/repository-overview.md). The same setup and testing
instructions appear in the published contributor guide.

## Code of conduct

Treat people with respect, give constructive feedback and keep discussion
focused on the contribution.

## Getting started

### Environment setup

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

The development extra includes the legacy dependencies, the Anthropic SDK,
pytest, Hypothesis and ty. The lint group supplies Ruff. Use
`uv sync --locked --group sdk-tests --group lint` for the full provider and
typing checks. For an isolated provider environment, use
`uv sync --locked --group live-tests --extra anthropic` or select another SDK.
This command only installs dependencies. Running the live tests requires
credentials and can incur charges. `uv run --no-sync` keeps the selected
environment intact.

To run the repository's pre-commit hooks locally, install the pinned tool.

```bash
uv tool install --python 3.11 --with "virtualenv>=21.14.9" "pre-commit==4.7.0"
pre-commit install
```
<!-- --8<-- [end:setup] -->

### Dependency management

Keep the default install SDK-free. After changing dependencies, run
`uv lock` and `bash scripts/core_requirements.sh --write`. This exports
only the locked core dependencies for pip users. Review both files before
staging them. Pre-commit and CI compare the export without modifying it.
Pre-commit checks the public types in an isolated core install. CI checks
the SDK, tests, scripts, benchmarks and examples. Changes confined to
examples run offline checks without starting live provider tests.
`ty` reports statically marked deprecations as errors. Optional integrations listed
in `ty.toml` get additional type checks when those packages are installed.

### Working with optional dependencies

<!-- --8<-- [start:provider-support] -->
Follow the [provider checklist](https://github.com/567-labs/instructor/blob/main/instructor/v2/README.md#adding-a-new-provider).
Use a native SDK extra or an existing OpenAI-compatible gateway. The
[provider manifest](https://github.com/567-labs/instructor/blob/main/instructor/v2/core/provider_specs.py)
declares aliases and modes. The builder supplies defaults to `from_provider()`.

### Fixing an existing adapter

Start with a synthetic reply that reproduces the failure. Run one provider,
then remove the filter to check all adapters. No keys are required.

```bash
uv run --no-sync pytest -q tests/v2/test_handlers_parametrized.py -k anthropic
uv run --no-sync pytest -q tests/v2/test_handlers_parametrized.py tests/v2/test_token_limit_contract.py
```

The same assertions exercise each registered provider and mode. They check
caller options, valid replies, retries and truncation. For a new response
shape, extend the synthetic response builder. For a new failure, add the
assertion once if it applies across providers. Capture one counterexample
with `@example` when a property test can also vary the input.

### Updating supported modes and models

After changing a prefix, SDK extra, gateway, mode or model routing rule, refresh
the generated Python exports and documentation. Run the command without
`--write` to check for drift. It needs no provider SDK.
Use the `sdk-tests` group to test the generated examples.

```bash
uv run --no-sync python -m scripts.provider_reference --write
uv run --no-sync pytest tests/v2/test_provider_specs.py tests/docs/test_current_provider_guides.py
```

The [matching guide](https://python.useinstructor.com/concepts/from_provider/)
and quick-start tables use the same declarations as the SDK. Keep expected
hosts, credential names and wire payloads in the tests independent of
those declarations. Check the string factory and caller-owned SDK in
both sync and async mode.

Cover errors and retries offline with synthetic replies. When several
providers use the same handlers, check every binding and run the detailed
contract once per distinct implementation. Keep separate wire tests for
differences such as system instructions, authentication and tool replies.

For live coverage, put a shared case in `tests/llm/test_core_providers/`.
Use `provider_config` for the model and mode, or `core_client` for the
configured client. Declare model-specific capabilities in
`tests/llm/shared_config.py`. The registry can tell you which modes have
handlers. A particular hosted model can still support fewer modes.
<!-- --8<-- [end:provider-support] -->

## How to contribute

<!-- --8<-- [start:workflow] -->
### Reporting bugs

Use the [issue tracker](https://github.com/567-labs/instructor/issues).
Include the model ID, response type, Python and SDK versions, steps to
reproduce and expected result. Replace private data with a synthetic example.

### Feature requests

Explain the problem, show a proposed call and describe the alternatives
you considered.

### Pull requests

Work on a branch, fill out the pull request template, update the changelog
for user-visible changes and include a regression test. Address feedback
and wait for CI and maintainer approval.

### Writing documentation

Use plain language and runnable examples with complete imports. Add new
pages to `mkdocs.yml`. Document the extra, model ID and any explicit option
the example requires. Check the actual request body with a local transport.

Material for MkDocs announces end of support on May 5, 2027. Before
changing the site generator, check redirects, blog URLs, rendered API
references, embedded examples and the `llms.txt` index. See the
[theme migration guide](https://zensical.org/docs/compatibility/mkdocs/migration/).

### Contributing to evals

Mark every test that makes a provider request with `pytest.mark.llm`.
To preview the exact cases for a provider without sending a request, run

```bash
uv run --no-sync pytest --collect-only tests/llm/test_core_providers -m "llm(provider='google')"
```

`tests/live.py` assigns a provider marker and checks configuration before
fixtures create clients. `scripts/ci_test_plan.py` and
`.github/workflows/test.yml` select affected jobs. The shared core tests
run in separate Google, OpenRouter, OpenAI and Anthropic jobs, each with
its own SDK extra and API key. Check the job summary for cases that ran.
Missing configuration causes a skip. A configured provider’s rejected
credentials, insufficient credit or request errors are failures.

The [shared extraction test](https://github.com/567-labs/instructor/blob/main/tests/llm/test_core_providers/test_basic_extraction.py)
exercises the public factory with sync and async clients. Each fully
configured primary core job requires both cases and the documented-model
check to pass. Declare unsupported capabilities during collection.
If an eligible case skips at runtime, the live CI job fails. CI does
not rerun failed tests. SDK and Instructor retries can still add calls.

| CI coverage | Required configuration |
| --- | --- |
| OpenAI or Anthropic | `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, respectively |
| Google | `GOOGLE_API_KEY` for the documented model. Add `GOOGLE_GENAI_MODEL` for broad coverage. |
| OpenRouter | `OPENROUTER_API_KEY` for the documented model. Add `OPENROUTER_MODEL` for broad coverage. Keep the upstream vendor in the ID. |
| Decisions | Set the repository variable `INSTRUCTOR_RUN_DECISIONS_LIVE=true` and the API key for each enabled route. |

Store API keys as GitHub secrets. For `GOOGLE_GENAI_MODEL` and `OPENROUTER_MODEL`,
CI uses the repository variable first and falls back to the secret of the same name.
The [weekly run](https://github.com/567-labs/instructor/actions/workflows/evals.yml)
keeps the OpenAI key out of offline tests and runs live OpenAI cases only when that key is present.

Paid Decisions tests require `--run-decisions-live` locally. CI checks both
sync and async calls for each enabled route. The routes use
`OPENAI_API_KEY`, `OPENROUTER_API_KEY` and `TYPESAFE_API_KEY`. Optional
`OPENAI_DECISIONS_MODEL`, `OPENROUTER_DECISIONS_MODEL` and
`TYPESAFE_DECISIONS_MODEL` overrides are separate from extraction models.
Ordinary unit tests block outbound requests and need none of these keys.
<!-- --8<-- [end:workflow] -->

## Code style guidelines

<!-- --8<-- [start:style] -->
Use Ruff for formatting and linting, and ty for type checks. Support the
declared Python range. Preserve the relationship between a response
annotation and its return type. Prefer a short public docstring and comments
that explain decisions, ownership or constraints.

### Conventional comments

Use [Conventional Comments](https://conventionalcomments.org/) to distinguish
blocking issues from suggestions. Explain the effect and how to verify a fix.

### Conventional commits

Use [Conventional Commits](https://www.conventionalcommits.org/) for commits
and pull request titles. Describe the change in the imperative. Mark breaking
changes with `!` and explain migration steps in the description.
<!-- --8<-- [end:style] -->

## Testing

<!-- --8<-- [start:checks] -->
For the full offline checks on Python 3.11, use the same three disjoint
groups as CI. These commands run from the repository root on a POSIX shell.

```bash
uv sync --locked --python 3.11 --group sdk-tests --group lint
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
scripts/check_types.sh
for group in focused core v2; do
    COVERAGE_FILE=".coverage.$group" uv run --no-sync python -m scripts.run_unit_tests "$group" || exit 1
done
uv run --no-sync coverage combine .coverage.focused .coverage.core .coverage.v2
uv run --no-sync coverage report
uv sync --locked --extra dev --extra docs --extra google-genai --extra sqlmodel --extra writer
uv run --no-sync pytest tests/docs
uv run --no-sync mkdocs build --strict
```

`scripts/check_types.sh` runs `uv run --no-sync ty check --error-on-warning`
for the installed Python version and for Python 3.10, 3.14 and 3.15 on all platforms.
The [runtime test map](https://github.com/567-labs/instructor/blob/main/tests/v2/README.md)
lists focused checks for individual changes.

The offline checks inspect Python in guides, example READMEs and both code
and Markdown cells of tutorial notebooks.
To share a runnable example, put `--8<-- "examples/path/sample.py"` by
itself inside a Python code fence in the guide. MkDocs and the offline
tests both read that file. Format the file with Ruff. See the
[example index](https://github.com/567-labs/instructor/blob/main/examples/README.md)
and [provider guide template](https://github.com/567-labs/instructor/blob/main/docs/templates/provider_template.md).
To format one page, run
`uv run --no-sync pytest tests/docs/test_examples.py -k getting-started --update-examples`.
This does not call providers. Live execution of selected concepts examples
requires the separate `--run-doc-examples` flag and provider credentials.
<!-- --8<-- [end:checks] -->

## Branch and release process

Development targets `main`. Releases use version tags and
[Semantic Versioning](https://semver.org/).

### Deprecation warnings

All three offline groups fail on unexpected deprecations. Exercise the
current mode in regression tests. For a compatibility test, use
`tests.v2._modes.mode_warning` to check the replacement on first use, or
`pytest.warns(DeprecationWarning, match=...)` for a deprecated helper.
Update the [migration guide](docs/integrations/deprecations.md) when a
warning changes what a user should do.

### Installed-package compatibility

`tests/packaging/check_package.sh` builds an sdist and wheel, then installs
the wheel in a fresh temporary environment. It checks dependency consistency,
cold imports and the public typing marker. Additional checks depend on the
selected extra. These checks do not make provider requests.

| Setting | What it installs |
| --- | --- |
| `PACKAGE_EXTRAS=profiles` | Seven isolated installs of core, OpenAI, Anthropic, both SDKs, Vertex AI, CLI and legacy |
| `PACKAGE_EXTRAS=typing` | Core, OpenAI and Anthropic, each with a downstream ty check |
| `PACKAGE_EXTRAS=legacy,google-genai` | Previous baseline plus Google GenAI |
| `PACKAGE_SDK=minimum` | Oldest compatible OpenAI, Pydantic, HTTPX, Typer and Click together, plus isolated Anthropic, Cohere, Groq, Cerebras, Fireworks, Writer and xAI installs |

The default profile is `legacy`. Set `PACKAGE_PYTHON` to a version or
interpreter path. CI runs all seven profiles on Python 3.11, the minimum
versions on 3.10, fresh legacy resolutions on 3.10 and 3.14, and the three
typing profiles on 3.15. Wheel tests fail on unexpected deprecations. See the
[workflow](.github/workflows/package-compatibility.yml) for the exact matrix.
A fresh resolution depends on the configured index and Python version.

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

## Using Cursor for PR creation

Follow the rules in `.cursor/rules/`, review the generated changes and
run the same checks. If Cursor wrote your pull request, include
`This PR was written by [Cursor](https://cursor.com)` in the description.

## License

By contributing to Instructor, you agree to license your contributions
under the project's [MIT License](LICENSE).
