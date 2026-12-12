# Repository guidance

## Commands

Use the [contributor setup](CONTRIBUTING.md#environment-setup) and
[offline CI checks](CONTRIBUTING.md#testing). Run a single test with
`uv run --no-sync pytest -m "not llm" path/to/test.py::test_name`.
Run `scripts/check_types.sh` for the supported Python range.

## Architecture

See the [request flow](docs/architecture.md), [runtime ownership
map](instructor/v2/README.md) and [test map](tests/v2/README.md).
Keep SDK imports lazy, options local to each request and provider payloads
inside the adapter. Preserve nested GenAI configuration across calls.
The relevant regression tests live in `tests/v2/test_genai_config_reuse.py`.

## Code style

- Use strict annotations and preserve the type inferred from `response_model`.
- Use Ruff for imports, formatting and the SDK complexity limit.
- Prefer `instructor.from_provider("provider/model")` for new examples.
  Show SDK factories when an example wraps a caller-owned client.
- Test deterministic contracts offline. Tests marked `llm` must exercise
  real provider calls and report skipped cases separately.

## Pull Request (PR) Formatting

Use **Conventional Commits** formatting for PR titles. Treat the PR title as the message we would use for a squash merge commit.

### PR Title Format

Use:

`<type>(<scope>): <short summary>`

Rules:
- Keep it under ~70 characters when you can.
- Use the imperative mood (for example, “add”, “fix”, “update”).
- Do not end with a period.
- If it includes a breaking change, add `!` after the type or scope (for example, `feat(api)!:`).

Good examples:
- `fix(openai): handle empty tool_calls in streaming`
- `feat(retry): add backoff for JSON parse failures`
- `docs(agents): add conventional commit PR title guidelines`
- `test(schema): cover nested union edge cases`
- `ci(ruff): enforce formatting in pre-commit`

Common types:
- `feat`: new feature
- `fix`: bug fix
- `docs`: documentation-only changes
- `refactor`: code change that is not a fix or feature
- `perf`: performance improvement
- `test`: add or update tests
- `build`: build system or dependency changes
- `ci`: CI pipeline changes
- `chore`: maintenance work

Suggested scopes (pick the closest match):
- Providers: `openai`, `anthropic`, `gemini`, `vertexai`, `bedrock`, `mistral`, `groq`, `writer`
- Core: `core`, `patch`, `process_response`, `function_calls`, `retry`, `dsl`
- Repo: `docs`, `examples`, `tests`, `ci`, `build`

### PR Description Guidelines

Keep PR descriptions short and easy to review:
- **What**: What changed, in 1–3 sentences.
- **Why**: Why this change is needed (link issues when possible).
- **Changes**: 3–7 bullet points with the main edits.
- **Testing**: What you ran (or why you did not run anything).

If the PR was authored by Cursor, include:
- `This PR was written by [Cursor](https://cursor.com)`

### Changelog Requirement

**Every PR that changes behavior must update `CHANGELOG.md`.**

Add an entry under the `## [Unreleased]` section (or the current in-progress version):

```
- **Area**: Short description of the change ([#PR_NUMBER](url))
```

Group entries under: `Security`, `Fixed`, `Added`, `Changed`, `Deprecated`, `Removed`, `Tests / CI`.

Do not add changelog entries for docs-only or example-only changes unless they fix something user-visible.

## Release Process

Check the [release and publication safeguards](CONTRIBUTING.md#github-release-and-pypi-publication-are-separate).
A workflow-created release can suppress the downstream publication event.

Steps to publish a new version (e.g. `v1.15.0`):

1. **Ensure CI is green** on the staging PR before merging.

2. **Merge staging → main** via the GitHub PR.

3. **Bump version** in `pyproject.toml` (field `version = "X.Y.Z"`), then update the lockfile:
   ```
   uv lock
   ```

4. **Commit and tag** (tags use lowercase `v` prefix):
   ```
   git add pyproject.toml uv.lock
   git commit -m "chore(release): vX.Y.Z"
   git tag vX.Y.Z
   git push origin main --tags
   ```

5. **Create a GitHub Release** for the tag — this triggers `.github/workflows/python-publish.yml`, which builds and publishes to PyPI automatically using the `PYPI_TOKEN` secret.

Version bump rules (based on commits since last tag):
- `feat!:` / `fix!:` / `BREAKING` → major
- `feat:` → minor
- `fix:` / `chore:` / everything else → patch
