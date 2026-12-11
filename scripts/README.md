# Contributor tools

Follow [Contributing](../CONTRIBUTING.md) to set up the development environment
and run the offline suite.

## Checks that leave files unchanged

```sh
bash scripts/core_requirements.sh
bash scripts/check_types.sh
uv run --no-sync python -m scripts.provider_reference
uv run --no-sync pytest tests/docs
python scripts/check_blog_excerpts.py
python -m scripts.check_docs links --strict
python -m scripts.check_docs headings --strict
uv run --extra docs python -m scripts.check_docs metadata --strict
python scripts/make_clean.py --dry-run
```

The [pre-commit hooks](../.pre-commit-config.yaml) check Ruff formatting and
lint, the public type contract, package sources and locked pip requirements.
Use `bash scripts/core_requirements.sh --write` after updating core dependencies.
To regenerate provider references, run
`uv run --no-sync python -m scripts.provider_reference --write`.

The Markdown cleaner changes whitespace and punctuation if you omit
`--dry-run`. The link check scans local paths. Build the site with
`uv run --locked --extra docs mkdocs build --strict` to check rendered guides.

Source checks ignore fenced examples and report the original line numbers.
Use `--file` for one page. Metadata validation uses PyYAML from the docs
extra and can also report `--check-duplicates` or suggested `--lengths`.
The older script names still invoke the same checks. For links,
`--find-orphans` lists pages without incoming Markdown links. Pages
reachable from the site navigation can appear in that advisory list.

## Local page index

MkDocs builds the public sitemap and the LLM index. To build a separate
YAML index for local analysis, run

```sh
uv run --extra cli --with pyyaml python -m scripts.make_sitemap
```

This reads descriptions, tags and categories from Markdown front matter.
It includes links to known pages and writes the untracked `sitemap.yaml`.
No credentials or inference are needed. Use `--root-dir` to limit the source
and `--output-file` to choose another YAML file.

To generate metadata from page content, set `OPENAI_API_KEY` and explicitly
opt in. This sends uncached pages to OpenAI and can incur charges.

```sh
uv run --extra cli --extra openai --with pyyaml python -m scripts.make_sitemap \
  --analyze --root-dir docs/integrations --output-file /tmp/integrations.yaml --max-concurrency 2
```

Only matching pages and model IDs reuse prior analysis. Generated references
are kept separately from Markdown links. The script replaces the output
after all pages succeed. Save local and enriched indexes under separate names
if you want to keep both.
