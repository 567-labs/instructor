# Repository guidance

Follow the shared [project instructions](AGENT.md) for code style, pull
requests, changelog entries and releases. Use the
[contributor guide](CONTRIBUTING.md) for setup, uv commands, offline
checks and packaging.

- See the [architecture](docs/architecture.md) and
  [provider checklist](instructor/v2/README.md#adding-a-new-provider)
  before changing an adapter.
- Keep examples runnable with complete imports and the documented
  [dependency extras](docs/installation.md).
- Follow the [documentation guidelines](docs/AGENT.md) for new pages.
  Keep [model defaults](docs/integrations/model-selection.md) and
  [type suggestions](instructor/models.py) consistent.
- Add regression tests for behavior changes. Keep live provider tests
  separate from offline checks and identify any skipped coverage.
- Use focused pull requests. Stack dependent changes when appropriate.
