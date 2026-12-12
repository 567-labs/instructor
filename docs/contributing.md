---
title: Contributing to Instructor
description: Set up a local checkout, test changes offline and contribute a provider or documentation update.
---

# Contributing to Instructor

Use the [repository map](repository-overview.md) to locate the implementation
and the [architecture guide](architecture.md) to follow a request.

## Setting Up Your Development Environment

--8<-- "CONTRIBUTING.md:setup"

## Adding Support for New LLM Providers

--8<-- "CONTRIBUTING.md:provider-support"

## Development Workflow

--8<-- "CONTRIBUTING.md:workflow"

## Code Style Guidelines

--8<-- "CONTRIBUTING.md:style"

## Testing

--8<-- "CONTRIBUTING.md:checks"

## Documentation Contributions

Check [installation](installation.md) and the
[model guide](integrations/model-selection.md) when updating an example.
Preview locally with `uv run --no-sync mkdocs serve` after installing
the docs extra. The [repository contributor guide](https://github.com/567-labs/instructor/blob/main/CONTRIBUTING.md)
also covers packaging and releases.

## Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

<a href="https://github.com/567-labs/instructor/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=567-labs/instructor" />
</a>
