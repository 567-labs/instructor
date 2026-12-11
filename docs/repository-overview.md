---
title: Instructor repository map
description: Find the implementation, provider tests, typing checks and documentation for a change.
---

# Repository overview

## Directory summary

| Path | Contents |
| --- | --- |
| `instructor/` | Public exports, type hints, optional dependencies and older import paths |
| `instructor/v2/` | Shared runtime, validation, streaming types and provider adapters |
| `instructor/cli/`, `instructor/batch/` | Command-line tools and provider batch jobs |
| `instructor/decisions/` | Typed decision clients and question validation |
| `docs/`, `examples/` | Published guides and runnable examples |
| `tests/` | Offline contracts, property tests, isolated installs and live tests marked `llm` |
| `benchmarks/`, `scripts/` | Local measurements, invariant checks and CI tools |

See the [architecture guide](architecture.md) for request flow and
[contributing](contributing.md) for commands.
