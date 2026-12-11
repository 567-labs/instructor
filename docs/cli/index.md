---
title: Instructor CLI tools
description: Install the optional CLI, manage batch jobs and files, inspect usage, and search the documentation.
---

# Instructor CLI tools

## Getting Started

### Installation

Use the `cli` extra and add the SDK for any provider you call.

```bash
uv add "instructor[cli,openai]"
```

For Claude use `instructor[cli,anthropic]`. Local documentation search
and the OpenAI usage command only need `instructor[cli]`.

### API Setup

Set the credential for the provider you use. See the
[provider setup guide](../learning/getting_started/installation.md) and
the separate instructions for [organization usage](usage.md).

## Available Commands

| Command | Purpose |
| --- | --- |
| `instructor batch` | [Prepare batch requests and download results](batch.md) |
| `instructor usage` | [Inspect OpenAI usage](usage.md) |
| `instructor files` | [Manage uploaded OpenAI files](files.md) |
| `instructor docs` | [Search the documentation](#documentation-command) |

Use `instructor --help` to list commands.

## Usage Command

```bash
instructor usage list --n 7
```

## Documentation Command

Open the documentation in your default browser. An optional argument
searches the site.

```bash
instructor docs
instructor docs "validation context"
```

## Support & Contribution

[Report a bug](https://github.com/567-labs/instructor/issues) or
[ask the community](https://discord.gg/bD9YE9JArw).
