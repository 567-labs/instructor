---
title: Inspect OpenAI usage
description: Report organization request and token counts or read historical project usage with the Instructor CLI.
---

# Using the OpenAI API Usage CLI

Install `instructor[cli]`. The same command supports two credential scopes.

| Credentials in the process | Report |
| --- | --- |
| `OPENAI_ADMIN_KEY` only | Organization completions usage, grouped by model and UTC day |
| `OPENAI_API_KEY`, with or without an admin key | Legacy project usage and historical price estimates |

For organization usage, run the command in an environment with only the
admin key. Supply it through your secret manager. The CLI requests
`/v1/organization/usage/completions`, follows page cursors and displays
reported requests, input tokens and output tokens. It never uses an admin
key to retry a denied project request.

The project endpoint may be unavailable. Its static prices can misstate
costs for newer models, cache writes, tools, batches and service tiers.
Use OpenAI billing records for financial reporting. An empty report does
not establish zero usage.

## Monitoring API Usage

### View Usage Options

```bash
instructor usage list --help
```

### List Usage for Specific Number of Days

The range includes today.

```bash
instructor usage list --n 7
```

### List Usage for Today

```bash
instructor usage list
```

For usage reported by a single Instructor call, see
[token accounting and retry budgets](../concepts/usage.md).
