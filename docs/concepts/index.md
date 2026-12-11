---
title: Instructor concepts
description: Choose a provider, define the answer you want, and limit how many requests an extraction can make.
---

# Instructor concepts

Start with [`from_provider()`](from_provider.md) and a
[response model](models.md). The provider prefix selects a client and
default mode. Your Python type defines the shape of the requested answer
and the checks applied before it is returned.

## Core concepts

- [Choose a provider](from_provider.md), compare [output modes](../modes-comparison.md) or [wrap an existing SDK client](patching.md).
- [Write a prompt](prompting.md), [render it with context](templating.md) or [include media](multimodal.md).
- [Upgrade to Instructor 2.0](migration.md) and [migrate deprecated modes](mode-migration.md).

## Data handling and structures

| What you need | Guide |
| --- | --- |
| A typed record or a scalar | [Models](models.md), [return types](types.md), [TypedDicts](typeddicts.md), [TypeAdapter](typeadapter.md) |
| Constraints or alternate names | [Fields](fields.md), [aliases](alias.md) |
| Several possible shapes or missing data | [Unions](unions.md), [enums](enums.md), [nullable values](maybe.md) |
| Multiple records or named tool calls | [Lists](lists.md), [parallel tools](parallel.md) |
| A label, score or probability | [Typed decisions](decisions.md) |
| A quote you can verify against a source | [Citations](citation.md) |

## Streaming features

Choose [partial snapshots](partial.md) for a preview of one object, or
[iterable streaming](iterable.md) to receive complete records one at a time.

## Error handling and validation

- Define [validation rules](validation.md) and [feedback for retries](reask_validation.md).
- Check which [errors](error_handling.md) can end a request or stream.
- Inspect [hooks](hooks.md), [logs](logging.md) or the [raw completion](raw_response.md).
- Understand how [request dictionaries](dictionary_operations.md) are reused during retries.

## Performance optimization

- Limit [SDK and validation retries](retrying.md) and track [token usage](usage.md).
- [Reuse an answer](caching.md) or [reuse a prompt prefix](prompt_caching.md).
- Submit [batches](batch.md) for independent jobs.
- Count additional requests made by [LLM validators](semantic_validation.md).

## What to read next

See the [request flow](../architecture.md), [design principles](philosophy.md),
[provider guides](../integrations/index.md), [FastAPI integration](fastapi.md)
or [cookbook](../examples/index.md).
