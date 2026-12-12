---
title: Python API
description: Look up Python client methods for structured outputs, streaming, validation, and batch processing, plus factories for connecting an LLM provider.
---

# Instructor Python API reference {#api-reference}

Choose the [install extras](installation.md) for the providers you use.
Create a client with `instructor.from_provider("provider/model")` or pass
your SDK client to a factory such as `instructor.from_openai(sdk)` or
`instructor.from_anthropic(sdk)`. Leave `mode` unset for the
[provider and model defaults](integrations/model-selection.md). See the
[mode migration guide](concepts/mode-migration.md) for older names.

## Core Clients

On a structured-output client, `client`, `client.chat.completions` and
`client.messages` expose the same methods. Pass `messages` and
`response_model` as keywords. Use `async_client=True` with `from_provider()`
or wrap an async SDK client to get `AsyncInstructor`. For Google Gen AI,
use `instructor.from_genai(sdk, use_async=True)`.

| Method | What you get | Async call |
| --- | --- | --- |
| `create` | A validated value of the requested type | `await` |
| `create_with_completion` | A pair containing the value and the [raw response](concepts/raw_response.md) | `await` |
| `create_iterable` | A stream of [complete records](concepts/iterable.md) of the requested element type | `async for` |
| `create_partial` | [Snapshots](concepts/partial.md) of one record as fields arrive | `async for` |

The [OpenAI Responses client](integrations/openai-responses.md) accepts
`input` or `messages`. On the async Responses client, first
`await client.responses.create_iterable(...)`, then use `async for` on the
result. The other three methods follow the table above.

For [nullable results](concepts/maybe.md), pass `response_model=User | None`.
Passing `response_model=None` skips structured validation and returns the
SDK response. Set `max_retries` on the individual call to limit
[validation retries](concepts/retrying.md). A [token budget](concepts/retrying.md#limit-validation-retry-cost)
can stop further retries based on reported usage. Pass `context` for
[validators](concepts/validation.md) or [templates](concepts/templating.md)
and `hooks` to [observe a call](concepts/hooks.md). For `Mode.DECISIONS`, see
[decision clients and question types](concepts/decisions.md).

::: instructor.core.client.Instructor
    options:
      members: [create, create_with_completion, create_iterable, create_partial, "on", "off", clear]

::: instructor.core.client.AsyncInstructor
    options:
      members: [create, create_with_completion, create_iterable, create_partial]

::: instructor.core.client.Response
    options:
      members: [create, create_with_completion, create_iterable, create_partial]

::: instructor.core.client.AsyncResponse
    options:
      members: [create, create_with_completion, create_iterable, create_partial]

## Client Creation

`from_provider` selects a [registered prefix](concepts/from_provider.md#supported-providers)
before the first slash. For `openrouter/google/gemini-3.8-flash`, the provider
is OpenRouter and the default model ID is `google/gemini-3.8-flash`.

When wrapping an SDK client, pass the model ID as the service expects it.
See the [OpenAI](integrations/openai.md), [Anthropic](integrations/anthropic.md),
[Google Gen AI](integrations/genai.md) and [OpenRouter](integrations/openrouter.md)
examples for SDK setup.

::: instructor.auto_client.from_provider

::: instructor.v2.providers.openai.client.from_openai

::: instructor.v2.providers.anthropic.client.from_anthropic

::: instructor.v2.providers.genai.client.from_genai

::: instructor.v2.providers.litellm.client.from_litellm

## DSL Components

Domain-specific language components for advanced patterns and data handling.

::: instructor.dsl.iterable
    options:
      members: [IterableModel, IterableBase]

::: instructor.dsl.partial
    options:
      members: [Partial]

::: instructor.dsl.parallel
    options:
      members: [ParallelModel, ParallelBase]

::: instructor.dsl.maybe

::: instructor.dsl.citation

## Function Calls & Schema

Classes and functions for defining and working with function call schemas.

::: instructor.function_calls
    options:
      members: [ResponseSchema, response_schema]

::: instructor.v2.core.function_calls.OpenAISchema

::: instructor.v2.core.function_calls.openai_schema

::: instructor.v2.core.schema.generate_openai_schema

::: instructor.v2.core.schema.generate_anthropic_schema

::: instructor.v2.core.schema.generate_gemini_schema

## Validation

Validation utilities for LLM outputs and async validation support.

::: instructor.validation

::: instructor.v2.validation.llm_validator

::: instructor.v2.validation.openai_moderation

## Batch Processing

Batch processing utilities for handling multiple requests efficiently.

::: instructor.batch

::: instructor.batch.BatchProcessor

::: instructor.batch.BatchRequest

::: instructor.batch.BatchJob

## Multimodal

Use [images, audio and PDFs](concepts/multimodal.md) in supported requests.

::: instructor.processing.multimodal
    options:
      members: [ImageWithCacheControl, PDFWithCacheControl, PDFWithGenaiFile, autodetect_media, convert_contents]

::: instructor.v2.core.multimodal.Image

::: instructor.v2.core.multimodal.Audio

::: instructor.v2.core.multimodal.PDF

## Mode & Provider

Enumerations for modes and providers.

::: instructor.mode.Mode

::: instructor.utils.providers.Provider

## Exceptions

Exception classes for error handling.

::: instructor.core.exceptions

## Hooks

Event hooks system for monitoring and intercepting LLM interactions.

::: instructor.core.hooks
    options:
      members: false

::: instructor.core.hooks.Hooks

::: instructor.core.hooks.HookName

## Patch Functions

Decorators for patching LLM client methods.

::: instructor.core.patch
    options:
      members: [patch]

::: instructor.core.patch.apatch
