---
title: Deprecated APIs and supported replacements
description: Migrate retired Instructor APIs, check provider defaults and resolve SDK warnings.
---

# Deprecated APIs and supported replacements

Start with the [2.0 upgrade guide](../concepts/migration.md) for installation.
Run your application's offline tests with `pytest -W default::DeprecationWarning`.
Deprecated modes warn once per process and are scheduled for removal in 3.0.
`ty check --error deprecated` also finds untested uses of `apatch` and `PartialLiteralMixin`.

## Instructor compatibility helpers

| Existing code | What to change |
| --- | --- |
| Provider-specific modes and `ResponseSchema.parse_*` | Follow the [mode migration guide](../concepts/mode-migration.md). |
| `apatch` | Use `patch` with the async client. |
| `validation_context` | Pass `context` to `create`. Supplying both with non-null values raises `ValidationContextError` on structured calls. |
| `PartialLiteralMixin` | Remove the mixin. Partial fields already support incomplete literal and enum values. |
| `instructor.hooks` and `instructor.exceptions` | Import hooks from `instructor.core.hooks` and exceptions from `instructor.core`. |
| Batch CLI `--use-anthropic` | Pass `--provider anthropic` or a provider-prefixed model ID. |
| `instructor hub` | The command was removed. Browse the [examples](../examples/index.md). |
| `instructor jobs`, `instructor.cli.jobs`, `instructor.distil`, `Instructions` and `FinetuneFormat` | Fine-tuning jobs, dataset capture and `distil(mode="dispatch")` were removed. For inference, pass the fine-tuned model ID as `model=` to `create()`. |
| Project-key usage reporting and price estimates | Use an admin key for [organization usage and costs](../cli/usage.md). |

[`Maybe(T)`](../concepts/maybe.md) still includes an error and message. Use `T | None` for a nullable value alone.

## Matching a tool reply to the request

To extract one record in tool mode, Chat Completions and Messages need
one matching call. Missing or ambiguous matches can trigger a retry. Refusals,
content filters and token limits stop extraction even when the JSON validates.

Check tool names in custom gateways and saved replies. Chat and Messages
use the JSON schema title. Google and Bedrock use the class name. Native
xAI uses the class name for a single tool and the title for parallel tools.
Responses reads the first matching call with arguments in tool mode.
If a request hook renames the result tool, the submitted name takes precedence.
A single unnamed call still works in older Chat recordings with no competing
tools. When a request declares several tools, the result must identify its
function. A stream can omit the name on later fragments of that same call.

On Chat Completions, Mistral and Writer, each replayed call gets a result.
Retries omit undeclared calls and text-only retries omit all calls. Instructor
doesn't execute application tools. Use [parallel tools](../concepts/parallel.md)
when you expect multiple named results.

## OpenAI

Chat Completions remains supported. Check the [model defaults](model-selection.md#openai-request-defaults)
for automatic Responses routing, token-limit translation and retired IDs.
Instructor keeps your model ID. For Assistants API migrations, use [Responses](openai-responses.md).

| Existing option | What to change |
| --- | --- |
| `Mode.FUNCTIONS` | Use `Mode.TOOLS` or omit the mode. Saved function calls are still readable. |
| `max_tokens` | Prefer `max_completion_tokens` on current Chat models or `max_output_tokens` on Responses. |
| `prompt_cache_retention` | Review [prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching). This maximum retention setting has no automatic conversion to the minimum lifetime in `prompt_cache_options.ttl`. |
| Hosted `prompt` objects | [Move prompt text and variables into your application](https://developers.openai.com/api/docs/guides/prompting/migrate-from-prompt-object). Send rendered instructions and input. |
| `user` | Use [`safety_identifier` for abuse monitoring and `prompt_cache_key` for cache grouping](https://developers.openai.com/api/reference/python/resources/responses/methods/create). |
| File uploads and downloads | [CLI uploads](../cli/files.md) default to `user_data` and reject `--purpose fine-tune`. A retrievable file can lack a status. In the SDK, use `files.with_streaming_response.content` for binary downloads. |

Instructor forwards explicit `user` and Responses `prompt` options.
Check OpenAI's [deprecation schedule](https://developers.openai.com/api/docs/deprecations) before using them.

## Anthropic

Remove `output_format` and the `structured-outputs-2025-11-13` beta tag.
`Mode.JSON_SCHEMA` builds [`output_config.format`](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
from `response_model` on standard and beta Messages, preserving `effort`.
Use `Mode.JSON` for prompt-based JSON. Some Claude models reject manual
thinking budgets. Check [Claude request defaults](model-selection.md#claude-request-defaults)
before enabling [adaptive thinking](https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking).

## Google

Google ended support for [`google-generativeai`](https://github.com/google-gemini/deprecated-generative-ai-python) on November 30, 2025
and scheduled removal of [Vertex AI's generative modules](https://docs.cloud.google.com/python/docs/reference/agentplatform/latest) for June 24, 2026.
Other Vertex AI services are unaffected.

- Replace `from_gemini` and `from_vertexai` with `from_provider` or [`from_genai` with a `google.genai.Client`](genai.md).
- [`gemini/`](google.md) keeps native `Mode.JSON`. `google/` and [`vertexai/`](vertex.md) default to `Mode.TOOLS`. Replace `generative-ai/` with `google/`. Both the `google-genai` and `vertexai` extras install `google-genai`.
- Use `Mode.JSON` for `GEMINI_JSON`, `VERTEXAI_JSON` or Google's `MD_JSON` alias. Use the first value from `create_with_completion` for the validated record. The SDK's `parsed` field can be a dictionary.
- Review [system message order and cached instructions](genai.md#system-messages). Omitted [safety settings](google.md#safety-settings-with-images) use Google's defaults.
- `generate_gemini_schema` returns the Gen AI SDK's `FunctionDeclaration`. Invalid or nonlocal references raise `ConfigurationError`. Remove uses of `update_gemini_kwargs` and `verify_no_unions`.

## Other providers

| Provider | What to check |
| --- | --- |
| [Anyscale](anyscale.md) | Set your deployment's `base_url`. The shared endpoint and OpenAI fallback are gone. |
| [Azure](azure.md) | The dated factory defaults to `2024-10-21`. Foundry v1 needs no dated version. GPT-4o mini retires from active public-cloud base deployments on April 14, 2027. Check [Azure's schedule](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/model-retirements) for your region. |
| [Cerebras](cerebras.md) and [Groq](groq.md) | Use Cerebras 1.13+ and Groq 0.13+ for HTTPX 0.28 compatibility. Cerebras connects on the first request unless you set `warm_tcp_connection=True`. |
| [Cohere](cohere.md) | Use SDK 5.14+ for V2 clients. |
| [Databricks](databricks.md) | The prefix and SDK wrapper now report the same provider identity. A request may no longer match its old cache entry. |
| [DeepSeek](deepseek.md) | Use `deepseek-flash` in place of `deepseek-v4-flash`. Tool choice defaults to automatic with thinking enabled. |
| [Fireworks](fireworks.md) | Use SDK 1.2+ and import `Fireworks` and `AsyncFireworks` from `fireworks`. The 0.x `fireworks.client` adapter was removed. |
| [Hubris](openai-compatible-gateways.md) and [Together](together.md) | The default endpoints are now `https://api.hubris.pro/v1` and `https://api.together.ai/v1`. Explicit URLs and existing clients keep their destinations. |
| [Writer](https://dev.writer.com/home/models) | Palmyra X4 and X5 are deprecated on December 14, 2026. Use `writer/palmyra-x6` for text and tools. |
| [xAI](xai.md) | Use SDK 1.0+. Instructor reads both `outputs` and the older `choices` field. |

See the [model guide](model-selection.md) for alternatives to
[Groq Mixtral 8x7B](https://console.groq.com/docs/deprecations),
[Gemini 2.5 Flash](https://ai.google.dev/gemini-api/docs/deprecations)
and [Cohere Command R+](https://docs.cohere.com/docs/deprecations).

## Warnings from optional dependencies

The `cli` extra requires Typer 0.16.1+ and `decisions` requires HTTPX
0.27.2+. These minimums also apply to `legacy`.

- Cohere 7.3.2 uses `asyncio.iscoroutinefunction()` during setup on Python 3.14+ and can read Pydantic's deprecated `__fields__` while decoding SDK responses. Neither warning requires changing your response model.
- Google Gen AI 2.8.0 uses a deprecated private typing alias on Python 3.14. Upgrade the SDK.
- With aiohttp 3.14.5, Google Gen AI 2.8.0 and 3.7.0 can warn about inheriting from `ClientSession`. Pass an explicit async transport in `http_options.async_client_args` to select HTTPX.
- For LiteLLM 1.112.1 warnings about `exclude_if`, upgrade Pydantic to 2.12+.

## Python and Pydantic examples

| Older example | Current equivalent |
| --- | --- |
| `@validator` or `FieldValidationInfo` | `@field_validator` or `ValidationInfo` |
| An after-model validator taking `cls` | An instance method that returns `self` |
| `parse_obj()`, `dict()` or `json()` on models | `model_validate()`, `model_dump()` or `model_dump_json()` |
| `Field(example=...)`, `min_items` or `max_items` | `examples=[...]`, `min_length` or `max_length` |
| `pydantic.BaseSettings` | Install `pydantic-settings` and import `BaseSettings` from `pydantic_settings`. |
| `datetime.utcnow()` | `datetime.now(timezone.utc)` returns a timezone-aware value. |
| A validator named `model_validate` | Give it a distinct name to keep Pydantic's public method callable. |
| `DataFrame.applymap` | Use [`DataFrame.map`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.map.html) on pandas 2.1+. |
