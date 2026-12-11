---
title: Deprecated APIs and supported replacements
description: Identify the provider endpoints and compatibility helpers used by Instructor, and choose supported replacements.
---

# Deprecated APIs and supported replacements

This inventory covers Instructor's built-in adapters as of December 11, 2026.
It describes requests made by library code. It cannot tell whether an
application still depends on a particular option or model.

## Matching a tool reply to the request

For a single record, Chat Completions and Messages select the function declared
for the response model. If the reply contains other tools, their arguments
cannot supply the record. A missing or ambiguous match is a validation failure.
An explicit refusal or content filter stops extraction even if the remaining
JSON looks valid. These checks can turn a previously silent wrong answer into
an error or a retry.

On Chat Completions, Mistral and Writer, a tool retry pairs each replayed
call with a result. Undeclared calls are omitted. A text-only retry omits
tool calls altogether. Instructor does not execute application tools.

Check the tool name in custom gateways and saved replies. Chat and Messages
use the JSON schema title. Google and Bedrock use the class name. Native
xAI uses the class name for a single tool and the schema title for parallel tools.
Responses can also return structured text. In tool mode it reads the first
matching call with arguments. Use a parallel mode when you expect multiple
named results. A single unnamed call still works in older Chat recordings.

## OpenAI

| Feature | What Instructor does | What to use |
| --- | --- | --- |
| Chat Completions | Remains supported. Known Responses-only models switch endpoints for default structured requests on OpenAI. | For new integrations, consider [Responses](openai-responses.md). See the [model defaults](model-selection.md) for exceptions. |
| Legacy function calling | Normalizes `Mode.FUNCTIONS` to tools and still reads saved function calls. | Use `Mode.TOOLS` or omit the mode. |
| Chat token limit | Known first-party Chat policies translate a structured request's `max_tokens` to `max_completion_tokens`. An explicit `max_completion_tokens` wins. | Prefer `max_completion_tokens` for current Chat models and `max_output_tokens` for Responses. |
| Prompt cache retention | Instructor never sets `prompt_cache_retention` or converts it automatically. The OpenAI SDK deprecates this maximum retention setting. | Review the [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching). `prompt_cache_options.ttl` sets a minimum lifetime and has a different meaning. |
| Hosted prompt objects | Instructor creates no hosted prompts. Responses calls can still forward an explicit `prompt` object. | [Move prompt text and variables into your application](https://developers.openai.com/api/docs/guides/prompting/migrate-from-prompt-object). Send the rendered instructions and input. |
| End-user identifier | Instructor leaves an explicit `user` unchanged. It never derives an identifier from message content. | Set `safety_identifier` for abuse monitoring and `prompt_cache_key` for cache grouping. See the [API reference](https://developers.openai.com/api/reference/python/resources/responses/methods/create). |
| Assistants API | No built-in adapter calls this endpoint. The Files API accepts an `assistants` purpose independently. | Use Responses for inference. |
| File downloads | The Files CLI and batch downloads use `files.with_streaming_response.content`. They preserve binary data on older transports, too. | Avoid the SDK’s deprecated `stream_to_file()` on an eager response. |
| Deprecated file status | The file CLI checks it when present. A retrievable file without a status is treated as available. | See [file commands](../cli/files.md). |
| Older usage endpoint | Instructor 2.0 removes project-key reporting, price estimates and their CLI helpers. Usage and costs require an explicit admin key. | See [usage reporting](../cli/usage.md). |
| Retired model IDs | Editor suggestions cover the documented examples and current routing rules. Instructor still accepts an arbitrary model string and never substitutes another ID. | Choose a model your project can access. |

The client forwards caller-supplied SDK options. An option accepted by
an old SDK may be rejected by a current model. Check OpenAI's
[deprecation schedule](https://developers.openai.com/api/docs/deprecations),
[Responses migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
and [Files reference](https://developers.openai.com/api/reference/resources/files/methods/retrieve).

## Anthropic

The supported SDKs accept [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
as `output_config.format` on standard and beta Messages. In
`Mode.JSON_SCHEMA`, Instructor builds that field from `response_model`
and preserves other options such as `effort`. Remove the old
`output_format` keyword and the `structured-outputs-2025-11-13` beta tag.
For prompt-based JSON, select `Mode.JSON` explicitly.

Some Claude models warn or reject manual thinking budgets. Instructor keeps
explicit thinking settings. Check the [model guide](model-selection.md)
before choosing [adaptive thinking](https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking).

## Google

Google [ended support for `google-generativeai` on November 30, 2025](https://github.com/google-gemini/deprecated-generative-ai-python).
It [scheduled the removal of Vertex AI's generative modules for June 24, 2026](https://docs.cloud.google.com/python/docs/reference/agentplatform/latest).
Other Vertex AI services are unaffected.

| Old integration | Instructor 2.0 |
| --- | --- |
| `from_gemini`, `from_vertexai` and their `GenerativeModel` SDKs | Use `from_provider` or pass a `google.genai.Client` to `from_genai`. The two retired factories and their SDK-specific handlers are gone. |
| `gemini/` and `vertexai/` | The prefixes still work. Both use `google-genai`. The Gemini prefix starts in `Mode.JSON`. Vertex starts in `Mode.TOOLS` and uses a Cloud project and credentials. |
| `instructor[vertexai]` | Installs the same SDK as `instructor[google-genai]`. Projects using other Vertex services can install `google-cloud-aiplatform` directly. |
| `Mode.GEMINI_JSON` and `Mode.VERTEXAI_JSON` | Select native `Mode.JSON`. Google also accepts the old `Mode.MD_JSON` spelling for this mode. |
| Google schema helpers | `generate_gemini_schema` returns the Gen AI SDK's `FunctionDeclaration`. Invalid or nonlocal schema references raise `ConfigurationError`. `update_gemini_kwargs` and the no-op `verify_no_unions` are gone. |
| Google safety defaults | Explicit settings are forwarded. Omitted categories use Google's defaults, even if a response model or an image is present. |
| Google system instructions | An explicit text `system=` comes first. Existing system turns follow in message order. With `cached_content`, the cached resource supplies the instructions. |
| Google native JSON | Instructor sends the schema to the SDK and validates a record once with the caller's context. Use the first value returned by `create_with_completion`. The raw SDK response's `parsed` field can be a dictionary. |

For examples, see the [Gemini API](google.md) and [Vertex AI](vertex.md).
The older `generative-ai/` spelling still warns. Use `google/` to keep its tool mode.

## Warnings from optional dependencies

The `cli` extra requires Typer 0.16.1 or later. Typer 0.9 used Click's
deprecated `BaseCommand`. The `decisions` extra requires HTTPX 0.27.2 or
later. HTTPX 0.23.0 imported `cgi`, which Python 3.13 removed. These
minimums also apply to `legacy`.

On Python 3.14, `google-genai` 2.8.0 uses the deprecated private
`typing._UnionGenericAlias`. The locked SDK uses 3.7.0 on Python 3.11+
and 2.33.0 on Python 3.10. Cohere 7.3.2 still calls
`asyncio.iscoroutinefunction()` when constructing clients. Instructor
itself uses `inspect.iscoroutinefunction()`. Python 3.14 and 3.15 CI report that
specific warning in `cohere.client` and treat all other unexpected
deprecations as errors.

Cohere 7.3.2 also reads Pydantic's deprecated `__fields__` attribute
when decoding a response with multiple possible content types. The warning
comes from `cohere.core.unchecked_base_model` before Instructor receives
the response. It remains visible in live tests. No change to your Pydantic
models is required.

With `aiohttp` 3.14.5 installed, `google-genai` 2.8.0 and 3.7.0 can warn
that inheriting from `ClientSession` is discouraged on the first async call.
Neither `instructor[google-genai]` nor `instructor[vertexai]` installs
`aiohttp`. If another package requires it, pass an explicit async
transport in `http_options.async_client_args` to select the SDK's HTTPX
transport. Instructor preserves that choice.

LiteLLM 1.112.1 can emit Pydantic warnings about the `exclude_if` field
option on Pydantic 2.11. The option is available in Pydantic 2.12 and
later. Update Pydantic in the environment that uses LiteLLM.

## Other providers

- [Writer](https://dev.writer.com/home/models) deprecates Palmyra X4 and
  X5 on December 14, 2026. For text and tools, use `writer/palmyra-x6`.
  Check the provider's feature and pricing tables before migrating.
- Together now documents `https://api.together.ai/v1` for its
  [OpenAI-compatible endpoint](https://docs.together.ai/docs/openai-api-compatibility).
  Instructor uses that host by default. Explicit `base_url` values
  still take precedence. Choose a model with function calling from the
  [current catalog](https://docs.together.ai/docs/serverless/models).

- The `hubris/` prefix sends requests and `HUBRIS_API_KEY` to
  [Hubris's current endpoint](https://hubris.pro/docs/api/chat-completions)
  at `https://api.hubris.pro/v1`. The URL helper still recognizes
  `api.hubris.pw`. An explicit `base_url` or an existing SDK client
  keeps its configured destination.
- [Databricks](databricks.md) now reports the same provider identity
  through `databricks/` and `from_databricks`. Both use the OpenAI SDK
  and keep the request on the configured workspace.
- [Private Anyscale services](anyscale.md) require a deployment `base_url`.
  Instructor no longer supplies the old shared endpoint or falls back to OpenAI.
- Use Cohere 5.14 or later. Earlier releases may lack V2 clients or warn about
  Pydantic's deprecated class configuration and JSON encoders.
- Use Groq 0.13 or Cerebras 1.13 or later. Older clients can fail during
  construction because HTTPX 0.28 removed the `proxies` argument.
  With `from_provider("cerebras/…")`, the first request opens the connection.
  Set `warm_tcp_connection=True` to connect when constructing the client.
- Use Fireworks 1.2 or later. Import `Fireworks` and `AsyncFireworks` from
  `fireworks`. The 0.x `fireworks.client` adapter is gone. It used the
  older `acreate` method and imported Pydantic V1 validators.
- The `xai` extra supports xAI SDK 1.0 and later. SDK 1.21 uses `outputs`
  where older protobufs used `choices`. Instructor reads both shapes,
  including finish reasons. No request changes are needed.
- Check [Claude](https://platform.claude.com/docs/en/about-claude/model-deprecations)
  and [Cohere](https://docs.cohere.com/docs/deprecations) for model retirements.
- [DeepSeek](deepseek.md) still accepts `deepseek-v4-flash` as an alias but
  [serves requests on its replacement](https://api-docs.deepseek.com/quick_start/pricing).
  New examples use `deepseek-flash`. Instructor keeps the provider's default
  thinking mode and selects tools automatically unless thinking is disabled.
- [Azure GPT-4o mini](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/model-retirements)
  retires from active public-cloud base-model deployments on April 14, 2027.
  Choose a deployment supported in your region.
- [Azure](azure.md) deployment names remain unchanged. The dated factory uses
  `2024-10-21` by default. Foundry v1 does not require a dated API version.

## Python and Pydantic examples

The current guides target Python 3.10+ and Pydantic 2.8+. Dated blog posts
may still show the APIs available at the time.

| Older example | Current equivalent |
| --- | --- |
| `@validator` or `FieldValidationInfo` | `@field_validator` or `ValidationInfo` |
| An after-model validator taking `cls` | An instance method that returns `self` |
| `parse_obj()`, `dict()` or `json()` on models | `model_validate()`, `model_dump()` or `model_dump_json()` |
| `Field(example=...)`, `min_items` or `max_items` | `examples=[...]`, `min_length` or `max_length` |
| `pydantic.BaseSettings` | Install `pydantic-settings` and import `BaseSettings` from `pydantic_settings`. |
| `datetime.utcnow()` | `datetime.now(timezone.utc)` returns a timezone-aware value. |
| A field validator named `model_validate` | Give the validator its own name so Pydantic's public method stays callable. |

The [source quote example](../examples/exact_citations.md) uses the library
matcher. Its old public deployment and `modal.Stub` example were retired.
The [local Streamlit dashboard](https://github.com/567-labs/instructor/blob/main/examples/evals/dashboard.py)
uses Streamlit's default chart width and no longer shadows the installed
`streamlit` package.

### Examples and optional libraries

- [Groq retired Mixtral 8x7B](https://console.groq.com/docs/deprecations).
  The examples use GPT-OSS 20B on Groq. Llama 3.3 70B currently requires
  [enterprise access](https://console.groq.com/docs/models).
- [Gemini 2.5 Flash](https://ai.google.dev/gemini-api/docs/deprecations) and
  [Cohere Command R+](https://docs.cohere.com/docs/deprecations) no longer
  appear in current starter examples. See the [provider model IDs](model-selection.md).
- For pandas 2.1 and later, use [DataFrame.map](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.map.html)
  in place of `DataFrame.applymap`. The [table extraction example](../examples/extracting_tables.md)
  works without pandas.

## Instructor compatibility helpers

To find deprecated calls in an application, run its tests with
`uv run pytest -W default::DeprecationWarning`. Instructor points warnings
at the calling code and warns once per deprecated mode per process.
For `apatch` and `PartialLiteralMixin`, `uv run ty check --error deprecated`
also detects uses in code that your tests never execute.

| Existing code | Preferred API |
| --- | --- |
| Provider-specific modes and `ResponseSchema.parse_*` methods | See [mode migration](../concepts/mode-migration.md). |
| `apatch` | Use `patch` with the async client. |
| `validation_context` | Pass `context` to `create`. For structured requests, supplying both with non-null values raises `ValidationContextError`, including on native xAI. |
| `PartialLiteralMixin` | Remove the mixin. Partial fields already support incomplete literal and enum values. |
| `instructor.hooks` and `instructor.exceptions` | Import hooks from `instructor.core.hooks` and exceptions from `instructor.core`. |
| Batch CLI `--use-anthropic` | Pass `--provider anthropic` or a provider-prefixed model ID. |
| `instructor hub` | Browse the [examples](../examples/index.md). The disabled command was removed. |

`Maybe(T)` is still available when you need an error and message alongside
a result. For a nullable value alone, use `T | None`. See
[response types](../concepts/types.md) and the
[changelog](https://github.com/567-labs/instructor/blob/main/CHANGELOG.md)
for breaking changes.
