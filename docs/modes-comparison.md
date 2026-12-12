---
title: Compare output modes
description: Compare tool calling, JSON Schema, Markdown JSON, and decision models in Instructor. Choose a mode for your provider and migrate legacy mode names.
---

# Choose a mode for structured outputs in Python {#instructor-mode-comparison-guide}

Start with `instructor.from_provider("provider/model")` and leave `mode`
unset. The [prefix table](concepts/from_provider.md#supported-providers) lists
the initial modes. Set `mode=instructor.Mode.JSON_SCHEMA`, for example,
when your endpoint expects a native schema.

## Core Modes

| Mode | When to use it |
| --- | --- |
| `TOOLS` | Usually requests a tool call. [Cohere](integrations/cohere.md) prompts for JSON. Some OpenAI models return structured text. |
| `TOOLS_STRICT` | Require strict tool schemas on supported Bedrock models. |
| `JSON_SCHEMA` | Send the schema in the provider’s native structured-output format. |
| `JSON` | Ask for JSON. On Google GenAI this uses its response schema. |
| `MD_JSON` | Extract JSON from text or a code block. Most providers get a prompt. Perplexity gets a native schema. |
| `PARALLEL_TOOLS` | Accept [several typed tool calls](concepts/parallel.md) in one response. |
| `RESPONSES_TOOLS` | Explicitly extract OpenAI Responses function arguments. |
| `DECISIONS` | [Classify or score an input](concepts/decisions.md) through a separate endpoint. |

For native OpenAI structured text, use [`client.responses.create()`](integrations/openai-responses.md).
On OpenAI hosts, structured calls in `TOOLS` mode also switch to Responses
for [specific model IDs](integrations/model-selection.md#openai-request-defaults).
The return type stays the same.

## Mode Compatibility List

These are the extraction modes available after resolving older mode names.
An unsupported mode raises `ModeError` before SDK construction. A model
or deployment may support fewer modes than its adapter. Instructor makes
no test request to discover its capabilities.

<!-- BEGIN generated modes -->

| Provider prefixes | Accepted modes |
| --- | --- |
| `anthropic` | `JSON`, `JSON_SCHEMA`, `PARALLEL_TOOLS`, `TOOLS` |
| `anyscale`, `cerebras`, `databricks`, `deepseek`, `litellm`, `openrouter`, `together`, `zai`, `zhipuai` | `JSON`, `JSON_SCHEMA`, `MD_JSON`, `PARALLEL_TOOLS`, `TOOLS` |
| `atlascloud`, `hubris`, `orcarouter`, `requesty`, `xai` | `JSON_SCHEMA`, `MD_JSON`, `PARALLEL_TOOLS`, `TOOLS` |
| `azure`, `azure_openai`, `ollama`, `openai` | `JSON`, `JSON_SCHEMA`, `MD_JSON`, `PARALLEL_TOOLS`, `RESPONSES_TOOLS`, `TOOLS` |
| `bedrock` | `JSON_SCHEMA`, `MD_JSON`, `TOOLS`, `TOOLS_STRICT` |
| `cohere`, `mistral`, `writer` | `JSON_SCHEMA`, `MD_JSON`, `TOOLS` |
| `fireworks`, `groq`, `sarvam` | `JSON`, `JSON_SCHEMA`, `MD_JSON`, `TOOLS` |
| `gemini`, `generative-ai`, `google`, `vertexai` | `JSON`, `PARALLEL_TOOLS`, `TOOLS` |
| `manifest` | `JSON`, `MD_JSON`, `TOOLS` |
| `minimax` | `MD_JSON`, `TOOLS` |
| `perplexity` | `MD_JSON` |

<!-- END generated modes -->

`litellm/` wraps a Chat completion function without a Responses endpoint.
`generative-ai/` is a deprecated alias for `google/`. For all Google
prefixes, `MD_JSON` is an older spelling of `JSON`.
[`Mode.DECISIONS`](concepts/decisions.md) uses separate clients for
`openai/`, `openrouter/` and `typesafe/`.

## Legacy Modes (Deprecated)

The [migration table](concepts/mode-migration.md#quick-mapping) lists
older names and the Bedrock strict-tool exception. The
[deprecation guide](integrations/deprecations.md) distinguishes retired
provider APIs from Instructor compatibility features.
