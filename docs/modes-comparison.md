---
title: Compare output modes
description: Compare tool calling, JSON Schema, Markdown JSON, and decision models in Instructor. Choose a mode for your provider and migrate legacy mode names.
---

# Choose a mode for structured outputs in Python {#instructor-mode-comparison-guide}

Start with `instructor.from_provider("provider/model")` and leave `mode`
unset. Instructor applies the [provider and model defaults](integrations/model-selection.md).
Use an explicit mode when your endpoint requires a particular wire format.

## Core Modes

| Mode | When to use it |
| --- | --- |
| `TOOLS` | Ask the model to fill one tool schema and validate its arguments. |
| `JSON_SCHEMA` | Send the schema in the provider’s native structured-output format. |
| `JSON` | Ask for JSON. On Google GenAI this uses its response schema. |
| `MD_JSON` | Prompt for JSON and extract it from the returned text or code block. |
| `PARALLEL_TOOLS` | Accept [several typed tool calls](concepts/parallel.md) in one response. |
| `RESPONSES_TOOLS` | Explicitly extract OpenAI Responses function arguments. |
| `DECISIONS` | [Classify or score an input](concepts/decisions.md) through a separate endpoint. |

For native OpenAI structured text, use [`client.responses.create()`](integrations/openai-responses.md).
Default structured Chat calls also switch to Responses for supported
Responses-only models on OpenAI hosts. The return type stays the same.

## Mode Compatibility List

These are the modes registered by each built-in adapter. Model capabilities
and account access can narrow the choice. `DECISIONS` uses its own clients
and is outside this table.

<!-- BEGIN generated modes -->

| Provider prefixes | Registered modes |
| --- | --- |
| `anthropic` | `JSON`, `JSON_SCHEMA`, `PARALLEL_TOOLS`, `TOOLS` |
| `anyscale`, `cerebras`, `databricks`, `deepseek`, `openrouter`, `together`, `zai`, `zhipuai` | `JSON`, `JSON_SCHEMA`, `MD_JSON`, `PARALLEL_TOOLS`, `TOOLS` |
| `atlascloud`, `hubris`, `orcarouter`, `requesty`, `xai` | `JSON_SCHEMA`, `MD_JSON`, `PARALLEL_TOOLS`, `TOOLS` |
| `azure`, `azure_openai`, `openai` | `JSON`, `JSON_SCHEMA`, `MD_JSON`, `PARALLEL_TOOLS`, `RESPONSES_TOOLS`, `TOOLS` |
| `bedrock` | `JSON_SCHEMA`, `MD_JSON`, `TOOLS`, `TOOLS_STRICT` |
| `cohere`, `mistral`, `writer` | `JSON_SCHEMA`, `MD_JSON`, `TOOLS` |
| `fireworks`, `groq`, `sarvam` | `JSON`, `JSON_SCHEMA`, `MD_JSON`, `TOOLS` |
| `gemini`, `minimax` | `MD_JSON`, `TOOLS` |
| `google` | `JSON`, `TOOLS` |
| `manifest` | `JSON`, `MD_JSON`, `TOOLS` |
| `perplexity` | `MD_JSON` |
| `vertexai` | `MD_JSON`, `PARALLEL_TOOLS`, `TOOLS` |

<!-- END generated modes -->

- `ollama` uses the OpenAI adapter and selects tools or JSON by model.
- `litellm` routes through the wrapped completion function.
- `generative-ai` is an older alias for `google`. To call Vertex AI with
  the current SDK, pass `vertexai=True` with a `google/` model ID.
- For Azure, the part after the slash is your deployment name.

## Legacy Modes (Deprecated)

The [migration table](concepts/mode-migration.md#quick-mapping) lists
older names and the Bedrock strict-tool exception. The
[deprecation guide](integrations/deprecations.md) distinguishes retired
provider APIs from Instructor compatibility features.
