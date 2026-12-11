---
title: Migrate legacy mode names
description: Find the current mode for every legacy name and see which names have provider-specific exceptions.
---

# Mode Migration Guide

Keep your client, model ID and response type. For a default extraction,
leave `mode` unset. If you need a specific output protocol, choose one
from the [provider compatibility table](../modes-comparison.md#mode-compatibility-list).

## Quick Mapping

The adapter normalizes these older names when it supports the target mode.
A deprecated alias can emit a warning. For example, the Anthropic client
maps `Mode.ANTHROPIC_JSON` to `Mode.JSON`.

<!-- BEGIN generated aliases -->

| Older names | Core mode |
| --- | --- |
| `ANTHROPIC_JSON`, `AZURE_JSON`, `GEMINI_JSON`, `GENAI_JSON`, `GENAI_STRUCTURED_OUTPUTS`, `VERTEXAI_JSON` | `JSON` |
| `ANTHROPIC_PARALLEL_TOOLS`, `VERTEXAI_PARALLEL_TOOLS` | `PARALLEL_TOOLS` |
| `ANTHROPIC_REASONING_TOOLS`, `ANTHROPIC_TOOLS`, `AZURE_TOOLS`, `BEDROCK_TOOLS`, `CEREBRAS_TOOLS`, `COHERE_TOOLS`, `FIREWORKS_TOOLS`, `FUNCTIONS`, `GEMINI_TOOLS`, `GENAI_TOOLS`, `MINIMAX_TOOLS`, `MISTRAL_TOOLS`, `SARVAM_TOOLS`, `TOOLS_STRICT`, `VERTEXAI_TOOLS`, `WRITER_TOOLS`, `XAI_TOOLS` | `TOOLS` |
| `BEDROCK_JSON`, `CEREBRAS_JSON`, `FIREWORKS_JSON`, `MINIMAX_JSON`, `PERPLEXITY_JSON`, `SARVAM_JSON`, `WRITER_JSON`, `XAI_JSON` | `MD_JSON` |
| `COHERE_JSON_SCHEMA`, `JSON_O1`, `MISTRAL_STRUCTURED_OUTPUTS`, `OPENROUTER_STRUCTURED_OUTPUTS` | `JSON_SCHEMA` |
| `RESPONSES_TOOLS_WITH_INBUILT_TOOLS` | `RESPONSES_TOOLS` |

<!-- END generated aliases -->

**Bedrock is an exception.** Its `Mode.TOOLS_STRICT` handler explicitly
enables strict tool schemas. Keep that mode when you need that behavior on
Bedrock. On OpenAI, use `Mode.TOOLS` and pass `strict=True` on the call.

## Examples

Both providers support the same tool mode. The client translates the
schema and the tool choice for the selected model.

```python
import instructor
from instructor import Mode

claude = instructor.from_provider("anthropic/claude-haiku-5-5", mode=Mode.TOOLS)
bedrock = instructor.from_provider(
    "bedrock/global.anthropic.claude-haiku-5-5", mode=Mode.TOOLS
)
```

The older `ResponseSchema.parse_*` class methods still delegate to the
registry. For code that parses a saved response, use
`ResponseSchema.from_response(..., provider=..., mode=...)`.
See [provider and Instructor deprecations](../integrations/deprecations.md)
for SDK migrations and endpoint shutdowns.
