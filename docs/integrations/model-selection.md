---
title: "Provider model IDs"
description: "Look up the model string to pass to from_provider for OpenAI, Anthropic, Google, and other providers."
---

# Model IDs used in provider examples

Pass the full string to [`from_provider()`](../concepts/from_provider.md#provider-string-format).
For an SDK wrapper or a per-request `model=` override, use everything after
the first slash. `KnownModelName` supplies editor suggestions. You can also
use an unlisted model ID with a registered prefix.

| Provider | Instructor model string | Provider reference |
| --- | --- | --- |
| [OpenAI](openai.md) | `openai/gpt-6-luna` | [Model](https://developers.openai.com/api/docs/models/gpt-6-luna) |
| [Anthropic](anthropic.md) | `anthropic/claude-haiku-5-5` | [Model](https://platform.claude.com/docs/en/models/haiku-5-5/overview) |
| [Google](google.md) | `google/gemini-3.8-flash` | [Model](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash) |
| [Cohere](cohere.md) | `cohere/command-a-03-2025` | [Models](https://docs.cohere.com/docs/models) |
| [Groq](groq.md) | `groq/openai/gpt-oss-20b` | [Model](https://console.groq.com/docs/model/openai/gpt-oss-20b) |
| [Mistral](mistral.md) | `mistral/mistral-small-latest` | [Vision example](https://docs.mistral.ai/inference/conversations/vision) |
| [Fireworks](fireworks.md) | `fireworks/accounts/fireworks/models/kimi-k2p5` | [Model example](https://docs.fireworks.ai/guides/querying-vision-language-models) |
| [Cerebras](cerebras.md) | `cerebras/gpt-oss-120b` | [Models](https://inference-docs.cerebras.ai/api-reference/models/public-models) |
| [Writer](writer.md) | `writer/palmyra-x6` | [Models](https://dev.writer.com/home/models) |
| [xAI](xai.md) | `xai/grok-4.20-reasoning` | [Model](https://docs.x.ai/developers/models/grok-4.20-reasoning) |
| [Perplexity](perplexity.md) | `perplexity/sonar` | [Model](https://docs.perplexity.ai/docs/sonar/models/sonar) |
| [DeepSeek](deepseek.md) | `deepseek/deepseek-flash` | [Model names](https://api-docs.deepseek.com/quick_start/pricing) |
| [OpenRouter](openrouter.md) | `openrouter/google/gemini-3.8-flash` | [Model](https://openrouter.ai/google/gemini-3.8-flash) |
| [Together](together.md) | `together/Qwen/Qwen3.8-Flash` | [Models](https://docs.together.ai/docs/serverless/models) |
| [Bedrock](bedrock.md) | `bedrock/global.anthropic.claude-haiku-5-5` | [Model and regions](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-5-5.html) |
| [Vertex AI](vertex.md) | `google/gemini-3.8-flash` with `vertexai=True` | [Model guide](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-3-8-flash) |

For [Azure OpenAI](azure.md), replace `my-deployment` in
`azure_openai/my-deployment` with your deployment name. `azure/` is an alias.

## OpenAI request defaults

These rules apply to structured `client.create()` and
`client.chat.completions.create()` calls on the OpenAI adapter in
`Mode.TOOLS`, whether implicit or explicit. A dated snapshot inherits its family's rule.

<!-- BEGIN generated openai -->

| Default for extraction | Model IDs |
| --- | --- |
| Chat with compatible reasoning | `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano`, `gpt-5.5`, `gpt-5.6`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-luna`, `gpt-6-sol` |
| Responses with structured text | `gpt-5-pro`, `gpt-5.5-pro`, `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `o1-pro`, `o3-pro` |
| Responses with a function | `gpt-5.2-pro`, `gpt-5.4-pro` |

<!-- END generated openai -->

- **Chat with compatible reasoning** sets `reasoning_effort="none"` when
  tools, temperature or top-p are present, unless you set an effort.
  Structured requests and batches translate `max_tokens` to
  [`max_completion_tokens`](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
  If you supply both, the native `max_completion_tokens` value wins.
  Use [Responses](openai-responses.md) to combine reasoning with tools.
- **Responses with structured text** sends a strict JSON schema in `text.format`.
  The model chooses its default reasoning effort. Avoid sampling options on
  models that do not accept them.
- **Responses with a function** uses a named function and validates its
  arguments locally. These Pro models do not support strict structured text.

Automatic switches to Responses require `api.openai.com` or a subdomain
and default to `store=False`. Other hosts and unlisted models keep Chat.
A custom URL on the OpenAI adapter retains the field defaults for known
Chat models. Raw Chat calls keep their token-limit field. Other modes keep their endpoint.

Explicit `tool_choice` settings take precedence in tool modes, including
parallel calls. Disabling tool calls can prevent extraction.

The table includes deprecated models so existing requests keep their routing.
Editor suggestions omit these models. OpenAI lists October 23, 2026 as
the shutdown date for `o1-pro` and December 11, 2026 for `gpt-5-pro`
and `o3-pro`. It recommends replacing `gpt-5.4-nano` with `gpt-6-luna`
before April 1, 2027. For new work, check the
[retirement schedule](https://developers.openai.com/api/docs/deprecations)
and [supported replacements](deprecations.md). A routing rule does not
guarantee provider availability.

Check the [latest models](https://developers.openai.com/api/docs/guides/latest-model),
[Luna](https://developers.openai.com/api/docs/models/gpt-6-luna),
[GPT-5.2 Pro](https://developers.openai.com/api/docs/models/gpt-5.2-pro)
and [GPT-5.4 Pro](https://developers.openai.com/api/docs/models/gpt-5.4-pro)
for availability and supported settings.

## Claude request defaults

For single-record extraction in `Mode.TOOLS`, Instructor uses these
defaults on Anthropic and Bedrock. Region prefixes and version suffixes
preserve the model family's behavior.

<!-- BEGIN generated anthropic -->

| Default tool choice | Model IDs |
| --- | --- |
| Named tool | `claude-haiku-5-5` |
| Automatic | `claude-fable-5-1`, `claude-fable-5-2`, `claude-mythos-5-1`, `claude-mythos-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5` |

<!-- END generated anthropic -->

Adaptive thinking switches Haiku 5.5 to automatic tool choice. On other
Claude models, enabled or adaptive thinking also selects automatic tools.
Omit `temperature`, `top_p` and `top_k` for the models in the table.
Batch jobs omit the default temperature. Check
[Claude models](https://platform.claude.com/docs/en/about-claude/models/overview)
and [Fable 5.2 restrictions](https://platform.claude.com/docs/en/models/fable-5-2/overview)
for availability, tool support and retention requirements.

## Request differences

- Luna does not accept audio. Transcribe audio with `gpt-transcribe` first.
- Fireworks requires the full `accounts/fireworks/models/...` name.
- Bedrock and Vertex availability depends on region and account permissions.
  Check the provider reference before using a different region or inference profile.

## Deployment-specific IDs

Use the configured model or route ID for Databricks, Anyscale, Azure OpenAI,
local Ollama, and OpenAI-compatible gateways.
