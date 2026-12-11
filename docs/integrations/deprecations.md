---
title: Deprecated APIs and supported replacements
description: Identify the provider endpoints and compatibility helpers used by Instructor, and choose supported replacements.
---

# Deprecated APIs and supported replacements

This inventory covers Instructor's built-in adapters as of December 11, 2026.
It describes requests made by library code. It cannot tell whether an
application still depends on a particular option or model.

## OpenAI

| Feature | What Instructor does | What to use |
| --- | --- | --- |
| Chat Completions | Remains supported. Known Responses-only models switch endpoints for default structured requests on OpenAI. | For new integrations, consider [Responses](openai-responses.md). See the [model defaults](model-selection.md) for exceptions. |
| Legacy function calling | Normalizes `Mode.FUNCTIONS` to tools and still reads saved function calls. | Use `Mode.TOOLS` or omit the mode. |
| Assistants API | No built-in adapter calls this endpoint. The Files API accepts an `assistants` purpose independently. | Use Responses for inference. |
| Deprecated file status | The file CLI checks it when present. A retrievable file without a status is treated as available. | See [file commands](../cli/files.md). |
| Older usage endpoint | The CLI still has a project-key path. Organization reporting uses the organization endpoint with an explicit admin key. | See [usage reporting](../cli/usage.md). |
| Retired model IDs | Older names remain in type hints, pricing tables or routing rules for compatibility. Instructor never substitutes a different ID. | Choose a model your project can access. |

The client forwards caller-supplied SDK options. An option accepted by
an old SDK may be rejected by a current model. Check OpenAI's
[deprecation schedule](https://developers.openai.com/api/docs/deprecations),
[Responses migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
and [Files reference](https://developers.openai.com/api/reference/resources/files/methods/retrieve).

## Other providers

- For Gemini, install `instructor[google-genai]` and use the `google/`
  prefix. The older `gemini/` adapter depends on an
  [unmaintained SDK](https://ai.google.dev/gemini-api/docs/libraries#previous-sdks).
  The deprecated `generative-ai/` alias routes to `google/`.
- For Vertex AI, use `google/` with `vertexai=True`. The
  [older Vertex SDK](https://docs.cloud.google.com/python/docs/reference/vertexai/latest)
  no longer guarantees that its generative modules are installed.
- Check [Claude](https://platform.claude.com/docs/en/about-claude/model-deprecations)
  and [Cohere](https://docs.cohere.com/docs/deprecations) for model retirements.
  Azure model IDs refer to your own deployments.

## Instructor compatibility helpers

| Existing code | Preferred API |
| --- | --- |
| Provider-specific modes and `ResponseSchema.parse_*` methods | See [mode migration](../concepts/mode-migration.md). |
| `apatch` | Use `patch` with the async client. |
| `validation_context` | Pass `context` to `create`. |
| `PartialLiteralMixin` | Remove the mixin. Partial fields already support incomplete literal and enum values. |
| `instructor.hooks` and `instructor.exceptions` | Import hooks from `instructor.core.hooks` and exceptions from `instructor.core`. |
| Batch CLI `--use-anthropic` | Pass `--provider anthropic` or a provider-prefixed model ID. |
| `instructor hub` | Browse the [examples](../examples/index.md). The command no longer contacts a hub. |

`Maybe(T)` is still available when you need an error and message alongside
a result. For a nullable value alone, use `T | None`. See
[response types](../concepts/types.md) and the
[changelog](https://github.com/567-labs/instructor/blob/main/CHANGELOG.md)
for breaking changes.
