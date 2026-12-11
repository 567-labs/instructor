---
title: Install Instructor
description: Select provider SDKs and optional features in Instructor 2.0, or restore the 1.x installation.
---

# Install Instructor for Python

Instructor 2.0 requires Python 3.10 or later. Choose the SDKs you need.
For a uv project, use `uv add` in place of `python -m pip install`.

| Use | Install command |
| --- | --- |
| Local models, schemas and validation | `python -m pip install instructor` |
| OpenAI, OpenRouter, Azure OpenAI or compatible gateways | `python -m pip install "instructor[openai]"` |
| Anthropic Claude | `python -m pip install "instructor[anthropic]"` |
| Google Gemini or Vertex AI | `python -m pip install "instructor[google-genai]"` |
| OpenAI and Anthropic together | `python -m pip install "instructor[openai,anthropic]"` |
| The 1.x default dependencies | `python -m pip install "instructor[legacy]"` |

Check [the extra for your provider prefix](./concepts/from_provider.md#supported-providers)
and [how to set the API key](./learning/getting_started/installation.md).
For example, `openrouter/google/gemini-3.8-flash` uses only the OpenAI SDK and an OpenRouter key.
To try this development branch from a checkout, run `python -m pip install ".[openai,anthropic]"`.

## Upgrade from 1.x

Change your dependency declaration before upgrading. A bare `instructor`
requirement no longer installs OpenAI, the CLI or the optional features below.
Choose `instructor[legacy]` to restore the previous dependency set.
Keep any additional providers you used, for example `instructor[legacy,anthropic]`.

You can combine provider and feature extras in one requirement.

| Extra | When you need it |
| --- | --- |
| `templates` | Render Jinja expressions in messages. Plain validation context works in core. |
| `media` | Download or probe remote media with redirect, address and size checks. Inline data and local files work in core. |
| `citations` | Match approximate quotations. Exact matching works in core. |
| `decisions` | Call decision endpoints directly without an SDK. Borrowed HTTPX and HTTPX2 clients also work. |
| `cli` | Run the `instructor` command. Add the provider used by that command. |

For example, `python -m pip install "instructor[anthropic,templates,media]"`
enables Claude, templated messages and remote media. OpenAI stays optional.

### What to check in an existing application

Keep using `from_provider`, `from_openai` or `from_anthropic` and your
existing response models. Review these changes before upgrading.

- If you log requests or restrict endpoints, check the
  [model routing rules](./integrations/model-selection.md). Structured calls
  for known Responses-only models on OpenAI use Responses. Your model ID stays
  the same.
- If you supply `tool_choice`, Instructor honors it. Omit it to use the
  model default. A choice that prevents a tool call can prevent extraction.
- If a provider stops at the token limit, even valid JSON can be incomplete.
  Handle `IncompleteOutputException` when consuming streams as well as when
  making a request.
- The training CLI and dataset capture API have been removed from all
  installations, including `[legacy]`. Existing model IDs still work for
  inference when your provider serves them. The [file CLI](./cli/files.md)
  now defaults to `user_data`.

The [deprecation guide](./integrations/deprecations.md) lists older APIs
that remain supported and their replacements.

## Check the installed version

These commands import Instructor locally. You don't need an API key.

=== "pip"

    ```bash
    python -c "import instructor; print(instructor.__version__)"
    ```

=== "uv"

    ```bash
    uv run python -c "import instructor; print(instructor.__version__)"
    ```

If Python can't find Instructor, check that your editor or notebook uses the same environment where you installed it.

Next, [extract and validate your first record](./getting-started.md).
