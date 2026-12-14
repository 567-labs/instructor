---
title: Install Instructor
description: Install the provider SDKs and optional features you need, or keep the default dependencies from Instructor 1.x.
---

# Install Instructor for Python

Instructor 2.0 requires Python 3.10 or later. Choose the SDKs you need.
For a uv project, use `uv add` in place of `python -m pip install`.

| Use | Install command |
| --- | --- |
| Define and validate Pydantic models locally | `python -m pip install instructor` |
| OpenAI, OpenRouter, Azure OpenAI or compatible gateways | `python -m pip install "instructor[openai]"` |
| Anthropic Claude | `python -m pip install "instructor[anthropic]"` |
| Google Gemini or Vertex AI | `python -m pip install "instructor[google-genai]"` |
| OpenAI and Anthropic together | `python -m pip install "instructor[openai,anthropic]"` |
| The 1.x default dependencies | `python -m pip install "instructor[legacy]"` |

Check [the extra for your provider prefix](./concepts/from_provider.md#supported-providers)
and [how to set the API key](./learning/getting_started/installation.md).
To install from a checkout, run `python -m pip install ".[openai,anthropic]"` in the repository root.

If a provider SDK is missing, calling `from_provider` or an explicit wrapper
such as `from_anthropic` tells you which extra to install. In a uv project,
add the extra to the existing Instructor requirement and keep its version pin.
An explicit wrapper import succeeds without the SDK, so `hasattr` cannot
tell you whether the SDK is installed. If you import the SDK first, Python
can raise `ModuleNotFoundError` before Instructor runs.

## Upgrade from 1.x

A bare `instructor` requirement now omits OpenAI and the features below.
Select the extras you need or use `instructor[legacy]` for the 1.x default
dependencies. Keep additional SDKs, for example `instructor[legacy,anthropic]`.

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

The `legacy` extra restores only dependencies. Review the [upgrade checklist](concepts/migration.md#check-changes-that-can-affect-your-application)
and replace any [retired APIs](integrations/deprecations.md) your application uses.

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
