---
title: Claude structured outputs
description: Extract typed records from text, images and PDFs with Anthropic Claude. Choose tool calling or native JSON Schema and stream results.
---

# Claude structured outputs with Pydantic in Python

Choose a Python response type and a [Claude model](model-selection.md#claude-request-defaults).
Instructor prepares the request and validates the answer.

## Quick Start {#quick-start-install-instructor-for-claude}

Install the Anthropic extra and set `ANTHROPIC_API_KEY`.

```bash
uv add "instructor[anthropic]"
```

With pip, run `python -m pip install "instructor[anthropic]"`. The OpenAI
SDK is optional. See the [installation guide](../installation.md).

### Basic Usage

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("anthropic/claude-haiku-5-5")
user = client.messages.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user)  # name='Jason' age=25
```

The examples below reuse `User` and `client`. With `from_provider()`,
the default output limit for Claude is `max_tokens=4096`. Override it per
call. If you wrap an SDK client with `instructor.from_anthropic(sdk)`,
supply the model and output limit yourself.

### Async Example

```python
import asyncio


async def extract() -> User:
    client = instructor.from_provider("anthropic/claude-haiku-5-5", async_client=True)
    return await client.create(
        response_model=User,
        messages=[{"role": "user", "content": "Jason is 25 years old."}],
    )


user = asyncio.run(extract())
```

### Parallel Tool Calling

Use an iterable of a union when a single request can yield different
record types. Instructor declares one tool per type and validates each
tool call. It does not execute application functions.

```python
from collections.abc import Iterable


class Organization(BaseModel):
    company: str


results = client.create(
    response_model=Iterable[User | Organization],
    messages=[
        {
            "role": "user",
            "content": "Extract the person and company. Jason, 25, works at Acme.",
        }
    ],
)
for record in results:
    print(record)
```

## Multimodal

Local files and encoded data work with the Anthropic extra. To download or
probe remote content, add `media`. See [multimodal input](../concepts/multimodal.md).

### Image

```python
image = instructor.Image.from_path("profile.png")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": ["Read this profile.", image]}],
)
```

### PDF

```python
pdf = instructor.PDF.from_path("profile.pdf")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": ["Read this profile.", pdf]}],
)
```

## Streaming Support

### Partials

Treat snapshots as provisional while the record is being generated.

```python
for snapshot in client.create_partial(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25."}],
):
    print(snapshot)
```

### Iterable Example

Pass the element type to stream complete records.

```python
for user in client.create_iterable(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25. Noor is 31."}],
):
    print(user)
```

## Instructor Modes

| Mode | What Instructor requests |
| --- | --- |
| `Mode.TOOLS` | Tool input matching the response type |
| `Mode.JSON_SCHEMA` | Native JSON in `output_config.format` on standard or beta Messages |
| `Mode.JSON` | JSON in a text reply |

### Mode Auto-Detection

`Mode.TOOLS` is the default. Instructor chooses a named tool where the
model supports it. For parallel extraction or active thinking it allows
automatic tool selection. See [Claude request defaults](model-selection.md#claude-request-defaults)
for model-specific rules. An explicit `tool_choice` in `Mode.TOOLS`
takes precedence.

## Caching

[Prompt caching](../concepts/prompt_caching.md) reuses an eligible input
prefix on the provider. [Response caching](../concepts/caching.md)
stores a validated answer in your application's cache.

### Caching Text Input

Use a native content block to mark the end of a reusable prefix.
Claude's minimum cacheable length varies by model.

```python
from pathlib import Path

records = Path("records.txt").read_text(encoding="utf-8")
prefix = {"type": "text", "text": records, "cache_control": {"type": "ephemeral"}}
user, response = client.create_with_completion(
    response_model=User,
    messages=[{"role": "user", "content": [prefix, "Find Jason's age."]}],
)
print(response.usage)
```

### Caching Images

```python
image_block = instructor.Image.from_path("profile.png").to_anthropic()
image_block["cache_control"] = {"type": "ephemeral"}
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": [image_block, "Read this profile."]}],
)
```

## Thinking (Extended Thinking)

### Using Extended Thinking with TOOLS

```python
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason turned 24 a year ago today."}],
    thinking={"type": "adaptive"},
)
```

### How It Works

Automatic tool choice lets Claude reason before producing the result.
Instructor keeps signed thinking blocks intact during a validation retry.
Allow enough output tokens for both reasoning and the final record.

### Deprecation Notice

`Mode.ANTHROPIC_REASONING_TOOLS` remains available. For new code, pass
`thinking` with the default `Mode.TOOLS` or use
[native structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs).
