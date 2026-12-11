---
title: Claude structured outputs
description: Extract typed records from text, images and PDFs with Anthropic Claude. Choose tool calling or native JSON Schema and stream results.
---

# Claude structured outputs with Pydantic in Python

Choose a Python response type and a [Claude model](model-selection.md#claude-request-defaults).
Instructor prepares the request and validates the answer.

## Quick start {#quick-start-install-instructor-for-claude}

Install the Anthropic extra and set `ANTHROPIC_API_KEY`.

```bash
uv add "instructor[anthropic]"
```

With pip, run `python -m pip install "instructor[anthropic]"`. The OpenAI
SDK is optional. See the [installation guide](../installation.md).

### Basic usage

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("anthropic/claude-haiku-5-5")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user)  # name='Jason' age=25
```

The examples below reuse `User` and `client`. Existing code can also
call `client.messages.create(...)` with the same arguments.

To keep your SDK settings, use
`instructor.from_anthropic(sdk, model="claude-haiku-5-5")`. Both
factories default to `max_tokens=4096`. Set a different limit on the
client or on an individual request.

The `anthropic/` prefix selects native Messages. For Claude through
[Bedrock Converse](bedrock.md) or [OpenRouter](openrouter.md), choose
that service's prefix and credentials. See [how providers are matched](../concepts/from_provider.md#provider-string-format).

### Async example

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

### Parallel tool calling

Choose [parallel tools](../concepts/parallel.md) to declare one tool per
record type. Instructor validates every call before returning the records.
It does not execute application functions. Reuse the SDK client from
the first example.

```python
from collections.abc import Iterable

from anthropic import Anthropic


class Organization(BaseModel):
    company: str


sdk = client.client
assert isinstance(sdk, Anthropic)
parallel = instructor.from_anthropic(
    sdk, model=client.default_model, mode=instructor.Mode.PARALLEL_TOOLS
)
results = parallel.create(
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

## Streaming support

### Partials

Treat snapshots as provisional while the record is being generated.

```python
for snapshot in client.create_partial(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25."}],
):
    print(snapshot)
```

### Iterable example

Pass the element type to stream complete records.

```python
for user in client.create_iterable(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25. Noor is 31."}],
):
    print(user)
```

## Instructor modes

| Mode | What Instructor requests |
| --- | --- |
| `Mode.TOOLS` | Tool input matching the response type |
| `Mode.JSON_SCHEMA` | Native JSON in `output_config.format` on standard or beta Messages |
| `Mode.JSON` | JSON in a text reply |
| `Mode.PARALLEL_TOOLS` | Explicit parallel calls for an iterable of a union |

### Default tool choice {#mode-auto-detection}

`Mode.TOOLS` is the default. Instructor chooses a named tool where the
model supports it. For parallel extraction or active thinking it defaults to
automatic tool selection. See [Claude request defaults](model-selection.md#claude-request-defaults)
for model-specific rules. An explicit `tool_choice` in `Mode.TOOLS`
takes precedence.

For a single attempt, [disable retries](../concepts/from_provider.md#limit-provider-calls)
on both the SDK and the Instructor request.

## Caching

[Prompt caching](../concepts/prompt_caching.md) reuses an eligible input
prefix on the provider. [Response caching](../concepts/caching.md)
stores a validated answer in your application's cache.

### Caching text input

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

### Caching images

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

### How it works

Automatic tool choice lets Claude reason before producing the result.
Instructor keeps signed thinking blocks intact during a validation retry.
Allow enough output tokens for both reasoning and the final record.

### Deprecation notice

`Mode.ANTHROPIC_REASONING_TOOLS` remains available. For new code, pass
`thinking` with the default `Mode.TOOLS` or use
[native structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs).
