---
title: OpenAI structured outputs
description: Extract typed records with OpenAI, choose Chat Completions or Responses, and connect a compatible endpoint.
---

# OpenAI structured outputs with Pydantic in Python {#structured-outputs-with-openai-a-complete-guide-with-instructor}

Choose a Python response type and a [model](model-selection.md#openai-request-defaults).
Instructor prepares the request and validates the answer. You can keep using
`client.create()` or `client.chat.completions.create()`. To use OpenAI's
[Responses API](openai-responses.md) explicitly, call `client.responses.create()`.

## Quick Start

Install the OpenAI extra and set `OPENAI_API_KEY` in your environment.

```bash
uv add "instructor[openai]"
```

With pip, run `python -m pip install "instructor[openai]"`. See the
[installation guide](../installation.md) to combine extras.

## Simple User Example (Sync)

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
user = client.chat.completions.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user)  # name='Jason' age=25
```

The remaining examples reuse `User` and `client`. Instructor sets Luna's
required reasoning option for Chat tool calls. Use `max_completion_tokens`
to set an output limit. To use reasoning with tools, call Responses.

## Simple User Example (Async)

```python
import asyncio


async def extract() -> User:
    async_client = instructor.from_provider("openai/gpt-6-luna", async_client=True)
    return await async_client.create(
        response_model=User,
        messages=[{"role": "user", "content": "Jason is 25 years old."}],
    )


user = asyncio.run(extract())
```

## Responses API Mode

```python
user = client.responses.create(
    input="Jason is 25 years old.",
    response_model=User,
    store=False,
)
```

For a model that requires Responses, the default structured Chat call on
an OpenAI host automatically uses Responses. Instructor keeps the requested
model and disables storage on the automatic route unless you supply `store`.
See [model defaults](model-selection.md#openai-request-defaults) for the
model groups and explicit overrides.

## OpenAI-compatible Chat Completions endpoints

Set the gateway's base URL, credentials and model. Select a mode your server
supports. Instructor keeps Chat calls on the supplied gateway.

```python
import os

gateway = instructor.from_provider(
    "openai/your-model-name",
    base_url="https://your-server.example/v1",
    api_key=os.environ["OPENAI_COMPATIBLE_API_KEY"],
    mode=instructor.Mode.JSON,
)
```

To reuse a configured SDK client, call `instructor.from_openai(sdk)`.
See [compatible gateways](openai-compatible-gateways.md) for endpoint and
credential settings.

## Nested Example

Nested models become schema fields. A nullable type lets a caller distinguish
missing data from a valid value.

```python
class Household(BaseModel):
    residents: list[User]
    city: str | None


household = client.create(
    response_model=Household,
    messages=[
        {"role": "user", "content": "Jason is 25. Use null for an unknown city."}
    ],
)
```

## Multimodal

Local files and encoded data work with the OpenAI extra. To download or
probe remote media, install `instructor[openai,media]`. Use a model that
supports your input format.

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

### Audio

Luna does not accept audio input. Transcribe the recording and extract fields
from the resulting text.

```python
from openai import OpenAI

with OpenAI() as sdk, open("recording.wav", "rb") as audio:
    transcript = sdk.audio.transcriptions.create(model="gpt-transcribe", file=audio)

user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": transcript.text}],
)
```

## Streaming Support

### Partials

Snapshots are provisional. Display them as they arrive and handle errors
while consuming the stream.

```python
for snapshot in client.create_partial(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25."}],
):
    print(snapshot)
```

### Iterable Example

Pass one element type to receive complete records as they arrive.

```python
for user in client.create_iterable(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25. Sarah is 30."}],
):
    print(user)
```

## Instructor Modes

The default, `Mode.TOOLS`, adapts structured calls to the selected OpenAI
model. Use `Mode.JSON_SCHEMA` to request a Chat schema explicitly.
`Mode.RESPONSES_TOOLS` keeps the existing Responses function protocol.
Search and other built-in tools are opt-in. See the
[mode comparison](../modes-comparison.md) for JSON, parallel calls and
legacy aliases.

## Batch API

[BatchProcessor](../concepts/batch.md) writes requests as JSONL and submits
a job to the appropriate endpoint. Check that the model supports batch jobs.

## Best Practices

Evaluate extraction accuracy and total latency on your own inputs. Stream when
you need early results. Set a [token budget](../concepts/usage.md) if retries
need a limit.

## Common Use Cases

For classification, predicates or numeric scoring, see
[OpenAI Decisions](../concepts/decisions.md). For document extraction, see
[multimodal inputs](../concepts/multimodal.md).

## Related Resources

- [OpenAI models and request defaults](model-selection.md#openai-request-defaults)
- [OpenAI Responses](openai-responses.md)
- [Validation and retries](../concepts/validation.md)
- [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)

## Updates and Compatibility

The OpenAI extra accepts SDK 2.x and 3.x. A model's availability and
supported options depend on your account and endpoint.
