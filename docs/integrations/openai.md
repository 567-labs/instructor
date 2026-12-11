---
title: OpenAI structured outputs
description: Extract typed records with OpenAI, choose Chat Completions or Responses, and connect a compatible endpoint.
---

# OpenAI structured outputs with Pydantic in Python {#structured-outputs-with-openai-a-complete-guide-with-instructor}

Choose a Python response type and a [model](model-selection.md#openai-request-defaults).
Instructor prepares the request and validates the answer. You can keep using
`client.create()` or `client.chat.completions.create()`. To use OpenAI's
[Responses API](openai-responses.md) explicitly, call `client.responses.create()`.

## Quick start

Install the OpenAI extra and set `OPENAI_API_KEY` in your environment.

```bash
uv add "instructor[openai]"
```

With pip, run `python -m pip install "instructor[openai]"`. See the
[installation guide](../installation.md) to combine extras.

## Sync example {#simple-user-example-sync}

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user)  # name='Jason' age=25
```

The remaining examples reuse `User` and `client`. For Luna Chat tool calls,
Instructor sets `reasoning_effort="none"` unless you choose an effort. Use `max_completion_tokens`
to set an output limit. To use reasoning with tools, call Responses.

## Async example {#simple-user-example-async}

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

Use a registered prefix such as [OpenRouter](openrouter.md) when
available. For a service without its own prefix, supply a trusted
gateway URL and a key issued by that service. The `openai/` prefix
keeps the OpenAI adapter and its SDK environment settings, even when
you override the URL. See [custom gateway setup](openai-compatible-gateways.md#configure-a-gateway-with-the-openai-sdk)
for a working example and [which settings carry over](openai-compatible-gateways.md#which-openai-settings-carry-over).

To reuse an OpenAI SDK client, call
`instructor.from_openai(sdk, model="gpt-6-luna")`. For a gateway with
its own adapter, use the matching wrapper, such as `from_openrouter`.
See [provider matching](../concepts/from_provider.md#provider-string-format).

## Nested example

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

## Streaming support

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

### Iterable example

Pass one element type to receive complete records as they arrive.

```python
for user in client.create_iterable(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25. Sarah is 30."}],
):
    print(user)
```

## Instructor modes

The default, `Mode.TOOLS`, adapts structured calls to the selected OpenAI
model. Use `Mode.JSON_SCHEMA` to request a Chat schema explicitly.
`Mode.RESPONSES_TOOLS` keeps the existing Responses function protocol.
Search and other built-in tools are opt-in. See the
[mode comparison](../modes-comparison.md) for JSON, parallel calls and
legacy aliases.

## Batch API

[BatchProcessor](../concepts/batch.md) writes requests as JSONL and submits
a job to the appropriate endpoint. Check that the model supports batch jobs.

## Best practices

Evaluate extraction accuracy and total latency on your own inputs. Stream when
you need early results. [Disable SDK and Instructor retries](../concepts/from_provider.md#limit-provider-calls)
for a single attempt, or set a [token budget](../concepts/usage.md)
to limit validation retries.

## Common use cases

For classification, predicates or numeric scoring, see
[OpenAI Decisions](../concepts/decisions.md). For document extraction, see
[multimodal inputs](../concepts/multimodal.md).

## Related resources

- [OpenAI models and request defaults](model-selection.md#openai-request-defaults)
- [OpenAI Responses](openai-responses.md)
- [Validation and retries](../concepts/validation.md)
- [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)

## Updates and compatibility

The OpenAI extra accepts SDK 2.x and 3.x. A model's availability and
supported options depend on your account and endpoint.
