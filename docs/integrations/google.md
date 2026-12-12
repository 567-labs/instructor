---
title: Gemini structured outputs
description: Connect to the Gemini API, choose tool calling or native JSON, and migrate to the Google Gen AI SDK.
---

# Gemini API structured outputs with Pydantic in Python

Use `google/` to call the Gemini API with tool calling. Use `gemini/`
to request native JSON for the same model. Both prefixes use the
[Google Gen AI SDK](genai.md). The prefix sets the initial mode.

For Google Cloud project credentials, use [Vertex AI](vertex.md).
For a Gemini model hosted through [OpenRouter](openrouter.md), use
`openrouter/google/gemini-3.8-flash` with OpenRouter credentials.

## Google GenAI SDK

Set `GOOGLE_API_KEY` and install the Google extra.

```bash
uv add "instructor[google-genai]"
```

## Sync Example {#simple-user-example-sync}

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("google/gemini-3.8-flash")
messages: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25 years old."}
]
user = client.create(response_model=User, messages=messages)
print(user)
```

The example sends a function named `User`. Instructor checks that one
call matches the function name and validates its arguments. For native
JSON, replace the client line with the following.

```python
client = instructor.from_provider("google/gemini-3.8-flash", mode=instructor.Mode.JSON)
```

## Async Example {#simple-user-example-async}

Reuse `User` and `messages` from the first example. Create and use
the client in the same event loop.

```python
import asyncio


async def extract() -> User:
    client = instructor.from_provider("google/gemini-3.8-flash", async_client=True)
    return await client.create(response_model=User, messages=messages)


print(asyncio.run(extract()))
```

## Configuration Options

To limit output, pass `max_output_tokens` on a request. Native
`config` fields take precedence over equivalent generation options.
Instructor also accepts the older `generation_config` dictionary and
maps `max_tokens` to `max_output_tokens`. See
[Google's model catalog](https://ai.google.dev/gemini-api/docs/models)
for supported options.

## Safety settings with images

Google applies its defaults to omitted categories. Adding an image
doesn't change those settings. For a local image, you can pass an
explicit threshold alongside the request.

```python
from google.genai.types import HarmBlockThreshold, HarmCategory


class Caption(BaseModel):
    summary: str


caption = client.create(
    response_model=Caption,
    messages=[
        {
            "role": "user",
            "content": ["Describe the image.", instructor.Image.from_path("image.jpg")],
        }
    ],
    safety_settings={
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    },
)
```

See [Google's safety guide](https://ai.google.dev/gemini-api/docs/safety-settings)
for categories and thresholds.

## Instructor Modes

- `Mode.TOOLS` requests a function call. This is the default for `google/` and `vertexai/`.
- `Mode.JSON` sends a response schema and requests JSON text. This is the default for `gemini/`.
- `Mode.PARALLEL_TOOLS` accepts [multiple function calls](../concepts/parallel.md) for an iterable of a union. It requires a non-streaming request.

Use `Mode.JSON` for Google's native structured output. `Mode.JSON_SCHEMA`
is unsupported by this adapter. See the [provider guide](../concepts/from_provider.md)
for how prefixes and explicit modes interact.

## Known Limitations

For tool calls, Instructor expands local schema references and rejects
recursive references. It maps nullable fields and preserves other unions
as `anyOf`. Numeric bounds, item counts, string patterns and integer
enum values are included in [function declarations](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/Schema).
The endpoint determines which schema features it accepts. Pydantic checks
the complete result locally, including constraints enforced by validators.

## Streaming Support

Use `Mode.JSON` for incremental text. Tool-call arguments may arrive
together, so a tool stream can have fewer updates. See
[partial and iterable streaming](genai.md#streaming-responses) for sync
and async examples.

## Using Gemini's Multimodal Capabilities

Start with [images, audio and PDFs](genai.md#multimodal-capabilities)
or [uploaded files](genai.md#using-files). For a longer example, see
[generating citations from a PDF](../blog/posts/generating-pdf-citations.md).

## Migration from google-generativeai

Install `instructor[google-genai]`. Existing `gemini/` strings keep
their native JSON default. When switching to `google/`, pass
`mode=instructor.Mode.JSON` to preserve it. Replace `from_gemini`
and `GenerativeModel` with [`from_genai` and `google.genai.Client`](genai.md).

### Vertex AI Migration

See [Vertex AI migration](vertex.md#migration-to-google-genai) for
project and location settings.
