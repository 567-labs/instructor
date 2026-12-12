---
draft: false
date: 2025-03-15
title: Google Gen AI SDK
description: Wrap a Google SDK client, pass native messages and files, and stream Pydantic results from Gemini.
slug: genai
tags:
  - patching
authors:
  - instructor
---

# Google Gen AI SDK examples for Gemini in Python

For a new client, start with the [Gemini API](google.md) or
[Vertex AI](vertex.md) guide. If you already configure the SDK,
`from_genai` keeps your client and uses the same Google adapter
as `from_provider`.

## Installation

Install `instructor[google-genai]`. The example below uses
`GOOGLE_API_KEY` for the Gemini Developer API.

## Basic Usage

```python
import instructor
from google import genai
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


sdk = genai.Client()
client = instructor.from_genai(sdk, model="gemini-3.8-flash")
messages: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25 years old."}
]
user = client.create(response_model=User, messages=messages)
print(user)
```

`from_genai` defaults to `Mode.TOOLS`. For native JSON text, set
`mode=instructor.Mode.JSON`. The client already selects your backend,
so omit the Instructor provider prefix from the model ID.
The examples below reuse `sdk`, `client` and `User`.

## Message Formatting

Use chat dictionaries for typed, portable messages. Google also
accepts native parts inside a message. For example, this is equivalent
to the text input above.

```python
part = genai.types.Part.from_text(text="Jason is 25 years old.")
messages = [{"role": "user", "content": [part]}]
```

At runtime this adapter also accepts a list of plain strings or
`genai.types.Content` objects.

### System Messages

Pass `system="Extract the name and age."` to `create` or include a
chat message with `role="system"`. If you supply both, Instructor puts
the explicit instruction first, followed by the system turns in message
order. Include a user turn with the data. When using Google's
`cached_content`, the cached resource supplies the system instruction.

## Template Variables

Install `instructor[google-genai,templates]` for Jinja prompts.
Use a trusted template in the user turn and pass values in `context`.
For a system message, supply the final instruction directly.

```python
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Extract the person. {{ source }}"}],
    context={"source": "Jason is 25 years old."},
)
```

## Validation and Retries

In `Mode.JSON`, Instructor sends a schema to the SDK and validates
the returned record with your `context`. If you use
`create_with_completion`, the first return value is the validated
record. The SDK's `completion.parsed` can be a plain dictionary.

For purely local transformations, use Pydantic. This example uppercases
the name without asking Gemini to correct the spelling or capitalization.
`max_retries=0` disables Instructor's validation retries. SDK transport
retries have separate settings.

```python
from typing import Annotated

from pydantic import StringConstraints


class DirectoryEntry(BaseModel):
    name: Annotated[str, StringConstraints(to_upper=True)]
    age: int


entry = client.create(response_model=DirectoryEntry, messages=messages, max_retries=0)
print(entry.name)
```

See [validation and retries](../concepts/retrying.md) and
[Google schema limitations](google.md#known-limitations).

## Multimodal Capabilities

Choose a model that supports the input type. For local files, put the
media object alongside text in the user message. The Google adapter
encodes the bytes in the request.

### Image Processing

```python
class Description(BaseModel):
    summary: str


image = instructor.Image.from_path("image.jpg")
description = client.create(
    response_model=Description,
    messages=[{"role": "user", "content": ["Describe the image.", image]}],
)
```

### Audio Processing

For a recording, replace the image with
`instructor.Audio.from_path("recording.wav")` and ask for a transcript
or summary.

### PDF

To include a PDF directly, use `instructor.PDF.from_path("invoice.pdf")`.
Install `instructor[google-genai,media]` to download or probe a URL.
See [multimodal input](../concepts/multimodal.md) for accepted formats.

## Using Files

For repeated requests with the Gemini Developer API, upload a file once
through the [Files API](https://ai.google.dev/gemini-api/docs/files).
After processing completes, reuse its URI in a native part.

```python
import os

file = sdk.files.get(name=os.environ["GEMINI_FILE_NAME"])
if file.state != genai.types.FileState.ACTIVE or not file.uri or not file.mime_type:
    raise ValueError("Check the uploaded file and its processing state")

document = genai.types.Part.from_uri(file_uri=file.uri, mime_type=file.mime_type)
description = client.create(
    response_model=Description,
    messages=[{"role": "user", "content": ["Summarize this document.", document]}],
)
```

Set `GEMINI_FILE_NAME` to an existing resource name such as `files/abc123`.
To upload a new file, use `sdk.files.upload(file="invoice.pdf")`. Check
that its state is `ACTIVE` before using it. The PDF helper
`instructor.PDFWithGenaiFile.from_new_genai_file("invoice.pdf")` creates
a separate client with default credentials and polls until the file is
active. Its `retry_delay` and `max_retries` control polling.

## Streaming Responses

In `Mode.JSON`, Instructor reads JSON text as it arrives. In
`Mode.TOOLS`, it reads matching function arguments, which can arrive
in a single chunk. `Mode.PARALLEL_TOOLS` doesn't support streaming.

### Partial Streaming

Use `create_partial` for snapshots of one record. Fields can be
incomplete until the stream ends.

```python
streaming = instructor.from_genai(
    sdk, model="gemini-3.8-flash", mode=instructor.Mode.JSON
)
for snapshot in streaming.create_partial(response_model=User, messages=messages):
    print(snapshot)
```

### Iterable Streaming

Use `create_iterable` to receive each validated record from one response.

```python
people: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25. Sarah is 30. Mike is 28."}
]
for user in streaming.create_iterable(response_model=User, messages=people):
    print(user)
```

### Async Streaming

On the async client, iterate directly over `create_iterable` or
`create_partial`. Use `await` for a non-streaming `create` call.

```python
import asyncio


async def extract_people() -> list[User]:
    streaming = instructor.from_genai(
        sdk, model="gemini-3.8-flash", mode=instructor.Mode.JSON, use_async=True
    )
    stream = streaming.create_iterable(response_model=User, messages=people)
    return [person async for person in stream]


print(asyncio.run(extract_people()))
```

## Async Support

For a new client, use [`from_provider(..., async_client=True)`](google.md#simple-user-example-async).
When wrapping an SDK client, `from_genai(..., use_async=True)` selects
its asynchronous methods. Keep that client in the same event loop
across requests and close the SDK resources when you finish.
