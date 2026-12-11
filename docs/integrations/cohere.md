---
title: Structured outputs with Cohere
description: Extract validated records with the Cohere V2 API or wrap an existing Cohere client.
---

# Structured outputs with Cohere

`instructor.from_provider("cohere/…")` uses Cohere's V2 Chat API.
Choose a [Command model](https://docs.cohere.com/docs/models) available to
your account and set `CO_API_KEY` to a key from the [Cohere dashboard](https://dashboard.cohere.com/).

## Setup

```bash
uv pip install "instructor[cohere]"
```

The extra installs Cohere 5.14 or later. No OpenAI SDK is required.

## Extract a record

```python
import instructor
from pydantic import BaseModel


class Band(BaseModel):
    name: str
    members: list[str]


client = instructor.from_provider("cohere/command-a-03-2025")
band = client.create(
    response_model=Band,
    messages=[
        {"role": "user", "content": "The White Stripes were Jack White and Meg White."}
    ],
)
print(band.model_dump())
```

For asynchronous calls, pass `async_client=True` to `from_provider` and
await `client.create(...)`.

## Choose how Cohere returns JSON

The default `Mode.TOOLS` places the schema in the conversation and reads
JSON from the assistant's text. It supports `create_partial` and
`create_iterable` streaming. To send a native `response_format` on a
model that supports JSON Schema, use `Mode.JSON_SCHEMA` for a
non-streaming call. Instructor validates the result in either mode.

Cohere may log that `response_format.schema` is experimental. This notice
comes from the SDK and does not mean your request failed. The factory
forwards Cohere's `log_warning_experimental_features` client option.

## Using Cohere SDK directly

If you already have a client, wrap it with `from_cohere`.

```python
import cohere
import instructor

client = instructor.from_cohere(
    cohere.ClientV2(), model="command-a-03-2025", mode=instructor.Mode.JSON_SCHEMA
)
```

`from_cohere` also accepts `AsyncClientV2` and the older `Client` and
`AsyncClient`. Only the latter two select V1. Instructor converts
`messages` to `message` and `chat_history` for those clients.

See the [SDK warnings](deprecations.md#warnings-from-optional-dependencies)
and the [document segmentation example](../examples/document_segmentation.md).
