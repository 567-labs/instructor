---
title: Gemini on Vertex AI
description: Use the Google Gen AI SDK with a Cloud project and location, or wrap a client configured for Vertex AI.
---

# Gemini structured outputs on Vertex AI with Python

The `vertexai/` prefix selects the Google Cloud backend of the
[Google Gen AI SDK](genai.md). For the Gemini Developer API and an
API key, see the [Gemini API guide](google.md).

## Quick start

Install `instructor[google-genai]` and configure
[Application Default Credentials](https://cloud.google.com/docs/authentication/provide-credentials-adc).
Your identity needs access to the project and model.

### Environment variables

Set `GOOGLE_CLOUD_PROJECT` to your project ID and `GOOGLE_CLOUD_LOCATION`
to a location where your model is available. The [Gemini 3.8 Flash
guide](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-3-8-flash)
uses `global`. Choose a regional endpoint if your data must stay within a region.

With `vertexai/`, an explicit `project` or `location` takes precedence
over these environment variables. A project is required. If you omit
the location, Instructor defaults to `us-central1`.

## Sync example {#simple-user-example-sync}

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("vertexai/gemini-3.8-flash")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user)
```

The initial mode is `Mode.TOOLS`. For native JSON output, pass
`mode=instructor.Mode.JSON`. Vertex AI and the Gemini API share
[schema conversion and validation](google.md#instructor-modes).

## Async example {#simple-user-example-async}

Pass `async_client=True` and [await the request](google.md#simple-user-example-async)
inside the same event loop. Keep the `vertexai/` prefix.

## Streaming support

Follow the [Google streaming examples](genai.md#streaming-responses)
with your Vertex client. `Mode.JSON` streams text. The parallel-tools
mode doesn't support streaming.

## Migration to Google GenAI

`instructor[vertexai]` installs the same SDK as `instructor[google-genai]`.
You can keep `vertexai/<model>` or pass `vertexai=True` with
`google/<model>`. Both use the Google adapter. With `google/`,
`enterprise=True` selects the same backend as `vertexai=True`.
Pass one flag. Conflicting values raise a configuration error.

To replace the retired `from_vertexai` wrapper, pass your configured
`google.genai.Client` to `from_genai`. Use the model ID without the
Instructor prefix.

```python
import os

from google import genai

sdk = genai.Client(
    vertexai=True,
    project=os.environ["GOOGLE_CLOUD_PROJECT"],
    location=os.environ["GOOGLE_CLOUD_LOCATION"],
)
client = instructor.from_genai(sdk, model="gemini-3.8-flash")
```

When wrapping the SDK directly, pass `use_async=True` to `from_genai`
to select `sdk.aio.models`.
