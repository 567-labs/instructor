---
authors:
  - ivanleomk
categories:
  - Google
  - OpenAI
comments: true
date: 2024-11-10
description: Choose the native Google SDK or Google's OpenAI-compatible endpoint for Gemini.
draft: false
slug: do-i-still-need-instructor-with-googles-new-openai-integration
tags:
  - Gemini
---

# Which client should I use for Gemini?

Gemini accepts requests through the Google Gen AI SDK and an
[OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai).
Choose the route that fits your application. Instructor can validate the
same Pydantic model on either route.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Use the native Google SDK

Install `instructor[google-genai]` and set `GOOGLE_API_KEY`.
Use `instructor.from_provider("google/gemini-3.8-flash")` for the
default tool mode. The `gemini/` prefix uses the same SDK and defaults
to JSON mode. This route also accepts Google's native content parts.

See the [Google Gen AI guide](../../integrations/genai.md) for
[streaming](../../concepts/iterable.md), [audio files](../../examples/multi_modal_gemini.md)
and [PDFs](chat-with-your-pdf-with-gemini.md).

## Use Google's OpenAI-compatible endpoint

Install `instructor[openai]` and set `GOOGLE_API_KEY`. In this example,
`openai/` selects the SDK and request format. The base URL directs the
request to Google. Read the Google key explicitly to avoid accidentally
using an OpenAI key with another service. The SDK can still send
OpenAI organization, project and custom headers set in your environment.
Check [which settings carry over](../../integrations/openai-compatible-gateways.md#which-openai-settings-carry-over)
before making a request.

```python
import os

import instructor
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


client = instructor.from_provider(
    "openai/gemini-3.8-flash",
    api_key=os.environ["GOOGLE_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
person = client.create(
    response_model=Person,
    messages=[{"role": "user", "content": "Mina is 32."}],
)
print(person)
```

The provider receives `gemini-3.8-flash` as the model ID. Check Google's
documentation for the options supported by its compatibility endpoint.
If your application already has a configured `OpenAI` client, reuse it
with `instructor.from_openai(sdk, model="gemini-3.8-flash")`.

See [provider matching](../../concepts/from_provider.md) and
[validation retries](../../concepts/retrying.md).
