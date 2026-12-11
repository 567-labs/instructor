---
title: OpenRouter structured outputs
description: Route a model ID to OpenRouter, select an upstream endpoint and validate an answer with Instructor.
---

# OpenRouter structured outputs with Pydantic in Python {#structured-outputs-with-openrouter-a-complete-guide-with-instructor}

## Quick start

Set `OPENROUTER_API_KEY` and install the OpenAI extra.

```bash
uv add "instructor[openai]"
```

In `openrouter/google/gemini-3.8-flash`, the first prefix selects
OpenRouter. The SDK sends `google/gemini-3.8-flash` to
`https://openrouter.ai/api/v1/chat/completions`. You only need the
OpenRouter key. To call [Google directly](google.md), create a client
for `google/gemini-3.8-flash` with Google's SDK and credentials.

## Sync example {#simple-user-example-sync}

Choose a [model](https://openrouter.ai/models) that supports tool calling
for the default mode. OpenRouter's `require_parameters` option limits
routing to endpoints that support the parameters in your request.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openrouter/google/gemini-3.8-flash")
messages: list[instructor.Message] = [
    {"role": "user", "content": "Ivan is 28 years old."}
]
routing = {"provider": {"require_parameters": True}}
user = client.create(response_model=User, messages=messages, extra_body=routing)
print(user)
```

To make a single attempt at the gateway, set `max_retries=0` on
both `from_provider` and `create`. OpenRouter can use backup
providers within that request. To disable them, add
`"allow_fallbacks": False` inside the `provider` dictionary.
See [OpenRouter's routing options](https://openrouter.ai/docs/guides/routing/provider-selection).

## Async example {#simple-user-example-async}

Set `async_client=True` and [await the request](../concepts/from_provider.md#async-clients).
If you already have an OpenAI SDK client pointing at OpenRouter, use
`instructor.from_openrouter(sdk, model="google/gemini-3.8-flash")`.
The wrapper keeps the client's [existing headers and credentials](openai-compatible-gateways.md#which-openai-settings-carry-over).

## Native JSON Schema {#structured-outputs-sync}

To request [native JSON Schema](https://openrouter.ai/docs/guides/features/structured-outputs),
use this client in the first example. Keep `require_parameters` enabled
to exclude upstream endpoints that don't support the request.

```python
client = instructor.from_provider(
    "openrouter/google/gemini-3.8-flash",
    mode=instructor.Mode.JSON_SCHEMA,
)
```

## JSON mode

If the route accepts JSON object output, select `Mode.JSON`.
For a text-only route, use `Mode.MD_JSON` to give the schema in the
prompt. Pydantic validates the answer in either mode.

## Streaming

To display a record as it arrives, replace `client.create` with
`client.create_partial` on a route that supports streaming.

```python
for snapshot in client.create_partial(
    response_model=User, messages=messages, extra_body=routing
):
    print(snapshot)
```

For native provider features, see [OpenAI Responses](openai-responses.md)
and [Anthropic Messages](anthropic.md). Choose the service when
[creating the client](../concepts/from_provider.md#provider-string-format).
A request-level `model=` changes the OpenRouter route while keeping
the same SDK client and key.

For classification and scoring with Jev, see
[decision models with OpenRouter](../concepts/decisions.md#content-moderation).
