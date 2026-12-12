---
title: Use an existing local Cortex server
description: Point the OpenAI SDK at a local Cortex Chat Completions endpoint and validate JSON with Instructor.
---

# Structured outputs with Cortex

The [Cortex project](https://github.com/janhq/cortex.cpp) is archived.
If you already run its local Chat Completions server, use the `openai/`
prefix with the local URL. There is no `cortex/` prefix.

## Quick start

Install `instructor[openai]` and set `CORTEX_MODEL` to the ID loaded by
your server. Check the host and port before sending data. The example
uses a placeholder key for a local server without authentication.
Check [which SDK headers carry over](openai-compatible-gateways.md#which-openai-settings-carry-over).

## Sync example {#simple-user-example-sync}

```python
import os

import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider(
    f"openai/{os.environ['CORTEX_MODEL']}",
    base_url="http://127.0.0.1:39281/v1",
    api_key="local",
    mode=instructor.Mode.MD_JSON,
)
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Ivan is 27 years old."}],
)
print(user)
```

`Mode.MD_JSON` asks for JSON in the prompt and validates the reply
locally. Choose `Mode.TOOLS` only if the server and model support
function calling.

## Async example {#simple-user-example-async}

Keep the same URL, key and mode. Pass `async_client=True` and
[await the request](../concepts/from_provider.md#async-clients).

## Related resources

- [Ollama](ollama.md)
- [llama-cpp-python](llama-cpp-python.md)
- [Nested response models](../concepts/models.md)
