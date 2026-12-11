---
title: Use a local model with llama-cpp-python
description: Wrap an in-process llama.cpp model or call a local server with the OpenAI SDK.
---

# llama-cpp-python

Follow the [installation guide](https://llama-cpp-python.readthedocs.io/en/latest/)
for your hardware. Choose a GGUF model and a matching chat template.

## Quick Start with `from_provider`

For the [OpenAI-compatible server](https://llama-cpp-python.readthedocs.io/en/latest/server/),
install `instructor[openai]`. Set `LLAMA_CPP_MODEL` to a model alias
served by your instance. Adjust the port and use the server's key if
authentication is enabled. Check [which SDK headers carry over](openai-compatible-gateways.md#which-openai-settings-carry-over).

```python
import os

import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider(
    f"openai/{os.environ['LLAMA_CPP_MODEL']}",
    base_url="http://127.0.0.1:8000/v1",
    api_key="local",
    mode=instructor.Mode.MD_JSON,
)
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Ivan is 27 years old."}],
)
print(user)
```

The `openai/` prefix selects the SDK. The URL points it at your server.
`Mode.MD_JSON` lets you use a template that doesn't support tools.
For asynchronous calls, pass `async_client=True` and
[await the request](../concepts/from_provider.md#async-clients).

## In-process extraction

If the model runs in your Python process, install `instructor[openai]`
for the SDK response type and patch the Chat Completions callable directly.
Set `MODEL_PATH` to a local GGUF file compatible with ChatML.

```python
import os

import instructor
from llama_cpp import Llama
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


llama = Llama(model_path=os.environ["MODEL_PATH"], chat_format="chatml", n_ctx=2048)
create = instructor.patch(
    create=llama.create_chat_completion_openai_v1,
    mode=instructor.Mode.MD_JSON,
)
user = create(
    response_model=User,
    messages=[{"role": "user", "content": "Ivan is 27 years old."}],
)
print(user)
```
