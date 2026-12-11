---
title: Use a local model with llama-cpp-python
description: Wrap an in-process llama.cpp model or call a local server with the OpenAI SDK.
---

# llama-cpp-python

Install `instructor[openai]` and follow the
[llama-cpp-python installation guide](https://llama-cpp-python.readthedocs.io/en/latest/)
for your hardware. Choose a GGUF model and a matching chat template.

## Quick Start with `from_provider`

If you run the `llama-cpp-python` server in OpenAI compatible mode, you can use the unified `from_provider` API to patch the client. Simply point the base URL at your local server:

```python
import instructor

# Sync client
client = instructor.from_provider(
    "ollama/openhermes", base_url="http://localhost:8080/v1"
)

# Async client
async_client = instructor.from_provider(
    "ollama/openhermes", async_client=True, base_url="http://localhost:8080/v1"
)
```

## In-process extraction

If the model runs in your Python process, patch its Chat Completions callable
directly. Set `MODEL_PATH` to a local GGUF file compatible with ChatML.

```python
import os

import llama_cpp
import instructor
from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
from pydantic import BaseModel

llama = llama_cpp.Llama(
    model_path=os.environ["MODEL_PATH"],
    n_gpu_layers=-1,
    chat_format="chatml",
    n_ctx=2048,
    draft_model=LlamaPromptLookupDecoding(num_pred_tokens=2),
    logits_all=True,
    verbose=False,
)


create = instructor.patch(
    create=llama.create_chat_completion_openai_v1,
    mode=instructor.Mode.JSON_SCHEMA,
)


class UserDetail(BaseModel):
    name: str
    age: int


user = create(
    messages=[
        {
            "role": "user",
            "content": "Extract `Jason is 30 years old`",
        }
    ],
    response_model=UserDetail,
)

print(user)
#> name='Jason' age=30
```
