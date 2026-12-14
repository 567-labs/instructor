---
title: Extract records with a local Ollama model
description: Install the OpenAI SDK, choose an Ollama model and control the number of validation retries.
---

# Ollama

Install `instructor[openai]` and start [Ollama](https://ollama.com/download).
Pull [Llama 3.2](https://ollama.com/library/llama3.2) before the first call.

```sh
ollama pull llama3.2
```

## Quick start with the local server

The `ollama/` prefix points the OpenAI SDK at `http://localhost:11434/v1`.
You don't need an OpenAI API key. Use `base_url` to change the server.

```python
from pydantic import BaseModel
import instructor


class Person(BaseModel):
    name: str
    age: int


client = instructor.from_provider("ollama/llama3.2")
person = client.create(
    messages=[{"role": "user", "content": "Mina is 32 years old."}],
    response_model=Person,
    max_retries=2,
    timeout=10.0,
)
print(person)
```

## Mode selection

Instructor selects tools for model names matching a local list of families,
including Llama 3.2 and Qwen3. Other names default to JSON mode. It
doesn't check the server or change the mode on a request-level model override.
Set `mode=instructor.Mode.JSON` or `mode=instructor.Mode.TOOLS` explicitly
for a local alias or a different chat template.

## Timeout handling with Ollama

The SDK receives the timeout on each request. When `max_retries` is an
integer, Instructor also checks elapsed time after failed attempts. It
always starts the first request and can allow up to two corrections in
this example. A request already in flight can finish after the deadline.
An explicit Tenacity policy controls its own stopping rules.

## Async example

Set `async_client=True` and [await the request](../concepts/from_provider.md#async-clients).

See [Ollama examples](../examples/ollama.md) and
[llama-cpp-python](llama-cpp-python.md) for other local setups.
