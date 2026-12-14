---
title: Extract a record locally with Ollama
description: Use Ollama's OpenAI-compatible endpoint through a local Instructor client.
---

# Structured outputs with Ollama

Install `instructor[openai]` and start [Ollama](https://ollama.com/download).
The `ollama/` prefix uses the OpenAI SDK with a local endpoint. The
example needs no OpenAI API key.

## Ollama

Download the model once.

```sh
ollama pull llama3.2
```

Then extract a character from a short story.

```python
import instructor
from pydantic import BaseModel


class Character(BaseModel):
    name: str
    occupation: str


client = instructor.from_provider("ollama/llama3.2")
character = client.create(
    messages=[{"role": "user", "content": "Mina is the ship's navigator."}],
    response_model=Character,
)
print(character)
```

Instructor defaults to tools for this model name. If your server
accepts JSON but cannot call tools, pass `mode=instructor.Mode.JSON`
to `from_provider`. See the [Ollama guide](../integrations/ollama.md)
for custom hosts, timeouts and the model-name heuristic.
