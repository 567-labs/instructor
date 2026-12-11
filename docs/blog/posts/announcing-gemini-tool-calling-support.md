---
authors:
- ivanleomk
categories:
- LLM Techniques
comments: true
date: 2024-09-03
description: Choose Gemini tool calling on the Gemini Developer API or Vertex AI.
draft: false
tags:
- Gemini
- VertexAI
- Tool Calling
- Instructor Library
- AI SDKs
---

# Structured Outputs for Gemini now supported

Thanks to [Sonal](https://x.com/sonalsaldanha) for contributing Gemini
tool calling to Instructor. Instructor 2.0 uses the Google Gen AI SDK
for both the Gemini Developer API and Vertex AI.

<!-- more -->

## Installation

Install `instructor[google-genai]`. For the Gemini Developer API, set
`GOOGLE_API_KEY`. For Vertex AI, configure
[Application Default Credentials, your project and location](../../integrations/vertex.md).

## Getting started

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("google/gemini-3.8-flash")
response = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25."}],
)
print(response)
```

The `google/` prefix defaults to tools. For Vertex AI, use
`vertexai/gemini-3.8-flash` with a project and location that offer
the model. For native JSON output on either backend, pass
`mode=instructor.Mode.JSON`.

See the [Google SDK guide](../../integrations/genai.md) and
[provider matching](../../concepts/from_provider.md) for other choices.
