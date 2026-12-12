---
title: Classify a query on your own machine
description: Use llama-cpp-python to classify a document query with a local GGUF model.
---

# Classifying private data with a local model

This example calls an in-process model. It only classifies the
question. Your application must check the caller's permissions
before opening any document.

## Setup

Install `instructor[openai]` for the SDK response type and follow the
[llama-cpp-python installation guide](https://llama-cpp-python.readthedocs.io/en/latest/)
for your hardware. Download a trusted GGUF model and set `MODEL_PATH`
to its local path. This example assumes a ChatML template.

## Using llama-cpp-python

```python
import os
from typing import Literal

import instructor
from llama_cpp import Llama
from pydantic import BaseModel


class Query(BaseModel):
    topic: Literal["content", "last_modified", "permissions", "other"]


llm = Llama(model_path=os.environ["MODEL_PATH"], chat_format="chatml", verbose=False)
classify = instructor.patch(
    create=llm.create_chat_completion_openai_v1,
    mode=instructor.Mode.MD_JSON,
)
result = classify(
    response_model=Query,
    messages=[{"role": "user", "content": "Who can see the meeting notes?"}],
)
print(result.topic)
```

The `openai` extra supplies the Python type expected by the local
completion function. This code needs no OpenAI key. Check logging,
telemetry and network access separately before processing private data.

For a separate local server process, see the
[llama-cpp-python client example](../integrations/llama-cpp-python.md).
