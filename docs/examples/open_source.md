---
title: Use an OpenAI-compatible endpoint
description: Connect to a hosted gateway or your own deployment with the OpenAI client.
---

# Use an OpenAI-compatible endpoint

Install `instructor[openai]`. For a supported gateway, use its
[provider prefix and credentials](../integrations/openai-compatible-gateways.md).
See the [OpenRouter](../integrations/openrouter.md),
[Perplexity](../integrations/perplexity.md) and [Ollama](ollama.md) guides.

For a private deployment, set `INFERENCE_BASE_URL` to an endpoint you trust,
`INFERENCE_API_KEY` to that service's key and `INFERENCE_MODEL` to the model
ID it exposes. The following example uses JSON in Markdown for a model that
doesn't support tool calls.

```python
import os

import instructor
from openai import OpenAI
from pydantic import BaseModel


class Place(BaseModel):
    city: str


with OpenAI(
    base_url=os.environ["INFERENCE_BASE_URL"],
    api_key=os.environ["INFERENCE_API_KEY"],
) as sdk:
    client = instructor.from_openai(sdk, mode=instructor.Mode.MD_JSON)
    place = client.create(
        model=os.environ["INFERENCE_MODEL"],
        response_model=Place,
        messages=[{"role": "user", "content": "The meeting is in Oslo."}],
    )
    print(place.city)
```
