---
title: Use IBM watsonx.ai through LiteLLM
description: Route a structured extraction through LiteLLM to an IBM watsonx.ai model.
---

# Structured outputs with IBM watsonx.ai

The first prefix, `litellm/`, selects the Instructor adapter. LiteLLM
receives `watsonx/<model-id>` and routes the request to IBM. A model
ID may contain more slashes.

## Prerequisites

Install `instructor[litellm]`. Set `WATSONX_URL`, `WATSONX_PROJECT_ID`
and `WATSONX_API_KEY` for the IBM project you intend to use. Set
`WATSONX_MODEL` to an available model ID without the `watsonx/` prefix.
See [LiteLLM's watsonx.ai configuration](https://docs.litellm.ai/docs/providers/watsonx).

## Example

`Mode.MD_JSON` asks for JSON in the prompt. It works with chat models
that lack native schema or tool support.

```python
import os

import instructor
from pydantic import BaseModel


class Company(BaseModel):
    name: str
    year_founded: int


client = instructor.from_provider(
    f"litellm/watsonx/{os.environ['WATSONX_MODEL']}",
    mode=instructor.Mode.MD_JSON,
)
company = client.create(
    messages=[{"role": "user", "content": "IBM was founded in 1911."}],
    response_model=Company,
)
print(company)
```

If you already use a configured completion function, see
[wrapping LiteLLM](../integrations/litellm.md).
