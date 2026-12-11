---
title: TrueFoundry AI Gateway
description: Use a TrueFoundry route with the OpenAI SDK and validate responses with Pydantic.
---

# TrueFoundry AI Gateway

Use `openai/` to select the OpenAI SDK and pass your gateway URL
explicitly. The model ID can contain another slash. Instructor forwards
the whole route, including the provider account name, to TrueFoundry.

## Prerequisites

Install `instructor[openai]`. In the [TrueFoundry playground](https://www.truefoundry.com/docs/ai-gateway/quick-start),
find the gateway base URL and the model ID for a route that supports
tool calls. Set `TRUEFOUNDRY_BASE_URL` and `TRUEFOUNDRY_MODEL` to those
values. Set `TRUEFOUNDRY_API_KEY` to a gateway token.
Check the URL before sending the token or any data.

## Basic structured data extraction

```python
import os

import instructor
from pydantic import BaseModel


class Order(BaseModel):
    customer: str
    items: list[str]


url = os.environ["TRUEFOUNDRY_BASE_URL"].strip()
key = os.environ["TRUEFOUNDRY_API_KEY"].strip()
if not url or not key:
    raise ValueError("Set the gateway URL and token.")

client = instructor.from_provider(
    f"openai/{os.environ['TRUEFOUNDRY_MODEL']}", base_url=url, api_key=key
)
order = client.create(
    response_model=Order,
    messages=[{"role": "user", "content": "Noor ordered pencils and a notebook."}],
)
print(order)
```

## Reuse a configured client

If you already point the OpenAI SDK at your gateway, use
`instructor.from_openai(sdk, model=route)`. Keep the account prefix in
`route`. See [SDK headers and credentials](openai-compatible-gateways.md#which-openai-settings-carry-over) and
[asynchronous requests](../concepts/from_provider.md#async-clients).
