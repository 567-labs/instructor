---
title: Databricks Model Serving
description: Choose a Databricks serving endpoint and validate its Chat Completions output with Pydantic.
---

# Structured outputs with Databricks

The `databricks/` prefix selects the Databricks adapter and uses the
OpenAI SDK to send requests to your workspace. Use the serving endpoint
name as the model ID.

## Quick Start

Install `instructor[openai]`. Set `DATABRICKS_HOST` to the workspace URL,
`DATABRICKS_TOKEN` to a token with permission to query the endpoint, and
`DATABRICKS_MODEL` to the endpoint name.

## Basic Example

```python
import os

import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider(f"databricks/{os.environ['DATABRICKS_MODEL']}")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user)
```

### Async Example

Pass `async_client=True` and [await the request](../concepts/from_provider.md#async-clients).

## Workspace and Credentials

The factory uses an explicit `base_url` first, then `DATABRICKS_BASE_URL`,
`DATABRICKS_HOST` or `DATABRICKS_WORKSPACE_URL`, in that order. It appends
`/serving-endpoints` unless the URL already ends with that path.
For credentials it uses `api_key`, `DATABRICKS_TOKEN` or
`DATABRICKS_API_KEY`, in that order.

If you already have an OpenAI SDK client pointing at the serving URL,
pass it to `instructor.from_databricks(sdk, model=endpoint_name)`.
Both forms select the same Databricks adapter.

## Supported Modes

`Mode.TOOLS` is the default. Choose a [registered mode](../modes-comparison.md)
that your serving endpoint supports. A request-level `model=` changes
the endpoint name within the same workspace.
