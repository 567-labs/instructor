---
title: Inspect requests with logging
description: Check the chosen provider and mode, inspect response processing and control logging of private data.
---

# Inspect requests with logging

Enable DEBUG on the `instructor` logger to inspect the mode and
response model. Provider SDKs and HTTP clients have their own loggers.
Enabling DEBUG on the root logger can also capture HTTP headers and
payloads. For per-attempt metrics, use [hooks](hooks.md).

```python
import logging

import instructor
from pydantic import BaseModel

# Set logging to DEBUG
logging.basicConfig(level=logging.INFO)
logging.getLogger("instructor").setLevel(logging.DEBUG)

client = instructor.from_provider("openai/gpt-6-luna")


class UserDetail(BaseModel):
    name: str
    age: int


user = client.create(
    response_model=UserDetail,
    messages=[
        {"role": "user", "content": "Extract Jason is 25 years old"},
    ],
)
```

## Inspecting raw responses

To include full provider responses from the sync and async response helpers, set
`INSTRUCTOR_LOG_RAW_RESPONSES=1` in the application environment and enable DEBUG
on the `instructor` logger. Use this for local debugging with data you can safely
write to logs. The flag controls Instructor's raw-response messages. Provider SDK
loggers have separate settings.

## Provider initialization logs

`from_provider()` logs the supplied prefix and model at the `INFO` level.
This identifies the requested provider. For the selected adapter and mode,
inspect `client.provider` and `client.mode`. See [how providers are matched](from_provider.md).

```python
import logging
import instructor

logging.basicConfig(level=logging.INFO)

instructor.from_provider("openai/gpt-6-luna")
```

Look for these entries in the log.

```
INFO:instructor.auto_client:Initializing openai provider with model gpt-6-luna
INFO:instructor.auto_client:Client initialized
```
