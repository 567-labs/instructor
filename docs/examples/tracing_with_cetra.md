---
title: Trace Instructor with cetra
description: Send each structured-output call to cetra as a trace, with the model call, its token counts and its cost.
---

# Trace Instructor with cetra

[cetra](https://cetra.sh) ([GitHub](https://github.com/cetra-ai/cetra)) is an open-source LLM observability and evaluation platform. It runs as one binary and ingests OpenTelemetry traces over OTLP. The cetra SDK turns on the OpenInference instrumentation for Instructor and for the OpenAI SDK, so each structured-output call becomes a trace.

## Install

```shell
pip install "cetra-sdk[instructor,openai]" instructor
```

The `instructor` extra needs Python 3.13 or earlier, because the OpenInference Instructor instrumentation does not support Python 3.14 yet.

## Connect to cetra

The SDK reads its settings from the environment. Set `CETRA_API_KEY` to a project API key. A cetra Cloud key contains its region, so the SDK finds the server on its own. For a self-hosted server, also set `CETRA_BASE_URL`.

```shell
export CETRA_API_KEY="sk-cetra-..."
export OPENAI_API_KEY="sk-..."
# Self-hosted only:
export CETRA_BASE_URL="http://localhost:8080"
```

## Trace a structured response

Call `cetra.init` before you create the client, and `cetra.flush` before the script ends so the spans are sent.

```python
import cetra
import instructor
from openai import OpenAI
from pydantic import BaseModel

cetra.init(instrument=["instructor", "openai"])


class WeatherDetail(BaseModel):
    city: str
    temperature: int


client = instructor.from_openai(OpenAI())
weather = client.create(
    model="gpt-6-luna",
    response_model=WeatherDetail,
    messages=[
        {"role": "user", "content": "The weather in Paris is 18 degrees Celsius."}
    ],
)
print(weather.model_dump_json())

cetra.flush()
```

Keep `openai` in the `instrument` list. Instructor's own span has no token counts, so without the OpenAI instrumentation the trace has no tokens and no cost.

## What you see in cetra

Each call is a trace with two spans:

- an `instructor.create` span with the response model's name and the extracted output;
- the model call under it, with the messages, the tool definition built from the Pydantic model, the token counts, and the cost for models in cetra's built-in price list.

The cetra guides cover the same setup and how cost is computed. [cetra Instructor guide](https://cetra.sh/docs/integrations/instructor/) · [Cost and tokens](https://cetra.sh/docs/tracing/cost-and-tokens/)
