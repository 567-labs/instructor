---
title: Trace Instructor with LangWatch
description: Send Instructor calls to LangWatch over OpenTelemetry, and choose whether prompt and completion content is exported.
---

# Trace Instructor with LangWatch

[LangWatch](https://langwatch.ai/) ([GitHub](https://github.com/langwatch/langwatch)) is an open source platform for tracing and evaluating LLM applications. It receives Instructor traces through the OpenInference instrumentors for Instructor and the OpenAI SDK.

## Setup

Install the LangWatch SDK (Python 3.11 or later) and the two instrumentors alongside Instructor:

```bash
pip install langwatch openinference-instrumentation-instructor openinference-instrumentation-openai
```

Set `LANGWATCH_API_KEY` to the API key of your LangWatch project, and `OPENAI_API_KEY` to your OpenAI key. For a self-hosted LangWatch, also set `LANGWATCH_ENDPOINT` to its URL.

## Trace a structured response

Call `langwatch.setup()` before you create the client:

```python
import instructor
import langwatch
from openai import OpenAI
from openinference.instrumentation.instructor import InstructorInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor
from pydantic import BaseModel

langwatch.setup(instrumentors=[InstructorInstrumentor(), OpenAIInstrumentor()])

client = instructor.from_openai(OpenAI())


class WeatherDetail(BaseModel):
    city: str
    temperature: int


weather = client.create(
    model="gpt-6-luna",
    reasoning_effort="none",
    response_model=WeatherDetail,
    messages=[
        {"role": "user", "content": "The weather in Paris is 18 degrees Celsius."}
    ],
)
print(weather.model_dump_json())
```

Each call to Instructor produces an `instructor.create` span with the input messages, the response model and the validated output. The model call is nested inside it, with the model name and token usage.

## Keep message content out of traces

These spans include prompts and completions by default. To hide them, set these variables before you start the application:

```bash
export OPENINFERENCE_HIDE_INPUTS=true
export OPENINFERENCE_HIDE_OUTPUTS=true
```

[OpenInference trace configuration](https://arize-ai.github.io/openinference/spec/configuration.html) lists the settings for single fields.

## Related documentation

[LangWatch Instructor integration](https://langwatch.ai/docs/integration/python/integrations/instructor) · [Trace Instructor with Langfuse](tracing_with_langfuse.md) · [Trace Instructor with Arize AX or Phoenix](tracing_with_arize.md)
