---
authors:
- ivanleomk
- jxnl
categories:
- LLM Observability
comments: true
date: 2024-05-03
description: Discover how Logfire enhances FastAPI applications with OpenTelemetry
  for better visibility and performance tracking.
draft: false
slug: fastapi-open-telemetry-and-instructor
tags:
- FastAPI
- Logfire
- OpenTelemetry
- Pydantic
- AsyncIO
---

# Trace FastAPI and Instructor with Logfire

One request to your application can start several calls to a model.
With [Logfire](https://logfire.pydantic.dev/), you can inspect how long
each call takes and where a failure occurs. The important detail is which
client you instrument. Bind Instructor to the same async SDK instance so
the traces follow the calls your endpoints actually make.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Data extraction

This app creates one `AsyncOpenAI` client at startup, instruments it,
and passes it to `instructor.from_openai`. When the app shuts down,
the context managers remove the instrumentation and close the client.

```python
--8<-- "examples/logfire-fastapi/server.py"
```

Set `OPENAI_API_KEY` and start the app from the repository root.

```sh
uv run --extra openai --with-requirements examples/logfire-fastapi/requirements.txt \
  uvicorn --app-dir examples/logfire-fastapi server:app --host 127.0.0.1
```

The example keeps Logfire export disabled. Traces may contain prompts,
responses and personal data. Use fictional input on a trusted machine.
Requests to the app use your OpenAI key and can incur charges.

```sh
curl http://127.0.0.1:8000/user \
  -H 'Content-Type: application/json' \
  -d '{"query":"Mina is 32."}'
```

## Using asyncio

`/many-users` schedules a separate extraction for each query. A shared
semaphore limits the app to four active extractions per worker, and
`asyncio.gather` returns the results in input order. Validation
[retries](../../concepts/retrying.md) can add model requests.

```sh
curl http://127.0.0.1:8000/many-users \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Mina is 32.","Omar is 40."]}'
```

In this trace from an earlier version of the app, the model requests overlap.

![Concurrent OpenAI requests in a FastAPI trace](img/logfire-asyncio.png)

## Streaming

Use `/extract` when one passage contains several records. A single
`create_iterable` call yields validated records as they arrive. The app
writes one server-sent event per record and closes the stream when
iteration ends. The final `[DONE]` event signals normal completion.

```sh
curl -N http://127.0.0.1:8000/extract \
  -H 'Content-Type: application/json' \
  -d '{"query":"Mina is 32 and Omar is 40."}'
```

An example response looks like this.

```text
data: {"name":"Mina","age":32}

data: {"name":"Omar","age":40}

data: [DONE]
```

See the [app and requirements](https://github.com/567-labs/instructor/tree/main/examples/logfire-fastapi)
and the [streaming guide](../../concepts/iterable.md).
