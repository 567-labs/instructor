---
title: OpenAI Responses API
description: Extract a validated Python value, stream records, and use OpenAI search tools through the Responses API.
---

# OpenAI Responses API structured outputs with Pydantic

Install [`instructor[openai]`](../installation.md) and set `OPENAI_API_KEY`.
Use the same client for [Chat Completions](openai.md) and Responses.
Pass `input` and a `response_model` to `client.responses.create()`.

## Quick Start

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6.2-sol")
user = client.responses.create(
    input="Ivan is 28 years old.",
    response_model=User,
    store=False,
)
print(user)  # name='Ivan' age=28
```

The examples below reuse `User` and `client` from this example.
Use a [model available to your account](model-selection.md#openai-request-defaults).
Instructor keeps the model ID you supply.

## Response Modes

On the default client, `client.responses.create()` asks for a JSON schema
in `text.format`. The model returns structured text. Instructor validates
the final answer and skips commentary. On models that only support
function calling for extraction, Instructor requests a named function.
Parsing and retries use the submitted name, including changes made by request
hooks. A saved reply may omit the name only if it has one call and no competing
declaration. With multiple tools, a stream must identify the requested
function before Instructor accepts its argument fragments.

Existing clients configured with `Mode.RESPONSES_TOOLS` keep the function
protocol, including when called through `client.create()`.
`Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS` is an alias. Both accept a
`tools` list. Neither enables search by itself.

## Core Methods

### Basic Creation

Use `input` or `messages` for a request. Native `reasoning`, `text` and
`max_output_tokens` options take precedence over the corresponding Chat
options. Instructor supplies the response schema and preserves
`text.verbosity`. Omit reasoning settings to use the model's default.

```python
user = client.responses.create(
    input="Ivan just celebrated his 28th birthday.",
    response_model=User,
    reasoning={"effort": "medium"},
    max_output_tokens=4096,
    store=False,
)
```

Strict schemas require named fields. For a field such as `dict[str, int]`,
pass `strict=False` if the model accepts flexible schemas. This applies to
both the function and `text.format` when Instructor sends both.
Pydantic still validates the reply locally. A refusal or an incomplete response raises
`instructor.core.IncompleteOutputException`. Instructor can retry
validation failures with feedback from Pydantic.

### Create with Completion

```python
user, response = client.responses.create_with_completion(
    input="Ivan is 28 years old.",
    response_model=User,
    store=False,
)
print(response.id, response.usage)
```

An explicit Responses call follows the SDK's storage defaults unless you
set `store`. When Instructor routes a default Chat call to Responses, it
sets `store=False` unless you supply a value. Storage flags do not change
your organization's data retention policies.

For a stateful call, supply either `previous_response_id` or `conversation`.
Resend top-level `instructions` on each new call. For stateless replay, keep
complete output items, including reasoning and assistant phases. Omit
`response_model` to get a raw response, for example to submit a background
job. Retrieve a stored job with `client.responses.retrieve(response_id)`.

### Iterable Creation

Pass the element type to `create_iterable()`. It yields each complete record.

```python
profiles = client.responses.create_iterable(
    input="Ivan is 28. Noor is 31.",
    response_model=User,
    store=False,
)
for profile in profiles:
    print(profile)
```

### Partial Creation

Use `create_partial()` to display successive snapshots of one record.
Fields can be absent or unfinished. Consume the stream to completion
before treating the result as final. An interrupted text stream raises an
error even if the last snapshot looks complete.

```python
for snapshot in client.responses.create_partial(
    input="Ivan is 28.", response_model=User, store=False
):
    print(snapshot)
```

### Async calls

Await `create()`, `create_with_completion()` and `create_iterable()` on
the async Responses client. Iterate over `create_partial()` directly.

```python
import asyncio


async def extract():
    client = instructor.from_provider("openai/gpt-6.2-sol", async_client=True)
    profiles = await client.responses.create_iterable(
        input="Ivan is 28. Noor is 31.", response_model=User, store=False
    )
    return [profile async for profile in profiles]


users = asyncio.run(extract())
```

## Built-In Tools

Pass the OpenAI tools your application needs. Check model availability and
tool fees before enabling them. Instructor validates the resulting record.
Your application is responsible for executing any custom function calls.

### Web Search

```python
class Finding(BaseModel):
    summary: str
    source_urls: list[str]


finding = client.responses.create(
    input="Find the latest Python release and include the official source URL.",
    tools=[{"type": "web_search"}],
    response_model=Finding,
    store=False,
)
```

Use `create_with_completion()` and inspect the SDK output annotations when
you need the provider's citations. A URL in a generated field is unverified.

### File Search

Set `OPENAI_VECTOR_STORE_ID` to a vector store your application can access.

```python
import os

user = client.responses.create(
    input="Find Ivan's age in the account records.",
    tools=[
        {
            "type": "file_search",
            "vector_store_ids": [os.environ["OPENAI_VECTOR_STORE_ID"]],
        }
    ],
    response_model=User,
    store=False,
)
```

## Related Resources

- [OpenAI migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
- [Supported JSON schemas](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Reasoning settings](https://developers.openai.com/api/docs/guides/reasoning)
- [Web search](https://developers.openai.com/api/docs/guides/tools-web-search)
- [File search](https://developers.openai.com/api/docs/guides/tools-file-search)
- [Instructor usage and retry budgets](../concepts/usage.md)
