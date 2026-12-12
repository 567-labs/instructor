---
authors:
- jxnl
categories:
- OpenAI
comments: true
date: 2024-04-01
description: 'Introducing instructor 1.0.0: Simplified API for OpenAI with improved
  typing support, validation, and streamlined usability.'
draft: false
slug: announce-instructor-v1
tags:
- API Development
- OpenAI
- Data Validation
- Python
- LLM Techniques
---

# Announcing instructor=1.0.0

Instructor 1.0 introduced typed clients. The release retained
`response_model` and added methods for streaming and for inspecting the
original completion. The [2.0 migration guide](../../concepts/migration.md)
covers current installation and API changes.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Growth

Over the past 10 months, we've enjoyed healthy growth with over 4000+ github stars and 100+ contributors, and more importantly, 120k monthly downloads, and 20k unique monthly visitors with 500k requests per month to our docs

![downloads](./img/downloads.png)

## What's new?

The 1.0 release introduced `from_openai` as a typed alternative to
patching an SDK client in place. Values such as `model` passed to
the wrapper become request defaults.

## No new Standards

You can still use an OpenAI client that you configured yourself. This
example uses the current SDK. Install `instructor[openai]` and set
`OPENAI_API_KEY`.

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


with OpenAI() as sdk:
    client = instructor.from_openai(sdk, model="gpt-6-luna")
    user = client.create(
        response_model=User,
        messages=[{"role": "user", "content": "Jason is 25 years old"}],
    )
    print(user.name)
```

In 2.0, you can also [select a provider and model](../../concepts/from_provider.md)
with a single string.

## Type inference {#type-are-inferred-correctly}

### Calling `create`

Passing `User` as the response model gives the result the type `User`.

![type](./img/type.png)

### Handling async {#handling-async-await-create}

With an [async client](../../concepts/from_provider.md#async-clients), await
`client.create(...)` to obtain the validated object.

![async](./img/async_type.png)

### Returning the original completion {#returning-the-original-completion-create_with_completion}

`client.create_with_completion(...)` returns a pair containing the
validated object and the SDK response.

![with_completion](./img/with_completion.png)

### Streaming partial objects {#streaming-partial-objects-create_partial}

Use [`create_partial`](../../concepts/partial.md) for a preview of a
single object as its fields arrive. Fields can be absent or incomplete
in an early snapshot.

![generator](./img/generator.png)

### Streaming iterables {#streaming-iterables-create_iterable}

Pass the item type to [`create_iterable`](../../concepts/iterable.md)
to receive records one by one.

![iterable](./img/iterable.png)

## Validation and Error Handling

A validator can read application data from `info.context` when you
pass a dictionary as `context`. See [retry limits](../../concepts/retrying.md)
and [validation feedback](../../concepts/reask_validation.md).

## Support in multiple languages

While each flavor is different the core philosophy is the same. Keeping it as close as possible to the common api allows us to support all the same features in all the same languages by hooking into each libraries's popular validation libraries.

Check out:

- [JavaScript](https://github.com/instructor-ai/instructor-js)
- [Elixir](https://github.com/instructor-ai/instructor-elixir)
- [PHP](https://github.com/cognesy/instructor-php)

If you're interested in contributing, check out the [contributing guide](../../contributing.md), and you want to create instructor in your language, let [me](https://twitter.com/jxnlco) know and I can help with promotion and connecting all the docs!
