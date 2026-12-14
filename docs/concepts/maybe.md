---
title: Nullable Responses and Missing Fields
description: Use native Python unions, constraints and dataclasses to handle incomplete evidence in Instructor.
---

# Handling missing data

Use `User | None` when an input may contain no user. Use a nullable field when a user might have no known role. Tell the model what evidence qualifies as a match.

```python
from typing import Annotated

from pydantic import BaseModel, Field

import instructor


class User(BaseModel):
    name: str
    age: Annotated[int, Field(ge=0)]
    role: str | None = None


client = instructor.from_provider("openai/gpt-6-luna")


def extract(text: str) -> User | None:
    return client.create(
        response_model=User | None,
        messages=[
            {
                "role": "system",
                "content": "Extract a person with a stated name and age. Return null if either is missing.",
            },
            {"role": "user", "content": text},
        ],
    )


person = extract("Kai repairs bicycles.")
if person is None:
    print("No complete record")
```

A validated null is a successful answer. Invalid fields still trigger validation and retries. `create_with_completion` returns the original provider response alongside the result, even when that result is `None`.

With caching enabled, matching records and null answers are revalidated on read. A cache hit returns the saved response data without emitting another provider completion event. Existing caches refill these entries the first time Instructor 2.0 reads them.

Passing just `response_model=None` disables structured extraction and returns the provider response. To validate a nullable answer, pass the union itself.

## Frozen records

A standard library dataclass also works as a response model. A record returned for the following type is an actual `Match` instance.

```python
from dataclasses import dataclass
from typing import Annotated

from pydantic import Field


@dataclass(frozen=True, slots=True)
class Match:
    phrase: str
    score: Annotated[float, Field(ge=0, le=1)]
```

Use `response_model=Match | None`. On Python 3.12 or later you can also write `type SearchResult[T] = T | None` and pass `SearchResult[Match]`.

## Existing Maybe models

`instructor.Maybe(User)` remains available for applications that use its `result`, `error` and `message` fields. Its truth value depends only on whether `result` is present. Switching to `User | None` changes the wire schema and removes those fields, so keep the helper if another system relies on them.
