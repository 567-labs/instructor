---
title: Split a search request into queries
description: Ask for typed search suggestions and inspect them before sending them to a search service.
---

# Segmenting search queries

A request can mention several things to look up. Return a list of
queries, each with a category that your application recognizes.

## Structure of the data

Install `instructor[openai]` and set `OPENAI_API_KEY`.

```python
from typing import Literal

import instructor
from pydantic import BaseModel


class Search(BaseModel):
    query: str
    type: Literal["web", "image", "video"]


client = instructor.from_provider("openai/gpt-6-luna")
searches = client.create(
    response_model=list[Search],
    messages=[
        {"role": "system", "content": "Split the request into individual searches."},
        {"role": "user", "content": "Find a picture of a cat and a video of a dog."},
    ],
)
for search in searches:
    print(search.type, search.query)
```

This produces suggestions only. Review them before sending queries
to an external search service. See [returning lists](../concepts/lists.md).
