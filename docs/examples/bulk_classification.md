---
title: Classify a group of texts with user-provided tags
description: Return one tag ID per text and look up its name locally after validation.
---

# Bulk classification from user-provided tags

For a small group of related inputs, send the tag list once and ask
for one ID per input. The model never needs to repeat the input text
or spell out the tag names.

## Defining the structures

The validator checks that each input index appears exactly once and
each tag ID belongs to the supplied dictionary. The application uses
that dictionary to look up the name, so a valid ID cannot be paired
with another tag's name.

## Implementing the classification

Install `instructor[openai,templates]` and set `OPENAI_API_KEY`.
Use a fixed template so braces in the input text stay literal.

```python
import json

import instructor
from pydantic import BaseModel, ValidationInfo, model_validator


class Assignment(BaseModel):
    index: int
    tag_id: int


class Predictions(BaseModel):
    rows: list[Assignment]

    @model_validator(mode="after")
    def check_ids(self, info: ValidationInfo) -> "Predictions":
        if not info.context:
            raise ValueError("Supply the input count and allowed tags")
        count = info.context["count"]
        if sorted(row.index for row in self.rows) != list(range(count)):
            raise ValueError("Return every input index exactly once")
        if any(row.tag_id not in info.context["tags"] for row in self.rows):
            raise ValueError("Use only the supplied tag IDs")
        return self


def classify(texts: list[str], tags: dict[int, str]) -> list[str]:
    if not texts:
        return []
    if not tags:
        raise ValueError("Supply at least one tag")
    data = {"inputs": dict(enumerate(texts)), "tags": tags}
    client = instructor.from_provider("openai/gpt-6-luna")
    result = client.create(
        response_model=Predictions,
        context={"data": json.dumps(data), "tags": tags, "count": len(texts)},
        messages=[
            {"role": "system", "content": "Assign one tag ID to every input index."},
            {"role": "user", "content": "{{ data }}"},
        ],
    )
    by_index = {row.index: tags[row.tag_id] for row in result.rows}
    return [by_index[i] for i in range(len(texts))]


if __name__ == "__main__":
    texts = ["How can I update my address?", "I need my last invoice."]
    topics = {10: "account", 20: "billing", 30: "other"}
    print(classify(texts, topics))
```

## What happens in production?

An invalid ID or a missing row can trigger a [retry](../concepts/retrying.md)
of the entire group. A wrong but valid label still passes. Measure
accuracy with representative inputs before choosing how many to group.

Only combine records that may share context. For separate requests,
use [bounded concurrency](batch_classification_langsmith.md) or
a [batch job](../concepts/batch.md).

## Improving the model

Use specific, distinct tag names and add an `other` category when
none may apply. If the vocabulary is fixed,
[a Literal field](classification.md) can put it directly in the schema.
