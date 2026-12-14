---
title: Choose a response type for text classification
description: Decide whether a record needs one label, several labels or a category from a user-supplied list.
---

# Text classification with Instructor

Start with the decision your application needs to make. If you only
need a label, return only the label. For human review, you might also
ask for a short [quote from the input](exact_citations.md).

## Single-label classification

Use `Literal` for a small fixed vocabulary. An enum works well when
your application already defines the labels. Both let Pydantic reject
an unexpected value.

```python
from typing import Literal

from pydantic import BaseModel

Topic = Literal["account", "billing", "other"]


class Ticket(BaseModel):
    topic: Topic


class MultiTopicTicket(BaseModel):
    topics: list[Topic]
```

With `response_model=Ticket`, the result has exactly one topic. Include
an option such as `"other"` when none of the known categories might
fit. See the [single-label example](single_classification.md) for a
complete model request.

## Multi-label classification

Use `response_model=MultiTopicTicket` if several topics can apply.
An empty list is valid. Add a length constraint if at least one match
is required. See the [multi-label example](multiple_classification.md).

### Testing and evaluation

An allowed label can still be wrong. Check classifications against
examples labeled by people, including ambiguous inputs and messages
that fit none of the categories. For overlapping topics, compare sets
of labels so their order doesn't affect the result.

For categories that change per request, [validate IDs against the
supplied list](bulk_classification.md). Use
[concurrent requests](batch_classification_langsmith.md) when documents
must be classified separately.
