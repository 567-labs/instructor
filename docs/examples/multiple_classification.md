---
title: Classify text with several labels
description: Assign one or more predefined categories to a support ticket.
---

# Classify text with several labels

A locked account with a billing problem may need two labels. The
response model accepts a nonempty list of allowed labels. Install
`instructor[openai]` and set `OPENAI_API_KEY`.

```python
from typing import Literal

import instructor
from pydantic import BaseModel, Field

Topic = Literal["ACCOUNT", "BILLING", "GENERAL_QUERY"]


class MultiClassPrediction(BaseModel):
    """Select all topics that apply. Use GENERAL_QUERY if none fit."""

    labels: list[Topic] = Field(min_length=1)


client = instructor.from_provider("openai/gpt-6-luna")
prediction = client.create(
    response_model=MultiClassPrediction,
    messages=[{"role": "user", "content": "My account is locked and I need a refund."}],
)
print(sorted(set(prediction.labels)))
```

You might see `['ACCOUNT', 'BILLING']`. The last line removes duplicates
and sorts the result. For a changing list of labels, see
[classifying with user-provided tags](bulk_classification.md).
