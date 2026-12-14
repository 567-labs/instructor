---
title: Assign one label to a message
description: Classify a message as spam or ordinary mail with a Literal response field.
---

# Single-label classification

Install `instructor[openai]` and set `OPENAI_API_KEY`. The two
examples in the schema describe how to apply the labels.

```python
from typing import Literal

import instructor
from pydantic import BaseModel


class ClassificationResponse(BaseModel):
    """'Claim your free prize' is SPAM. 'Lunch at noon?' is NOT_SPAM."""

    label: Literal["SPAM", "NOT_SPAM"]


client = instructor.from_provider("openai/gpt-6-luna")
prediction = client.create(
    response_model=ClassificationResponse,
    messages=[{"role": "user", "content": "Can you pick up milk on your way home?"}],
)
print(prediction.label)
```

The schema constrains which labels can come back. Measure how often
the model assigns the right one before filtering messages. See
[choosing a classification schema](classification.md).
