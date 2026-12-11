---
title: Validate a field with OpenAI moderation
description: Use an existing OpenAI client with a Pydantic validator that rejects flagged text.
---

# OpenAI moderation

`instructor.openai_moderation` calls the
[OpenAI moderation endpoint](https://developers.openai.com/api/docs/guides/moderation).
It accepts the synchronous OpenAI SDK client directly.

## Incorporating OpenAI moderation validator

Install `instructor[openai]` and set `OPENAI_API_KEY`. Each field
validation sends the text to OpenAI. This example makes no generation
request.

```python
from typing import Annotated

from instructor import openai_moderation
from openai import OpenAI
from pydantic import AfterValidator, BaseModel, ValidationError

with OpenAI() as sdk:

    class Submission(BaseModel):
        message: Annotated[str, AfterValidator(openai_moderation(client=sdk))]

    try:
        Submission(message="Can you tell me when the library opens?")
    except ValidationError:
        print("Review required")
    else:
        print("No categories flagged")
```

Use the model while the SDK client is open. If a category is flagged,
the validation error can include the input text. Avoid logging the
exception when the input is sensitive. Handle transport errors
separately so an unavailable service cannot be mistaken for a pass.
`openai_moderation` checks the categories returned by the service.
Apply your application's own review and access policies as well.
