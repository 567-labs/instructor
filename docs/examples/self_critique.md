---
title: Retry a reply with semantic validation
description: Check the tone of a proposed reply, return feedback to the writer and limit how many times it can revise the answer.
---

# Self-correction with `llm_validator`

A support team wants its replies to acknowledge the customer's
problem and avoid blame. Pydantic can check the length of a reply.
An additional model request can judge its tone.

## Adding custom validation

Install `instructor[openai]` and set `OPENAI_API_KEY`. This example
uses one client for both tasks. The validator inherits the model
selected on the client.

```python
from typing import Annotated

import instructor
from pydantic import AfterValidator, BaseModel, Field

client = instructor.from_provider("openai/gpt-6-luna")
rule = "Acknowledge the customer's problem without assigning blame."
check_tone = instructor.llm_validator(rule, client=client)


class Reply(BaseModel):
    text: Annotated[
        str, Field(min_length=10, max_length=400), AfterValidator(check_tone)
    ]


reply = client.create(
    messages=[
        {"role": "system", "content": "Write a short support reply. " + rule},
        {"role": "user", "content": "I saved my work but the new draft is missing."},
    ],
    response_model=Reply,
    max_retries=1,
)
print(reply.text)
```

## Retrying with corrections

Pydantic checks the length first. If that passes, the validator sends
the rule and candidate to the model. A rejection raises a validation
error. Instructor can send the reason back to the writer for one
more attempt. The revised reply has to pass both checks.

The default `allow_override=False` keeps the validator from replacing
the text itself. A tone judgment can be wrong. Check important replies
before sending them.

A successful first attempt usually makes two requests. Revisions and
SDK retries can add more. Each validation may transmit the candidate
and rule to the provider. See [semantic validation](../concepts/semantic_validation.md)
and [retry limits](../concepts/retrying.md).
