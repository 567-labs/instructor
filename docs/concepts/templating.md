---
title: Prompt templates and validation context
description: Render a reusable Jinja template and pass the same request context to Pydantic validators.
---

# Prompt Templating

Install `instructor[openai,templates]` for these examples and set
`OPENAI_API_KEY`. For another provider, choose its
[SDK extra](../installation.md) alongside `templates`. Plain Pydantic
validation context works without Jinja.

## Context is available to the templating engine

Pass a nonempty `context` dictionary to render template expressions
in message text. Keep the template fixed and pass changing text as data.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
messages: list[instructor.Message] = [{"role": "user", "content": "{{ biography }}"}]
user = client.create(
    messages=messages,
    response_model=User,
    context={"biography": "John is 30 years old."},
)
print(user.name, user.age)
```

You can reuse the same `messages`. Each call renders the template afresh.
If you set a default `context` on the client, a per-call dictionary replaces it.
Omit it or pass `None` to keep the default. Pass `{}` to skip rendering.
An undefined variable raises an error when rendering is enabled.

### Context is available to Pydantic validators

A field or model validator can read `ValidationInfo.context`. This lets
you check an answer against the same source the provider received.
See [validating an exact quotation](reask_validation.md#using-context-for-dynamic-validation).

### Jinja Syntax

Use a loop to include a variable number of references. Keep the
reference text and question in the context.

```python
import instructor
from pydantic import BaseModel


class Answer(BaseModel):
    text: str
    source_ids: list[int]


template = """
Answer using only these sources and return the IDs you used.
{% for source in sources %}
[{{ source.id }}] {{ source.text }}
{% endfor %}
{{ question }}
"""

client = instructor.from_provider("openai/gpt-6-luna")
answer = client.create(
    response_model=Answer,
    messages=[{"role": "user", "content": template}],
    context={
        "sources": [
            {"id": 1, "text": "Membership renews every year."},
            {"id": 2, "text": "Renewal costs $20."},
        ],
        "question": "How often does membership renew?",
    },
)
```

## Security

Instructor uses Jinja's
[SandboxedEnvironment](https://jinja.palletsprojects.com/en/stable/sandbox/#security-considerations).
Use templates you control. Exposing objects with callable methods or
allowing untrusted users to supply template code can expose data or
consume excessive resources. A sandbox cannot prevent a model from
following misleading instructions in the rendered text.

### Working with Secrets

Values interpolated into a prompt are sent to the provider. Calling
`SecretStr.get_secret_value()` in a template reveals the plaintext.
Keep secrets out of the prompt and check what your hooks and logs record.

[Decision mode](decisions.md) has its own rules for sending context.
Review the selected route before including private validation data.
