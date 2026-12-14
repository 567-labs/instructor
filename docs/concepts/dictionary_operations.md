---
title: Request dictionaries
description: See which history Instructor reads and which parts of a request it copies for a retry.
---

# Request dictionaries

Instructor looks for conversation history in `messages`, `contents`, then
`chat_history`. The first key present wins, even when its value is empty.
An empty prompt must never pick up an unrelated conversation.

```python
from instructor.core.retry import extract_messages

request = {"messages": [], "contents": ["older prompt"]}
assert extract_messages(request) == []
assert extract_messages({"contents": ["current prompt"]}) == ["current prompt"]
```

## Validation retries

Instructor looks up the correction handler by provider and mode. It gives the
handler a new request dictionary, copies the message lists and their editable
text blocks, and preserves opaque SDK objects such as signed response parts.
Treat those objects and other nested options as read-only.

```python
from instructor import Mode, Provider
from instructor.processing import handle_reask_kwargs

messages = [{"role": "user", "content": "Extract the invoice total."}]
retry = handle_reask_kwargs(
    kwargs={"messages": messages},
    provider=Provider.OPENAI,
    mode=Mode.TOOLS,
    response=None,
    exception=ValueError("The total is missing"),
)

assert len(messages) == 1
assert len(retry["messages"]) > 1
assert retry["messages"][0] == messages[0]
```

See [validation](validation.md) and [response models](models.md) for the
user-facing APIs.
