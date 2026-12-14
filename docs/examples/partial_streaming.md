---
title: Show a record while it is being generated
description: Stream provisional snapshots of a Pydantic response model and close the stream after use.
---

# Streaming partial responses

Use `create_partial` to show a form or a preview as it fills in.
Install `instructor[openai]` and set `OPENAI_API_KEY`.

```python
from contextlib import closing

import instructor
from pydantic import BaseModel


class Meeting(BaseModel):
    place: str
    participants: list[str]


client = instructor.from_provider("openai/gpt-6-luna")
updates = client.create_partial(
    response_model=Meeting,
    messages=[{"role": "user", "content": "Mina and Omar will meet in Oslo."}],
)
with closing(updates):
    for meeting in updates:
        print(meeting.model_dump(exclude_none=True))
```

Fields can be absent or change while more text arrives. Treat each
snapshot as provisional. To act on a single complete record, call
`create`. For a stream of validated records, use
[`create_iterable`](../concepts/iterable.md).

See the [partial streaming guide](../concepts/partial.md) for snapshot
frequency, async iteration and incomplete output.
