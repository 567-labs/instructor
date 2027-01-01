---
title: Streaming Basics with Instructor
description: Learn how to use streaming to receive partial structured responses from LLMs as they are generated.
---

# Streaming Basics

Streaming allows you to receive parts of a structured response as they're generated, rather than waiting for the complete response.

## Why Use Streaming?

Streaming offers several benefits:

1. **Faster Perceived Response**: Users see results immediately
2. **Progressive UI Updates**: Update your interface as data arrives
3. **Processing While Generating**: Start using data before the complete response is ready

```
Without Streaming:
┌─────────┐             ┌─────────────────────┐
│ Request │─── Wait ───>│ Complete Response   │
└─────────┘             └─────────────────────┘

With Streaming:
┌─────────┐    ┌───────┐    ┌───────┐    ┌───────┐
│ Request │───>│Part 1 │───>│Part 2 │───>│Part 3 │─── ...
└─────────┘    └───────┘    └───────┘    └───────┘
```

## Simple Example

Here's how to stream a structured response:

```python
import instructor
from pydantic import BaseModel
# Define your data structure
class UserProfile(BaseModel):
    name: str
    bio: str
    interests: list[str]

# Set up client
client = instructor.from_provider("openai/gpt-6-luna")

# Stream partial model responses
for partial in client.create_partial(
    model="gpt-6-luna",
    messages=[
        {"role": "user", "content": "Generate a profile for Alex Chen"}
    ],
    response_model=UserProfile
):
    # Print each update as it arrives
    print("\nUpdate received:")

    # Access available fields
    if getattr(partial, "name", None) is not None:
        print(f"Name: {partial.name}")

    if getattr(partial, "bio", None) is not None:
        print(f"Bio: {partial.bio[:30]}...")

    if getattr(partial, "interests", None) is not None:
        print(f"Interests: {', '.join(partial.interests)}")
```

## How Streaming Works

When streaming with Instructor:

1. Use `create_partial()` to receive partial model responses.
2. The method returns an iterator of partial responses.
3. Each partial contains fields with values received so far, which may still be incomplete.
4. Check whether a field has a non-`None` value using `getattr()`.
5. The final iteration contains the complete response.

## Progress Tracking Example

Here's a simple way to track progress:

```python
import instructor
from pydantic import BaseModel
client = instructor.from_provider("openai/gpt-6-luna")

class Report(BaseModel):
    title: str
    summary: str
    conclusion: str

# Track available fields
available = set()
total_fields = 3  # Number of fields in our model

for partial in client.create_partial(
    model="gpt-6-luna",
    messages=[
        {"role": "user", "content": "Generate a report on climate change"}
    ],
    response_model=Report
):
    # Check which fields are available
    for field in ["title", "summary", "conclusion"]:
        if getattr(partial, field, None) is not None and field not in available:
            available.add(field)
            percent = (len(available) / total_fields) * 100
            print(f"Received: {field} - {percent:.0f}% of fields available")
```

## Next Steps

- Explore [Streaming Lists](lists.md) for handling collections
- Learn about [Validation with Streaming](../validation/basics.md)
- Learn more about [Partial Streaming](../../concepts/partial.md).
