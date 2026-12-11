---
title: Streaming Basics with Instructor
description: Learn how to use streaming to receive partial structured responses from LLMs as they are generated.
---

# Streaming Basics

Streaming allows you to receive parts of a structured response as they're generated, rather than waiting for the complete response.

## Why Use Streaming?

Streaming offers several benefits:

1. **Earlier previews** when the provider sends partial content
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

# Enable streaming
for partial in client.create_partial(
    messages=[{"role": "user", "content": "Generate a profile for Alex Chen"}],
    response_model=UserProfile,
):
    # Print each update as it arrives
    print("\nUpdate received:")

    # Access available fields
    if partial.name:
        print(f"Name: {partial.name}")
    if partial.bio:
        print(f"Bio: {partial.bio[:30]}...")
    if partial.interests:
        print(f"Interests: {', '.join(partial.interests)}")
```

## How Streaming Works

`create_partial` yields snapshots of one record. Missing fields can be `None` or take their defaults. Strings can grow as more text arrives. Use these values for previews and handle validation or interruption errors during iteration. See [partial responses](../../concepts/partial.md) for mode-specific behavior.

## Progress Tracking Example

Reuse the client to count fields that have appeared. The count measures presence only. Even after all fields appear, their values can still change.

```python
class Report(BaseModel):
    title: str
    summary: str
    conclusion: str


seen: set[str] = set()
for draft in client.create_partial(
    messages=[{"role": "user", "content": "Write a brief report on climate change."}],
    response_model=Report,
):
    for field in Report.model_fields:
        if getattr(draft, field) is not None and field not in seen:
            seen.add(field)
            print(f"{field} appeared ({len(seen)}/{len(Report.model_fields)})")
```

## Next Steps

- Explore [Streaming Lists](lists.md) for handling collections
- Learn about [handling interrupted streams](../../concepts/retrying.md#provider-stops)
