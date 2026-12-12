---
authors:
  - ivanleomk
categories:
  - Gemini
  - Multimodal
comments: true
date: 2024-10-23
description: Extract place names and timestamps from a short video with the Google Gen AI SDK.
draft: false
tags:
  - Gemini
  - Multimodal AI
  - Travel Recommendations
  - Pydantic
  - Python
---

# Structured Outputs with Multimodal Gemini

For a travel video, a list of destinations is more useful if you can
return to the moment each place appeared. Ask Gemini for names and
timestamps in one structured request. This example grew out of work
with [Kino.ai](https://kino.ai) on search for filmmakers.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Setting up the environment

Install `instructor[google-genai]` and set `GOOGLE_API_KEY`. Use a short
MP4 called `travel.mp4` that you have permission to send to Google.

## Uploading and processing the video

For a small clip, send its bytes inline as a Google content part.
For a larger video, follow [Google's file upload guidance](https://ai.google.dev/gemini-api/docs/video-understanding)
and wait for the uploaded file to become active before using its URI.

```python
from pathlib import Path

import instructor
from google.genai import types
from pydantic import BaseModel, Field


class Place(BaseModel):
    name: str
    seconds: int = Field(ge=0)


class Recommendations(BaseModel):
    places: list[Place]


clip = types.Part.from_bytes(
    data=Path("travel.mp4").read_bytes(),
    mime_type="video/mp4",
)
client = instructor.from_provider("google/gemini-3.8-flash")
result = client.create(
    response_model=Recommendations,
    messages=[
        {
            "role": "user",
            "content": [
                "List recommended places and when each first appears in seconds.",
                clip,
            ],
        }
    ],
)
for place in result.places:
    print(place.name, place.seconds)
```

The schema requires a nonnegative time. Review each location and
timestamp in the source clip. For long videos, track the starting
offset of each segment so you can convert local timestamps back to
video time.

See [working with audio files](../../examples/multi_modal_gemini.md) and
[summarizing a PDF](chat-with-your-pdf-with-gemini.md).
