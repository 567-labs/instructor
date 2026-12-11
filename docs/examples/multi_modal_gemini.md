---
title: Extract structured data from audio with Gemini
description: Send audio inline or reuse a file uploaded through the Google Gen AI SDK.
---

# Extract structured data from audio with Gemini

Install `instructor[google-genai]` and set `GOOGLE_API_KEY`. Use a recording you
have permission to share. Both examples send audio to the Gemini API.

## Inline audio

Place a short MP3 file in the working directory. Instructor detects the media
type and converts the file into a native Google content part.

```python
import instructor
from pydantic import BaseModel


class Recording(BaseModel):
    transcript: str
    summary: str


client = instructor.from_provider("google/gemini-3.8-flash", mode=instructor.Mode.JSON)
reply = client.create(
    response_model=Recording,
    messages=[
        {
            "role": "user",
            "content": [
                "Transcribe and summarize this clip.",
                instructor.Audio.from_path("clip.mp3"),
            ],
        }
    ],
)
print(reply.summary)
```

## Reuse an uploaded file

For a larger recording, use the [Gemini Files API](https://ai.google.dev/gemini-api/docs/files).
Upload it once and use its URI in later requests while it remains available.
If processing takes time, check the file's state with `sdk.files.get(name=file.name)`
before sending it to the model.

```python
import instructor
from google import genai
from google.genai import types
from pydantic import BaseModel


class Summary(BaseModel):
    topic: str
    key_points: list[str]


with genai.Client() as sdk:
    file = sdk.files.upload(file="recording.mp3")
    if not file.uri or not file.mime_type:
        raise ValueError("The uploaded file has no URI or MIME type")
    audio = types.Part.from_uri(file_uri=file.uri, mime_type=file.mime_type)
    client = instructor.from_genai(
        sdk, model="gemini-3.8-flash", mode=instructor.Mode.JSON
    )
    result = client.create(
        response_model=Summary,
        messages=[{"role": "user", "content": ["Summarize this recording.", audio]}],
    )
    print(result.key_points)
```

See the [SDK examples](../integrations/genai.md) for native messages and
[Vertex AI](../integrations/vertex.md) for project-based authentication.
