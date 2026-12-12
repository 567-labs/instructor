---
title: Find clip boundaries in a YouTube transcript
description: Stream validated clip suggestions and look up their timestamps in the original captions.
---

# Find clip boundaries in a YouTube transcript

The model chooses the first and last caption of each clip. Instructor validates
their indices, and your application looks up the times in the original
transcript. This returns suggestions without editing or downloading a video.

```bash
uv add "instructor[openai]" "youtube-transcript-api>=1"
```

Set `OPENAI_API_KEY` and use a video ID with accessible captions. The example
sends the transcript to OpenAI. Use a transcript you have permission to share
and split long transcripts before they exceed the model's input limit.

```python
import instructor
from openai import OpenAI
from pydantic import BaseModel, ValidationInfo, model_validator
from youtube_transcript_api import YouTubeTranscriptApi


class Clip(BaseModel):
    title: str
    first: int
    last: int

    @model_validator(mode="after")
    def check_range(self, info: ValidationInfo):
        count = (info.context or {}).get("count", 0)
        if not 0 <= self.first <= self.last < count:
            raise ValueError("Choose ordered indices from the supplied captions")
        return self


def suggest_clips(video_id: str) -> None:
    captions = list(YouTubeTranscriptApi().fetch(video_id))
    if not captions:
        return
    lines = "\n".join(f"{i}. {part.text}" for i, part in enumerate(captions))
    with OpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        clips = client.create_iterable(
            response_model=Clip,
            context={"count": len(captions)},
            messages=[
                {
                    "role": "system",
                    "content": "Suggest clips. Give each a title and inclusive caption indices.",
                },
                {"role": "user", "content": lines},
            ],
        )
        for clip in clips:
            start = captions[clip.first].start
            last = captions[clip.last]
            print(clip.title, start, last.start + last.duration)


if __name__ == "__main__":
    suggest_clips(input("YouTube video ID: ").strip())
```

For each item, `create_iterable` yields a validated model. See
[streaming iterables](../concepts/iterable.md) for incomplete streams.
