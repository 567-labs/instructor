---
title: Structured data from any video or audio URL
description: Transcribe any video or podcast link with Importly, then use Instructor to pull a typed summary, topics and chapters into a Pydantic model.
---

# Structured data from any video or audio URL

The [YouTube clips example](youtube_clips.md) reads captions with `youtube_transcript_api`, which only covers YouTube and needs the video to already have captions. The [audio example](audio_extraction.md) works on a WAV file you already have on disk. This example starts from a plain URL instead: you pass a link to a video or podcast, get a transcript back, and let Instructor turn it into a typed object.

It uses [Importly](https://www.importly.io) for the transcript. You send it a media URL and it returns the text and timestamped segments, so you don't fetch the media or run speech-to-text yourself. It takes links from YouTube, TikTok, X, Vimeo, podcast feeds and [many other sites](https://www.importly.io/docs/features/supported-sites), as well as direct audio and video files, and it runs from a server, where caption libraries often get blocked. Create a key on the [API key page](https://www.importly.io/dashboard/api-key) (free to start, no card).

Install the packages:

```bash
pip install httpx instructor
```

Set your keys:

```bash
export IMPORTLY_API_KEY=your_importly_key
export OPENAI_API_KEY=your_openai_key
```

## Get a transcript from a URL

Importly starts a job and, with `"wait": true`, returns the finished transcript in the same response when it's quick. Longer or caption-less media keeps running, so poll `/transcribe/status` until it's done:

```python
import os
import time

import httpx

importly = httpx.Client(
    base_url="https://api.importly.io",
    headers={"Authorization": f"Bearer {os.environ['IMPORTLY_API_KEY']}"},
    timeout=60,
)


def transcript_for(url: str) -> str:
    """Transcribe any video or audio URL and return the plain text."""
    data = importly.post("/transcribe", json={"url": url, "wait": True}).json()["data"]
    job_id = data.get("jobId")
    while data["status"] not in ("completed", "failed"):
        time.sleep(3)
        data = importly.get("/transcribe/status", params={"id": job_id}).json()["data"]
    if data["status"] == "failed":
        raise RuntimeError(data.get("message", "transcription failed"))
    return data["result"]["text"]
```

By default Importly uses the video's own captions when there are any and built-in speech-to-text when there aren't. Pass `"mode": "ai"` to always transcribe the audio (podcasts have no captions), or `"maxCostDollars"` to cap what a long file can cost.

## Extract a typed brief with Instructor

Define the shape you want and let Instructor fill it from the transcript:

```python
from typing import List

import instructor
from pydantic import BaseModel, Field


class Chapter(BaseModel):
    title: str
    summary: str


class VideoBrief(BaseModel):
    title: str = Field(description="A short, descriptive title for the video")
    summary: str = Field(description="A few sentences on what the video covers")
    topics: List[str] = Field(description="The main topics, as short phrases")
    chapters: List[Chapter] = Field(description="The video split into a few chapters")


client = instructor.from_provider("openai/gpt-6-luna")

text = transcript_for("https://www.youtube.com/watch?v=aircAruvnKk")

brief = client.create(
    model="gpt-6-luna",
    response_model=VideoBrief,
    messages=[
        {
            "role": "user",
            "content": f"Turn this transcript into a brief.\n\n{text}",
        }
    ],
)

print(brief.model_dump_json(indent=2))
```

`brief` is a validated `VideoBrief`, so `brief.topics` and `brief.chapters` are ready to store or render. Swap in your own model to pull out whatever the app needs: action items from a meeting, a show-notes outline for a podcast, or claims to fact-check.
