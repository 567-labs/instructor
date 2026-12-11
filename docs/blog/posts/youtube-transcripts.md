---
authors:
- jxnl
categories:
- Data Processing
comments: true
date: 2024-07-11
description: Learn how to extract and summarize YouTube video transcripts into chapters
  using Python and Pydantic for versatile applications.
draft: false
slug: youtube-transcripts
tags:
- YouTube
- transcripts
- Pydantic
- Python
- Data Processing
---

# Analyzing Youtube Transcripts with Instructor

## Extracting Chapter Information

!!! info "Code Snippets"

    As always, the code is readily available in our `examples/youtube` folder in our repo for your reference in the `run.py` file.

In this post, we'll show you how to summarise Youtube video transcripts into distinct chapters using `instructor` before exploring some ways you can adapt the code to different applications.

By the end of this article, you'll be able to build an application as per the video below.

![](../../img/youtube.gif)

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

Install the OpenAI extra, the transcript client and Rich. Set
`OPENAI_API_KEY` and choose a video with captions you have permission
to send to the API.

```bash
pip install "instructor[openai]" "youtube-transcript-api>=1" rich
```

The example reads a YouTube video ID, fetches the captions and joins
their start times to the original text. Run this from the repository
root to print partial results. The [full script](https://github.com/567-labs/instructor/blob/main/examples/youtube/run.py)
shows them in a live terminal table.

```python
from openai import OpenAI

from examples.youtube.run import extract_chapters, get_youtube_transcript

transcript = get_youtube_transcript(input("Video ID: ").strip())
if transcript:
    with OpenAI() as sdk:
        for snapshot in extract_chapters(transcript, sdk):
            print(snapshot)
```

The model estimates chapter boundaries. To look up exact timestamps
from the captions, see [finding clip boundaries](../../examples/youtube_clips.md).
Split transcripts that exceed your model's input limit.

## Alternative Ideas

Now that we've seen a complete example of chapter extraction, let's explore some alternative ideas using different Pydantic models. These models can be used to adapt our YouTube transcript analysis for various applications.

### 1. Study Notes Generator

```python
from pydantic import BaseModel, Field
from typing import List


class Concept(BaseModel):
    term: str = Field(..., description="A key term or concept mentioned in the video")
    definition: str = Field(
        ..., description="A brief definition or explanation of the term"
    )


class StudyNote(BaseModel):
    timestamp: float = Field(
        ..., description="The timestamp where this note starts in the video"
    )
    topic: str = Field(..., description="The main topic being discussed at this point")
    key_points: List[str] = Field(..., description="A list of key points discussed")
    concepts: List[Concept] = Field(
        ..., description="Important concepts mentioned in this section"
    )
```

This model structures the video content into clear topics, key points, and important concepts, making it ideal for revision and study purposes.

### 2. Content Summarization

```python
from pydantic import BaseModel, Field
from typing import List


class ContentSummary(BaseModel):
    title: str = Field(..., description="The title of the video")
    duration: float = Field(
        ..., description="The total duration of the video in seconds"
    )
    main_topics: List[str] = Field(
        ..., description="A list of main topics covered in the video"
    )
    key_takeaways: List[str] = Field(
        ..., description="The most important points from the entire video"
    )
    target_audience: str = Field(
        ..., description="The intended audience for this content"
    )
```

This model provides a high-level overview of the entire video, perfect for quick content analysis or deciding whether a video is worth watching in full.

### 3. Quiz Generator

```python
from pydantic import BaseModel, Field
from typing import List


class QuizQuestion(BaseModel):
    question: str = Field(..., description="The quiz question")
    options: List[str] = Field(
        ..., min_items=2, max_items=4, description="Possible answers to the question"
    )
    correct_answer: int = Field(
        ...,
        ge=0,
        lt=4,
        description="The index of the correct answer in the options list",
    )
    explanation: str = Field(
        ..., description="An explanation of why the correct answer is correct"
    )


class VideoQuiz(BaseModel):
    title: str = Field(
        ..., description="The title of the quiz, based on the video content"
    )
    questions: List[QuizQuestion] = Field(
        ...,
        min_items=5,
        max_items=20,
        description="A list of quiz questions based on the video content",
    )
```

This model transforms video content into an interactive quiz, perfect for testing comprehension or creating engaging content for social media.

To use these alternative models, you would replace the `Chapter` model in our original code with one of these alternatives and adjust the system prompt in the `extract_chapters` function accordingly.

## Conclusion

The power of this approach lies in its flexibility. By defining the result of our function calls as Pydantic Models, we're able to quickly adapt code for a wide variety of applications whether it be generating quizzes, creating study materials or just optimizing for simple SEO.