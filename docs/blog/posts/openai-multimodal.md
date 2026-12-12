---
authors:
  - jxnl
categories:
  - OpenAI
  - Audio
comments: true
date: 2024-10-17
description: Extract typed fields from a recording with an audio-capable Chat Completions model.
draft: false
tags:
  - OpenAI
  - Audio Processing
  - API
  - Machine Learning
---

# Audio Support in OpenAI's Chat Completions API

A text response can describe or extract facts from a recording.
Choose a model that supports audio input and tool calls.
Specifying the model once helps keep the request on the intended
endpoint.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Practical example

Install `instructor[openai]` and set `OPENAI_API_KEY`. The updated
[example](../../examples/audio_extraction.md) uses GPT Audio 1.5 with
a WAV file bundled in the repository. Send recordings only when you
have permission to share them.

```python
--8<-- "examples/openai-audio/run.py"
```

## Considerations

The model returns text, so the request does not need a voice or an
audio output format. When details are missing, the schema allows
`None`. Verify extracted names and numbers against the source.

See [multimodal input](../../concepts/multimodal.md) for supported
sources and [Google audio extraction](../../examples/multi_modal_gemini.md)
for the equivalent Gemini workflow.
