---
title: Extract structured information from audio
description: Send audio to OpenAI and extract speech into typed fields.
---

# Extract a name and age from speech

Install `instructor[openai]` and set `OPENAI_API_KEY` for a project with
access to [GPT Audio 1.5](https://developers.openai.com/api/docs/models/gpt-audio-1.5).
The script reads the accompanying WAV file and sends the audio once per
attempt. Use a recording you have permission to share.

```python
--8<-- "examples/openai-audio/run.py"
```

`Audio.from_path` reads and encodes the recording. The example requests
text output and allows either extracted field to be missing. See
[audio input](../concepts/multimodal.md) for other supported sources.
