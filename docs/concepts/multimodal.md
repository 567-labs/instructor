---
title: Images, PDFs and audio
description: Send media alongside text, select a compatible provider and reuse files without unnecessary downloads.
---

# Multimodal

Put an `Image`, `PDF` or `Audio` object next to your instructions in the
message's `content` list. Instructor translates it to the selected API's
format. Check that the [model and endpoint](../integrations/model-selection.md)
support the input type and the requested output mode.

The local examples use files in the repository's
[`tests/assets` directory](https://github.com/567-labs/instructor/tree/main/tests/assets).
Run them from the repository root or substitute your own paths.
Install `instructor[openai]` and set `OPENAI_API_KEY` for the two OpenAI examples.

## Image

```python
import instructor
from pydantic import BaseModel


class Scene(BaseModel):
    objects: list[str]


image = instructor.Image.from_path("tests/assets/image.jpg")
client = instructor.from_provider("openai/gpt-6-luna")
scene = client.create(
    response_model=Scene,
    messages=[{"role": "user", "content": ["List the visible objects.", image]}],
)
```

Local image formats include JPEG, PNG, GIF and WebP. Individual models
may impose further limits on dimensions, size or format.

### Choose a source

All three media classes accept the following inputs.

| Constructor | Input |
| --- | --- |
| `from_path(path)` | A local file |
| `from_base64(data_uri)` | A data URI with the MIME type and base64 payload |
| `from_url(url)` | An HTTP or HTTPS URL |
| `from_gs_url(uri)` | A publicly readable Google Cloud Storage object |
| `autodetect(source)` | A trusted input whose source type can vary |

Install the `media` extra when Instructor must download a file or check a
remote content type. For example, use `instructor[openai,media]`. For
local files, prefer `from_path()` to avoid remote lookups.

OpenAI can receive image URLs directly. Instructor downloads remote PDFs
for OpenAI, while Anthropic can receive a PDF URL. A signed URL may reveal
credentials to the provider. Keep URLs, files and logs private as needed.

!!! warning "Use explicit inputs for untrusted text"

    With `autodetect_images=True`, strings that look like paths or URLs can
    cause file reads or network requests. Validate the source first and pass
    an explicit media object if the surrounding text comes from a user.

### Google Cloud Storage support

`from_gs_url("gs://bucket/object")` fetches the object over HTTPS. This
helper uses public access. For a private object, read it with your
application's credentials and pass the data or a local path. Keep the
object private.

## Audio

OpenAI Chat Completions accepts WAV or MP3 inputs with a compatible audio
model. Set `modalities=["text"]` for a text result. Instructor's OpenAI
Responses adapter rejects audio input. Google GenAI can include audio as
inline bytes. See the [complete audio extraction example](../examples/audio_extraction.md).

## PDF

```python
from decimal import Decimal

import instructor
from pydantic import BaseModel


class Invoice(BaseModel):
    total: Decimal
    items: list[str]


pdf = instructor.PDF.from_path("tests/assets/invoice.pdf")
client = instructor.from_provider("openai/gpt-6-luna")
invoice = client.create(
    response_model=Invoice,
    messages=[{"role": "user", "content": ["Extract the total and item names.", pdf]}],
)
```

Check provider limits for file size and page count. A large document may
increase input token use, including on validation retries.

### Caching

To mark a stable file as an Anthropic [prompt cache](prompt_caching.md)
breakpoint, use these variants in the same `content` list. Put any
changing question after the cached block.

```python
from instructor import ImageWithCacheControl, PDFWithCacheControl

pdf = PDFWithCacheControl.from_path("tests/assets/invoice.pdf")
image = ImageWithCacheControl.from_image_params(
    {
        "type": "image",
        "source": "tests/assets/image.jpg",
        "cache_control": {"type": "ephemeral"},
    }
)
```

Use `create_with_completion()` to check cache-write and cache-read counts.
For repeated identical extractions, consider a [response cache](caching.md).
Request preparation can still fetch remote media even on a response-cache
hit.

### Using files

For repeated use with the Gemini Files API, install
`instructor[google-genai]` and configure Google credentials. Pass
`instructor.PDFWithGenaiFile.from_existing_genai_file(file_name)` for a
previously uploaded, active file.

`PDFWithGenaiFile.from_new_genai_file(path)` uploads a local PDF and polls
until it is active. Its `retry_delay` and `max_retries` settings control
**polling**, separately from extraction retries. A polling timeout can
leave an upload pending. Check its state before uploading again. Both
helpers open their own Google SDK client, so check which account your
environment selects. See the [Google GenAI integration](../integrations/genai.md).
