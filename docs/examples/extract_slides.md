---
title: Extract competitors from presentation slides
description: Group competitors by industry and validate the slide numbers supporting each entry.
---

# Extract competitors from slides

The relevant evidence may be in a chart or next to a logo. Send the slide
images in deck order and ask for the slide numbers supporting each entry.
The validator checks those numbers against the size of the deck supplied
with this request.

Install `instructor[openai]` and set `OPENAI_API_KEY`. Put one image URL per
line in `slides.txt`, starting with slide 1. Share only decks you have
permission to send to OpenAI. The
[runnable script](https://github.com/567-labs/instructor/blob/main/examples/vision/slides.py)
prints JSON to standard output.

```sh
python examples/vision/slides.py slides.txt
```

```python
--8<-- "examples/vision/slides.py"
```

The slide count travels in [validation context](../concepts/reask_validation.md).
An out-of-range reference raises a validation error that Instructor can send
back for correction. A valid number tells you where to check the claim.
It cannot guarantee that the slide supports it.
