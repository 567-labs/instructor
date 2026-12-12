---
title: Draft advertising copy from product images
description: Extract visible product features once and review a separate draft for each item.
---

# Draft copy from product images

A photo can show a product's color. It usually cannot establish its warranty
or battery life. This example separates the visible features from the draft
so you can review each claim against the image and your product catalog.

Install `instructor[openai]` and set `OPENAI_API_KEY`. Put one image URL per
line in `products.txt`. Only include images you are authorized to send.
The [script](https://github.com/567-labs/instructor/blob/main/examples/vision/image_to_ad_copy.py)
prints the drafts and leaves your input file unchanged.

```sh
python examples/vision/image_to_ad_copy.py products.txt
```

```python
--8<-- "examples/vision/image_to_ad_copy.py"
```

The first request includes all the images. Each additional request contains
only the structured facts about one product. An empty product list needs
no follow-up request. The product name is paired with the draft in Python
so a second model response cannot relabel it.

For a workflow that requires citations, see [product facts with
provenance](product_fact_provenance.md).
