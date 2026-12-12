---
title: Answer questions with source quotes
description: Validate quotations against supplied text and omit claims without a matching quote.
---

# Answer questions with source quotes

Pass the source to the model as a message and to the validator as
`context={"context": source}`. Each fact inherits `substring_quotes` from
[**CitationMixin**](../concepts/citation.md).

The mixin checks exact matches first. When a quote is close enough, the
matcher replaces it with the original text from the source. It treats
punctuation literally. The answer validator removes facts with no
non-blank matching quote. An empty answer is possible.

**A matching quote establishes where the words came from.** Check
separately that the passage supports the claim.

## Run the example

Install `instructor[openai,citations]` and set `OPENAI_API_KEY` to make
a live request. The [example](https://github.com/567-labs/instructor/blob/main/examples/citation_with_extraction/citation_fuzzy_match.py)
also works as an import without making a request.

```python
--8<-- "examples/citation_with_extraction/citation_fuzzy_match.py"
```

For a local HTTP endpoint returning positions in the original text,
see the [FastAPI example](https://github.com/567-labs/instructor/blob/main/examples/citation_with_extraction).
