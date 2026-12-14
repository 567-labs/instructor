---
title: Segment a document without regenerating its text
description: Use Cohere to choose inclusive line ranges and validate that each source line belongs to exactly one section.
---

# Document segmentation

Ask the model for section titles and line numbers. Reconstruct the text
locally so the model cannot change a word of the original.

## Defining the data structures

Both indices are **zero-based and inclusive**. A section with indices
`0, 0` contains the first line. The validator checks that the sections
cover the entire document in order, without gaps or overlaps.

## Document preprocessing

Split at each newline and keep blank lines, including a final empty line.
Pass the line count as [validation context](../concepts/validation.md).
A fixed template inserts the document as data, so braces in the source
stay literal. An empty document needs no model request.

## Segmentation

Install `instructor[cohere,templates]` and set `CO_API_KEY`. The [Cohere
client](../integrations/cohere.md) sends the numbered document to the
model. Use a document you have permission to share.

```python
import instructor
from pydantic import BaseModel, ValidationInfo, model_validator


class Section(BaseModel):
    title: str
    start_index: int
    end_index: int

    def text(self, lines: list[str]) -> str:
        return "\n".join(lines[self.start_index : self.end_index + 1])


class StructuredDocument(BaseModel):
    sections: list[Section]

    @model_validator(mode="after")
    def check_coverage(self, info: ValidationInfo) -> "StructuredDocument":
        start = 0
        for section in self.sections:
            if section.start_index != start or section.end_index < start:
                raise ValueError(f"Expected a section beginning at line {start}")
            start = section.end_index + 1
        if not info.context or start != info.context.get("count"):
            raise ValueError("Cover every line exactly once, including the last")
        return self


def segment(document: str) -> list[tuple[str, str]]:
    if not document:
        return []
    lines = document.split("\n")
    numbered = "\n".join(f"[{i}] {line}" for i, line in enumerate(lines))
    client = instructor.from_provider("cohere/command-a-03-2025")
    result = client.create(
        response_model=StructuredDocument,
        context={"count": len(lines), "document": numbered},
        messages=[
            {
                "role": "system",
                "content": (
                    "Group lines by topic. Cover every line once, in order. "
                    "Return titles and zero-based, inclusive start and end indices."
                ),
            },
            {"role": "user", "content": "{{ document }}"},
        ],
    )
    return [(s.title, s.text(lines)) for s in result.sections]


if __name__ == "__main__":
    notes = "Weather\nRain overnight.\nTravel\nThe ferry leaves at noon."
    for title, text in segment(notes):
        print(title, text, sep="\n")
```

## Example

If the model returns ranges `0–1` and `2–3`, the second section includes
the ferry departure. Python slices exclude their upper bound, so the slice
ends at `end_index + 1`. Joining the section texts with `"\n"` reproduces
the input. The validator checks coverage. Review the titles and topic
boundaries separately.

## See also

- [Choose clip boundaries from a transcript](youtube_clips.md)
- [Extract entities from a document](entity_resolution.md)
