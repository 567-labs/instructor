from collections.abc import Generator

from pydantic import BaseModel, Field, ValidationInfo, model_validator


class CitationMixin(BaseModel):
    """Quote exact substrings of each source to support the answer."""

    substring_quotes: list[str] = Field(
        description="List of unique and specific substrings of the quote that was used to answer the question."
    )

    @model_validator(mode="after")  # type: ignore[misc]
    def validate_sources(self, info: ValidationInfo) -> "CitationMixin":
        """Keep literal or near matches from each validation context source."""
        chunks = info.context.get("context") if info.context is not None else None
        if chunks is None:
            return self
        if isinstance(chunks, str):
            chunks = (chunks,)
        elif not isinstance(chunks, (list, tuple)) or not all(isinstance(s, str) for s in chunks):
            raise ValueError("Citation context must be text or a list/tuple of text chunks")

        # Search each source independently; joined chunks can invent cross-source quotes.
        self.substring_quotes = [chunk[start:end] for chunk in chunks for start, end in self.get_spans(chunk)]
        return self

    def _get_span(self, quote: str, context: str, errs: int = 5) -> Generator[tuple[int, int]]:
        if not quote or not context:
            return

        start = context.find(quote)
        if start >= 0:
            yield start, start + len(quote)
            return

        budget = min(errs, len(quote) // 3)
        if budget <= 0 or len(context) < len(quote) - budget:
            return

        # At most k edits can disrupt k of k+1 disjoint blocks. If no block
        # survives verbatim, even the largest allowed fuzzy search must fail.
        width = len(quote) // (budget + 1)
        if not any(quote[i : i + width] in context for i in range(0, width * (budget + 1), width)):
            return

        from instructor._optional import require

        regex = require("regex", "citations")

        literal = regex.escape(quote)
        for errors in range(1, budget + 1):
            match = regex.search(f"({literal}){{e<={errors}}}", context)
            if match is not None:
                yield match.span()
                return

    def get_spans(self, context: str) -> Generator[tuple[int, int]]:
        for quote in self.substring_quotes:
            yield from self._get_span(quote, context)
