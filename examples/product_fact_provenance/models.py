"""Conservative, source-backed validation for extracted product facts."""

import re
from collections.abc import Mapping
from enum import Enum

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    ValidationInfo,
    computed_field,
    model_validator,
)


class FactStatus(str, Enum):
    """Whether every evidence item for a product fact was verified locally."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"


class Evidence(BaseModel, revalidate_instances="always"):
    """An exact quote and the source document that contains it."""

    source_id: str = Field(description="Stable ID of the source document")
    quote: str = Field(description="Exact quote copied from the source document")
    _verified: bool = PrivateAttr(default=False)

    @computed_field
    @property
    def verified(self) -> bool:
        """Return the result of local source verification."""

        return self._verified


class ProductFact(BaseModel, revalidate_instances="always"):
    """A product field whose evidence is checked after model generation."""

    field_name: str = Field(description="Product field, such as material or capacity")
    value: str | None = Field(
        default=None,
        description="Extracted value, or null when the source does not support a value",
    )
    evidence: list[Evidence] = Field(
        default_factory=list,
        description="Source IDs and exact quotes that support this value",
    )

    @computed_field
    @property
    def status(self) -> FactStatus:
        """Return verified only when every evidence item passes local checks."""

        if self.evidence and all(item.verified for item in self.evidence):
            return FactStatus.VERIFIED
        return FactStatus.UNVERIFIED

    @computed_field
    @property
    def confidence(self) -> float:
        """Return the fraction of evidence items that passed local checks."""

        if not self.evidence:
            return 0.0
        return sum(item.verified for item in self.evidence) / len(self.evidence)

    @model_validator(mode="after")
    def verify_evidence(self, info: ValidationInfo) -> "ProductFact":
        """Check source IDs, exact quotes, and value support without another LLM call."""

        sources = (info.context or {}).get("sources")
        value = _normalize(self.value or "")
        for item in self.evidence:
            source = (
                sources.get(item.source_id) if isinstance(sources, Mapping) else None
            )
            item._verified = (
                isinstance(source, str)
                and _contains(_normalize(item.quote), value)
                and _contains(source, item.quote)
            )
        return self


class ProductExtraction(BaseModel, revalidate_instances="always"):
    """Product facts extracted from one or more source documents."""

    facts: list[ProductFact]


def _normalize(text: str) -> str:
    """Normalize case and whitespace for a conservative value-in-quote check."""

    return " ".join(text.casefold().split())


def _contains(text: str, fragment: str) -> bool:
    """Reject blank matches and cuts through words, signed numbers or decimals."""
    pattern = rf"(?<![\w+.−-])(?<!\d,){re.escape(fragment)}(?!\w|[.,]\d)"
    return bool(fragment.strip() and re.search(pattern, text))
