from pydantic import BaseModel, Field


class Property(BaseModel):
    key: str
    value: str
    resolved_absolute_value: str


class Entity(BaseModel):
    id: int = Field(description="Unique identifier within this contract.")
    subquote_string: list[str] = Field(description="Verbatim excerpts supporting this entity.")
    entity_title: str
    properties: list[Property]
    dependencies: list[int] = Field(description="IDs of other entities this entity depends on.")


class DocumentExtraction(BaseModel):
    entities: list[Entity]


content = """
Sample Legal Contract
Agreement Contract

This Agreement is made and entered into on 2020-01-01 by and between Company A ("the Client") and Company B ("the Service Provider").

Article 1: Scope of Work

The Service Provider will deliver the software product to the Client 30 days after the agreement date.

Article 2: Payment Terms

The total payment for the service is $50,000.
An initial payment of $10,000 will be made within 7 days of the the signed date.
The final payment will be due 45 days after [SignDate].

Article 3: Confidentiality

The parties agree not to disclose any confidential information received from the other party for 3 months after the final payment date.

Article 4: Termination

The contract can be terminated with a 30-day notice, unless there are outstanding obligations that must be fulfilled after the [DeliveryDate].
"""


async def test_entities_have_sources_and_resolvable_references(writer):
    extract = await writer(
        DocumentExtraction,
        content,
        max_retries=4,
        system=(
            "Extract the entities from this contract. Give each entity a unique ID. "
            "Support each entity with at least one exact quote and list dependencies by ID."
        ),
    )
    ids = {e.id for e in extract.entities}
    assert ids and len(ids) == len(extract.entities)
    for entity in extract.entities:
        assert set(entity.dependencies) <= ids - {entity.id}
        assert entity.subquote_string
        assert all(q.strip() and q in content for q in entity.subquote_string)
