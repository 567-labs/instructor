import instructor
from tests.coverage._streams import resolve


async def test_embeddings_forward_to_sdk(sdk, asynchronous):
    client = instructor.from_openai(sdk)
    assert client.embeddings is sdk.embeddings
    response = await resolve(
        client.embeddings.create(input="Hello world", model="text-embedding-3-small"), asynchronous
    )
    (vector,) = response.data
    assert vector.index == 0 and len(vector.embedding) == 1536
