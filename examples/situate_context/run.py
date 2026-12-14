"""Add context to overlapping passages for retrieval. Requires instructor[anthropic]."""

import asyncio

from anthropic import AsyncAnthropic
from pydantic import BaseModel

import instructor


class SituatedContext(BaseModel):
    situated_context: str


def chunking_function(
    doc: str, chunk_size: int = 1000, overlap: int = 200
) -> list[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    chunks = []
    for start in range(0, len(doc), chunk_size - overlap):
        chunks.append(doc[start : start + chunk_size])
        if start + chunk_size >= len(doc):
            break
    return chunks


async def process(
    doc: str, chunk_size: int = 1000, overlap: int = 200
) -> list[dict[str, str]]:
    chunks = chunking_function(doc, chunk_size, overlap)
    if not chunks:
        return []
    async with AsyncAnthropic() as sdk:
        client = instructor.from_anthropic(
            sdk, model="claude-haiku-5-5", max_tokens=1024
        )
        limit = asyncio.Semaphore(4)

        async def explain(chunk: str) -> dict[str, str]:
            async with limit:
                result = await client.create(
                    response_model=SituatedContext,
                    system="Briefly place the second passage in the context of the first for search retrieval.",
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": doc,
                                    "cache_control": {"type": "ephemeral"},
                                },
                                {"type": "text", "text": chunk},
                            ],
                        }
                    ],
                )
                return {"chunk": chunk, "context": result.situated_context}

        return await asyncio.gather(*(explain(chunk) for chunk in chunks))


if __name__ == "__main__":
    # Example usage
    document = """
    ACME Corporation Financial Report for Fiscal Year 2023

    Executive Summary:
    ACME Corp. has demonstrated exceptional performance in the latest fiscal year, showcasing significant growth across multiple key areas. This report provides a comprehensive overview of our financial achievements, operational successes, and strategic outlook for the future.

    Financial Highlights:
    1. Revenue: The company's revenue experienced a robust growth of 12% compared to the previous fiscal year, reaching an impressive $1.3 billion. This figure represents a substantial 45% increase from three years ago, underscoring our consistent upward trajectory.

    2. Net Income: Our net income for the fiscal year stood at $180 million, marking a 20% increase from the previous year and an even more impressive 60% rise from three years ago. This growth in net income reflects our improved operational efficiency and successful cost management strategies.

    3. Earnings Per Share (EPS): The EPS for the year reached $4.50, showing a notable improvement from $3.75 in the previous year and $2.80 three years ago. This upward trend in EPS demonstrates our commitment to delivering increasing value to our shareholders.

    4. Gross Margin: Our gross margin improved to 45% in the current fiscal year, up from 41% in the previous year and 38% three years ago, indicating enhanced production efficiency and effective pricing strategies.

    5. Operating Cash Flow: We generated a strong operating cash flow of $250 million in the fiscal year, representing a 50% increase from three years ago.

    Operational Highlights:
    1. Product Launch: ACME's innovative XYZ product line, launched at the beginning of the fiscal year, has surpassed all expectations with an impressive 2 million units sold. This successful launch has significantly contributed to our revenue growth and market share expansion.

    2. Market Expansion: In line with our global growth strategy, we have successfully penetrated ten new international markets during this fiscal year. These new markets have already made a substantial impact, contributing to 20% of the year's total revenue. This expansion not only diversifies our revenue streams but also strengthens our global presence.

    3. Cost Optimization: The implementation of our cutting-edge AI-driven supply chain management system has yielded excellent results, leading to a 10% reduction in operational costs over the past three years. This initiative is part of our ongoing commitment to leveraging technology for improved efficiency and profitability.

    4. Customer Satisfaction: Our customer satisfaction score has improved to 95%, up from 85% three years ago, reflecting our dedication to product quality and customer service excellence.

    5. Sustainability Initiatives: We've made significant strides in our sustainability efforts, reducing our carbon footprint by 30% compared to three years ago. This aligns with our long-term goal of becoming a carbon-neutral organization by 2030.

    Research and Development:
    1. R&D Investment: We've increased our R&D spending by 50% compared to three years ago, focusing on next-generation technologies and sustainable product development.

    2. Patent Filings: ACME filed 60 new patents in the fiscal year, bringing our total patent portfolio to over 1000, further solidifying our position as an industry innovator.

    Looking Ahead:
    Based on the strong fiscal year performance and positive market indicators, ACME Corp. is revising its five-year revenue growth forecast from 50% to a more ambitious 70-80%. This upward revision reflects our confidence in the company's growth trajectory and the effectiveness of our strategic initiatives.

    Key focus areas for the coming years include:
    1. Further expansion into emerging markets in Asia, Africa, and South America.
    2. Continued investment in AI and machine learning to drive operational efficiencies.
    3. Launch of our next-generation sustainable product line, scheduled for the upcoming fiscal year.
    4. Enhancement of our digital transformation initiatives to improve customer experience and internal processes.

    The company remains steadfastly committed to innovation, operational excellence, and sustainable practices to drive long-term growth and shareholder value. We are confident that our strategic initiatives, coupled with our strong market position, will enable us to capitalize on emerging opportunities and navigate potential challenges in the global business landscape.
    In conclusion, ACME Corp.'s performance in Q2 2023 has set a solid foundation for continued success. We thank our employees, customers, and shareholders for their ongoing support and look forward to building on this momentum in the quarters to come.
    """

    for item in asyncio.run(process(document, chunk_size=800, overlap=200)):
        print(item["chunk"], item["context"], sep="\n")
