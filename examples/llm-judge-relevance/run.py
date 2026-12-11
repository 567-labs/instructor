"""Judge relevance and require verifiable evidence for a positive answer."""

from openai import OpenAI
from pydantic import BaseModel, ValidationInfo, model_validator
from typing_extensions import Self

import instructor


class Judgment(BaseModel):
    similarity: bool
    quote: str | None
    justification: str

    @model_validator(mode="after")
    def check_quote(self, info: ValidationInfo) -> Self:
        if self.similarity and not (self.quote and self.quote.strip()):
            raise ValueError("A positive answer requires a supporting quote")
        if self.quote and (
            not info.context or self.quote not in info.context["source"]
        ):
            raise ValueError("Copy the quote exactly from the passage")
        return self


def judge_relevance(question: str, text: str) -> Judgment:
    with OpenAI() as sdk:
        return instructor.from_openai(sdk, model="gpt-6-luna").create(
            Judgment,
            [
                {
                    "role": "system",
                    "content": "Decide whether the passage answers the question. "
                    "Cite a short exact quote if it does, otherwise return null for the quote.",
                },
                {"role": "user", "content": f"Question: {question}\nPassage: {text}"},
            ],
            context={"source": text},
        )


if __name__ == "__main__":
    cases = [
        (
            "What are the main causes of climate change?",
            "Global warming is primarily caused by human activities, such as burning fossil fuels, deforestation, and industrial processes. These activities release greenhouse gases into the atmosphere, trapping heat and leading to a rise in global temperatures.",
            True,
        ),
        (
            "How does photosynthesis work?",
            "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce oxygen and energy in the form of sugar. It occurs in the chloroplasts of plant cells and is essential for life on Earth.",
            True,
        ),
        (
            "What are the benefits of regular exercise?",
            "The Eiffel Tower, located in Paris, France, was completed in 1889. It stands 324 meters tall and was originally built as the entrance arch for the 1889 World's Fair.",
            False,
        ),
        (
            "How do vaccines work?",
            "The process of baking bread involves mixing flour, water, yeast, and salt to form a dough. The dough is then kneaded, left to rise, shaped, and finally baked in an oven.",
            False,
        ),
    ]
    score = sum(
        judge_relevance(question, text).similarity == expected
        for question, text, expected in cases
    )
    print(f"Score: {score}/{len(cases)}")
