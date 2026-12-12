"""Return claims whose supporting quotes can be located in the source text."""

from openai import OpenAI
from pydantic import BaseModel, model_validator
from typing_extensions import Self

import instructor


class Fact(instructor.CitationMixin):
    statement: str


class QuestionAnswer(BaseModel):
    question: str
    answer: list[Fact]

    @model_validator(mode="after")
    def keep_cited_facts(self) -> Self:
        self.answer = [
            fact
            for fact in self.answer
            if any(q.strip() for q in fact.substring_quotes)
        ]
        return self


def ask_ai(question: str, context: str) -> QuestionAnswer:
    with OpenAI() as sdk:
        return instructor.from_openai(sdk).create(
            model="gpt-6-luna",
            response_model=QuestionAnswer,
            messages=[
                {
                    "role": "system",
                    "content": "Answer using the supplied source. Quote a passage for each claim.",
                },
                {"role": "user", "content": context},
                {"role": "user", "content": question},
            ],
            context={"context": context},
        )


if __name__ == "__main__":
    answer = ask_ai("Where did Mina study?", "Mina studied physics at Waterloo.")
    print(answer.model_dump_json(indent=2))
