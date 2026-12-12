"""Identify visible products, then draft copy for each one."""

import sys
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

import instructor


class Product(BaseModel):
    name: str
    key_features: list[str]
    description: str | None


class IdentifiedProduct(BaseModel):
    products: list[Product]


class AdCopy(BaseModel):
    headline: str
    ad_copy: str


def run(images: list[str]) -> tuple[list[Product], list[AdCopy]]:
    if not images:
        return [], []
    prompt = "Identify visible products. Use only visible features. Return an empty list if there are none."
    content = [
        {"type": "text", "text": prompt},
        *({"type": "image_url", "image_url": {"url": url}} for url in images),
    ]
    with OpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        result = client.create(
            IdentifiedProduct, [{"role": "user", "content": content}]
        )
        copies = [
            client.create(
                AdCopy,
                [
                    {
                        "role": "system",
                        "content": "Draft an ad using only the supplied product facts.",
                    },
                    {"role": "user", "content": product.model_dump_json()},
                ],
            )
            for product in result.products
        ]
        return result.products, copies


if __name__ == "__main__":
    urls = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
    products, copies = run([url.strip() for url in urls if url.strip()])
    for product, copy in zip(products, copies, strict=True):
        print(product.name, copy.headline, copy.ad_copy, sep="\n")
