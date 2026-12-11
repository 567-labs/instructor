"""Snapshot families with the same historical token rates."""

from typing import Literal, TypeAlias

Omni = Literal["gpt-4o", "gpt-4o-2024-05-13"]
Turbo = Literal[
    "gpt-4-turbo",
    "gpt-4-turbo-2024-04-09",
    "gpt-4-0125-preview",
    "gpt-4-turbo-preview",
    "gpt-4-1106-preview",
    "gpt-4-vision-preview",
]
GPT4 = Literal["gpt-4", "gpt-4-0314", "gpt-4-0613"]
Long4 = Literal["gpt-4-32k", "gpt-4-32k-0314", "gpt-4-32k-0613"]
GPT35 = Literal["gpt-3.5-turbo", "gpt-3.5-turbo-0125"]
Long35 = Literal["gpt-3.5-turbo-16k", "gpt-3.5-turbo-16k-0613"]
Early35 = Literal["gpt-3.5-turbo-0301", "gpt-3.5-turbo-0613", "gpt-3.5-turbo-instruct"]
Preview35 = Literal["gpt-3.5-turbo-1106"]
Small = Literal["text-embedding-3-small"]
Large = Literal["text-embedding-3-large"]
Ada = Literal["text-embedding-ada-002", "text-embedding-ada-002-v2"]

ModelNames: TypeAlias = Literal[
    "gpt-6-luna", Omni, Turbo, GPT4, Long4, GPT35, Long35, Early35, Preview35, Ada, Small, Large
]
