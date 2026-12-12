from google import genai
from typing_extensions import assert_type

from instructor import AsyncInstructor, Instructor, from_genai


def check_clients(client: genai.Client, flag: bool):
    assert_type(from_genai(client), Instructor)
    assert_type(from_genai(client, use_async=True), AsyncInstructor)
    assert_type(from_genai(client, use_async=flag), Instructor | AsyncInstructor)
    from_genai(client, model=17)  # ty: ignore[invalid-argument-type]
    from_genai(client, validation_feedback="compactt")  # ty: ignore[invalid-argument-type]
