import pytest
from pydantic import BaseModel

import instructor
from instructor.processing.multimodal import Audio, Image
from tests.llm._media import IMAGE, INVOICES, URL, check_image, check_invoice

from .util import models


@pytest.fixture(params=models)
def vision(request, client):
    return instructor.from_openai(client, mode=instructor.Mode.TOOLS, model=request.param, reasoning_effort="none")


def test_multimodal_audio_description(client):
    class AudioDescription(BaseModel):
        source: str

    audio = Audio.from_url(URL + "gettysburg.wav")
    response = instructor.from_openai(client).create(
        model="gpt-audio-1.5",
        response_model=AudioDescription,
        modalities=["text"],
        messages=[{"role": "user", "content": ["Where is this excerpt from?", audio]}],
        audio={"voice": "alloy", "format": "wav"},
    )
    assert isinstance(response, AudioDescription) and response.source


@pytest.mark.parametrize("autodetect", [True, False])
def test_multimodal_image_description(vision, autodetect):
    check_image(vision, IMAGE if autodetect else Image.from_url(IMAGE))


def test_image_autodetection_without_a_schema(vision):
    response = vision.create(
        response_model=None,
        autodetect_images=True,
        max_completion_tokens=1000,
        temperature=1,
        messages=[
            {"role": "system", "content": "If looking at an image, reply 'This is an image' and nothing else."},
            {"role": "user", "content": IMAGE},
        ],
    )
    assert response.choices[0].message.content.startswith("This is an image")


@pytest.mark.parametrize("source", INVOICES)
def test_multimodal_pdf_file(vision, source):
    check_invoice(vision, source, temperature=0)
