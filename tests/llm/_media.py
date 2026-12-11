"""Shared live extraction contracts over the repository's media fixtures."""

from base64 import b64encode
from pathlib import Path

from pydantic import BaseModel, Field

from instructor.processing.multimodal import PDF, Image, PDFWithCacheControl

ASSETS = Path(__file__).resolve().parents[1] / "assets"
URL = "https://raw.githubusercontent.com/567-labs/instructor/main/tests/assets/"
IMAGE = URL + "image.jpg"
INVOICES = ("path", "url", "base64")


class ImageDescription(BaseModel):
    objects: list[str] = Field(description="The objects in the image")
    scene: str
    colors: list[str]


class Receipt(BaseModel):
    total: int
    items: list[str]


def check_image(client, source, **options):
    response = client.chat.completions.create(
        response_model=ImageDescription,
        messages=[{"role": "user", "content": ["Describe the objects, scene, and colors.", source]}],
        autodetect_images=not isinstance(source, Image),
        **options,
    )
    assert isinstance(response, ImageDescription)
    assert response.objects and response.scene and response.colors


def check_invoice(client, source, *, cached=False, **options):
    # Keep the PDF bytes out of test collection and pytest node IDs.
    path = ASSETS / "invoice.pdf"
    if source == "base64":
        value = "data:application/pdf;base64," + b64encode(path.read_bytes()).decode()
    elif source == "url":
        value = URL + path.name
    else:
        value = str(path)
    document = (PDFWithCacheControl if cached else PDF).autodetect(value)
    messages = [
        {"role": "system", "content": "Extract the final total and the exact item names from the invoice."},
        {"role": "user", "content": document},
    ]
    method = client.create_with_completion if cached else client.create
    result = method(response_model=Receipt, messages=messages, autodetect_images=False, **options)
    if cached:
        result, raw = result
        check_cache_usage(raw)
    assert result.total == 220
    assert sorted(item.casefold().strip() for item in result.items) == ["english tea", "tofu"]


def check_cache_usage(raw):
    # A short document can fall below the provider's caching threshold.
    assert hasattr(raw.usage, "cache_creation_input_tokens")
    assert hasattr(raw.usage, "cache_read_input_tokens")
