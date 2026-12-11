import pytest

from instructor.processing.multimodal import Image
from tests.llm._media import ASSETS, IMAGE, INVOICES, check_cache_usage, check_image, check_invoice


@pytest.mark.parametrize("kind", ["image", "url", "params"])
def test_multimodal_image_description(claude, kind):
    sources = {"image": Image.from_url(IMAGE), "url": IMAGE, "params": {"type": "image", "source": IMAGE}}
    check_image(claude, sources[kind])


def test_raw_reply_to_multiple_cached_images(claude):
    images = [
        {"type": "image", "source": source, "cache_control": {"type": "ephemeral"}}
        for source in (IMAGE, str(ASSETS / "image.jpg"))
    ]
    response = claude.create(
        response_model=None,
        messages=[{"role": "user", "content": ["Describe these images", *images]}],
        autodetect_images=True,
    )
    check_cache_usage(response)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("source", INVOICES)
def test_multimodal_pdf_file(claude, source, cached):
    check_invoice(claude, source, cached=cached)
