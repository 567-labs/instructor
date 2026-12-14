"""Bedrock document names conform to the public DocumentBlock constraints."""

import base64
from pathlib import Path

import pytest

from instructor.processing.multimodal import PDF

PDF_BYTES = b"%PDF-1.4\ntest content"
PDF_DATA = base64.b64encode(PDF_BYTES).decode("ascii")
S3 = "s3://bucket/report.pdf"


@pytest.mark.parametrize(
    "pdf,source",
    [(PDF.from_raw_base64(PDF_DATA), {"bytes": PDF_BYTES}), (PDF(source=S3), {"s3Location": {"uri": S3}})],
    ids=["bytes", "s3"],
)
@pytest.mark.parametrize(
    "name,expected",
    [
        ("my@doc#2024!.pdf", "mydoc2024pdf"),
        ("my-doc (2024) [final].pdf", "my-doc (2024) [final]pdf"),
        ("monthly_report", "monthlyreport"),
        (None, "document"),
        ("___", "document"),
        ("!!!", "document"),
        ("", "document"),
        (" \t\n ", "document"),
        ("x" * 201, "x" * 200),
        ("x" * 200, "x" * 200),
        ("x" * 199 + "   tail", "x" * 199),
        ("valid - (2026) [final]", "valid - (2026) [final]"),
        ("report \t  final", "report final"),
        ("R\u00e9sum\u00e9_2026", "R\u00e9sum\u00e92026"),
    ],
)
def test_bedrock_pdf_name_constraints(name, expected, pdf, source):
    original = pdf.model_dump()
    assert pdf.to_bedrock(name=name) == {"document": {"format": "pdf", "name": expected, "source": source}}
    assert pdf.model_dump() == original


def test_bedrock_uses_the_same_basename_and_bytes_for_files_and_urls(tmp_path: Path):
    path = tmp_path / "monthly_report.pdf"
    path.write_bytes(PDF_BYTES)
    files = [PDF.from_path(path), PDF.from_path(str(path))]
    path.write_bytes(b"")  # The document must use the original bytes.
    sources = (str(path), f"https://example.com/{path.name}", f"gs://bucket/{path.name}")
    files.extend(PDF(source=source, data=PDF_DATA) for source in sources)
    expected = {"format": "pdf", "name": "monthlyreportpdf", "source": {"bytes": PDF_BYTES}}
    for pdf in files:
        assert pdf.to_bedrock()["document"] == expected


@pytest.mark.parametrize("source", [object(), "https://example.invalid/", f"data:application/pdf;base64,{PDF_DATA}"])
def test_document_without_a_filename(source):
    pdf = PDF.model_construct(source=source, data=PDF_DATA)
    assert pdf.to_bedrock()["document"] == {"format": "pdf", "name": "document", "source": {"bytes": PDF_BYTES}}


@pytest.mark.parametrize("source", ["s3://missing-key", "s3://bucket/", "s3:///key"])
def test_s3_requires_bucket_and_key(source):
    with pytest.raises(ValueError, match="Invalid S3 URI format"):
        PDF(source=source).to_bedrock()


@pytest.mark.parametrize("source", [PDF_DATA, "https://example.invalid/report.pdf"])
def test_bedrock_requires_bytes_for_non_s3_documents(source):
    with pytest.raises(ValueError, match="PDF data is missing"):
        PDF(source=source).to_bedrock()
