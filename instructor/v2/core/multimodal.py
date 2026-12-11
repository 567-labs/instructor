from __future__ import annotations

import base64
import errno
import mimetypes
import re
from collections.abc import Callable, Hashable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, TypedDict, TypeVar, cast
from urllib.parse import urlparse

from pydantic import BaseModel, Field
from typing_extensions import ReadOnly, Self

from instructor._optional import require
from instructor.v2.core.errors import MultimodalError
from instructor.v2.core.media_http import (
    MAX_AUDIO_BYTES,
    MAX_IMAGE_BYTES,
    MAX_PDF_BYTES,
    _encode,
    _normalize_media_type,
    fetch_remote_content,
    is_http_url,
    probe_remote_content_type,
)
from instructor.v2.core.messages import convert_messages as convert_messages
from instructor.v2.core.mode import Mode
from instructor.v2.core.protocols import Payload
from instructor.v2.providers.anthropic import multimodal as anthropic
from instructor.v2.providers.mistral import multimodal as mistral
from instructor.v2.providers.openai import multimodal as openai
from instructor.v2.providers.openai._responses import response_block

if TYPE_CHECKING:
    from google.genai.types import Part as _Part
else:
    _Part = Any

mimetypes.add_type("image/webp", ".webp")

F = TypeVar("F", bound=Callable[..., Any])
K = TypeVar("K", bound=Hashable)
V = TypeVar("V")

# OpenAI source: https://platform.openai.com/docs/guides/vision/what-type-of-files-can-i-upload
# Anthropic source: https://docs.anthropic.com/en/docs/build-with-claude/vision#ensuring-image-quality
VALID_MIME_TYPES = ["image/jpeg", "image/png", "image/gif", "image/webp"]
VALID_AUDIO_MIME_TYPES = [
    "audio/" + name for name in ("aac", "flac", "mp3", "m4a", "mpeg", "mpga", "mp4", "opus", "pcm", "wav", "webm")
]
VALID_PDF_MIME_TYPES = ["application/pdf"]
CacheControlType = Mapping[str, str]
OptionalCacheControlType = CacheControlType | None


_BASE64_DATA_URI = re.compile(
    r"^data:([a-z0-9.+-]+/[a-z0-9.+-]+)(?:;[\w.-]+=[^;,]*)*;base64,", flags=re.IGNORECASE | re.ASCII
)


def _bare(source: str) -> bool:
    """No scheme and no file extension. This could be text or raw base64."""
    return ":" not in source and ("." not in source or source.endswith("."))


def _base64_media_type(source: str) -> str:
    match = _BASE64_DATA_URI.match(source)
    return match.group(1).lower() if match else ""


_AUDIO_ALIASES = {
    "audio/x-wav": "audio/wav",
    "audio/vnd.dlna.adts": "audio/aac",
    "audio/x-aac": "audio/aac",
    "audio/x-flac": "audio/flac",
    "audio/x-m4a": "audio/m4a",
    "audio/mp4a-latm": "audio/m4a",
}


def _normalize_audio_media_type(media_type: str | None) -> str | None:
    mime = _normalize_media_type(media_type)
    return _AUDIO_ALIASES.get(mime, mime) if mime else mime


# Used when the platform mimetypes database has no entry for the suffix.
_AUDIO_SUFFIX_MEDIA_TYPES = {".aac": "audio/aac", ".flac": "audio/flac", ".m4a": "audio/m4a"}


class ImageParamsBase(TypedDict):
    type: Literal["image"]
    source: ReadOnly[str | Path | bytes]


class ImageParams(ImageParamsBase, total=False):
    cache_control: CacheControlType


_SIGNATURES = {
    b"%PDF-": "application/pdf",
    b"\xff\xd8\xff": "image/jpeg",
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"GIF87a": "image/gif",
    b"GIF89a": "image/gif",
    b"RIFF": "image/webp",
}
# Three decoded bytes correspond to exactly four base64 characters.
_RAW_PREFIXES = {_encode(magic[:3]) for magic in _SIGNATURES}


def _signature(data: bytes) -> str | None:
    for magic, mime in _SIGNATURES.items():
        if data.startswith(magic) and (magic != b"RIFF" or data[8:12] == b"WEBP"):
            return mime
    return None


class _Format(NamedTuple):
    kind: Literal["image", "audio", "PDF"]
    allowed: list[str]
    limit: int

    def check(self, mime: str | None, *, inline: bool = False) -> str:
        if self.kind == "audio":
            mime = _normalize_audio_media_type(mime)
        if mime is None or mime not in self.allowed:
            reason = f"Unsupported {self.kind} format: {mime}"
            if inline and self.kind == "image":
                raise MultimodalError(f"{reason}. Supported formats: {', '.join(self.allowed)}", content_type="image")
            if self.kind == "audio" and not inline:
                reason += f". Must be one of: {', '.join(self.allowed)}"
            raise ValueError(reason)
        return mime


class _Media(BaseModel):
    """Source selection is shared. Subclasses own their Pydantic fields and wire formats."""

    _format: ClassVar[_Format]
    if TYPE_CHECKING:
        # Each format declares its own field order, defaults and descriptions.
        source: Any
        media_type: str
        data: str | None

    @classmethod
    def is_base64(cls, s: str) -> bool:
        mime = _base64_media_type(s)
        kind = cls._format.kind
        return mime == "application/pdf" if kind == "PDF" else mime.startswith(kind + "/")

    @classmethod
    def from_base64(cls, data_uri: str) -> Self:
        header, data = data_uri.split(",", 1)
        mime = _normalize_media_type(header.partition(":")[2])
        return cls(source=data_uri, media_type=cls._format.check(mime, inline=True), data=data)

    @classmethod
    def from_path(cls, path: str | Path) -> Self:
        path = Path(path)
        kind = cls._format.kind
        label = "PDF" if kind == "PDF" else kind.title()
        if not path.is_file():
            raise FileNotFoundError(f"{label} file not found: {path}")
        if not path.stat().st_size:
            raise ValueError(f"{label} file is empty")
        mime = mimetypes.guess_type(str(path))[0]
        if kind == "audio" and not mime:
            mime = _AUDIO_SUFFIX_MEDIA_TYPES.get(path.suffix.lower())
        return cls(
            source=str(path) if kind == "audio" else path,
            media_type=cls._format.check(mime),
            data=_encode(path.read_bytes()),
        )

    @classmethod
    def from_gs_url(cls, data_uri: str, timeout: int = 30) -> Self:
        if not data_uri.startswith("gs://"):
            raise ValueError("URL must start with gs://")
        fmt = cls._format
        requests = require("requests", "media")
        try:
            response = fetch_remote_content(
                f"https://storage.googleapis.com/{data_uri[5:]}", max_bytes=fmt.limit, timeout=timeout
            )
        except requests.RequestException as exc:
            raise ValueError(f"Failed to access GCS {fmt.kind} (must be publicly readable)") from exc
        mime = response.content_type or ("application/pdf" if fmt.kind == "PDF" else None)
        return cls(source=data_uri, media_type=fmt.check(mime), data=_encode(response.content))

    @classmethod
    def from_url(cls, url: str) -> Self:
        if url.startswith("gs://"):
            return cls.from_gs_url(url)
        if cls.is_base64(url):
            return cls.from_base64(url)
        fmt = cls._format
        if fmt.kind == "audio":
            response = fetch_remote_content(url, max_bytes=fmt.limit, timeout=30)
            return cls(source=url, media_type=fmt.check(response.content_type), data=_encode(response.content))
        mime = mimetypes.guess_type(urlparse(url).path)[0]
        if not mime:
            requests = require("requests", "media")
            try:
                mime = probe_remote_content_type(url, timeout=30)
            except requests.RequestException as exc:
                raise ValueError(f"Failed to fetch {fmt.kind} from URL") from exc
        return cls(source=url, media_type=fmt.check(mime), data=None)

    @classmethod
    def autodetect(cls, source: str | Path | bytes) -> Self:
        if isinstance(source, Path):
            return cls.from_path(source)
        if isinstance(source, bytes) and issubclass(cls, Image):
            return cls._binary(source)
        if not isinstance(source, str):
            raise ValueError(f"Unsupported {cls._format.kind} source type: {type(source).__name__}")
        if cls.is_base64(source):
            return cls.from_base64(source)
        if is_http_url(source) or source.startswith("gs://"):
            return cls.from_url(source)
        try:
            if Path(source).is_file():
                return cls.from_path(source)
        except OSError as error:
            if issubclass(cls, PDF):
                return cls._path_error(source, error)
        if issubclass(cls, _BinaryMedia):
            return cls.from_raw_base64(source)
        raise ValueError("Unable to determine audio source")

    @classmethod
    def autodetect_safely(cls, source: str | Path | bytes) -> Self | str:
        try:
            if isinstance(source, str) and _bare(source):
                prefix = source[:4]
                # Non-alphanumeric characters may be skipped by the permissive decoder.
                if not source.isascii() or (prefix.isalnum() and prefix not in _RAW_PREFIXES):
                    return source
                return cls.from_raw_base64(source) if issubclass(cls, _BinaryMedia) else source
            return cls.autodetect(source)
        except ValueError:
            return str(source)
        except OSError:
            if isinstance(source, Path):
                return str(source)
            raise


class _BinaryMedia(_Media):
    @classmethod
    def _binary(cls, decoded: bytes, data: str | None = None) -> Self:
        mime = _signature(decoded)
        if mime is None or mime not in cls._format.allowed:
            raise ValueError(f"Invalid or unsupported base64 {cls._format.kind} data")
        data = _encode(decoded) if data is None else data
        return cls(source=data, media_type=mime, data=data)

    @classmethod
    def from_raw_base64(cls, data: str) -> Self:
        try:
            decoded = base64.b64decode(data)
        except ValueError as exc:
            raise ValueError(f"Invalid or unsupported base64 {cls._format.kind} data") from exc
        return cls._binary(decoded, data)


def _genai():
    from instructor.v2.providers.genai import multimodal

    return multimodal


class Image(_BinaryMedia):
    """Image content loaded from a URL, path, base64 data, or bytes."""

    source: str | Path | bytes = Field(description="URL, file path, base64 data, or raw bytes of the image")
    media_type: str = Field(description="MIME type of the image")
    data: str | None = Field(None, description="Base64 encoded image data", repr=False)

    _format: ClassVar[_Format] = _Format("image", VALID_MIME_TYPES, MAX_IMAGE_BYTES)

    @staticmethod
    def url_to_base64(url: str) -> str:
        """Safely fetch an image URL and return its base64 representation."""
        response = fetch_remote_content(url, max_bytes=MAX_IMAGE_BYTES, timeout=30)
        return _encode(response.content)

    def to_anthropic(self) -> Payload:
        return anthropic.image_to_anthropic(self)

    def to_openai(self, mode: Mode) -> Payload:
        return openai.image_to_openai(self, mode)

    def to_genai(self) -> _Part:
        return _genai().image_to_genai(self)


class Audio(_Media):
    """Audio from a URL, file or data URI."""

    source: str | Path = Field(description="URL or file path of the audio")
    data: str | None = Field(None, description="Base64 encoded audio data", repr=False)
    media_type: str = Field(description="MIME type of the audio")

    _format: ClassVar[_Format] = _Format("audio", VALID_AUDIO_MIME_TYPES, MAX_AUDIO_BYTES)

    def to_openai(self, mode: Mode) -> Payload:
        return openai.audio_to_openai(self, mode)

    def to_anthropic(self) -> Payload:
        return anthropic.audio_to_anthropic(self)

    def to_genai(self) -> _Part:
        return _genai().audio_to_genai(self)


class ImageWithCacheControl(Image):
    """Image with Anthropic prompt caching support."""

    cache_control: OptionalCacheControlType = Field(None, description="Optional Anthropic cache control image")

    @classmethod
    def from_image_params(cls, image_params: ImageParams) -> Self:
        image = Image.autodetect(image_params["source"])
        return cls(**image.model_dump(), cache_control=image_params.get("cache_control"))

    def to_anthropic(self) -> Payload:
        return anthropic.image_with_cache_control_to_anthropic(self)


class PDF(_BinaryMedia):
    source: str | Path = Field(description="URL, file path, or base64 data of the PDF")
    media_type: str = Field(description="MIME type of the PDF", default="application/pdf")
    data: str | None = Field(None, description="Base64 encoded PDF data", repr=False)

    _format: ClassVar[_Format] = _Format("PDF", VALID_PDF_MIME_TYPES, MAX_PDF_BYTES)

    @classmethod
    def _path_error(cls, source: str, error: OSError) -> Self:
        message = "PDF file not found" if isinstance(error, FileNotFoundError) else "Unable to read PDF file"
        if error.errno == errno.ENAMETOOLONG:
            with suppress(ValueError):
                return cls.from_raw_base64(source)
            message = "PDF file name too long"
        raise MultimodalError(message, content_type="pdf", file_path=source) from error

    def to_mistral(self) -> Payload:
        return mistral.pdf_to_mistral(self)

    def to_openai(self, mode: Mode) -> Payload:
        return openai.pdf_to_openai(self, mode)

    def to_anthropic(self) -> Payload:
        return anthropic.pdf_to_anthropic(self)

    def to_genai(self) -> _Part:
        return _genai().pdf_to_genai(self)

    def to_bedrock(self, name: str | None = None) -> Payload:
        source = self.source
        if name is None:
            name = "document"
            if isinstance(source, Path):
                name = source.name
            elif isinstance(source, str) and (is_http_url(source) or source.startswith("gs://")):
                name = Path(urlparse(source).path).name
            elif isinstance(source, str) and source != self.data and not self.is_base64(source):
                with suppress(OSError, ValueError):
                    if (path := Path(source)).exists():
                        name = path.name
        name = re.sub(r"[^\w\s\-()\[\]]|_", "", name)
        name = " ".join(name.split())[:200].rstrip() or "document"
        content: Payload
        if isinstance(source, str) and source.startswith("s3://"):
            if not re.match(r"s3://[^/]+/.", source):
                raise ValueError(f"Invalid S3 URI format: {source}")
            content = {"s3Location": {"uri": source}}
        elif self.data:
            content = {"bytes": base64.b64decode(self.data)}
        else:
            raise ValueError("PDF data is missing. Provide base64-encoded data or use an s3:// source.")
        return {"document": {"format": "pdf", "name": name, "source": content}}


class PDFWithCacheControl(PDF):
    """PDF with Anthropic prompt caching support."""

    def to_anthropic(self) -> Payload:
        return anthropic.pdf_with_cache_control_to_anthropic(self)


class PDFWithGenaiFile(PDF):
    @classmethod
    def from_new_genai_file(cls, file_path: str, retry_delay: int = 10, max_retries: int = 20) -> PDFWithGenaiFile:
        return _genai().upload_new_pdf_file(cls, file_path, retry_delay, max_retries)

    @classmethod
    def from_existing_genai_file(cls, file_name: str) -> PDFWithGenaiFile:
        return _genai().load_existing_pdf_file(cls, file_name)

    def to_genai(self) -> _Part:
        return _genai().uploaded_pdf_to_genai(self)


_Content = str | Payload | Image | Audio | PDF


def convert_contents(contents: _Content | list[_Content], mode: Mode) -> str | list[Payload]:
    """Encode media and leave native SDK blocks untouched."""
    if isinstance(contents, str):
        return contents
    blocks = [contents] if isinstance(contents, (Image, Audio, PDF, dict)) else contents
    responses = mode in openai.RESPONSES_MODES
    text = "input_text" if responses else "text"
    result: list[Payload] = []
    for item in blocks:
        if isinstance(item, str):
            block = {"type": text, "text": item}
        elif isinstance(item, dict):
            block = response_block(item) if responses else item
        elif not isinstance(item, (Image, Audio, PDF)):
            raise ValueError(f"Unsupported content type: {type(item)}")
        elif mode in (Mode.ANTHROPIC_JSON, Mode.ANTHROPIC_TOOLS, Mode.ANTHROPIC_REASONING_TOOLS):
            block = item.to_anthropic()
        elif mode in (Mode.GEMINI_JSON, Mode.GEMINI_TOOLS):
            raise NotImplementedError("Gemini is not supported yet")
        elif isinstance(item, PDF) and mode in (Mode.MISTRAL_STRUCTURED_OUTPUTS, Mode.MISTRAL_TOOLS):
            block = item.to_mistral()
        else:
            block = item.to_openai(mode)
        result.append(block)
    return result


def _probe_media(source: str) -> Image | Audio | PDF | str | None:
    """Probe a URL at most once. Unknown URLs must never trigger a speculative download."""
    remote = is_http_url(source)
    inline = _base64_media_type(source)
    if remote:
        mime = mimetypes.guess_type(urlparse(source).path)[0] or probe_remote_content_type(source, timeout=30)
    else:
        mime = inline or mimetypes.guess_type(source)[0]
    mime = _normalize_audio_media_type(mime)
    for cls in (Image, Audio, PDF):
        if mime in cls._format.allowed:
            if inline:
                return cls(source=source, media_type=mime, data=source.partition(",")[2])
            if remote and cls is not Audio:
                return cls(source=source, media_type=mime)
            return cls.autodetect_safely(source)
    return source if remote else None


def autodetect_media(source: str | Path | Image | Audio | PDF) -> Image | Audio | PDF | str:
    """Recognize media or leave unrecognized text alone."""
    if not isinstance(source, str):
        if isinstance(source, (Image, Audio, PDF)):
            return source
        source = str(source)
    if _bare(source):
        if source.startswith("JVBE"):  # %PD: avoid decoding a large PDF twice.
            return PDF.autodetect_safely(source)
    elif (known := _probe_media(source)) is not None:
        return known
    for cls in (Image, Audio, PDF):
        item = cls.autodetect_safely(source)
        if not isinstance(item, str):
            return item
    return source


def _detect_content(item: _Content) -> _Content:
    if isinstance(item, str):
        return autodetect_media(item)
    if isinstance(item, dict) and item.get("type") == "image" and isinstance(item.get("source"), (str, Path, bytes)):
        return ImageWithCacheControl.from_image_params(cast(ImageParams, item))
    return item


def extract_genai_multimodal_content(contents: list[Any], autodetect_images: bool = True) -> list[Any]:
    """Compatibility wrapper for the GenAI-owned multimodal converter."""
    return _genai().extract_multimodal_content(contents, autodetect_images)


def __getattr__(name: str):
    if name == "requests":  # Historical patch target.
        return require(name, "media")
    raise AttributeError(name)
