"""Safe, bounded HTTP fetching for remote multimodal content."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from io import BytesIO
from operator import attrgetter
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from typing_extensions import override
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import NewConnectionError

if TYPE_CHECKING:
    from urllib3._base_connection import BaseHTTPConnection, BaseHTTPSConnection


from .media_http import MAX_AUDIO_BYTES as MAX_AUDIO_BYTES
from .media_http import MAX_IMAGE_BYTES as MAX_IMAGE_BYTES
from .media_http import MAX_PDF_BYTES as MAX_PDF_BYTES
from .media_http import _normalize_media_type

MAX_REDIRECTS = 5
_CHUNK_SIZE = 64 * 1024
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}

# Known transition formats and the local-use translation prefix (RFC 8215).
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL_USE = ipaddress.ip_network("64:ff9b:1::/48")


class RemoteFetchError(ValueError):
    """Raised when a remote media request is unsafe or exceeds its limits."""


@dataclass(frozen=True)
class RemoteContent:
    """Validated content returned by :func:`fetch_remote_content`."""

    content: bytes
    content_type: str | None
    url: str


def _embedded_ipv4(address: ipaddress.IPv6Address) -> tuple[ipaddress.IPv4Address, ...]:
    """An apparently public IPv6 address can route to a private IPv4 destination."""
    if embedded := address.ipv4_mapped or address.sixtofour:
        return (embedded,)
    # The compatible range is ::/96, excluding :: and ::1.
    if address in _NAT64_WELL_KNOWN or 1 < int(address) < 2**32:
        return (ipaddress.IPv4Address(address.packed[-4:]),)
    return address.teredo or ()


def _validate_public_address(address: str) -> None:
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError as exc:
        raise RemoteFetchError(f"Invalid remote address: {address}") from exc

    public = parsed.is_global and not parsed.is_multicast
    if public and isinstance(parsed, ipaddress.IPv6Address):
        # RFC 8215 permits arbitrary translation layouts within this local prefix.
        public = not parsed.is_site_local and parsed not in _NAT64_LOCAL_USE
        public = public and all(ip.is_global and not ip.is_multicast for ip in _embedded_ipv4(parsed))
    if not public:
        raise RemoteFetchError(f"Remote media URL resolves to a non-public address: {address}")


def _public_addresses(host: str, port: int | None) -> Sequence[tuple[int, int, int, str, tuple[Any, ...]]]:
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not addresses:
        raise socket.gaierror("No addresses")
    for *_, address in addresses:
        _validate_public_address(str(address[0]))
    return addresses


def _http_endpoint(url: str) -> tuple[str, int]:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise RemoteFetchError("Remote media URL contains an invalid port") from exc

    if parsed.scheme not in {"http", "https"}:
        raise RemoteFetchError("Remote media URL must use http or https")
    if not parsed.hostname:
        raise RemoteFetchError("Remote media URL must include a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise RemoteFetchError("Remote media URL must not include credentials")
    return parsed.hostname, port or (443 if parsed.scheme == "https" else 80)


def _validate_public_url(url: str) -> None:
    host, port = _http_endpoint(url)
    try:
        ipaddress.ip_address(host)
    except ValueError:
        try:
            _public_addresses(host, port)
        except socket.gaierror as exc:
            raise RemoteFetchError(f"Unable to resolve remote media hostname: {host}") from exc
    else:
        _validate_public_address(host)


def _response_peer_address(response: requests.Response) -> str | None:
    """Handle both an active urllib3 connection and a socket detached into the response."""
    for path in ("_connection.sock", "_fp.fp.raw._sock"):
        with suppress(AttributeError):
            peer = attrgetter(path)(response.raw).getpeername()
            return str(peer[0]) if peer else None
    return None


def _validate_connected_peer(response: requests.Response) -> None:
    address = _response_peer_address(response)
    if address is None:
        raise RemoteFetchError("Unable to verify the remote media connection peer")
    _validate_public_address(address)


class _PublicHTTPConnection(HTTPConnection):
    def _configure_socket(self, sock: socket.socket) -> None:
        if isinstance(self.timeout, (int, float)) or self.timeout is None:
            sock.settimeout(self.timeout)
        for option in self.socket_options or ():
            sock.setsockopt(*option)
        if self.source_address:
            sock.bind(self.source_address)

    def _new_conn(self) -> socket.socket:
        """Resolve once, check every address, then connect to an exact sockaddr.

        Keep the connection's host unchanged for Host, SNI and certificate
        verification. Every new socket (including reconnects) uses this policy.
        """
        try:
            last_error: OSError | None = None
            for family, socktype, proto, _, address in _public_addresses(self.host, self.port):
                sock = socket.socket(family, socktype, proto)
                try:
                    self._configure_socket(sock)
                    sock.connect(address)
                    return sock
                except OSError as exc:
                    last_error = exc
                    sock.close()
            raise OSError("Unable to connect to a public media address") from last_error
        except OSError as exc:
            raise NewConnectionError(self, str(exc)) from exc


class _PublicHTTPSConnection(_PublicHTTPConnection, HTTPSConnection):
    """HTTPS keeps urllib3's TLS handling with the public-only socket factory."""


# urllib3 marks socket defaults final on its concrete classes, while its pool
# protocols describe the same attribute as writable. The runtime classes match.
class _PublicHTTPPool(HTTPConnectionPool):
    ConnectionCls = cast("type[BaseHTTPConnection]", _PublicHTTPConnection)


class _PublicHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = cast("type[BaseHTTPSConnection]", _PublicHTTPSConnection)


class _PublicHTTPAdapter(HTTPAdapter):
    def init_poolmanager(self, connections: int, maxsize: int, block: bool = False, **kwargs: Any) -> None:
        super().init_poolmanager(connections, maxsize, block=block, **kwargs)
        # Do not mutate urllib3's process-global pool-class map.
        self.poolmanager.pool_classes_by_scheme = {"http": _PublicHTTPPool, "https": _PublicHTTPSPool}


class _MediaSession(requests.Session):
    @override
    def get_redirect_target(self, resp: requests.Response) -> None:
        # Even with allow_redirects=False, requests reads the entire redirect
        # body to prepare response.next. Resolve Location ourselves instead.
        return None


def _new_session() -> requests.Session:
    session = _MediaSession()
    # Media URLs must not inherit user credentials or route through ambient proxies.
    session.trust_env = False
    session.mount("http://", _PublicHTTPAdapter())
    session.mount("https://", _PublicHTTPAdapter())
    session.headers["User-Agent"] = "instructor-remote-media/1"
    return session


@contextmanager
def _stream(url: str, timeout: float, *, probe: bool = False) -> Generator[tuple[requests.Response, str]]:
    """Close every hop without buffering its body, including rejected HEAD requests."""
    with closing(_new_session()) as session:
        method = "HEAD" if probe else "GET"
        target = url
        remaining = MAX_REDIRECTS
        while remaining >= 0:
            _validate_public_url(target)
            response = session.request(method, target, allow_redirects=False, stream=True, timeout=timeout)
            with closing(response):
                _validate_connected_peer(response)
                if method == "HEAD" and response.status_code in (405, 501):
                    method, target, remaining = "GET", url, MAX_REDIRECTS
                    continue
                if response.status_code not in _REDIRECT_STATUSES:
                    response.raise_for_status()
                    yield response, target
                    return
                location = response.headers.get("Location")
                if not location:
                    raise RemoteFetchError("Remote media redirect is missing a location")
                target = urljoin(target, location)
                remaining -= 1
        raise RemoteFetchError(f"Remote media URL exceeded {MAX_REDIRECTS} redirects")


def probe_remote_content_type(url: str, *, timeout: int | float = 30) -> str | None:
    """Inspect public media without downloading its body."""
    with _stream(url, timeout, probe=True) as (response, _):
        return _normalize_media_type(response.headers.get("Content-Type")) or None


def fetch_remote_content(url: str, *, max_bytes: int, timeout: int | float = 30) -> RemoteContent:
    """Bound both declared and decoded bytes, even if the server understates the size."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be an integer greater than zero")
    with _stream(url, timeout) as (response, final_url):
        declared = response.headers.get("Content-Length", "0").strip(" \t")
        if not declared.isascii() or not declared.isdecimal():
            raise RemoteFetchError("Remote media response has an invalid Content-Length")
        limit_error = f"Remote media exceeds the {max_bytes}-byte limit"
        length = declared.lstrip("0") or "0"
        if len(length) > len(str(max_bytes)) or int(length) > max_bytes:
            raise RemoteFetchError(limit_error)
        data = BytesIO()
        for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
            if data.tell() + len(chunk) > max_bytes:
                raise RemoteFetchError(limit_error)
            data.write(chunk)
        mime = _normalize_media_type(response.headers.get("Content-Type")) or None
        return RemoteContent(data.getvalue(), mime, final_url)
