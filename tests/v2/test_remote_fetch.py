"""Remote media bounds and address validation (000d893e, 6f2a34bb, 5ea35cdb)."""

from __future__ import annotations

import base64
import ipaddress
import socket
from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import pytest
import requests
from hypothesis import example, given, strategies as st

from instructor.v2.core import remote

PUBLIC = "93.184.216.34"
URL = "https://media.example/file"


def peer_socket(address):
    return SimpleNamespace(getpeername=lambda: (address, 443))


def reply(*, status_code=200, headers=None, chunks=(), peer=PUBLIC) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.headers.update(headers or {})
    raw = Mock(_connection=SimpleNamespace(sock=peer_socket(peer) if peer else None), _fp=None)
    raw.stream.return_value = iter(chunks)
    response.raw = raw
    return response


@contextmanager
def respond(*responses: requests.Response) -> Generator[Mock, None, None]:
    session = Mock(spec=requests.Session)
    session.request.side_effect = responses
    with patch.object(remote, "_new_session", return_value=session):
        try:
            yield session.request
        finally:
            session.close.assert_called_once_with()
            for call, response in zip(session.request.call_args_list, responses, strict=True):
                assert call.kwargs["stream"] and not call.kwargs["allow_redirects"]
                raw = cast(Mock, response.raw)
                raw.release_conn.assert_called_once_with()
                if call.args[0] == "HEAD" or response.status_code != 200:
                    raw.stream.assert_not_called()


@pytest.fixture(autouse=True)
def public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *_args, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC, 443))]
    )


def test_public_transport_connects_to_the_validated_address(monkeypatch: pytest.MonkeyPatch) -> None:
    sock = Mock(spec=socket.socket)
    monkeypatch.setattr(socket, "socket", lambda *_args: sock)
    option = (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    connection = remote._PublicHTTPSConnection("media.example", 443, timeout=2, socket_options=[option])

    assert connection._new_conn() is sock
    sock.settimeout.assert_called_once_with(2)
    sock.setsockopt.assert_called_once_with(*option)
    sock.connect.assert_called_once_with((PUBLIC, 443))
    # A default-timeout sentinel leaves the operating system setting intact.
    sock.reset_mock()
    monkeypatch.setattr(connection, "timeout", object())
    assert connection._new_conn() is sock
    sock.settimeout.assert_not_called()


def test_session_never_buffers_a_redirect_body() -> None:
    # Requests normally reads the body even with allow_redirects=False.
    raw = Mock(_original_response=None)
    raw.stream.side_effect = AssertionError("redirect body was read")
    redirect = requests.Response()
    redirect.status_code = 302
    redirect.headers["Location"] = "/next"
    redirect.raw = raw
    with remote._new_session() as session:
        assert not session.trust_env
        with patch.object(session.get_adapter(URL), "send", return_value=redirect):
            with session.get(URL, stream=True, allow_redirects=False) as response:
                assert response.headers["Location"] == "/next"
    raw.stream.assert_not_called()
    raw.close.assert_called_once()


def test_rejects_private_urls_without_sending(monkeypatch: pytest.MonkeyPatch) -> None:
    dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7", 443))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: dns)
    for url in (URL, "http://127.0.0.1"):
        with respond(), pytest.raises(remote.RemoteFetchError, match="non-public"):
            remote.fetch_remote_content(url, max_bytes=1024)
        with respond(), pytest.raises(remote.RemoteFetchError, match="non-public"):
            remote.probe_remote_content_type(url)


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (reply(peer=None), "verify.*connection peer"),
        (reply(peer="127.0.0.1"), "non-public"),
        (reply(status_code=302), "missing a location"),
        (reply(status_code=302, headers={"Location": "http://169.254.169.254"}), "non-public"),
    ],
)
def test_blocks_unsafe_response(response: requests.Response, reason: str) -> None:
    with respond(response), pytest.raises(remote.RemoteFetchError, match=reason):
        remote.fetch_remote_content(URL, max_bytes=4)


@given(st.lists(st.binary(max_size=20), max_size=8), st.integers(1, 100), st.none() | st.integers(0, 120))
@example([b"", b"ok"], 2, None)
def test_limits_declared_and_streamed_bytes(chunks: list[bytes], limit: int, declared: int | None) -> None:
    """000d893e. Neither chunking nor a false Content-Length can bypass the limit."""
    body = b"".join(chunks)
    headers = {} if declared is None else {"Content-Length": str(declared)}
    with respond(reply(headers=headers, chunks=chunks)):
        if max(declared or 0, len(body)) > limit:
            with pytest.raises(remote.RemoteFetchError, match=f"{limit}-byte limit"):
                remote.fetch_remote_content(URL, max_bytes=limit)
        else:
            assert remote.fetch_remote_content(URL, max_bytes=limit) == remote.RemoteContent(body, None, URL)


@pytest.mark.parametrize("length", ["invalid", "-1", "1_2", "１２", ""])
def test_rejects_invalid_content_length(length: str) -> None:
    with (
        respond(reply(headers={"Content-Length": length})),
        pytest.raises(remote.RemoteFetchError, match="invalid Content-Length"),
    ):
        remote.fetch_remote_content(URL, max_bytes=1)


def test_large_decimal_headers_do_not_require_unbounded_integer_parsing():
    with (
        respond(reply(headers={"Content-Length": "9" * 5000})),
        pytest.raises(remote.RemoteFetchError, match="byte limit"),
    ):
        remote.fetch_remote_content(URL, max_bytes=1)
    with respond(reply(headers={"Content-Length": "0" * 5000 + "1"})):
        remote.fetch_remote_content(URL, max_bytes=1)


@given(
    st.lists(st.sampled_from([301, 302, 303, 307, 308]), max_size=6),
    st.sampled_from(["Image/PNG", "AUDIO/X-Wav", "Application/PDF"]),
    st.text(max_size=32),
)
def test_redirect_chain_is_bounded(statuses: list[int], mime: str, parameters: str) -> None:
    """000d893e, 6f2a34bb. Only the final public response determines the normalized type."""
    hops = [reply(status_code=n, headers={"Location": f"/{i}"}) for i, n in enumerate(statuses)]
    if len(hops) > remote.MAX_REDIRECTS:
        with respond(*hops), pytest.raises(remote.RemoteFetchError, match="exceeded.*redirects"):
            remote.fetch_remote_content(URL, max_bytes=7)
    else:
        ok = reply(headers={"Content-Type": f" {mime} ;{parameters}"}, chunks=[b"png", b"data"])
        final = f"https://media.example/{len(hops) - 1}" if hops else URL
        with respond(*hops, ok):
            assert remote.fetch_remote_content(URL, max_bytes=7) == remote.RemoteContent(
                b"pngdata", mime.lower(), final
            )


@pytest.mark.parametrize("status", [200, 405, 501, 404])
def test_probe_falls_back_only_when_head_is_unsupported(status: int) -> None:
    ok = reply(headers={"Content-Type": "Audio/WAV; rate=44100"})
    if status == 404:
        with respond(reply(status_code=status)), pytest.raises(requests.HTTPError):
            remote.probe_remote_content_type(URL)
        return
    prefix = [] if status == 200 else [reply(status_code=status)]
    with respond(*prefix, ok) as request:
        assert remote.probe_remote_content_type(URL) == "audio/wav"
        verbs = [call.args[0] for call in request.call_args_list]
        assert verbs == (["HEAD", "GET"] if prefix else ["HEAD"])


def test_probe_cannot_redirect_to_private_address_on_fallback() -> None:
    redirect = reply(status_code=302, headers={"Location": "http://127.0.0.1"})
    with respond(reply(status_code=405), redirect), pytest.raises(remote.RemoteFetchError):
        remote.probe_remote_content_type(URL)


def test_anthropic_uppercase_url_downloads_pdf_through_public_transport() -> None:
    from instructor.v2.core.multimodal import PDF

    with respond(reply(chunks=[b"%PDF-1.4"])) as request:
        document = PDF(source=URL.upper()).to_anthropic()
        assert base64.b64decode(document["source"]["data"]) == b"%PDF-1.4"
        assert request.call_args.args == ("GET", URL.upper())


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("file:///tmp/image.png", "http or https"),
        ("https:///image.png", "hostname"),
        ("https://user:secret@example.com/image.png", "credentials"),
        ("https://example.com:invalid/image.png", "invalid port"),
    ],
)
def test_rejects_malformed_or_credentialed_urls(url: str, message: str) -> None:
    with pytest.raises(remote.RemoteFetchError, match=message):
        remote._validate_public_url(url)


def test_accepts_public_literal_address() -> None:
    remote._validate_public_url("https://93.184.216.34/image.png")


def test_rejects_invalid_address_value() -> None:
    with pytest.raises(remote.RemoteFetchError, match="Invalid remote address"):
        remote._validate_public_address("not-an-address")


@pytest.mark.parametrize("result", [socket.gaierror(), []])
def test_rejects_unresolvable_hostname(result):
    with (
        patch.object(socket, "getaddrinfo", side_effect=[result]),
        pytest.raises(remote.RemoteFetchError, match="resolve"),
    ):
        remote._validate_public_url("http://missing.example/image.png")


@given(st.integers(max_value=0) | st.booleans() | st.floats())
@example(float("nan"))
def test_rejects_unbounded_or_invalid_limits_before_io(limit) -> None:
    with patch.object(remote, "_new_session") as start, pytest.raises(ValueError, match="greater than zero"):
        remote.fetch_remote_content(URL, max_bytes=limit)
    start.assert_not_called()


def test_peer_can_be_detached_into_the_response():
    response = reply(peer=None, chunks=[b"x"])
    cast(Mock, response.raw)._fp = SimpleNamespace(
        fp=SimpleNamespace(raw=SimpleNamespace(_sock=peer_socket("8.8.4.4")))
    )
    with respond(response):
        assert remote.fetch_remote_content(URL, max_bytes=1).content == b"x"


def assert_blocked(v6):
    with pytest.raises(remote.RemoteFetchError, match="non-public"):
        remote._validate_public_url(f"https://[{v6}]/latest/meta-data/")


@given(st.ip_addresses(network="fec0::/10") | st.ip_addresses(network="64:ff9b:1::/48"))
@example("64:ff9b:1:a9fe:a9:fe00::")
@example("64:ff9b:1:808:8:800::")
@example("64:ff9b:1:808:8:800:a9fe:a9fe")
@example("64:ff9b:1:ffff:ffff:ffff:808:808")
def test_site_local_and_local_nat64_are_unsafe_regardless_of_prefix_layout(address):
    assert_blocked(address)


@pytest.mark.parametrize("address", ["2606:4700:4700::1111", "64:ff9b::808:808"])
def test_public_ipv6_or_nat64_egress_works(address):
    remote._validate_public_url(f"https://[{address}]/image.png")


@given(st.ip_addresses(v=4))
@example(ipaddress.IPv4Address("169.254.169.254"))
@example(ipaddress.IPv4Address("127.0.0.1"))
@example(ipaddress.IPv4Address("10.0.0.1"))
@example(ipaddress.IPv4Address("8.8.8.8"))
@example(ipaddress.IPv4Address(0))
@example(ipaddress.IPv4Address(1))
def test_transition_formats_cannot_hide_a_private_destination(v4):
    """6f2a34bb, 5ea35cdb. Check both Teredo endpoints and every supported IPv4 embedding."""
    public = ipaddress.IPv4Address("8.8.8.8")
    envelopes = {
        ipaddress.IPv6Address(int(v4)): (v4,) if int(v4) > 1 else (),
        ipaddress.IPv6Address(f"::ffff:{v4}"): (v4,),
        ipaddress.IPv6Address(f"64:ff9b::{v4}"): (v4,),
        ipaddress.IPv6Address(b"\x20\x02" + v4.packed + bytes(10)): (v4,),
    }
    for server, client in ((v4, public), (public, v4)):
        scrambled = bytes(octet ^ 255 for octet in client.packed)
        teredo = b"\x20\x01\0\0" + server.packed + bytes(4) + scrambled
        envelopes[ipaddress.IPv6Address(teredo)] = (server, client)
    for v6, expected in envelopes.items():
        assert remote._embedded_ipv4(v6) == expected
        if not v4.is_global or v4.is_multicast:
            assert_blocked(v6)
