"""The HTTP side of ``transport="http-media"``: requests that a Ctrl-C ends.

Imported only by a firing of the transport, and only where ``httpx`` is
installed (wfpy's ``agent`` extra): ``_http_media_runtime`` imports it inside
the firing, and says which extra to install when it cannot.

``httpx`` builds the requests (JSON, multipart) and reads the replies; the
sockets are wfpy's own. ``httpx``'s transport keeps its sockets to itself,
and a socket that another thread closes does not wake a thread blocked in a
read of it, so a cancel could not end a request that waits for a server's
image. Here an ``httpcore`` connection pool runs on a network backend of
this module (``_Backend``), which hands every socket it opens to the
firing's ``_Abort``: a cancel shuts each one down (``SHUT_RDWR``), which ends
a read or a write in progress on any thread, and the server sees the
connection close. A connect is made without blocking and looks at the
cancel every ``_POLL_S``; only the name lookup before it (``getaddrinfo``)
cannot be cut short.

Every wait has a bound: the request's deadline (``timeout_ms`` from the
request's start, for the connect, the request, the server's work and the
reply alike) and the cancel. The wait between two attempts sleeps
``_POLL_S`` at a time and looks at the cancel each time. On the main thread
(a firing in a ``loop()`` or ``if_()`` body), a Ctrl-C raises
``KeyboardInterrupt`` from the read itself, and the firing shuts its
sockets on the way out.

Nothing here takes a lock that another thread holds across a wait: the
sockets are kept under a ``_Guard`` taken for a set's update only, as the
model host client's rule is for the main thread's waits.

httpx and httpcore log each request: its URL whole (a reply URL's user name,
password and signature among it) at the level ``INFO`` that ``wfpy run``
sets, and the reply's headers at ``DEBUG`` (``--verbose``). Their records of
a request of this module are dropped (`_QUIET`, on the thread that makes the
request, for its span only): a firing's own lines are said by its `_Said`
(``_http_media_runtime``), with the key and those left out.
"""

from __future__ import annotations

import errno
import ipaddress
import logging
import select
import socket
import ssl
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import httpcore
import httpx

from wfpy._model_host_client import _Guard

#: How often a wait looks at the cancel: a connect, and the sleep between
#: two attempts.
_POLL_S = 0.1


class _Quiet(logging.Filter):
    """Drops a record of httpx's or httpcore's loggers while this thread
    makes a request of this module (see the module's docstring); another
    thread's, or another transport's, records pass.

    A span (``Session.exchange``, ``Session.close``) names its own frame in
    the thread's ``local.span``, set and put back by a store with no Python
    call around it, and a record is dropped only while that frame is on the
    thread's stack. An interrupt that leaves a span named (one between the
    store's operands in a ``finally`` and the store itself) leaves the
    name of a frame that has returned: nothing more is dropped."""

    def __init__(self) -> None:
        super().__init__()
        self.local = threading.local()

    @property
    def on(self) -> bool:
        """Whether this thread's records are dropped now."""
        span = getattr(self.local, "span", None)
        if span is None:
            return False
        frame: Any = sys._getframe(1)
        while frame is not None:
            if frame is span:
                return True
            frame = frame.f_back
        return False

    def filter(self, record: logging.LogRecord) -> bool:
        return not self.on

    def install(self) -> None:
        """On every logger of the two libraries there is: they are made when
        their modules are imported, which is before a request."""
        names = {"httpx", "httpcore"} | {
            name
            for name in list(logging.Logger.manager.loggerDict)
            if name.split(".", 1)[0] in ("httpx", "httpcore")
        }
        for name in names:
            logger = logging.getLogger(name)
            if self not in logger.filters:
                logger.addFilter(self)


_QUIET = _Quiet()


class Interrupted(RuntimeError):
    """The run was interrupted while the request was in flight."""


class RefusedAddress(RuntimeError):
    """A URL of a public server's reply names an address of this machine or
    of its private network, which wfpy does not fetch."""


class TooLarge(RuntimeError):
    """A reply past the bound on its bytes."""


class Unverified(RuntimeError):
    """The server's certificate could not be verified: nothing was sent,
    and a second attempt would meet the same certificate."""


class Deadline(RuntimeError):
    """The request's deadline passed (``timeout_ms`` from its start)."""


class _Abort:
    """A firing's sockets, which a cancel shuts down from any thread, and
    the deadline of the request in progress."""

    def __init__(self) -> None:
        self._guard = _Guard()
        self._sockets: set[socket.socket] = set()
        self.cancelled = False
        self.deadline = float("inf")
        #: The addresses the firing connected to, for the rule on a reply's
        #: URL (`_is_public`).
        self.peers: set[str] = set()

    def start(self, timeout_s: float) -> None:
        self.deadline = time.monotonic() + timeout_s

    def left(self) -> float:
        return self.deadline - time.monotonic()

    def bounded(self, timeout: float | None) -> float:
        """The time an operation may take: its own timeout, within the
        request's deadline."""
        if self.cancelled:
            raise Interrupted("the run was interrupted")
        left = self.left()
        if left <= 0:
            raise Deadline("the request's deadline passed")
        return left if timeout is None else min(timeout, left)

    def hold(self, sock: socket.socket) -> None:
        with self._guard:
            cancelled = self.cancelled
            if not cancelled:
                self._sockets.add(sock)
        if cancelled:
            _shut(sock)
            raise Interrupted("the run was interrupted")

    def drop(self, sock: socket.socket) -> None:
        with self._guard:
            self._sockets.discard(sock)

    def cancel(self) -> None:
        """End every request of the firing: from any thread, more than once."""
        with self._guard:
            self.cancelled = True
            sockets = list(self._sockets)
        for sock in sockets:
            _shut(sock)


def _shut(sock: socket.socket) -> None:
    """Shut a socket down both ways: a read or a write blocked in another
    thread returns. The base class's own method, which an ``SSLSocket``
    does not override with one that drops its TLS state under the reader."""
    try:
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except OSError:  # not connected yet, or closed
        pass


#: The IPv4 networks that are not the internet's unicast space: IANA's
#: special-purpose registry (this network, private, shared, loopback,
#: link-local, protocol assignments, documentation, benchmarking, the 6to4
#: relay), multicast, reserved and broadcast. Written out rather than read
#: from ``ipaddress``'s ``is_global``, whose answers have changed between
#: Python releases and which counts ``::a00:1`` (10.0.0.1 in the deprecated
#: IPv4-compatible form) as global.
_NOT_PUBLIC_V4 = tuple(
    ipaddress.IPv4Network(net)
    for net in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
    )
)
#: IPv6 global unicast (RFC 4291), and in it the networks that are not the
#: internet's: IETF protocol assignments (Teredo among them), documentation.
_GLOBAL_UNICAST_V6 = ipaddress.IPv6Network("2000::/3")
_NOT_PUBLIC_V6 = tuple(
    ipaddress.IPv6Network(net) for net in ("2001::/23", "2001:db8::/32", "3fff::/20")
)
#: The IPv6 forms that hold an IPv4 address in their last 32 bits: mapped,
#: compatible (deprecated), translated (SIIT) and NAT64's well-known prefix.
#: Such an address is the internet's only when the IPv4 one is.
_EMBEDDING_V4 = tuple(
    ipaddress.IPv6Network(net)
    for net in ("::ffff:0:0/96", "::/96", "::ffff:0:0:0/96", "64:ff9b::/96")
)
#: 6to4 (RFC 3056): the IPv4 address in bits 16 to 48.
_SIX_TO_FOUR = ipaddress.IPv6Network("2002::/16")


def _is_public(address: str) -> bool:
    """Whether an address is one of the internet's: global unicast, not
    this machine's, nor a private, link-local, shared, reserved or
    documentation network's; an IPv6 form that holds an IPv4 address only
    when that address is the internet's."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        return not any(ip in net for net in _NOT_PUBLIC_V4)
    if any(ip in net for net in _EMBEDDING_V4):
        return _is_public(str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)))
    if ip in _SIX_TO_FOUR:
        return _is_public(str(ipaddress.IPv4Address((int(ip) >> 80) & 0xFFFFFFFF)))
    return ip in _GLOBAL_UNICAST_V6 and not any(ip in net for net in _NOT_PUBLIC_V6)


class _Stream(httpcore.NetworkStream):
    """A connected socket, each read and write bounded by the deadline."""

    def __init__(self, sock: socket.socket, abort: _Abort) -> None:
        self._sock = sock
        self._abort = abort

    def _failed(
        self, exc: BaseException, timeout_type: type[Exception], error_type: type[Exception]
    ) -> Exception:
        if self._abort.cancelled:
            return Interrupted("the run was interrupted")
        if isinstance(exc, TimeoutError):
            return timeout_type(str(exc) or "timed out")
        return error_type(str(exc))

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        try:
            self._sock.settimeout(self._abort.bounded(timeout))
            data = self._sock.recv(max_bytes)
        except OSError as exc:
            raise self._failed(exc, httpcore.ReadTimeout, httpcore.ReadError) from exc
        if not data and self._abort.cancelled:
            raise Interrupted("the run was interrupted")
        return data

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        view = memoryview(buffer)
        while view:
            try:
                self._sock.settimeout(self._abort.bounded(timeout))
                sent = self._sock.send(view)
            except OSError as exc:
                raise self._failed(exc, httpcore.WriteTimeout, httpcore.WriteError) from exc
            view = view[sent:]

    def close(self) -> None:
        self._abort.drop(self._sock)
        self._sock.close()

    def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.NetworkStream:
        # Wrapped without the handshake, which detaches the plain socket at
        # once: the wrapped one is held before the handshake waits.
        wrapped = ssl_context.wrap_socket(
            self._sock, server_hostname=server_hostname, do_handshake_on_connect=False
        )
        self._abort.drop(self._sock)
        try:
            self._abort.hold(wrapped)
            wrapped.settimeout(self._abort.bounded(timeout))
            wrapped.do_handshake()
        except OSError as exc:
            self._abort.drop(wrapped)
            wrapped.close()
            if isinstance(exc, ssl.SSLCertVerificationError) and not self._abort.cancelled:
                raise Unverified(
                    f"{server_hostname}: {exc.verify_message or exc.reason or exc}"
                ) from exc
            raise self._failed(exc, httpcore.ConnectTimeout, httpcore.ConnectError) from exc
        except BaseException:
            self._abort.drop(wrapped)
            wrapped.close()
            raise
        return _Stream(wrapped, self._abort)

    def get_extra_info(self, info: str) -> Any:
        if info == "ssl_object":
            # What httpcore asks the negotiated protocol of.
            return self._sock if isinstance(self._sock, ssl.SSLSocket) else None
        if info == "client_addr":
            return self._sock.getsockname()
        if info == "server_addr":
            return self._sock.getpeername()
        if info == "socket":
            return self._sock
        if info == "is_readable":
            # A kept connection the server closed: readable with nothing to
            # read. httpcore then opens another.
            try:
                readable, _, _ = select.select([self._sock], [], [], 0)
            except (OSError, ValueError):
                return True
            return bool(readable)
        return None


class _Backend(httpcore.NetworkBackend):
    """Opens the sockets of a firing's requests, each held by its abort.
    ``public_only``: refuse an address that is not the internet's."""

    def __init__(self, abort: _Abort, public_only: bool) -> None:
        self._abort = abort
        self._public_only = public_only

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        self._abort.bounded(timeout)
        try:
            found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise httpcore.ConnectError(f"{host}: {exc}") from exc
        errors: list[str] = []
        refused: list[str] = []
        for family, kind, proto, _, address in found:
            ip = str(address[0])
            if self._public_only and not _is_public(ip):
                refused.append(ip)
                continue
            sock = socket.socket(family, kind, proto)
            try:
                self._abort.hold(sock)
                for option in socket_options or ():
                    sock.setsockopt(*option)
                _connect(sock, address, self._abort, timeout)
            except (OSError, httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                self._abort.drop(sock)
                sock.close()
                if self._abort.cancelled:
                    raise Interrupted("the run was interrupted") from exc
                if isinstance(exc, httpcore.ConnectTimeout):
                    raise
                errors.append(f"{ip}: {exc}")
                continue
            except BaseException:
                self._abort.drop(sock)
                sock.close()
                raise
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._abort.peers.add(ip)
            return _Stream(sock, self._abort)
        if refused and not errors:
            raise RefusedAddress(
                f"{host} is at {', '.join(sorted(set(refused)))}, an address of this machine or "
                "of a private network, and the server that named it is on the internet"
            )
        raise httpcore.ConnectError("; ".join(errors) or f"{host}: no address")

    def connect_unix_socket(
        self, path: str, timeout: float | None = None, socket_options: Iterable[Any] | None = None
    ) -> httpcore.NetworkStream:
        raise httpcore.ConnectError("http-media connects to no Unix socket")

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def _connect(sock: socket.socket, address: Any, abort: _Abort, timeout: float | None) -> None:
    """Connect without blocking, looking at the cancel every ``_POLL_S``."""
    sock.setblocking(False)
    code = sock.connect_ex(address)
    if code not in (0, errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EALREADY):
        raise httpcore.ConnectError(errno.errorcode.get(code, str(code)) + f" ({code})")
    limit = time.monotonic() + abort.bounded(timeout)
    while code != 0:
        if abort.cancelled:
            raise Interrupted("the run was interrupted")
        left = limit - time.monotonic()
        if left <= 0:
            raise httpcore.ConnectTimeout("the connect timed out")
        _, writable, failed = select.select([], [sock], [sock], min(_POLL_S, left))
        if writable or failed:
            code = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            if code:
                raise httpcore.ConnectError(
                    f"{errno.errorcode.get(code, code)}: refused or unreachable"
                )
            break
    sock.setblocking(True)


class _Body(httpx.SyncByteStream):
    def __init__(self, stream: Iterable[bytes]) -> None:
        self._stream = stream

    def __iter__(self) -> Iterator[bytes]:
        yield from self._stream

    def close(self) -> None:
        close = getattr(self._stream, "close", None)
        if callable(close):
            close()


class _Transport(httpx.BaseTransport):
    """httpx's own transport, on the sockets of `_Backend`."""

    def __init__(self, abort: _Abort, public_only: bool) -> None:
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(),
            network_backend=_Backend(abort, public_only),
            max_connections=4,
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        assert isinstance(request.stream, httpx.SyncByteStream)
        sent = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        got = self._pool.handle_request(sent)
        return httpx.Response(
            status_code=got.status,
            headers=got.headers,
            stream=_Body(got.stream),  # type: ignore[arg-type]
            extensions=got.extensions,
        )

    def close(self) -> None:
        self._pool.close()


def origin(url: str | httpx.URL) -> tuple[str, str, int]:
    """Scheme, host and port, the default port written out."""
    parsed = httpx.URL(url)
    scheme = parsed.scheme.lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, parsed.host.lower(), port


class Reply:
    """A reply read whole, within its bound."""

    def __init__(self, status: int, headers: httpx.Headers, body: bytes, url: str) -> None:
        self.status = status
        self.headers = headers
        self.body = body
        self.url = url


class Session:
    """The requests of one firing: the endpoint's key, sent to its origin
    only; the sockets, which ``cancel`` shuts; no redirect followed, no
    proxy or setting read from the environment."""

    def __init__(self, endpoint: str, key: str, timeout_s: float) -> None:
        self._origin = origin(endpoint)
        self._key = key
        self.timeout_s = timeout_s
        self.abort = _Abort()
        self._clients: dict[bool, httpx.Client] = {}
        _QUIET.install()

    def _client(self, public_only: bool) -> httpx.Client:
        client = self._clients.get(public_only)
        if client is None:
            client = httpx.Client(
                transport=_Transport(self.abort, public_only),
                timeout=httpx.Timeout(self.timeout_s),
                follow_redirects=False,
                trust_env=False,
            )
            self._clients[public_only] = client
        return client

    def cancel(self) -> None:
        self.abort.cancel()

    def close(self) -> None:
        self.abort.cancel()
        local = _QUIET.local
        before = getattr(local, "span", None)
        try:
            local.span = sys._getframe()
            for client in self._clients.values():
                try:
                    client.close()
                except Exception:  # noqa: BLE001 - a socket already shut
                    pass
        finally:
            local.span = before
        self._clients.clear()

    def endpoint_is_public(self) -> bool:
        """Whether every address the endpoint's requests reached is the
        internet's (none reached: not public)."""
        return bool(self.abort.peers) and all(_is_public(ip) for ip in self.abort.peers)

    def exchange(
        self,
        method: str,
        url: str,
        *,
        limit: int,
        json: Any = None,
        data: dict[str, str] | None = None,
        files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
        public_only: bool = False,
        sink: Callable[[bytes], None] | None = None,
        deadline_from_now: bool = True,
    ) -> Reply:
        """One request, its reply read to its end or to ``limit`` bytes
        (``TooLarge``). ``sink`` takes the body in chunks instead of the
        reply. The key goes with it only to the endpoint's origin. The
        libraries log nothing of it (`_QUIET`)."""
        local = _QUIET.local
        before = getattr(local, "span", None)
        try:
            local.span = sys._getframe()
            return self._exchange(
                method,
                url,
                limit=limit,
                json=json,
                data=data,
                files=files,
                public_only=public_only,
                sink=sink,
                deadline_from_now=deadline_from_now,
            )
        finally:
            local.span = before

    def _exchange(
        self,
        method: str,
        url: str,
        *,
        limit: int,
        json: Any,
        data: dict[str, str] | None,
        files: list[tuple[str, tuple[str, bytes, str]]] | None,
        public_only: bool,
        sink: Callable[[bytes], None] | None,
        deadline_from_now: bool,
    ) -> Reply:
        headers = {}
        if self._key and origin(url) == self._origin:
            headers["Authorization"] = f"Bearer {self._key}"
        if deadline_from_now:
            self.abort.start(self.timeout_s)
        client = self._client(public_only)
        request = client.build_request(
            method, url, json=json, data=data, files=files, headers=headers
        )
        try:
            response = client.send(request, stream=True)
        except Deadline as exc:
            raise httpcore.ReadTimeout(str(exc)) from exc
        try:
            body = bytearray()
            count = 0
            try:
                for chunk in response.iter_bytes():
                    count += len(chunk)
                    if count > limit:
                        raise TooLarge(f"more than {limit:,} bytes")
                    if sink is not None and 200 <= response.status_code < 300:
                        sink(chunk)
                    else:
                        body.extend(chunk)
            except Deadline as exc:
                raise httpcore.ReadTimeout(str(exc)) from exc
            return Reply(response.status_code, response.headers, bytes(body), url)
        finally:
            response.close()

    def wait(self, seconds: float) -> None:
        """Sleep between two attempts, a cancel ending it within ``_POLL_S``."""
        until = time.monotonic() + seconds
        while True:
            if self.abort.cancelled:
                raise Interrupted("the run was interrupted")
            left = until - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(_POLL_S, left))


#: What a failure before any byte of the request reached the server is: it
#: cannot have made or billed anything, and is tried again.
NOT_SENT = (httpcore.ConnectError, httpcore.ConnectTimeout)
#: A failure after the request may have reached it: never sent again.
MAY_HAVE_RUN = (httpcore.TimeoutException, httpcore.NetworkError, httpcore.ProtocolError)
TIMED_OUT = (httpcore.ReadTimeout, httpcore.WriteTimeout, httpcore.PoolTimeout)
