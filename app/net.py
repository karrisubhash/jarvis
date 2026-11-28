"""A keep-alive HTTPS opener, shared by the speech and language-model clients.

`urllib.request.urlopen` opens a new connection for every request: DNS, TCP and TLS setup
each time, which costs a few hundred milliseconds on a weak Wi-Fi - and one request needs
two or three (speech, then each model call). This opener keeps one connection per host open
and reuses it. It looks like `urlopen` to its callers: it takes a `urllib.request.Request`,
returns a response usable in a `with` block (`.read()`, `.headers`, `.status`), and raises
`urllib.error.HTTPError` / `URLError` / `TimeoutError` exactly as urlopen does, so the error
handling the clients already have keeps working.
"""

from __future__ import annotations

import http.client
import io
import ipaddress
import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

log = logging.getLogger("jarvis.net")

# Servers close idle connections after a while; one that has been idle longer than this is
# not worth trying (the retry below covers one that died sooner).
_MAX_IDLE_S = 45.0
# Errors that mean "that idle connection had already been closed by the server".
_STALE = (http.client.RemoteDisconnected, http.client.BadStatusLine, http.client.CannotSendRequest,
          http.client.ResponseNotReady, ConnectionResetError, ConnectionAbortedError, BrokenPipeError)

# Some Wi-Fi networks (a hostel's router, say) have a DNS server that can't find an API host. Only then,
# the address is asked of public DNS over HTTPS (JSON API, reached by IP so it needs no DNS itself).
_DOH_ENDPOINTS = ("https://1.1.1.1/dns-query", "https://8.8.8.8/resolve")
_PIN_TTL_S = 600.0
_DOH_RETRY_S = 60.0   # after a failed lookup, don't try again for this long (each try can stall a request)


def resolve_over_https(host: str, timeout: float = 5.0) -> str | None:
    """An IPv4 address for `host` from public DNS over HTTPS, or None if that doesn't work either.
    `timeout` is the total time allowed, shared between the endpoints."""
    for endpoint in _DOH_ENDPOINTS:
        request = urllib.request.Request(f"{endpoint}?name={urllib.parse.quote(host)}&type=A",
                                         headers={"Accept": "application/dns-json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout / len(_DOH_ENDPOINTS)) as response:
                answers = json.loads(response.read()).get("Answer") or []
        except (OSError, ValueError, AttributeError, http.client.HTTPException) as exc:
            log.debug("DNS over HTTPS via %s failed for %s: %s", endpoint, host, exc)
            continue
        for answer in answers:
            try:
                if answer.get("type") == 1:
                    return str(ipaddress.IPv4Address(answer.get("data")))
            except (ValueError, AttributeError):
                continue
    return None


class _PinnedConnection(http.client.HTTPSConnection):
    """Connects to a fixed address but still checks the certificate against the real host name."""

    def __init__(self, host: str, ip: str, timeout: float | None = None):
        super().__init__(host, timeout=timeout)
        self._ip = ip

    def connect(self) -> None:
        sock = socket.create_connection((self._ip, self.port), self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class Response(io.BytesIO):
    """What `urlopen` returns, as far as the clients use it."""

    def __init__(self, body: bytes, status: int, headers: Any, url: str):
        super().__init__(body)
        self.status = status
        self.headers = headers
        self.url = url

    def __enter__(self) -> "Response":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False


class KeepAliveOpener:
    def __init__(self, max_idle_s: float = _MAX_IDLE_S):
        self._max_idle_s = max_idle_s
        self._idle: dict[str, tuple[http.client.HTTPSConnection, float]] = {}
        self._pinned: dict[str, tuple[str, float]] = {}   # host -> (address found over HTTPS, valid until)
        self._doh_failed: dict[str, float] = {}           # host -> no new DNS-over-HTTPS try before this time
        self._lock = threading.Lock()

    # -- connections ----------------------------------------------------------------

    def _checkout(self, host: str, timeout: float | None) -> tuple[http.client.HTTPSConnection, bool]:
        with self._lock:
            entry = self._idle.pop(host, None)
            pin = self._pinned.get(host)
            if pin is not None and pin[1] <= time.monotonic():
                del self._pinned[host]
                pin = None
        if entry is not None:
            conn, last_used = entry
            if time.monotonic() - last_used <= self._max_idle_s:
                conn.timeout = timeout
                if conn.sock is not None:
                    conn.sock.settimeout(timeout)
                return conn, True
            conn.close()
        if pin is not None:
            return _PinnedConnection(host, pin[0], timeout), False
        return http.client.HTTPSConnection(host, timeout=timeout), False

    def _pin_over_https(self, host: str, timeout: float | None) -> bool:
        """The network's DNS couldn't find `host`: ask public DNS over HTTPS and use that address for a while."""
        name = urllib.parse.urlsplit("//" + host).hostname
        if not name:
            return False
        try:
            ipaddress.ip_address(name)
            return False                # an address needs no DNS
        except ValueError:
            pass
        with self._lock:
            if self._doh_failed.get(host, 0.0) > time.monotonic():
                return False
        ip = resolve_over_https(name, min(timeout, 5.0) if timeout else 5.0)
        with self._lock:
            if ip is None:
                self._doh_failed[host] = time.monotonic() + _DOH_RETRY_S
                return False
            self._doh_failed.pop(host, None)
            self._pinned[host] = (ip, time.monotonic() + _PIN_TTL_S)
        log.warning("This network's DNS can't find %s; using %s, found over HTTPS", name, ip)
        return True

    def _unpin(self, host: str, conn: http.client.HTTPSConnection) -> None:
        """A connection to the pinned address failed: forget the address, so the next try starts over with DNS."""
        if isinstance(conn, _PinnedConnection):
            with self._lock:
                self._pinned.pop(host, None)

    def _checkin(self, host: str, conn: http.client.HTTPSConnection) -> None:
        with self._lock:
            previous = self._idle.get(host)
            self._idle[host] = (conn, time.monotonic())
        if previous is not None:
            previous[0].close()  # two requests ran at once: keep the newer connection

    def warm(self, url: str, timeout: float = 5.0) -> None:
        """Open the connection now (DNS + TLS), so the next request on it starts at once."""
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or not parsed.netloc:
            return
        try:
            conn, reused = self._checkout(parsed.netloc, timeout)
            if not reused:
                conn.connect()
            self._checkin(parsed.netloc, conn)
        except (OSError, http.client.HTTPException) as exc:
            log.debug("Could not pre-open a connection to %s: %s", parsed.netloc, exc)

    def close(self) -> None:
        with self._lock:
            entries, self._idle = list(self._idle.values()), {}
        for conn, _ in entries:
            conn.close()

    # -- the urlopen look-alike -------------------------------------------------------

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> Response:
        parsed = urllib.parse.urlsplit(request.full_url)
        if parsed.scheme != "https":
            return urllib.request.urlopen(request, timeout=timeout)  # type: ignore[return-value]
        host = parsed.netloc
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        headers = {name: value for name, value in request.header_items()}
        for attempt in (1, 2):
            conn, reused = self._checkout(host, timeout)
            try:
                conn.request(request.get_method(), path or "/", body=request.data, headers=headers)
                raw = conn.getresponse()
                body = raw.read()
            except (socket.timeout, TimeoutError):
                conn.close()
                self._unpin(host, conn)
                raise
            except _STALE as exc:
                conn.close()
                if reused and attempt == 1:
                    continue  # the idle connection had been closed: once more on a fresh one
                self._unpin(host, conn)
                raise urllib.error.URLError(exc) from exc
            except socket.gaierror as exc:
                conn.close()
                if attempt == 1 and self._pin_over_https(host, timeout):
                    continue
                raise urllib.error.URLError(exc) from exc
            except (OSError, http.client.HTTPException) as exc:
                conn.close()
                self._unpin(host, conn)
                raise urllib.error.URLError(exc) from exc
            if raw.will_close:
                conn.close()
            else:
                self._checkin(host, conn)
            response = Response(body, raw.status, raw.msg, request.full_url)
            if raw.status >= 400:
                raise urllib.error.HTTPError(request.full_url, raw.status, raw.reason, raw.msg, response)
            return response
        raise AssertionError("unreachable")


_shared: KeepAliveOpener | None = None
_shared_lock = threading.Lock()


def shared_opener() -> KeepAliveOpener:
    """The one opener the whole program shares, so every client reuses the same connections."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = KeepAliveOpener()
        return _shared
