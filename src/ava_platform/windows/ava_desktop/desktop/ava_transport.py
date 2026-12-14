"""Cancellable transactions and HTTP transport adapters."""

import http.client
import socket
import ssl
import threading
from typing import Any, Callable, Optional
import urllib.error
import urllib.parse


class TransportCancelledError(RuntimeError):
    """Cancelled transaction with optional usage bytes for accounting only."""

    def __init__(self, reason: str, *, sent: bool = True, response: Any = None):
        super().__init__(reason)
        self.sent = sent
        self.response = response


class CancellableHTTPTransaction:
    """Real stdlib http.client transaction whose underlying socket is actively closed on cancel()."""

    def __init__(self, req: Any, timeout: float = 25.0):
        self.req = req
        self.timeout = float(timeout)
        self._tx_lock = threading.Lock()
        self._cancelled = False
        self._conn: Optional[http.client.HTTPConnection] = None
        self._sock: Any = None

    @property
    def cancelled(self) -> bool:
        with self._tx_lock:
            return self._cancelled

    def cancel(self) -> None:
        with self._tx_lock:
            self._cancelled = True
            conn = self._conn
            sock = getattr(conn, "sock", None) if conn is not None else None
            if sock is None:
                sock = self._sock
        # Close the published TCP/TLS socket to interrupt blocking I/O.
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def execute(self) -> bytes:
        parsed = urllib.parse.urlsplit(self.req.full_url)
        scheme = (parsed.scheme or "http").lower()
        host = parsed.hostname or ""
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        headers = dict(self.req.header_items())
        body = self.req.data
        method = self.req.get_method()

        with self._tx_lock:
            if self._cancelled:
                raise TransportCancelledError("cancelled_before_connect", sent=False)
            if scheme == "https":
                conn = http.client.HTTPSConnection(host, port, timeout=self.timeout, context=ssl.create_default_context())
            else:
                conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
            # Only the explicit connect() below may open a socket. In particular,
            # request() must not reopen a connection closed by cancel().
            conn.auto_open = False
            self._conn = conn

        try:
            conn.connect()
            with self._tx_lock:
                self._sock = conn.sock
                if self._cancelled:
                    raise TransportCancelledError("cancelled_after_connect", sent=False)
            if hasattr(self,'before_write'):
                self.before_write()
            conn.request(method, path, body=body, headers=headers)
            if hasattr(self,'after_write'):
                self.after_write()
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status >= 400:
                raise urllib.error.HTTPError(self.req.full_url, resp.status, resp.reason, resp.headers, None)
            if self.cancelled:
                raise TransportCancelledError("cancelled_in_flight", response=raw)
            return raw
        except TransportCancelledError:
            raise
        except Exception:
            if self.cancelled:
                raise TransportCancelledError("cancelled_in_flight")
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass


class HTTPTransport:
    """Default cancellable HTTP transport (stdlib http.client) sharing AVARuntime's privacy boundary."""

    def accept(self, req: Any, timeout: float = 25.0) -> CancellableHTTPTransaction:
        return CancellableHTTPTransaction(req, timeout=timeout)


class _CallableTransportTransaction:
    """Wraps a simple callable transport_fn(req, timeout) into a cancellable transaction."""

    def __init__(self, fn: Callable[[Any, int], Any], req: Any, timeout: float):
        self._fn = fn
        self._req = req
        self._timeout = timeout
        self._tx_lock = threading.Lock()
        self._cancelled = False
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        with self._tx_lock:
            self._cancelled = True
        self.cancel_event.set()

    def execute(self) -> bytes:
        with self._tx_lock:
            if self._cancelled:
                raise TransportCancelledError("cancelled_before_execute", sent=False)
        raw = self._fn(self._req, self._timeout)
        raw = raw if isinstance(raw, (bytes, bytearray)) else str(raw).encode("utf-8")
        if self.cancel_event.is_set():
            raise TransportCancelledError("cancelled_in_flight", response=raw)
        return raw


class _CallableTransportAdapter:
    def __init__(self, fn: Callable[[Any, int], Any]):
        self._fn = fn

    def accept(self, req: Any, timeout: float = 25.0) -> _CallableTransportTransaction:
        return _CallableTransportTransaction(self._fn, req, timeout)


def as_cancellable_transport(transport: Any = None) -> Any:
    if transport is None:
        return HTTPTransport()
    if hasattr(transport, "accept") and callable(transport.accept):
        return transport
    if callable(transport):
        return _CallableTransportAdapter(transport)
    return HTTPTransport()
