"""Programs on this computer: whether one listens on a port, and every request sent to one.

A request to a program that is not running fails at once here. ``requests`` alone takes 2 s per address on Windows, 4 s for
"localhost", so a stopped server looked like a slow one. Requests to the internet go through :mod:`localdeploy.internet`.
"""
from __future__ import annotations

import errno
import socket
import struct
import sys
from typing import Any
from urllib.parse import urlsplit

import requests

_SIO_TCP_INITIAL_RTO = 0x98000011
_BUSY = {errno.EAGAIN, errno.EWOULDBLOCK, errno.EINPROGRESS, errno.ETIMEDOUT}  # no answer in time: not a refusal


def _no_syn_retries(sock: socket.socket) -> None:
    """Windows repeats a refused connection for about 2 s before reporting it. Asking for no repeats makes a closed
    local port answer in under a millisecond (measured: 0.3 ms against 2,010 ms), as Linux and macOS always do."""
    import ctypes
    from ctypes import wintypes

    option = ctypes.create_string_buffer(struct.pack("=HBx", 0xFFFF, 0xFE), 4)  # default RTT, no SYN retransmissions
    returned = wintypes.DWORD()
    ctypes.WinDLL("ws2_32").WSAIoctl(ctypes.c_size_t(sock.fileno()), _SIO_TCP_INITIAL_RTO, option, 4, None, 0,
                                     ctypes.byref(returned), None, None)


def _connect(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> int:
    """0 when a program on this local port took a connection, else the error's number."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        if sys.platform == "win32":
            try:
                _no_syn_retries(sock)
            except (OSError, AttributeError):
                pass  # an older Windows: the timeout below still bounds the wait
        sock.settimeout(timeout)
        try:
            return sock.connect_ex((host, int(port)))
        except OSError as exc:
            return exc.errno or errno.ECONNREFUSED


def accepts(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    """True when a program accepts connections on this local port."""
    return _connect(port, host, timeout) == 0


def _has_listener(port: int) -> bool:
    """Whether some program has this port open (6 ms, so it is asked only after a refusal)."""
    import psutil

    try:
        return any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port for c in psutil.net_connections(kind="tcp"))
    except (psutil.Error, OSError):
        return False


def url_listens(url: str) -> bool:
    """False only when no program listens at a loopback URL such as http://127.0.0.1:11434.

    A program with too many connections waiting is not a stopped one. Linux and macOS let the next connection wait;
    Windows refuses it exactly like a closed port, so there the list of open ports decides."""
    parts = urlsplit(url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    for address in ("127.0.0.1", "::1") if host == "localhost" else (host,):
        error = _connect(port, address)
        if error == 0 or error in _BUSY:
            return True
    return sys.platform == "win32" and _has_listener(port)


def _at_once(url: str) -> str:
    host = urlsplit(url).hostname or ""
    if (host in {"localhost", "::1"} or host.startswith("127.")) and not url_listens(url):
        raise requests.ConnectionError(f"Nothing listens at {url}.")
    return url


def request(method: str, url: str, **kwargs: Any) -> requests.Response:
    return requests.request(method, _at_once(url), **kwargs)


def get(url: str, **kwargs: Any) -> requests.Response:
    return requests.get(_at_once(url), **kwargs)


def post(url: str, **kwargs: Any) -> requests.Response:
    return requests.post(_at_once(url), **kwargs)


def head(url: str, **kwargs: Any) -> requests.Response:
    return requests.head(_at_once(url), **kwargs)


def delete(url: str, **kwargs: Any) -> requests.Response:
    return requests.delete(_at_once(url), **kwargs)
