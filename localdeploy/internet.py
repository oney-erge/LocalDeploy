"""Every request LocalDeploy sends to the internet. With OFFLINE=true there are none.

The rule is kept here, not by each caller. What a caller checks before is only for a better message. Requests to programs
on this computer go through :mod:`localdeploy.machine.loopback`; tests/test_requests.py finds a module that uses neither.
"""
from __future__ import annotations

from typing import Any

import requests

from .utils import offline_mode


class Offline(requests.ConnectionError):
    """OFFLINE=true. A ConnectionError, because callers already say what they do without a connection."""


def get(url: str, **kwargs: Any) -> requests.Response:
    if offline_mode():
        raise Offline(f"OFFLINE=true: {url.split('?')[0]} was not asked.")
    return requests.get(url, **kwargs)
