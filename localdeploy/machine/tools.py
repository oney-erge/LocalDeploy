"""Read-only calls to vendor programs, for facts no library reports."""
from __future__ import annotations

import shutil
import subprocess
from typing import List, Optional

from .memory import STATIC_SECONDS, remember


def find(name: str) -> Optional[str]:
    return remember(f"which:{name}", STATIC_SECONDS, lambda: shutil.which(name))


def output(command: List[str], timeout: float = 10) -> Optional[str]:
    """The program's output, or None when it is missing, fails or takes too long. Never opens a console window."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None
