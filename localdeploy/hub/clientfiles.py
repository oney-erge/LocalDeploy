"""Reading and writing the config files of other programs (Kilo Code, OpenCode, Continue) safely: JSON with
comments and trailing commas, a timestamped backup before every change, atomic writes, and no write at all when
nothing changed."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils import read_shared, write_shared

KEEP_BACKUPS = 8


def _scan(text: str, drop_comments: bool, drop_trailing_commas: bool) -> str:
    """One string-aware pass over JSONC text (comments and/or trailing commas removed)."""
    out: List[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif drop_comments and text.startswith("//", i):
            while i < n and text[i] not in "\r\n":
                i += 1
        elif drop_comments and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
        elif drop_trailing_commas and c == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
            else:
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def loads_jsonc(text: str) -> Dict[str, Any]:
    cleaned = _scan(_scan(text.lstrip("﻿"), True, False), False, True)
    value = json.loads(cleaned) if cleaned.strip() else {}
    if not isinstance(value, dict):
        raise ValueError("config must be a JSON object")
    return value


def has_comments(text: str) -> bool:
    return _scan(text, True, False) != text


def read(path: Path) -> Dict[str, Any]:
    """The file's content as a dict ({} when it does not exist). Raises ValueError when it cannot be parsed."""
    if not path.is_file():
        return {}
    text = read_shared(path)
    return loads_jsonc(text) if text.strip() else {}


def backup(path: Path) -> Optional[Path]:
    if not path.is_file():
        return None
    target = path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    target.write_bytes(path.read_bytes())
    for old in sorted(path.parent.glob(f"{path.name}.bak-*"))[:-KEEP_BACKUPS]:
        old.unlink(missing_ok=True)
    return target


def save(path: Path, before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Write ``after`` (with a backup of the old file) unless it equals ``before``."""
    if before == after and path.is_file():
        return {"path": str(path), "changed": False, "backup": None}
    saved = backup(path)
    write_shared(path, json.dumps(after, indent=2, ensure_ascii=False) + "\n")
    return {"path": str(path), "changed": True, "backup": str(saved) if saved else None}
