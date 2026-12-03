"""The docs must match the code: every route, file and module they name exists, and the generated docs are current."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_docs_only_name_things_that_exist():
    assert _load("check_docs").check() == []


def test_generated_docs_are_current():
    gen = _load("gen_docs")
    assert (ROOT / "docs" / "API.md").read_text(encoding="utf-8") == gen.api_markdown(), "run python scripts/gen_docs.py"
    assert (ROOT / "docs" / "RECOMMENDED_MODELS.md").read_text(encoding="utf-8") == gen.models_markdown(), "run python scripts/gen_docs.py"
