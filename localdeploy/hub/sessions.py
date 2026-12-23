"""Coding agents that are started with LocalDeploy's models for one session: Claude Code and Codex.

Both take a model server from the environment or from options, so their own settings are never edited. One description
per app says what to set. ``localdeploy connect`` starts the app with it (terminal.py), and the Clients page writes it as a
script (clients.py), for people who run LocalDeploy without the command on their PATH. Nothing here reads the hub's state,
so the command line can use it next to a running gateway.
"""
from __future__ import annotations

import glob
import os
import re
import shlex
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

# In a value: what the session decides. A script fills them in when it runs, from its variables and the token file.
MODEL, SMALL_MODEL, TOKEN = "{model}", "{small_model}", "{token}"
_PLACEHOLDER = re.compile(r"(\{(?:model|small_model|token)\})")

# The first message of both agents holds 16,000 to 19,000 tokens of instructions and tools, before anything you type.
AGENT_CONTEXT = 32768

Settings = Tuple[Dict[str, str], List[str]]  # environment, options


def _claude(url: str, context: int, needs_token: bool) -> Settings:
    return {
        "ANTHROPIC_BASE_URL": url,
        "ANTHROPIC_AUTH_TOKEN": TOKEN,
        "ANTHROPIC_MODEL": MODEL,
        # Its model aliases, and the background tasks it gives to "haiku", stay on local models too.
        "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": SMALL_MODEL,
        # It does not know local models, so tell it the real context window: it compacts before that.
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }, []


def _codex(url: str, context: int, needs_token: bool) -> Settings:
    provider = "model_providers.localdeploy"
    settings = {
        "model": MODEL,
        "model_provider": "localdeploy",
        f"{provider}.name": "LocalDeploy",
        f"{provider}.base_url": f"{url}/v1",
        f"{provider}.wire_api": "responses",
        "model_context_window": str(context),
        # The tools of apps connected to a ChatGPT account: hundreds of thousands of characters that a local model
        # would have to read before every answer.
        "features.apps": "false",
    }
    if needs_token:
        settings[f"{provider}.env_key"] = "LOCALDEPLOY_TOKEN"
    # Codex reads a value as TOML and falls back to the plain text, so no quotes, which PowerShell 5.1 would drop.
    options = [part for key, value in settings.items() for part in ("-c", f"{key}={value}")]
    return {"LOCALDEPLOY_TOKEN": TOKEN} if needs_token else {}, options


class App(NamedTuple):
    title: str
    program: str
    bundled: str  # where its VS Code extension keeps the program, under the home folder
    settings: Callable[[str, int, bool], Settings]


APPS: Dict[str, App] = {
    "claude-code": App("Claude Code", "claude", ".vscode*/extensions/anthropic.claude-code-*/resources/native-binary", _claude),
    "codex": App("Codex", "codex", ".vscode*/extensions/openai.chatgpt-*/bin/*", _codex),
}


def program(app_id: str) -> Optional[Path]:
    """The app's program: the installed command, or the one its VS Code extension brings (the newest)."""
    app = APPS[app_id]
    on_path = shutil.which(app.program)
    if on_path:
        return Path(on_path)
    name = app.program + (".exe" if os.name == "nt" else "")
    found = sorted(glob.glob(str(Path.home() / app.bundled / name)), key=os.path.getmtime, reverse=True)
    return Path(found[0]) if found else None


def start(app_id: str, url: str, session: Dict[str, Any], token: Optional[str], arguments: List[str]) -> Tuple[List[str], Dict[str, str]]:
    """(command, environment) that start the app; ``session`` is what the gateway answered: model, small_model, context."""
    found = program(app_id)
    if not found:
        raise FileNotFoundError(f"{APPS[app_id].title} is not installed.")
    values = {MODEL: session["model"], SMALL_MODEL: session["small_model"], TOKEN: token or "localdeploy"}
    env, options = APPS[app_id].settings(url, int(session["context"]), bool(token))

    def fill(value: str) -> str:
        return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), value)

    return [str(found), *map(fill, options), *arguments], {**os.environ, **{key: fill(value) for key, value in env.items()}}


def write_script(app_id: str, folder: Path, url: str, session: Dict[str, Any], token_file: Optional[Path]) -> Dict[str, str]:
    """The same as a script for this system's shell, which reads the token when it runs. Returns its path and command."""
    app = APPS[app_id]
    env, options = app.settings(url, int(session["context"]), bool(token_file))
    stem = app.program
    variable = f"LOCALDEPLOY_{stem.upper()}"
    about = (f"# Start {app.title} with LocalDeploy's local models (generated by LocalDeploy; safe to edit).\n"
             f"# Only this session is affected: your normal {app.title} setup is not changed.\n"
             f"# Every argument goes to {app.title}. Another name: set {variable}_MODEL first.\n")
    if os.name == "nt":
        def text(value: str) -> str:
            return "'" + value.replace("'", "''") + "'"

        def filled(value: str) -> str:
            names = {MODEL: "$Model", SMALL_MODEL: "$SmallModel", TOKEN: "$Token"}
            parts = [names.get(part) or text(part) for part in _PLACEHOLDER.split(value) if part]
            return parts[0] if len(parts) == 1 else f"({' + '.join(parts)})"

        script = folder / f"{stem}-local.ps1"
        lines = [
            f"$Model = if ($env:{variable}_MODEL) {{ $env:{variable}_MODEL }} else {{ {text(session['model'])} }}",
            f"$SmallModel = if ($env:{variable}_SMALL_MODEL) {{ $env:{variable}_SMALL_MODEL }} else {{ {text(session['small_model'])} }}",
            f"$Token = (Get-Content -Raw {text(str(token_file))}).Trim()" if token_file else "$Token = 'localdeploy'",
            *(f"$env:{key} = {filled(value)}" for key, value in env.items()),
            f"$Options = @({', '.join(filled(option) for option in options)})",
            f"$Program = (Get-Command {stem} -ErrorAction SilentlyContinue).Source",
            "if (-not $Program) {",
            f"  $Program = Get-ChildItem (Join-Path $HOME {text(app.bundled + '/' + stem + '.exe')}) -ErrorAction SilentlyContinue |",
            "    Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty FullName",
            "}",
            f"if (-not $Program) {{ Write-Error {text(app.title + ' is not installed.')}; exit 1 }}",
            "& $Program @Options @args",
            "exit $LASTEXITCODE",
        ]
        script.write_text(about + "\n".join(lines) + "\n", encoding="utf-8")
        return {"path": str(script), "command": f"& {text(str(script))}"}

    def filled(value: str) -> str:
        names = {MODEL: '"$model"', SMALL_MODEL: '"$small_model"', TOKEN: '"$token"'}
        return "".join(names.get(part) or shlex.quote(part) for part in _PLACEHOLDER.split(value) if part)

    script = folder / f"{stem}-local.sh"
    lines = [
        f"model=${{{variable}_MODEL:-}}; [ -n \"$model\" ] || model={shlex.quote(session['model'])}",
        f"small_model=${{{variable}_SMALL_MODEL:-}}; [ -n \"$small_model\" ] || small_model={shlex.quote(session['small_model'])}",
        f"token=$(cat {shlex.quote(str(token_file))})" if token_file else "token=localdeploy",
        *(f"export {key}={filled(value)}" for key, value in env.items()),
        f"set -- {' '.join(filled(option) for option in options)} \"$@\"",
        f"if command -v {stem} >/dev/null 2>&1; then exec {stem} \"$@\"; fi",
        "# Installed only through its VS Code extension: the program that one brings, newest first.",
        f'for bin in $(ls -t "$HOME"/{app.bundled}/{stem} 2>/dev/null); do exec "$bin" "$@"; done',
        f'echo "{app.title} is not installed." >&2',
        "exit 1",
    ]
    script.write_text("#!/bin/sh\n" + about + "\n".join(lines) + "\n", encoding="utf-8")
    script.chmod(0o700)
    return {"path": str(script), "command": shlex.quote(str(script))}
