"""Console entry point: ``localdeploy`` serves the API + web UI.

For pip/pipx installs there is no repo checkout to anchor to, so runtime state
(.env, config.json, logs/, reports/) lives in the app home - ~/.localdeploy by
default, or wherever LOCALDEPLOY_HOME points (see ``localdeploy.utils.app_home``).
Running from a source checkout keeps using the repo root, same as the start
scripts.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser

from . import __version__, discovery
from .machine.loopback import accepts
from .utils import api_client_base_url, app_home


def port_in_use(host: str, port: int) -> bool:
    """True when something already accepts connections on host:port."""
    probe_host = "127.0.0.1" if host in {"", "0.0.0.0"} else "::1" if host == "::" else host
    return accepts(port, probe_host)


def choose_port(host: str, port: int, *, explicit: bool, attempts: int = 10) -> int | None:
    """Return the port to serve on, or None (after saying why) when none can be used.

    Port 8000 is a popular default, so another local tool often holds it. Without this check
    LocalDeploy printed that port's URL, opened the browser on the other program, and ended with
    a single bind error and exit code 0. An explicitly requested port is never changed silently.
    """
    if not port_in_use(host, port):
        return port
    if explicit:
        print(
            f"Port {port} is already in use by another program. Pick a different one, "
            f"for example: localdeploy --port {port + 1}",
            file=sys.stderr,
        )
        return None
    for candidate in range(port + 1, port + attempts + 1):
        if not port_in_use(host, candidate):
            print(f"Port {port} is already in use; using {candidate} instead.")
            return candidate
    print(f"Ports {port}-{port + attempts} are all in use. Pick one with --port.", file=sys.stderr)
    return None


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else list(argv)
    from .terminal import COMMANDS

    if args_in and args_in[0] in COMMANDS:
        # ``localdeploy status``, ``localdeploy run local/coder "hi"``, ...: a client of the running gateway.
        from .terminal import main as terminal_main

        terminal_main(args_in)
        return 0
    if args_in[:1] == ["mcp"]:
        # The same server as the ``localdeploy-mcp`` command, for programs that know only the package's name
        # (``uvx localdeploy mcp``). Its answers are on stdout, so nothing else may be printed here.
        from .mcp_server import main as mcp_main

        argparse.ArgumentParser(prog="localdeploy mcp", description="LocalDeploy's MCP tools over stdio, for an agent that starts a command.").parse_args(args_in[1:])
        mcp_main()
        return 0
    parser = argparse.ArgumentParser(
        prog="localdeploy",
        description="Run AI models that fit your PC, in one click.",
        epilog="Terminal commands for a running LocalDeploy: " + ", ".join(sorted(COMMANDS))
        + " (localdeploy <command> --help). For an agent that starts a command: localdeploy mcp.",
    )
    parser.add_argument("--host", help="bind address (default: API_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port (default: API_PORT or 8000)")
    parser.add_argument("--no-browser", action="store_true", help="don't open the UI in a browser")
    parser.add_argument("--version", action="version", version=f"localdeploy {__version__}")
    args = parser.parse_args(args_in)

    here = discovery.running()
    if here and not (args.host or args.port or "API_PORT" in os.environ):
        # A second gateway on the next free port would manage the same models and state as this one.
        print(f"LocalDeploy {here['version']} is already running at {here['url']}/ui")
        if not args.no_browser:
            webbrowser.open(f"{here['url']}/ui")
        return 0
    home = app_home()
    home.mkdir(parents=True, exist_ok=True)
    # CLI flags beat .env: they land in the environment before api_server's
    # load_dotenv runs, and load_dotenv never overrides existing variables.
    if args.host:
        os.environ["API_HOST"] = args.host
    if args.port:
        os.environ["API_PORT"] = str(args.port)

    from localdeploy.server import serve  # noqa: PLC0415 - import after env is settled

    host = os.getenv("API_HOST", "127.0.0.1")
    chosen = choose_port(host, int(os.getenv("API_PORT", "8000")), explicit=bool(args.port) or "API_PORT" in os.environ)
    if chosen is None:
        return 2
    port = chosen
    os.environ["API_PORT"] = str(port)  # serve() and the client scripts started from here read it
    client_base = api_client_base_url(host, port)
    url = f"{client_base}/ui"
    print(f"LocalDeploy {__version__}")
    print(f"  home:  {home}")
    print(f"  UI:    {url}")
    print(f"  docs:  {client_base}/docs")
    # ASCII only: a Windows console may not print other characters.
    print(("Opening it in your browser. " if not args.no_browser else "")
          + "Keep this window open while you use LocalDeploy; press Ctrl+C to stop it.")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
