"""Command line for the Strata integration: ``python -m localdeploy.strata <command>``.

Runs the same code as the ``/strata/*`` routes, in the foreground, so it works without the web server:

    status                      what is installed / serving, memory, GPU
    install                     install the Strata Terminal (checksum-verified)
    plan [PROFILE]              what Strata would download/do, plus the memory estimate
    download [PROFILE]          fetch the model (resumes a paused download)
    deploy [PROFILE] [--force]  start the model, wait until it answers, register it in Kilo Code
    stop [PROFILE]              stop the server and free GPU memory
    bench [PROFILE]             speed (tokens/s) and long-context test
    kilo [--default]            register Strata models in Kilo Code (and verify with Kilo's CLI)
    profile CATALOG_ID          create a profile from a catalog entry, e.g. qwen/IQ3_XXS
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

APP_DIR = Path(__file__).resolve().parents[2]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _pick(name: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    from localdeploy.control import strata as routes

    picked, profile, error = routes._pick(name)
    if error or not picked or profile is None:
        raise SystemExit(error or "No Strata profile.")
    return picked, profile


def _run_job(label: str, target) -> Any:
    """Run a job target in the foreground, streaming its log lines; Ctrl-C cancels it cleanly."""
    from localdeploy import jobs

    job = jobs.submit("cli", label, target)
    seen = 0
    try:
        while job.state in {"queued", "running"}:
            snap = job.to_dict(tail=500)
            for line in snap["log"][seen:]:
                print(line, flush=True)
            seen = len(snap["log"])
            if snap.get("message") and snap.get("percent") is not None:
                print(f"\r[{snap['percent']:5.1f}%] {snap['message'][:100]:<100}", end="\r", flush=True)
            time.sleep(2)
    except KeyboardInterrupt:
        print("\ncancelling…")
        jobs.cancel(job.id)
        while job.state in {"queued", "running"}:
            time.sleep(0.5)
    final = job.to_dict(tail=500)
    for line in final["log"][seen:]:
        print(line)
    if final["state"] != "done":
        raise SystemExit(f"{label}: {final['state']}: {final.get('error') or ''}".strip())
    return final["result"]


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m localdeploy.strata", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "install"):
        sub.add_parser(name)
    for name in ("plan", "download", "stop", "bench", "deploy"):
        p = sub.add_parser(name)
        p.add_argument("profile", nargs="?")
        if name == "deploy":
            p.add_argument("--force", action="store_true", help="deploy even if the memory check reports a blocker")
            p.add_argument("--no-restart", action="store_true")
        if name == "bench":
            p.add_argument("--contexts", help="comma separated token counts, e.g. 1024,32768,120000")
            p.add_argument("--repeats", type=int, default=1)
            p.add_argument("--no-needle", action="store_true")
            p.add_argument("--think", action="store_true", help="measure with the model's default thinking instead of none")
    k = sub.add_parser("kilo")
    k.add_argument("--default", action="store_true", help="also make the Strata model Kilo's default and small model")
    k.add_argument("--remove", action="store_true")
    pr = sub.add_parser("profile")
    pr.add_argument("catalog_id")
    pr.add_argument("--context", type=int)
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    from localdeploy.utils import app_home

    load_dotenv(app_home() / ".env")
    from localdeploy.hub import clients
    from localdeploy.strata import bench, cli, downloads, runtime
    from localdeploy.strata.install import install_terminal

    def show(value: Any) -> None:
        print(json.dumps(value, indent=2, default=str))

    if args.command == "status":
        from localdeploy.strata import monitor

        name, profile = (None, None)
        try:
            name, profile = _pick(None)
        except SystemExit:
            pass
        show({"installed": cli.find_strata() is not None, "version": cli.version(), "engine": cli.active_engine(),
              "launches": cli.running_launches(), "profile": name, "monitor": monitor.snapshot(profile), "gpu_holders": monitor.gpu_holders()})
    elif args.command == "install":
        show(_run_job("install", install_terminal))
    elif args.command == "plan":
        name, profile = _pick(args.profile)
        show({"profile": name, "plan": downloads.plan_for(profile).get("plan"), "estimate": runtime.estimate_profile(profile)})
    elif args.command == "download":
        name, profile = _pick(args.profile)
        show(_run_job(f"download {name}", lambda job: downloads.run_download(job, profile)))
    elif args.command == "deploy":
        name, profile = _pick(args.profile)
        show(_run_job(f"deploy {name}", lambda job: runtime.deploy(job, name, profile, restart=not args.no_restart, force=args.force, sync_kilo=True)))
    elif args.command == "stop":
        _name, profile = _pick(args.profile)
        show(runtime.stop(None, profile))
    elif args.command == "bench":
        name, profile = _pick(args.profile)
        contexts = [int(c) for c in args.contexts.split(",")] if args.contexts else None
        report = _run_job(f"bench {name}", lambda job: bench.run_speed(
            job, name, profile, contexts=contexts, repeats=args.repeats, needle=not args.no_needle,
            reasoning_effort="" if args.think else "none"))
        show(report["summary"])
        print("report:", report["report_path"])
    elif args.command == "kilo":
        from localdeploy.control import strata as routes

        if args.remove:
            show(clients.unregister(list(routes._profiles())))
        else:
            for name, _p in [(n, p) for n, p in routes._profiles().items() if p.get("enabled", True)]:
                show(clients.register_deployment(name, "kilo", set_default=args.default))
    elif args.command == "profile":
        from localdeploy.control import strata as routes

        overrides = {"context": args.context} if args.context else {}
        show(routes.create_profile(routes.CreateProfileRequest(catalog_id=args.catalog_id, overrides=overrides)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
