"""Strata as a hub engine. It wraps the existing Strata control plane (localdeploy/strata): Strata
manages its own process through ``strata launch``, and its deployments are Strata profiles."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ...backends.strata import auth_headers, served_model_id, strata_health
from ...strata import catalog, cli, runtime
from ...strata.profile import base_url_of, context_of, port_of, strata_block
from .. import gguf
from .base import Engine, EngineError


def _profile(dep: Dict[str, Any]) -> Dict[str, Any]:
    if dep.get("profile"):
        return dep["profile"]
    from ..config import load_profiles

    profile = load_profiles().get(str(dep.get("model")))
    if not profile:
        raise EngineError(f"Strata deployment '{dep['id']}' needs a Strata profile named '{dep.get('model')}'.")
    return profile


class StrataEngine(Engine):
    name = "strata"
    title = "Strata"
    kinds = ("chat",)
    managed_process = False
    exclusive_default = True
    supports_anthropic = True
    default_ttl_minutes = 0

    def detect(self) -> Dict[str, Any]:
        exe = cli.find_strata()
        if not exe:
            return {"installed": False, "notes": "Install from the Strata card on the Deploy tab."}
        return {"installed": True, "path": str(exe), "running": bool(cli.running_launches())}

    def library_items(self) -> List[Dict[str, Any]]:
        if not cli.find_strata():
            return []
        code, out, _ = cli.run(["models", "list", "--output", "json"], timeout=60)
        listing = cli.parse_json_output(out) or {}
        items = []
        for model in listing.get("models") or []:
            code, out, _ = cli.run(["models", "inspect", str(model.get("id")), "--output", "json"], timeout=60)
            detail = cli.parse_json_output(out) or {}
            files = {}
            for comp in ((detail.get("components") or {}).get("components") or []):
                path = comp.get("path")
                if comp.get("kind") == "file" and path and comp.get("name") in {"native", "ple-gguf", "vision/mmproj"}:
                    files[path] = comp.get("name")
            sizes = {p: _size(p) for p in files}
            main = next((p for p, n in files.items() if n == "native"), None)
            info = gguf.read_cached(main) if main else None
            items.append({
                "id": f"strata:{model.get('id')}", "store": "strata", "name": model.get("name") or model.get("id"),
                "format": "strata", "path": main, "files": sorted(files), "size_bytes": sum(sizes.values()),
                "frees_bytes": sum(s for p, s in sizes.items() if files[p] != "vision/mmproj"),
                "info": {k: (info or {}).get(k) for k in ("arch", "quant", "params_b", "experts", "experts_used")} if info else None,
                "context": model.get("context_tokens"), "owner": "strata", "runs_on": ["strata"],
                "strata_id": model.get("id"),
            })
        return items

    def delete_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if cli.running_launches():
            raise EngineError("Stop Strata before deleting its model files.")
        removed = []
        for path in item.get("files") or []:
            if item.get("keep_shared", True) and "mmproj" in path.lower():
                continue  # the vision projector is shared by every quant of the model
            try:
                from pathlib import Path

                Path(path).unlink()
                removed.append(path)
            except OSError as exc:
                raise EngineError(f"Could not delete {path}: {exc}") from exc
        return {"deleted": removed}

    def model_info(self, dep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        block = strata_block(_profile(dep))
        if block.get("model_path"):
            return gguf.read_cached(block["model_path"])
        folder = (catalog.installed_state(block.get("family"), block.get("model")) or {}).get("folder")
        if not folder:
            return None
        from pathlib import Path

        files = sorted(p for p in Path(folder).glob("*.gguf") if "mmproj" not in p.name.lower())
        first = next((p for p in files if "-00001-of-" in p.name), files[0] if files else None)
        return gguf.read_cached(first) if first else None

    def launch(self, dep: Dict[str, Any], port: int, job: Any = None) -> Dict[str, Any]:
        profile = _profile(dep)
        if job is None:
            from ... import jobs

            job = jobs.Job("deploy", f"Deploy {dep['id']}")
        result = runtime.deploy(job, str(dep.get("profile_name") or dep.get("model")), profile, restart=True, force=True,
                                sync_kilo=bool(dep.get("sync_kilo", False)))
        return {"pid": None, "port": port_of(profile), "base_url": base_url_of(profile), "extra": {"deploy": result}}

    def ready(self, dep: Dict[str, Any], run: Dict[str, Any]) -> bool:
        profile = _profile(dep)
        return bool(strata_health(base_url_of(profile), profile).get("ready"))

    def stop(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        result = runtime.stop(None, _profile(dep))
        if not result.get("success") and result.get("was_running"):
            raise EngineError(result.get("message") or "Strata did not stop.")

    def running(self) -> List[Dict[str, Any]]:
        launches = cli.running_launches() if cli.find_strata() else []
        return [{"model": str(item.get("profile")), "launch": item} for item in launches]

    def footprint(self, dep: Dict[str, Any], run: Dict[str, Any]) -> Dict[str, Optional[int]]:
        return {"vram_mb": None, "ram_mb": None}

    def base_url(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        return base_url_of(_profile(dep))

    def holds(self, dep: Dict[str, Any], loaded: Dict[str, Any]) -> bool:
        profile = dep.get("profile")
        return not profile or str(loaded.get("model")) == str(runtime.launch_id(profile))

    def upstream_model(self, dep: Dict[str, Any], run: Dict[str, Any]) -> str:
        profile = _profile(dep)
        return served_model_id(base_url_of(profile), profile) or str(profile.get("model_id") or dep["id"])

    def request_headers(self, dep: Dict[str, Any]) -> Dict[str, str]:
        return auth_headers(_profile(dep))

    def context(self, dep: Dict[str, Any]) -> int:
        return context_of(_profile(dep))

    def estimate(self, dep: Dict[str, Any]) -> Dict[str, Any]:
        return runtime.estimate_profile(_profile(dep))


def _size(path: str) -> int:
    try:
        from pathlib import Path

        return Path(path).stat().st_size
    except OSError:
        return 0


ENGINE = StrataEngine()
