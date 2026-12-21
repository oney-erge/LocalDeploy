"""llama.cpp (llama-server): one managed process per deployment.

LocalDeploy installs official ggml-org builds (SHA-256 checked against the GitHub release digests),
starts ``llama-server`` with good defaults, saves and restores the prompt cache across restarts, and
can run GGUF files from any store, including Ollama's own blobs without copying them. A different
build (for example ik_llama.cpp) can be used per deployment with ``settings.binary``.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

from .. import download, failures, gguf, paths, system
from .base import Engine, EngineError, http_ok

RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
_EXE = "llama-server.exe" if sys.platform == "win32" else "llama-server"


def _builds_root() -> Path:
    return paths.engines_dir() / "llama.cpp"


def installed_builds() -> List[Path]:
    root = _builds_root()
    if not root.exists():
        return []
    builds = [d for d in root.iterdir() if (d / _EXE).exists()]
    return sorted(builds, key=lambda d: int(re.sub(r"\D", "", d.name) or 0), reverse=True)


def find_server(binary: Optional[str] = None) -> Optional[Path]:
    """The llama-server to use: a deployment's or profile's own binary, LLAMACPP_SERVER_PATH (LLAMA_SERVER_PATH is
    read too), the newest build installed from Settings -> Engines, PATH, or a WinGet install."""
    for candidate in (binary, os.getenv("LLAMACPP_SERVER_PATH"), os.getenv("LLAMA_SERVER_PATH")):
        if candidate and Path(candidate).expanduser().exists():
            return Path(candidate).expanduser()
    builds = installed_builds()
    if builds:
        return builds[0] / _EXE
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    from ...backends.decision import _winget_llamacpp

    winget = _winget_llamacpp("llama-server")
    return Path(winget) if winget else None


_HELP_CACHE: Dict[str, str] = {}


def server_help(exe: Path) -> str:
    key = str(exe)
    if key not in _HELP_CACHE:
        try:
            out = system.run([exe, "--help"], timeout=30)
            _HELP_CACHE[key] = (out.stdout or "") + (out.stderr or "")
        except Exception:  # noqa: BLE001
            _HELP_CACHE[key] = ""
    return _HELP_CACHE[key]


def supports(exe: Path, flag: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", server_help(exe)) is not None


def _cuda_major() -> Optional[int]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = system.run([smi], timeout=10).stdout
    except Exception:  # noqa: BLE001
        return None
    match = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", out)
    return int(match.group(1)) if match else None


def this_platform() -> Tuple[str, str]:
    """(os, arch) as llama.cpp's release assets name them: win/ubuntu/macos and x64/arm64."""
    os_key = {"win32": "win", "darwin": "macos"}.get(sys.platform, "ubuntu")
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    return os_key, arch


_PCI_VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}


def gpu_vendors() -> Set[str]:
    """Makers of the GPUs in this machine (nvidia, amd, intel). Apple's GPU comes with the macOS build."""
    found: Set[str] = set()
    if sys.platform.startswith("linux"):
        for vendor in Path("/sys/class/drm").glob("card*/device/vendor"):
            try:
                found.add(_PCI_VENDORS.get(vendor.read_text().strip().lower(), ""))
            except OSError:
                pass
    elif sys.platform == "win32":
        try:
            out = system.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
                             timeout=20).stdout.lower()
        except Exception:  # noqa: BLE001
            out = ""
        for key, vendor in (("nvidia", "nvidia"), ("amd", "amd"), ("radeon", "amd"), ("intel", "intel")):
            if key in out:
                found.add(vendor)
    found.discard("")
    return found


BACKENDS = ("cuda", "vulkan", "cpu")


def pick_assets(release: Dict[str, Any], cuda_major: Optional[int], target: Tuple[str, str] = ("win", "x64"),
                gpu: bool = False, backend: Optional[str] = None) -> List[Dict[str, Any]]:
    """The build for this machine, with its CUDA runtime when it needs one.

    Preference: CUDA (the newest the NVIDIA driver supports), then Vulkan when there is any GPU (AMD, Intel, or NVIDIA
    without CUDA), then the CPU build. macOS has one build per architecture, with Metal. ``backend`` forces one of
    BACKENDS. Empty when the release has no such build."""
    by_name = {a["name"]: a for a in release.get("assets") or []}
    tag = release.get("tag_name", "")
    os_key, arch = target
    ext = "zip" if os_key == "win" else "tar.gz"
    if os_key == "macos":
        asset = by_name.get(f"llama-{tag}-bin-macos-{arch}.tar.gz")
        return [asset] if asset else []
    order = [backend] if backend else [b for b, wanted in (("cuda", cuda_major), ("vulkan", gpu), ("cpu", True)) if wanted]
    for choice in order:
        if choice == "cuda":
            prefix = f"llama-{tag}-bin-{os_key}-cuda-"
            versions = sorted(
                {n[len(prefix):-len(f"-{arch}.{ext}")] for n in by_name if n.startswith(prefix) and n.endswith(f"-{arch}.{ext}")},
                key=lambda v: [int(x) for x in v.split(".") if x.isdigit()], reverse=True,
            )
            for v in versions:
                if cuda_major and int(v.split(".")[0]) > cuda_major:
                    continue
                main = by_name.get(f"{prefix}{v}-{arch}.{ext}")
                # Windows names the runtime without the tag; Ubuntu with it.
                runtime = by_name.get(f"cudart-llama-bin-{os_key}-cuda-{v}-{arch}.{ext}") or \
                    by_name.get(f"cudart-llama-{tag}-bin-{os_key}-cuda-{v}-{arch}.{ext}")
                if main and runtime:
                    return [main, runtime]
        elif choice == "vulkan":
            asset = by_name.get(f"llama-{tag}-bin-{os_key}-vulkan-{arch}.{ext}")
            if asset:
                return [asset]
        elif choice == "cpu":
            asset = by_name.get(f"llama-{tag}-bin-win-cpu-{arch}.zip" if os_key == "win" else f"llama-{tag}-bin-ubuntu-{arch}.tar.gz")
            if asset:
                return [asset]
    return []


BUILD_FILE = "localdeploy-build.txt"  # which build (CUDA, Vulkan, Metal, CPU) an install folder holds


def _recorded_build(folder: Path) -> Optional[str]:
    try:
        return (folder / BUILD_FILE).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def build_label(assets: List[Dict[str, Any]]) -> str:
    name = assets[0]["name"] if assets else ""
    for key, label in (("-cuda-", "CUDA"), ("-vulkan-", "Vulkan"), ("-macos-", "Metal")):
        if key in name:
            return label
    return "CPU"


def extract_archive(archive: Path, dest: Path) -> None:
    """Unpack a .zip or .tar.gz into dest, refusing members (or links) that would land outside it."""
    root = dest.resolve()

    def inside(path: Path) -> bool:
        resolved = path.resolve()
        return resolved == root or root in resolved.parents

    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if not inside(dest / member):
                    raise EngineError(f"Unsafe path in {archive.name}: {member}")
            zf.extractall(dest)
        return
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            target = dest / member.name
            if not inside(target) or member.isdev():
                raise EngineError(f"Unsafe entry in {archive.name}: {member.name}")
            if member.issym() or member.islnk():
                link = (target.parent / member.linkname) if member.issym() else (dest / member.linkname)
                if Path(member.linkname).is_absolute() or not inside(link):
                    raise EngineError(f"Unsafe link in {archive.name}: {member.name} -> {member.linkname}")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, filter="data")
        else:  # Python without extraction filters: every member was checked above
            tf.extractall(dest)  # noqa: S202


def _github_releases() -> List[Dict[str, Any]]:
    """Recent llama.cpp releases. GITHUB_TOKEN, when set, raises GitHub's limit of 60 anonymous calls an hour."""
    from ...utils import offline_mode

    if offline_mode():
        raise EngineError("OFFLINE=true: installing llama.cpp needs GitHub, so it is switched off. Install it yourself "
                          "and set LLAMACPP_SERVER_PATH, or unset OFFLINE.")
    headers = {"Accept": "application/vnd.github+json"}
    if os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    resp = requests.get(RELEASES_API, timeout=30, headers=headers)
    try:
        data = resp.json()
    except ValueError:
        data = None
    if not isinstance(data, list):
        reason = data.get("message") if isinstance(data, dict) else resp.text[:200]
        raise EngineError(f"GitHub's list of llama.cpp releases could not be read (HTTP {resp.status_code}: {reason}). "
                          "If it is a rate limit, try again in an hour or set GITHUB_TOKEN.")
    return data


class LlamaCppEngine(Engine):
    name = "llamacpp"
    title = "llama.cpp"
    kinds = ("chat", "embed", "rerank", "decision")
    systemone_model = False
    managed_process = True
    supports_anthropic = True
    default_ttl_minutes = 30

    def detect(self) -> Dict[str, Any]:
        exe = find_server()
        if not exe:
            return {"installed": False, "notes": "Not installed. LocalDeploy can install the official build for this machine "
                                                "(CUDA, Vulkan, Metal or CPU)."}
        managed = exe.parent.parent == _builds_root()
        # An installed release is named by its tag (b12997), the name on GitHub; --version prints another scheme.
        version = exe.parent.name
        if not managed:
            try:
                out = system.run([exe, "--version"], timeout=20)
                match = re.search(r"version:\s*(\S+)", (out.stdout or "") + (out.stderr or ""))
                version = match.group(1) if match else version
            except Exception:  # noqa: BLE001
                pass
        return {"installed": True, "path": str(exe), "version": version, "managed": managed}

    def install(self, job: Any, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Install the official build for this machine. ``options.backend`` (cuda, vulkan or cpu) overrides the choice."""
        backend = (options or {}).get("backend")
        if backend and backend not in BACKENDS:
            raise EngineError(f"Unknown llama.cpp build '{backend}'. Choose one of: {', '.join(BACKENDS)}.")
        job.update(phase="release", message="Finding the newest llama.cpp release")
        releases = _github_releases()
        where = this_platform()
        cuda = _cuda_major()
        gpu = bool(gpu_vendors()) or bool(cuda)
        job.log(f"this machine: {where[0]}-{where[1]}, CUDA driver {cuda or 'none'}, GPU {'yes' if gpu else 'none found'}")
        for release in releases:
            assets = pick_assets(release, cuda, where, gpu=gpu, backend=backend)
            if assets:
                break
        else:
            build = f"{backend} build" if backend else "build"
            raise EngineError(f"No llama.cpp {build} for {where[0]}-{where[1]} in the recent releases. "
                              "Install llama.cpp yourself and set LLAMACPP_SERVER_PATH.")
        tag = release["tag_name"]
        target = _builds_root() / tag
        label = build_label(assets)
        replaced: Optional[Path] = None
        if (target / _EXE).exists():
            current = _recorded_build(target)
            if not backend or current == label:
                job.log(f"{tag} is already installed" + (f" ({current})" if current else ""))
                return {"installed": True, "version": tag, "build": current or label, "path": str(target / _EXE)}
            # Another build of this release was asked for (Vulkan instead of CUDA, say): it replaces the old one.
            job.log(f"replacing the {current or 'installed'} build of {tag} with the {label} build")
            replaced = target.with_name(f".{tag}.replaced")
        staging = _builds_root() / f".{tag}.staging"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        downloads_dir = paths.data_dir() / "downloads"
        for number, asset in enumerate(assets, 1):
            digest = asset.get("digest")
            if not digest:
                raise EngineError(f"Release asset {asset['name']} has no published SHA-256; refusing to install it unchecked.")
            job.update(phase="download")
            job.log(f"downloading {asset['name']} ({asset['size'] / 1e6:.0f} MB)")
            # The progress line names what it is, not the archive ("cudart-llama-bin-win-cuda-13.5-x64.zip").
            part = f", part {number} of {len(assets)}" if len(assets) > 1 else ""
            archive = download.fetch(asset["browser_download_url"], downloads_dir / asset["name"], digest, job=job,
                                     label=f"the llama.cpp engine ({label} build{part})")
            extract_archive(archive, staging)
        # Some archives put the files in a sub-folder; flatten it so llama-server sits at the top.
        exe = next(staging.rglob(_EXE), None)
        if not exe:
            raise EngineError(f"{_EXE} was not in the downloaded build.")
        if exe.parent != staging:
            for item in exe.parent.iterdir():
                shutil.move(str(item), staging / item.name)
        if sys.platform != "win32":
            (staging / _EXE).chmod(0o755)
        (staging / BUILD_FILE).write_text(label, encoding="utf-8")
        if replaced:
            # Only now, with the new build ready, is the old one moved aside, so a failed download leaves it working.
            shutil.rmtree(replaced, ignore_errors=True)
            try:
                target.rename(replaced)
            except OSError as exc:
                shutil.rmtree(staging, ignore_errors=True)
                raise EngineError(f"llama.cpp {tag} is in use; stop its deployments, then install the {label} build. ({exc})") from exc
        staging.rename(target)
        if replaced:
            shutil.rmtree(replaced, ignore_errors=True)
        _HELP_CACHE.clear()
        job.log(f"installed llama.cpp {tag} ({label}) at {target}")
        job.update(phase="installed", message=f"Installed llama.cpp {tag} ({label} build)")
        result = {"installed": True, "version": tag, "build": label, "path": str(target / _EXE),
                  "assets": [a["name"] for a in assets]}
        problem = self._check_runs(target / _EXE)
        if not problem and label != "CPU":
            # A GPU build that finds no GPU runs everything on the CPU without saying so; say it here.
            devices = self.devices(target / _EXE)
            result["devices"] = devices
            job.log("devices: " + ("; ".join(devices) or "none"))
            prefix = {"CUDA": "CUDA", "Vulkan": "Vulkan", "Metal": "MTL"}[label]
            if not any(d.startswith(prefix) for d in devices):
                driver = {"CUDA": "an NVIDIA driver", "Vulkan": "your GPU's Vulkan driver", "Metal": "Metal"}[label]
                problem = (f"The {label} build found no {label} device, so models would run on the CPU. "
                           f"Install {driver}, or install the CPU build.")
        if problem:
            job.log(f"WARNING: {problem}")
            result["warning"] = problem
        return result

    @staticmethod
    def _check_runs(exe: Path) -> Optional[str]:
        """None when the build starts on this machine, otherwise why not (a missing system library, an old driver)."""
        try:
            out = system.run([exe, "--version"], timeout=60)
        except Exception as exc:  # noqa: BLE001
            return f"llama-server could not be started: {exc}"
        if out.returncode == 0:
            return None
        text = (out.stdout or "") + (out.stderr or "")
        why = failures.explain(text, "starting llama.cpp")
        if why:
            return f"{why['problem']} {why['action']} ({why['evidence']})"
        return f"llama-server --version exited with code {out.returncode}: {text.strip()[-300:]}"

    @staticmethod
    def devices(exe: Path) -> List[str]:
        """The compute devices this build sees (``CUDA0: NVIDIA ...``, ``Vulkan0: ...``, ``MTL0: ...``), from
        ``llama-server --list-devices``. Empty when it sees none, so it runs on the CPU."""
        try:
            out = system.run([exe, "--list-devices"], timeout=60)
        except Exception:  # noqa: BLE001
            return []
        lines = ((out.stdout or "") + (out.stderr or "")).splitlines()
        start = next((i for i, line in enumerate(lines) if line.strip().lower().startswith("available devices")), None)
        if start is None:
            return []
        return [line.strip() for line in lines[start + 1:] if re.match(r"\s+\w+\d+:", line)]

    # --- model files --------------------------------------------------------------------------------
    def resolve_model(self, dep: Dict[str, Any]) -> Dict[str, Optional[Path]]:
        """The GGUF (and vision projector) a deployment's ``model`` reference points at.

        ``ollama:<tag>`` runs an Ollama model's own blob in place; ``hf:<repo>/<file>`` a file
        LocalDeploy downloaded; anything else is a path.
        """
        ref = str(dep.get("model") or "")
        mmproj = (dep.get("settings") or {}).get("mmproj")
        if ref.startswith("ollama:"):
            from .ollama import ollama_blobs

            blobs = ollama_blobs(ref[len("ollama:"):])
            if not blobs.get("model"):
                raise EngineError(f"Ollama model '{ref[7:]}' is not installed.")
            return {"model": blobs["model"], "mmproj": Path(mmproj) if mmproj else blobs.get("projector")}
        if ref.startswith("hf:"):
            path = paths.models_dir() / ref[3:]
        else:
            path = Path(ref).expanduser()
        if not path.exists():
            raise EngineError(f"Model file not found: {path}")
        if (dep.get("settings") or {}).get("no_mmproj"):
            return {"model": path, "mmproj": None}
        if not mmproj:
            siblings = [p for p in path.parent.glob("*.gguf") if "mmproj" in p.name.lower()]
            mmproj = siblings[0] if len(siblings) == 1 and dep.get("kind", "chat") == "chat" else None
        return {"model": path, "mmproj": Path(mmproj) if mmproj else None}

    def model_present(self, dep: Dict[str, Any]) -> bool:
        try:
            self.resolve_model(dep)
            return True
        except EngineError:
            return False

    def model_info(self, dep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            return gguf.read_cached(self.resolve_model(dep)["model"])
        except EngineError:
            return None

    # --- defaults --------------------------------------------------------------------------------------
    def default_settings(self, dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        kind = dep.get("kind", "chat")
        if kind == "decision":
            # A decision model reads one state and its questions in a single forward pass: the whole prompt goes in one
            # batch, one request at a time. Nothing chat-specific (templates, prompt cache, drafting) applies.
            return {"fit": True, "parallel": 1, "batch": 4096, "ubatch": 4096, "default_context": 4096}
        out: Dict[str, Any] = {"flash_attn": "on", "fit": True, "parallel": 1}
        if kind in ("embed", "rerank"):
            # One input must fit in one micro-batch for embeddings/rerank; 8K tokens covers code chunks without
            # reserving the model's full (often 32K) window.
            out.update({"kv": "q8_0", "batch": 8192, "ubatch": 8192, "default_context": 8192})
        if kind == "chat":
            out.update({"kv": dep.get("kv") or "q8_0", "jinja": True, "cache_reuse": 256, "slot_persist": True})
            if info and info.get("mtp_layers"):
                out["spec"] = "draft-mtp"
        return out

    def tune_candidates(self, dep: Dict[str, Any], info: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The speed-ups registry's available techniques (hub/speedups.py), plus two exact alternatives to defaults."""
        if dep.get("kind", "chat") != "chat":
            return []
        from ..speedups import candidates

        settings = {**self.default_settings(dep, info), **(dep.get("settings") or {})}
        out = candidates(dep, info, self)
        if str(settings.get("kv") or "f16") == "q8_0":
            # The 8-bit KV cache is a default for memory; a full-precision one is sometimes faster and loses nothing.
            out.insert(0, {"id": "kv_q8", "name": "full-precision KV cache", "settings": {"kv": "f16"}, "metric": "decode_tps",
                           "lossy": False, "lower_is_better": False})
        if str(settings.get("kv") or "f16") == "f16":
            # A quantized KV cache needs flash attention, so turning it off is only a candidate with an f16 cache.
            out.insert(0, {"id": "flash_attn", "name": "flash attention off", "settings": {"flash_attn": "off"},
                           "metric": "decode_tps", "lossy": False, "lower_is_better": False})
        return out

    # --- running ---------------------------------------------------------------------------------------
    def _settings(self, dep: Dict[str, Any]) -> Dict[str, Any]:
        return {**self.default_settings(dep, self.model_info(dep)), **(dep.get("settings") or {}), **(dep.get("tuned") or {})}

    def footprint(self, dep: Dict[str, Any], run: Dict[str, Any]) -> Dict[str, Optional[int]]:
        """Measured memory of the server's own process. The scheduler used the change in the whole GPU's use while it
        started, which counts what other programs allocated or freed meanwhile (a shared GPU skewed it by gigabytes).
        A server in WSL is not a Windows process: None there, and the scheduler falls back to the whole-GPU change."""
        pid = run.get("pid")
        in_wsl = self._settings(dep).get("runtime") == "wsl"
        if in_wsl:
            return {"vram_mb": None, "ram_mb": None}  # The Windows PID belongs to the launcher.
        return {"vram_mb": system.process_gpu_mb(pid), "ram_mb": system.process_rss_mb(pid)}

    def command(self, dep: Dict[str, Any], port: int) -> List[str]:
        settings = self._settings(dep)
        in_wsl = settings.get("runtime") == "wsl"
        if in_wsl:
            # A Linux build inside WSL (for example ik_llama.cpp built by install_wsl_build); paths are translated.
            from . import wsl

            exe: Any = settings.get("binary") or f"~/.local/share/localdeploy/{settings.get('flavor', 'llama.cpp')}/build/bin/llama-server"
            help_text = _wsl_help(str(exe))
            convert = lambda p: wsl.to_wsl_path(Path(p))  # noqa: E731
        else:
            exe = find_server(settings.get("binary"))
            if not exe:
                raise EngineError("llama.cpp is not installed. Install it from Settings → Engines.")
            help_text = server_help(exe)
            convert = str
        files = self.resolve_model(dep)
        kind = dep.get("kind", "chat")
        cmd: List[str] = [str(exe), "-m", convert(files["model"]), "--host", "127.0.0.1", "--port", str(port),
                          "--alias", str(dep.get("served_name") or dep["id"])]

        def has(flag: str) -> bool:
            return re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", help_text) is not None

        def add(flag: str, *values: Any) -> None:
            if has(flag):
                cmd.extend([flag, *[str(v) for v in values]])

        def toggle(flag: str, on: bool) -> None:
            """--fit on|off in llama.cpp; a plain switch (--fit) in builds such as ik_llama.cpp."""
            line = next((ln for ln in help_text.splitlines() if re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", ln)), "")
            if re.search(rf"(?<![\w-]){re.escape(flag)} (?! )\S", line):
                add(flag, "on" if on else "off")
            elif on:
                add(flag)

        def spec_name(spec: str) -> Optional[str]:
            """The build's name for a speculative-decoding type: llama.cpp's draft-mtp is ik_llama.cpp's mtp."""
            for name in (spec, spec[len("draft-"):] if spec.startswith("draft-") else None):
                if name and re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", help_text):
                    return name
            return None

        context = dep.get("context") or settings.get("default_context")
        if context:
            cmd.extend(["-c", str(int(context))])
        if settings.get("batch"):
            cmd.extend(["-b", str(settings["batch"]), "-ub", str(settings.get("ubatch") or settings["batch"])])
        if settings.get("flash_attn"):
            add("-fa", settings["flash_attn"])
        kv = settings.get("kv")
        if kv and kv != "f16":
            cmd.extend(["-ctk", kv, "-ctv", kv])
        if settings.get("gpu_layers") == 0:
            # CPU only: without "--device none" llama.cpp still puts the KV cache and compute buffers on the GPU.
            cmd.extend(["-ngl", "0"])
            add("--device", "none")
            toggle("--fit", False)
        elif settings.get("gpu_layers") is not None:
            cmd.extend(["-ngl", str(settings["gpu_layers"])])
            toggle("--fit", False)
        elif settings.get("n_cpu_moe") is not None:
            add("--n-cpu-moe", settings["n_cpu_moe"])
        elif settings.get("fit", True) and has("--fit"):
            toggle("--fit", True)
            if settings.get("fit_target_mb"):
                add("--fit-target", settings["fit_target_mb"])
        elif settings.get("fit", True):
            # Builds without --fit (ik_llama.cpp, older llama.cpp) keep every layer on the CPU unless told otherwise.
            cmd.extend(self._explicit_placement(dep, settings, context, has))
        if settings.get("threads"):
            cmd.extend(["-t", str(int(settings["threads"]))])
        if settings.get("parallel") and not {"-np", "--parallel"} & {str(a) for a in settings.get("extra_args") or []}:
            cmd.extend(["-np", str(settings["parallel"])])
        if kind == "chat":
            if settings.get("jinja"):
                add("--jinja")
            if settings.get("reasoning") in ("on", "off", "auto"):
                # The default for requests that do not say; a request can still ask (chat_template_kwargs.enable_thinking).
                add("--reasoning", settings["reasoning"])
            if settings.get("cache_reuse"):
                add("--cache-reuse", settings["cache_reuse"])
            if settings.get("slot_persist"):
                add("--slot-save-path", convert(paths.slots_dir()))
            if files.get("mmproj"):
                cmd.extend(["--mmproj", convert(files["mmproj"])])
            spec = spec_name(settings["spec"]) if settings.get("spec") else None
            if spec:
                add("--spec-type", spec)
                if settings.get("spec_draft_max"):
                    add("--spec-draft-n-max", settings["spec_draft_max"])
                if settings.get("draft_model") and spec not in ("ngram-simple", "ngram-cache", "draft-mtp", "mtp"):
                    # A separate draft model (a small one of the same family, or an EAGLE-3/DFlash head): on the GPU
                    # with the main model unless that one runs on the CPU.
                    add("-md", convert(settings["draft_model"]))
                    add("-ngld", 0 if settings.get("gpu_layers") == 0 else 999)
        elif kind == "embed":
            cmd.append("--embeddings")
            if settings.get("pooling"):
                cmd.extend(["--pooling", settings["pooling"]])
        elif kind == "rerank":
            cmd.append("--reranking")
        # kind "decision": llama-server serves /v1/systemone by itself for a GGUF decision model.
        load_mode = settings.get("load_mode") or self._auto_load_mode(dep, settings, context)
        if load_mode:
            add("--load-mode", load_mode)
        add("--metrics")
        ttl = int(dep["ttl_minutes"]) if dep.get("ttl_minutes") is not None else self.default_ttl_minutes
        if ttl > 0:
            # LocalDeploy stops a server after ttl idle minutes, and leaves its servers running when it exits so the
            # next start adopts them. Closed for good (a newcomer closes its window), nothing stopped them: a model held
            # its GPU memory and RAM until the next restart. The server now unloads the model by itself five minutes
            # after LocalDeploy would have, and reloads it on the next request (0.5 s for a 0.6B model).
            add("--sleep-idle-seconds", ttl * 60 + 300)
        cmd.extend(str(a) for a in (settings.get("extra_args") or []))
        return cmd

    def _explicit_placement(self, dep: Dict[str, Any], settings: Dict[str, Any], context: Any, has: Any) -> List[str]:
        """What --fit would choose, from the model file and the VRAM free now: every layer on the GPU, or MoE experts
        of the first layers in RAM, or as many whole layers as fit."""
        from .. import estimator

        info = self.model_info(dep)
        machine = estimator.budget()
        if not info or machine.get("unified_memory"):
            return ["-ngl", "999"]
        free_vram = max(0, int(machine.get("vram_free_mb") or 0) - int(machine.get("vram_reserve_mb") or 0))
        ctx = int(context or estimator.context_for(dep, info))
        placed = estimator.place(info, ctx, str(settings.get("kv") or "f16"), free_vram,
                                 engine="llamacpp", kind=dep.get("kind", "chat"), settings=settings)
        if placed["placement"] == "gpu":
            return ["-ngl", "999"]
        if placed["placement"] == "moe-hybrid" and has("--n-cpu-moe"):
            return ["-ngl", "999", "--n-cpu-moe", str(placed.get("cpu_moe_layers") or 0)]
        if placed["placement"] == "cpu":
            return ["-ngl", "0"]
        return ["-ngl", str(placed.get("gpu_layers") or 0)]

    def _auto_load_mode(self, dep: Dict[str, Any], settings: Dict[str, Any], context: Any) -> Optional[str]:
        """Read the file into GPU memory directly when everything fits on the GPU. Memory-mapping (llama.cpp's
        default) keeps the whole file in the process's working set on Windows: measured 15.7 GB of RAM and 10.7 s to
        start for a 17 GB model, against 1.5 GB and 3.6 s without it. Models that spill to RAM keep memory-mapping."""
        if sys.platform != "win32" or settings.get("runtime") == "wsl" or settings.get("gpu_layers") is not None:
            return None
        info = self.model_info(dep)
        gpu = system.gpu_memory()
        if not info or not gpu:
            return None
        from ..estimator import context_for, place

        reserve = int(settings.get("fit_target_mb") or 1024)
        placed = place(info, int(context or context_for(dep, info)), str(settings.get("kv") or "f16"), gpu["free_mb"] - reserve,
                       engine="llamacpp", kind=dep.get("kind", "chat"), settings=settings)
        return "none" if placed["placement"] == "gpu" else None

    def launch(self, dep: Dict[str, Any], port: int, job: Any = None) -> Dict[str, Any]:
        from ..measurement import llama_settings

        cmd = self.command(dep, port)
        memory_settings = llama_settings(cmd)
        log_path = paths.logs_dir() / f"{dep['id']}.log"
        if job:
            job.log("llama-server: " + ", ".join(f"{k}={v}" for k, v in memory_settings.items()))
        if self._settings(dep).get("runtime") == "wsl":
            from . import wsl

            started = wsl.spawn(dep["id"], cmd, log_path, self._settings(dep))
            return {"pid": started["pid"], "port": port, "base_url": f"http://127.0.0.1:{port}", "log_path": str(log_path),
                    "extra": {"memory_settings": memory_settings, "pidfile": started["pidfile"]}}
        pid = system.spawn(cmd, log_path)
        return {"pid": pid, "port": port, "base_url": f"http://127.0.0.1:{port}", "log_path": str(log_path),
                "extra": {"memory_settings": memory_settings}}

    def ready(self, dep: Dict[str, Any], run: Dict[str, Any]) -> bool:
        return http_ok(f"{self.base_url(dep, run)}/health")

    # --- prompt cache across restarts -----------------------------------------------------------------
    def _slot_file(self, dep: Dict[str, Any], slot: int) -> str:
        return f"{re.sub(r'[^A-Za-z0-9_.-]', '_', dep['id'])}-slot{slot}.bin"

    def save_slots(self, dep: Dict[str, Any], run: Dict[str, Any]) -> List[str]:
        base = self.base_url(dep, run)
        saved: List[str] = []
        try:
            slots = requests.get(f"{base}/slots", timeout=5).json()
        except (requests.RequestException, ValueError):
            return saved
        for slot in slots if isinstance(slots, list) else []:
            sid = slot.get("id", 0)
            if not (slot.get("n_ctx") and (slot.get("n_past") or slot.get("prompt") or slot.get("next_token"))):
                continue
            try:
                resp = requests.post(f"{base}/slots/{sid}?action=save", json={"filename": self._slot_file(dep, sid)}, timeout=120)
                if resp.ok and int(resp.json().get("n_saved") or 0) > 0:
                    saved.append(self._slot_file(dep, sid))
            except (requests.RequestException, ValueError):
                continue
        return saved

    def restore_slots(self, dep: Dict[str, Any], run: Dict[str, Any]) -> List[str]:
        restored: List[str] = []
        base = self.base_url(dep, run)
        for path in sorted(paths.slots_dir().glob(self._slot_file(dep, 0).replace("slot0", "slot*"))):
            sid = int(re.search(r"slot(\d+)\.bin$", path.name).group(1))  # type: ignore[union-attr]
            try:
                resp = requests.post(f"{base}/slots/{sid}?action=restore", json={"filename": path.name}, timeout=120)
                if resp.ok:
                    restored.append(path.name)
            except requests.RequestException:
                continue
        return restored

    def after_ready(self, dep: Dict[str, Any], run: Dict[str, Any], job: Any = None) -> Dict[str, Any]:
        settings = {**self.default_settings(dep, None), **(dep.get("settings") or {})}
        if dep.get("kind", "chat") == "chat" and settings.get("slot_persist"):
            restored = self.restore_slots(dep, run)
            if restored and job:
                job.log(f"restored prompt cache: {', '.join(restored)}")
            return {"restored_slots": restored}
        return {}

    def stop(self, dep: Dict[str, Any], run: Dict[str, Any]) -> None:
        if run.get("pid") and system.pid_alive(run["pid"]) and dep.get("kind", "chat") == "chat":
            try:
                self.save_slots(dep, run)
            except Exception:  # noqa: BLE001 - saving the cache must never block a stop
                pass
        if self._settings(dep).get("runtime") == "wsl":
            from . import wsl

            wsl.stop(dep["id"], (run.get("extra") or {}).get("pidfile"), run.get("pid"), self._settings(dep))
            return
        super().stop(dep, run)

    def install_wsl_build(self, job: Any, repo: str = "https://github.com/ikawrakow/ik_llama.cpp", flavor: str = "ik_llama.cpp",
                          cuda_arch: str = "native", jobs: int = 6) -> Dict[str, Any]:
        """Build a llama.cpp variant from source inside WSL2 with CUDA (needs nvcc and cmake there)."""
        from . import wsl

        body = f"""
DIR=$HOME/.local/share/localdeploy/{flavor}
mkdir -p "$(dirname "$DIR")"
if [ -d "$DIR/.git" ]; then git -C "$DIR" pull --ff-only; else git clone --depth 1 {repo} "$DIR"; fi
export PATH=/usr/local/cuda/bin:$PATH
# Build tools without root: cmake and ninja from pip in LocalDeploy's own environment when the system has none.
TOOLS=$HOME/.local/share/localdeploy/build-env
if ! command -v cmake >/dev/null; then
  if [ ! -x "$TOOLS/bin/cmake" ]; then
    PY=$(ls $HOME/.local/share/localdeploy/vllm-env/bin/python $HOME/miniconda3/bin/python3 2>/dev/null | head -1)
    [ -n "$PY" ] || {{ echo "No Python with venv support in WSL to install cmake into"; exit 3; }}
    "$PY" -m venv "$TOOLS" && "$TOOLS/bin/pip" install -q cmake ninja
  fi
  export PATH=$TOOLS/bin:$PATH
fi
cmake -S "$DIR" -B "$DIR/build" -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={cuda_arch} -DLLAMA_CURL=OFF
# CUDA kernels take several GB of RAM each to compile; a few jobs at a time keep the WSL VM from running out of memory.
cmake --build "$DIR/build" --target llama-server -j {jobs}
"$DIR/build/bin/llama-server" --version 2>&1 | tail -2
"""
        job.update(phase="build", message=f"Building {flavor} in WSL (this compiles CUDA kernels and takes a while)…")
        result = wsl.run(f"build-{flavor}", body, None, timeout=7200, change=True)
        job.log(result["out"][-3000:])
        if result["code"] != 0:
            raise EngineError(f"Build failed: {result['out'][-600:]}")
        return {"installed": True, "flavor": flavor, "binary": f"~/.local/share/localdeploy/{flavor}/build/bin/llama-server", "runtime": "wsl"}


_WSL_HELP: Dict[str, str] = {}


def _wsl_help(exe: str) -> str:
    if exe not in _WSL_HELP:
        from . import wsl

        _WSL_HELP[exe] = wsl.run("llama-help", f"{exe} --help 2>&1 || true", None, timeout=60)["out"]
    return _WSL_HELP[exe]


ENGINE = LlamaCppEngine()
