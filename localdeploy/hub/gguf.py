"""Read a GGUF file's metadata and tensor table without loading the weights.

Works on a local file or on a remote file through HTTP range requests (so a quant can be
fit-checked before it is downloaded). The tensor table gives exact sizes, which split a
mixture-of-experts model into dense weights and expert weights; the attention metadata
gives the KV-cache cost per token.
"""
from __future__ import annotations

import re
import sqlite3
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


from .. import internet

GGUF_MAGIC = b"GGUF"
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
    12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
    26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}
_QUANT_IN_NAME = re.compile(
    r"(?i)(?:^|[-_.])((?:UD-)?(?:IQ\d_[A-Z]+|Q\d_K_[A-Z]+|Q\d_K|Q\d_\d(?:_\d_\d)?|Q\d|BF16|F16|F32|MXFP4(?:_MOE)?))(?=[-_.]|$)"
)
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


class GGUFError(ValueError):
    pass


class _RemoteReader:
    """File-like reader over HTTP range requests, fetching ahead in chunks."""

    def __init__(self, url: str, chunk: int = 4 << 20, headers: Optional[Dict[str, str]] = None, limit: int = 64 << 20):
        self.url, self.chunk, self.headers, self.limit = url, chunk, headers or {}, limit
        self.buf = b""
        self.pos = 0
        self.size: Optional[int] = None

    def _fill(self, need_end: int) -> None:
        while len(self.buf) < need_end:
            if len(self.buf) >= self.limit:
                raise GGUFError("GGUF header is larger than the remote read limit.")
            start = len(self.buf)
            end = start + self.chunk - 1
            resp = internet.get(self.url, headers={**self.headers, "Range": f"bytes={start}-{end}"}, timeout=30, allow_redirects=True)
            if resp.status_code not in (200, 206):
                raise GGUFError(f"HTTP {resp.status_code} reading {self.url}")
            match = re.search(r"/(\d+)$", resp.headers.get("Content-Range", ""))
            if match:
                self.size = int(match.group(1))
            data = resp.content if resp.status_code == 206 else resp.content[start:end + 1]
            if not data:
                raise GGUFError("Unexpected end of remote file.")
            self.buf += data

    def read(self, n: int) -> bytes:
        self._fill(self.pos + n)
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def tell(self) -> int:
        return self.pos


class _Parser:
    def __init__(self, handle: Any):
        self.h = handle

    def take(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        data = self.h.read(size)
        if len(data) != size:
            raise GGUFError("Unexpected end of GGUF header.")
        return struct.unpack(fmt, data)[0]

    def string(self) -> str:
        length = self.take("<Q")
        if length > 1 << 24:
            raise GGUFError("Implausible string length in GGUF header.")
        return self.h.read(length).decode("utf-8", "replace")

    def value(self, vtype: int, keep_arrays: bool) -> Any:
        if vtype in _SCALARS:
            return self.take(_SCALARS[vtype])
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype = self.take("<I")
            count = self.take("<Q")
            if etype in _SCALARS:
                fmt = _SCALARS[etype]
                size = struct.calcsize(fmt)
                raw = self.h.read(size * count)
                if not keep_arrays:
                    return {"array_len": count}
                return list(struct.unpack(f"<{count}{fmt[1]}", raw))
            if etype == 8 and not keep_arrays:
                # A tokenizer's vocabulary and merges: hundreds of thousands of strings nobody reads. Skip them
                # without decoding (measured: 12 s of a recommendation went into decoding vocabularies).
                read, unpack = self.h.read, struct.unpack
                for _ in range(count):
                    head = read(8)
                    if len(head) != 8:
                        raise GGUFError("Unexpected end of GGUF header.")
                    (length,) = unpack("<Q", head)
                    if length > 1 << 24:
                        raise GGUFError("Implausible string length in GGUF header.")
                    read(length)
                return {"array_len": count}
            items = []
            for _ in range(count):
                item = self.value(etype, keep_arrays=False)
                if keep_arrays and len(items) < 8:
                    items.append(item)
            return items if keep_arrays and count <= 8 else {"array_len": count}
        raise GGUFError(f"Unknown GGUF value type {vtype}.")


# Arrays worth keeping whole: per-layer head counts (hybrid models) are small.
_KEEP_ARRAYS = re.compile(r"\.(attention\.head_count_kv|attention\.head_count|feed_forward_length|attention\.sliding_window_pattern)$")


def _parse(handle: Any, file_size: Optional[int]) -> Dict[str, Any]:
    p = _Parser(handle)
    if handle.read(4) != GGUF_MAGIC:
        raise GGUFError("Not a GGUF file.")
    version = p.take("<I")
    if version < 2:
        raise GGUFError(f"GGUF version {version} is too old.")
    n_tensors = p.take("<Q")
    n_kv = p.take("<Q")
    meta: Dict[str, Any] = {}
    for _ in range(n_kv):
        key = p.string()
        vtype = p.take("<I")
        meta[key] = p.value(vtype, keep_arrays=bool(_KEEP_ARRAYS.search(key)))
    tensors: List[Tuple[str, List[int], int, int]] = []
    for _ in range(n_tensors):
        name = p.string()
        n_dims = p.take("<I")
        dims = [p.take("<Q") for _ in range(n_dims)]
        ttype = p.take("<I")
        offset = p.take("<Q")
        tensors.append((name, dims, ttype, offset))
    alignment = int(meta.get("general.alignment") or 32)
    header_end = handle.tell()
    data_start = (header_end + alignment - 1) // alignment * alignment
    return {"version": version, "meta": meta, "tensors": tensors, "data_start": data_start, "file_size": file_size}


def _tensor_sizes(parsed: Dict[str, Any]) -> List[Tuple[str, List[int], int]]:
    """(name, dims, bytes) per tensor. Sizes come from the offsets, so no quant-type table is needed."""
    tensors = sorted(parsed["tensors"], key=lambda t: t[3])
    file_size = parsed.get("file_size")
    out = []
    for i, (name, dims, _ttype, offset) in enumerate(tensors):
        if i + 1 < len(tensors):
            size = tensors[i + 1][3] - offset
        elif file_size:
            size = file_size - parsed["data_start"] - offset
        else:
            size = out[-1][2] if out else 0
        out.append((name, dims, max(0, int(size))))
    return out


def _arch_value(meta: Dict[str, Any], arch: str, key: str) -> Any:
    return meta.get(f"{arch}.{key}")


def _sliding_window(meta: Dict[str, Any], arch: str, layers: int, kv_heads: List[int],
                    key_len: int, val_len: int) -> Dict[str, Any]:
    """Split the cache by KV elements, not just layer count. Keep uncertain layouts at full context."""
    prefix = f"{arch}.attention."
    window = meta.get(prefix + "sliding_window")
    pattern = meta.get(prefix + "sliding_window_pattern")
    if not window and pattern is None and arch != "gpt-oss":
        return {}
    unknown = {"source": "fallback", "window": window if type(window) is int and window > 0 else None}
    if (not unknown["window"] or not layers or len(kv_heads) != layers or min(kv_heads) < 0
            or meta.get(prefix + "kv_lora_rank") or meta.get(f"{arch}.full_attention_interval")):
        return unknown

    # llama.cpp load_swa_pattern reads a per-layer mask or a period. Some model loaders ignore this
    # field altogether, so only apply the discount where the layout is known.
    dense_first = {"cohere2moe", "laguna", "modern-bert", "smallthinker"}
    if arch not in dense_first and arch not in {
        "afmoe", "cohere2", "ergo", "exaone4", "exaone-moe", "gemma2", "gemma3", "gemma3n", "gemma4",
        "gemma-embedding", "gemma-embedding2", "gpt-oss", "limite", "llama4", "mellum", "muse-glimmer",
        "olmo2", "plamo3", "quark", "ricursive",
    }:
        return unknown
    source = "gguf"
    if pattern is None and arch == "gpt-oss":
        # src/models/openai-moe.cpp defaults to sliding, full, sliding, full, ...
        pattern, source = 2, "gpt-oss"
    if isinstance(pattern, list) and len(pattern) == layers and all(type(x) in (int, bool) and x in (0, 1) for x in pattern):
        mask = pattern
    elif type(pattern) is int and pattern >= 0 and arch != "gemma4":
        # A zero period selects all layers. A period of one selects none.
        offset = 0 if arch in dense_first else 1
        mask = [pattern == 0 or (i + offset) % pattern != 0 for i in range(layers)]
    else:
        return unknown
    key_swa = meta.get(prefix + "key_length_swa", key_len)
    val_swa = meta.get(prefix + "value_length_swa", val_len)
    if not all(type(x) is int and x > 0 for x in (key_len, val_len, key_swa, val_swa)):
        return unknown
    sliding_heads = sum(n for n, sliding in zip(kv_heads, mask) if sliding)
    return {"source": source, "window": window, "layers": sum(bool(n and sliding) for n, sliding in zip(kv_heads, mask)),
            "elems_per_token": sliding_heads * (key_swa + val_swa),
            "full_elems_per_token": (sum(kv_heads) - sliding_heads) * (key_len + val_len)}


def summarize(parsed: Dict[str, Any], filename: str = "") -> Dict[str, Any]:
    meta = parsed["meta"]
    arch = str(meta.get("general.architecture") or "unknown")
    sizes = _tensor_sizes(parsed)
    total = sum(s for _, _, s in sizes)
    expert = 0
    expert_layers: Dict[int, int] = {}
    params = 0
    for _, dims, _ in sizes:
        count = 1
        for d in dims:
            count *= int(d)
        params += count
    layers = int(_arch_value(meta, arch, "block_count") or 0)
    per_layer: Dict[int, int] = {}
    for name, _, size in sizes:
        match = re.match(r"blk\.(\d+)\.", name)
        if "_exps" in name or ".experts." in name:
            expert += size
            if match:
                index = int(match.group(1))
                expert_layers[index] = expert_layers.get(index, 0) + size
        if match:
            per_layer[int(match.group(1))] = per_layer.get(int(match.group(1)), 0) + size
    heads = _arch_value(meta, arch, "attention.head_count")
    kv_heads = _arch_value(meta, arch, "attention.head_count_kv")
    emb = int(_arch_value(meta, arch, "embedding_length") or 0)
    head_count = max(heads) if isinstance(heads, list) and heads else int(heads or 0)
    head_dim = emb // head_count if emb and head_count else 0
    key_len = int(_arch_value(meta, arch, "attention.key_length") or head_dim or 0)
    val_len = int(_arch_value(meta, arch, "attention.value_length") or head_dim or 0)
    if isinstance(kv_heads, list):
        kv_per_layer = [int(x) for x in kv_heads]
    else:
        n_kv = int(kv_heads or head_count or 0)
        kv_per_layer = [n_kv] * layers
        interval = _arch_value(meta, arch, "full_attention_interval")
        if interval:
            kv_per_layer = [n_kv if (i + 1) % int(interval) == 0 else 0 for i in range(layers)]
    mla_rank = _arch_value(meta, arch, "attention.kv_lora_rank")
    if mla_rank:  # multi-head latent attention caches the compressed latent, not per-head K/V
        rope_dim = int(_arch_value(meta, arch, "rope.dimension_count") or 64)
        kv_elems_per_token = (int(mla_rank) + rope_dim) * layers
    else:
        kv_elems_per_token = sum(h * (key_len + val_len) for h in kv_per_layer)
    swa = _sliding_window(meta, arch, layers, kv_per_layer, key_len, val_len)
    if "elems_per_token" in swa:
        kv_elems_per_token = swa["full_elems_per_token"] + swa["elems_per_token"]
    file_type = meta.get("general.file_type")
    quant = _FILE_TYPES.get(int(file_type)) if isinstance(file_type, int) else None
    name_quant = quant_from_name(filename)
    vocab = meta.get("tokenizer.ggml.tokens")
    vocab_size = vocab.get("array_len") if isinstance(vocab, dict) else (len(vocab) if isinstance(vocab, list) else 0)
    return {
        "arch": arch,
        "name": meta.get("general.name") or Path(filename).stem,
        "size_label": meta.get("general.size_label"),
        "quant": name_quant or quant,
        "params_b": round(params / 1e9, 2),
        "context_length": int(_arch_value(meta, arch, "context_length") or 0),
        "layers": layers,
        "embedding_length": emb,
        "vocab_size": int(vocab_size or _arch_value(meta, arch, "vocab_size") or 0),
        "attention_layers": sum(1 for h in kv_per_layer if h) if not mla_rank else layers,
        "kv_elems_per_token": int(kv_elems_per_token),
        **({"swa": swa} if swa else {}),
        "experts": int(_arch_value(meta, arch, "expert_count") or 0),
        "experts_used": int(_arch_value(meta, arch, "expert_used_count") or 0),
        "mtp_layers": int(_arch_value(meta, arch, "nextn_predict_layers") or 0),
        "pooling": _arch_value(meta, arch, "pooling_type"),
        "has_chat_template": "tokenizer.chat_template" in meta,
        "split_count": int(meta.get("split.count") or 1),
        "tensor_bytes": total,
        "expert_bytes": expert,
        "expert_layer_bytes": [expert_layers.get(i, 0) for i in range(layers)],
        "dense_bytes": total - expert,
        "layer_bytes": [per_layer.get(i, 0) for i in range(layers)],
        "is_projector": arch == "clip" or "mmproj" in filename.lower(),
    }


def quant_from_name(filename: str) -> Optional[str]:
    match = _QUANT_IN_NAME.search(Path(filename).name.replace(".gguf", "").replace(".GGUF", "") + ".")
    return match.group(1).upper() if match else None


def model_name(ref: str) -> str:
    """What a model is called, however it is packaged: ``qwen3-5-9b`` for ``qwen3.5:9b-q8_0``, for
    ``hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf`` and for a card named "Qwen3.5 9B"."""
    text = re.sub(r"\(.*?\)", "", str(ref or "")).replace("\\", "/").rsplit("/", 1)[-1]
    text = SPLIT_RE.sub("", text)
    text = re.sub(r"(?i)\.gguf$", "", text).removeprefix("ollama:").removesuffix(":latest")
    return re.sub(r"[^a-z0-9]+", "-", _QUANT_IN_NAME.sub("", text).lower()).strip("-")


def split_parts(path: Path) -> List[Path]:
    """All parts of a split GGUF (``-00001-of-00003.gguf``), in order; just the file otherwise."""
    match = SPLIT_RE.search(path.name)
    if not match:
        return [path]
    total = int(match.group(2))
    stem = path.name[: match.start()]
    return [path.with_name(f"{stem}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]


def read_file(path: Path) -> Dict[str, Any]:
    """Summary of a local GGUF; split models are read part by part and added up."""
    parts = split_parts(Path(path))
    combined: Optional[Dict[str, Any]] = None
    for part in parts:
        if not part.exists():
            raise GGUFError(f"Missing split part {part.name}.")
        with open(part, "rb") as handle:
            summary = summarize(_parse(handle, part.stat().st_size), part.name)
        if combined is None:
            combined = summary
        else:
            for key in ("tensor_bytes", "expert_bytes", "dense_bytes"):
                combined[key] += summary[key]
            combined["params_b"] = round(combined["params_b"] + summary["params_b"], 2)
            for key in ("layer_bytes", "expert_layer_bytes"):
                for i, size in enumerate(summary[key]):
                    if i < len(combined[key]):
                        combined[key][i] += size
    assert combined is not None
    combined["file_bytes"] = sum(p.stat().st_size for p in parts)
    combined["parts"] = [str(p) for p in parts]
    return combined


def read_remote(url: str, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    reader = _RemoteReader(url, headers=headers)
    parsed = _parse(reader, None)
    parsed["file_size"] = reader.size
    summary = summarize(parsed, url.rsplit("/", 1)[-1])
    summary["file_bytes"] = reader.size
    return summary


def is_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(4) == GGUF_MAGIC
    except OSError:
        return False


_CACHE: Dict[Tuple[str, int, float], Dict[str, Any]] = {}
SUMMARY_VERSION = 2  # raise it when ``summarize`` changes, so saved summaries are read again


def _saved_or_read(path: Path, stamp: str) -> Dict[str, Any]:
    """The summary from an earlier run, or read now and saved. Reading steps over a vocabulary of several hundred thousand
    strings (0.2 s a file), which every restart paid again for every model on the machine."""
    from . import state

    try:
        saved = state.model_header(str(path), stamp)
    except (sqlite3.Error, ValueError, OSError):  # an unreadable cache costs time, never an answer
        saved = None
    if saved is not None:
        return saved
    summary = read_file(path)
    try:
        state.save_model_header(str(path), stamp, summary)
    except (sqlite3.Error, OSError):
        pass
    return summary


def read_cached(path: Path) -> Optional[Dict[str, Any]]:
    """read_file, remembered by path, size and modification time, also across restarts; None when unreadable."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    key = (str(path), stat.st_size, stat.st_mtime)
    if key not in _CACHE:
        try:
            _CACHE[key] = _saved_or_read(Path(path), f"{SUMMARY_VERSION}:{stat.st_size}:{stat.st_mtime}")
        except (GGUFError, OSError, struct.error):
            return None
    return _CACHE[key]


__all__ = ["read_file", "read_remote", "read_cached", "quant_from_name", "split_parts", "is_gguf", "GGUFError"]
