"""llama.cpp places the last N blocks on the GPU and can keep expert tensors of
the first K blocks in RAM. Only the overlap moves additional bytes off the GPU.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Placement:
    gpu_layers: int | None
    cpu_experts: int | None
    all_experts: bool

    @property
    def explicit(self) -> bool:
        return self.gpu_layers is not None or self.cpu_experts is not None or self.all_experts

    @classmethod
    def read(cls, settings: dict) -> Placement:
        from .measurement import llama_settings

        flags = llama_settings([str(a) for a in settings.get("extra_args") or []])

        def count(key):
            value = flags.get(key, settings.get(key))
            if value is None:
                return None
            if not str(value).isascii() or not str(value).isdigit() or len(str(value)) > 9:
                raise ValueError(f"{key} must be a nonnegative integer.")
            return int(value)

        plan = cls(count("gpu_layers"), count("n_cpu_moe"), bool(flags.get("cpu_moe")))
        if plan.all_experts and plan.cpu_experts is not None:
            raise ValueError("Choose either --cpu-moe or a CPU expert layer count.")
        return plan


def expert_prefix(info: dict, layers: int) -> list[int]:
    """Cumulative expert bytes. Older or approximate headers have only a total."""
    sizes = info.get("expert_layer_bytes") or []
    total = info.get("expert_bytes") or 0
    if len(sizes) != layers or sum(sizes) != total:
        return [total * i // layers for i in range(layers + 1)]
    prefix = [0]
    for size in sizes:
        prefix.append(prefix[-1] + size)
    return prefix


def gpu_weights(info: dict, layers: int, gpu: int, cpu_experts: int) -> int:
    """Count each block once. Reserve non-block weights on GPU for full offload."""
    total = info["tensor_bytes"]
    first = layers - gpu
    sizes = info.get("layer_bytes") or []
    if not first:
        weights = total
    elif len(sizes) == layers and 0 < sum(sizes) <= total:
        weights = sum(sizes[first:])
    else:
        weights = total * gpu // layers
    prefix = expert_prefix(info, layers)
    return max(0, weights - max(0, prefix[cpu_experts] - prefix[first]))
