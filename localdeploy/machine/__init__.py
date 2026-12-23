"""What this machine has and what is in use: GPUs, RAM, CPU, disks' tools and local ports.

The one owner of machine facts. Routes, the scheduler, the recommender, the benchmark and Strata's monitor all read
them here, so two pages cannot disagree and no caller starts a probe of its own (tests/test_machine.py fails when
another module names a vendor tool). Live readings come from the drivers' own libraries (NVML, Windows' DXGI and
performance counters, sysfs) and cost well under a millisecond, so they are always fresh. Facts that do not change
while the gateway runs, and the few sources that need a separate program, are remembered for a limited time.
"""
from __future__ import annotations

from .inventory import detect_hardware, estimate_gpu_placement, gpu_memory, ram_memory, summarize_gpus
from .loopback import accepts
from .memory import forget, remember
from .nvml import cuda_major, nvidia_gpus
from .processes import gpu_processes, process_gpu_mb, ram_programs

__all__ = ["accepts", "cuda_major", "detect_hardware", "estimate_gpu_placement", "forget", "gpu_memory",
           "gpu_processes", "nvidia_gpus", "process_gpu_mb", "ram_memory", "ram_programs", "remember",
           "summarize_gpus"]
