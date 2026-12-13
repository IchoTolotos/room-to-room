"""Size the feature extraction pool by both CPU quota and memory headroom."""

import math
import os
from pathlib import Path

RESERVE_GIB = 8.0  # the parent process, CUDA context and page cache stay outside the pool's budget


def usable_cpus() -> int:
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    v2 = Path("/sys/fs/cgroup/cpu.max")
    v1q, v1p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if v2.exists():
        quota, period = v2.read_text().split()
        if quota != "max":
            n = min(n, max(1, math.floor(int(quota) / int(period))))
    elif v1q.exists() and v1p.exists():
        quota = int(v1q.read_text())
        if quota > 0:  # -1: no quota
            n = min(n, max(1, math.floor(quota / int(v1p.read_text()))))
    return n


def memory_limit_gib() -> float:
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    v2 = Path("/sys/fs/cgroup/memory.max")
    v1 = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if v2.exists():
        if v2.read_text().strip() != "max":
            total = min(total, int(v2.read_text()))
    elif v1.exists():
        total = min(
            total, int(v1.read_text())
        )  # "no limit" is a huge number, so min() keeps the host's RAM
    return total / 2**30


def pool_size(gib_per_worker: float) -> int:
    """Processes for a pool whose workers each peak at `gib_per_worker` (measured, with headroom)."""
    by_memory = math.floor((memory_limit_gib() - RESERVE_GIB) / gib_per_worker)
    return max(1, min(usable_cpus(), by_memory))
