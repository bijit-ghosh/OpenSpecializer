"""Host / accelerator resource probes (GPU via NVML when available, else explicit absence)."""

from __future__ import annotations

import resource
import sys


def collect_resource_metrics() -> dict[str, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss_kb = usage.ru_maxrss / (1024 if sys.platform == "darwin" else 1)
    out: dict[str, float] = {
        "cpu_user_seconds": float(usage.ru_utime),
        "cpu_system_seconds": float(usage.ru_stime),
        "max_rss_mb": float(rss_kb) / 1024.0,
        "gpu_count": 0.0,
        "gpu_probe_available": 0.0,
        "gpu_probe_failed": 0.0,
    }
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        return out  # explicit: gpu_probe_available=0 tells dashboards NVML is absent
    try:  # pragma: no cover - depends on host GPU
        out["gpu_probe_available"] = 1.0

        pynvml.nvmlInit()
        n = pynvml.nvmlDeviceGetCount()
        out["gpu_count"] = float(n)
        for i in range(n):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            out[f"gpu{i}_util_pct"] = float(util.gpu)
            out[f"gpu{i}_vram_used_mb"] = float(mem.used) / 2**20
            out[f"gpu{i}_vram_total_mb"] = float(mem.total) / 2**20
    except Exception:  # pragma: no cover - reported, never hidden
        out["gpu_probe_failed"] = 1.0
    return out
