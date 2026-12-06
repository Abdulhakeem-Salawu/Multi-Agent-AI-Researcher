from __future__ import annotations

import math
from typing import Any


def estimate_modal_compute_cost(
    active_container_seconds: float,
    *,
    gpu: str,
    gpu_usd_per_second: float,
    requested_cpu_physical_cores: float,
    cpu_usd_per_core_second: float,
    requested_memory_gib: float,
    memory_usd_per_gib_second: float,
) -> dict[str, Any]:
    """Estimate allocated Modal compute for a measured active-container interval.

    This deliberately reports an estimate, not invoice-exact billing. The caller is
    responsible for supplying the resource rates and requested resource quantities.
    """
    values = (
        active_container_seconds,
        gpu_usd_per_second,
        requested_cpu_physical_cores,
        cpu_usd_per_core_second,
        requested_memory_gib,
        memory_usd_per_gib_second,
    )
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in values):
        raise ValueError("Compute cost inputs must be finite and non-negative.")

    seconds = round(float(active_container_seconds), 3)
    gpu_cost = seconds * float(gpu_usd_per_second)
    cpu_cost = seconds * float(requested_cpu_physical_cores) * float(cpu_usd_per_core_second)
    memory_cost = seconds * float(requested_memory_gib) * float(memory_usd_per_gib_second)
    return {
        "estimate_status": "estimated",
        "currency": "USD",
        "active_container_seconds": seconds,
        "gpu": gpu,
        "gpu_cost_usd": round(gpu_cost, 8),
        "cpu_requested_physical_cores": float(requested_cpu_physical_cores),
        "cpu_cost_usd": round(cpu_cost, 8),
        "memory_requested_gib": float(requested_memory_gib),
        "memory_cost_usd": round(memory_cost, 8),
        "estimated_total_compute_cost_usd": round(gpu_cost + cpu_cost + memory_cost, 8),
        "pricing_rates_usd_per_second": {
            "gpu": float(gpu_usd_per_second),
            "physical_cpu_core": float(cpu_usd_per_core_second),
            "memory_gib": float(memory_usd_per_gib_second),
        },
        "cost_basis": (
            "Requested resource rates multiplied by measured snapshot-wake plus worker-execution "
            "seconds; this is an allocation estimate, not invoice-exact billing."
        ),
    }
