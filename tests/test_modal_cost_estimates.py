from __future__ import annotations

import pytest

from research_core.costs import estimate_modal_compute_cost


def test_modal_cost_estimate_breaks_down_gpu_cpu_and_memory() -> None:
    result = estimate_modal_compute_cost(
        10.0,
        gpu="NVIDIA L4",
        gpu_usd_per_second=0.000222,
        requested_cpu_physical_cores=8,
        cpu_usd_per_core_second=0.0000131,
        requested_memory_gib=32,
        memory_usd_per_gib_second=0.00000222,
    )

    assert result["gpu_cost_usd"] == pytest.approx(0.00222)
    assert result["cpu_cost_usd"] == pytest.approx(0.001048)
    assert result["memory_cost_usd"] == pytest.approx(0.0007104)
    assert result["estimated_total_compute_cost_usd"] == pytest.approx(0.0039784)
    assert result["active_container_seconds"] == 10.0
    assert result["estimate_status"] == "estimated"


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf")])
def test_modal_cost_estimate_rejects_invalid_duration(seconds: float) -> None:
    with pytest.raises(ValueError):
        estimate_modal_compute_cost(
            seconds,
            gpu="NVIDIA L4",
            gpu_usd_per_second=0.000222,
            requested_cpu_physical_cores=8,
            cpu_usd_per_core_second=0.0000131,
            requested_memory_gib=32,
            memory_usd_per_gib_second=0.00000222,
        )


def test_modal_cost_estimate_rejects_negative_rates() -> None:
    with pytest.raises(ValueError):
        estimate_modal_compute_cost(
            5,
            gpu="NVIDIA L4",
            gpu_usd_per_second=-0.01,
            requested_cpu_physical_cores=8,
            cpu_usd_per_core_second=0.0000131,
            requested_memory_gib=32,
            memory_usd_per_gib_second=0.00000222,
        )
