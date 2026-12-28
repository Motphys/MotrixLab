# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from motrix_rl.log.system_metrics import system_scalars
from motrix_rl.system_metrics import CpuLoad, GpuDeviceUsage, MemoryUsage, SystemStats


def test_system_scalars_use_the_fixed_key_list():
    gib = 1024**3
    stats = SystemStats(
        gpu_utilization_percent=None,
        gpu_memory_usage=None,
        cpu_load=CpuLoad(
            utilization_percent=37.5,
            used_logical_cpus=3.0,
            logical_cpu_count=8,
            physical_core_count=4,
            iowait_percent=0.0,
            steal_percent=0.0,
            per_core_percent=(37.5,) * 8,
        ),
        memory_usage=MemoryUsage(used_bytes=3 * gib, total_bytes=16 * gib),
        gpu_devices=[
            GpuDeviceUsage(index=0, utilization_percent=55.0, memory=MemoryUsage(used_bytes=2 * gib, total_bytes=gib)),
            GpuDeviceUsage(index=1, utilization_percent=None, memory=None),
        ],
    )

    assert system_scalars(stats) == {
        "sys/cpu_percent": 37.5,
        "sys/mem_used_gb": 3.0,
        "sys/gpu0/util_percent": 55.0,
        "sys/gpu0/mem_used_gb": 2.0,
    }
    assert system_scalars(SystemStats(None, None, None, None, None)) == {}
