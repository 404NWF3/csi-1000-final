"""在导入数值计算库之前，为课程命令行程序配置 CPU 线程。"""
from __future__ import annotations

import math
import os
from pathlib import Path

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_CPU_MAX_PATH = Path("/sys/fs/cgroup/cpu.max")
_CPU_QUOTA_PATH = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
_CPU_PERIOD_PATH = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")


def _positive_int(value: str, name: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是正整数，收到 {value!r}") from exc
    if result < 1:
        raise ValueError(f"{name} 必须是正整数，收到 {value!r}")
    return result


def cpu_affinity_count() -> int:
    """返回调度亲和性可见的 CPU 数；Docker --cpus 不会改变这个值。"""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _quota_to_cpus(quota: int, period: int) -> int | None:
    if quota <= 0 or period <= 0:
        return None
    return max(1, math.ceil(quota / period))


def cpu_quota_count() -> int | None:
    """读取 cgroup v1/v2 CPU quota；无配额或不可读时返回 None。"""
    try:
        quota_text, period_text = _CPU_MAX_PATH.read_text().split()[:2]
        if quota_text != "max":
            return _quota_to_cpus(int(quota_text), int(period_text))
    except (OSError, ValueError):
        pass
    try:
        quota = int(_CPU_QUOTA_PATH.read_text().strip())
        period = int(_CPU_PERIOD_PATH.read_text().strip())
        return _quota_to_cpus(quota, period)
    except (OSError, ValueError):
        return None


def default_thread_count() -> int:
    """同时考虑 CPU affinity 和 CFS quota，避免按宿主机核数盲目建线程。"""
    affinity = cpu_affinity_count()
    quota = cpu_quota_count()
    return max(1, min(affinity, quota if quota is not None else affinity))


def configure_environment() -> int:
    """在 import NumPy/PyTorch 前调用；返回本次应使用的 PyTorch 线程数。

    SUFE_CPU_THREADS 是统一的显式覆盖项。未设置时，保留用户已有的
    OMP/MKL/OpenBLAS/NumExpr 配置，只为缺省变量填入 cgroup 感知的安全值。
    """
    override = os.environ.get("SUFE_CPU_THREADS")
    if override is not None:
        threads = _positive_int(override, "SUFE_CPU_THREADS")
        for name in _THREAD_ENV_VARS:
            os.environ[name] = str(threads)
        return threads

    detected = default_thread_count()
    for name in _THREAD_ENV_VARS:
        os.environ.setdefault(name, str(detected))
    return _positive_int(os.environ["OMP_NUM_THREADS"], "OMP_NUM_THREADS")


def configure_torch(threads: int) -> None:
    """在 CLI 的数值计算开始前调用一次；不要在可重复 import 的库中调用。"""
    threads = _positive_int(threads, "CPU 线程数")
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)
