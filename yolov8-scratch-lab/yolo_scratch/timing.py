"""Latency measurement with warm-up and (on CUDA) explicit synchronisation."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch


def benchmark(
    fn: Callable[[], Any],
    warmup: int = 10,
    iters: int = 50,
    device: str = "cpu",
    sync: bool = True,
) -> dict[str, float | int | list[float]]:
    """Time ``fn()`` ``iters`` times after ``warmup`` untimed calls.

    On CUDA, kernels run asynchronously: with ``sync=True`` we call ``torch.cuda.synchronize()`` before
    starting and before stopping each timer. ``warmup=0`` and ``sync=False`` are allowed on purpose, to
    demonstrate the measurement pitfalls they cause.

    Returns a dict with ``median_ms``, ``p90_ms``, ``mean_ms``, ``min_ms``, ``times_ms``, ``warmup``, ``iters``.
    """
    if iters < 1:
        raise ValueError("iters must be >= 1")
    do_sync = sync and str(device).startswith("cuda") and torch.cuda.is_available()

    def _sync() -> None:
        if do_sync:
            torch.cuda.synchronize()

    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(iters):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        times.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(times)
    return {
        "median_ms": float(np.median(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "times_ms": times,
        "warmup": warmup,
        "iters": iters,
    }
