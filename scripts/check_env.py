"""Basic environment sanity check for PyTorch on Apple Silicon (CPU vs MPS)."""

from __future__ import annotations

import platform
import time

import matplotlib
import numpy as np
import scipy
import torch


def bench_matmul(device: torch.device, size: int = 512, iters: int = 50) -> float:
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    # Warmup
    _ = a @ b
    if device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    if device.type == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def main() -> None:
    print(f"Python:     {platform.python_version()}")
    print(f"Platform:   {platform.platform()}")
    print(f"PyTorch:    {torch.__version__}")
    print(f"NumPy:      {np.__version__}")
    print(f"SciPy:      {scipy.__version__}")
    print(f"Matplotlib: {matplotlib.__version__}")
    print(f"MPS avail:  {torch.backends.mps.is_available()}")

    cpu_ms = bench_matmul(torch.device("cpu"))
    print(f"512x512 matmul on CPU: {cpu_ms:.3f} ms/iter")

    if torch.backends.mps.is_available():
        mps_ms = bench_matmul(torch.device("mps"))
        print(f"512x512 matmul on MPS: {mps_ms:.3f} ms/iter")


if __name__ == "__main__":
    main()
