#!/usr/bin/env python3
"""Bounded synthetic GEMM load for GPU power/stability checks.

This is deliberately not a training optimization.  Do not run it alongside
RL training unless you explicitly accept the extra memory/compute contention.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import time


def _worker(gpu: int, matrix_size: int, seconds: float, dtype_name: str) -> None:
    import torch

    torch.cuda.set_device(gpu)
    dtype = torch.float16 if dtype_name == "float16" else torch.bfloat16
    device = torch.device(f"cuda:{gpu}")

    # Keep tensors in inference mode and avoid autograd allocations.
    with torch.inference_mode():
        a = torch.randn((matrix_size, matrix_size), device=device, dtype=dtype)
        b = torch.randn((matrix_size, matrix_size), device=device, dtype=dtype)
        c = torch.empty_like(a)
        torch.mm(a, b, out=c)
        torch.cuda.synchronize(device)

        deadline = time.monotonic() + seconds
        iterations = 0
        while time.monotonic() < deadline:
            torch.mm(a, b, out=c)
            # Prevent the compiler/runtime from treating the result as dead.
            a, c = c, a
            iterations += 1
            if iterations % 10 == 0:
                torch.cuda.synchronize(device)
        torch.cuda.synchronize(device)
    print(f"gpu={gpu} matrix={matrix_size} iterations={iterations}", flush=True)


def _matrix_size(memory_mib: int, dtype_bytes: int, safety: float = 0.70) -> int:
    # A, B and C are resident. Leave room for GEMM workspace and the CUDA
    # context; the requested value is an upper bound, not a reservation.
    usable = memory_mib * 1024 * 1024 * safety
    n = int(math.sqrt(usable / (3 * dtype_bytes)))
    return max(1024, min(n, 16384))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--memory-mib", type=int, default=1000)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--matrix-size", type=int, default=0)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    args = parser.parse_args()

    if args.memory_mib <= 0 or args.seconds <= 0:
        parser.error("--memory-mib and --seconds must be positive")
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if not gpus:
        parser.error("--gpus must contain at least one GPU index")
    dtype_bytes = 2
    n = args.matrix_size or _matrix_size(args.memory_mib, dtype_bytes)
    print(
        f"gpus={gpus} seconds={args.seconds} target_memory_mib={args.memory_mib} "
        f"matrix_size={n} dtype={args.dtype}",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    processes = [
        ctx.Process(target=_worker, args=(gpu, n, args.seconds, args.dtype))
        for gpu in gpus
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    if any(process.exitcode for process in processes):
        raise SystemExit("one or more GPU workers failed; inspect for OOM or CUDA errors")


if __name__ == "__main__":
    mp.freeze_support()
    main()
