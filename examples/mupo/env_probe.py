#!/usr/bin/env python3
"""Print the GPU runtime and imports required by the verl-MUPO jobs."""

from __future__ import annotations

import importlib
import json
import platform
import sys


MODULES = (
    "accelerate",
    "codetiming",
    "dill",
    "torch",
    "ray",
    "transformers",
    "vllm",
    "hydra",
    "omegaconf",
    "tensordict",
    "torchdata",
    "datasets",
    "wandb",
)


def main() -> int:
    report: dict[str, object] = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "modules": {},
    }
    failed = False
    modules = report["modules"]
    assert isinstance(modules, dict)
    for name in MODULES:
        try:
            module = importlib.import_module(name)
            modules[name] = {"ok": True, "version": getattr(module, "__version__", "unknown")}
        except Exception as exc:  # The exception text is the useful probe output.
            failed = True
            modules[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        import torch

        report["cuda_available"] = torch.cuda.is_available()
        report["cuda_version"] = torch.version.cuda
        report["gpu_count"] = torch.cuda.device_count()
        report["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        failed = True
        report["cuda_error"] = f"{type(exc).__name__}: {exc}"

    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
