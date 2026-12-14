"""Write an environment report (hardware + library versions) to JSON.

Usage: python scripts/env_report.py [--out reports/env_report_local.json]
Works on CPU-only machines and on Kaggle/Colab GPU machines.
"""
import argparse
import importlib.metadata as md
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PACKAGES = ["torch", "transformers", "datasets", "peft", "accelerate",
            "trl", "bitsandbytes", "scikit-learn", "wandb", "pytest"]


def pkg_versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None  # not installed
    return out


def gpu_info() -> dict:
    import torch

    info = {"cuda_available": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda}
    if not info["cuda_available"]:
        return info
    info["devices"] = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        info["devices"].append({
            "name": p.name,
            "total_memory_gb": round(p.total_memory / 1e9, 2),
            "compute_capability": f"{p.major}.{p.minor}",
        })
    info["bf16_supported"] = torch.cuda.is_bf16_supported()
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/env_report_local.json")
    args = ap.parse_args()

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "processor": platform.processor(),
        "disk_free_gb": round(shutil.disk_usage(".").free / 1e9, 1),
        "packages": pkg_versions(),
        "gpu": gpu_info(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
