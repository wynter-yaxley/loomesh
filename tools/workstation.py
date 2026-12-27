"""Collect private, serial synthetic pipeline timings on a development workstation."""

import argparse
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import psutil

from loomesh.core.io_ply import exclusive
from loomesh.workflows.manifest import digest

from .ablation import PROTOCOL, ROOT, revision
from .bench_history import fingerprint, record
from .workload import FLAGS, measure_pair

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENCV_FOR_THREADS_NUM")
HISTORY = ROOT / "reports/benchmarks"


def _viewer() -> dict:
    code = "console.log([process.version,require('playwright-core/package.json').version,require('three').REVISION].join('/'))"
    return {
        "node_playwright_three": subprocess.check_output(["node", "-e", code], text=True).strip(),
        "renderer": "SwiftShader",
    }


def environment(warmup: dict) -> dict:
    scripts = [
        "synthetic.py",
        "profile_run.py",
        "workload.py",
        "bench_history.py",
        "workstation.py",
        "webgl.cjs",
    ]
    return {
        "protocol": PROTOCOL["protocol"],
        "spec": fingerprint(PROTOCOL),
        "tools": {name: digest(Path(__file__).with_name(name)) for name in scripts},
        "machine": fingerprint(platform.node()),
        "cpu": platform.processor(),
        "arch": platform.machine(),
        "system": platform.system(),
        "os": platform.version(),
        "cores": psutil.cpu_count(),
        "memory_bytes": psutil.virtual_memory().total,
        "python": sys.version,
        "versions": {
            name: version(name)
            for name in ("numpy", "scipy", "opencv-python", "pillow", "matplotlib", "rawpy", "psutil")
        },
        "threads": {name: os.environ[name] for name in THREADS},
        "viewer": _viewer() if "webgl" in warmup else None,
        "flags": FLAGS,
        "points": warmup["points"],
        "inputs": warmup["inputs"],
        "grid_pixels": warmup["grid_pixels"],
        "browser": warmup.get("webgl", {}).get("browser"),
    }


def collect(size: str, samples: int, *, browser: bool) -> int:
    if samples < 1:
        raise ValueError("samples must be positive")
    if any(k.startswith("COV_CORE_") or k.startswith("COVERAGE_") for k in os.environ):
        raise ValueError("disable coverage before collecting history")
    os.environ.update(dict.fromkeys(THREADS, "1"))
    sha = revision()
    repeats = PROTOCOL["workloads"][size]
    HISTORY.mkdir(parents=True, exist_ok=True)

    def measure():
        pair = measure_pair(HISTORY, repeats, browser=browser)
        if revision() != sha:
            raise ValueError("source changed during benchmark")
        print(
            f"cold {pair['cold']['wall_s']:.3f} s, cached {pair['cached']['wall_s']:.3f} s", flush=True
        )
        return pair

    with exclusive(HISTORY / "writer.lock"):
        print(f"{size} {sha} warmup", flush=True)
        context = environment(measure())
        folder = HISTORY / (size + "-" + fingerprint(context))
        folder.mkdir(exist_ok=True)
        print(folder.relative_to(ROOT), flush=True)
        for _ in range(samples):
            row = record(folder, context, sha, measure)
            decision = row["decision"]
            print(row["index"], decision["status"], decision["alerts"], flush=True)
            if decision["status"] == "alert":
                return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=PROTOCOL["workloads"], default="small")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--browser", action="store_true")
    args = parser.parse_args()
    sys.exit(collect(args.size, args.samples, browser=args.browser))
