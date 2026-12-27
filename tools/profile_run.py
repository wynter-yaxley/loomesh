"""Observe isolated processes without modifying the installed package."""

import json
import os
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import psutil


def used_bytes(folder):
    """Count hard-linked files once, including temporary snapshots."""
    seen = set()
    size = 0
    for directory, _, names in os.walk(folder):
        for name in names:
            try:
                st = (Path(directory) / name).stat()
            except FileNotFoundError:
                continue
            key = st.st_dev, st.st_ino
            if key not in seen:
                size += st.st_size
                seen.add(key)
    return size


def _stage_name(cmd):
    for arg in cmd:
        if arg.startswith("loomesh.applications.stages."):
            return arg.rsplit(".", 1)[-1]
        if arg.endswith(".py") and Path(arg).parent.name == "stages":
            return Path(arg).stem
    return None


def _sample(proc):
    rss = 0
    stage = "driver"
    try:
        children = proc.children(recursive=True)
    except psutil.NoSuchProcess:
        return stage, 0
    for child in [proc, *children]:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            rss += child.memory_info().rss
            stage = _stage_name(child.cmdline()) or stage
    return stage, rss


def profile(command, folder, log):
    """Record peak tree RSS and disk via periodic samples, separately for each process stage."""
    start = time.monotonic()
    peaks = {}
    with (
        log.open("wb") as stream,
        subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT) as child,
    ):
        proc = psutil.Process(child.pid)
        while child.poll() is None:
            name, rss = _sample(proc)
            stage = peaks.setdefault(name, {"rss_bytes": 0, "disk_bytes": 0})
            stage["rss_bytes"] = max(stage["rss_bytes"], rss)
            stage["disk_bytes"] = max(stage["disk_bytes"], used_bytes(folder))
            time.sleep(0.1)
    result = {
        "wall_s": time.monotonic() - start,
        "sample_s": 0.1,
        "peaks": peaks,
        "peak_tree_bytes": max((p["rss_bytes"] for p in peaks.values()), default=0),
        "peak_disk_bytes": max([used_bytes(folder), *(p["disk_bytes"] for p in peaks.values())]),
        "return_code": child.returncode,
    }
    log.with_suffix(".json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode, command)
    return result


if __name__ == "__main__":
    import sys

    profile(sys.argv[3:], Path(sys.argv[1]), Path(sys.argv[2]))
