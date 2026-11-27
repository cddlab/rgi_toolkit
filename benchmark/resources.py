"""Wall time and driver-reported GPU memory of a predictor process tree."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path

QUERY = [
    "nvidia-smi",
    "--query-compute-apps=pid,used_memory",
    "--format=csv,noheader,nounits",
]


def process_tree(root, proc=Path("/proc")):
    """Return root and all of its descendants from /proc."""
    children = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        fields = stat.rsplit(")", 1)[-1].split()
        if len(fields) > 1:
            children.setdefault(int(fields[1]), []).append(int(entry.name))
    tree, pending = {root}, [root]
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in tree:
                tree.add(child)
                pending.append(child)
    return tree


def parse_compute_apps(text):
    """Parse nvidia-smi rows into {pid: MiB}; unavailable values are skipped."""
    usage = {}
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            pid, memory = int(parts[0]), float(parts[1])
        except ValueError:
            continue
        usage[pid] = usage.get(pid, 0.0) + memory
    return usage


def gpu_inventory():
    if shutil.which("nvidia-smi") is None:
        return None
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        return None
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


class GpuMonitor:
    """Poll per-process GPU memory for one process tree in a background thread."""

    def __init__(self, pid, interval=0.5):
        self.pid = pid
        self.interval = interval
        self.peak = None
        self.polls = 0
        self.matched = 0
        self.error = None if shutil.which("nvidia-smi") else "nvidia-smi not found"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def poll(self):
        result = subprocess.run(QUERY, capture_output=True, text=True, timeout=30)
        if result.returncode:
            self.error = result.stderr.strip() or f"nvidia-smi exit {result.returncode}"
            return
        usage = parse_compute_apps(result.stdout)
        tree = process_tree(self.pid)
        values = [memory for pid, memory in usage.items() if pid in tree]
        self.polls += 1
        if values:
            self.matched += 1
            total = sum(values)
            self.peak = total if self.peak is None else max(self.peak, total)

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.poll()
            except (OSError, subprocess.SubprocessError) as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.error is None:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        return False

    def result(self):
        return {
            "peak_gpu_memory_mib": self.peak,
            "gpu_memory_polls": self.polls,
            "gpu_memory_polls_with_process": self.matched,
            "gpu_memory_interval_s": self.interval,
            "gpu_memory_source": "nvidia-smi --query-compute-apps used_memory",
            "gpu_memory_error": self.error,
            "gpus": gpu_inventory(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
