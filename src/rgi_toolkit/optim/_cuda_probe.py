"""Out-of-process check that this driver can build the fused CUDA solver graph.

A driver that rejects a graph construct may crash during instantiation instead of
returning an error, which no in-process fallback can catch. The first eligible solve
therefore builds a small representative graph in a child process and caches the
verdict per driver, PyTorch, CUDA and device combination.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

PROBE_VERSION = 1
SKIP = "RGI_SKIP_CUDA_GRAPH_PROBE"
_VERDICTS = {}


def _key():
    import torch
    from cuda.bindings import driver as cu

    error, driver = cu.cuDriverGetVersion()
    major, minor = torch.cuda.get_device_capability()
    return (
        f"probe{PROBE_VERSION}-driver{int(driver) if not int(error) else 'unknown'}-"
        f"torch{torch.__version__}-cuda{torch.version.cuda}-sm{major}{minor}"
    )


def _cache_path():
    root = os.environ.get("RGI_TOOLKIT_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
        "rgi_toolkit",
    )
    return Path(root) / "cuda_graph_probe.json"


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _write(path, key, verdict):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        cache = _read(path)
        cache[key] = verdict
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, delete=False, suffix=".tmp"
        ) as handle:
            json.dump(cache, handle, indent=1, sort_keys=True)
        os.replace(handle.name, path)
    except OSError as exc:
        logger.debug("CUDA graph probe cache not written: %s", exc)


def supported():
    """Return whether the fused CUDA solver graph is safe on this device."""
    if os.environ.get(SKIP):
        return True
    key = _key()
    if key in _VERDICTS:
        return _VERDICTS[key]
    path = _cache_path()
    cached = _read(path).get(key)
    if cached is not None:
        _VERDICTS[key] = bool(cached)
        return _VERDICTS[key]
    environment = {
        **os.environ,
        SKIP: "1",
        "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
    }
    try:
        result = subprocess.run(
            [sys.executable, "-m", "rgi_toolkit.optim._cuda_probe"],
            env=environment,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        verdict = result.returncode == 0 and "RGI_CUDA_GRAPH_PROBE_OK" in result.stdout
        detail = f"exit code {result.returncode}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        verdict, detail = False, str(exc)
    if not verdict:
        logger.warning(
            "The fused CUDA solver graph failed its probe (%s, %s); "
            "using the existing optimizer",
            key,
            detail,
        )
    _VERDICTS[key] = verdict
    _write(path, key, verdict)
    return verdict


def main():
    """Solve a small distance restraint through the fused graph and check the result."""
    from dataclasses import dataclass

    import numpy as np
    import torch

    from rgi_toolkit import CombinedRestraints
    from rgi_toolkit.atom_context import AtomRecord

    @dataclass
    class Adapter:
        atoms: list

        def iter_atoms(self):
            return iter(self.atoms)

        def iter_ligand_confs(self):
            return iter([])

        def num_atoms(self):
            return len(self.atoms)

        def get_elements(self):
            return None

    atoms = [AtomRecord("A", i + 1, i) for i in range(40)]
    rng = np.random.default_rng(0)
    coords = torch.tensor(
        np.cumsum(rng.normal(size=(1, len(atoms), 3)), axis=1),
        dtype=torch.float32,
        device="cuda",
    )
    restraints = CombinedRestraints()
    restraints.setup(
        Adapter(atoms),
        nbatch=1,
        config={
            "gpu": True,
            "method": "CG",
            "max_iter": 50,
            "distance_restraints_config": [
                {
                    "atom_selection1": "chain A and resid 1 to 15",
                    "atom_selection2": "chain A and resid 25 to 40",
                    "harmonic": {"target_distance": 12.0},
                }
            ],
        },
    )
    with torch.inference_mode():
        for step, sigma in enumerate((10.0, 1.0)):
            restraints.minimize(coords, step, sigma)
    torch.cuda.synchronize()
    if not bool(torch.isfinite(coords).all()):
        raise SystemExit("non-finite coordinates")
    print("RGI_CUDA_GRAPH_PROBE_OK", flush=True)


if __name__ == "__main__":
    main()
