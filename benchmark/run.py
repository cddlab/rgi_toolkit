"""Execute prepared jobs sequentially, or select one array task."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import stat
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from filelock import FileLock

from arms import uses_rgi
from common import (
    ROOT,
    add_size_options,
    ligand_atoms,
    raw_samples,
    read_json,
    sha256,
    size_limits,
    validate_prediction,
    verify_inputs,
    within,
    write_json,
)
from resources import GpuMonitor
from variants import JAX_MODELS, MODELS, NO_CONFIDENCE, model_id

TERMS = {
    "distance": ("distances",),
    "angle": ("group_angle",),
    "rmsd": ("rmsd",),
    "custom": ("custom",),
    "conformer": ("bonds", "angles", "cistrans"),
}
# Node-local compilation caches used with --scratch or --cache-dir. Model
# weights stay in their configured locations.
CACHE_VARIABLES = {
    "JAX_COMPILATION_CACHE_DIR": "jax",
    "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
    "TRITON_CACHE_DIR": "triton",
    "TORCH_EXTENSIONS_DIR": "torch_extensions",
    "CUDA_CACHE_PATH": "cuda",
}
RECORDED_ENVIRONMENT = (
    "PYTHONPATH",
    "OPENDDE_ROOT_DIR",
    "MOL_ROOT_DIR",
    "RF3_CKPT_PATH",
    "BIOEMU2_EMBEDS_CACHE",
    "HF_HOME",
    "HF_HUB_CACHE",
    "OPENFOLD_CACHE",
    "LAYERNORM_TYPE",
    "CUDA_VISIBLE_DEVICES",
    "SLURM_JOB_ID",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "SLURM_JOB_PARTITION",
)
# Files copied from the working directory back to the run directory.
RETURNED = (
    "run.log",
    "software.json",
    "runtime.json",
    "ligand_atoms.json",
    "guidance.json",
)
OUTPUTS = re.compile(
    r"^(raw|complete\.json|prediction\.cif|(prediction|confidence)_\d+\..+"
    r"|run\.log|software\.json|runtime\.json|ligand_atoms\.json|guidance\.json"
    r"|resources\.json)$"
)


def expand(value):
    if isinstance(value, str):
        expanded = os.path.expandvars(os.path.expanduser(value))
        if re.search(r"\$\{?\w+", expanded):
            raise ValueError(f"Set the environment variable in {value}")
        return expanded
    if isinstance(value, list):
        return [expand(item) for item in value]
    if isinstance(value, dict):
        return {key: expand(item) for key, item in value.items()}
    raise ValueError("Runtime settings must contain strings, lists, or mappings")


def runtime_for(config, model, config_dir):
    model = model_id(model)
    name = MODELS[model]["checkout"]
    if name not in config and model not in config:
        raise ValueError(f"No runtime entry for {model} ({name})")
    runtime = expand({**config.get(name, {}), **config.get(model, {})})
    for field in ("python", "script", "model_dir"):
        if field not in runtime:
            continue
        path = Path(runtime[field])
        if not path.is_absolute():
            path = config_dir / path
        exists = path.is_dir() if field == "model_dir" else path.is_file()
        if not exists:
            raise ValueError(f"Missing {model} {field}: {runtime[field]}")
        runtime[field] = str(path.absolute())
    if name == "protenix_restr":
        env = runtime.setdefault("env", {})
        env.setdefault("PROTENIX_ROOT_DIR", str(Path(runtime["script"]).parent.parent))
        env.setdefault("LAYERNORM_TYPE", "torch")
        env.setdefault("USE_DEEPSPEED_EVO_ATTENTION", "false")
    if model in JAX_MODELS:
        runtime.setdefault("env", {}).setdefault(
            "XLA_PYTHON_CLIENT_PREALLOCATE", "false"
        )
    return runtime


def check_restraints(log, job):
    if not uses_rgi(job["arm"]):
        return
    inventories = [line for line in log.splitlines() if "built spec:" in line]
    # Demonstrations restrain one named term per job and carry their own list.
    for term in job.get("terms") or TERMS[job["benchmark"]]:
        counts = [
            int(n) for line in inventories for n in re.findall(rf"\b{term}=(\d+)", line)
        ]
        if not counts or not all(counts):
            raise ValueError(f"No active {term} in setup log")


def probe(command, environment):
    result = subprocess.run(
        command, check=True, capture_output=True, text=True, env=environment
    )
    return json.loads(result.stdout)


def launch(command, log_path, environment):
    """Run one predictor process, recording wall time and peak GPU memory."""
    started = time.monotonic()
    with Path(log_path).open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=environment
        )
        with GpuMonitor(process.pid) as monitor:
            code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)
    return {"wall_seconds": time.monotonic() - started, **monitor.result()}


def verify_receipt(folder, job, receipt):
    if "samples" not in receipt:
        validate_prediction(folder / "prediction.cif", job)
        return
    if len(receipt["samples"]) != job.get("samples", 1):
        raise ValueError("Receipt sample count differs from the prepared job")
    for item in receipt["samples"]:
        path = folder / item["prediction"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise ValueError(f"Prediction changed after completion: {path.name}")
        validate_prediction(path, job)


def collect(job, model, work, folder):
    """Validate every expected sample, then copy it and its confidence file."""
    samples = raw_samples(model, work / "raw", job.get("samples", 1))
    for index, path, confidence in samples:
        validate_prediction(path, job)
        if model not in NO_CONFIDENCE and not confidence.is_file():
            raise ValueError(f"Missing confidence for sample {index}: {confidence}")
    records = []
    for index, path, confidence in samples:
        record = {"index": index, "raw": path.relative_to(work).as_posix()}
        pairs = [("prediction", path, f"prediction_{index}.cif")]
        if confidence is not None:
            pairs.append(
                ("confidence", confidence, f"confidence_{index}{confidence.suffix}")
            )
        else:
            record["confidence"] = None
        for key, source, name in pairs:
            target = folder / name
            temporary = target.with_name(target.name + ".tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
            record[key] = name
            record[f"{key}_sha256" if key == "confidence" else "sha256"] = sha256(
                target
            )
        records.append(record)
    return records


def private_directory(path):
    """Create or accept a directory owned by this user, never through a link."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"Refusing a symbolic link as a private directory: {path}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError(f"Directory is not owned by the current user: {path}")
    if info.st_mode & 0o077:
        path.chmod(0o700)
    return path


def stage(root, files, job_id, scratch):
    """Recreate the job's relative input layout below node-local scratch."""
    digest = hashlib.sha256(str(root).encode()).hexdigest()[:12]
    private_directory(scratch)
    base = private_directory(Path(scratch) / f"{root.name}-{digest}")
    data = base / "data"
    if not data.is_symlink():
        try:
            data.symlink_to(root / "data", target_is_directory=True)
        except FileExistsError:
            pass
    if data.resolve() != (root / "data").resolve():
        raise ValueError(f"Scratch data link does not point to this run: {data}")
    work = base / "jobs" / job_id
    if work.exists():
        shutil.rmtree(work)
    prefix = f"jobs/{job_id}/"
    for relative in files:
        if not relative.startswith(prefix):
            continue
        source, target = root / relative, base / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            target.symlink_to(os.readlink(source))
        else:
            shutil.copy2(source, target)
    work.mkdir(parents=True, exist_ok=True)
    return work


def return_files(work, folder):
    for name in RETURNED:
        if (work / name).is_file():
            shutil.copyfile(work / name, folder / name)


def cache_environment(args):
    scratch = getattr(args, "scratch", None)
    root = getattr(args, "cache_dir", None) or (
        Path(scratch) / "cache" if scratch else None
    )
    if root is None:
        return {}
    private_directory(root)
    return {
        variable: str(private_directory(Path(root) / name))
        for variable, name in CACHE_VARIABLES.items()
    }


ENGINE_KEYS = ("rgi_toolkit_source", "rgi_toolkit_commit", "rgi_toolkit_dirty")


def check_engine(root, model, software, record_first=True):
    """Require every model of a run to import the same RGI engine source."""
    engine = {key: software.get(key) for key in ENGINE_KEYS}
    if engine["rgi_toolkit_source"] is None:
        raise ValueError(f"{model} does not import rgi_toolkit")
    record = root / "engine.json"
    with FileLock(str(record.with_suffix(".lock"))):
        if record.exists():
            expected = read_json(record)
            if {key: expected.get(key) for key in ENGINE_KEYS} != engine:
                raise ValueError(
                    f"{model} imports rgi_toolkit from {engine['rgi_toolkit_source']}"
                    f" (commit {engine['rgi_toolkit_commit']}, dirty "
                    f"{engine['rgi_toolkit_dirty']}); this run uses "
                    f"{expected['rgi_toolkit_source']} (commit "
                    f"{expected['rgi_toolkit_commit']}, dirty "
                    f"{expected['rgi_toolkit_dirty']}) from {expected['model']}"
                )
        elif record_first:
            write_json(record, {**engine, "model": model})
    return engine


def model_prefix(runtime):
    return [
        "uv",
        "run",
        "--no-project",
        "--python",
        runtime["python"],
        "python",
        str(ROOT / "models.py"),
    ]


def check_engines(root, models, config, config_dir):
    """Probe each model once; all must import one engine, matching engine.json."""
    engines = {}
    for model in models:
        runtime = runtime_for(config, model, config_dir)
        software = probe(
            model_prefix(runtime) + ["--probe"],
            {**os.environ, **runtime.get("env", {})},
        )
        engines[model] = check_engine(root, model, software, record_first=False)
        print(
            f"{model}: {engines[model]['rgi_toolkit_source']} "
            f"commit={engines[model]['rgi_toolkit_commit']} "
            f"dirty={engines[model]['rgi_toolkit_dirty']}",
            flush=True,
        )
    if len({json.dumps(engine, sort_keys=True) for engine in engines.values()}) > 1:
        raise ValueError("Models import different rgi_toolkit sources or revisions")
    return engines


def job_models(root, manifest):
    names = manifest.get("job_models") or [
        read_json(root / path)["model"] for path in manifest["jobs"]
    ]
    return [model_id(name) for name in names]


def job_sizes(root, manifest):
    sizes = manifest.get("job_sizes")
    if sizes is None:
        sizes = []
        for path in manifest["jobs"]:
            job = read_json(root / path)
            sizes.append([len(job["sequence"]), ligand_atoms(job.get("smiles"))])
    return sizes


def selected_jobs(root, manifest, models=None, task=None, limits=None):
    """Jobs in manifest order after model and size filtering, then one task."""
    jobs = manifest["jobs"]
    keep = [True] * len(jobs)
    if models:
        wanted = {model_id(model) for model in models}
        keep = [
            k and model in wanted
            for k, model in zip(keep, job_models(root, manifest), strict=True)
        ]
    if limits:
        keep = [
            k and within(*size, limits)
            for k, size in zip(keep, job_sizes(root, manifest), strict=True)
        ]
    jobs = [job for job, k in zip(jobs, keep, strict=True) if k]
    if task is not None:
        if task < 0 or task >= len(jobs):
            raise ValueError("Task index is outside the selected job list")
        jobs = jobs[task : task + 1]
    return jobs


def compress(values):
    """Slurm array ranges for sorted integers, such as 0-3,7,9-10."""
    ranges = []
    for value in values:
        if ranges and value == ranges[-1][1] + 1:
            ranges[-1][1] = value
        else:
            ranges.append([value, value])
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges)


def array_chunks(indices, size):
    """(task offset, local array specification) for each chunk of task indices."""
    chunks = {}
    for index in indices:
        chunks.setdefault(index // size, []).append(index % size)
    return [(chunk * size, compress(chunks[chunk])) for chunk in sorted(chunks)]


def run(args):
    root = args.run.resolve()
    manifest = read_json(root / "manifest.json")
    if getattr(args, "list_models", False):
        print("\n".join(dict.fromkeys(job_models(root, manifest))))
        return
    jobs = selected_jobs(root, manifest, args.model, args.task, size_limits(args))
    indices = list(range(len(jobs)))
    if getattr(args, "incomplete", False):
        indices = [
            i
            for i in indices
            if not (root / jobs[i]).with_name("complete.json").exists()
        ]
    if getattr(args, "count", False):
        print(len(indices))
        return
    if getattr(args, "array_chunks", None):
        for offset, spec in array_chunks(indices, args.array_chunks):
            print(f"{offset}\t{spec}")
        return
    if not jobs:
        raise ValueError("No jobs selected")
    config = yaml.safe_load(args.runtime.read_text())
    if getattr(args, "check_engines", False):
        lookup = dict(zip(manifest["jobs"], job_models(root, manifest), strict=True))
        models = dict.fromkeys(lookup[path] for path in jobs)
        check_engines(root, models, config, args.runtime.resolve().parent)
        return
    verify_inputs(root, jobs if args.task is not None else None)
    scratch = getattr(args, "scratch", None)
    caches = cache_environment(args)
    probes = {}
    for relative in jobs:
        path = root / relative
        job = read_json(path)
        model = model_id(job["model"])
        runtime = runtime_for(config, model, args.runtime.resolve().parent)
        prefix = model_prefix(runtime)
        print(f"{job['id']}: {shlex.join(prefix + [str(path)])}", flush=True)
        if args.dry_run:
            continue
        environment = {**os.environ, **runtime.get("env", {}), **caches}
        if model not in probes:
            probes[model] = probe(prefix + ["--probe"], environment)
            check_engine(root, model, probes[model])
        software = probes[model]
        folder = path.parent
        receipt = folder / "complete.json"
        identity = {
            "runtime": runtime,
            "software": software,
            "msa_subsample_recycles": 1,
        }
        record = root / f"software-{job['model']}.json"
        with FileLock(str(record.with_suffix(".lock"))):
            if record.exists() and read_json(record) != identity:
                raise ValueError("Runtime or software changed; prepare a new run")
            write_json(record, identity)
        retry = args.retry or (
            getattr(args, "retry_incomplete", False) and not receipt.exists()
        )
        if receipt.exists() and not retry:
            old = read_json(receipt)
            if old["identity"] != identity:
                raise ValueError("Runtime or software changed; prepare a new run")
            verify_receipt(folder, job, old)
            print("  verified; skipped")
            continue
        stale = [p for p in folder.iterdir() if OUTPUTS.match(p.name)]
        if stale and not retry:
            raise ValueError("Incomplete output exists; use --retry for this task")
        for item in stale:
            shutil.rmtree(item) if item.is_dir() else item.unlink()
        work = stage(root, manifest["files"], job["id"], scratch) if scratch else folder
        write_json(work / "runtime.json", runtime)
        try:
            usage = launch(
                prefix
                + [str(work / "job.json"), "--runtime", str(work / "runtime.json")],
                work / "run.log",
                environment,
            )
            if read_json(work / "software.json") != software:
                raise ValueError("Predictor software changed during execution")
            check_restraints((work / "run.log").read_text(), job)
            samples = collect(job, model, work, folder)
        finally:
            if scratch:
                return_files(work, folder)
                if not getattr(args, "keep_scratch", False):
                    shutil.rmtree(work, ignore_errors=True)
        write_json(folder / "resources.json", usage)
        write_json(
            receipt,
            {
                "identity": identity,
                "seconds": usage["wall_seconds"],
                "peak_gpu_memory_mib": usage["peak_gpu_memory_mib"],
                "samples": samples,
                "scratch": bool(scratch),
                "host": socket.gethostname(),
                "finished": datetime.now(timezone.utc).isoformat(),
                "environment": {
                    key: os.environ[key]
                    for key in RECORDED_ENVIRONMENT
                    if key in os.environ
                },
            },
        )
        print(f"  validated {len(samples)} samples; complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime.yaml")
    parser.add_argument(
        "--model", nargs="+", help="Model variants to select (legacy names accepted)"
    )
    parser.add_argument(
        "--task", type=int, help="Zero-based index after model and size filtering"
    )
    add_size_options(parser)
    parser.add_argument(
        "--count", action="store_true", help="Print the number of selected jobs"
    )
    parser.add_argument(
        "--list-models", action="store_true", help="Print the run's model variants"
    )
    parser.add_argument(
        "--incomplete",
        action="store_true",
        help="With --count or --array-chunks, select only jobs without a receipt",
    )
    parser.add_argument(
        "--array-chunks",
        type=int,
        metavar="SIZE",
        help="Print task offsets and Slurm array ranges in chunks of SIZE",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--check-engines",
        action="store_true",
        help="Probe each selected model and require one shared rgi_toolkit source",
    )
    parser.add_argument(
        "--retry", action="store_true", help="Replace selected job outputs"
    )
    parser.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="Replace outputs only of selected jobs without a receipt",
    )
    parser.add_argument(
        "--scratch",
        type=Path,
        help="Run in this node-local directory and copy back validated outputs",
    )
    parser.add_argument(
        "--cache-dir", type=Path, help="Node-local compilation cache directory"
    )
    parser.add_argument(
        "--keep-scratch", action="store_true", help="Keep scratch job directories"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
