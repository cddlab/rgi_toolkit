"""Evaluate matched arms; retain valid metrics and fail visibly on missing data."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

from clashes import (
    INTER_FIELDS,
    INTRA_FIELDS,
    PB_FIELDS,
    VALID_CONFIG,
    intermolecular,
    intramolecular,
    posebusters_checks,
)
from common import (
    ROOT,
    read_json,
    sha256,
    validate_prediction,
    verify_inputs,
    write_csv,
    write_json,
)
from confidence import legacy_confidence, plddt, ptm
from metrics import EZ_METHOD, conformer_metrics, predicted_ligand, state_metrics
from pose import POSE_SETTINGS, ligand_pose_metrics
from quality import MOLPROBITY_FIELDS, molprobity, settings, tm_scores
from variants import NO_CONFIDENCE, model_id

SKIPPABLE = ("usalign", "molprobity", "clashes", "confidence", "posebusters")
PASS_FIELDS = (
    "chiral_match",
    "ez_match",
    "clash_ok",
    "iclash_ok",
    "ligand_rmsd_lt2",
    *PB_FIELDS,
    "pb_valid_rmsd_lt2",
)
# Measured once per job (all samples of one predictor process).
JOB_FIELDS = ("seconds", "seconds_per_sample", "peak_gpu_memory_mib")
CONFORMER_FIELDS = (
    "ideal_bond_rms_A",
    "ideal_angle_rms_deg",
    "crystal_bond_rms_A",
    "crystal_angle_rms_deg",
    "ligand_rmsd_A",
    "ligand_fit_rmsd_A",
    "protein_fit_rmsd_A",
    "paired_ca_atoms",
    "pocket_ca_atoms",
    "chiral_match",
    "ez_match",
    "chiral_sites",
    "ez_sites",
    *INTER_FIELDS,
    *INTRA_FIELDS,
    "ligand_rmsd_lt2",
    *PB_FIELDS,
    "pb_valid_rmsd_lt2",
)
STATE_FIELDS = (
    "distance_A",
    "angle_deg",
    "distance_in_A",
    "distance_out_A",
    "difference_A",
    "rmsd_open_A",
    "rmsd_closed_A",
    "absolute_error",
    "absolute_error_1",
    "absolute_error_2",
    "tmscore_1",
    "tmscore_2",
    *MOLPROBITY_FIELDS,
)
ENTRY_KEYS = (
    "id",
    "benchmark",
    "model",
    "system",
    "arm",
    "seed",
    "target",
    "msa_depth",
    "msa_seed",
    "msa_rows",
)


def both(first, second):
    """Logical AND that stays blank unless the result is determined."""
    if first is False or second is False:
        return False
    return True if first is True and second is True else None


def _statistics(summary, metric, values, count):
    summary[f"{metric}_n"] = len(values)
    summary[f"{metric}_missing"] = count - len(values)
    summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
    summary[f"{metric}_median"] = float(np.median(values)) if values else None
    summary[f"{metric}_std"] = (
        float(np.std(values, ddof=1)) if len(values) > 1 else None
    )


def summarize(rows, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["arm"], row["target"])].append(row)
    summaries = []
    for (model, arm, target), members in groups.items():
        count = len(members)
        valid = sum(row["status"] == "ok" for row in members)
        predicted = sum(row.get("prediction_status") == "ok" for row in members)
        jobs = defaultdict(list)
        for row in members:
            jobs[row.get("id")].append(row)
        summary = {
            "model": model,
            "arm": arm,
            "target": target,
            "expected": count,
            "jobs": len(jobs),
            "predicted": predicted,
            "valid": valid,
            "prediction_success_rate": predicted / count,
            "evaluation_success_rate": valid / count,
        }
        for metric in metrics:
            if metric in JOB_FIELDS:
                values = [
                    job[0][metric]
                    for job in jobs.values()
                    if job[0].get(metric) is not None
                ]
                _statistics(summary, metric, values, len(jobs))
                continue
            values = [row[metric] for row in members if row.get(metric) is not None]
            _statistics(summary, metric, values, count)
            if metric in PASS_FIELDS:
                summary[f"{metric}_passed"] = sum(bool(v) for v in values)
                summary[f"{metric}_pass_rate"] = (
                    float(np.mean(values)) if values else None
                )
                per_job = (
                    [r[metric] for r in job if r.get(metric) is not None]
                    for job in jobs.values()
                )
                anys = [any(observed) for observed in per_job if observed]
                summary[f"{metric}_entry_any_n"] = len(anys)
                summary[f"{metric}_entry_any_rate"] = (
                    float(np.mean(anys)) if anys else None
                )
        summaries.append(summary)
    return summaries


def entries(rows, metrics):
    """One row per prepared job, aggregating its diffusion samples."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"]].append(row)
    output = []
    for members in groups.values():
        entry = {key: members[0].get(key) for key in ENTRY_KEYS}
        entry.update(
            samples=len(members),
            predicted=sum(r.get("prediction_status") == "ok" for r in members),
            valid=sum(r["status"] == "ok" for r in members),
        )
        for metric in metrics:
            values = [r[metric] for r in members if r.get(metric) is not None]
            if metric in JOB_FIELDS:
                entry[metric] = values[0] if values else None
                continue
            entry[f"{metric}_n"] = len(values)
            if metric in PASS_FIELDS:
                entry[f"{metric}_rate"] = float(np.mean(values)) if values else None
                entry[f"{metric}_any"] = any(values) if values else None
            else:
                entry[f"{metric}_mean"] = float(np.mean(values)) if values else None
        output.append(entry)
    return output


def crystal_ligand(folder, job):
    from rdkit import Chem

    path = folder / "../../data" / f"{job['system']}.sdf"
    mol = next((m for m in Chem.SDMolSupplier(str(path)) if m is not None), None)
    if mol is None:
        raise ValueError("Cannot read crystal ligand SDF")
    return mol


def receipt_samples(folder, job, receipt):
    """[(index, prediction, confidence)] listed by the run receipt."""
    if "samples" not in receipt:
        return [(0, folder / "prediction.cif", "legacy")]
    expected = job.get("samples", 1)
    indices = [item["index"] for item in receipt["samples"]]
    if indices != list(range(expected)):
        raise ValueError(f"Receipt lists samples {indices}; expected {expected}")
    return [
        (
            item["index"],
            folder / item["prediction"],
            None if item.get("confidence") is None else folder / item["confidence"],
        )
        for item in receipt["samples"]
    ]


def check_receipt(item, path, confidence):
    """Reject sample files modified after the run receipt was written."""
    if item is None:
        return
    if sha256(path) != item["sha256"]:
        raise ValueError(f"Prediction changed after execution: {path.name}")
    if confidence is not None and sha256(confidence) != item["confidence_sha256"]:
        raise ValueError(f"Confidence changed after execution: {confidence.name}")


def evaluate_job(relative, *, root, protocol, config, skip, metrics):
    root = Path(root)
    conformer = protocol["kind"] == "conformer"
    folder = (root / relative).parent
    job = read_json(folder / "job.json")
    model = model_id(job["model"])
    expected = job.get("samples", 1)
    base = {key: job[key] for key in ("id", "benchmark", "system", "arm", "seed")}
    base["model"] = model
    base.update({key: job.get(key) for key in ("msa_depth", "msa_seed", "msa_rows")})
    base["target"] = json.dumps(job["target"])
    rows = [{**base, "sample": i, **dict.fromkeys(metrics)} for i in range(expected)]
    try:
        receipt = read_json(folder / "complete.json")
        samples = receipt_samples(folder, job, receipt)
    except (OSError, ValueError, KeyError) as exc:
        for row in rows:
            row.update(prediction_status="error", status="error", error=str(exc))
        return rows
    for row in rows:
        row.update(
            seconds=receipt.get("seconds"),
            seconds_per_sample=None
            if receipt.get("seconds") is None
            else receipt["seconds"] / expected,
            peak_gpu_memory_mib=receipt.get("peak_gpu_memory_mib"),
        )
    names = None
    if (folder / "ligand_atoms.json").is_file():
        names = read_json(folder / "ligand_atoms.json")["names"]
    items = receipt.get("samples") or [None]
    for row, item, (index, path, confidence) in zip(rows, items, samples, strict=True):
        try:
            check_receipt(item, path, confidence)
            atoms, xyz = validate_prediction(path, job)
            row.update(prediction_status="ok", status="ok")
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            row.update(prediction_status="error", status="error", error=str(exc))
            continue

        def collect(group, function, skip_group=None, row=row):
            if (skip_group or group) in skip:
                row[f"{group}_status"] = "skipped"
                return
            try:
                values = function()
                if any(v is not None and not np.isfinite(v) for v in values.values()):
                    raise ValueError("Non-finite metric")
                row.update(values)
                row[f"{group}_status"] = "ok"
            except Exception as exc:
                row.update(status="partial")
                row[f"{group}_status"] = "error"
                row[f"{group}_error"] = f"{type(exc).__name__}: {exc}"

        def ligand(atoms=atoms, xyz=xyz):
            return predicted_ligand(atoms, xyz, job, names)

        collect(
            "geometry",
            lambda atoms=atoms, xyz=xyz: (
                conformer_metrics(atoms, xyz, job, folder, names)
                if conformer
                else state_metrics(atoms, xyz, job, protocol, folder)
            ),
        )
        if model in NO_CONFIDENCE:
            for group in ("plddt", "ptm"):
                row[f"{group}_status"] = (
                    "skipped" if "confidence" in skip else "unavailable"
                )
        else:
            collect("plddt", lambda path=path: plddt(path, model), "confidence")
            collect(
                "ptm",
                lambda confidence=confidence: ptm(
                    legacy_confidence(folder, model)
                    if confidence == "legacy"
                    else confidence,
                    model,
                ),
                "confidence",
            )
        if conformer:
            collect(
                "pose",
                lambda path=path: ligand_pose_metrics(ligand(), job, folder, path),
            )
            collect(
                "inter_clash",
                lambda path=path: intermolecular(ligand(), path),
                "clashes",
            )
            collect("intra_clash", lambda: intramolecular(ligand()), "clashes")
            collect(
                "posebusters",
                lambda path=path: posebusters_checks(
                    ligand(), crystal_ligand(folder, job), path
                ),
            )
            rmsd = row.get("ligand_rmsd_A")
            row["ligand_rmsd_lt2"] = None if rmsd is None else bool(rmsd < 2.0)
            row["pb_valid_rmsd_lt2"] = both(row.get("pb_valid"), row["ligand_rmsd_lt2"])
        else:
            logs = folder / "evaluation" / f"sample_{index}"

            def tm(path=path, logs=logs):
                references = [
                    {**ref, "file": root / "data" / ref["file"]}
                    for ref in protocol.get("tm_references", [])
                ]
                values, output = tm_scores(path, references, config)
                logs.mkdir(parents=True, exist_ok=True)
                (logs / "usalign.txt").write_text(output)
                return values

            def mp(path=path, logs=logs, row=row):
                values, output, retry, reset = molprobity(path, config)
                logs.mkdir(parents=True, exist_ok=True)
                (logs / "molprobity.txt").write_text(output)
                row["molprobity_bond_limit_retry"] = retry
                row["molprobity_occupancy_reset"] = reset
                return values

            collect("usalign", tm)
            collect("molprobity", mp)
    return rows


def evaluate(root, *, config_path=None, skip=(), make_report=True, workers=1):
    root = Path(root)
    manifest = verify_inputs(root)
    protocol = yaml.safe_load((root / "protocol.yaml").read_text())
    config = settings(config_path)
    conformer = manifest["benchmark"] == "conformer"
    metrics = [
        *JOB_FIELDS,
        "plddt",
        "ptm",
        *(CONFORMER_FIELDS if conformer else STATE_FIELDS),
    ]
    worker = partial(
        evaluate_job,
        root=str(root),
        protocol=protocol,
        config=config,
        skip=tuple(skip),
        metrics=metrics,
    )
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(worker, manifest["jobs"], chunksize=4))
    else:
        batches = [worker(relative) for relative in manifest["jobs"]]
    rows = [row for batch in batches for row in batch]
    predicted = sum(row.get("prediction_status") == "ok" for row in rows)
    if not predicted:
        for row in rows[:5]:
            print(f"{row['id']}: {row.get('error')}")
        raise ValueError("No evaluable predictions; existing CSVs were preserved")
    good = sum(row["status"] == "ok" for row in rows)
    write_csv(root / "results.csv", rows)
    write_csv(root / "entries.csv", entries(rows, metrics))
    write_csv(root / "summary.csv", summarize(rows, metrics))
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    diff = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    )
    write_json(
        root / "evaluation.json",
        {
            "ez_method": EZ_METHOD,
            "ligand_pose": POSE_SETTINGS,
            "posebusters_valid": {
                "config": VALID_CONFIG.name,
                "sha256": sha256(VALID_CONFIG),
                "excluded": "RMSD module; pb_valid_rmsd_lt2 uses ligand_rmsd_A",
                "blank_rule": "pb_valid is blank when no test fails and any is NA",
            }
            if conformer
            else None,
            "versions": {
                name: version(name)
                for name in ("rgi-toolkit", "rdkit", "numpy", "posebusters")
            },
            "git_commit": git.stdout.strip() if git.returncode == 0 else None,
            "git_dirty": bool(diff.stdout.strip()) if diff.returncode == 0 else None,
            "tools": {key: Path(config[key]).name for key in ("usalign", "molprobity")},
            "timeout": config["timeout"],
            "skipped": sorted(skip),
            "tm_references": protocol.get("tm_references", []),
            "jobs": len(manifest["jobs"]),
            "predicted": predicted,
            "valid": good,
            "expected": len(rows),
        },
    )
    if make_report:
        from report import report

        report(root)
    print(f"Evaluated {good}/{len(rows)} samples completely: {root / 'results.csv'}")
    return 0 if good == len(rows) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--config", type=Path)
    for name in SKIPPABLE:
        parser.add_argument(f"--skip-{name}", action="store_true")
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument(
        "--workers", type=int, default=1, help="Evaluate jobs in parallel processes"
    )
    args = parser.parse_args()
    skip = [key for key in SKIPPABLE if getattr(args, f"skip_{key}")]
    raise SystemExit(
        evaluate(
            args.run,
            config_path=args.config,
            skip=skip,
            make_report=not args.no_report,
            workers=args.workers,
        )
    )


if __name__ == "__main__":
    main()
