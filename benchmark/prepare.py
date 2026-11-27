"""Prepare RGI, full-MSA, subsampled-MSA, and native-guidance comparisons."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import shutil
from pathlib import Path

import yaml
from rgi_toolkit.config import RestraintsConfig
from rgi_toolkit.selection import AtomSelector

from arms import ARMS, GUIDANCE_MODELS, selected_arms, uses_guidance, uses_rgi
from common import (
    BENCHMARKS,
    add_size_options,
    ligand_atoms,
    msa_query,
    protocol,
    size_limits,
    slug,
    within,
    write_json,
)
from inputs import write_input
from sampling import subsample_msa
from variants import GUIDANCE, LEGACY_MODELS, MODELS, SETTINGS, model_id


def restraint(config, target):
    result = copy.deepcopy(config["restraints"])
    kind = config["kind"]
    if kind in {"distance", "angle"}:
        result[f"{kind}_restraints_config"][0]["harmonic"][f"target_{kind}"] = target
    elif kind == "rmsd":
        for entry, value in zip(result["rmsd_restraints_config"], target, strict=True):
            entry["harmonic"]["target_rmsd"] = value
    elif kind == "custom":
        result["custom_restraints_config"][0]["energy"] = (
            f"((distance(A, B) - distance(C, D)) - ({target}))**2"
        )
    RestraintsConfig.from_dict(result)
    for entries in result.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            selections = [v for k, v in entry.items() if k.startswith("atom_selection")]
            selections.extend(entry.get("selections", {}).values())
            for selection in selections:
                AtomSelector(selection)
    return result


def stage_msa(source, destination, sequence):
    if msa_query(source) != sequence:
        raise ValueError(f"MSA query differs from the benchmark sequence: {source}")
    lines = Path(source).read_text().splitlines()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "\n".join(line for line in lines if not line.startswith("#")) + "\n"
    )


def apply_overrides(config, assignments):
    """Apply KEY=VALUE protocol overrides; dotted keys address nested mappings and null deletes."""
    for assignment in assignments or []:
        key, separator, raw = assignment.partition("=")
        if not separator or not key:
            raise ValueError(f"Override must be KEY=VALUE: {assignment}")
        *parents, leaf = key.split(".")
        node = config
        for part in parents:
            child = node.get(part)
            if child is None:
                child = node[part] = {}
            if not isinstance(child, dict):
                raise ValueError(f"Override path is not a mapping: {key}")
            node = child
        value = yaml.safe_load(raw)
        if value is None:
            node.pop(leaf, None)
        else:
            node[leaf] = value
    return config


def prepare(args):
    config = apply_overrides(protocol(args.benchmark), getattr(args, "set", None))
    if args.seeds is None:
        args.seeds = [0] if args.benchmark == "conformer" else list(range(9))
    models = [model_id(model) for model in args.models]
    samples = getattr(args, "samples", None)
    if samples is None:
        samples = 5 if args.benchmark == "conformer" else 1
    if samples < 1:
        raise ValueError("--samples must be positive")
    limits = size_limits(args)
    arms = selected_arms(
        args.benchmark, getattr(args, "arms", None), args.single_sequence
    )
    msa_depths = getattr(args, "msa_depths", [16, 32, 64, 128, 256])
    msa_seeds = getattr(args, "msa_seeds", [0, 1, 2])
    msa_prediction_seeds = getattr(args, "msa_prediction_seeds", [0, 1, 2])
    for label, values, minimum in (
        ("MSA depths", msa_depths, 1),
        ("MSA seeds", msa_seeds, 0),
        ("MSA prediction seeds", msa_prediction_seeds, 0),
    ):
        if (
            not values
            or len(set(values)) != len(values)
            or any(v < minimum for v in values)
        ):
            raise ValueError(f"{label} must be unique and at least {minimum}")
    if all(uses_guidance(arm) for arm in arms) and not (set(models) & GUIDANCE_MODELS):
        raise ValueError(
            "Native guidance is supported by " + ", ".join(sorted(GUIDANCE_MODELS))
        )
    run = Path(args.output)
    if run.exists() and any(run.iterdir()):
        raise ValueError(
            "Output must be empty; use a new directory for changed conditions"
        )
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if (
        not args.seeds
        or len(set(args.seeds)) != len(args.seeds)
        or any(s < 0 for s in args.seeds)
    ):
        raise ValueError("Seeds must be unique non-negative integers")
    if len(set(models)) != len(models):
        raise ValueError("Models must be unique")
    if args.benchmark == "conformer":
        if args.msa or args.single_sequence:
            raise ValueError("Conformer uses the MSAs supplied with its dataset")
        if not args.index:
            from fetch import conformer

            receptor_root = getattr(args, "receptor_root", None)
            limit = None if limits else args.limit
            if receptor_root is None:
                conformer(args.dataset, limit)
            else:
                conformer(args.dataset, limit, receptor_root)
            args.index = args.dataset / "index.csv"
        index = Path(args.index)
        with index.open() as handle:
            systems = list(csv.DictReader(handle))
        for row in systems:
            row["msa"] = index.parent / row["msa"]
            row["sequence"] = msa_query(row["msa"])
        systems = [
            row
            for row in systems
            if within(len(row["sequence"]), ligand_atoms(row.get("smiles")), limits)
        ]
        if args.limit:
            systems = systems[: args.limit]
        for row in systems:
            row["sdf"] = index.parent / row["sdf"]
            slug(row["id"])
            if not row.get("receptor"):
                from pose_inputs import pose_inputs

                row.update(
                    pose_inputs(
                        index.parent, row["id"], getattr(args, "receptor_root", None)
                    )
                )
            for key in ("receptor", "reference_ligand"):
                if row.get(key):
                    row[key] = index.parent / row[key]
        if not systems or len({r["id"] for r in systems}) != len(systems):
            raise ValueError("Dataset must contain nonempty, unique system IDs")
        targets = [None]
    else:
        if bool(args.msa) == bool(args.single_sequence):
            raise ValueError("Choose --msa or explicitly use --single-sequence")
        systems = [
            {"id": config["name"], "sequence": config["sequence"], "msa": args.msa}
        ]
        if not within(len(config["sequence"]), 0, limits):
            raise ValueError("The protocol protein does not meet the size limits")
        targets = config["targets"][: args.limit]
    for target in targets:
        restraint(config, target)
    for row in systems:
        if not args.single_sequence and msa_query(row["msa"]) != row["sequence"]:
            raise ValueError("MSA query differs from the benchmark sequence")
        if row.get("sdf") and not row["sdf"].is_file():
            raise ValueError(f"Missing SDF for {row['id']}")
        for key in ("receptor", "reference_ligand"):
            if row.get(key) and not row[key].is_file():
                raise ValueError(f"Missing {key} for {row['id']}")
    references = list(
        dict.fromkeys(
            config.get("references", [])
            + [r["file"] for r in config.get("tm_references", [])]
        )
    )
    for name in references:
        if not (Path(args.references) / name).is_file():
            raise ValueError(f"Missing {name}; run fetch.py references first")
    run.mkdir(parents=True, exist_ok=True)
    data = run / "data"
    data.mkdir()
    for name in references:
        source = Path(args.references) / name
        shutil.copyfile(source, data / name)
    jobs, job_models, job_sizes = [], [], []
    for row in systems:
        system = slug(row["id"])
        msa = data / f"{system}.a3m"
        if args.single_sequence:
            msa.write_text(f">{system}\n{row['sequence']}\n")
        else:
            stage_msa(row["msa"], msa, row["sequence"])
        if row.get("sdf"):
            shutil.copyfile(row["sdf"], data / f"{system}.sdf")
        pose_paths, pose_hashes = {}, {}
        for key in ("receptor", "reference_ligand"):
            if row.get(key):
                filename = f"{system}.{key}{row[key].suffix}"
                shutil.copyfile(row[key], data / filename)
                pose_paths[key] = f"../../data/{filename}"
                pose_hashes[pose_paths[key]] = hashlib.sha256(
                    row[key].read_bytes()
                ).hexdigest()
        if row.get("sdf"):
            pose_hashes[f"../../data/{system}.sdf"] = hashlib.sha256(
                row["sdf"].read_bytes()
            ).hexdigest()
        sampled = []
        if "ms" in arms:
            for depth in msa_depths:
                for msa_seed in msa_seeds:
                    name = f"{system}-d{depth}-m{msa_seed}.a3m"
                    rows = subsample_msa(msa, data / name, depth, msa_seed)
                    sampled.append((name, depth, msa_seed, rows))
        for model in models:
            for arm in arms:
                if uses_guidance(arm) and model not in GUIDANCE_MODELS:
                    continue
                units = [(f"{system}.a3m", None, None, None)]
                if arm == "ms":
                    units = sampled
                for msa_name, depth, msa_seed, rows in units:
                    arm_targets = [None] if arm == "ms" else targets
                    seeds = msa_prediction_seeds if arm == "ms" else args.seeds
                    for target_index, target in enumerate(arm_targets):
                        for seed in seeds:
                            actual_seed = (
                                seed
                                if uses_rgi(arm) or arm == "ms"
                                else seed + target_index * (max(args.seeds) + 1)
                            )
                            name = (
                                f"{system}-{model}-{arm}-t{target_index}-s{actual_seed}"
                            )
                            if arm == "ms":
                                name += f"-d{depth}-m{msa_seed}"
                            job = {
                                "id": name,
                                "benchmark": args.benchmark,
                                "model": model,
                                "checkout": MODELS[model]["checkout"],
                                "system": system,
                                "sequence": row["sequence"],
                                "smiles": row.get("smiles"),
                                **pose_paths,
                                "pose_reference_sha256": pose_hashes,
                                "arm": arm,
                                "target": target if uses_rgi(arm) else None,
                                "seed": actual_seed,
                                "samples": samples,
                                "guidance": GUIDANCE[model]
                                if uses_guidance(arm)
                                else None,
                                "msa": f"../../data/{msa_name}",
                                "msa_depth": depth,
                                "msa_seed": msa_seed,
                                "msa_rows": rows,
                                "restraints": restraint(config, target)
                                if uses_rgi(arm)
                                else None,
                            }
                            folder = run / "jobs" / name
                            folder.mkdir(parents=True)
                            write_input(folder, job)
                            write_json(folder / "job.json", job)
                            jobs.append(f"jobs/{name}/job.json")
                            job_models.append(model)
                            job_sizes.append(
                                [len(row["sequence"]), ligand_atoms(row.get("smiles"))]
                            )
    (run / "protocol.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    files = [
        p.relative_to(run).as_posix()
        for sub in (data, run / "jobs")
        for p in sub.rglob("*")
        if p.is_file()
    ]
    files.append("protocol.yaml")
    write_json(
        run / "manifest.json",
        {
            "version": 2,
            "benchmark": args.benchmark,
            "samples": samples,
            "arms": arms,
            "models": {
                model: {
                    **MODELS[model],
                    "settings": SETTINGS[model],
                    "guidance": GUIDANCE.get(model)
                    if any(uses_guidance(arm) for arm in arms)
                    else None,
                }
                for model in models
            },
            "jobs": jobs,
            "job_models": job_models,
            "job_sizes": job_sizes,
            "selection": limits,
            "protocol_overrides": list(getattr(args, "set", None) or []),
            "msa_mode": "single-sequence" if args.single_sequence else "provided",
            "files": files,
        },
    )
    print(f"Prepared {len(jobs)} jobs in {run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[*MODELS, *LEGACY_MODELS],
        default=["boltz2"],
        metavar="MODEL",
        help="Model variants: " + ", ".join(MODELS),
    )
    parser.add_argument(
        "--samples",
        type=int,
        help="Diffusion samples per job (default: 5 for conformer, otherwise 1)",
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument(
        "--msa-depths", nargs="+", type=int, default=[16, 32, 64, 128, 256]
    )
    parser.add_argument("--msa-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--msa-prediction-seeds", nargs="+", type=int, default=[0, 1, 2]
    )
    parser.add_argument("--msa", type=Path)
    parser.add_argument("--single-sequence", action="store_true")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("data/conformer"))
    parser.add_argument(
        "--receptor-root", type=Path, help="Offline PLINDER systems directory"
    )
    parser.add_argument("--references", type=Path, default=Path("data/references"))
    parser.add_argument(
        "--limit", type=int, help="First N targets or conformer systems"
    )
    add_size_options(parser)
    parser.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="Override a protocol setting, e.g. "
        "restraints.conformer_restraints_config.start_sigma=null (repeatable)",
    )
    parser.add_argument("--output", required=True, type=Path)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
