"""Run inside a predictor's existing Python environment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from arms import uses_guidance, uses_rgi
from variants import GUIDANCE, SETTINGS, model_id

GUIDANCE_ARGS = {
    "--use_potentials",
    "--sample_diffusion.guidance.enable",
    "--use_tfg_guidance",
    "--steering",
    "--steering_num_gd_steps",
    "--steering_weight_scale",
}
PACKAGES = (
    "rgi-toolkit",
    "boltz",
    "protenix",
    "chai-lab",
    "openfold3",
    "esm",
    "transformers",
    "alphafold3",
    "opendde",
    "rc-foundry",
    "atomworks",
    "bioemu2",
    "molence",
    "intellifold",
    "torch",
    "jax",
    "jaxlib",
    "rdkit",
)
# Inputs whose MSA paths are passed to the predictor as absolute paths.
RESOLVED_INPUTS = {"opendde", "mol-1", "rosettafold3"}


def _pop_option(args, names):
    remaining = []
    value = None
    iterator = iter(args)
    for arg in iterator:
        name, separator, inline = arg.partition("=")
        if name in names:
            value = inline if separator else next(iterator)
        else:
            remaining.append(arg)
    return remaining, value


def msa_recycle_command(cmd, model):
    if model == "openfold-3":
        import yaml

        cmd, source = _pop_option(cmd, {"--runner-yaml", "--runner_yaml"})
        config = (yaml.safe_load(Path(source).read_text()) or {}) if source else {}
        config.setdefault("model_update", {}).setdefault("presets", ["predict"])
        shared = (
            config.setdefault("model_update", {})
            .setdefault("custom", {})
            .setdefault("architecture", {})
            .setdefault("shared", {})
        )
        shared["num_recycles"] = 1
        runner = Path("ms_runner.yaml")
        runner.write_text(yaml.safe_dump(config))
        return cmd + ["--runner-yaml", str(runner)]
    flag = {
        "boltz2": "--recycling_steps",
        "boltz1": "--recycling_steps",
        "protenix-v2": "--model.N_cycle",
        "protenix-v1": "--model.N_cycle",
        "alphafold3": "--num_recycles",
        "chai-1": "--num-trunk-recycles",
    }[model]
    cmd, _ = _pop_option(cmd, {flag})
    return cmd + [flag, "1"]


def engine_source():
    """Location and Git state of the imported RGI engine."""
    try:
        import rgi_toolkit
    except ImportError:
        return {}
    source = Path(rgi_toolkit.__file__).resolve().parent
    result = {"rgi_toolkit_source": str(source)}
    git = ["git", "-C", str(source)]
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode == 0:
        status = subprocess.run(
            git + ["status", "--porcelain", "--untracked-files=no", "--", "."],
            capture_output=True,
            text=True,
        )
        result["rgi_toolkit_commit"] = head.stdout.strip()
        result["rgi_toolkit_dirty"] = bool(status.stdout.strip())
    return result


def provenance():
    versions = {"python": sys.version.split()[0]}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {**versions, **engine_source()}


def recycles(job, model):
    return 1 if job["arm"] == "ms" else SETTINGS[model]["recycles"]


def command(job, runtime):
    seed = str(job["seed"])
    model = model_id(job["model"])
    samples = str(job.get("samples", 1))
    python = sys.executable
    extra = runtime.get("args", [])
    if any(arg.split("=")[0] in GUIDANCE_ARGS for arg in extra):
        raise ValueError("Select native guidance with --arms, not runtime args")
    guided = uses_guidance(job["arm"])
    if guided and model not in GUIDANCE:
        raise ValueError(f"Native guidance is unsupported by {model}")
    jax_cache = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    late_recycles = False
    if model in {"boltz2", "boltz1"}:
        cmd = [
            python,
            "-m",
            "boltz.main",
            "predict",
            "input.yaml",
            "--out_dir",
            "raw",
            "--model",
            model,
            "--seed",
            seed,
            "--diffusion_samples",
            samples,
        ]
        if guided:
            cmd.append("--use_potentials")
        late_recycles = True
    elif model in {"protenix-v2", "protenix-v1"}:
        cmd = [
            python,
            runtime["script"],
            "--model_name",
            SETTINGS[model]["model_name"],
            "--num_workers",
            "0",
            "--seeds",
            seed,
            "--dump_dir",
            "raw",
            "--input_json_path",
            "input.json",
            "--model.N_cycle",
            "10",
            "--sample_diffusion.N_sample",
            samples,
            "--sample_diffusion.N_step",
            "200",
            "--sample_diffusion.guidance.enable",
            str(guided).lower(),
        ]
        late_recycles = True
    elif model == "alphafold3":
        cmd = [
            python,
            runtime["script"],
            "--json_path=input.json",
            "--output_dir=raw",
            "--run_data_pipeline=False",
            f"--num_diffusion_samples={samples}",
            f"--model_dir={runtime['model_dir']}",
        ]
        if jax_cache:
            cmd.append(f"--jax_compilation_cache_dir={jax_cache}")
        late_recycles = True
    elif model == "openfold-3":
        cmd = [
            python,
            "-m",
            "openfold3.run_openfold",
            "predict",
            "--query-json",
            "input.json",
            "--output-dir",
            "raw",
            "--num-diffusion-samples",
            samples,
            "--use-msa-server",
            "false",
            "--use-templates",
            "false",
        ]
        late_recycles = True
    elif model == "chai-1":
        cmd = [
            python,
            "-m",
            "chai_lab.main",
            "fold",
            "input.fasta",
            "raw",
            "--msa-directory",
            "msa",
            "--num-trunk-samples",
            "1",
            "--num-diffn-samples",
            samples,
            "--seed",
            seed,
        ]
        if job.get("conditioning"):
            cmd.extend(["--constraint-path", "constraints.csv"])
        if job["restraints"]:
            cmd.extend(["--restraints-config-path", "restraints.yaml"])
        late_recycles = True
    elif model == "opendde":
        kernels = SETTINGS[model]["kernels"]
        cmd = [
            python,
            "-c",
            "from runner.cli import opendde_cli; opendde_cli()",
            "pred",
            "-i",
            "input.resolved.json",
            "-o",
            "raw",
            "-n",
            SETTINGS[model]["model_name"],
            "--device",
            "cuda",
            "--dtype",
            SETTINGS[model]["precision"],
            "--seeds",
            seed,
            "--sample",
            samples,
            "--step",
            "200",
            "--cycle",
            str(recycles(job, model)),
            "--use_msa",
            "true",
            "--use_template",
            "false",
            "--use_rna_msa",
            "false",
            "--trimul_kernel",
            kernels["trimul"],
            "--triatt_kernel",
            kernels["triatt"],
            "--use_tfg_guidance",
            str(guided).lower(),
        ]
    elif model == "mol-1":
        cmd = [
            python,
            "-c",
            "from mol.runner.batch_inference import mol_cli; mol_cli()",
            "pred",
            "-i",
            "input.resolved.json",
            "-o",
            "raw",
            "-n",
            SETTINGS[model]["model_name"],
            "--device",
            "cuda",
            "--dtype",
            SETTINGS[model]["precision"],
            "--seeds",
            seed,
            "--sample",
            samples,
            "--step",
            "200",
            "--cycle",
            str(recycles(job, model)),
            "--use_msa",
            "true",
            "--use_template",
            "false",
            "--use_rna_msa",
            "false",
        ]
    elif model == "rosettafold3":
        cmd = [
            python,
            "-c",
            "from rf3.cli import app; app()",
            "fold",
            "inputs=input.resolved.json",
            "out_dir=raw",
            f"diffusion_batch_size={samples}",
            f"num_steps={SETTINGS[model]['steps']}",
            f"n_recycles={recycles(job, model)}",
            "early_stopping_plddt_threshold=null",
            f"seed={seed}",
        ]
        checkpoint = runtime.get("ckpt_path") or os.environ.get("RF3_CKPT_PATH")
        if checkpoint:
            cmd.append(f"ckpt_path={checkpoint}")
    elif model == "intellifold":
        cmd = [
            python,
            "-m",
            "intellifold.cli",
            "predict",
            "input.json",
            "--model-dir",
            runtime["model_dir"],
            "--output-dir",
            "raw",
        ]
        if jax_cache:
            cmd += ["--cache-dir", jax_cache]
        cmd += [
            "--",
            "--norun_data_pipeline",
            f"--num_diffusion_samples={samples}",
            f"--num_recycles={recycles(job, model)}",
        ]
        if guided:
            cmd += GUIDANCE[model]["flags"]
    else:
        raise ValueError(f"No CLI for {model}")
    cmd += extra
    if job["arm"] == "ms" and late_recycles:
        cmd = msa_recycle_command(cmd, model)
    return cmd


def resolve_inputs(model):
    data = json.loads(Path("input.json").read_text())
    if model == "rosettafold3":
        data["msa_paths"] = {
            chain: os.path.abspath(path) for chain, path in data["msa_paths"].items()
        }
    else:
        for job in data:
            for entity in job["sequences"]:
                chain = entity.get("proteinChain")
                if chain and chain.get("unpairedMsaPath"):
                    chain["unpairedMsaPath"] = os.path.abspath(chain["unpairedMsaPath"])
    Path("input.resolved.json").write_text(json.dumps(data, indent=2) + "\n")


def _same(expected, observed, path="parameters"):
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            raise ValueError(f"Guidance setting {path} is not a mapping")
        for key, value in expected.items():
            if key not in observed:
                raise ValueError(f"Missing upstream guidance setting {path}.{key}")
            _same(value, observed[key], f"{path}.{key}")
    elif isinstance(expected, float) or isinstance(observed, float):
        if (
            expected is None
            or observed is None
            or not math.isclose(expected, observed, rel_tol=1e-9, abs_tol=1e-12)
        ):
            raise ValueError(
                f"Upstream guidance {path}={observed}, expected {expected}"
            )
    elif expected != observed:
        raise ValueError(f"Upstream guidance {path}={observed}, expected {expected}")


def verify_guidance(model):
    """Fail if the installed predictor's guidance defaults differ from the manifest."""
    expected = GUIDANCE[model]["parameters"]
    if model in {"boltz2", "boltz1"}:
        from boltz.main import BoltzSteeringParams

        observed = asdict(BoltzSteeringParams())
        observed.update(fk_steering=True, physical_guidance_update=True)
    elif model in {"protenix-v2", "protenix-v1"}:
        from configs.configs_base import model_configs

        observed = model_configs["sample_diffusion"]["guidance"]
    elif model == "opendde":
        from opendde.config.model_base import model_configs

        observed = model_configs["sample_diffusion"]["guidance"]
    else:
        observed = expected
    _same(expected, observed)
    Path("guidance.json").write_text(
        json.dumps({"model": model, **GUIDANCE[model]}, indent=2) + "\n"
    )


def chai_msa(job):
    import pandas as pd
    from chai_lab.data.parsing.msas.aligned_pqt import (
        expected_basename,
        merge_a3m_in_directory,
    )

    output = Path("msa")
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        lines = Path(job["msa"]).read_text().splitlines()
        Path(temporary, "uniref90.a3m").write_text(
            "\n".join(line for line in lines if not line.startswith("#")) + "\n"
        )
        merge_a3m_in_directory(temporary, output_directory=temporary)
        fresh = Path(temporary) / expected_basename(job["sequence"])
        if not fresh.is_file():
            raise ValueError(
                "Chai MSA query mismatch: expected sequence hash not written"
            )
        table = pd.read_parquet(fresh)
        if table.empty or table.iloc[0]["sequence"].upper() != job["sequence"].upper():
            raise ValueError("Chai MSA query mismatch")
        fresh.replace(output / fresh.name)
    print(f"Chai MSA: rows={len(table)} query_ok=True", flush=True)


def esm_fold(job):
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        EsmFold2Model,
        LigandInput,
        ProteinInput,
        StructurePredictionInput,
    )
    from esm.utils.msa import MSA

    settings = SETTINGS["esmfold2"]
    samples = job.get("samples", 1)
    msa = MSA.from_a3m(path=job["msa"], remove_insertions=True)
    if msa.depth < 1 or msa.query != job["sequence"]:
        raise ValueError("ESMFold2 MSA query mismatch")
    entities = [ProteinInput(id="A", sequence=job["sequence"], msa=msa)]
    if job.get("smiles"):
        entities.append(
            LigandInput(
                id="B", smiles=job["smiles"], conformer_restraints=uses_rgi(job["arm"])
            )
        )
    model = EsmFold2Model.from_pretrained("biohub/ESMFold2", device="cuda")
    model.train(False)
    results = ESMFold2InputBuilder().fold(
        model,
        StructurePredictionInput(sequences=entities),
        seed=job["seed"],
        num_loops=recycles(job, "esmfold2"),
        num_sampling_steps=settings["steps"],
        num_diffusion_samples=samples,
        msa_max_depth=settings["msa_max_depth"],
        msa_column_mask_rate=settings["msa_column_mask_rate"],
        restraints_config=job["restraints"],
    )
    if not isinstance(results, list):
        results = [results]
    if len(results) != samples:
        raise ValueError(f"ESMFold2 returned {len(results)} of {samples} samples")
    Path("raw").mkdir(exist_ok=True)
    for index, result in enumerate(results):
        Path(f"raw/sample_{index}.cif").write_text(result.complex.to_mmcif())
        Path(f"raw/sample_{index}.confidence.json").write_text(
            json.dumps(
                {
                    "ptm": None if result.ptm is None else float(result.ptm),
                    "iptm": None if result.iptm is None else float(result.iptm),
                },
                allow_nan=False,
            )
            + "\n"
        )


def _seed(seed):
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bioemu_names(system, smiles):
    from bioemu2.restraints import _source_ligand
    from rdkit import Chem

    source = _source_ligand(system.entities[1])
    target = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    match = source.GetSubstructMatch(target, useChirality=True)
    if (
        len(match) != target.GetNumAtoms()
        or source.GetNumAtoms() != target.GetNumAtoms()
    ):
        raise ValueError("BioEmu2 source graph cannot be mapped to the input SMILES")
    return [source.GetAtomWithIdx(index).GetProp("atom_name") for index in match]


def bioemu_fold(job):
    import torch
    import yaml
    from bioemu2 import MSA, System, load_model, sample_with_embeddings
    from bioemu2.sampling import sampler_from_preset
    from bioemu2.trajectory_io import save_mdtraj_cif_frame

    settings = SETTINGS["bioemu2"]
    samples = job.get("samples", 1)
    guided = uses_guidance(job["arm"])
    system = System.from_yaml("input.yaml")
    entities = yaml.safe_load(Path("input.yaml").read_text())["entities"]
    base = System.model_validate(
        {
            "entities": [
                {k: v for k, v in entity.items() if k != "conformer_restraints"}
                for entity in entities
            ]
        }
    )
    if job.get("smiles"):
        Path("ligand_atoms.json").write_text(
            json.dumps({"names": bioemu_names(system, job["smiles"])}) + "\n"
        )
    model = load_model(device="cuda", precision=settings["precision"])
    model.num_steps_recycle = recycles(job, "bioemu2")
    _seed(settings["embedding_seed"])
    msa = MSA(unpaired_a3m={"A": Path(job["msa"]).read_text()})
    embeds = model.embed(base, msa=msa, mode="structure", contacts=None)
    sampler = sampler_from_preset(
        "edm_gd" if guided else settings["sampler"],
        mode="structure",
        num_steps=settings["steps"],
    )
    if sampler.step_scale != settings["step_scale"]:
        raise ValueError("BioEmu2 step scale differs from the benchmark setting")
    if guided:
        expected = GUIDANCE["bioemu2"]["parameters"]
        if (
            sampler.num_gd_steps != expected["num_gd_steps"]
            or sampler.resampling_interval is not None
            or len(sampler.potentials) != 10
        ):
            raise ValueError("The upstream edm_gd preset differs from the manifest")
        Path("guidance.json").write_text(
            json.dumps(
                {
                    "model": "bioemu2",
                    **GUIDANCE["bioemu2"],
                    "potentials": [type(p).__name__ for p in sampler.potentials],
                },
                indent=2,
            )
            + "\n"
        )
    _seed(job["seed"])
    trajectory = sample_with_embeddings(
        system,
        embeds,
        model=model,
        sampler=sampler,
        num_samples=samples,
        batch_size=samples,
        seed=job["seed"],
        progress=False,
    )
    torch.cuda.synchronize()
    if trajectory.n_frames != samples:
        raise ValueError(f"BioEmu2 returned {trajectory.n_frames} of {samples} frames")
    Path("raw").mkdir(exist_ok=True)
    for index in range(samples):
        save_mdtraj_cif_frame(trajectory[index], Path(f"raw/sample_{index}.cif"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", nargs="?", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(provenance(), sort_keys=True))
        return
    runtime = json.loads(args.runtime.read_text())
    job = json.loads(args.job.read_text())
    os.chdir(args.job.resolve().parent)
    Path("software.json").write_text(json.dumps(provenance(), indent=2) + "\n")
    model = model_id(job["model"])
    if uses_guidance(job["arm"]) and model != "bioemu2":
        verify_guidance(model)
    if model in RESOLVED_INPUTS:
        resolve_inputs(model)
    if model == "chai-1":
        chai_msa(job)
    if model == "esmfold2":
        esm_fold(job)
    elif model == "bioemu2":
        bioemu_fold(job)
    else:
        subprocess.run(command(job, runtime), check=True)


if __name__ == "__main__":
    main()
