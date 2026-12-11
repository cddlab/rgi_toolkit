import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem
from test_workflow import ENGINE, arguments, run_args, write_cif

from clashes import PB_FIELDS, PB_TEST_FIELDS, pb_valid, posebusters_checks
from common import ROOT, protocol, raw_samples, read_json, verify_inputs, write_json
from evaluate import both, evaluate
from inputs import write_input
from models import command, provenance
from prepare import prepare
from resources import parse_compute_apps, process_tree
from run import (
    array_chunks,
    check_engine,
    check_engines,
    compress,
    private_directory,
    run,
    runtime_for,
)
from variants import GUIDANCE, MODELS, SETTINGS, model_id

SMILES = "C/C=C/C(=O)O"


def job(model, arm="rgi", **overrides):
    value = {
        "model": model,
        "arm": arm,
        "seed": 3,
        "samples": 5,
        "sequence": "AG",
        "smiles": SMILES,
        "msa": "../../data/toy.a3m",
        "restraints": {"conformer_restraints_config": {"bond": {"weight": 1}}}
        if arm in {"rgi", "rgi+g"}
        else None,
    }
    value.update(overrides)
    return value


def test_conformer_protocol_uses_revised_vdw_and_no_plane():
    terms = protocol("conformer")["restraints"]["conformer_restraints_config"]
    assert terms["vdw"] == {"weight": 1, "mode": "intermolecular", "scale": 0.775}
    assert "plane" not in terms


@pytest.mark.parametrize("model", ["opendde", "mol-1"])
def test_protenix_shaped_inputs_name_chains_and_keep_the_prepared_msa(tmp_path, model):
    write_input(tmp_path, job(model))
    (entry,) = json.loads((tmp_path / "input.json").read_text())
    protein, ligand = (next(iter(item.values())) for item in entry["sequences"])
    assert protein["id"] == ["A"] and ligand["id"] == ["B"]
    assert protein["unpairedMsaPath"] == "../../data/toy.a3m"
    assert "pairedMsaPath" not in protein
    assert ligand["ligand"] == SMILES and ligand["conformer_restraints"] is True
    assert "restraints_config" in entry
    assert ("modelSeeds" in entry) is (model == "opendde")


def test_rf3_bioemu2_and_intellifold_inputs(tmp_path):
    for model, name in (
        ("rosettafold3", "input.json"),
        ("bioemu2", "input.yaml"),
        ("intellifold", "input.json"),
    ):
        folder = tmp_path / model
        folder.mkdir()
        write_input(folder, job(model, arm="off"))
        text = (folder / name).read_text()
        data = yaml.safe_load(text) if name.endswith("yaml") else json.loads(text)
        assert "restraints_config" not in data
        if model == "rosettafold3":
            assert data["msa_paths"] == {"A": "../../data/toy.a3m"}
            assert data["components"][1] == {
                "smiles": SMILES,
                "chain_id": "B",
                "conformer_restraints": False,
            }
        elif model == "bioemu2":
            assert [e["asym_ids"] for e in data["entities"]] == ["A", "B"]
            assert data["entities"][1]["conformer_restraints"] is False
        else:
            assert data["version"] == 4 and data["modelSeeds"] == [3]
            assert data["sequences"][0]["protein"]["pairedMsa"] == ""


def option(cmd, flag):
    return cmd[cmd.index(flag) + 1]


@pytest.mark.parametrize("arm", ["rgi", "ms"])
def test_new_model_commands_request_all_samples_and_fixed_settings(
    arm, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    runtime = {"script": "inference.py", "model_dir": "weights"}
    cycles = 1 if arm == "ms" else None
    cmd = command(job("opendde", arm), runtime)
    assert option(cmd, "--sample") == "5" and option(cmd, "--seeds") == "3"
    assert option(cmd, "--cycle") == str(cycles or 4)
    assert option(cmd, "--dtype") == "fp32" and option(cmd, "--use_msa") == "true"
    assert option(cmd, "-i") == "input.resolved.json"
    cmd = command(job("mol-1", arm), runtime)
    assert option(cmd, "--sample") == "5" and option(cmd, "--cycle") == str(
        cycles or 20
    )
    cmd = command(job("rosettafold3", arm), runtime)
    assert "diffusion_batch_size=5" in cmd and "num_steps=50" in cmd
    assert f"n_recycles={cycles or 10}" in cmd and "seed=3" in cmd
    assert "early_stopping_plddt_threshold=null" in cmd
    cmd = command(job("intellifold", arm), runtime)
    assert "--num_diffusion_samples=5" in cmd
    assert f"--num_recycles={cycles or 10}" in cmd
    assert option(cmd, "--model-dir") == "weights"
    for model, flag in (
        ("boltz2", "--diffusion_samples"),
        ("boltz1", "--diffusion_samples"),
        ("protenix-v1", "--sample_diffusion.N_sample"),
        ("chai-1", "--num-diffn-samples"),
        ("openfold-3", "--num-diffusion-samples"),
    ):
        cmd = command(job(model, arm), runtime)
        assert option(cmd, flag) == "5"
    cmd = command(job("alphafold3", arm), runtime)
    assert "--num_diffusion_samples=5" in cmd
    if arm == "ms":
        assert option(command(job("boltz1", arm), runtime), "--recycling_steps") == "1"
        cmd = command(job("protenix-v1", arm), runtime)
        assert (
            cmd.count("--model.N_cycle") == 1 and option(cmd, "--model.N_cycle") == "1"
        )


def test_jax_cache_and_rf3_checkpoint_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "/local/jax")
    monkeypatch.setenv("RF3_CKPT_PATH", "rf3.ckpt")
    runtime = {"script": "run_alphafold.py", "model_dir": "weights"}
    assert "--jax_compilation_cache_dir=/local/jax" in command(
        job("alphafold3"), runtime
    )
    cmd = command(job("intellifold"), runtime)
    assert option(cmd, "--cache-dir") == "/local/jax"
    assert cmd.index("--cache-dir") < cmd.index("--")
    assert "ckpt_path=rf3.ckpt" in command(job("rosettafold3"), runtime)


def test_runtime_guidance_switches_are_rejected():
    for flag in ("--use_tfg_guidance", "--steering"):
        with pytest.raises(ValueError, match="--arms"):
            command(job("opendde", "off"), {"args": [flag]})
    for model in ("rosettafold3", "mol-1", "alphafold3"):
        with pytest.raises(ValueError, match="unsupported"):
            command(job(model, "g-only"), {})


def touch(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


LAYOUT_FILES = {
    "boltz2": (
        "boltz_results_input/predictions/input/input_model_{i}.cif",
        "boltz_results_input/predictions/input/confidence_input_model_{i}.json",
    ),
    "boltz1": (
        "boltz_results_input/predictions/input/input_model_{i}.cif",
        "boltz_results_input/predictions/input/confidence_input_model_{i}.json",
    ),
    "protenix-v2": (
        "prediction/seed_3/predictions/prediction_sample_{i}.cif",
        "prediction/seed_3/predictions/prediction_summary_confidence_sample_{i}.json",
    ),
    "protenix-v1": (
        "prediction/seed_3/predictions/prediction_sample_{i}.cif",
        "prediction/seed_3/predictions/prediction_summary_confidence_sample_{i}.json",
    ),
    "opendde": (
        "prediction/seed_3/predictions/prediction_sample_{i}.cif",
        "prediction/seed_3/predictions/prediction_summary_confidence_sample_{i}.json",
    ),
    "mol-1": (
        "prediction/seed_3/predictions/prediction_sample_{i}.cif",
        "prediction/seed_3/predictions/prediction_summary_confidence_sample_{i}.json",
    ),
    "alphafold3": (
        "prediction/seed-3_sample-{i}/model.cif",
        "prediction/seed-3_sample-{i}/summary_confidences.json",
    ),
    "intellifold": (
        "prediction/seed-3_sample-{i}/prediction_seed-3_sample-{i}_model.cif",
        "prediction/seed-3_sample-{i}/prediction_seed-3_sample-{i}"
        "_summary_confidences.json",
    ),
    "rosettafold3": (
        "prediction/seed-3_sample-{i}/prediction_seed-3_sample-{i}_model.cif",
        "prediction/seed-3_sample-{i}/prediction_seed-3_sample-{i}"
        "_summary_confidences.json",
    ),
    "chai-1": ("pred.model_idx_{i}.cif", "scores.model_idx_{i}.npz"),
    "openfold-3": (
        "prediction/seed_3/prediction_seed_3_sample_{n}_model.cif",
        "prediction/seed_3/prediction_seed_3_sample_{n}_confidences_aggregated.json",
    ),
    "esmfold2": ("sample_{i}.cif", "sample_{i}.confidence.json"),
    "bioemu2": ("sample_{i}.cif", None),
}


@pytest.mark.parametrize("model", sorted(LAYOUT_FILES))
def test_raw_layouts_yield_exactly_the_requested_samples(tmp_path, model):
    structure, confidence = LAYOUT_FILES[model]
    raw = tmp_path / "raw"
    for i in (2, 0, 1):
        touch(raw / structure.format(i=i, n=i + 1))
        if confidence:
            touch(raw / confidence.format(i=i, n=i + 1))
    touch(raw / "prediction/prediction_model.cif")
    touch(raw / "prediction/prediction_seed-3_sample-0_unrelaxed.pdb")
    samples = raw_samples(model, raw, 3)
    assert [index for index, _, _ in samples] == [0, 1, 2]
    for index, path, paired in samples:
        assert path == raw / structure.format(i=index, n=index + 1)
        if confidence:
            assert paired == raw / confidence.format(i=index, n=index + 1)
        else:
            assert paired is None
    with pytest.raises(ValueError, match="Expected samples"):
        raw_samples(model, raw, 4)


def test_runs_prepared_before_the_published_names_resolve():
    assert [model_id(name) for name in ("rf3", "opendde-v1", "intellifold-v2")] == [
        "rosettafold3",
        "opendde",
        "intellifold",
    ]


def test_all_thirteen_variants_have_settings_and_layouts():
    assert len(MODELS) == 13
    assert set(SETTINGS) == set(MODELS) == set(LAYOUT_FILES)
    assert set(GUIDANCE) == {
        "boltz2",
        "boltz1",
        "protenix-v2",
        "protenix-v1",
        "opendde",
        "bioemu2",
        "intellifold",
    }


def test_conformer_prepare_records_samples_guidance_and_settings(tmp_path, monkeypatch):
    def fake_fetch(root, limit):
        root.mkdir()
        (root / "input.a3m").write_text(">query\nAG\n")
        (root / "ligand.sdf").write_text("placeholder")
        (root / "receptor.pdb").write_text("placeholder")
        (root / "index.csv").write_text(
            f"id,smiles,msa,sdf,receptor\ntoy,{SMILES},input.a3m,ligand.sdf,"
            "receptor.pdb\n"
        )

    monkeypatch.setattr("fetch.conformer", fake_fetch)
    models = ["boltz1", "rosettafold3", "bioemu2", "intellifold"]
    args = arguments(tmp_path, "conformer", single_sequence=False, models=models)
    prepare(args)
    manifest = verify_inputs(args.output)
    jobs = [read_json(args.output / path) for path in manifest["jobs"]]
    assert {(j["model"], j["arm"]) for j in jobs} == {
        *((m, arm) for m in models for arm in ("off", "rgi")),
        ("boltz1", "g-only"),
        ("bioemu2", "g-only"),
        ("intellifold", "g-only"),
    }
    assert {j["samples"] for j in jobs} == {5} and {j["seed"] for j in jobs} == {0}
    for item in jobs:
        expected = GUIDANCE[item["model"]] if item["arm"] == "g-only" else None
        assert item["guidance"] == expected
        assert item["checkout"] == MODELS[item["model"]]["checkout"]
    assert manifest["version"] == 2 and manifest["samples"] == 5
    assert manifest["models"]["rosettafold3"]["settings"]["steps"] == 50
    assert manifest["models"]["rosettafold3"]["guidance"] is None
    assert manifest["models"]["boltz1"]["guidance"]["flags"] == ["--use_potentials"]
    assert manifest["job_models"] == [j["model"] for j in jobs]


def test_scratch_run_collects_every_sample_and_returns_only_outputs(
    tmp_path, monkeypatch
):
    root = tmp_path / "run"
    folder = root / "jobs/toy"
    (root / "data").mkdir(parents=True)
    (root / "data/toy.a3m").write_text(">q\nA\n")
    value = {
        "id": "toy",
        "model": "protenix-v1",
        "benchmark": "distance",
        "arm": "off",
        "sequence": "A",
        "samples": 3,
        "msa": "../../data/toy.a3m",
    }
    write_json(folder / "job.json", value)
    (folder / "input.json").write_text("[]\n")
    files = ["data/toy.a3m", "jobs/toy/job.json", "jobs/toy/input.json"]
    write_json(root / "manifest.json", {"jobs": ["jobs/toy/job.json"], "files": files})
    runtime = tmp_path / "runtime.yaml"
    (tmp_path / "inference.py").touch()
    runtime.write_text(
        yaml.safe_dump(
            {"protenix_restr": {"python": "python", "script": "inference.py"}}
        )
    )
    (tmp_path / "python").touch()
    software = {"python": "test", **ENGINE}
    seen = {}

    def launch(command, log, environment, produce=3):
        work = Path(command[-3]).parent
        seen.update(work=work, environment=environment)
        assert (work / "input.json").is_file()
        assert (work / json.loads((work / "job.json").read_text())["msa"]).is_file()
        for i in range(produce):
            base = work / "raw/prediction/seed_0/predictions"
            base.mkdir(parents=True, exist_ok=True)
            write_cif(
                base / f"prediction_sample_{i}.cif",
                [("CA", "C", "A", 1, "ALA", (i, 0, 0))],
            )
            write_json(
                base / f"prediction_summary_confidence_sample_{i}.json", {"ptm": 0.5}
            )
        write_json(work / "software.json", software)
        Path(log).write_text("finished\n")
        return {"wall_seconds": 3.0, "peak_gpu_memory_mib": None}

    monkeypatch.setattr("run.probe", lambda *args: software)
    monkeypatch.setattr("run.launch", lambda *a: launch(*a, produce=2))
    scratch = tmp_path / "local"
    args = run_args(root, runtime, scratch=scratch, task=0)
    with pytest.raises(ValueError, match="Expected samples"):
        run(args)
    assert (folder / "run.log").read_text() == "finished\n"
    assert not (folder / "complete.json").exists()
    assert not seen["work"].exists()
    with pytest.raises(ValueError, match="--retry"):
        run(args)
    monkeypatch.setattr("run.launch", launch)
    args.retry = True
    run(args)
    receipt = read_json(folder / "complete.json")
    assert [item["prediction"] for item in receipt["samples"]] == [
        f"prediction_{i}.cif" for i in range(3)
    ]
    assert receipt["samples"][2]["confidence"] == "confidence_2.json"
    assert receipt["seconds"] == 3.0 and receipt["scratch"] is True
    assert not (folder / "raw").exists()
    assert seen["environment"]["JAX_COMPILATION_CACHE_DIR"].startswith(str(scratch))
    assert seen["environment"]["TORCHINDUCTOR_CACHE_DIR"].startswith(str(scratch))
    assert read_json(folder / "runtime.json")["env"]["PROTENIX_ROOT_DIR"]


def toy_complex(path, ligand_xyz, names):
    atoms = [
        ("CA", "C", "A", 1, "ALA", (20, 0, 0)),
        ("CA", "C", "A", 2, "GLY", (23.8, 0, 0)),
    ]
    atoms += [
        (
            name,
            Chem.MolFromSmiles(SMILES).GetAtomWithIdx(i).GetSymbol(),
            "B",
            1,
            "LIG",
            p,
        )
        for i, (name, p) in enumerate(zip(names, ligand_xyz, strict=True))
    ]
    write_cif(path, atoms)


def test_evaluation_scores_every_sample_and_aggregates_entries(tmp_path, monkeypatch):
    root = tmp_path / "run"
    folder = root / "jobs/toy"
    value = {
        "id": "toy",
        "benchmark": "conformer",
        "model": "bioemu2",
        "system": "toy",
        "arm": "rgi",
        "seed": 0,
        "samples": 2,
        "target": None,
        "sequence": "AG",
        "smiles": SMILES,
    }
    write_json(folder / "job.json", value)
    names = [f"X{i}" for i in range(6)]
    write_json(folder / "ligand_atoms.json", {"names": names})
    mol = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    xyz = Chem.RemoveHs(mol).GetConformer().GetPositions()
    from common import sha256

    samples = []
    for i in range(2):
        path = folder / f"prediction_{i}.cif"
        toy_complex(path, xyz + i, names)
        samples.append(
            {
                "index": i,
                "prediction": path.name,
                "sha256": sha256(path),
                "confidence": None,
            }
        )
    write_json(
        folder / "complete.json",
        {"seconds": 10.0, "peak_gpu_memory_mib": 512.0, "samples": samples},
    )
    write_json(
        root / "manifest.json",
        {"benchmark": "conformer", "jobs": ["jobs/toy/job.json"], "files": []},
    )
    (root / "protocol.yaml").write_text("kind: conformer\n")
    seen = []

    def geometry(atoms, xyz, job, folder, recorded):
        seen.append(recorded)
        return {"ideal_bond_rms_A": float(len(seen))}

    monkeypatch.setattr("evaluate.conformer_metrics", geometry)
    monkeypatch.setattr(
        "evaluate.ligand_pose_metrics",
        lambda mol, job, folder, path: {
            "ligand_rmsd_A": 1.0 if "_0" in path.name else 3.0
        },
    )
    monkeypatch.setattr(
        "evaluate.posebusters_checks",
        lambda *args: {field: True for field in PB_FIELDS},
    )
    monkeypatch.setattr("evaluate.crystal_ligand", lambda *args: None)
    assert evaluate(root, skip=("clashes",), make_report=False) == 0
    from report import read_rows

    rows = read_rows(root / "results.csv")
    assert [row["sample"] for row in rows] == ["0", "1"]
    assert seen == [names, names]
    assert [row["pb_valid_rmsd_lt2"] for row in rows] == ["True", "False"]
    assert {row["plddt_status"] for row in rows} == {"unavailable"}
    assert rows[0]["seconds_per_sample"] == "5.0"
    (entry,) = read_rows(root / "entries.csv")
    assert entry["ideal_bond_rms_A_mean"] == "1.5"
    assert entry["pb_valid_rmsd_lt2_rate"] == "0.5"
    assert entry["pb_valid_rmsd_lt2_any"] == "True"
    assert entry["seconds"] == "10.0"
    (summary,) = read_rows(root / "summary.csv")
    assert summary["jobs"] == "1" and summary["seconds_n"] == "1"
    assert summary["pb_valid_rmsd_lt2_entry_any_rate"] == "1.0"
    toy_complex(folder / "prediction_1.cif", xyz, names)
    evaluate(root, skip=("clashes",), make_report=False)
    rows = read_rows(root / "results.csv")
    assert rows[1]["status"] == "error" and "changed" in rows[1]["error"]
    assert rows[1]["seconds"] == "10.0"


def test_pb_valid_and_rmsd_combination_rules():
    assert pb_valid([True, True]) is True
    assert pb_valid([True, None]) is None
    assert pb_valid([None, False]) is False
    assert both(True, True) is True
    assert both(None, False) is False
    assert both(True, None) is None


def chiral_pair():
    mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)CC"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    AllChem.MMFFOptimizeMolecule(mol)
    crystal = Chem.RemoveHs(mol)
    predicted = Chem.MolFromSmiles("C[C@H](O)CC")
    match = crystal.GetSubstructMatch(predicted, useChirality=True)
    conformer = Chem.Conformer(predicted.GetNumAtoms())
    positions = crystal.GetConformer().GetPositions()
    for index, atom in enumerate(match):
        conformer.SetAtomPosition(index, positions[atom].tolist())
    predicted.AddConformer(conformer)
    return crystal, predicted


def test_posebusters_valid_suite_reads_stereo_from_predicted_coordinates(tmp_path):
    crystal, predicted = chiral_pair()
    path = tmp_path / "complex.cif"
    center = predicted.GetConformer().GetPositions().mean(0)
    write_cif(path, [("CA", "C", "A", 1, "ALA", tuple(center + [0, 0, 4.2]))])
    result = posebusters_checks(predicted, crystal, path)
    assert set(result) == set(PB_FIELDS)
    assert len(PB_TEST_FIELDS) == 27
    assert result["pb_tetrahedral_chirality"] is True
    assert result["pb_minimum_distance_to_protein"] is True
    mirrored = Chem.Mol(predicted)
    conformer = mirrored.GetConformer()
    for index in range(mirrored.GetNumAtoms()):
        x, y, z = conformer.GetAtomPosition(index)
        conformer.SetAtomPosition(index, (-x, y, z))
    write_cif(
        path, [("CA", "C", "A", 1, "ALA", (-center[0], center[1], center[2] + 4.2))]
    )
    result = posebusters_checks(mirrored, crystal, path)
    assert result["pb_tetrahedral_chirality"] is False
    assert result["pb_valid"] is False
    write_cif(path, [("CA", "C", "A", 1, "ALA", tuple(center))])
    assert posebusters_checks(predicted, crystal, path)["pb_valid"] is False


def test_gpu_memory_tree_and_unavailable_values(tmp_path):
    for pid, ppid in ((10, 1), (11, 10), (12, 11), (20, 1)):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} (py (x)) S {ppid} 0 0\n")
    (tmp_path / "self").mkdir()
    assert process_tree(10, tmp_path) == {10, 11, 12}
    usage = parse_compute_apps("11, 300\n12, [N/A]\n20, 50\nbad\n11, 20\n")
    assert usage == {11: 320.0, 20: 50.0}


@pytest.mark.parametrize("script", ["array.sh", "submit.sh"])
def test_slurm_scripts_are_valid_bash(script):
    subprocess.run(["bash", "-n", str(ROOT / "slurm" / script)], check=True)


def test_receipts_record_no_absolute_paths_in_prepared_inputs(tmp_path):
    args = arguments(tmp_path, models=["rosettafold3", "mol-1", "bioemu2", "opendde"])
    prepare(args)
    for path in Path(args.output, "jobs").rglob("*"):
        if path.is_file():
            assert str(tmp_path) not in path.read_text()
    assert np.all(
        [read_json(p)["samples"] == 1 for p in Path(args.output).rglob("job.json")]
    )


def test_array_chunks_stay_below_the_array_size_limit():
    assert compress([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"
    assert array_chunks(range(2500), 1000) == [
        (0, "0-999"),
        (1000, "0-999"),
        (2000, "0-499"),
    ]
    assert array_chunks([3, 999, 1000, 1500], 1000) == [(0, "3,999"), (1000, "0,500")]


def test_incomplete_selection_and_submit_dry_run(tmp_path, capsys):
    args = arguments(tmp_path, models=["rosettafold3", "protenix-v1", "chai-1"])
    prepare(args)
    capsys.readouterr()
    manifest = read_json(args.output / "manifest.json")
    done = [
        path
        for path, model in zip(manifest["jobs"], manifest["job_models"])
        if model == "rosettafold3"
    ][0]
    write_json((args.output / done).with_name("complete.json"), {})
    runtime = tmp_path / "missing.yaml"
    run(
        run_args(
            args.output, runtime, model=["rosettafold3"], count=True, incomplete=True
        )
    )
    assert capsys.readouterr().out.split() == ["1"]
    run(
        run_args(
            args.output,
            runtime,
            model=["rosettafold3"],
            array_chunks=1,
            incomplete=True,
        )
    )
    assert capsys.readouterr().out.splitlines() == ["1\t0"]
    if shutil.which("uv") is None:
        pytest.skip("uv is required for the submission helper")
    result = subprocess.run(
        ["bash", str(ROOT / "slurm/submit.sh"), str(args.output), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "RGI_BENCH_ARRAY_CHUNK": "1"},
    )
    lines = [line.replace("\\", "") for line in result.stdout.splitlines()]
    assert len(lines) == 6
    sm89 = [line for line in lines if "protenix-v1" in line]
    assert len(sm89) == 2 and all("-p q1,q3,af3" in line for line in sm89)
    assert "RGI_BENCH_TASK_OFFSET=1" in sm89[1]
    assert "--dependency=afterany:JOB_OF_OFFSET_0" in sm89[1]
    assert all("--array=0%3" in line for line in sm89)
    assert sum("--array=0%5" in line and "rosettafold3" in line for line in lines) == 2
    assert sum("--array=0%1" in line and "-p q4,maxq" in line for line in lines) == 2
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "slurm/submit.sh"),
            str(args.output),
            "-m",
            "rosettafold3 chai-1",
            "-s",
            "--min-protein-length 100",
            "--large-memory",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gpu, chai = [line.replace("\\", "") for line in result.stdout.splitlines()]
    assert "-p maxq" in gpu and "--array=0-1%5" in gpu
    assert "-p maxq" in chai and "--array=0-1%1" in chai
    assert gpu.rstrip().endswith("rosettafold3 --min-protein-length 100")
    assert chai.rstrip().endswith("chai-1 --min-protein-length 100")
    result = subprocess.run(
        ["bash", str(ROOT / "slurm/submit.sh"), str(args.output), "-m", "nope"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "Unknown model" in result.stderr


def write_systems(root, systems):
    root.mkdir()
    rows = ["id,smiles,msa,sdf,receptor"]
    for name, sequence, smiles in systems:
        (root / f"{name}.a3m").write_text(f">query\n{sequence}\n")
        (root / f"{name}.sdf").write_text("placeholder")
        (root / f"{name}.pdb").write_text("placeholder")
        rows.append(f"{name},{smiles},{name}.a3m,{name}.sdf,{name}.pdb")
    (root / "index.csv").write_text("\n".join(rows) + "\n")


def test_size_limits_select_systems_at_preparation_and_execution(
    tmp_path, monkeypatch, capsys
):
    calls = []

    def fake_fetch(root, limit):
        calls.append(limit)
        write_systems(
            root,
            [
                ("small", "AG", SMILES),
                ("long", "AGAGAG", SMILES),
                ("heavy", "AG", "CCCCCCCCCCCC"),
            ],
        )

    monkeypatch.setattr("fetch.conformer", fake_fetch)
    args = arguments(
        tmp_path,
        "conformer",
        single_sequence=False,
        models=["rosettafold3"],
        arms=["off"],
        max_protein_length=4,
        limit=None,
    )
    prepare(args)
    capsys.readouterr()
    assert calls == [None]
    manifest = read_json(args.output / "manifest.json")
    jobs = [read_json(args.output / path) for path in manifest["jobs"]]
    assert {job["system"] for job in jobs} == {"small", "heavy"}
    assert manifest["selection"] == {"max_protein_length": 4}
    assert manifest["job_sizes"] == [[2, 6], [2, 12]]
    runtime = tmp_path / "missing.yaml"
    run(run_args(args.output, runtime, count=True, max_ligand_atoms=6))
    assert capsys.readouterr().out.split() == ["1"]
    del manifest["job_sizes"]
    write_json(args.output / "manifest.json", manifest)
    run(run_args(args.output, runtime, count=True, min_ligand_atoms=7))
    assert capsys.readouterr().out.split() == ["1"]
    run(run_args(args.output, runtime, count=True, min_protein_length=3))
    assert capsys.readouterr().out.split() == ["0"]
    with pytest.raises(ValueError, match="size limits"):
        prepare(
            arguments(
                tmp_path,
                models=["rosettafold3"],
                max_protein_length=10,
                output=tmp_path / "protein",
            )
        )


def test_probe_records_the_imported_engine_source():
    versions = provenance()
    assert Path(versions["rgi_toolkit_source"]).name == "rgi_toolkit"
    assert "rgi_toolkit_commit" in versions


def test_private_directories_refuse_links_and_tighten_modes(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    (tmp_path / "link").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        private_directory(tmp_path / "link")
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o777)
    shared.chmod(0o777)
    assert private_directory(shared) == shared
    assert shared.stat().st_mode & 0o777 == 0o700
    assert private_directory(tmp_path / "new/cache").stat().st_mode & 0o077 == 0


def test_scratch_and_cache_must_not_be_links(tmp_path):
    from run import cache_environment, stage

    target = tmp_path / "target"
    target.mkdir()
    (tmp_path / "scratch").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        stage(tmp_path / "run", [], "toy", tmp_path / "scratch")
    args = run_args(tmp_path, tmp_path / "runtime.yaml", cache_dir=tmp_path / "scratch")
    with pytest.raises(ValueError, match="symbolic link"):
        cache_environment(args)


def test_runs_require_one_engine_source_for_every_model(tmp_path, monkeypatch):
    check_engine(tmp_path, "rosettafold3", ENGINE)
    assert read_json(tmp_path / "engine.json")["model"] == "rosettafold3"
    check_engine(tmp_path, "bioemu2", dict(ENGINE))
    with pytest.raises(ValueError, match="bioemu2 imports rgi_toolkit from /copy"):
        check_engine(
            tmp_path, "bioemu2", {**ENGINE, "rgi_toolkit_source": "/copy/rgi_toolkit"}
        )
    with pytest.raises(ValueError, match="dirty"):
        check_engine(tmp_path, "mol-1", {**ENGINE, "rgi_toolkit_dirty": True})
    with pytest.raises(ValueError, match="does not import"):
        check_engine(tmp_path, "mol-1", {"python": "3.12"})

    sources = {"rosettafold3": ENGINE, "mol-1": {**ENGINE, "rgi_toolkit_commit": "def"}}
    monkeypatch.setattr(
        "run.probe", lambda command, env: sources[env["MODEL_UNDER_TEST"]]
    )
    monkeypatch.setattr(
        "run.runtime_for",
        lambda config, model, directory: {
            "python": "python",
            "env": {"MODEL_UNDER_TEST": model},
        },
    )
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    with pytest.raises(ValueError, match="different"):
        check_engines(fresh, ["rosettafold3", "mol-1"], {}, tmp_path)
    assert not (fresh / "engine.json").exists()
    assert set(check_engines(fresh, ["rosettafold3"], {}, tmp_path)) == {"rosettafold3"}


def test_frozen_engine_runtime_example_covers_every_checkout(tmp_path, monkeypatch):
    example = ROOT / "runtime.local.example.yaml"
    config = yaml.safe_load(example.read_text())
    assert {entry["checkout"] for entry in MODELS.values()} <= set(config)
    for name in (
        "BOLTZ_PYTHON",
        "PROTENIX_PYTHON",
        "ALPHAFOLD3_PYTHON",
        "CHAI_PYTHON",
        "OPENFOLD3_PYTHON",
        "ESMFOLD2_PYTHON",
        "OPENDDE_PYTHON",
        "ROSETTAFOLD3_PYTHON",
        "BIOEMU2_PYTHON",
        "MOL1_PYTHON",
        "INTELLIFOLD_PYTHON",
    ):
        monkeypatch.setenv(name, str(tmp_path / "python"))
    (tmp_path / "python").touch()
    for name in ("PROTENIX_ROOT", "ALPHAFOLD3_ROOT"):
        monkeypatch.setenv(name, str(tmp_path))
    (tmp_path / "runner").mkdir()
    (tmp_path / "runner/inference.py").touch()
    (tmp_path / "run_alphafold.py").touch()
    for name in ("ALPHAFOLD3_MODEL_DIR", "INTELLIFOLD_MODEL_DIR"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("RGI_ENGINE_SRC", "/frozen/src")
    for model in MODELS:
        runtime = runtime_for(config, model, ROOT)
        assert runtime["env"]["PYTHONPATH"] == "/frozen/src"
    monkeypatch.delenv("RGI_ENGINE_SRC")
    with pytest.raises(ValueError, match="RGI_ENGINE_SRC"):
        runtime_for(config, "rosettafold3", ROOT)
