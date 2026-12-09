# RGI benchmarks

Five protocols, single-system demonstrations of the remaining restraint types,
thirteen RGI-enabled model variants from eleven predictor checkouts, matched
comparison arms, and structural evaluation. Results, figures,
and manuscript exports identify models by the variant identifiers below.

| Protocol | System | Measurements |
|---|---|---|
| `conformer` | PLINDER cis/trans 209 | Seven ligand geometry/stereo metrics, six clash metrics, PoseBusters suite, pLDDT/pTM |
| `distance` | QBP | Domain centroid distance, two reference TM-scores, protein quality |
| `angle` | ADK | NMP–CORE–LID centroid angle, two reference TM-scores, protein quality |
| `rmsd` | QBP | RMSD on 220 common Cα atoms, two reference TM-scores, protein quality |
| `custom` | DgoT | Cytoplasmic minus periplasmic centroid distance, two reference TM-scores, protein quality |

Every protocol also records wall time and peak GPU memory per prediction job.

## Installation

Use Python 3.12+ and [uv](https://docs.astral.sh/uv/). From this directory:

```bash
uv sync --frozen
```

This installs the parent RGI-toolkit checkout, RDKit, gemmi, PoseBusters, and
Matplotlib. Predictor environments and weights are separate; use the
`rgi-integration` branches of the `*_restr` checkouts, following the
[predictor integration guides](../docs/README.md). Plain upstream installations do not
provide the RGI hooks required by these benchmarks. ESMFold2 uses the
native model from `esm_restr`, as described in its [guide](../docs/esmfold2_restr.md).
On a cluster, run installation, preparation, tests, evaluation, and inference
on compute nodes; inference requires a compatible GPU.

[USalign](https://github.com/pylelab/USalign) needs a C++ compiler and `make`.
One local installation is:

```bash
mkdir -p tools
git clone https://github.com/pylelab/USalign.git tools/USalign
make -C tools/USalign
cp evaluation.yaml evaluation.local.yaml
# In evaluation.local.yaml, set: usalign: tools/USalign/USalign
./tools/USalign/USalign -h
```

Record the USalign revision used for a campaign. A package-manager alternative
is `conda install -c conda-forge -c bioconda usalign` in a separate tools environment;
its `USalign` executable must be on `PATH`.

For MolProbity, obtain Phenix from the [official download page](https://www.phenix-online.org/download).
The download requires the appropriate academic or industrial access. Follow the
[platform-specific installer instructions](https://phenix-online.org/version_docs/2.2-6161/install-setup-run.html);
for a current Linux/macOS command-line installer, `bash <downloaded-installer>.sh`
starts installation. This benchmark calls `phenix.molprobity`, which includes the
required validation programs. Set the installed environment script in the local
configuration, for example:

```yaml
usalign: tools/USalign/USalign
molprobity: phenix.molprobity
phenix_env: tools/phenix/phenix_env.sh
timeout: 300
```

Replace the example Phenix directory with the one selected during installation.
Paths in `evaluation.local.yaml` are relative to that file. Alternatively export
`PHENIX_ENV` to an existing environment script, or source that script so
`phenix.molprobity` is on `PATH`. Confirm it with `phenix.molprobity --help` in
the sourced shell. Phenix uses its own environment; do not install it into the
benchmark Python environment. Pass `--config evaluation.local.yaml` to evaluation.

## Quick start

With a sibling `boltz_restr` checkout and its environment already installed:

```bash
export BOLTZ_PYTHON=../../boltz_restr/.venv/bin/python
uv run python prepare.py conformer --models boltz2 --limit 1 --output runs/conformer-small
uv run python run.py runs/conformer-small --dry-run
uv run python run.py runs/conformer-small
uv run python evaluate.py runs/conformer-small
```

`prepare.py conformer` downloads
[`wasarou/plinder-cistrans-209`](https://huggingface.co/datasets/wasarou/plinder-cistrans-209)
from `main` for each new run and caches files locally, preserving dataset order.
Pocket-fit references are fetched from the public PLINDER `2024-06/v2` release.
Only the requested receptor and its matching ligand are read from each remote ZIP
using HTTP range requests. Pass `--receptor-root` to use an offline PLINDER systems
directory instead. Receptor and ligand coordinates must share the crystal frame;
evaluation verifies this against the matching PLINDER ligand before fitting.
`--limit 1` fetches one system; omit it for all 209. No private dataset, token,
or original PLINDER installation is required. `--dataset` changes the cache;
`--index` accepts an existing CSV with `id,smiles,msa,sdf` and relative paths.
Optional `receptor,reference_ligand` columns provide local pose references;
otherwise references are fetched for the PLINDER system ID. Custom system IDs
require a `receptor` column in the same coordinate frame as `sdf`.
Prepared runs include these files and their SHA-256 checksums.

## Model variants

Boltz-1/Boltz-2 share `boltz_restr` and Protenix v1/v2 share `protenix_restr`.
Pass variant identifiers to `--models`. The checkout names used by earlier
manifests (`boltz_restr`, `protenix_restr`, `alphafold3_restr`, `chai-lab_restr`,
`openfold-3_restr`, `esm_restr`) are still accepted and map to `boltz2`,
`protenix-v2`, `alphafold3`, `chai-1`, `openfold-3`, and `esmfold2`.

| Variant | Checkout | Diffusion steps | Recycles | Precision | Native guidance (`g-only`) |
|---|---|---:|---:|---|---|
| `boltz2` | `boltz_restr` | 200 | 3 | BF16 mixed | Steering potentials (`--use_potentials`) |
| `boltz1` | `boltz_restr` | 200 | 3 | FP32 | Steering potentials (`--use_potentials`) |
| `protenix-v2` | `protenix_restr` | 200 | 10 | upstream default | TFG (`--sample_diffusion.guidance.enable true`) |
| `protenix-v1` | `protenix_restr` (`protenix_base_default_v1.0.0`) | 200 | 10 | upstream default | TFG (`--sample_diffusion.guidance.enable true`) |
| `alphafold3` | `alphafold3_restr` | 200 | 10 | upstream default | — |
| `chai-1` | `chai-lab_restr` | 200 | 3 | upstream default | — |
| `openfold-3` | `openfold-3_restr` | upstream default | upstream default | upstream default | — |
| `esmfold2` | `esm_restr` | 200 | 20 loops | upstream default | — |
| `opendde` | `OpenDDE_restr` | 200 | 4 | FP32 | TFG (`--use_tfg_guidance true`) |
| `rosettafold3` | `foundry_restr` | 50 | 10 | checkpoint default | — |
| `bioemu2` | `bioemu2_restr` | 200 (EDM, step scale 1.5) | 3 | BF16 mixed | `edm_gd` sampler preset |
| `mol-1` | `Mol-1_restr` | 200 | 20 | BF16 | — |
| `intellifold` | `IntelliFold_restr` | 200 | 10 | upstream default | Steering (20 gradient steps, weight scale 1.0) |

RoseTTAFold3 runs with `early_stopping_plddt_threshold=null` so that every requested
sample is written; its 50 schedule points give 49 denoising updates. OpenDDE uses
the cuEquivariance triangle kernels. BioEmu2 runs in structure mode through its
Python API, with trunk embeddings computed under seed 0, every sample of a job in
one batch, and no physicality filter. ESMFold2 uses maximum MSA depth 1024 and
column masking 0.1. AlphaFold3 and IntelliFold skip their data pipelines.

Guidance uses each predictor's upstream default parameters, which the manifest
records in full. Before a guided run, the predictor environment's defaults are
compared with the manifest for Boltz, Protenix, OpenDDE, and BioEmu2; a
difference stops the job.

## Protocol overrides

`prepare.py --set KEY=VALUE` changes a protocol setting for one run, for example
to compare activation windows. Dotted keys address nested settings, values are
parsed as YAML, and `null` removes a key. The overrides are stored in the run
manifest and in the run's `protocol.yaml`, which evaluation reads.

```bash
uv run python prepare.py conformer --models alphafold3 --arms rgi \
    --set restraints.conformer_restraints_config.start_sigma=null \
    --output runs/conformer-all-steps
```

## Comparison arms and sampling

| Arm | RGI | Native guidance | MSA |
|---|---|---|---|
| `off` / `vanilla` | No | No | Supplied full MSA |
| `ms` | No | No | Subsampled homolog rows |
| `rgi` | Yes | No | Supplied full MSA |
| `g-only` | No | Yes | Supplied full MSA |
| `rgi+g` | Yes | Yes | Supplied full MSA |

Conformer defaults to `off g-only rgi`, seed 0, and five diffusion samples per job
from one predictor process. Guidance arms run only for the seven variants with
native guidance. Use `--arms off g-only rgi rgi+g` to include the combination.
The same system, seed, and sample count are used across conformer arms. Native
guidance cannot be selected through runtime `args`. The conformer RGI protocol
uses bond, angle, chirality, cis/trans, and intermolecular van der Waals terms
(`vdw` mode `intermolecular`, scale 0.775) from sigma 1.0 with 100 CG iterations.

Protein defaults are `vanilla ms rgi` with one sample per job. RGI uses nine seeds
(0–8) for each of five targets, giving **45 predictions per model**. Vanilla uses 45
distinct prediction seeds (0–44). `ms` uses depths 16, 32, 64, 128, 256 × three
MSA seeds × three prediction seeds, also **45 predictions per model**. Depth counts
homologs, excluding the query; the query is always first. Sampling is without
replacement and capped by available homologs. The manifest jobs record requested
depth, actual retained row count, MSA seed, and prediction seed. The sampled files
are shared across models. Shallow inputs can yield identical subsets at large depths.

The `ms` arm uses one recycle for every model (`num_loops=1` for ESMFold2).
Other arms retain the model settings above.

Override with `--samples`, `--seeds`, `--msa-depths`, `--msa-seeds`, and
`--msa-prediction-seeds`. `--seeds` changes RGI/full-MSA arms only.
`--limit N` restricts targets (or conformer systems); MSA subsampling has no target.
`--min-protein-length`, `--max-protein-length`, `--min-ligand-atoms`, and
`--max-ligand-atoms` keep only systems with that many residues or ligand heavy
atoms; `--limit` then applies to the selected systems, and the manifest records
the limits under `selection`. With size limits, the full conformer dataset is
fetched before selection.

## Protein runs

Supply a common A3M whose query equals the protocol sequence. Keep generated
or downloaded MSAs under the ignored `data/` directory. Fetch evaluation references
before preparing any protein run:

```bash
uv run python fetch.py references
uv run python prepare.py distance --msa data/qbp.a3m --models boltz2 alphafold3 --output runs/distance
uv run python prepare.py angle --msa data/adk.a3m --models openfold-3 --output runs/angle
uv run python prepare.py custom --msa data/dgot.a3m --output runs/custom
uv run python prepare.py rmsd --msa data/qbp.a3m --output runs/rmsd
uv run python run.py runs/distance
uv run python evaluate.py runs/distance --config evaluation.local.yaml
```

`--single-sequence` replaces `--msa` for input/integration checks and defaults to
`vanilla rgi`. It is recorded as a different experiment and cannot use `ms`.

## Restraint-type demonstrations

`demos.py` covers the restraint types the five protocols do not measure. Each
demonstration in `protocols/demos.yaml` uses one entry of the ligand conformer dataset
and takes its target from that entry's crystal structure: a dihedral or improper angle
that corrects a ligand pose (PDB 1LLB, 6YIJ), an inverted stereocenter (8BVD), ligand
atoms restrained to pocket atoms or to a reference ligand (2Q9M), and a ligand centroid
moved into its pocket (4MKV). Ligand atoms are selected by their index in the SMILES
graph, and each model's own atom names are resolved when the inputs are written.

```bash
uv run python prepare.py conformer --models alphafold3 --output runs/conformer   # dataset cache
uv run python demos.py prepare --models alphafold3 --output runs/demos
uv run python run.py runs/demos
uv run python demos.py analyze runs/demos
```

The jobs run with the shared `run.py`, so `--array`, `--scratch`, and the Slurm
helpers apply unchanged. Every demonstration is prepared in three conditions: the
unrestrained prediction (`off`), the ligand conformer restraints alone (`rgi-t0`), and the
conformer restraints together with the demonstrated restraint (`rgi-t1`, and `rgi-t2` for
the second variant of the ligand-pose demonstration). `demos.py analyze` writes the
restrained quantity and the ligand RMSD to the crystal pose for every prediction.

The two demonstrations that place a ligand -- the ligand-pose (2Q9M) and pocket (4MKV)
examples -- also state the binding site they restrain as a site a predictor can be given
directly, in `conditioning:` of `protocols/demos.yaml`: the receptor residues lining the
crystal ligand, and, for the ligand-pose example, the crystal contact of each restrained
ligand atom. Boltz-2 and Chai-1 read such a site natively, so adding their conditioning
arms compares it with the restraints on one input:

```bash
uv run python demos.py prepare --models boltz2 chai-1 --arms off rgi cond cond-force \
    --demonstrations ligand-pose-dist ligand-pocket --output runs/demos-conditioning
```

`cond` gives the site to the predictor and carries no restraints; `cond-force` applies it
as the guidance potential of Boltz-2, which Chai-1 has no equivalent of and is skipped
for. `conditioning.py` writes the site in the form each predictor reads -- a `constraints`
block for Boltz-2 and a restraint table for Chai-1 -- and raises each bound to the lowest
value that predictor is trained on (4 A for Boltz-2, 6 A for a Chai-1 pocket restraint). A
Chai-1 restraint is defined between two residues and rejects an atom of a ligand chain, so
a site that names ligand atoms is given to Chai-1 as the pocket of their residues. For
every arm of these demonstrations, `demos.py analyze` additionally reports how many of the
contacts the prediction keeps within the bound the predictor was given.

`demos.py scan <conformer run>` lists the ligand poses of a finished conformer run whose
torsions or ring orientations differ from the crystal ligand, with the ligand RMSD that
turning each torsion back would give. The 1LLB and 6YIJ demonstrations were selected this
way. `demos.py examples` writes the inputs under `../examples`; BioEmu2 is skipped where
the selection names individual ligand atoms, because it assigns those names at run time.

## Predictor environments

`runtime.yaml` reads environment variables for selected models only. Alternatively,
copy it to ignored `runtime.local.yaml` and pass `--runtime runtime.local.yaml`.
Entries are keyed by checkout; an entry keyed by a variant identifier, such as
`boltz1`, is merged over its checkout entry. Interpreter/script/model-directory
paths are relative to that YAML file. The examples assume sibling checkouts.

| Checkout | Interpreter example | Other variables |
|---|---|---|
| `boltz_restr` | `BOLTZ_PYTHON=../../boltz_restr/.venv/bin/python` | — |
| `protenix_restr` | `PROTENIX_PYTHON=../../protenix_restr/.venv/bin/python` | `PROTENIX_ROOT=../../protenix_restr` |
| `alphafold3_restr` | `ALPHAFOLD3_PYTHON=../../alphafold3_restr/.venv/bin/python` | `ALPHAFOLD3_ROOT=../../alphafold3_restr`, `ALPHAFOLD3_MODEL_DIR` |
| `chai-lab_restr` | `CHAI_PYTHON=../../chai-lab_restr/.venv/bin/python` | — |
| `openfold-3_restr` | `OPENFOLD3_PYTHON=../../openfold-3_restr/.pixi/envs/openfold3-cuda12/bin/python` | Use the installed Pixi environment |
| `esm_restr` | `ESMFOLD2_PYTHON=../../esm_restr/.pixi/envs/default/bin/python` | Use the native model in the installed Pixi environment |
| `OpenDDE_restr` | `OPENDDE_PYTHON=../../OpenDDE_restr/.venv/bin/python` | Optional `OPENDDE_ROOT_DIR` |
| `foundry_restr` | `ROSETTAFOLD3_PYTHON=../../foundry_restr/.venv/bin/python` | Optional `RF3_CKPT_PATH` (default `rosettafold3`) |
| `bioemu2_restr` | `BIOEMU2_PYTHON=../../bioemu2_restr/.venv/bin/python` | Optional `BIOEMU2_EMBEDS_CACHE` |
| `Mol-1_restr` | `MOL1_PYTHON=../../Mol-1_restr/.venv/bin/python` | Optional `MOL_ROOT_DIR` |
| `IntelliFold_restr` | `INTELLIFOLD_PYTHON=../../IntelliFold_restr/.venv/bin/python` | `INTELLIFOLD_MODEL_DIR` |

Optional variables are inherited from the calling environment and recorded in each
job receipt.

Predictor environments may install the RGI engine differently: as an editable
checkout or as a fixed copy. To make every model import one frozen engine, copy
`runtime.local.example.yaml` to `runtime.local.yaml`, set `RGI_ENGINE_SRC` to the
`src` directory of a fixed RGI-toolkit checkout, for example a Git worktree at the
campaign commit, and pass `--runtime runtime.local.yaml`. Its `env` entry sets
`PYTHONPATH` for every model, which takes precedence over installed copies. Check
the result before submitting:

```bash
uv run python run.py runs/conformer --runtime runtime.local.yaml --check-engines
```

`--check-engines` probes each model of the run and fails unless all import
`rgi_toolkit` from the same directory, commit, and modification state. During
execution, the first probe writes these to `RUN/engine.json`, and any model that
imports a different engine fails before inference. Native CLI `args` and `env` are optional entries per model. Paths
inside extra CLI arguments are interpreted from the job directory; for IntelliFold
they are passed to its AlphaFold3 engine. JAX variants run with
`XLA_PYTHON_CLIENT_PREALLOCATE=false`, so their peak memory reflects use rather
than the preallocated pool.

All models consume the prepared MSA; none switches to an MSA server or a sequence
search. Paired-MSA paths are omitted for OpenDDE and Mol-1 because an empty path
starts a search. OpenDDE, Mol-1, and RoseTTAFold3 receive absolute MSA paths through
`input.resolved.json`, written next to the prepared input at run time. Chai
verifies the query after A3M-to-parquet conversion. A fresh process is used per
job; recorded time includes startup and compilation.

## Running jobs

Repeat `run.py` to verify and skip completed jobs. Changes to conditions,
software, or runtime settings require a new run directory. `--task N --retry`
replaces only that task's outputs; `--retry-incomplete` replaces outputs only of
jobs without a receipt. Tasks are zero-based after optional `--model` filtering
(one or more variants) and the size options above, which select jobs of an
existing run by its recorded residue and ligand heavy-atom counts; without
`--task`, jobs execute sequentially. `--count`
prints the number of selected jobs (with `--incomplete`, those without a receipt),
and `--list-models` the run's variants. The software record compared across jobs
includes predictor package versions and the source directory, Git commit, and
modification state of the RGI engine imported by the predictor environment.

A job succeeds only when every requested sample is present and valid: finite
coordinates, the full chain-A Cα sequence, ligand heavy atoms, and nonzero
requested RGI restraint counts in the setup log. Each sample is then copied to
`prediction_<i>.cif` with its paired confidence file (`confidence_<i>.json` or
`.npz`), and the receipt `complete.json` records their SHA-256 hashes.
OpenFold-3 numbers its samples from 1; they are renumbered from 0.

`--scratch DIR` runs each job in a node-local copy of its inputs below `DIR`. The
run's `data/` directory is linked, not copied. After validation, only sample
structures, confidence files, logs, runtime and software records, ligand
atom-name and guidance records, and the receipt are copied back; the raw predictor
output stays in scratch and is deleted. The log is copied back after failures too.
`--cache-dir DIR` (default `DIR/cache` below scratch) places the JAX, TorchInductor,
Triton, Torch-extension, and CUDA compilation caches on the node. Model weights stay
in their configured locations.

### Runtime cost

Each receipt records the job's wall time from process start to exit and the
peak GPU memory of the predictor's process tree, also written to `resources.json`.
GPU memory is the sum of `nvidia-smi --query-compute-apps` `used_memory` over the
process and its descendants, polled every 0.5 s. It is the memory the driver
reports for the processes, so it includes framework caches and reserved pools,
and short peaks between polls can be missed. Missing `nvidia-smi` or unavailable
per-process values are recorded as unavailable, never as zero. Wall time and peak
memory are job measurements: the five conformer samples share one value, and
summaries count each job once. `seconds_per_sample` divides the job time by its
sample count.

### Slurm arrays

`slurm/submit.sh RUN` submits one array per model class, with one task per job:

```bash
slurm/submit.sh runs/conformer --dry-run            # print the sbatch commands
slurm/submit.sh runs/conformer -m "rosettafold3 mol-1" -t 2  # selected variants, 2 tasks at a time
slurm/submit.sh runs/conformer --incomplete         # only jobs without a receipt
slurm/submit.sh runs/conformer -s "--max-protein-length 700"  # size-selected jobs
slurm/submit.sh runs/conformer --incomplete --large-memory    # memory reruns
```

Partition lists and the number of concurrently running tasks are site defaults
set per class:

| Class | Variants | Partitions (variable) | Tasks (variable) | Reason |
|---|---|---|---|---|
| `sm89` | `protenix-v2`, `protenix-v1`, `opendde`, `openfold-3` | `q1,q3,af3` (`RGI_BENCH_SM89_PARTITIONS`) | 3 (`RGI_BENCH_SM89_THROTTLE`) | Protenix silently returns non-finite coordinates on Blackwell GPUs; the OpenDDE environment is validated on SM 8.9; the OpenFold-3 environment lacks the Blackwell ptxas used by its Triton kernels |
| `chai` | `chai-1` | `q4,maxq` (`RGI_BENCH_CHAI_PARTITIONS`) | 1 (`RGI_BENCH_CHAI_THROTTLE`) | Some conformer systems need more than 24 GiB |
| `esm` | `esmfold2` | `maxq` (`RGI_BENCH_ESM_PARTITIONS`) | 1 (`RGI_BENCH_ESM_THROTTLE`) | 20-loop inference of large systems needs more than 32 GiB |
| `gpu` | all others | `q1,q3,af3,q4,maxq` (`RGI_BENCH_GPU_PARTITIONS`) | 5 (`RGI_BENCH_GPU_THROTTLE`) | — |

The defaults run at most 10 tasks at once; `-t` sets one value for every class.
`--large-memory` uses `RGI_BENCH_LARGE_PARTITIONS` (default `maxq`) for every
class, for reruns after out-of-memory failures; `-p` sets one list directly.
Size options given with `-s` select the counted and submitted jobs consistently.
Arrays are split into chunks of `RGI_BENCH_ARRAY_CHUNK` tasks (default 1000, below
Slurm's default `MaxArraySize` of 1001); the chunks of one class run one after
another through `afterany` dependencies, so the throttle bounds the class.
`--incomplete` submits only jobs without a receipt and passes `--retry-incomplete`
to them. Extra `sbatch` options can be given in `RGI_BENCH_SBATCH_ARGS`, and
`run.py` options after `--`.

Each task runs `run.py RUN --model ... --task N --scratch ...` through
`slurm/array.sh`. Its scratch directory is a new `mktemp -d` directory below
`${RGI_BENCH_SCRATCH:-${TMPDIR:-/tmp}/$USER}` and is removed on exit; compilation
caches stay in `RGI_BENCH_CACHE` (default `rgi-bench-cache` in the same directory).
The scratch root and cache must be directories owned by the user and not symbolic
links; they are created with mode 700. `run.py` applies the same checks to
`--scratch` and `--cache-dir`. Logs go to `RUN/logs/`.

## Evaluation and reports

USalign compares chain A against both references, normalized by the reference
length (`Structure_1`): QBP open/closed (1GGG/1WDN), ADK open/closed (4AKE/1AKE),
and DgoT outward/inward (6E9O/6E9N). The reference definitions are frozen in each run.

Protein quality includes MolProbity score, clashscore, Ramachandran favored and
outliers, rotamer outliers, C-beta deviations, bond RMSD, and angle RMSD.
BioEmu2 writes zero occupancy for every atom; for MolProbity only, such all-zero
placeholders are set to one and the row records `molprobity_occupancy_reset`.
pLDDT is the atom-mean CIF B-factor (0–100; RoseTTAFold3's 0–1 values are scaled). pTM
is read from each sample's paired confidence file. BioEmu2 reports neither, and
its confidence groups are marked `unavailable`.

The six ligand clash columns are `clash_ok`, `clash_rel`, `clash_min`,
`iclash_ok`, `iclash_rel`, and `iclash_vdw_rel`. PoseBusters uses 0.75 times the
VdW radius sum for protein-ligand clashes and 0.70 times RDKit's distance-geometry
lower bound for internal clashes. The separate internal VdW ratio excludes
1–2 and 1–3 pairs, retaining 1–4 pairs. Pass booleans are true when no clash is
found. No eligible internal pairs or stereocenters gives a blank, not a pass.

`ligand_rmsd_A` is the receptor-aligned ligand pose RMSD: fit sequence-paired
receptor C-alpha atoms within 10 Å of any crystal ligand heavy atom, apply that
transform to the predicted ligand, and minimize over symmetry-equivalent atom
maps without fitting the ligand again. The sequence alignment uses global mode,
match/mismatch scores 1/0, gap opening/extension scores -10/-0.5, and free end gaps.
At least three non-collinear paired pocket atoms are required. Missing pose metadata
or an unmeasurable fit leave pose RMSD unavailable and preserve the other metrics.
`ligand_fit_rmsd_A` is the separate ligand-aligned geometry diagnostic.
`ligand_rmsd_lt2` is `ligand_rmsd_A < 2`.

### PoseBusters

Every conformer sample is also checked with the PoseBusters 0.6 `redock` tests in
`posebusters_valid.yaml`. The predicted ligand (input graph, stereochemistry
reassigned from its predicted coordinates) is tested against the crystal ligand
and the predicted protein. The protein-ligand clash cutoff is PoseBusters'
default 0.75. One pass flag per test is reported:

| Column | Test |
|---|---|
| `pb_mol_pred_loaded`, `pb_mol_true_loaded`, `pb_mol_cond_loaded` | Predicted ligand, crystal ligand, and protein loaded |
| `pb_sanitization` | RDKit sanitization |
| `pb_inchi_convertible` | InChI conversion |
| `pb_all_atoms_connected` | Single connected ligand |
| `pb_no_radicals` | No radicals |
| `pb_molecular_formula`, `pb_molecular_bonds` | Formula and bonds identical to the crystal ligand |
| `pb_double_bond_stereochemistry`, `pb_tetrahedral_chirality` | E/Z and R/S identical to the crystal ligand |
| `pb_bond_lengths`, `pb_bond_angles`, `pb_internal_steric_clash` | Distance-geometry bounds |
| `pb_aromatic_ring_flatness`, `pb_non_aromatic_ring_non_flatness`, `pb_double_bond_flatness` | Planarity checks |
| `pb_internal_energy` | Energy ratio to a conformer ensemble at most 100 |
| `pb_protein_ligand_maximum_distance` | Ligand within 5 Å of the protein |
| `pb_minimum_distance_to_protein`, `pb_minimum_distance_to_organic_cofactors`, `pb_minimum_distance_to_inorganic_cofactors`, `pb_minimum_distance_to_waters` | No intermolecular clashes |
| `pb_volume_overlap_with_protein`, `pb_volume_overlap_with_organic_cofactors`, `pb_volume_overlap_with_inorganic_cofactors`, `pb_volume_overlap_with_waters` | Volume overlap limits |

`pb_valid` is true when every test passes, false when any test fails, and blank
when no test fails but one could not be evaluated. PoseBusters' own RMSD test is
excluded because it compares coordinates without the pocket fit; instead
`pb_valid_rmsd_lt2` is `pb_valid` AND `ligand_rmsd_lt2`, blank unless determined.
`--skip-posebusters` omits the suite.

### Results

External failures, missing confidence, and parse errors are explicit per-group
errors. Other successful metrics are retained, and incomplete evaluation exits
nonzero. `--skip-usalign`, `--skip-molprobity`, `--skip-clashes`,
`--skip-confidence`, and `--skip-posebusters` explicitly omit groups and record
that choice in provenance. MolProbity runs in an isolated directory with a
timeout. Its excessive-bond recovery attempt, when needed, is recorded in the
result row. `--workers N` evaluates jobs in N processes.

`results.csv` has one row per diffusion sample (`sample` column). `entries.csv`
aggregates the samples of each job: the mean of each numeric metric, and for each
pass flag the fraction of passing samples (`_rate`) and whether any sample passed
(`_any`). `summary.csv` reports per-sample statistics and, for pass flags, the
fraction of jobs with any passing sample (`_entry_any_rate`). No sample is
selected by confidence.

```text
runs/<name>/
  manifest.json          # Ordered jobs, models, settings, guidance, samples
  protocol.yaml          # Frozen conditions and reference states
  data/                  # Shared MSAs, ligand SDFs, references
  jobs/<id>/             # Inputs, prediction_<i>.cif, confidence_<i>.*, receipt, logs
  logs/                  # Slurm task logs
  results.csv            # Per-sample values, group statuses, and errors
  entries.csv            # Per-job aggregation over samples
  summary.csv            # Per-target N, missing counts, mean, median, SD, pass rates
  evaluation.json        # Versions, Git revision, counts, skipped groups
  report/
    report.md            # Comparison tables and figures
    comparison.csv       # Per-model/arm mean, median, N, pass rates
    figures/             # PNG and PDF comparisons, state maps, target-vs-achieved
```

Evaluation generates reports automatically; use `--no-report` to omit plotting.
Rebuild figures or export selected evaluated protocols for a manuscript:

```bash
uv run python report.py runs/distance
uv run python manuscript.py runs/distance runs/angle runs/conformer-small --output reports/manuscript
```

The manuscript bundle contains portable source CSVs, frozen protocols, provenance,
and available PNG/PDF figures. Filenames and method columns use variant
identifiers. Native guidance and RGI+guidance stay separate. A bundle records
exactly the protocols/models exported; it does not silently supply additional
paper experiments.

Runs prepared before variant identifiers and multiple samples (manifest version 1,
a single `prediction.cif` per job) remain readable by `evaluate.py`, which maps
their checkout names to variants. Their runtime records differ from the current
runner, so `run.py` does not resume them.

## Development

```bash
uv sync --frozen --group dev
uv run pytest -q
uv run ruff check .
```

Conformer references use RGI ETKDGv3/UFF preparation and stereo validation.
E/Z preservation compares the input graph's CIP labels with labels assigned by
RDKit from the predicted 3D conformer. `evaluation.json` records the method.
Ligands without eligible E/Z sites remain unscored.

Ligand atoms are mapped from the input graph by predictor atom names. BioEmu2
names are recorded from its source chemistry during the run (`ligand_atoms.json`).

Existing runs prepared before pose references were added must be prepared again
in a new directory to include the reference files. Existing predictions can be
reused; updating the evaluation does not require new inference.
Inputs, downloads, predictions, reports, local settings, and external tools are ignored.
