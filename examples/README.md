# rgi_toolkit RGI examples

Examples of distance, angle, RMSD, custom, ligand-dissociation, ligand-conformer, and
single-ligand restraints. Inputs are organized as `<type>/<tool>/`, with a `run.sh` for
each model. Each input includes its restraint settings inline. Each example type
contains one setting per model.

| Directory | System | Representative restraint |
|---|---|---|
| `distance/` | QBP, 226 residues | Interdomain centroid distance of 25.0 Å |
| `angle/` | ADK, 214 residues | NMP–CORE–LID centroid angle of 72.85° |
| `rmsd/` | QBP | Open/closed reference RMSD targets of 2.65/2.65 Å on 220 common Cα atoms |
| `custom/dist-diff/` | DgoT, 419 residues | ΔD = D_in − D_out = 0.8 Å |
| `ligand-dissociation/` | MDM2–p53 | Chain-centroid distance of 30.0 Å |
| `conformer/` | QBP with L-glutamine | Ligand bond, angle, chirality, and VdW restraints |
| `ligand-pose-dist/` | PDB 2Q9M | Four ligand–protein atom distances within 0.5 Å above their crystal values |
| `ligand-pocket/` | PDB 4MKV | Ligand centroid to pocket Cα centroid within 1.0 Å above its crystal value |

The eleven predictors covered here are `boltz-2`, `protenix-v2`, `alphafold3`,
`openfold-3`, `chai`, `esmfold2`, `opendde`, `rosettafold3`, `bioemu2`, `mol1`, and `intellifold`.

## Run

```bash
bash examples/distance/boltz-2/run.sh
bash examples/distance/rosettafold3/run.sh
bash examples/distance/bioemu2/run.sh

# ESMFold2 requires the full ColabFold A3M for the selected protein.
MSA_A3M=inputs/qbp.a3m bash examples/rmsd/esmfold2/run.sh
```

Run these commands from the RGI-toolkit checkout on a GPU compute node. Each
runner locates the matching predictor fork as a sibling of `RGI-toolkit/` and
uses its existing venv or Pixi environment. See [the integration guides](../docs/)
for installation. Protenix-v2 is selected explicitly and requires a supported
sm_89 GPU in this integration. The RoseTTAFold3 runners read the checkpoint from
the location that `rf3` searches by default; set `RF3_CKPT_PATH` when the weights
are installed elsewhere.

All runners request one diffusion sample. OpenFold3 and Chai also request one
model/trunk sample. The restraint minimizer is CG with the default strong-Wolfe
line search and `gtol=1e-5`; `max_iter` is 1000 for RMSD and ligand
dissociation, and 100 otherwise. RoseTTAFold3 uses 50 diffusion steps; BioEmu2 uses
200 EDM steps with structure conditioning.

## Restraint settings

Distance, angle, and custom restraints use `start_sigma=99999999` and remain
active through the final diffusion step. Example target grids are
25.00, 26.02, 27.05, 28.08, and 29.10 Å for distance, and 60.90, 66.88,
72.85, 78.82, and 84.80° for angle.

RMSD uses two simultaneous harmonic restraints with `pairing: align`,
`start_sigma=99999999`, and `stop_sigma=1.5`. The five (open, closed) target pairs
are (0, 5.3), (1.325, 3.975), (2.65, 2.65), (3.975, 1.325), and (5.3, 0) Å.
Both fitting and RMSD calculation use these chain-A Cα selections:

| Coordinates | Per-chain residue ordinals |
|---|---|
| Prediction | 5–224 |
| 1GGG, open reference | 1–220 |
| 1WDN, closed reference | 2–221 |

The two entries therefore use the same 220 corresponding atoms. The runners download
the two reference CIFs from RCSB when needed; downloaded files are ignored.

For DgoT, D_in = distance(A, B) is the cytoplasmic domain-centroid distance and
D_out = distance(C, D) is the periplasmic distance. The harmonic custom loss is
`((distance(A, B) - distance(C, D)) - 0.8)**2`. Example ΔD targets are −4.3,
−1.75, 0.8, 3.35, and 5.9 Å. Group D excludes query residues 251–258 and 263–264,
which are absent from the outward-occluded reference 6E9O. The query spans native
residues 27–445; selections always use query-local, per-chain residue ordinals.

## MSA inputs

For comparisons across predictors, use the same full ColabFold A3M for each
protein. Reproducing a prediction also requires the same model checkpoint and
seed.

Boltz-2, Protenix-v2, OpenFold3, Chai, BioEmu2, and Mol-1 use an MSA server.
RoseTTAFold3 uses the supplied sequence;
add `msa_paths` to its input to provide alignments. AlphaFold3 uses its
local data pipeline and requires `MODEL_DIR` and `DB_DIR`. IntelliFold also uses
the local pipeline and requires `DB_DIR`; its v2 weights download automatically
into `MODEL_DIR`. Set `RUN_DATA_PIPELINE=false` for inputs carrying MSAs and
templates. ESMFold2 reads the full
A3M from `MSA_A3M` for single-chain examples, or `MSA_A3M_A` and `MSA_A3M_B`
for ligand dissociation. It checks each query against the example sequence and uses
`msa_max_depth=1024` and `msa_column_mask_rate=0.1`, with 20 recurrent
loops and 200 diffusion steps. It does not fall back to a single-sequence input.

To reuse a precomputed MSA, provide it through the predictor's native input:

| Predictor | Precomputed MSA input |
|---|---|
| Boltz-2 | Protein `msa` field; omit `--use_msa_server` |
| Protenix-v2 / Mol-1 | Protein-chain `unpairedMsaPath` |
| AlphaFold3 | Protein `unpairedMsaPath`, `pairedMsa: ""`, and `templates: []`; use `--run_data_pipeline=False` |
| IntelliFold | The same AF3 fields; set `RUN_DATA_PIPELINE=false` in the example runner |
| OpenFold3 | Chain `main_msa_file_paths`; use `--use-msa-server false` |
| Chai | Aligned Parquet files through `--msa-directory`; omit `--use-msa-server` |
| ESMFold2 | `MSA_A3M`, or `MSA_A3M_A` / `MSA_A3M_B` for ligand dissociation |
| RoseTTAFold3 | Job-level `msa_paths` mapping from chain IDs to A3M paths |
| BioEmu2 | `get_msa(system, {chain_id: Path(...)})` passed to `EmuSession` |

OpenDDE disables template searches in all example types. It also disables external MSA
searches, except in the ligand examples (`conformer/`, `ligand-pose-dist/`, and
`ligand-pocket/`).

The ligand-dissociation inputs set a 30.0 Å distance between the centroids of
`chain A` (MDM2) and `chain B` (p53). Run them like the other examples:

```bash
bash examples/ligand-dissociation/boltz-2/run.sh
bash examples/ligand-dissociation/bioemu2/run.sh
MSA_A3M_A=inputs/mdm2_p53.a3m MSA_A3M_B=inputs/p53.a3m \
    bash examples/ligand-dissociation/esmfold2/run.sh
```

ESMFold2 requires a full A3M for each chain. MSA paths are resolved from the
calling directory, and each query must match its chain. Each dissociation
runner accepts an optional input path and defaults to its `mdm2_p53_30.00`
configuration.

## Ligand conformer

`conformer/` predicts QBP with L-glutamine, given to every predictor as the SMILES
`N[C@@H](CCC(N)=O)C(O)=O`, and restrains only the ligand geometry. The settings are those
of the conformer benchmark protocol, `benchmark/protocols/conformer.yaml`: bond, angle,
chirality, and cis/trans terms of weight 1 with UFF-relaxed targets, intermolecular VdW
with `scale: 0.775`, and `start_sigma: 1.0`. No atom selection is used, so the predictors'
different ligand atom names do not matter. Like the single-ligand demonstrations, the
runners request an MSA:

```bash
bash examples/conformer/boltz-2/run.sh
MSA_A3M=inputs/qbp.a3m bash examples/conformer/esmfold2/run.sh
```

The setup log should report `bonds=9 angles=11 chirals=1 cistrans=0` for the ligand,
and VdW for its ten heavy atoms against the protein (`vdw=10lig/1762bg` with Boltz-2).
Glutamine has no acyclic C=C bond, so `cistrans=0` is expected; the term is kept so the
same settings apply to other ligands.

The ligand's `conformer_restraints: true` alone is enough: without
`conformer_restraints_config`, or without `restraints_config` at all, the ligand receives
the defaults of an empty block, and setup prints `conformer restraints enabled by ligand
opt-in` with the same counts. These defaults differ from the example settings: they are
active from the first diffusion step (`start_sigma` is unbounded). For Chai, the minimal
sidecar contains only `conformer_restraints: {B: true}`. The control is therefore a copy of
the input with `conformer_restraints: false` on the ligand. For Chai, remove the
`conformer_restraints` map from the sidecar. For ESMFold2, set the flag in the JSON ligand
entry.

These inputs were written once with the per-model writers of the demonstrations below and
are maintained by hand; they are not part of `demos.yaml`.

## Single-ligand demonstrations

The two ligand examples restrain one protein–ligand complex of the ligand conformer
benchmark, with each target taken from the crystal structure of that entry. Every input
also carries the conformer restraints, so a prediction with the conformer restraints alone
is the control: copy the input and delete the distance section. Run them like the other
examples:

```bash
bash examples/ligand-pose-dist/alphafold3/run.sh 2q9m_contacts.json
MSA_A3M=inputs/4mkv.a3m bash examples/ligand-pocket/esmfold2/run.sh
```

These two systems are restrained against their own crystal structure, so the targets are
only reachable when the predictor folds the receptor correctly. The runners therefore
request an MSA, unlike the other example categories. A prediction whose receptor is wrong
places the pocket atoms tens of Ångström apart, and the restraints then pull the ligand
apart instead of moving it: check the receptor before reading a failure as a restraint
problem.

`ligand-pose-dist/` bounds the distance from each of four ligand atoms to the protein heavy
atom nearest to it in the crystal structure by that distance plus 0.5 Å; the four atoms are
those that an unrestrained AlphaFold3 prediction places more than 2.5 Å from the crystal
pose. `ligand-pocket/` bounds the distance from the ligand centroid to the centroid of the
Cα atoms of the ten pocket residues by its crystal value plus 1.0 Å. Both restrain only
atoms of the prediction, and `move` lets only the ligand follow the restraints.

Each predictor names the atoms of a SMILES ligand in its own way, so the selections differ
between the model directories even though the restrained atoms are the same: AlphaFold3,
IntelliFold, Protenix, OpenDDE, Mol-1, OpenFold3, and Chai number each element from 1 in
the order of the SMILES string, RoseTTAFold3 numbers from 0, and Boltz and ESMFold2 use the
canonical atom ranking of the hydrogenated molecule. BioEmu2 assigns ligand atom names
while it runs, so it is only included in `ligand-pocket/`, whose selection is a whole chain.

These inputs are generated from `benchmark/protocols/demos.yaml` by
`benchmark/demos.py examples`; change the protocol and regenerate rather than editing them
by hand.

## Validation

Protein selections include explicit chain IDs: `chain A` for the single-chain
systems, and `chain A` / `chain B` for MDM2–p53. `resid` means a per-chain
1-based ordinal, not the reference structure's author residue number. The
[configuration guide](../docs/config.md) describes the schema and selection DSL.

`verbose: true` enables setup diagnostics. Confirm a nonzero restraint count:
one distance, group-angle, or custom term, two RMSD terms with
`conformer=False`, or the ligand conformer counts above. Schema and selection-syntax
checks do not establish that a selection matches the intended atoms in a different input
structure.
