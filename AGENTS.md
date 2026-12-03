# AGENTS.md

This file provides guidance to coding agents, including Codex and Claude Code, when
working with code in this repository. `CLAUDE.md` is a symlink to this file.

## Development priorities

- Keep RGI features and behavior as equivalent as practical across all supported
  predictor models and backends.
- Consider runtime, memory usage, and convergence together when implementing or
  changing RGI. Preserve numerical correctness and avoid regressions in these areas.

## Version management

- Manage package versions for all future development. Assign a new version to each
  delivered set of functional changes, including features, bug fixes, performance
  improvements, and configuration-default changes.
- Update `project.version` in `pyproject.toml` and the `rgi-toolkit` package version
  in `uv.lock` together. Use patch increments for backward-compatible fixes and
  performance improvements, minor increments for backward-compatible features,
  and major increments for breaking changes.
- Record the package version and Git commit in performance and benchmark reports
  so results can be traced to the tested implementation.
- Documentation-only changes do not require a package version bump. Create tags
  or publish releases only when requested by the user.

## Commands

```bash
task lint        # ruff check + format validation
task format      # ruff format + auto-fix lint
task test-ci     # short CI selection, including critical numerical contracts
task test-local  # complete CPU regressions and actual compiler checks
task test-gpu    # complete GPU checks in a CUDA-enabled environment
task test        # alias for test-local
```

Local dev uses `.venv`; test tasks respect an activated predictor environment:
```bash
uv sync --extra torch --extra jax --extra notebook
task test-local
uv run --active --no-sync python -m pytest tests/test_optim.py -v
uvx ruff check src tests && uvx ruff format --check src tests
```
GPU paths (real CUDA torch / jax devices) are exercised by the host tools via
`sbatch`, not on the login node.

CI runs the explicit short selection in `tests/ci.txt` in two file-grouped workers
with `RGI_DISABLE_COMPILE=1`. Retain critical energy/gradient parity, small public-API
minimization cases, VdW/topology checks, solver failure guards, selection, and
configuration validation. Prefer a small representative regression in CI for a
correctness fix; keep exhaustive parameter combinations and large cases local.
Do not delete assertions or loosen tolerances to shorten CI. The target is about
one minute of test execution; inspect `--durations` when adding cases.

`task test-local` retains every non-GPU test: eager regressions run in two
file-grouped workers, then all `cpu_compile` tests run with real compilation.
`task test-gpu` retains the complete GPU selection. Run the comprehensive local
suite before delivering code changes, and GPU checks when GPU behavior changes.
Compiler checks need Python development headers and a C++ compiler; a skip is
not evidence that compilation passed. Markdown-only changes skip CI, and a newer
run cancels an older run for the same branch or pull request.

## Architecture

**rgi_toolkit** — Restraint-Guided Inference (RGI): inject distance + ligand
conformer + RMSD restraints into a structure-prediction diffusion loop via gradient
optimization. Shared by **eleven** integrations — boltz / protenix / chai-lab / openfold-3 /
esmfold2 / opendde / rosettafold3 / bioemu2 / mol1 (torch) and alphafold3 / intellifold (jax),
covering 13 model variants (boltz1+boltz2 and
protenix v1+v2 each share one adapter). The end-to-end guide for integrating a new tool is the
`implement-rgi` skill, shared from `.claude/skills/` to `.agents/skills/` (alongside
`generate-rgi-config` for authoring a config, `sync-upstream`, `create-github-release`).
Per-tool as-built integration write-ups live in `docs/<tool>.md` (one per tool); the shared
config + selection-DSL surface is `docs/config.md`. `examples/` holds ready-to-run samples
organized by restraint type and predictor:
distance, angle, RMSD, custom, and MDM2-p53 ligand dissociation for eleven predictors,
each with a `run.sh`. Reuse those fixtures instead of authoring new ones.

Design = **3 layers + autodiff + static shapes + GPU-complete optimization**:

1. **Spec layer** (`spec.py`, backend-agnostic): `RestraintSpec` holds every
   restraint as padded NumPy arrays. All indices are *local* indices into
   `active_sites` (the subset of atoms that participate in any restraint);
   `active_sites` itself stores *global* flat atom indices. Multiple ligands are
   collision-free because each supplies disjoint global indices.

2. **Energy layer** (`_array_ops.py`, `_geometry.py`, `energy/_kernels.py`):
   geometry and flat-bottomed penalty maths are implemented ONCE against a lazy backend
   ops facade; `energy/{numpy,torch,jax}_energy.py` are thin public API adapters. The
   single `energy/_terms.py` `TermDef` registry drives spec packing, dispatch, gating,
   and breakdown for
   `bond/angle/chiral/plane/cistrans/torsion/vdw/distance/rmsd/group_angle/group_dihedral/group_improper/group_chiral/group_plane`
   (cistrans = ligand acyclic double-bond E/Z; torsion = protein chi, peptide omega and
   acyclic sp2 axes, opt-in/off by default; plane = [servalcat](https://github.com/keitaroyam/servalcat)-style best-fit
   plane over whole planar atom GROUPS (aromatic/conjugated rings + non-ring sp2 groups),
   penalising each group's out-of-plane RMS deviation via the smallest-eigenvalue plane
   normal (stop-gradient like `rmsd`'s Kabsch rotation), opt-in/off by
   default; rmsd = Kabsch-superposed RMSD toward a target,
   fit/calc separable; `group_angle`/`group_dihedral`/`group_improper` = the angle/dihedral/improper of 3/4 atom
   GROUPS' centroids — the angular analogue of the centroid-distance restraint, distinct from the
   per-atom `angle`/`cistrans`/`torsion` conformer terms; `group_plane` = the SAME best-fit-plane quantity as
   `plane` but over selection-resolved groups (`plane_restraints_config`), with the four
   distance-style types and a PER-ENTRY gate instead of the shared conformer one — every path,
   including custom/reference restraints, uses the same stop-gradient plane/Kabsch primitives).
   `prepare_spec(spec)` → backend arrays;
   `total_energy(positions, prepared)` → scalar. Gradients come from autodiff
   (no hand-written grad). `numpy_energy` is the reference;
   `tests/test_backend_parity.py` checks energy+grad agreement across backends.

3. **Optim layer** (`optim/{torch,jax}_optim.py`,
   GPU-complete): optimize only `active_sites` coords, scatter back. Default
   `method='CG'` defaults to `line_search='strong-wolfe'`. Explicit
   `line_search='armijo'` retains historical PR+ backtracking and the relative
   energy-change stop (`ftol=1e-9`, `FUNCTION_TOLERANCE`). Strong Wolfe follows
   SciPy 1.17.1 PR+ (`c1=1e-4`, `c2=0.4`, CG `gtol=1e-5`):
   More--Thuente DCSRCH first, then Wolfe2 bracket/zoom, including the prospective
   sufficient-descent check. `optim/_cg.py` and `_cg_linesearch.py` share the algorithm
   across eager/compiled Torch and JAX `lax.while_loop`; constants are in `_cg_config.py`.
   Runtime CG never imports SciPy. Strong Wolfe has no Armijo-only fallback, energy-change stop,
   or failed-search steepest-descent retry. There is no per-atom displacement cap.
   A failed Wolfe search retains the last accepted coordinates and ends the invocation.
   `return_info=True` on `minimize`/`get_minimizer` exposes `CGInfo`/`CGStatus` (CG only).
   `_vdw_runtime.py` validates neighbour caches before every trial evaluation, including
   rejected trials. Candidates beyond their own contact distance plus the skin cannot
   enter contact before a rebuild and do not count toward overflow. Overflow queries
   are packed once per rebuild and use complete chunked pair sums; sparse contact
   parameters are cached with their neighbour indices. Host preparation indexes sparse
   topology by source atom; backend row lookups search those short lists. Already
   prepared/traced flat-code inputs remain supported without a host transfer.
   Rebuilds preserve the objective
   and CG history. JAX L-BFGS reuses the accepted cache through JAXopt auxiliary state
   (`_jax_lbfgs.py`); every trial still checks its displacement, with unchanged library
   search, history and stopping rules. `max_atom_step` and `neighbor_rebuild_interval` are retired
   config keys and raise migration errors. `method='l-bfgs'` remains opt-in;
   omit `line_search` with L-BFGS (an explicit key raises). JAX L-BFGS uses standard
   zoom search; CG and both L-BFGS adapters use the shared `GTOL=1e-5`.
   JAX L-BFGS's previous backtracking override and
   library tolerance `1e-3` could leave large centroid restraints unmoved.
   Array-backed and formula/callable custom centroids use ordinary mean derivatives,
   with `_move_centroid` only controlling pinned groups. The scalar energy and
   free-coordinate gradient agree; unrestricted CG steps move large groups.
   Reference-anchored geometry closures retain their existing surrogate derivatives
   and need termination diagnostics when they fail strict Wolfe.
   Mixed distance/conformer CG uses `_coordinates.CentroidCoordinates`: a fixed
   symmetric positive-definite affine map of relative centroid translations.
   It minimizes the unchanged energy in transformed variables with the exact chain
   rule, preserving weights, iteration limits and an isolated pair's mass split.
   Maps are frozen per invocation and gated with the corresponding distance and
   conformer windows. `CGInfo.grad_norm` is the gradient in optimizer coordinates.
   No runtime `pure_callback` or SciPy. On CUDA the Torch objective
   runs through `optim/_torch_cg_gpu.py` — the same early-exit CG but with a `torch.compile`
   energy+grad. The fixed-background VdW objective (mode 1) uses CUDA Graph replay,
   copying returned gradients and values to preserve optimizer history. Graph
   failures retry default Inductor compilation; other modes and custom closures
   use their existing compilation path. CUDA trial statistics (slope, gradient norms, finite/movement checks)
   are fused in `optim/_torch_fused.py`, with eager fallback on compile failure.
   Torch caches the overflow predicate with each immutable pair-cache object and
   skips dense zero contributions when no row overflows; every trial still checks
   neighbor validity, and replacing a pair cache invalidates the host predicate.
   The shared CG/line-search transitions retain the same acceptance criteria.
   CUDA neighbour validity checks and PR+ direction updates are also fused.
   The PR+ scalar division retains host-equivalent float64 arithmetic before
   conversion to the coordinate dtype. Compiler failures retain eager fallback.
   CG keeps the previous squared gradient norm on the device and reuses identical
   step lengths before coordinate checks. Armijo rechecks the direction slope
   only when its direction changes. CPU compilation also covers trial statistics.
   CUDA L-BFGS retains PyTorch's history, search and stopping rules. Its scalar
   line search runs on the CPU after batched value/slope reads; coordinate arrays
   stay on the GPU. Triton fuses the two-loop recursion for up to 8192 variables,
   and device scalar axpy updates preserve native multiply-add rounding. Larger
   problems or failed compilation retain the ordinary recursion and native fallback.
   Fused reductions can introduce small floating-point differences; validate final
   energy and coordinates as well as speed. Do not remove convergence or neighbour
   checks to avoid synchronization.
   Preserve Python-number versus Tensor-scalar precision in captured L-BFGS.
   Inductor can erase fp64 -> fp32 -> fp64 conversion chains; disable that pass
   for scalar-control regions and test rounding under actual capture. Keep native
   CG trial-coordinate arithmetic and existing compiled statistic/PR+ boundaries.
   Version 0.3.9 additionally captures complete CG/Armijo/L-BFGS control flow on
   CUDA for bounded problems across all restraint families. The shared CG state
   machine and native L-BFGS rules are unchanged. Native graphs refresh coordinates,
   fixed partners and peptide states at every invocation. Complete VdW pair sums
   retain chemistry and exclusions; large pair sets keep the neighbor-list path.
   Captured 3 x 3 fits accumulate cuSOLVER status on the device, check it once after
   the solve and retry the ordinary optimizer on failure. Keep energy derivatives
   autodiff; do not freeze Kabsch fits across objective evaluations. Validate all
   families, cache invalidation and final coordinates, not just graph construction.
   `compile_cpu: true` enables CPU objective/gradient compilation for CG and
   L-BFGS by default. Use `compile_cpu: false` when compilation startup dominates
   short CPU runs. CPU artifact/failure caches are separate from CUDA, and custom
   closures retain their per-optimizer device/dtype invalidation. CPU solver
   control and dense overflow sums remain eager. `RGI_DISABLE_COMPILE=1`
   disables both CPU and CUDA compilation. JAX ignores this Torch-only setting.
   JAX wraps the pure minimizer with `sequential_vmap`: an outer predictor
   `vmap` must not turn conditional neighbour rebuilds and dense overflow sums into
   unconditional work. Sample solves remain device-side loops with independent exits.
   JAX fuses cheap scalar line-search transitions with pointwise selection; objective
   evaluations and neighbour work still use conditional execution.
   Torch minimization locally disables enclosing autocast. Geometry matrix products
   use explicit reductions so predictor TF32 settings do not corrupt Kabsch/plane
   fits; the predictor's global precision setting is unchanged.
   Two cache invariants in `TorchRestraintOptimizer._ensure` that are easy to
   break: (1) every per-optimizer artifact — the prepared spec, the pre-gated `_prepared_g`,
   the custom closures and their compiled `_custom_cvg` — is keyed on **`(device, dtype)`**,
   not device alone, because they close over device- *and* dtype-resident constants; (2) the
   per-entry sigma/step gates are evaluated against the **host-side numpy spec arrays**
   (`getattr(self.spec, TERM_BY_KEY[gk].spec_attr)`), never the prepared device tensors — the
   latter costs one device-to-host sync per per-entry term per diffusion step on CUDA
   (`on.tolist()`). Modified/stop-gradient objectives can fail strict Wolfe; inspect
   diagnostics rather than assuming every returned point converged. There is **no numpy
   optimizer backend** (the old scipy path was removed); `numpy_energy` remains only as
   the pure-numpy energy reference for `tests/test_backend_parity.py`. Optimization
   requires torch or jax.

### Native CUDA solver control

- `_cuda_graph.py` records straight-line ATen regions and compiles them into native
  CUDA IF/WHILE graphs. `_cuda_graph_ops.py` adapts the existing shared CG algorithm;
  do not fork Strong Wolfe or Armijo formulas. `_cuda_lbfgs.py` follows the installed PyTorch
  L-BFGS, including its evaluation budget and first-iteration boundary cases.
  PyTorch 2.13 bounds each line search by the remaining evaluation budget (2.8: 25);
  `_torch_lbfgs.BOUNDED_LINE_SEARCH` applies the same bound to the graph and eager
  CUDA paths. Native graph control is enabled only for PyTorch 2.8 and 2.13 with
  CUDA >= 12.8; other releases (e.g. 2.12) use the ordinary optimizer.
- `_cuda_minimize.py` supports all restraint families, batches, gates, custom
  closures, and mixed centroid maps within explicit memory/runtime limits. Complete
  pair sums must preserve every chemistry/topology exclusion and every new trial
  contact. Unsupported environments, oversized problems, or failed compilation
  must keep the existing solver. Never freeze a distance-pruned pair list.
- Refresh coordinates/background buffers per invocation and retain independent
  output storage. Rebind peptide alternatives per invocation; evaluate Kabsch/plane
  fits per objective call. Invalidate graph caches for shape, device, dtype, gates,
  method, iteration budget, and tolerance. Close partially built graphs and unwind
  dispatch tracing on every capture failure.
- Use one allocator cleanup per graph construction and direct capture_begin/end;
  torch.cuda.graph's repeated full GC previously dominated Strong Wolfe setup.
  Keep per-region pools separate and materialize broadcast export buffers.
- Keep CUDA imports lazy. Test both graph execution and existing-path fallback,
  including nondefault streams and predictor inference/autocast contexts. Solver
  contract and capture tests are GPU-only and must not lengthen short CPU CI.

### Supporting modules

#### `featurizer.py`

An empty conformer block enables bond/angle/chiral/cistrans/vdw at weight 1; absent/null
blocks disable the layer. Plane and torsion default to 0 even with empty sub-blocks.
`conformer_restraints_config.use_esd` is a strict boolean (default `false`); `true`
applies ESD inverse-variance factors to all seven conformer terms at spec packing,
including reference, dictionary, approximate torsion and static/dynamic VdW paths.
Plane atom-count factors, targets, slack, topology, gates and invalid-ESD handling
remain unchanged. Standalone/custom restraints are independent. Positive
cistrans or torsion rows suppress only conformer plane groups containing their four atoms, using
local peptide conditions where necessary. VdW topology planes are preserved.

`build_spec(ligand_confs, distance_restraints, conformer_config,
elements, conf_start_sigma, rmsd_restraints)` — the single place RDKit mols become bond/angle/
chiral/cistrans/torsion restraints (global indices, multi-ligand) and the dynamic
fixed-background `VdwConfig` is assembled. Cis/trans E/Z detection keys on
acyclic, non-aromatic `BondType.DOUBLE` bonds and keeps period 1. Conjugated single
sp2-sp2 axes add period-2 torsions with approximate 5-degree ESD from the same relaxed
reference. They need real bond orders, which every tool supplies — chai via its adapter's
source-SMILES path (`chai/adapter.py` `_mol_from_smiles`, complete graph), the
geometry-perceived fallback (no SMILES) being all-single so `cistrans=0`.

`_extract_conformer` does NOT measure targets off the tool's cached conformer directly — it first
**force-field relaxes** a copy (`_mol_build.ff_relax`, local minimisation from the input coordinates), because
each tool's cache carries its own idiosyncrasies (boltz v2 Kekulé-localizes aromatic rings
~1.34/1.48). The force field is `conformer_restraints_config.relax_force_field.ligand`:
`uff` (default) / `mmff94` / `mmff94s` / `none`. Two non-obvious consequences: (1) the relax
runs only when the mol has an aromatic or DOUBLE bond — the proxy for "real bond orders", since
relaxing an all-single
chai/esmfold2 mol would collapse aromatic rings to ~1.5 Å — and an explicit `mmff*` **raises**
where `uff` silently skips; (2) plane-group membership is confirmed on the **relaxed** coords, so
changing the force field can change the `plane=` COUNT, while bonds/angles/chirals/cistrans/torsion are
topology-derived and must not move. `relax=False` (the polymer/monomer-library call site) is a
separate structural switch and is never affected.

#### `monlib_geom.py`

Polymer bond/angle/chiral/plane/omega/sp2-torsion targets and ESDs from a **CCP4 monomer
library** (gemmi, lazy-imported) instead of the predictor's reference conformer — opt in with
`conformer_restraints_config.monomer_library: true`, a local `"<path>"`, or
`{path, on_missing}`. A mapping without `path` also requests the automatic cache; omission,
null and false disable it. Parsing does no I/O. First needed setup shallow-clones
`MonomerLibrary/monomers` to `$XDG_CONFIG_HOME/rgi_toolkit/monomers` (else
`~/.config/rgi_toolkit/monomers`), using filelock and validated atomic publication. Completed
snapshots are reused offline, never auto-updated; source SHA is logged. Explicit paths never
download. `_monlib_cache.py` owns acquisition. Motivation:
the reference conformer is NOT refinement geometry — AF3 fills `ref_pos` by ETKDG-embedding the
free CCD component, giving an unconjugated exocyclic C-N (1.42 Å vs 1.33) and a P-OH phosphate
(P-OP2 1.69 Å vs 1.52), and the embed's random seed moves those targets ±0.02-0.03 Å per run, so
`bond`/`angle` measurably degrade nucleotide geometry. `polymer.py` loads the library and collects targets;
`featurizer.py` DROPS every conformer-derived tuple whose atoms all lie in a covered residue
(`PolymerGeometry.library.atoms`), so the two sources replace rather than stack, per residue.
Library planes are named groups — a whole nucleobase (ring + exocyclic + `C1'`) in ONE group where
SSSR perception splits a purine in two. Keep actual local peptide planes, typically
`{CA, C, O}(previous) + {N}(current)`, separate from omega. Dictionary ESD means inverse-variance
weight, **not slack**: with `use_esd: true`, `_monlib_spec.py` packs `weight / ESD**2`;
otherwise it packs `weight`. Plane additionally
multiplies by group size so its existing RMS-squared kernel equals the per-atom squared sum.
Explicit user slack remains separate; reference and dictionary slack default to 0 for all
terms, including chiral. Nonpositive ESD disables energy, retaining topology exclusions; nonfinite
active targets/ESDs raise. With `use_esd: true`, reference geometry is also ESD-normalized:
`_conformer_esd.py` supplies Gemmi-style coordinate-fallback ESDs (bond 0.02 A,
angle 3 degrees), propagates reference chiral ESDs through the same three-bond /
three-angle formula, and uses approximate plane 0.02 A and ligand E/Z 5-degree ESDs.
Reference planes also multiply by group size. Built-in peptide/phosphodiester link
ESDs enter inverse-variance weights only with `use_esd: true`, never implicit slack. All explicit slack,
reference targets, periods, term activation and optimizer defaults stay independent
of normalization. Invalid active reference ESDs raise; dictionary ESD <= 0 retains
its existing disable semantics. `weight` is still linear (RGI has no factor 0.5),
so at unit weight / zero slack the harmonic geometry objective is twice Servalcat's.
Tests in `test_reference_esd.py` cover reference-path energies, autodiff gradients,
chiral propagation, link slack and mixed dictionary/reference coverage.

`_monlib_records.py` applies link add/change/delete operations to private records before deriving
chiral scalar-triple-product magnitude and propagated ESD from three bonds/three angles. Keep
positive/negative/both signs and remove replaced reference centers. Gemmi AtomMod.func may be an
integer character code: missing an atom deletion can leave a phantom phosphate chiral. Missing
inputs follow `on_missing` and are logged; strict mode raises. Each residue's incoming and outgoing
modifications belong to separate links, including at an X-Pro boundary.

Dictionary torsions labeled `omega` or `sp2_sp2*`, plus protein `chi*`, enter `torsion`
(no backbone phi/psi or complete nucleic backbone torsion set). Preserve
periodicity (`<=0` becomes 1); convert angular values/ESDs to radians and **negate dictionary torsion
targets** because RGI and Gemmi use opposite signs. `TRANS/CIS`, `PTRANS/PCIS`, `NMTRANS/NMCIS`
are local alternatives for all link geometry/modifications. `energy/_peptide.py` chooses per-sample
state from the START of each minimize, with ties/degenerate geometry trans. Bound masks stay fixed
through CG/L-BFGS trials and VdW cache rebuilds; never write them into device/dtype or gate caches. The next
invocation reselects. Local condition tables avoid exponential whole-chain enumeration.
Tests: `tests/test_monlib_{geom,dictionary,esd,cache}.py` use self-contained fixtures; no installed
CCP4 library or external download is needed by the suite.

`_polymer_torsions.py` supplies dictionary-free chi/omega/sp2 approximations when
`torsion` has positive weight, using standard
RDKit residue templates and only modeled atoms. Chi uses reference targets with periods
3/6/2 for sp3-sp3/sp3-sp2/sp2-sp2 and approximate ESDs 10/10/5 degrees. Omega uses the same
per-invocation frozen cis/trans selector with 0/180-degree targets and 5-degree ESD.
Unknown residues or missing chi atoms warn and skip; an omitted library never downloads one.
`_polymer_links.py` completes redundant inter-residue link angles against the same
local geometry that supplies intra-residue targets. At a reference carbonyl, the
three angles sum to 360 degrees; phosphate angles share one fitted unit partner
direction. Never measure a cross-residue vector from independently positioned
reference frames. Complete the reference side of mixed library/reference links
per local state; missing dictionary links use covered dictionary-local angles.
Existing dictionary targets, reference residue geometry, ESDs, slack and topology
are preserved. Tests construct zero-energy cis/trans peptide witnesses and
unit-vector phosphate witnesses, including partial dictionary coverage.

Conformer angles within a strict 0.5 degrees of 180 use `2*w*(1+cos(theta))`; nonzero slack
uses a chord residual with the same angular free interval. This branch and its 0.02-A bond
norm floor live only in `energy/_kernels.py`, not the group/custom geometry primitives.

**Don't add a REFERENCE-CONFORMER polymer restraint as a default "keep the backbone sane"
layer under an RMSD restraint.** Measured 2×2 ablation (boltz2, QBP, 3 seeds, MolProbity
medians): clashscore 4.81 unrestrained, 5.94 RMSD-only, **27.58 conformer-only, 22.91
conformer+RMSD** — i.e. it made stereochemistry worse on a predictor that already emits
idealised geometry. That is why `7ee8123` stripped the polymer conformer layer (the
`conformer_restraints_config` block AND the per-chain opt-in in its seven tool-specific
shapes) out of every `examples/rmsd/` fixture, using `stop_sigma: 1.0` to heal strain instead.
**Scope carefully: those arms used the DEFAULT reference-conformer targets, with no
`monomer_library` key** — the ablation says nothing about library-derived targets, which are
this section's whole point. Consequence for verification: the usual "a count must be non-zero
or the restraint silently did nothing" rule INVERTS for those fixtures — the correct signal
there is an absence (`conformer=False`, `n_rmsd=2`).

#### `config.py`

`resolve_restraints_config(config, base_dir=...)` expands root/section `config_path` JSON/YAML references. Paths in external files are file-relative; Chai extracts its opt-in map after expansion. `RestraintsConfig.from_dict()` parses the shared
`restraints_config` (one source of truth for boltz YAML / protenix JSON / AF3).

#### `combined.py`

`CombinedRestraints` entry point — **instance-scoped, one per
structure** (NOT a singleton): `CombinedRestraints()` →
`setup(adapter, nbatch, config=dict)` (folds in the old `set_config`; clears any
prior spec/optimizer up front so a reused instance is safe) →
`minimize(coords, step, sigma)` → `finalize(coords, step)`. Always construct a fresh
instance per structure (the old `get_instance()`/`reset()` singleton shim was removed). The
backend is **inferred from invocation, NOT a config key**: `get_minimizer()` →
jax (used by AF3 and IntelliFold); `minimize(coords)` → jax if `coords` is a jax array, else
torch (numpy/torch coords both take the torch path). Resolution is lazy — `setup`
leaves `self._backend = None` and builds the optimizer on the first
`minimize`/`get_minimizer` (`_ensure_backend` raises if one instance is invoked under
two backends). **There is a THIRD construction site, easy to trip over:** a verbose
`finalize()` on a spec carrying dynamic VdW (`vdw_config` or `active_vdw_config`) calls
`_ensure_backend("torch")` when no optimizer exists yet, so a diagnostic-only finalize on
numpy/torch coords permanently LOCKS that instance to torch and a later `get_minimizer()`
raises the backend-conflict error. The jax side does not lock (it calls the module-level
`jax_optim.dynamic_vdw_energy(spec, coords)` directly) — the asymmetry is real, not
incidental. `gpu` selects the torch *device* (CPU when `gpu:false`, the accelerator
when `gpu:true`), NOT the backend, so `gpu:false` runs the torch optimizer on CPU
(moving GPU coords to CPU and back). There is no numpy optimizer (numpy is the energy
reference only); a leftover `backend:` config key raises with a migration hint.
torch/jax imported lazily. JAX tools inside `lax.scan` grab the pure minimizer via
`get_minimizer()` instead of calling `minimize` per step. The `gpu` flag is inert
for AF3 and IntelliFold; run the whole process on the JAX CPU platform to use CPU.

#### Framework adapters

(`{boltz,protenix,chai,openfold3,esmfold2,opendde,rosettafold3,bioemu2,mol1,alphafold3,intellifold}/adapter.py` —
framework-free EXCEPT boltz, whose feats arrive as native torch tensors so its adapter
imports torch (read at batch 0); the others import no framework. AF3's CCD/SMILES mol
resolution lives in a thin in-tool shim
(`alphafold3_restr` `build_af3_adapter`) that feeds `rgi_toolkit/alphafold3/adapter.py` plain
data): implement `iter_atoms()` (→
`AtomRecord(chain, resid, index)` for distance selection) and optionally
`num_atoms()`, `get_elements()`, `iter_ligand_confs()` (→
`LigandConf(mol, conf_coords, global_indices, stereo_mol=...)` for conformer + VdW;
`stereo_mol` is the optional source SMILES graph renumbered to coordinate order). The five tools whose
features arrive as a **biotite `AtomArray`** (protenix / openfold3 / opendde / rosettafold3 / mol1) share
`_biotite_adapter.py` (`biotite_get_elements` / `biotite_ligand_confs`) rather than each
re-deriving elements + ligand conformers — extend that module, not the call sites.

Mol-1 reuses the Protenix adapter chemistry and derives per-chain residue ordinals
from its actual atom-to-token map. IntelliFold reuses the AF3 adapter and obtains
CCD/SMILES molecules from `intellifold.rgi.build_restraints`. Its JAX loop takes
the scan minimizer as a numeric pytree so targets remain dynamic across inputs.

RoseTTAFold3 receives the final atom-to-token map, reference positions and reference-space IDs
from the tool-side shim, which also normalizes AtomWorks entity types and resolves
source ligand chemistry. Its `resid` follows the actual per-chain token order, including
atomized ligands and modified residues. Conformer flags are opt-in component metadata;
they are independent of RoseTTAFold3's native ground-truth conformer conditioning.

Chai maps source SMILES atoms by name and renumbers the complete source graph. Do not
rebuild that graph from elements and bond orders: formal charges and explicit H counts
are essential for ammonium, iminium, azide and aromatic N-H chemistry. Keep a separate
coordinate-free source copy for stereo validation; only the coordinate mol receives
geometry-derived tags. The mapping rejects duplicate names and element mismatches.
ESMFold2 and the shared biotite core follow the same rule after source-graph alignment,
using `mol_with_reference_conformer` to preserve charges, isotopes and H counts in the
working force-field molecule. `align_stereo_mol` must not sanitize the incomplete target
graph: it needs only its elements/connectivity, while the complete source is validated.

**AF3 residue names carry a gap-token hazard.** AF3 encodes `aatype` with the vocabulary that
has a GAP entry right after `UNK` (`… 20:UNK, 21:'-', 22:A, 23:G, 24:C, 25:U, 26:DA …`), while
the shim historically passed the gap-less `POLYMER_TYPES` (`… 20:UNK, 21:A, 22:G …`). Indexing
one with the other leaves PROTEINS right (they sit below the gap) and shifts every NUCLEIC name
by one — an adenine token reads as `G`, a uridine as `DA`. That silently mis-identifies bases for
the base-pair macro and for monomer-library lookups. `AF3RestraintAdapter._resolve_name_shift`
settles it from evidence instead of trusting the vocabulary: it scores both readings by how many
nucleic tokens land on a name their own `is_rna`/`is_dna` flag allows when the vocabulary
is unfamiliar. Known gap/gapless vocabularies are identified directly, so an A/G/C-only
sequence is unambiguous too. An unfamiliar vocabulary tied on both readings raises.
It warns when shifting; protein/ligand-only batches keep shift 0 (nothing below the gap moves).

#### `_mol_build.py`

`build_ligand_mol(elements, coords, bonds_local,
perceive_bonds=False)` — the shared RDKit builder. protenix/openfold pass real
`bonds_local`. chai exposes NO intra-ligand bonds, so its adapter passes
`perceive_bonds=True`: connectivity is derived from the reference conformer via
`DetermineConnectivity`, which leaves atoms `noImplicit=True` — so the branch then
runs `SetNoImplicit(False)` + `UpdatePropertyCache` **before**
`AssignStereochemistryFrom3D`, else stereocentres read as 3-coordinate and every
chiral restraint silently vanishes.

`ff_relax(mol, coords, force_field="uff")` — local relaxation used to derive conformer
targets (`featurizer._extract_conformer`); the fold may change during minimisation or stereo
re-embedding. `parse_relax_force_field` validates
the `relax_force_field: {ligand: ...}` mapping and is called from `config.py` at PARSE time, because
the conformer whitelist only checks the outer key and a bad nested key or VALUE would otherwise
slip through on any run where no ligand opts in. Two RDKit traps it encodes: (1) **MMFF typing
kekulizes the mol it is handed** (aromatic flags
cleared, bonds → SINGLE/DOUBLE — reproducible on caffeine), which would corrupt the downstream
`cistrans`/`plane` perception, so every RDKit call runs on the local `Chem.Mol(mol)` copy, never on
`mol`; (2) **MMFF has no metal parameters** (`MMFFHasAllMoleculeParams` False for Fe where UFF is
True; `MMFFOptimizeMolecule` then returns −1 without raising). UFF force-field failures
fall back to the cached conformer (`return None`), while an
explicit `mmff*` raises `RelaxError` — including on an unsanitized mol, where RDKit's own
`RuntimeError` is re-wrapped rather than swallowed. Keep the shared `maxIters=200` budget
and acceptance of return codes 0 and 1 for consistent target construction. Code 1 records
an iteration limit, not verified convergence. The result is
stereo-checked against source-graph chirality/E/Z retained separately as `LigandConf.stereo_mol`
(input 3D fills missing labels); a mismatch retries at most four deterministic ETKDG seeds before
applying that same UFF/MMFF policy. An already-wrong predictor reference raises if all four fail,
because falling back would enforce the wrong stereoisomer; a correct pre-relaxation reference keeps
the established safe UFF fallback. Stereo validation is independent of the ordinary `has_orders`
relax guard, so saturated chiral SMILES are covered too. Do not skip UFF
solely because the input used a CCD code: several predictors regenerate CCD `ref_pos`, and cached
CCD geometry is not uniformly ideal. Trusted coordinates can opt out explicitly with
`relax_force_field: {ligand: none}`.

#### Standalone plane restraints (`plane_restr_data.py`)

`plane_restraints_config` is the selection-driven form of the conformer `plane` term: the user names
atoms with the DSL instead of relying on RDKit perception / the monomer library, so ANY group
(nucleobase, peptide plane, aromatic side chain) can be held flat. Same measured quantity
(out-of-plane RMS from the group's own best-fit plane) — so it inherits the
[servalcat](https://github.com/keitaroyam/servalcat)/Refmac plane-restraint formulation the conformer
term was modelled on (whole planar GROUP, not per-centre impropers; citations in `README.md`
under *References*) — but the four distance-style types
(`target_plane`, in ANGSTROM — no `unit` key) and a PER-ENTRY gate. Non-obvious points:

- **The type block is OPTIONAL** (angle/dihedral raise without one): a plane's target is always 0, so
  an omitted block means `harmonic{target_plane: 0}`. This is also what lets the base-pair macro
  express `coplanar_slack: 0` — `harmonic: {}` alone would raise in `parse_geom_type`.
- **1..4 groups per entry are POOLED into ONE plane** (that is the "keep these coplanar" idiom).
  Because the group count varies per entry, the spec's `move` mask is per-ATOM (`GroupPlaneArrays.free`)
  rather than the per-group `move_free` that `group_angle`/`group_dihedral` use. Numbering must be
  contiguous from 1 — a gap raises (it would shift what `move` indices name).
- **`move` defaults to every group free** (a plane has no anchor group to pin, unlike the angle vertex
  / dihedral axis). Pinned atoms still shape the fit but get no gradient (value-preserving, so numpy
  parity holds).
- Plane and centroid energies both retain their ordinary mean derivatives. Plane RMS
  measures a least-squares fit; its weight balances it against other active terms.
- **A `refN and <selection>` entry is a DIFFERENT energy** and is routed to `RefGeomData("plane")`
  (a `ref_geom` closure, `_GEOM_SPEC["plane"] = (None, "target_plane")` = caller-supplied group
  count) instead of the array path: the plane is fitted to the REFERENCE atoms alone and held fixed,
  and the value is the RMS distance of the prediction atoms from it — the prediction is pulled ONTO
  the reference's plane. `config.py` counts the entry's groups (`count_plane_groups`) before
  constructing `RefGeomData` so `n_groups` stays a plain int in all five places it is read.

#### Standalone chiral restraints

`chiral_restraints_config` measures `(c2-c1) dot ((c3-c1) cross (c4-c1))` for four
selection-resolved geometric centroids. Group 1 is the center; targets are Angstrom
cubed without division by six. The four shared penalty shapes use `target_chiral` /
`target_chiral1` / `target_chiral2`; `unit` is rejected. All four groups move by default.
`ChiralRestraintData` uses the shared group parser without angular conversion,
`build_spec(chiral_restraints=...)` packs `GroupChiralArrays`, and `group_chiral` is a
per-entry registered term, independent of conformer opt-in or gating.

`_geometry.chiral_points` supplies the same scalar triple product to conformer chiral,
the standalone kernel, reference closures and custom `chiral(A,B,C,D)` / `ctx.chiral`.
Keep conformer slack and dictionary `both` semantics unchanged. Built-in and custom
groups both use ordinary mean derivatives.
References use the usual four-group `RefGeomData` route (up to three references,
at least one prediction group). `tests/test_chiral.py` checks independent determinants,
single-atom conformer equality, custom finite differences and CPU/GPU optimization.

Custom reference arrays are converted to Torch tensors when the closure is built,
before `torch.func.grad_and_value` and compilation. Converting captured NumPy arrays
inside that transform can fail Dynamo dispatch-key guards. `const_like` still casts
these prepared constants to the query dtype; optimizer device/dtype changes rebuild
the closures as usual. NumPy/JAX retain host constants until query-time conversion.

#### Atom selection DSL

(`selection.py`): `AtomSelector` parses
`"(chain A or chain B) and resid 1 to 10"` (an MDTraj-like keyword/range/boolean
vocabulary); tokens are
`chain`/`resid`/`index`/`name`/`protein`/`dna`/`rna`/`backbone`/`sidechain` +
`and`/`or`/`not`/`()`. Used by `DistanceData` (`distance_restr_data.py`) for centroid
groups and `RmsdData` for fit/calc; `name CA` (atom-name, case-insensitive) restricts an
RMSD superposition to backbone, and `name C1'` picks a single nucleic-acid atom for e.g.
an H-bond distance restraint. `name` has its OWN token parser (`_parse_atom_name1`), not
the alphanumeric identifier one, because atom names legally carry a prime; `'` (PDB v3 /
mmCIF), `*` (PDB v2) and `"` (double prime) are folded onto one form by
`normalise_atom_name` on BOTH sides, so prime spelling never decides a match. The
operator guards are duplicated there — `and`/`or`/`not` are ordinary alphanumeric words,
so without rejecting them the name list would swallow the operator.
`backbone`/`sidechain` are MDTraj-like POLYMER
selectors (name-based but gated on polymer type via `_moltype.polymer_type`, which
prefers `AtomRecord.mol_type` and falls back to `resname` — so both flow through the
candidate dict); a ligand atom named "C"/"N"/"O" never matches them.

#### RMSD restraint

(`rmsd_restr_data.py` + `pdb_ref.py`): `RmsdData` resolves a moving
group against a reference structure — `ref_pdb` (PDB) or `ref_cif` (mmCIF), **mutually
exclusive**, both **coordinate-parsed via gemmi** (imported lazily when a reader is called)
by `read_pdb_atoms` / `read_cif_atoms` into the same `PdbAtom` list (a shared `_build_atoms`
applies the per-chain ordinal once, so the two are interchangeable; PDB goes through
`gemmi.read_structure`, mmCIF reads the `_atom_site` loop via `gemmi.cif` preferring the
`auth_*` columns — this keeps the label-only fallback `read_structure` drops) — driving the
Kabsch-superposed RMSD, shaped by a restraint-type block (`harmonic` / `flat-bottomed` /
`flat-bottomed1` / `flat-bottomed2`, the same four types as distance/angle/dihedral). The
superposition ("fit") and measured ("calc")
atoms are selected INDEPENDENTLY by four keys — `atom_selection_target_fit`,
`atom_selection_ref_fit`, `atom_selection_target_calc`, `atom_selection_ref_calc`
(`atom_selection_target` / `atom_selection_ref` are a both-sides shorthand for the
fit+calc pair). **There is NO bare `atom_selection` key** — passing one now RAISES
(it used to be silently dropped, a footgun), so use the suffixed keys. All four omitted ⇒ fit+measure over the
WHOLE structure best-effort (atoms missing from the ref are skipped). `pairing`
**defaults to `align`** (sequence-align polymer chains via **biopython** — `_align.py`
→ `Bio.Align.PairwiseAligner` + BLOSUM62, also lazy-imported — so a homolog ref maps on by
residue; ligands + structures with no polymer fall back to ordinal identity, so the
default is safe everywhere) — set `pairing: identity` to force pure (chain, resid, name)
ordinal pairing. A `name CA` or `backbone` selection superposes on backbone only, which
under align keeps a substituted homolog's side chain from being pinned.
Each RMSD entry takes a `start_sigma` (active once `sigma <= start_sigma`) **and** a
`stop_sigma` (released once `sigma < stop_sigma`; default **-1** = never released): the
active window is `stop_sigma <= sigma <= start_sigma`. `stop_sigma > 0` releases the
restraint for the final low-sigma steps so the model re-idealises geometry the restraint
held distorted — the fix for a **broken peptide bond between a restrained residue and a
FREE unmodeled tail** (`target_rmsd=0` drives the restrained residue onto the ref every
step while the free tail lags and the bond snaps in length AND omega; releasing late lets
the model repair it without losing the global ref bias set over the earlier steps).
At convergence, an isolated RMSD weight does not change that term's minimum; a
finite iteration budget can affect whether it is reached. Releasing the restraint
late addresses the tail problem. **Validated on boltz2: `stop_sigma: 1.0` fully heals the bond (ref Cα-RMSD ~0.3 Å);
the same knob is available on distance + conformer restraints** (see the start_sigma note
below). All tools share sigma_data=16, so the value transfers.

### Conformer: VdW (two categories — intramolecular / intermolecular)

VdW is **not a separate restraint type** — it is the non-bonded term of the **conformer**
restraint, configured under `conformer_restraints_config.vdw` (one of bond/angle/chiral/
plane/cistrans/torsion/vdw). `mode` selects the contact category (default `intermolecular`):

- **Intramolecular** (`mode: intramolecular`): clashes WITHIN one ligand or polymer chain. Static
  ligand pairs exclude all covalent 1-2/1-3/1-4 pairs, regardless of plane membership.
  There is no reference-coordinate cutoff. Ligand pairs are built in
  `featurizer.py` (`_build_intramolecular_vdw`) and carried in `spec.vdw` (`VdwArrays`).
  Scored in the **energy layer → all backends**.
- **Intermolecular** (`mode: intermolecular`): clashes between that ligand and **every
  other molecule** — protein, DNA/RNA, and any other ligand (restrained or not). One
  category, **two implementation halves** depending on whether the other molecule is fixed
  or moving:
  - *Fixed background* (`_build_vdw_config` → `VdwConfig` → optimizers): the partner is
    every non-padding atom NOT in `active_sites` (protein / DNA/RNA / **non-restrained** ligand),
    read from the full coordinate tensor at minimize time and held fixed (it needs no
    gradient). A two-set sorted cell list is rebuilt when the ligand's measured
    displacement exhausts the Verlet skin (complexity in that paragraph below); working
    memory is linear rather than `L * B`. Lives in `optim/torch_optim.py` AND `optim/jax_optim.py`
    (`_vdw_pair_energy` is the shared fixed-width formula, ported to jnp). **torch + jax**
    (numpy is the energy reference only, so it does not run this optimizer term).
  - *Other restrained ligands* (`_build_interligand_vdw` → `VdwArrays`): two ligands that
    each opted into conformer restraints both sit in `active_sites`, so neither is in the
    other's fixed background — this half repels A↔B. Both endpoints move, so autodiff
    drives BOTH apart. Carried in `spec.vdw` **concatenated with the intramolecular rows**
    (same `vdw_energy` term, same conformer gate → all backends + parity for free). Unlike
    intramolecular there is **no topological skip and no `dmax` cutoff** (two ligands'
    `conf_coords` live in independent frames, so a build-time distance is meaningless); all
    cross pairs are listed and the clamp contributes zero beyond contact. Only built when
    ≥2 ligands opted in.

All paths share `weight * clamp(d - scale*contact, max=0)**2` by default;
`use_esd: true` divides the residual by ESD before squaring. `_vdw_chemistry.py`
assigns RDKit `GetRvdw(atomic_number)` radii to ALL atoms, including fixed background
and nonrestrained ligands, exactly as in v0.1.0-a. The unscaled contact is the radius
sum; there is no cap, environment-dependent atom type, hydrogen-bond/metal/dummy
correction, or dictionary radius override. Dictionaries and source graphs still
supply covalent topology. Optional VdW ESD is uniformly 0.2 A. `scale` defaults to
0.775 and multiplies the radius sum. Covalent 1-2/1-3/1-4
exclusions survive disabled geometry terms and apply to dynamic polymer contacts too.
`energy/_nonbonded.py` gathers common contact,
inverse-variance and eligibility tables for BOTH neighbor ranking and energy scoring.
These prepared constants belong to the Torch device/dtype cache; JAX casts table floats to
the query dtype before its cell-list carry. Active pairs include a conformer-restrained atom
against an atom moved by another restraint, while static ligand pairs are never counted twice.
The fixed-background half scores the
neighbour list it rebuilds on measured displacement (see the Verlet-skin paragraph below —
NOT once per diffusion step); restrained-ligand pairs remain statically enumerated. `mode` defaults to **`intermolecular`**. Set `both` to include intramolecular
contacts, or `intramolecular` to select only that category. **The old
`mode: ligand_protein` is REMOVED** — it was only the fixed-background half; it now raises a
migration hint pointing to `intermolecular` (which additionally repels other restrained
ligands), mirroring the rejected `backend:` key. An unknown mode raises. VdW defaults to
weight 1 whenever the conformer block is present; set `vdw: {weight: 0}` to disable it
(see `featurizer._conf_weight`). The `built spec: ...
vdw=Iintra+Jinter+Llig/Mbg/Knn` log breaks the counts down: `intra` = intramolecular, `inter`
+ `lig/bg` together = intermolecular (`inter` = restrained-ligand pairs, `lig/bg` =
fixed background) — confirm `Jinter>0` when you expect ligand-ligand repulsion.
The verbose `finalize vdw=` adds the static rows AND **both** optimizer-only dynamic halves on
**both** backends (torch `TorchRestraintOptimizer.dynamic_vdw_energy`, jax the module-level
`jax_optim.dynamic_vdw_energy`) — it is computed directly, never as `optimizer.energy - static`,
so no float32/float64 cancellation can make it negative, and it is **intentionally UNGATED**:
it reports the residual at the final coordinates regardless of the sigma/step window. The
`finalize` total is `sum(bd[k] for k in BREAKDOWN_KEYS)`, so a new `_TERMS` entry lands in the
total automatically instead of needing a hand-written sum updated.

Dynamic VdW uses `_vdw_runtime.VdwRuntime` on Torch and JAX. Each value/gradient
evaluation checks its own trial coordinates against a Verlet reference. Rebuild when
the maximum Euclidean displacement exceeds `neighbor_skin` (default 2 Angstrom) for
fixed partners, or half the skin for two moving partners. Search radius is at least
`max_contact + neighbor_skin`; `dmax` may request a larger radius. The initial build
is skipped outside the conformer window. Background positions, peptide states and
gates remain fixed for the invocation. Cache changes never restart CG.
`max_neighbors` is an acceleration capacity, not a truncation of the objective.
Requesting one extra candidate detects overflowing query rows; their complete pair
sums and gradients are accumulated in bounded chunks. Directed moving rows each
have weight one half, including overflow rows. Self-pairs are excluded in both sparse
and overflow evaluations, with or without chemical typing. No contact is lost at capacity.
Both halves use the same sort-based spatial cell-list primitive. Normal-density build time is `O(B log B + L log B)`
for moving ligand/polymer atoms `L` against fixed background `B`, and `O(N log N)` for
active-active atoms; energy evaluation is `O(L * max_neighbors)` / `O(N * max_neighbors)`.
Cell buckets are fully traversed and hash collisions are verified, so a collapsed structure
loses no candidates; it degrades to `O(LB)` / `O(N^2)` time in that worst case without
materializing a dense distance matrix.

### Custom restraints (the extension point — `rgi_toolkit/custom/`)

Beyond the nine built-ins, a user can define an **original** restraint as a backend-agnostic
energy `energy(ctx) -> scalar`. Two authoring paths, ONE mechanism:
- **config (expression DSL)**: a `custom_restraints_config` entry with an `energy` formula string
  over a shared vocabulary + named `selections` (e.g. `"(distance(A,B) - distance(C,D))**2"`).
  A selection value may be reference-backed as `refN and <selection>` with an entry-local
  `refs.refN` definition; the same geometry vocabulary consumes it (`distance`/`angle`/`dihedral`/`improper`/`chiral`/
  `centroid`/`rg`/`norm`/`dot`/`coords`/`kabsch`/`rmsd`/`plane` + penalties + math incl.
  periodicity-safe `wrap`; full table in `docs/config.md`). External-reference RMSD is `rmsd(A,B)`
  (prediction A, reference-backed B); rigid superposition is `kabsch(A,B)`; best-fit-plane flatness is
  `plane(A)` (own plane) / `plane(A,B)` (A into B's plane, either argument reference-backable).
  (There is no `ref(sel,r)` function — reference-backing is the `refN and <selection>` string form.)
  Branching is `where(cond, a, b)` **or** the conditional expression `a if cond else b` (`dsl.py`
  lowers `ast.IfExp` to `ctx.where`, and `and`/`or`/`not` to `&`/`|`/negation) — **elementwise, never
  short-circuiting**, which is what keeps it traceable in `lax.scan`. Two consequences: a NaN in the
  DEAD branch poisons the gradient (guard the operand, not the result), and the resolve pass records
  BOTH branches' selections (`_ev` evaluates every child before dispatch, so a conditional formula
  cannot leave the else-branch's groups unresolved). `not` is guarded (`~True == -2` on a Python
  bool, and comparisons DO fold to Python bools on `ResolveContext`); `~` itself is NOT in the
  whitelist.
  `move` is a prediction selection name or list of names; unlisted prediction selections are
  stop-gradient pinned for that custom term, and reference-backed selections are always fixed.
- **code (ctx fn)**: a Python `energy(ctx)` — passed directly (`CombinedRestraints.add_custom(fn=…)`
  / config `{"fn": …}`) or registered (`@custom_restraint("name")`, config `{"use": "name"}`).

Both compile to a **closure** `(active_coords) -> scalar` that the optimizers ADD to the CG
objective (`torch_optim` `energy_fn` / `jax_optim` `_descend.energy_fn`, like the dynamic VdW) with a
per-entry sigma gate — they are NOT array-dispatch terms (`_terms`/`total_energy` are untouched), so
arbitrary formulas with variable selections fit. Package layout: `custom/backends.py` (the `ops`
facade — geometry written ONCE per the `axis=`/`dim=` split, so parity is structural),
`vocabulary.py` (geometry+penalty), `context.py` (`RestraintContext` + the setup-time
`ResolveContext` that records selections via shaped-numpy dummies), `dsl.py` (safe `ast` parse — node
whitelist, no `eval`), `registry.py` (`@custom_restraint`), `data.py` (`CustomData`/`CustomSpec`),
`closure.py` (`build_terms`). Storage: `RestraintSpec.custom: list[CustomSpec]` (Python AST/fn + local
index arrays — NOT numpy term arrays, hence a separate field); `has_custom()` joins `is_active()` /
the solver-run condition / `max_start_sigma()`.

Non-obvious invariants: custom and built-in energies use ordinary centroid derivatives,
so autodiff grad == numpy-FD while every prediction selection is free. `move` pins unlisted
selection blocks with stop-gradient, so pinned cases use torch-vs-jax grad parity instead. The same
exception applies to the three primitives that stop-gradient part of their maths — `kabsch`/`rmsd`
(rotation) and `plane` (normal, via the smallest-eigenvalue eigenvector from `ops.eigh`): a formula using them is
compared torch-vs-jax, not against a numpy FD. In `plane(A,B)` only the normal is fixed — the plane's
CENTRE still carries gradient, so a free `B` is pulled toward `A` unless `move` pins it.
The closure must reduce to a **scalar** (`ops.sum` over batch dims) or `jax.value_and_grad` rejects it.
Selections resolve at setup via a **resolve pass** (run the energy with `ResolveContext`). On CUDA a
custom restraint does NOT force the CG to eager: `gpu_cg`'s artifact is module-global and cannot see
spec-specific closures, so `torch_optim._get_custom_cvg(mode, active_terms)` compiles a **per-optimizer** energy that
wraps the SAME `_torch_cg_gpu._ENERGY_BY_MODE[mode]` base and adds only active custom closures —
so the two dynamic VdW terms (fixed background `mode&1`, active-active polymer `mode&2`) stay inside
the compiled graph instead of dropping the whole CG to eager. Cost of the per-optimizer artifact: one
compile per structure, VdW mode and active custom subset, vs `gpu_cg`'s process-wide reuse.
JAX uses `lax.cond` for custom gates; zero-weight closures are omitted. Disabled formulas
must never be evaluated and multiplied by zero, because an undefined value would still poison gradients. Any
compile failure still degrades to the eager CG, which sums the identical terms. `import
rgi_toolkit` loads NumPy and RDKit; torch/jax are loaded per backend by `get_ops`. Harness:
`tests/test_custom.py` + `tests/test_custom_move.py` (both paths × 3-backend energy/grad
parity + move pinning + jax-scan + torch minimize + DSL safety). Full config surface: `docs/config.md`.

### Base-pair restraints (nucleic-acid Watson-Crick — a config-time macro)

`base_pair_restraints_config` (`base_pair_restr_data.py`, `BasePairData`) is **NOT a new
energy term** — it is a **config-time macro** (mirroring servalcat/Refmac) that EXPANDS each
named nucleotide pair into the existing primitives: one **distance** restraint per WC hydrogen
bond (donor/acceptor atoms + ideal length looked up from a built-in `_WC_ATOMS` table:
G·C / A·T / A·U, plus a G·U wobble that is **opt-in via `pair: GU`**, never auto-detected), plus
(optionally, `coplanar: true` default) one best-fit **plane** restraint over both bases so the
pair stays coplanar. So it reuses the distance + plane energy terms → all backends + parity for
free. Base identity auto-detects from each residue's `resname` (DNA `D`-prefix stripped); pairs
are **user-specified only** (coordinates are noise at high sigma). Expansion happens in
`combined.py` (`bp.resolve_sites(adapter)` → a pre-resolved `DistanceData` list merged into the
distance list + a pre-resolved `PlaneRestraintData` merged into the plane list; both are LOCAL
merges, never in-place on the config, or a config-less re-`setup()` would duplicate them).
Fields: `residue1`/`residue2` (each must resolve to
EXACTLY one residue, else raises), `pair`, `coplanar`, `target` (scalar→harmonic, `[low,high]`→
flat-bottomed, default `(2.7, 3.1)` Å), `weight`, `move` (0/1/2 — `1` docks residue1 onto a fixed
residue2), and the gate window `start_sigma`/`stop_sigma` XOR `start_step`/`stop_step` (applies to
BOTH the H-bond distances AND the coplanarity plane, since the plane is now a standalone
`plane_restraints_config` restraint with its own per-entry gate — it used to ride the shared
conformer gate, so `stop_sigma` released the H-bonds but not the coplanarity; `move` likewise now
pins the other base in the plane fit). `coplanar_slack` maps onto the shared four types:
`0` → `harmonic{target_plane: 0}`, `>0` → `flat-bottomed2{target_plane2: slack}` — numerically
identical to the old one-sided `max(0, rms - slack)`. Verbose setup logs a
SEPARATE line `base_pair=P pairs -> H h-bonds + C coplanar groups` (the generated restraints also
show up in the `distances=` / `n_group_plane=` counts). Full field surface: `docs/config.md`.

### Key design points

- `CombinedRestraints` is **instance-scoped — a fresh `CombinedRestraints()` per
  structure** (this is what makes batch runs / retries correct without leaking the
  previous structure's config). There is no singleton accessor (the old
  `get_instance()`/`reset()` shim was removed).
- `AtomRecord.index` is the atom's **row in the coordinate tensor handed to
  `minimize`** (global flat index, after any reshape); `resid` is the **per-chain
  1-based residue/token ordinal** (resets at each chain) — not the author residue
  number, not a cumulative token index. These two conventions must match across tools.
- `minimize` is gated on `sigma <= start_sigma`. `start_sigma` is set **per distance/RMSD
  entry** (each `distance_restraints_config` / `rmsd_restraints_config` entry) and **once
  for all conformer terms** (`conformer_restraints_config.start_sigma` ->
  `RestraintSpec.conf_start_sigma`). There is **no top-level/global `start_sigma`** (a
  top-level one raises `ValueError`); per restraint it is **optional** and defaults to
  `+inf` when omitted — i.e. active at **every** step (set it, e.g. `1.0`, to act only
  late). When `sigma` exceeds every restraint's `start_sigma` the whole step is skipped.
  **Every** restraint type additionally takes a `stop_sigma` LOWER bound (default **-1** =
  never released, any value `<= 0` is off): the restraint is released for `sigma <
  stop_sigma`, so its active window is `stop_sigma <= sigma <= start_sigma`. It is
  per-distance / per-rmsd entry, and **once for all conformer terms**
  (`conformer_restraints_config.stop_sigma` -> `RestraintSpec.conf_stop_sigma`). The gate
  lives in the shared `_terms.sigma_gate` (per-restraint distance/rmsd) and the conformer
  `cg` in each backend's `_gates` (eager), plus `torch_optim._gated_prepared`
  (compiled GPU). `stop_sigma > start_sigma` (empty window)
  is flagged by `_warn_never_active`.
- **Step window (alternative to sigma):** every windowed entry (distance/rmsd/angle/dihedral/
  custom + the conformer block) also accepts `start_step`/`stop_step` — the same window on the
  **diffusion step index** (`minimize(coords, istep, sigma)`'s `istep`, threaded to the optimizer
  and ANDed into every gate alongside sigma; defaults `-inf`/`+inf` = always-on). A restraint uses
  EITHER the sigma window OR the step window — **mutually exclusive**, enforced at config by the
  shared `_config_util.check_window_exclusive` (raises if both). `stop_step < start_step` (empty)
  raises in `_warn_never_active`. **Step counts differ per tool**, so a step window is NOT portable
  across tools the way a sigma window is (all tools share `sigma_data=16`) — prefer sigma. Plumbing
  mirrors `stop_sigma` exactly: spec arrays `start_step`/`stop_step`, `pack_spec` conf scalars,
  `_terms.sigma_gate` (now `(start_sigma, stop_sigma, start_step, stop_step, mask)`), the VdW gate
  in both optimizers (hand-maintained — not a `_TERMS` entry), and `torch_optim._gated_prepared`'s
  cache key. AF3 threads `istep` via a `jnp.arange(steps)` added to the diffusion `hk.scan` xs.
- Distance restraints: `harmonic`, `flat-bottomed`, `flat-bottomed1`,
  `flat-bottomed2`; only `calc_method=unfixed-absolute` (centroid-based). A distance entry may
  replace at most one group with `ref1 and <selection>` and define it under `refs.ref1`; the
  normal `atom_selectionN` keys are retained. Ref groups are permanently fixed; omitted/`all`/`both`
  moves every prediction group, and explicit `move` indices may select prediction groups only.
  **CG-minimised** with ordinary centroid mean derivatives. For disjoint groups,
  equal per-atom mobility gives the minimum squared-displacement split `N2:N1`.
  The per-entry `move` key picks
  which group moves: `both` (default = minimal-displacement, both move) / `1` (only
  `atom_selection1`'s group) / `2` (only `atom_selection2`'s) — `1`/`2` PIN the other group via
  `_move_centroid(free=0)` (`stop_gradient`, the same mechanism as the group-restraint `move`),
  e.g. move only a ligand toward a fixed pocket. It shares the angle/dihedral `move` VOCABULARY
  (parsed once by `_config_util.parse_move_indices`), so `both`/`all`/`[1,2]`/`"1,2"` all mean
  both, and `[1]`/`[2]` alias `1`/`2`; distance has only 2 groups, so `[1,3]` (index out of
  range) raises. It is a per-restraint `move_mode` int (0/1/2) threaded into the distance leaf
  via `_TERMS`. For a single / disjoint restraint every mode
  reaches the exact target; minimal-displacement is **exactly reproduced only for single /
  disjoint** restraints (a coupled/shared atom settles at the CG joint minimum, not the closed-form
  split) **and only for the small per-step moves of real diffusion**: a single LARGE one-shot move
  can let the moving group cross past the other to the reflected, equal-energy solution (e.g. `move:2`
  landing the group at `-target` instead of `+target`) — the centroid **gap always reaches target**,
  but the split *direction* is not guaranteed for big moves. Harmless in the multi-step diffusion loop
  (each step's move is small, staying in the minimal-displacement basin); the small-move split is
  verified in `test_optim`. Each entry also takes a per-entry `weight` (default 1.0): now the usual **least-squares
  weight** (CG jointly minimises `Σ wᵢ·δᵢ²`), replacing the old closed-form Jacobi weighted-average.
  So `weight` is a **NO-OP for a single / disjoint restraint** (target reached regardless), and only
  re-balances an atom shared by **over-constrained coupled** restraints, where it settles
  `B = (t1*w1 + t2*w2)/(w1+w2)` — same as angle/dihedral `weight` (a no-op at full CG convergence
  for a lone restraint). Distance is a per-entry `_TERMS` gate (like rmsd/group), so it is in the
  CG objective and the GPU pre-gate; its finalize energy comes from the same `energy_breakdown`.
- Group angle/dihedral/improper restraints (`angle_restraints_config` 3 groups / vertex=group2;
  `dihedral_restraints_config` 4 groups / axis=group2-3; `improper_restraints_config` uses the
  same signed angle as a distinct out-of-plane term): restrain the angle/dihedral/improper of
  the groups' centroids. Reference groups use the same `refN and <selection>` values: angle
  entries allow up to two distinct refs and dihedral/improper entries up to three, each fitted
  independently. On these ref-geometry closures, omitted/`all`/`both` moves all prediction groups;
  explicit `move` indices pin unlisted prediction groups and cannot select a reference group.
  The config surface MIRRORS the distance restraint — the four types
  `harmonic{target_angle}` / `flat-bottomed{target_angle1,target_angle2}` / `flat-bottomed1`
  / `flat-bottomed2` (dihedral uses `target_dihedral*`; improper uses `target_improper*`), plus the `move` key. Targets are in
  **DEGREES** by default — set `unit: radians` on the entry to give them in radians instead
  (single conversion point in `group_geom_restr_data._parse_geom_type`); stored internally as
  radians either way. The spec carries
  `target1/target2/geom_type` (reusing the distance `DIST_TYPE_CODES`) + `move_free` (a
  per-group `(n, n_groups)` {0,1} mask). `weight` defaults 1.0; per-restraint
  `start_sigma`/`stop_sigma` like distance/rmsd. Like distance these are **CG-solved
  energy terms** using ordinary mean derivatives and `_move_centroid` pinning. The energy depends
  only on the centroids, so every atom in a free group gets the same gradient → the CG translates
  it rigidly (verified in `test_backend_parity`). The dihedral `harmonic` wraps the deviation
  to +-180 (periodicity-safe); flat-bottomed enforces `target1<target2` so a window can't
  straddle +-180. **`move`** selects which groups are free (the rest pinned); it can free
  SEVERAL at once (`move: [1,4]` / `"1,4"`). The DEFAULT (omitted) moves the arms and pins
  the anchor — angle frees groups 1+3 (vertex 2 pinned), dihedral frees 1+4 (axis 2+3
  pinned); `move: all` frees every group. It is implemented IN THE ENERGY: pinned groups'
  centroids are `stop_gradient`/`.detach()`'d (the rmsd `_kabsch_R` pattern), so the value is
  unchanged (all-backend parity) but the CG doesn't move them — so `move_free` flows through
  `_TERMS` to the leaf fn (numpy ignores it, value-only). Their `_TERMS` gate is `"group"` — any gate other than `conf`/`dist` means
  per-restraint sigma gate + ALWAYS in the solver (like `rmsd`); such keys are collected in
  `_terms.PER_ENTRY_KEYS`, which the torch GPU pre-gate (`torch_optim._gated_prepared`) folds
  + keys its compile cache on (so a new per-entry term can't silently go ungated on the
  compiled GPU path — a bug CPU CI can't catch). Solver-run condition in both optimizers ORs
  in `has_group_angle()/has_group_dihedral()/has_group_improper()`. `move!=both` stop-gradients pinned groups, so
  its grad parity is torch-vs-jax (not numpy-FD) — the rmsd carve-out (`test_optim`).
  Caveat: a degenerate geometry — coincident centroids, or centroid1-centroid2-centroid3 collinear for the
  dihedral — gives a near-zero / ill-defined gradient (same failure mode as the conformer
  cistrans; the clip/atan2 guards keep it finite but it won't move), so pick groups whose
  centroids are non-collinear. Every free atom within a group receives the same
  gradient, so an isolated group translates rigidly. The `1/N` mean derivative is
  retained; unrestricted line search chooses the step length. Free-group gradients
  are checked against independent finite differences and custom energy closures.
  Weights can affect convergence speed and the compromise between competing terms.
- Top-level `import rgi_toolkit` must not pull a compute backend — keep heavy imports lazy
  inside the backend modules. The eager imports include **numpy + rdkit**
  (`featurizer.py` `from rdkit import Chem`, and `__init__` imports `featurizer`); torch,
  jax, gemmi and biopython stay unloaded until needed. Verify with
  `.venv/bin/python -c "import sys, rgi_toolkit; print([m for m in ('torch','jax','gemmi','Bio') if m in sys.modules])"`.
- GPU tests are marked `@pytest.mark.gpu` and excluded in CI.
