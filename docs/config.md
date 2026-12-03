# `restraints_config` reference

[Documentation index](README.md)

Every RGI tool is driven by one `restraints_config` dict: a YAML/JSON block
for Boltz, Protenix, Chai, AlphaFold3, OpenFold3, OpenDDE, RoseTTAFold3, and BioEmu2, or a Python
dict for ESMFold2. See each tool's guide for where to place it.
This page covers built-in geometry, conformer and RMSD restraints, and custom
expressions or Python functions,
including optional terms beyond the paper's benchmark configuration.
Each documented key includes its type, default, allowed values, and meaning.

Omitted keys fall back to their documented defaults. Unknown top-level keys and unknown conformer
keys raise an error. Unknown keys inside individual restraint entries are logged and ignored, so
check their spelling against this page. Source of truth:
`src/rgi_toolkit/{config,distance_restr_data,group_geom_restr_data,ref_geom_restr_data,ref_config,featurizer,rmsd_restr_data,pdb_ref,_align,selection}.py`.
Standalone planes use `plane_restr_data.py`; polymer targets use `polymer.py`,
`monlib_geom.py`, and `_polymer_torsions.py`. Custom geometry is defined in
`custom/vocabulary.py`.

## Quick navigation

- [Config shape](#shape) and [top-level keys](#top-level-keys)
- [Computational cost](#computational-cost-current-implementation)
- [Activation windows](#sigma-gating-start_sigma--stop_sigma)
- [Atom-selection DSL](#atom-selection-dsl) and [penalty shapes](#penalty-shapes-shared)
- [Distance](#distance_restraints_config-list), [group angle](#angle_restraints_config-list),
  and [group dihedral](#dihedral_restraints_config-list)
- [Group improper](#improper_restraints_config-list), [group chirality](#chiral_restraints_config-list),
  and [standalone planes](#plane_restraints_config-list)
- [Conformer geometry and VdW](#conformer_restraints_config-single-dict)
- [Ligand force-field selection](#ligand-force-field-selection)
- [Conformer planes and torsions](#plane-and-torsion-terms),
  [polymer dictionary targets](#polymer-targets-and-monomer_library),
  and [VdW modes](#van-der-waals-repulsion)
- [RMSD](#rmsd_restraints_config-list)
- [Custom restraints](#custom_restraints_config-list)
- [Python custom restraints](#python-functions-and-registration)

## Shape

```yaml
restraints_config:
  # --- top-level knobs ---
  verbose: ...        # bool
  gpu: ...            # bool
  compile_cpu: ...    # bool, PyTorch CPU compilation (default true)
  method: ...         # "CG" | "l-bfgs"
  line_search: ...    # CG only: "strong-wolfe" (default) | "armijo"
  max_iter: ...       # int
  gtol: ...           # nonnegative finite float, default 1e-5
  # --- restraints (each block optional) ---
  distance_restraints_config: [ ... ]   # list
  angle_restraints_config:    [ ... ]   # list  (group-centroid angle)
  dihedral_restraints_config: [ ... ]   # list  (group-centroid dihedral)
  improper_restraints_config: [ ... ]   # list  (ordered group-centroid improper)
  chiral_restraints_config:   [ ... ]   # list  (signed group-centroid volume)
  plane_restraints_config:    [ ... ]   # list  (selected atoms, not centroids)
  conformer_restraints_config: { ... }  # single dict (ligand or polymer geometry)
  rmsd_restraints_config:     [ ... ]   # list
  custom_restraints_config:   [ ... ]   # list  (formula or Python function)
```

A restraint type is active only if its block is present (and, for conformer terms, the term's
`weight > 0`).

The documented restraint types are distance, angle, dihedral, improper, chiral,
plane, conformer, RMSD, and custom energies. Standalone chiral and plane entries
do not require conformer opt-in. `custom_restraints_config` defines a differentiable
loss as a mathematical formula or a Python function.

## Top-level keys

| key | type | default | meaning |
|---|---|---|---|
| `verbose` | bool | `false` | Log the built spec (per-restraint counts) at setup and per-term energies at finalize. Strongly recommended — it is how you confirm a restraint was actually built. |
| `gpu` | bool | `true` | Torch **device**: `true` = accelerator (default), `false` = CPU. It does **not** change the backend. (Inert for AF3, which always runs the JAX minimizer on the model's device.) Accepts `true/false` and the strings `1/0/yes/no/on/off`. |
| `compile_cpu` | bool | `true` | Compile the PyTorch CPU objective, gradient, and CG trial statistics. Set `false` to use eager evaluation. The first call can be slower; repeated calls with the same shapes can amortize compilation. Does not change the device or JAX execution. |
| `method` | str | `"CG"` | Optimizer: `"CG"` (nonlinear conjugate gradient) or `"l-bfgs"` (opt-in). |
| `line_search` | str | `"strong-wolfe"` | CG only: `"armijo"` or `"strong-wolfe"`. Omit this key with L-BFGS. |
| `max_iter` | int | `100` | Nonnegative maximum optimizer iterations per denoising step, shared by all methods. |
| `gtol` | float | `1e-5` | Nonnegative finite gradient tolerance for CG and L-BFGS on both backends. Smaller values request tighter optimization. |

Torch compiles eligible objective and gradient calculations. Compilation failures
fall back to eager evaluation. `compile_cpu: false` disables CPU compilation;
`RGI_DISABLE_COMPILE=1` disables Torch compilation. The first compiled call can
be slower, while repeated calls reuse compiled artifacts. JAX uses its JIT path.
On CUDA with PyTorch 2.8 or 2.13, small restraint problems run the whole solver as one
CUDA graph. Before its first use, a short probe builds such a graph in a child process,
so that a driver that cannot build it is detected without terminating the prediction;
the verdict is cached per driver, PyTorch, CUDA and device in
`$RGI_TOOLKIT_CACHE/cuda_graph_probe.json` (default `~/.cache/rgi_toolkit`). If the
probe fails, the compiled optimizer is used instead.

Choose one of these three configurations inside `restraints_config`:

```yaml
method: CG
line_search: armijo
```

```yaml
method: CG
line_search: strong-wolfe
```

```yaml
method: l-bfgs
```

Omitting both keys selects CG with Strong Wolfe. Armijo restores the historical
backtracking search and stops when the relative energy change is below `1e-9`;
this is reported as `FUNCTION_TOLERANCE`, distinct from gradient convergence.
Strong Wolfe retains the SciPy-style PR+ solver and its gradient-based stopping rule.
CG and L-BFGS default to a gradient tolerance of `1e-5` on both backends.
Set `gtol: 1e-8` inside `restraints_config` to request a tighter threshold.
CG and Torch L-BFGS use the gradient infinity norm; JAX L-BFGS retains its
library's Euclidean gradient norm. For CG the default matches SciPy;
Armijo additionally has the energy-change stop.
This threshold bounds the gradient, not the distance or angle error; large groups
can retain a measurable residual because their centroid gradients are divided by
the number of atoms.
Tightening `gtol` does not increase `max_iter`, remove other stopping rules,
or guarantee a zero loss for competing restraints or a local minimum.
L-BFGS uses the backend library's line search; an explicit `line_search` key with
L-BFGS raises an error.

**There is no `backend` key** — the compute backend (torch / jax) is **inferred from how the
engine is invoked**, not configured: a JAX tool (AF3) grabs the pure minimizer via
`get_minimizer()` → jax; every other tool calls `minimize(coords)`, where a torch/numpy array →
torch. A leftover `backend:` key raises with a migration hint. (`gpu` above still selects the
torch *device*.) There is no numpy optimizer (numpy is the energy reference only).

**There is no top-level `start_sigma` / `stop_sigma`** — setting one at the top level raises. They
are per-restraint (see below).

Parsing rejects multiple penalty-type blocks on one entry, fractional or boolean
`move` indices, malformed blocks, and nonfinite weights, targets or slacks. Activation
windows may use infinite bounds but cannot contain NaN or be empty. These checks run
before any adapter or reference-structure processing.

## Computational cost (current implementation)

The orders below describe the tensors actually evaluated by the current torch/JAX kernels, not
only the underlying geometry formula. In particular, variable-length groups are padded to the
widest group in the same restraint category, so the maximum padded width appears in the cost.
The SVD used by RMSD/Kabsch is always on a **3 x 3** matrix and is therefore
constant work per entry; gathering, centring, and covariance construction remain
linear in the number of selected atoms.

Let `Q` be the number of objective/gradient evaluations made by the optimizer in one diffusion
step, and let `N_active` be the number of optimized atoms. `Q` is usually a multiple of the
CG/L-BFGS iteration count because line search may evaluate the objective more than once. Apart from
the dynamic VdW neighbour-list build, the repeated cost of one diffusion step is

```text
O(Q * (N_active + sum(active restraint-kernel costs below))).
```

The common `N_active` term covers gradient-vector production and optimizer vector algebra; it is
not attributable to one restraint. Reverse-mode autodiff changes constant factors and retained
working storage, but not these asymptotic time orders. A batch dimension multiplies every listed
time and transient working-tensor cost by the batch size; the prepared restraint/spec arrays
themselves are shared across the batch.

| config path / term | notation | one objective + gradient evaluation | stored term arrays | implementation detail |
|---|---|---:|---:|---|
| `distance_restraints_config` | `R` entries, padded group width `G` | `O(RG)` | `O(RG)` | Two centroids per entry; the factor 2 is constant. |
| `angle_restraints_config` | `R` entries, padded group width `G` | `O(RG)` | `O(RG)` | Three group centroids plus one constant-size angle. |
| `dihedral_restraints_config` | `R` entries, padded group width `G` | `O(RG)` | `O(RG)` | Four group centroids plus one constant-size torsion. |
| `improper_restraints_config`, `chiral_restraints_config` | `R` entries, padded group width `G` | `O(RG)` | `O(RG)` | Four centroids followed by an ordered torsion or scalar triple product. |
| `plane_restraints_config` | `R` entries, maximum pooled atom count `G` | `O(RG)` | `O(RG)` | One covariance and 3 x 3 eigendecomposition per plane. |
| conformer `bond` | `B` bond tuples | `O(B)` | `O(B)` | Each tuple gathers two atoms. |
| conformer `angle` | `A` angle tuples | `O(A)` | `O(A)` | Each tuple gathers three atoms. |
| conformer `chiral` | `C` chiral tuples | `O(C)` | `O(C)` | Each tuple gathers four atoms and evaluates one scalar triple product. |
| conformer `cistrans` | `T` tuples per term | `O(T)` | `O(T)` | Each tuple gathers four atoms. |
| conformer `torsion` | `T` tuples | `O(T)` | `O(T)` | Four-atom periodic torsions, separate from E/Z tuples. |
| conformer `plane` | `P` planes, padded atom count `G` | `O(PG)` | `O(PG)` | Whole atom groups and constant-size plane fits. |
| `rmsd_restraints_config` | `R` entries, maximum padded fit/calc widths `F` / `C` | `O(R(F + C))` | `O(R(F + C))` | One 3 x 3 Kabsch SVD per entry; it is not `O(F^3)` or `O(C^3)`. |
| built-in `refN and ...` variant | total prediction/reference group atoms `G`, reference-fit atoms `F` | `O(G + F)` per reference access | `O(G + F)` | These entries use a closure. A configured fit recomputes a 3 x 3 Kabsch transform; without a fit the `F` term is absent. |
| `custom_restraints_config` | `C_expr` = sum of the executed primitive/array costs | `O(C_expr)` | expression-dependent | Centroid geometry, `rg`, `plane`, `kabsch`, and `rmsd` are linear in the selected group sizes; matrix decompositions are 3 x 3. Repeated calls are recomputed, and `where`/conditional expressions evaluate **both** branches. |

The table starts after atom selections and reference pairings have been resolved. That one-time
setup scans the target atom records once per selection (`O(S * N_target)` for `S` selections).
Sequence-aligned references additionally have worst-case `O(UV)` dynamic-programming work for
target/reference polymer lengths `U` and `V`. Ligand conformer setup may also run the selected
RDKit force field for at most 200 iterations; that library-dependent cost does not recur inside CG.

### VdW cost breakdown

For the protein–ligand setting, restrained ligand atoms are queried against the
fixed protein background. Let `L` be the number of moving ligand atoms, `B` the
background atom count, and `K = max_neighbors` the sparse capacity. At ordinary
density, cell-list construction costs `O(B log B + L log B)` and an objective
evaluation costs `O(LK)`. Overflow rows use complete background sums. A collapsed
structure can require `O(LB)` work, without allocating a dense distance matrix.

Intramolecular ligand pairs are stored explicitly after covalent exclusions;
their count can grow as `O(L^2)`. Intermolecular pairs between restrained ligands
are also explicit, with `O(L_i L_j)` pairs for ligands `i` and `j`. Dynamic
active-active contacts involving restrained polymer atoms use a cell list:
ordinary-density construction is `O(N log N)` and evaluation is `O(NK)` for
`N` active atoms, with complete pair sums on overflow.

When every restraint is outside its sigma window, minimization is skipped.

## Sigma gating: `start_sigma` & `stop_sigma`

Diffusion runs from a high noise level (`sigma`) down to ~0. Each restraint is gated to a `sigma`
window:

- **`start_sigma`** (float) — the restraint is active only once `sigma <= start_sigma`. **Omitted →
  `+inf`** (active at *every* step). Set e.g. `1.0` to act only late in denoising. The example value
  `99999999` is "always on".
- **`stop_sigma`** (float) — the restraint is **released** once `sigma < stop_sigma`. **Omitted →
  `-1`** (never released; any value `<= 0` means off).
- **Active window:** `stop_sigma <= sigma <= start_sigma`. `stop_sigma > start_sigma` is an empty
  window and **raises** (a silent no-op would read as "satisfied").

Where they live: **once per standalone geometry, RMSD, or custom entry**, and **once
for all conformer terms** (`conformer_restraints_config.start_sigma` / `.stop_sigma`). When `sigma`
exceeds every active restraint's `start_sigma`, the whole minimization step is skipped (cheap at high
noise).

Alternatively, use `start_step` / `stop_step` for an inclusive diffusion-step window
(defaults `-inf` / `+inf`). An entry or conformer block cannot specify both step and
sigma windows. Step indices depend on the predictor's sampling schedule.

The RMSD restraint's `stop_sigma` has a specific use: releasing it late (e.g. `1.0`) lets the model
re-idealise geometry the restraint held distorted — the fix for a peptide bond broken at a
restrained-residue / free unmodeled-tail boundary.

## Atom-selection DSL

Atom groups are chosen with a small boolean language (`selection.py`). Precedence: `not` > `and` >
`or`; parenthesise to override.

| token | matches | example |
|---|---|---|
| `chain <ids>` | atoms in the listed chain IDs | `chain A` · `chain A B` |
| `resid <n…>` / `resid A to B` | residues by **per-chain 1-based ordinal** | `resid 5` · `resid 1 to 84` · `resid 1 3 7` |
| `index <n…>` | atoms by **flat row** in the coordinate tensor | `index 42` |
| `name <names>` | atom name, case-insensitive; a prime may be written `'`, `*` or `"` and matches either spelling in the structure | `name CA` · `name N CA C O` · `name C1'` · `name O2*` |
| `protein` / `dna` / `rna` | atoms of that polymer type | `protein` |
| `backbone` / `sidechain` | polymer backbone / sidechain heavy atoms (gated on polymer type; a ligand atom named "C" never matches) | `backbone and chain A` |
| `and` / `or` / `not` / `( )` | boolean composition | `chain A and (resid 5 to 84 or resid 186 to 224)` |

**Critical convention:** `resid` is the **per-chain 1-based ordinal** — it resets at each chain, and
a ligand atom gets its own ordinal. It is **not** 0-based and **not** the author residue number.
Always qualify protein groups with `chain A and (...)`, or a bare `resid` range will also match the
ligand chain's atoms with the same ordinal. This convention is identical across all tools.

## Penalty shapes (shared)

Every built-in restraint is defined by the same squared penalty,

```math
E = \sum_i w_i\,\delta_i^2
```

where $w_i$ is the entry `weight` and $\delta_i$ is the deviation of a measured quantity $x$ (a
distance, angle, volume, …) from its target. Four block names choose how $\delta$ is shaped:

| block | $\delta$ | effect |
|---|---|---|
| `harmonic` | $x - t$ | penalise any deviation from $t$ |
| `flat-bottomed` | $0$ for $t_1 \le x \le t_2$; $x - t_1$ below; $x - t_2$ above | no penalty inside the window |
| `flat-bottomed1` | $`\min(0,\, x - t_1)`$ | lower bound — penalise only $x \lt t_1$ |
| `flat-bottomed2` | $`\max(0,\, x - t_2)`$ | upper bound — penalise only $x \gt t_2$ |

The same four shapes drive the `distance`, `angle`, `dihedral`, and `rmsd` blocks.
Their target keys are `target_distance`, `target_angle`, `target_dihedral`, and
`target_rmsd`, with `…1` / `…2` for the flat-bottomed bounds.
The **conformer** geometry terms use the flat-bottomed shape with a symmetric `slack`:
$\delta = 0$ within $\pm$`slack` of the RDKit-ideal value, quadratic outside (`slack = 0` $\Rightarrow$ pure harmonic).

`distance` is part of the same CG objective as every other restraint. Centroids use
ordinary mean derivatives (`1/N` per atom), so the supplied gradient agrees with the
reported scalar energy. An unrestricted line search chooses the step length and can
move large groups at the default weight. For a single disjoint distance restraint,
equal per-atom mobility gives the minimum squared-displacement split (`s1:s2=N2:N1`).
Weights balance competing restraints; they can also change convergence speed under
a finite iteration budget. Pinned groups retain their coordinates.

## `distance_restraints_config` (list)

Pulls the **centroid distance** between two atom groups toward a target. Each free
atom in one group receives the same mean derivative, giving rigid translation when
no other term acts on that group. CG optimizes all active energies together.

The measured quantity is the distance between the two groups' centroids,

```math
d = \lVert c_2 - c_1 \rVert, \qquad c_k = \frac{1}{|G_k|}\sum_{a \in G_k} x_a
```

(a plain masked-mean centroid), shaped by one of the penalty blocks below (see Penalty shapes).
`harmonic` drives the distance toward $d = t$ with CG (gradient tolerance `gtol`;
see [optimizer settings](#top-level-keys)).

| key | type | default | meaning |
|---|---|---|---|
| `atom_selection1` | str | — (required) | group 1 (selection DSL) |
| `atom_selection2` | str | — (required) | group 2 |
| `start_sigma` | float | `+inf` | activation upper bound (see Sigma gating) |
| `stop_sigma` | float | `-1` | release lower bound |
| `move` | `"both"`/`"all"`/`1`/`2`/`[1,2]`/`"1,2"` | `"both"` | which group the correction moves: `both` (= `all` = `[1,2]`) = minimal-displacement split; `1` / `2` (or `[1]` / `[2]`) move only that group and **pin** the other (e.g. move a ligand toward a fixed pocket). Shares the list/comma vocabulary of the angle/dihedral `move`; distance has 2 groups so only indices 1–2 are valid (`[1,3]` raises) |
| `weight` | float | `1.0` | relative strength. **No-op for a single restraint or disjoint groups** (each reaches its exact target regardless). Only bites when an atom is the **sole mover** of two **over-constrained coupled** restraints (each pinning its other group), where the shared atom settles `w₁:w₂` between the two targets (e.g. `2` vs `1` → 2:1). Not a soft "strength" knob in the common case |
| one restraint-type block | dict | — (required) | the penalty (below) |

Restraint-type block (exactly one):

| block | params | behaviour |
|---|---|---|
| `harmonic` | `target_distance` | quadratic penalty everywhere toward the target |
| `flat-bottomed` | `target_distance1`, `target_distance2` | no penalty inside `[d1, d2]` (needs `d1 < d2`) |
| `flat-bottomed1` | `target_distance1` | penalise only below `d1` |
| `flat-bottomed2` | `target_distance2` | penalise only above `d2` |

### Reference groups

A distance entry may use one external structure. Keep both normal group keys; prefix the
reference-side value with `ref1 and`, then define `refs.ref1`. The suffix is evaluated on
the reference structure. At least one group must remain a prediction selection. Reference
groups are fitted independently, held fixed, and do not pull their fit anchors.
`move` controls prediction groups only: omit it or use `all`/`both` to move every prediction
group, or give prediction-side group indices. Selecting a reference group raises.

```yaml
distance_restraints_config:
  - atom_selection1: "chain A and resid 120"
    atom_selection2: "ref1 and chain A and resid 200"
    refs:
      ref1:
        ref_cif: template.cif
        atom_selection_target_fit: "chain A and resid 1 to 80 and backbone"
        atom_selection_ref_fit: "chain A and resid 1 to 80 and backbone"
        pairing: align
        best_effort: true
    harmonic: {target_distance: 5.0}
```

## `angle_restraints_config` (list)

The **angle of 3 group centroids**, with the vertex at group 2 — the group-centroid analogue of the
distance restraint, distinct from the per-ligand-atom conformer `angle` term. CG-solved; rigid group
motion (the centroid-only energy gives every atom in a free group the same gradient, so the group
translates as a unit) means `weight: 1.0` drives any group size.

The measured quantity is the angle at centroid $c_2$ (with $c_k$ the centroid of group $k$),

```math
\theta = \arccos\left( \frac{(c_1 - c_2)\cdot(c_3 - c_2)}{\lVert c_1 - c_2 \rVert\,\lVert c_3 - c_2 \rVert} \right)
```

penalised by $`E = \sum w\,\delta^2(\theta)`$ with the usual shapes (see Penalty shapes). Targets are in **degrees**
by default — set `unit: radians` on the entry to give them in radians (stored internally as radians
either way).

| key | type | default | meaning |
|---|---|---|---|
| `atom_selection1..3` | str | — (required) | the three groups; group 2 is the vertex |
| `start_sigma` / `stop_sigma` | float | `+inf` / `-1` | sigma gating |
| `unit` | `"degrees"`/`"radians"` | `"degrees"` | unit of the target angle(s) for this entry |
| `weight` | float | `1.0` | energy scale |
| `move` | `"all"` / int / list / `"1,3"` | arms (1,3) free, vertex (2) pinned | which groups are free; the rest are pinned (stop-gradient). `"all"` frees every group |
| one restraint-type block | dict | — (required) | `harmonic {target_angle}` or `flat-bottomed{,1,2}` with `target_angle1` / `target_angle2` (degrees, or radians if `unit: radians`) |

### Reference groups

An angle entry may use up to two distinct references. Write each reference group as
`refN and <selection>` and define the corresponding `refs.refN`. Each reference has its own
structure and optional fit configuration, so groups from different fitted structures can be
combined in one angle. At least one of the three groups must use prediction atoms. `move`
accepts prediction-side group indices; omitted/`all`/`both` moves every prediction group, while
selecting a
reference group raises.

```yaml
angle_restraints_config:
  - atom_selection1: "chain A and resid 10"
    atom_selection2: "ref1 and chain A and resid 20"
    atom_selection3: "chain B and resid 30"
    refs:
      ref1: {ref_cif: state1.cif}
    move: 1  # move group 1; group 3 is pinned and group 2 is a fixed reference
    harmonic: {target_angle: 90.0}
```

## `dihedral_restraints_config` (list)

The **dihedral of 4 group centroids**, about the axis through groups 2–3 — the group-centroid
analogue of the distance restraint, distinct from the per-atom conformer `cistrans` term.
CG-solved; `weight: 1.0` drives any group size, as for the angle.

The measured quantity is the dihedral angle $\phi$ of the four centroids $c_1, c_2, c_3, c_4$ about
the axis through $c_2$ and $c_3$ (with $c_k$ the centroid of group $k$),

```math
\phi = \mathrm{atan2}\big( (\hat{b}_2 \times n_1)\cdot n_2,\; n_1 \cdot n_2 \big)
```

with the bond and normal vectors

```math
b_1 = c_2 - c_1, \quad b_2 = c_3 - c_2, \quad b_3 = c_4 - c_3
```

```math
n_1 = b_1 \times b_2, \quad n_2 = b_2 \times b_3, \quad \hat{b}_2 = b_2 / \lVert b_2 \rVert
```

This is the IUPAC sign convention used by RDKit and PyMOL (range $\pm 180^\circ$); releases before
v0.6.0 used the opposite sign, so signed targets written for them must be negated. It is penalised by
$`E = \sum w\,\delta^2(\phi)`$ (see Penalty shapes). The `harmonic` shape is **periodicity-safe**: the
deviation $\phi - t$ is wrapped to $[-180^\circ, 180^\circ]$ before squaring, so e.g. $+179^\circ$
and $-179^\circ$ count as a $2^\circ$ difference. The `flat-bottomed` shapes use the raw angle and
therefore **cannot straddle $\pm 180^\circ$** (`target_dihedral1 < target_dihedral2` is enforced).
Targets in **degrees** by default (`unit: radians` to override).

| key | type | default | meaning |
|---|---|---|---|
| `atom_selection1..4` | str | — (required) | the four groups; groups 2–3 are the axis |
| `start_sigma` / `stop_sigma` | float | `+inf` / `-1` | sigma gating |
| `unit` | `"degrees"`/`"radians"` | `"degrees"` | unit of the target dihedral(s) for this entry |
| `weight` | float | `1.0` | energy scale |
| `move` | `"all"` / int / list / `"1,4"` | ends (1,4) free, axis (2,3) pinned | which groups are free; the rest are pinned (stop-gradient). `"all"` frees every group |
| one restraint-type block | dict | — (required) | `harmonic {target_dihedral}` or `flat-bottomed{,1,2}` with `target_dihedral1` / `target_dihedral2` (degrees, or radians if `unit: radians`) |

### Reference groups

A dihedral entry may use up to three distinct references. Write each reference group as
`refN and <selection>` and define the corresponding `refs.refN`. Each reference is fitted
independently, so one dihedral may combine prediction atoms with groups from up to three
external structures. At least one group must use prediction atoms. `move` accepts only
prediction-side group indices; omitted/`all`/`both` moves all prediction groups. Selecting a
reference
group raises.

```yaml
dihedral_restraints_config:
  - atom_selection1: "chain A and resid 10"
    atom_selection2: "ref1 and chain A and resid 20"
    atom_selection3: "chain B and resid 30"
    atom_selection4: "chain C and resid 40"
    refs:
      ref1: {ref_cif: state1.cif}
    move: [1, 4]  # groups 1 and 4 move; group 3 is pinned
    harmonic: {target_dihedral: 180.0}
```

## `improper_restraints_config` (list)

An improper restraint uses four ordered group centroids and the same signed-angle
calculation as `dihedral_restraints_config`. It has its own configuration and
`group_improper` energy term. It does not infer a central atom, reorder the groups,
or fit a plane; use the quartet order appropriate to the intended geometry.

| key | type | default | meaning |
| --- | --- | --- | --- |
| `atom_selection1..4` | str | required | Four ordered groups; the angle is about the group 2–3 axis |
| `unit` | `"degrees"` / `"radians"` | `"degrees"` | Units for the target and bounds |
| one penalty block | dict | required | `harmonic: {target_improper: ...}` or `flat-bottomed{,1,2}` with `target_improper1` / `target_improper2` |
| `move` | `"all"` / int / list / comma-separated str | `[1, 4]` | Free groups; groups 2 and 3 are pinned by default |
| `weight` | float | `1.0` | Multiplier on the squared residual |
| `start_sigma` / `stop_sigma` | float | `+inf` / `-1` | Per-entry activation window; a step window may be used instead |

Harmonic deviations wrap to `[-pi, pi]`. Flat-bottomed intervals are ordered
intervals and cannot cross the `-180°` / `+180°` boundary. For example, the
following ordered peptide quartet is driven toward an improper angle of 180°:

```yaml
improper_restraints_config:
  - atom_selection1: "chain A and resid 25 and name CA"
    atom_selection2: "chain A and resid 25 and name C"
    atom_selection3: "chain A and resid 25 and name O"
    atom_selection4: "chain A and resid 26 and name N"
    harmonic: {target_improper: 180.0}
    move: all
```

Choose the quartet order and target together; permuting the quartet can change the
angle. Coincident or collinear groups can make its gradient ineffective, as for
the ordinary dihedral. Reference groups use the
[same syntax as dihedrals](#reference-groups-2), with up to three distinct
references. References remain fixed; omitted `move` on a reference-containing
entry frees all prediction groups.

## `chiral_restraints_config` (list)

This standalone restraint measures the signed scalar triple product of four
group centroids, with group 1 as the center:

```math
V = (c_2-c_1)\cdot\big((c_3-c_1)\times(c_4-c_1)\big).
```

Targets are in **Å³**, without division by six. The sign follows the ordered
groups, not an automatic R/S assignment. Swapping two of groups 2–4 reverses it.
This entry is independent of the automatically generated conformer `chiral` term
and requires no ligand or polymer conformer opt-in.

| key | type | default | meaning |
| --- | --- | --- | --- |
| `atom_selection1..4` | str | required | Center followed by the three ordered neighbor groups |
| one penalty block | dict | required | `harmonic: {target_chiral: ...}` or `flat-bottomed{,1,2}` with `target_chiral1` / `target_chiral2`, all in Å³ |
| `move` | `"all"` / int / list / comma-separated str | all four groups | Groups that receive the term's gradient |
| `weight` | float | `1.0` | Multiplier on the squared volume residual |
| `start_sigma` / `stop_sigma` | float | `+inf` / `-1` | Per-entry activation window; a step window may be used instead |

There is no angular conversion; supplying `unit` raises an error. The target
below illustrates a signed volume of 2.5 Å³. Choose its sign and magnitude from
the intended geometry in the same atom order, and replace the example names with
atoms present in the input.

```yaml
chiral_restraints_config:
  - atom_selection1: "chain B and name C1"
    atom_selection2: "chain B and name C2"
    atom_selection3: "chain B and name N1"
    atom_selection4: "chain B and name O1"
    harmonic: {target_chiral: 2.5}
```

For an allowed interval, use `flat-bottomed: {target_chiral1: 2.0,
target_chiral2: 3.0}`. Bounds must be ordered. A group may instead select fixed
reference atoms with `refN and ...`, using the shared `refs` definitions. Up to
three references are allowed, at least one group must come from the prediction,
and `move` may name only prediction groups.

## `plane_restraints_config` (list)

Select atoms explicitly and restrain their RMS distance from their own best-fit
plane. All atoms selected by an entry's 1–4 groups are pooled into **one plane**;
they are not replaced by group centroids. Separate entries define separate
planes. With pooled coordinates `x_i`, centroid `c`, and fitted unit normal `n`,
the measured flatness is

```math
P = \sqrt{\frac{1}{N}\sum_i\big((x_i-c)\cdot n\big)^2}.
```

The normal is held fixed during differentiation. Targets are in **Å**. This
standalone term has its own activation window and does not require conformer
opt-in or automatic ring perception.

| key | type | default | meaning |
| --- | --- | --- | --- |
| `atom_selection1..N` | str | `atom_selection1` required | `1 <= N <= 4`; numbering must be contiguous |
| one penalty block | dict | `harmonic: {target_plane: 0.0}` | Optional; `flat-bottomed{,1,2}` uses `target_plane1` / `target_plane2` |
| `move` | `"all"` / int / list / comma-separated str | all groups | Free groups; other selected atoms still define the plane but receive no gradient from this term |
| `weight` | float | `1.0` | Multiplier on the squared flatness residual |
| `start_sigma` / `stop_sigma` | float | `+inf` / `-1` | Per-entry activation window; a step window may be used instead |

Do not supply `unit`: plane targets always use Å. The pooled selection must
contain at least three atoms. Three non-collinear points already define a plane,
so at least four are needed to measure nonplanarity. Avoid collinear fitting
atoms. For a phenylalanine ring at chain A residue 25, allow up to 0.05 Å RMS
departure from planarity with:

```yaml
plane_restraints_config:
  - atom_selection1: "chain A and resid 25 and name CG CD1 CD2 CE1 CE2 CZ"
    flat-bottomed2: {target_plane2: 0.05}
```

An entry containing `refN and ...` instead fits its plane to the **reference
atoms only** and measures the prediction atoms' RMS distance from that plane.
The usual optional fit selections first place the reference in the prediction
frame. Reference coordinates and the reference fit are fixed for differentiation;
at least one prediction group and a non-collinear reference plane are required.

```yaml
plane_restraints_config:
  - atom_selection1: "chain C and name C1 C2 C3 C4"
    atom_selection2: "ref1 and chain A and resid 25 and name CG CD1 CD2 CE1 CE2 CZ"
    refs:
      ref1:
        ref_cif: reference.cif
        atom_selection_target_fit: "chain A and name CA"
        atom_selection_ref_fit: "chain A and name CA"
    flat-bottomed2: {target_plane2: 0.1}
    move: 1
```

Supply `reference.cif` with the named atoms and at least three non-collinear fit
anchors. Omitting both fit selections uses the reference's original frame.

## `conformer_restraints_config` (single dict)

Conformer restraints use one shared dictionary and per-entity opt-ins. They apply
to ligands and to protein/DNA/RNA chains when the predictor adapter supplies the
required reference coordinates. Set `conformer_restraints: true` on each
participating sequence/chain object, or use the corresponding predictor-specific
opt-in: ESMFold2's `LigandInput` accepts `conformer_restraints=True`, and Chai uses
a sidecar map keyed by chain ID. See the predictor guide for its input layout.

```yaml
conformer_restraints_config: {}  # Enable the five default terms at weight 1.
```

An omitted or null block disables conformer restraints. An empty or partial
mapping enables bond, angle, chiral, cistrans, and VdW at weight 1 on opted-in
entities. **Plane and torsion default to weight 0**, including when their
sub-blocks are empty; give them a positive `weight` to enable them. Set a term's
`weight` to zero to disable it. The shared `start_sigma` and `stop_sigma` keys
control all conformer terms together; a shared step window is also supported.

### Reference geometry

For ligands, targets are measured from the predictor's reference conformer after
optional force-field relaxation. RDKit UFF is the default; the
[force-field setting](#ligand-force-field-selection) selects MMFF or disables
relaxation. The source molecular graph supplies tetrahedral chirality and
acyclic double-bond E/Z labels. Stereo validation and, when necessary,
regeneration happen before the target geometry is measured.

Relaxation operates on a copy. It requires evidence of real bond orders
(an aromatic or double bond); stereo validation also covers saturated chiral
ligands. These targets are distinct from an independently generated conformer
used to evaluate predictions.

| term | keys (default) | meaning |
| --- | --- | --- |
| `bond` | `weight` (1.0), `slack` (0.0 Å) | Bond lengths toward reference values |
| `angle` | `weight` (1.0), `slack` (0.0 rad) | Bond angles toward reference values |
| `chiral` | `weight` (1.0), `slack` (0.0 Å³) | Signed chiral volumes toward reference values |
| `cistrans` | `weight` (1.0), `slack` (0.0 rad) | Dihedrals about acyclic double bonds toward reference E/Z geometry |
| `plane` | `weight` (0.0), `slack` (0.0 Å) | Flatness of automatically generated planar atom groups |
| `torsion` | `weight` (0.0), `slack` (0.0 rad) | Periodic chi, peptide omega, and supported sp²-axis torsions |
| `vdw` | `weight` (1.0), `mode` (`"intermolecular"`), `scale` (0.775), `dmax` (5.0 Å), `max_neighbors` (32), `neighbor_skin` (2.0 Å) | Repulsion within molecules, between molecules, or both; see the mode table below |

### Ligand force-field selection

`conformer_restraints_config.relax_force_field` is a mapping with one supported
key, `ligand`. It selects the preparation of ligand restraint targets, not the
optimizer used during denoising. Polymer reference coordinates and monomer-library
targets are unaffected. Each ligand still needs its usual conformer opt-in.

| `relax_force_field.ligand` | target preparation | failure policy |
| --- | --- | --- |
| `uff` (default) | RDKit UFF relaxation when the graph has an aromatic or double bond | Unavailable or failed force-field preparation falls back to the unrelaxed reference; stereo failures follow the rules below |
| `mmff94` | RDKit MMFF94 relaxation | An explicit request raises on missing parameters, invalid chemistry, force-field failure, or unrecoverable stereochemistry |
| `mmff94s` | RDKit MMFF94s relaxation | Same strict failure policy as `mmff94` |
| `none` | Skip force-field relaxation | Keep a stereo-consistent reference unchanged; source-stereo repair can still regenerate it, without force-field relaxation, or raise if repair fails |

Values are case-insensitive. Omitting `relax_force_field`, omitting its `ligand`
key, or setting `ligand: null` selects `uff`. Use the string `none` to disable
relaxation. The whole `relax_force_field` value must be a mapping; a scalar such
as `relax_force_field: mmff94` or a null mapping is rejected. Unknown keys and
values fail during configuration parsing, even if no ligand opts in.

```yaml
conformer_restraints_config:
  relax_force_field:
    ligand: mmff94s
  bond: {weight: 1.0}
  angle: {weight: 1.0}
```

To skip force-field relaxation:

```yaml
conformer_restraints_config:
  relax_force_field: {ligand: none}
```

Normal relaxation requires at least one aromatic or double bond as evidence of
bond orders. UFF skips this step when neither is present. An explicit MMFF
request raises instead of silently skipping, including for a genuinely saturated
ligand. MMFF also raises when RDKit lacks parameters, for example for unsupported
metal-containing molecules; it does not automatically switch to UFF.

Both UFF and MMFF run for at most 200 iterations. RDKit return codes 0 and 1 are
accepted; code 1 means the iteration limit was reached and does not certify
convergence. Preparation uses molecule copies so MMFF typing does not change
the aromatic flags or bond orders used to build restraints. Relaxation can
change the conformer's overall shape and the detected planar groups.

When prepared coordinates disagree with source chirality or E/Z labels, the
toolkit tries up to four deterministic stereo-aware ETKDG embeddings, applying
the selected force field to each candidate unless `ligand: none`. If UFF
changes an initially stereo-consistent reference and every retry fails, that
original reference is retained. The corresponding MMFF failure raises. If the
input reference already disagrees with the source graph and regeneration cannot
repair it, setup raises. Setting `none` does not disable source-stereo validation,
and saturated chiral ligands are also checked when the adapter supplies the
source graph.

### Energy terms

Bond, angle, chiral, and cistrans terms use squared deviations from their
reference values, with a symmetric interval of width `slack` on either side of
the target where the loss is zero.

| term | measured quantity | target |
| --- | --- | --- |
| `bond` | Bond length | Reference bond length |
| `angle` | Bond angle in radians | Reference bond angle |
| `chiral` | `(a1-a0) dot ((a2-a0) cross (a3-a0))` | Reference signed volume, without division by six |
| `cistrans` | Dihedral in radians about an acyclic double bond | Reference dihedral; the deviation wraps to `[-pi, pi]` |
| `plane` | RMS distance from the group's best-fit plane | Zero; `slack` permits a nonzero RMS departure |
| `torsion` | Four-atom dihedral in radians | Reference/dictionary target with its specified periodicity |

Cumulated double bonds, such as those in allenes, are excluded from cistrans
restraints because the linear endpoint does not define the required dihedral.
Conformer angles strictly within 0.5 degrees of 180 degrees use a stable cosine
residual. At zero slack their energy is `2 * weight * (1 + cos(theta))`.
With nonzero slack the residual is
`max(2*sin((pi-theta)/2) - 2*sin(slack/2), 0)`. Bond norms in the cosine
denominator have a 0.02 Å floor. Group-angle and custom-angle terms are unchanged.

### Plane and torsion terms

Conformer `plane` automatically selects aromatic/conjugated rings and non-ring
sp² groups that are planar in the prepared reference. Polymer and monomer-library
paths also supply residue-local and inter-residue planar groups. This differs
from `plane_restraints_config`, where the user selects the atoms explicitly.
Both measure the same best-fit-plane RMS departure. A conformer plane's penalty
is `N * weight * max(0, P - slack)**2` for a group of `N` atoms, before optional
ESD normalization; a standalone plane does not apply that atom-count factor.

Conformer `torsion` is separate from `cistrans`:

- `cistrans` preserves ligand acyclic double-bond E/Z geometry with period 1.
- `torsion` includes ligand conjugated single sp²–sp² axes, protein side-chain
  chi angles, peptide omega, and supported polymer sp² axes. Ligand single
  sp²–sp² axes use period 2. Polymer periods come from the dictionary or the
  reference-based fallback.
- This is not a complete protein phi/psi or nucleic-acid backbone torsion model.

For period `p`, the signed deviation is `wrap(p * (phi - phi0)) / p`.
The squared penalty then applies the symmetric `torsion.slack` interval in
**radians**. A period of 2 admits two equivalent wells per full turn. Peptide
cis/trans alternatives are selected separately for each sample from the
coordinates at the start of each minimization and remain fixed during that
invocation; the next invocation selects again.

Enable the optional terms explicitly:

```yaml
conformer_restraints_config:
  plane: {weight: 1.0, slack: 0.02}
  torsion: {weight: 1.0, slack: 0.0}
```

The five default terms remain enabled in this example. Active cistrans/torsion
quartets suppress conformer plane groups containing all four of their atoms,
with peptide-state conditions where needed. Consequently, enabling torsions can
reduce the number of generated planes. It does not remove standalone plane
entries or VdW topology exclusions.

### Polymer targets and `monomer_library`

Opted-in protein, DNA, and RNA chains can use conformer restraints on local
geometry and residue links. The adapter must provide atom identities, reference
coordinates, and the chain opt-in. Reference coordinates are residue-local:
without a dictionary, intra-residue targets come from those coordinates, while
peptide/phosphodiester link geometry uses built-in targets. Ligand force-field
relaxation does not relax polymer references.

Set `conformer_restraints_config.monomer_library` to use the CCP4 monomer
dictionary for covered polymer residues and links. Dictionary targets replace
the corresponding reference-derived terms instead of adding a second copy.
The enabled terms can include bond lengths, angles, signed chirality, planar
groups, and the supported torsion subset described above. Plane and torsion
still require positive weights; enabling the library does not enable them.

| `monomer_library` value | behavior |
| --- | --- |
| omitted, `null`, or `false` | Use reference/built-in targets; no library download |
| `true` | Use an automatically cached monomer library; missing geometry defaults to `fallback` |
| path string, e.g. `monomers` | Read that local library directory; no download |
| `{path: monomers, on_missing: error}` | Local library with an explicit missing-geometry policy |
| `{on_missing: error}` or `{}` | Use the automatic cache; `path` is optional |

The mapping accepts only `path` and `on_missing`. `path`, when present, must be a
nonempty string. `on_missing` is `fallback` by default: missing dictionary
geometry is logged and available reference/built-in fallback is retained.
`on_missing: error` raises when the library loader encounters missing required
entries or geometry.

Automatic acquisition happens only when polymer setup needs the library, not
during configuration parsing. It requires Git and network access on first use,
caches a snapshot of `MonomerLibrary/monomers` under the user's configuration
directory, and reuses it offline without automatic updates. The source revision
is logged. An explicit path always uses the supplied local directory.

For the automatic cache:

```yaml
conformer_restraints_config:
  monomer_library: true
  plane: {weight: 1.0}
  torsion: {weight: 1.0}
```

For a locally supplied library, with optional uncertainty normalization:

```yaml
conformer_restraints_config:
  monomer_library:
    path: monomers
    on_missing: error
  use_esd: true
  plane: {weight: 1.0}
  torsion: {weight: 1.0}
```

Both examples also require the predictor-specific opt-in on each intended
polymer chain. They do not turn on restraints for every chain automatically.

`use_esd` is a strict boolean, default **false**, and is independent of target
selection. With `false`, the configured weights multiply squared residuals
without inverse-variance scaling. With `true`, conformer weights become
`weight / ESD**2` using dictionary ESDs where available and reference/fallback
ESDs elsewhere. This applies to all seven conformer terms, including VdW
(ESD 0.2 Å), but not to standalone or custom restraints. Plane atom-count
factors remain in effect. ESD is an estimated standard deviation, **not slack**;
it does not create a zero-penalty interval or change targets or activation windows.
Nonpositive dictionary ESDs disable the corresponding energy rows while
retaining topology exclusions. Missing geometry follows `on_missing`.

Dictionary torsions include protein `chi*`, peptide `omega`, and `sp2_sp2*`
records, not every torsion in a component dictionary. Supported peptide
cis/trans link variants also supply their associated bond, angle, and plane
targets. Without dictionary coverage, modeled standard-residue atoms can use
the reference-based chi/omega/sp² fallback; unknown residues or missing torsion
atoms are logged and skipped.

<a id="intermolecular-van-der-waals-repulsion"></a>

### Van der Waals repulsion

VdW is a conformer term, so it requires a conformer block and entity opt-in.
`vdw.mode` selects which nonbonded contacts contribute:

| mode | contacts |
| --- | --- |
| `intermolecular` (default) | Between different molecules, including ligand–protein, ligand–nucleic-acid, and ligand–ligand contacts |
| `intramolecular` | Within each opted-in ligand or polymer chain |
| `both` | Both categories |

With the default `use_esd: false`, eligible pairs contribute

```math
E = w \sum_{(i,j)} \min(0, d_{ij} - \mathrm{scale}(r_i + r_j))^2.
```

The radii are RDKit elemental values from
`Chem.GetPeriodicTable().GetRvdw(atomic_number)`. They are not adjusted for
hydrogen bonds or ionic environments. Covalent 1–2, 1–3, and 1–4 pairs are
excluded using topology, even when the corresponding geometry energies are
disabled. The default contact threshold is `0.775 * (r_i + r_j)`; this is a
quadratic penalty threshold, not a guarantee that every final distance exceeds
it. `use_esd: true` additionally scales each squared residual by `1 / 0.2**2`.

```yaml
restraints_config:
  conformer_restraints_config:
    vdw:
      mode: both
      weight: 1.0
      scale: 0.775
```

Use `mode: intramolecular` to include only within-molecule contacts. Other
conformer terms remain enabled unless their weights are set to zero.

Intramolecular ligand pairs and pairs between restrained ligands are stored
explicitly. Contacts against atoms outside the active set use a fixed
background; contacts involving restrained polymer atoms can also have two
moving endpoints. Thus `intermolecular` includes other restrained ligands as
well as fixed protein atoms. The former name `ligand_protein` is rejected.

<a id="dynamic-intermolecular-neighbor-lists"></a>

### Dynamic VdW neighbor lists

Every objective/gradient evaluation checks the neighbor cache against its own
trial coordinates, including rejected line-search trials. The inactive background
is held fixed for one minimization invocation. The search radius is
`max(dmax, max_contact + neighbor_skin)`. With a fixed background, the cache is
rebuilt when the maximum moving-atom displacement exceeds `neighbor_skin`.
For two moving endpoints, the threshold is half the skin. Static ligand-pair
terms do not use this neighbor cache.

`max_neighbors` controls sparse buffer capacity. Rows that exceed the capacity
use complete pair sums in bounded chunks, so no eligible contacts are discarded.
Increasing capacity or the skin can change performance but does not change the
objective. Inactive conformer windows skip list construction.

CG, L-BFGS, and energy diagnostics evaluate the same dynamic VdW objective.
Rebuilds preserve the objective, conjugate direction, and counters. Exact or
near-exact overlaps use a deterministic pair-dependent separation direction in
the gradient.

## `rmsd_restraints_config` (list)

Drives the **Kabsch-superposed RMSD** of a moving group versus a reference structure, shaped by one
of the penalty blocks (see Penalty shapes) on the RMSD value. The reference must be generated first
(a vanilla prediction → PDB or mmCIF via gemmi); see each tool's page. Supply it as **either**
`ref_pdb` (legacy PDB) **or** `ref_cif` (mmCIF) — mutually exclusive; both parse via gemmi
(lazy-imported) to the same atom records, so a `.cif` prediction can be used directly without
converting to PDB first.

The energy is

```math
E = \sum w\,\delta^2, \qquad \mathrm{RMSD} = \sqrt{\tfrac{1}{n}\sum_{a} \lVert P_a - \hat{R}\,Q_a \rVert^2}
```

where $\delta$ is the penalty-block deviation of the RMSD (see Penalty shapes; `harmonic`
$\Rightarrow \delta = \mathrm{RMSD} - t$), $P_a$ / $Q_a$ are the prediction / reference **calc**
atoms centred on their fit-atom centroids, $n = n_\text{calc}$, and $\hat{R}$ is the optimal rotation
from a Kabsch SVD on the **fit** atoms. $\hat{R}$ (and the centroids) are treated as **fixed**
(stop-gradient), so the gradient pulls the moving atoms, not the rotation —
`harmonic: {target_rmsd: 0}` drives the group onto the reference, while
`flat-bottomed2: {target_rmsd2: X}` keeps it within $X$ Å of the reference.

| key | type | default | meaning |
|---|---|---|---|
| `ref_pdb` / `ref_cif` | str | — (one required, mutually exclusive) | path to the reference structure — `ref_pdb` = legacy PDB, `ref_cif` = mmCIF; both read via gemmi to the same atoms |
| `harmonic` / `flat-bottomed` / `flat-bottomed1` / `flat-bottomed2` | block | — (one required) | restraint-type block on the RMSD (Å); target keys `target_rmsd` (harmonic) / `target_rmsd1` / `target_rmsd2` (see Penalty shapes). `harmonic: {target_rmsd: 0}` = match the reference; `flat-bottomed2: {target_rmsd2: X}` = stay within $X$ Å |
| `weight` | float | `1.0` | energy scale |
| `start_sigma` / `stop_sigma` | float | `+inf` / `-1` | sigma gating (set `stop_sigma`, e.g. `1.0`, to release late and heal a strained terminus) |
| `pairing` | `"align"` / `"identity"` | `"align"` | how reference and prediction residues correspond. `align` = sequence-align polymer chains (BLOSUM62, via biopython `Bio.Align`, lazy-imported) so a **homolog** ref maps on despite substitutions/indels/renumbering; non-polymer atoms always pair by ordinal. `identity` = strict (chain, resid, name) ordinal pairing. |
| `best_effort` | bool | `true` | skip atoms with no match in the ref (instead of raising); `false` = strict |

### Atom pairing and selection

All selection keys are optional; omit all of them to use the whole structure in best-effort mode.
The superposed ("fit") and measured ("calc") atom sets are chosen independently:

| key | sets |
|---|---|
| `atom_selection_ref` / `atom_selection_target` | shorthand: **both** fit and calc, on the ref / target side |
| `atom_selection_ref_fit` / `atom_selection_target_fit` | atoms used for the Kabsch superposition |
| `atom_selection_ref_calc` / `atom_selection_target_calc` | atoms over which the RMSD is measured |

Use the shorthand for the common case (fit = calc); use the four `_fit`/`_calc` keys to e.g.
superpose on the backbone but measure over a pocket. Under `pairing: align`, restrict the fit to
`name CA` or `backbone` so a substituted homolog's side chain is not pinned.

## `custom_restraints_config` (list)

<a id="formula-definition"></a>

### Definition paths

Write a differentiable energy as a mathematical formula over named atom
selections, or supply a Python function using the same geometry vocabulary.
Each entry must provide exactly one of `energy`, `fn`, or `use`. Formula and
function paths both produce Torch/JAX energy closures.

Each entry's energy (× `weight`) is added to the optimizer objective, gated by
a sigma window or a step window.

| key | type | default | meaning |
|---|---|---|---|
| `energy` | str | — | Formula in the expression DSL; mutually exclusive with `fn` and `use` |
| `fn` | callable | — | Python `energy(ctx)` function, supplied in a Python dict; mutually exclusive with `energy` and `use` |
| `use` | str | — | Name registered with `@custom_restraint("name")` in the current Python process; mutually exclusive with `energy` and `fn` |
| `selections` | dict | `{}` | `name -> selection string`; use `refN and <selection>` for a group selected from `refs.refN` |
| `refs` | dict | `{}` | `refN -> {ref_pdb`\|`ref_cif, atom_selection_ref_fit, atom_selection_target_fit, pairing, best_effort}`; names are reserved as `ref1`, `ref2`, ... |
| `move` | `"all"` / `"both"` / str / list[str] | `"all"` | prediction selection name(s) that receive this restraint's gradient. Omitted/`all`/`both` moves every prediction selection. Reference-backed selections are always fixed and cannot be named |
| `weight` | float | `1.0` | scales the whole energy |
| `name` | str | `"custom"` | label shown in the `finalize` per-term log |
| `start_sigma` / `stop_sigma` | float | `+inf` / `-1` | sigma gating (as everywhere) |
| `start_step` / `stop_step` | float | `-inf` / `+inf` | inclusive diffusion-step window; cannot be combined with explicit sigma-window keys |

### Python functions and registration

A Python function receives a context `ctx`. Use `ctx.distance("A", "B")`,
`ctx.angle(...)`, `ctx.harmonic(...)`, and the other documented vocabulary as
methods. Selection arguments are strings: an alias from `selections`, or a raw
selection such as `"chain A and resid 1"`. The usual `refs`, `move`, `weight`,
and activation windows apply to functions as well as formulas. Return the
unweighted energy; the closure sums any batch dimensions and applies `weight`.

The function runs once with a discovery context during setup to identify its
selections, then repeatedly during energy and gradient evaluation. Keep it
free of side effects and use `ctx` operations for coordinate-dependent work.
Python `if` on a computed geometry, `float(...)`, NumPy conversion, or
backend-specific tensor operations can break selection discovery or tracing.
Use `ctx.where(condition, a, b)` for an elementwise choice; both arguments are
evaluated, so both must be numerically defined.

The following alternatives define the same 5 Å centroid-distance target.
`adapter` is the predictor's atom adapter; after setup, use the normal
[`minimize`/`get_minimizer` lifecycle](../README.md#python-api).

Pass a callable directly in a Python configuration:

```python
from rgi_toolkit import CombinedRestraints


def pull5(ctx):
    return (ctx.distance("A", "B") - 5.0) ** 2


restraints_config = {
    "custom_restraints_config": [
        {
            "name": "pull5",
            "fn": pull5,
            "selections": {"A": "chain A and resid 1", "B": "chain A and resid 2"},
            "weight": 1.0,
        }
    ]
}
restraints = CombinedRestraints()
restraints.setup(adapter, config=restraints_config)
```

For reuse from YAML/JSON, register the function in Python:

```python
from rgi_toolkit import custom_restraint


@custom_restraint("pull5")
def pull5(ctx):
    return (ctx.distance("A", "B") - 5.0) ** 2
```

Then select it by name:

```yaml
custom_restraints_config:
  - name: pull5
    use: pull5
    selections:
      A: chain A and resid 1
      B: chain A and resid 2
    weight: 1.0
```

Import the module containing the decorated function before the configuration is
parsed in the same process. `use` looks up a registered name; it does not import
a module or load a Python file. A predictor CLI therefore needs application code
that performs registration. An unknown name raises during parsing. Registration
is process-wide and registering the same name again replaces its function;
resolved restraint state remains local to each `CombinedRestraints` instance.
`fn` accepts a callable object in a Python dict, not a function name serialized
as YAML/JSON.

Alternatively, add the `pull5` function above directly to an instance **before
`setup`**:

```python
restraints = CombinedRestraints()
restraints.add_custom(
    fn=pull5,
    name="pull5",
    selections={"A": "chain A and resid 1", "B": "chain A and resid 2"},
    weight=1.0,
)
restraints.setup(adapter, config={})
```

`add_custom()` accepts exactly one of `fn=` or `energy=`; for a formula, replace
`fn=pull5` with `energy="(distance(A,B) - 5.0)**2"`. It also accepts `selections`,
`refs`, `move`, `weight`, `name`, and the four window keys from the table above,
with the same defaults. It returns the instance for chaining. Entries added
this way persist across later `setup` calls, including calls with a new config,
and are merged with configured custom entries without being duplicated by
setup. Add each restraint once; repeated `add_custom` calls add separate terms.

### Evaluation model

Each entry compiles to a closure `energy(active_coords) → scalar`. A selection name
in a formula (`A`) is resolved from the entry's `selections` map to that group's atoms; a string
literal (`"chain A"`) is a raw selection. A setup dry run records the selections used.
Each geometry function then consumes either the group's centroid or its atom-coordinate
block, as specified below. The closure sums the formula result, including any batch
dimensions, to obtain a scalar energy. `move` applies stop-gradient to every unlisted prediction
selection for this custom term; another restraint may still move the same atoms. The formula is parsed safely — no `eval`,
and
`import` / attribute access /
subscripting / `lambda` all raise — so only the vocabulary below is callable.

### Vocabulary

The vocabulary has three groups — **geometry** (coordinates → a number), **penalty** (a number → an
energy), and **math** (elementwise / reduction helpers) — plus operators.

#### Geometry

Distance, angle, dihedral, improper, and chiral functions operate on selection
**centroids**. Other functions can use whole coordinate blocks. Angular results are in **radians** (note: the
built-in `angle` / `dihedral` configs take *degrees*, but a custom formula is in radians).
$\lVert\cdot\rVert$ is the Euclidean norm:

| call | result | definition | use it for |
|---|---|---|---|
| `centroid(A)` | vector | $c_A$ = mean of $A$'s atoms | a building block — subtract two, or feed one to `norm` / `dot` |
| `distance(A,B)` | scalar | $\lVert c_A - c_B \rVert$ | a separation between two groups; a **difference of two distances** encodes symmetry / equidistance |
| `angle(A,B,C)` | scalar (rad) | $`\arccos\big( (c_A - c_B)\cdot(c_C - c_B) / (\lVert c_A - c_B \rVert\,\lVert c_C - c_B \rVert) \big)`$, vertex $B$ | the bend of three groups about the vertex $B$ |
| `dihedral(A,B,C,D)` | scalar (rad) | torsion about the B–C centroid axis, range $\pm\pi$ | the twist / handedness across four groups — a **periodic** quantity: wrap its deviation, see below |
| `improper(A,B,C,D)` | scalar (rad) | same ordered signed-angle calculation as `dihedral(A,B,C,D)` | an improper-angle formula with an explicit quartet order; wrap deviations |
| `chiral(A,B,C,D)` | scalar (Å³) | $(c_B-c_A)\cdot((c_C-c_A)\times(c_D-c_A))$ | constrain signed volume around A; no division by six or automatic R/S assignment |
| `rg(A)` | scalar (Å) | $\sqrt{\frac{1}{N}\sum_i\lVert x_i-c_A\rVert^2}$ | radius of gyration of A's selected atoms, with equal atom weights rather than mass weights |
| `plane(A)` | scalar (Å) | RMS distance of A's atoms from their own best-fit plane | constrain an atom group's flatness |
| `plane(A,B)` | scalar (Å) | RMS distance of A's atoms from the best-fit plane of B | pull A onto a plane defined by B; unlike a standalone pooled plane, A does not participate in fitting B's plane |
| `norm(v)` | scalar | $\lVert v \rVert$ | the length of a vector you built, e.g. `centroid(A) - centroid(B)` |
| `dot(u,v)` | scalar | $u \cdot v$ | projections and cosine-like terms |
| `coords(A)` | block $(k,3)$ | $A$'s atom coordinates | feed a bare selection into arithmetic with `kabsch` output (a bare name alone is a *selection identifier*, not coordinates) |
| `kabsch(A,B)` | block $(k,3)$ | $A$ rigid-body-superposed onto $B$ (Kabsch) | align two moving groups, then measure the leftover per-atom deviation — see **Reference-backed selections** |
| `rmsd(A,B)` | scalar | superposed RMSD of prediction selection `A` vs reference-backed selection `B` | pull a group onto an external reference; `B` must map to `refN and <selection>` — see **Reference-backed selections** |

`rg` and `plane` measure whole selected atom blocks. `coords` / `kabsch` return a
**$(k,3)$ coordinate block**, so functions compose: `centroid(kabsch(A,B))`,
`norm(kabsch(A,B) - coords(B))`. These formulas use the shared geometry primitives
and their small numerical regularizers.

`plane` differentiates with its fitted normal held fixed. In `plane(A,B)`, B's
centroid can still receive a gradient if B is a free prediction selection; use
`move: A` to pin B for that entry, or use a reference-backed B. Three non-collinear
atoms define a plane; `plane(A)` needs at least four atoms to detect departure
from coplanarity. The two-argument form does not require equal atom counts.
#### Reference-backed selections and superposition

A reference-backed selection is declared in the ordinary `selections` map:

```yaml
selections:
  moving: "chain A and resid 1 to 80"
  state1: "ref1 and chain A and resid 1 to 80"
refs:
  ref1:
    ref_cif: state1.cif
    atom_selection_target_fit: "chain A and backbone"
    atom_selection_ref_fit: "chain A and backbone"
    pairing: align
    best_effort: true
```

`ref1`, `ref2`, ... are reserved entry-local names. Each definition requires exactly one of
`ref_pdb` / `ref_cif`. Its optional target/ref fit selections place all selections from that
reference into the current prediction frame. The fitted reference coordinates and transform are
stop-gradient values: they act as fixed landmarks and do not pull the fit anchor. If both fit
selections are omitted, the reference is used in its own coordinate frame.

Reference-backed selections work with the normal geometry vocabulary: `distance(A,B)`,
`angle(A,B,C)`, `dihedral(A,B,C,D)`, `improper(A,B,C,D)`, `chiral(A,B,C,D)`,
`centroid(A)`, `rg(A)`, `plane(A)` / `plane(A,B)`, `coords(A)`, and `kabsch(A,B)`. At least one
selection in the custom entry must come from the prediction; an all-reference expression is a
constant and raises.

- **`kabsch(A, B)`** returns A after rigid-body superposition onto B. Both arguments are bare
  selection identifiers and must contain the same number of atoms. Either may be reference-backed.
- **`rmsd(A, B)`** returns Kabsch-superposed RMSD from prediction selection A to reference-backed
  selection B. Atom correspondence is resolved at setup with `pairing: align` (default) or
  `identity`; `best_effort: true` skips atoms missing from the reference. A must be prediction-backed
  and B must start with `refN and`; both must be bare selection identifiers.

The frozen rotation makes `kabsch` / `rmsd` gradients torch/jax-consistent but different from a
numpy finite-difference through the SVD, matching the built-in RMSD restraint.

#### Degenerate geometry

`angle`, `dihedral`, and `improper` are ill-defined when the centroids collapse —
coincident centroids, a collinear A–B–C for `angle`, or a `dihedral` whose central axis runs parallel
to an arm. The value stays finite but its gradient is near-zero, so the term cannot push the
structure; choose groups whose centroids are distinct and non-collinear. (`distance` has no such caveat.)

#### Dihedral periodicity

Wrap every `dihedral` or `improper` deviation. These angles are periodic ($\phi$ and $\phi + 2\pi$
are the same geometry), so a penalty on its **deviation** must fold that deviation into
$[-\pi, \pi]$ first. Write `wrap(dihedral(A,B,C,D) - t)**2` (harmonic), **not** the naïve
`harmonic(dihedral(A,B,C,D), t)`: the naïve form counts $\phi = +179^\circ$ against $t = -179^\circ$
as a $358^\circ$ deviation (huge energy, and a gradient pointing the *long way* round) instead of the
correct $2^\circ$. `wrap(x)` $= \mathrm{atan2}(\sin x, \cos x)$ is exactly the fold the
built-in `dihedral_restraints_config` / conformer `cistrans` apply internally — see the Math table.
For a window, wrap relative to the centre: `flat_bottomed(wrap(dihedral(...) - centre), -w, w)` — and
because the deviation is wrapped, this window **can straddle $\pm 180^\circ$** (the built-in
flat-bottomed dihedral cannot). Note `t` / `centre` are in **radians** (a custom formula does no degree
conversion, unlike the built-in `dihedral_restraints_config`). (`angle` is bounded to $[0, \pi]$ by
`arccos`, so it needs no wrap.)

The same rule gives `wrap(improper(A,B,C,D) - t)**2`. `chiral` is a signed
volume and is not periodic; apply its target or bounds directly in Å³.

#### Penalties

These are convenience squared penalties; you may also write the algebra directly. Use
`harmonic` to drive a quantity **to** a value, and the `flat_bottomed` family to **bound** it — leave
it free inside a window, above a floor, or below a ceiling:

| call | definition | effect — use when |
|---|---|---|
| `harmonic(x, t)` | $(x - t)^2$ | quadratic toward $t$ — pin $x$ at a target |
| `flat_bottomed(x, lo, hi)` | $`\min(0,\, x - \text{lo})^2 + \max(0,\, x - \text{hi})^2`$ | zero inside $[\text{lo}, \text{hi}]$ — keep $x$ within a band |
| `flat_bottomed1(x, lo)` | $`\min(0,\, x - \text{lo})^2`$ | lower bound — enforce $x \ge \text{lo}$ only |
| `flat_bottomed2(x, hi)` | $`\max(0,\, x - \text{hi})^2`$ | upper bound — enforce $x \le \text{hi}$ only |

`flat_bottomed` / `flat_bottomed1` / `flat_bottomed2` are the same maths (and names) as the built-in
`flat-bottomed` / `flat-bottomed1` / `flat-bottomed2` blocks.

#### Math and operators

Math functions are dispatched to the active backend:

| group | names |
|---|---|
| elementwise | `sqrt` `exp` `log` `abs` `sin` `cos` `clip(x, lo, hi)` `wrap(x)` = $\mathrm{atan2}(\sin x, \cos x)$, folds an angle/deviation into $[-\pi, \pi]$ (use on `dihedral` deviations — see Periodicity above) |
| reductions | `sum` `minimum` `maximum` |
| branching | `where(cond, a, b)`, or the conditional expression `a if cond else b` — **the same thing** (`if` is lowered to `where`) |

Supported operators are `+ - * / ** %`, unary `-`, comparisons (`<` `<=` …), and the logical
`and` / `or` / `not`. `&` and `|` also work and mean exactly the same as `and` / `or`.

> ⚠️ **Branching is elementwise and never short-circuits — both branches are always evaluated.**
> That is what keeps the closure traceable inside `lax.scan` (a real Python branch on a traced
> value is impossible), but it has one sharp edge: if the branch that is *not* selected produces
> a `NaN`/`inf` — `log` of a non-positive, `sqrt` of a negative, a division by zero — the **value**
> stays correct while the **gradient** becomes `NaN`, and the CG then moves nothing. Guard the
> operand instead of the result: write `log(clip(x, 1e-8, 1e8))`, not `log(x) if x > 0 else 0.0`.

Because both branches are evaluated, a conditional formula resolves the atom selections of
**both** of them at setup — the `built spec` selection count covers the whole formula, not just
the branch that happens to be live.

### Examples

The examples below are independent patterns. Use selections present in your
input and targets appropriate to the intended geometry.

```yaml
custom_restraints_config:
  # symmetry: keep two inter-domain distances equal
  - name: symmetric
    energy: "(distance(A, B) - distance(C, D))**2"
    selections:
      A: "chain A and resid 10"
      B: "chain B and resid 10"
      C: "chain A and resid 90"
      D: "chain B and resid 90"
    move: [A, C]  # B and D are pinned for this custom term
    weight: 1.0
  # periodicity-safe dihedral toward 180deg (pi rad): wrap the deviation, NOT harmonic(dihedral, t)
  - name: planar_dihedral
    energy: "wrap(dihedral(A, B, C, D) - 3.14159)**2"
    selections: {A: "resid 10", B: "resid 11", C: "resid 12", D: "resid 13"}
  # nearest of two equivalent pockets: only the closer one pulls (homodimer A/B, ligand C)
  - name: nearest_pocket
    energy: "flat_bottomed2(distance(L, PA), 4.0) if distance(L, PA) < distance(L, PB)
             else flat_bottomed2(distance(L, PB), 4.0)"
    selections:
      L:  "chain C"
      PA: "chain A and resid 50 to 60"
      PB: "chain B and resid 50 to 60"
    move: L        # only the ligand moves; both pockets are pinned
    # NOTE: the choice is re-made every step from the CURRENT coordinates — it is not
    # latched at the moment the restraint activates.
  # composable RMSD: compare one moving domain with two reference states
  - name: rmsd_compose
    energy: "rmsd(dom, state1) - rmsd(dom, state2)"
    selections:
      dom: "chain A and resid 1 to 80"
      state1: "ref1 and chain A and resid 1 to 80"
      state2: "ref2 and chain A and resid 1 to 80"
    refs:
      ref1: {ref_cif: "state1.cif", pairing: align}
      ref2: {ref_pdb: "state2.pdb", pairing: align}
```

The additional geometry functions can be used as follows. The phenyl ring
example assumes phenylalanine at chain A residue 25; the chiral target uses the
same illustrative atom order and volume as the standalone chiral example.

```yaml
custom_restraints_config:
  - name: compactness
    energy: "harmonic(rg(A), 12.0)"
    selections:
      A: "chain A and name CA"
  - name: ring_flatness
    energy: "flat_bottomed2(plane(R), 0.05)"
    selections:
      R: "chain A and resid 25 and name CG CD1 CD2 CE1 CE2 CZ"
  - name: onto_fixed_plane
    energy: "harmonic(plane(L, P), 0.0)"
    selections:
      L: "chain C and name C1 C2 C3 C4"
      P: "chain A and resid 25 and name CG CD1 CD2 CE1 CE2 CZ"
    move: L
  - name: peptide_improper
    energy: "wrap(improper(A, B, C, D) - 3.141592653589793)**2"
    selections:
      A: "chain A and resid 40 and name CA"
      B: "chain A and resid 40 and name C"
      C: "chain A and resid 40 and name O"
      D: "chain A and resid 41 and name N"
  - name: signed_volume
    energy: "harmonic(chiral(A, B, C, D), 2.5)"
    selections:
      A: "chain B and name C1"
      B: "chain B and name C2"
      C: "chain B and name N1"
      D: "chain B and name O1"
```

The functions return measured geometry, not an energy on their own. Use an
appropriate penalty, weight, and activation window. For example, `rg(A)` alone
minimizes size, whereas `harmonic(rg(A), 12.0)` targets a radius of 12 Å. Likewise,
`chiral(A,B,C,D)` alone is not a restraint toward a chosen handedness; its sign
and magnitude need an explicit target or bound.
