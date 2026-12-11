# Adapter protocol

The adapter is the bridge between a tool's data structures and rgi_toolkit.
rgi_toolkit never imports your framework — it only calls the methods below and
consumes the records they yield.

## Records (from `rgi_toolkit.atom_context`)

- `AtomRecord(chain: str, resid: int, index: int)` — one real (non-padding) atom.
  - `chain`: chain id/name; matches the selection DSL token `chain A`.
  - `resid`: **1-based residue/token ordinal WITHIN the chain** (resets to 1 at
    each chain). This cross-tool convention makes `chain B and resid 5` select
    the same atom in every tool — it is NOT a cumulative/global token index.
  - `index`: **global flat index** of this atom in the coordinate tensor handed
    to `minimize` (i.e. its row after reshaping coords to `(n_atom, 3)`).
- `LigandConf(mol, conf_coords, global_indices, invert_chirality=False, conformer_restraints=False)`
  - `mol`: RDKit mol of the ligand heavy atoms (`Chem.RemoveHs` if it has Hs).
    Its bonds drive bond/angle restraints; its chiral tags drive chiral volumes.
  - `conf_coords`: `(n_atoms, 3)` reference coordinates — the ideal geometry to
    pull toward — in `mol` atom order.
  - `global_indices`: `(n_atoms,)` global flat indices of those atoms.
  - `conformer_restraints`: **per-ligand opt-in, default `False`**. The featurizer
    restrains ONLY ligands with this `True`, so the adapter MUST set it from the tool's
    per-ligand input flag (e.g. `conformer_restraints: true` on the ligand object). A
    ligand left `False` gets no conformer restraints even when `conformer_restraints_config`
    is present (the featurizer logs a warning if a config is present but no ligand opted in).
    A `True` ligand without `conformer_restraints_config` receives the `{}` defaults.

## Methods

| method | needed for | returns |
|---|---|---|
| `iter_atoms()` | distance restraints | `Iterator[AtomRecord]` over every real atom |
| `num_atoms()` | conformer / VdW | padded atom count (`int`) |
| `get_elements()` | dynamic fixed-background VdW | `(num_atoms,)` atomic numbers, padding → 0 |
| `iter_ligand_confs()` | conformer / VdW | `Iterator[LigandConf]`, one per ligand |
| `has_ligand_conformer_optin()` | conformer without a config block | `bool`: any ligand that `iter_ligand_confs` would yield is opted in |

`has_ligand_conformer_optin()` must be cheap: test flags the adapter already holds and
never build RDKit mols. Without it, setup scans `iter_atoms` for a flagged non-polymer
record whenever the config has no conformer block.

`setup()` calls `iter_atoms` (through `DistanceData.resolve_sites`),
`iter_ligand_confs`, and `get_elements` as needed. Omitting an optional method
just disables that feature (e.g. no `iter_ligand_confs` → distance-only tool).

## Where the adapter lives

When integrating a **new** tool, ASK THE USER to choose the placement (SKILL.md Step 2
spells out the trade-off and requires a structured question when the client supports
one): in rgi_toolkit (the convention below) or in the tool's own codebase (rgi_toolkit left
unedited, the tool owns the adapter and may import its framework freely — at the cost of
having to track protocol drift). Both work — the protocol is duck-typed (no base class,
no registration). The existing eleven integrations all chose rgi_toolkit:

**All eleven adapters live in `rgi_toolkit/<tool>/adapter.py`** — the project keeps them
together so a cross-tool invariant (the `resid` convention, a protocol tweak) is
reviewed in one place. They receive plain dict/array data and import no framework
code, EXCEPT boltz, whose feats arrive as native torch tensors so its adapter imports
torch (read at batch 0).

- **PyTorch tool**: drop the adapter straight into `rgi_toolkit/<tool>/adapter.py`.
- **JAX tools (AF3 and IntelliFold)**: the framework-free adapter ALSO lives in rgi_toolkit
  (`rgi_toolkit/alphafold3/adapter.py`). Only the irreducibly framework-coupled step —
  resolving each ligand's CCD/SMILES RDKit mol and reading `fold_input` — stays in a
  thin **in-tool shim** (`alphafold3_restr/.../restraints/adapter.py`
  `build_af3_adapter`), which hands the rgi_toolkit adapter plain data (the batch dict, a
  chain→asym map, the resolved mols). Everything else (flat-index / per-chain-resid
  mapping, atom-name decode, leaving-atom subset, `iter_atoms` / `iter_ligand_confs`)
  is the framework-free rgi_toolkit adapter. The split keeps the dependency direction
  clean (rgi_toolkit imports no alphafold3) while still centralizing the adapter logic.
  IntelliFold uses `intellifold.rgi.build_restraints` for this shim and
  `rgi_toolkit/intellifold/adapter.py` for its adapter.

## Worked example 1 — boltz (reads a feats dict, batch 0)

```python
class BoltzFeatsAdapter:
    def __init__(self, feats): self.feats = feats
    def iter_atoms(self):
        # asym_id per atom + atom->token map give chain + per-chain resid;
        # global atom index is the row in the padded coordinate tensor.
        for chain in self.feats["record"][0].chains:
            sites = torch.where(asym_id_atom == chain.chain_id)[0].tolist()
            tok2resid = {t: i+1 for i, t in enumerate(sorted(set(tokens_of(sites))))}
            for gidx in sites:
                yield AtomRecord(chain.chain_name, tok2resid[token_of(gidx)], int(gidx))
    def iter_ligand_confs(self):
        # feats["ligand_mols"] = {asym_id: CCD RDKit mol} (tool exposes this)
        for chain in self.feats["record"][0].chains:
            mol = ligand_mols.get(chain.chain_id)
            if mol is None: continue
            mol = Chem.RemoveHs(mol)
            gidx = atoms_of_chain(chain.chain_id)         # global indices
            yield LigandConf(mol, mol.GetConformer().GetPositions(), gidx)
```
Key point: boltz had to *expose* `feats["ligand_mols"]` (a tool-specific data
publication) so the adapter could find each ligand's mol. That is a legitimate
tool-side change; the restraint logic still lives in rgi_toolkit.

## Worked example 2 — protenix (biotite AtomArray)

```python
class ProtenixAdapter:
    def __init__(self, feats): self.atom_array = feats["atom_array"]
    def iter_atoms(self):
        for i in range(len(self.atom_array)):
            yield AtomRecord(str(self.atom_array.label_asym_id[i]),
                             int(self.atom_array.res_id[i]), i)
    def iter_ligand_confs(self):
        # rebuild the ligand mol from the atom_array subset: elements + bonds +
        # 3D coords, then AssignStereochemistryFrom3D for chiral tags. mol atom i
        # corresponds to global_indices[i] by construction (no atom-order guesswork).
        for chain_id in hetero_chain_ids:
            idxs = atoms_of(chain_id)
            mol = build_rdkit_mol(elements[idxs], coords[idxs], bonds_local(idxs))
            yield LigandConf(mol, coords[idxs], idxs)
```

## Worked example 3 — AF3 (CCD-based batch, JAX; framework-free adapter in rgi_toolkit, thin shim in the tool)

AF3 coordinates are `(num_tokens, max_atoms_per_token, 3)`, so
`flat_idx = token_idx * max_atoms_per_token + within_token_idx`
(ligand atoms use `within = 0`).

```python
class AF3RestraintAdapter:
    def iter_atoms(self):
        # per-chain 1-based resid from asym_id; flat_idx = token*max + within
        for token_idx, aint in enumerate(self.token_asym_ids):
            for within in range(self.max_atoms_per_token):
                if not self.ref_mask[token_idx, within]: continue
                yield AtomRecord(self.asym_int_to_chain[int(aint)],
                                 per_chain_resid[token_idx],
                                 token_idx * self.max_atoms_per_token + within)
    def iter_ligand_confs(self):
        for chain in ligand_chains:
            mol = self.ligand_mols[chain]           # resolved by the in-tool shim (CCD/SMILES)
            flat, kept = self._flat_indices(chain)  # decode ref_atom_name_chars
            if 0 < len(kept) < mol.GetNumAtoms():
                mol = subset_mol(mol, kept)          # drop CCD-only atoms (leaving)
            yield LigandConf(mol, ref_pos.reshape(-1,3)[flat], flat)
```
Responsibility split: the **in-tool shim** (`build_af3_adapter`) does ONLY the
alphafold3-coupled step — CCD-by-name / SMILES mol resolution and reading
`fold_input` — then feeds the rgi_toolkit adapter plain data (batch dict, chain→asym
map, resolved mols). The **framework-free rgi_toolkit adapter** does the
`ref_atom_name_chars` decode, the leaving-atom subset (see pitfalls), the flat-index
formula, and the per-chain resid counter. Everything downstream (spec, energy, optim)
is rgi_toolkit.

## Full source

The eleven adapters are the ground truth:
- `RGI-toolkit/src/rgi_toolkit/boltz/adapter.py` — feats dict + exposed `ligand_mols`
- `RGI-toolkit/src/rgi_toolkit/protenix/adapter.py` — biotite AtomArray (real bonds + coords)
- `RGI-toolkit/src/rgi_toolkit/chai/adapter.py` — reference conformer; prefers the source SMILES (`_mol_from_smiles`, real bond orders), falling back to `build_ligand_mol(perceive_bonds=True)` when none is supplied
- `RGI-toolkit/src/rgi_toolkit/openfold3/adapter.py` — AtomArray with zeroed coords → geometry from `ref_pos`; ligand by `molecule_type_id`
- `RGI-toolkit/src/rgi_toolkit/esmfold2/adapter.py` — one token/atom; intra-ligand bonds + orders from `token_bonds` / `ligand_bond_orders` (CCD or SMILES)
- `RGI-toolkit/src/rgi_toolkit/alphafold3/adapter.py` — framework-free (JAX), fed by the in-tool shim `<af3>/src/alphafold3/model/restraints/adapter.py` (`build_af3_adapter` = CCD/SMILES mol resolution + `fold_input` read)
- `RGI-toolkit/src/rgi_toolkit/opendde/adapter.py` — OpenDDE AtomArray metadata + pre-expansion token mapping + `ref_pos`; ligand identity from `mol_type`
- `RGI-toolkit/src/rgi_toolkit/rosettafold3/adapter.py` — AtomArray metadata, final atom-to-token mapping, reference positions, and source ligand chemistry
- `RGI-toolkit/src/rgi_toolkit/bioemu2/adapter.py` — topology and reference coordinates supplied by the BioEmu2 shim
- `RGI-toolkit/src/rgi_toolkit/mol1/adapter.py` — shared Protenix chemistry with Mol-1's per-chain atom-to-token mapping
- `RGI-toolkit/src/rgi_toolkit/intellifold/adapter.py` — shared AF3 layout with CCD/SMILES molecules supplied by `intellifold.rgi.build_restraints`

The chai and openfold3 adapters are worth reading specifically for the "tool exposes
an incomplete ligand picture" cases (pitfalls 10–12).
