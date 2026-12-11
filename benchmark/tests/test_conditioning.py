import csv
from dataclasses import dataclass

import numpy as np
import pytest
import yaml
from test_variants import job

import conditioning
from inputs import write_input
from models import command

# Two receptor residues of the demonstration sequence below, and the ligand atoms of
# SMILES: a pocket names residues only, a contact site names one ligand atom each.
SEQUENCE = "MAGKL"
NAMES = ["C1", "C2", "C3", "C4", "O1", "O2"]
POCKET = {
    "kind": "pocket",
    "contacts": [
        {"resid": 2, "max_distance": 6.0},
        {"resid": 5, "max_distance": 6.0},
    ],
}
CONTACTS = {
    "kind": "contacts",
    "contacts": [
        {"atom": 0, "resid": 2, "max_distance": 3.4},
        {"atom": 4, "resid": 5, "max_distance": 4.8},
    ],
}


@dataclass
class Atom:
    chain: str
    resid: int


def prediction():
    """One receptor atom per conditioned residue, and the ligand 3.5 A from the first."""
    atoms = [Atom("A", 2), Atom("A", 5)]
    xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    ligand = np.zeros((len(NAMES), 3))
    ligand[0] = [3.5, 0.0, 0.0]
    ligand[4] = [15.0, 0.0, 0.0]
    return ligand, atoms, xyz


def test_bounds_move_into_the_range_the_predictor_is_trained_on():
    assert conditioning.bound("boltz2", 3.4) == 4.0
    assert conditioning.bound("boltz2", 6.0) == 6.0
    assert conditioning.bound("chai-1", 4.8) == 6.0
    assert conditioning.bound("chai-1", 25.0) == 20.0


def test_boltz_reads_a_pocket_and_single_ligand_atoms():
    (entry,) = conditioning.boltz_constraints(POCKET, NAMES, force=False)
    assert entry["pocket"] == {
        "binder": "B",
        "contacts": [["A", 2], ["A", 5]],
        "max_distance": 6.0,
    }
    entries = conditioning.boltz_constraints(CONTACTS, NAMES, force=True)
    assert [entry["contact"]["token1"] for entry in entries] == [
        ["B", "C1"],
        ["B", "O1"],
    ]
    assert [entry["contact"]["token2"] for entry in entries] == [["A", 2], ["A", 5]]
    assert [entry["contact"]["max_distance"] for entry in entries] == [4.0, 4.8]
    assert all(entry["contact"]["force"] for entry in entries)


def test_chai_reads_pocket_restraints_whatever_the_site_names():
    rows = conditioning.chai_rows(CONTACTS, SEQUENCE)
    assert [row["res_idxB"] for row in rows] == ["A2", "L5"]
    assert [row["connection_type"] for row in rows] == ["pocket", "pocket"]
    assert [row["res_idxA"] for row in rows] == ["", ""]
    assert [row["max_distance_angstrom"] for row in rows] == [6.0, 6.0]
    assert [row["restraint_id"] for row in rows] == ["restraint_0", "restraint_1"]


def test_only_boltz_applies_the_site_as_a_guidance_potential():
    assert conditioning.payload(CONTACTS, "chai-1", NAMES, SEQUENCE, force=True) is None
    given = conditioning.payload(CONTACTS, "boltz2", NAMES, SEQUENCE, force=True)
    assert len(given["constraints"]) == 2
    with pytest.raises(ValueError):
        conditioning.payload(POCKET, "alphafold3", NAMES, SEQUENCE)


def test_a_pocket_carries_one_bound_for_all_its_residues():
    mixed = {
        "kind": "pocket",
        "contacts": [
            {"resid": 2, "max_distance": 6.0},
            {"resid": 5, "max_distance": 8.0},
        ],
    }
    with pytest.raises(ValueError):
        conditioning.boltz_constraints(mixed, NAMES, force=False)


def test_satisfaction_follows_what_the_predictor_was_given():
    ligand, atoms, xyz = prediction()
    # Boltz-2 names one ligand atom per contact: the first is within its 4.0 A bound
    # and the second is 5.0 A from its residue, outside the 4.8 A bound.
    assert conditioning.satisfied(CONTACTS, "boltz2", ligand, atoms, xyz) == {
        "contacts_within_bound": 1,
        "contacts_total": 2,
    }
    # Chai-1 is given the residues as a pocket, so any ligand atom within 6.0 A counts.
    assert conditioning.satisfied(CONTACTS, "chai-1", ligand, atoms, xyz) == {
        "contacts_within_bound": 2,
        "contacts_total": 2,
    }


def test_chai_reads_each_contacted_residue_once():
    site = {
        "kind": "contacts",
        "contacts": [
            *CONTACTS["contacts"],
            {"atom": 1, "resid": 5, "max_distance": 6.5},
        ],
    }
    rows = conditioning.chai_rows(site, SEQUENCE)
    assert [(row["res_idxB"], row["max_distance_angstrom"]) for row in rows] == [
        ("A2", 6.0),
        ("L5", 6.5),
    ]
    ligand, atoms, xyz = prediction()
    assert conditioning.satisfied(site, "chai-1", ligand, atoms, xyz) == {
        "contacts_within_bound": 2,
        "contacts_total": 2,
    }
    assert (
        conditioning.satisfied(site, "boltz2", ligand, atoms, xyz)["contacts_total"]
        == 3
    )


def test_conditioned_inputs_carry_the_site_and_no_restraints(tmp_path):
    given = conditioning.payload(POCKET, "boltz2", NAMES, SEQUENCE)
    write_input(tmp_path, job("boltz2", arm="cond", conditioning=given))
    obj = yaml.safe_load((tmp_path / "input.yaml").read_text())
    assert obj["constraints"] == given["constraints"]
    assert "restraints_config" not in obj
    folder = tmp_path / "chai"
    folder.mkdir()
    given = conditioning.payload(CONTACTS, "chai-1", NAMES, SEQUENCE)
    chai = job("chai-1", arm="cond", conditioning=given)
    write_input(folder, chai)
    rows = list(csv.DictReader((folder / "constraints.csv").open()))
    assert [row["res_idxB"] for row in rows] == ["A2", "L5"]
    assert not (folder / "restraints.yaml").exists()
    cmd = command(chai, {})
    assert cmd[cmd.index("--constraint-path") + 1] == "constraints.csv"
    assert "--restraints-config-path" not in cmd


def test_the_demonstrations_state_a_site_for_both_distance_examples():
    from common import protocol

    demos = {demo["name"]: demo for demo in protocol("demos")["demonstrations"]}
    assert demos["ligand-pocket"]["conditioning"]["kind"] == "pocket"
    assert demos["ligand-pose-dist"]["conditioning"] == {
        "kind": "contacts",
        "variant": "contacts",
        "atoms": [14, 1, 10, 16],
    }


def test_predictors_that_read_a_site_are_restrained_on_it(monkeypatch):
    import demos

    monkeypatch.setattr(demos, "crystal_ligand", lambda path, smiles: np.zeros((20, 3)))
    monkeypatch.setattr(demos, "receptor_structure", lambda path: None)
    monkeypatch.setattr(demos, "sequence_offset", lambda receptor, sequence: 0)
    monkeypatch.setattr(
        demos,
        "nearest_protein_atoms",
        lambda receptor, xyz, indices, offset, cutoff: [
            {"atom": index, "resid": 100 + index, "name": "OG", "distance": 3.0}
            for index in indices
        ],
    )
    _, (demo,) = demos.demonstrations(["ligand-pose-dist"])
    row = {"smiles": "C", "sdf": None, "receptor": None, "sequence": "M"}

    def restrained(built):
        entries = built["contacts"]["distance_restraints_config"]
        return [entry["atom_selection1"]["ligand"][0] for entry in entries]

    built, record = demos.build(demo, row)
    on_site, _ = demos.build(demo, row, demos.site_atoms(demo))
    site = record["conditioning"]["contacts"]
    assert restrained(built) == [10, 15, 16, 17]
    assert (
        restrained(on_site) == [contact["atom"] for contact in site] == [14, 1, 10, 16]
    )
    assert {contact["max_distance"] for contact in site} == {3.5}
