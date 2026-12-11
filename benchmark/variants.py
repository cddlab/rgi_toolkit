"""Model variants, fixed inference settings, and native guidance definitions.

This module has no third-party dependencies because predictor environments
import it through models.py.
"""

MODELS = {
    "boltz2": {"checkout": "boltz_restr", "label": "Boltz-2"},
    "boltz1": {"checkout": "boltz_restr", "label": "Boltz-1"},
    "protenix-v2": {"checkout": "protenix_restr", "label": "Protenix-v2"},
    "protenix-v1": {"checkout": "protenix_restr", "label": "Protenix-v1"},
    "alphafold3": {"checkout": "alphafold3_restr", "label": "AlphaFold3"},
    "chai-1": {"checkout": "chai-lab_restr", "label": "Chai-1"},
    "openfold-3": {"checkout": "openfold-3_restr", "label": "OpenFold-3"},
    "esmfold2": {"checkout": "esm_restr", "label": "ESMFold2"},
    "opendde": {"checkout": "OpenDDE_restr", "label": "OpenDDE"},
    "rosettafold3": {"checkout": "foundry_restr", "label": "RoseTTAFold3"},
    "bioemu2": {"checkout": "bioemu2_restr", "label": "BioEmu2"},
    "mol-1": {"checkout": "Mol-1_restr", "label": "Mol-1"},
    "intellifold": {"checkout": "IntelliFold_restr", "label": "IntelliFold"},
}

# Identifiers written by manifest version 1, which named models by checkout, and the
# identifiers of the runs prepared before the models took their published names.
LEGACY_MODELS = {
    "boltz_restr": "boltz2",
    "protenix_restr": "protenix-v2",
    "alphafold3_restr": "alphafold3",
    "chai-lab_restr": "chai-1",
    "openfold-3_restr": "openfold-3",
    "esm_restr": "esmfold2",
    "opendde-v1": "opendde",
    "rf3": "rosettafold3",
    "intellifold-v2": "intellifold",
}

# Settings recorded in each manifest. Values marked "upstream default" are not
# passed on the command line; the MSA-subsampling arm always uses one recycle.
SETTINGS = {
    "boltz2": {
        "model": "boltz2",
        "recycles": 3,
        "steps": 200,
        "step_scale": 1.5,
        "precision": "bf16-mixed",
        "source": "upstream default except samples",
    },
    "boltz1": {
        "model": "boltz1",
        "recycles": 3,
        "steps": 200,
        "step_scale": 1.638,
        "precision": "fp32",
        "source": "upstream default except samples",
    },
    "protenix-v2": {
        "model_name": "protenix-v2",
        "recycles": 10,
        "steps": 200,
        "precision": "upstream default",
    },
    "protenix-v1": {
        "model_name": "protenix_base_default_v1.0.0",
        "recycles": 10,
        "steps": 200,
        "precision": "upstream default",
    },
    "alphafold3": {
        "recycles": 10,
        "steps": 200,
        "precision": "upstream default",
        "data_pipeline": False,
        "source": "upstream default except samples",
    },
    "chai-1": {
        "recycles": 3,
        "steps": 200,
        "trunk_samples": 1,
        "precision": "upstream default",
        "source": "upstream default except samples",
    },
    "openfold-3": {
        "recycles": "upstream default",
        "steps": "upstream default",
        "templates": False,
        "precision": "upstream default",
    },
    "esmfold2": {
        "recycles": 20,
        "steps": 200,
        "msa_max_depth": 1024,
        "msa_column_mask_rate": 0.1,
        "precision": "upstream default",
    },
    "opendde": {
        "model_name": "opendde_v1",
        "recycles": 4,
        "steps": 200,
        "precision": "fp32",
        "kernels": {"trimul": "cuequivariance", "triatt": "cuequivariance"},
    },
    "rosettafold3": {
        "recycles": 10,
        "steps": 50,
        "early_stopping_plddt_threshold": None,
        "precision": "checkpoint default",
    },
    "bioemu2": {
        "mode": "structure",
        "sampler": "edm",
        "recycles": 3,
        "steps": 200,
        "step_scale": 1.5,
        "precision": "bf16-mixed",
        "embedding_seed": 0,
        "batch_size": "samples",
        "physicality_filter": False,
    },
    "mol-1": {
        "model_name": "mol-1-base",
        "recycles": 20,
        "steps": 200,
        "precision": "bf16",
    },
    "intellifold": {
        "recycles": 10,
        "steps": 200,
        "precision": "upstream default",
        "data_pipeline": False,
    },
}

_TFG = {
    "rho": 0.0,
    "mu": 0.1,
    "mc": {"std": 0.0, "batch": 1},
    "steps": {
        "tfg_outer": 1,
        "tfg_inner": 20,
        "projection_outer": 2,
        "projection_inner": 10,
    },
    "terms": {
        "VinaStericPotential": {"interval": 1, "weight": 0.1, "buffer": 0.225},
        "ExperimentalTorsionPotential": {"interval": 1, "weight": 0.0015},
        "InterchainBondPotential": {"interval": 1, "weight": 0.15, "buffer": 2.0},
        "PairwiseDistancePotential": {
            "interval": 1,
            "weight": 0.5,
            "enable_projection": True,
            "bond_buffer": 0.0,
            "angle_buffer": 0.0,
            "clash_buffer": 0.0,
        },
        "ChiralAtomPotential": {
            "interval": 1,
            "weight": 0.0,
            "enable_projection": True,
            "buffer": 0.6155,
        },
        "StereoBondPotential": {"interval": 1, "weight": 0.25, "buffer": 0.5236},
        "PlanarImproperPotential": {"interval": 1, "weight": 0.12},
        "LinearBondPotential": {
            "interval": 1,
            "weight": 0.25,
            "buffer": 0.08726646259,
        },
    },
}
_BOLTZ_STEERING = {
    "fk_steering": True,
    "physical_guidance_update": True,
    "contact_guidance_update": True,
    "num_particles": 3,
    "fk_lambda": 4.0,
    "fk_resampling_interval": 3,
    "num_gd_steps": 20,
}

# Upstream guidance with default parameters. Each entry records the exact
# switch passed to the predictor and the default values it activates.
GUIDANCE = {
    "boltz2": {
        "method": "Boltz steering potentials",
        "flags": ["--use_potentials"],
        "parameters": _BOLTZ_STEERING,
    },
    "boltz1": {
        "method": "Boltz steering potentials",
        "flags": ["--use_potentials"],
        "parameters": _BOLTZ_STEERING,
    },
    "protenix-v2": {
        "method": "Protenix training-free guidance",
        "flags": ["--sample_diffusion.guidance.enable", "true"],
        "parameters": _TFG,
    },
    "protenix-v1": {
        "method": "Protenix training-free guidance",
        "flags": ["--sample_diffusion.guidance.enable", "true"],
        "parameters": _TFG,
    },
    "opendde": {
        "method": "OpenDDE training-free guidance",
        "flags": ["--use_tfg_guidance", "true"],
        "parameters": _TFG,
    },
    "bioemu2": {
        "method": "BioEmu2 edm_gd sampler preset",
        "flags": ["sampler_from_preset('edm_gd', mode='structure')"],
        "parameters": {
            "sampler": "GuidedFKSampler",
            "num_gd_steps": 20,
            "resampling_interval": None,
            "step_scale": 1.5,
            "potentials": "ten upstream default physicality potentials",
        },
    },
    "intellifold": {
        "method": "IntelliFold steering",
        "flags": [
            "--steering",
            "--steering_num_gd_steps=20",
            "--steering_weight_scale=1.0",
        ],
        "parameters": {"num_gd_steps": 20, "weight_scale": 1.0},
    },
}

# Models whose CIF B-factors hold pLDDT on a 0-1 scale.
UNIT_PLDDT = frozenset({"rosettafold3"})
# Models that write no confidence estimates.
NO_CONFIDENCE = frozenset({"bioemu2"})
JAX_MODELS = frozenset({"alphafold3", "intellifold"})


def model_id(name):
    name = LEGACY_MODELS.get(name, name)
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    return name


def checkout(name):
    return MODELS[model_id(name)]["checkout"]
