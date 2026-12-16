# MACE-LoRA-ads: changes relative to MACE

This fork is based on MACE 0.3.15 (upstream commit `667eee4`) and adds:

1. **Fixed atoms and per-atom force weights** in the training loss
2. **An on-the-fly adsorption-energy benchmark** evaluated during training

LoRA fine-tuning itself uses the standard MACE options (`--lora`, `--lora_rank`, `--lora_alpha`).

---

## 1. Fixed atoms and per-atom force weights

Atoms that were fixed in the DFT geometry optimisation have zero forces and are excluded from the force loss and from the force metrics. Adsorbate atoms can be given a larger force weight.

Two optional per-atom columns are read from extxyz files:

```
Properties=species:S:1:pos:R:3:fixed:I:1:atom_forces_weight:R:1:forces:R:3
Rh  ...  1  1.0  ...    # fixed slab atom: excluded from the force loss
Rh  ...  0  1.0  ...    # free slab atom
C   ...  0  5.0  ...    # adsorbate atom with force weight 5
```

- `fixed` (`1` = fixed, `0` = free). If absent, all atoms are free.
- `atom_forces_weight` (default 1). Affects the force loss only, not the energy loss.

With the default loss (`--loss weighted`), the force term is

```
L_F = 1/(3·N_free) · Σ_{i∈free} Σ_a  w_c · wF_c · w_i · (F_ref[i,a] − F_pred[i,a])²
```

where `w_c` and `wF_c` are the configuration `weight` and `forces_weight`, and `w_i` is `atom_forces_weight`. The `huber`, `universal`, `l1l2energyforces` and other force losses apply the same mask and weights.

`add_weights.py` adds `atom_forces_weight` to existing extxyz files (adsorbate elements and weight are set at the top of the script).

In the accompanying paper, all free atoms have weight 1.

---

## 2. Adsorption-energy benchmark

At every `eval_interval`, the current model (EMA weights if enabled) predicts the adsorption energies

```
E_ads = E(slab+ads) − E(slab) − E(gas)
```

of all sites and compares them with the DFT values read from CP2K PDB trajectories (`*-pos-1.pdb`). Results are written to CSV files and parity plots, and summarised in the training log. The benchmark only reports; it is not used for checkpoint selection or early stopping.

### Input

A JSON file lists the systems:

```json
[
  {"name": "CO/111", "surface_dir": "/path/to/CO/111/slab",
   "gas_dir": "/path/to/gas/CO", "ads_dir": "/path/to/CO/111"},
  {"name": "H/111",  "surface_dir": "/path/to/H/111/slab",
   "gas_dir": "/path/to/gas/H2", "ads_dir": "/path/to/H/111"}
]
```

`ads_dir` contains one `opt_*` subdirectory per adsorption site. Fixed atoms are taken from a `FixAtoms` constraint in the structure file or, if absent, from `&FIXED_ATOMS` in a `*.inp` file in the same directory.

### Example

```bash
mace_run_train \
    --foundation_model="mh-1" --foundation_head="omat_pbe" \
    --train_file="train.extxyz" --test_file="test.extxyz" \
    --lora=True --lora_rank=4 --lora_alpha=1.0 \
    ... \
    --adsorption_benchmark=True \
    --adsorption_benchmark_config="benchmark_config.json" \
    --adsorption_hartree_to_ev=27.211386245988
```

### Options

| Option | Default | Description |
|---|---|---|
| `--adsorption_benchmark` | `False` | Enable the benchmark |
| `--adsorption_benchmark_config` | `None` | JSON file with the systems |
| `--adsorption_surface_dir`, `--adsorption_gas_dir`, `--adsorption_ads_dir` | `None` | Single-system alternative to the JSON file |
| `--adsorption_output_dir` | `<results_dir>/adsorption_benchmark` | Output directory |
| `--adsorption_sites` / `--adsorption_sites_key` | all sites | Evaluate only the listed sites, or the sites under the given key (e.g. `valid_sites`) of each system |
| `--adsorption_hartree_to_ev` | `27.2114` | Hartree-to-eV factor for the DFT energies. **Set it to the factor used for the training data** (27.211386245988, CODATA 2018); a mismatch shifts every adsorption-energy error by E_total[Ha] × Δfactor |
| `--adsorption_fmax` | `0.05` | Force threshold for `relax` mode (eV/Å) |
| `--adsorption_benchmark_device` | `cpu` | Device for the benchmark |

### Output

Per epoch and system: CSV files and parity plots, plus combined files. For reproducibility, each CSV row records the epoch, a model fingerprint (SHA-256 of the `state_dict`), the weights used (EMA or raw) and the conversion factor; `checkpoint_index.csv` maps fingerprints to checkpoint files.

**Note:** by default MACE does not keep intermediate checkpoints, so benchmark results of most epochs have no corresponding model file. Use `--save_all_checkpoints` if these models are needed.
