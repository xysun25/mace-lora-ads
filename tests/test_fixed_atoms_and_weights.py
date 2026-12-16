"""Tests for the fork additions: fixed-atom force masking, per-atom force
weights (``atom_forces_weight``) and the adsorption-benchmark provenance /
site-selection options.

All reference values are computed by hand (NumPy) from the definitions in
``mace/modules/loss.py`` so the tests document the implemented formulas.
"""

from copy import deepcopy
from pathlib import Path

import ase
import ase.io
import numpy as np
import pandas as pd
import pytest
import torch

from mace import modules
from mace.data import AtomicData, Configuration, config_from_atoms
from mace.data.utils import KeySpecification
from mace.modules.loss import (
    WeightedEnergyForcesL1L2Loss,
    WeightedEnergyForcesLoss,
    WeightedHuberEnergyForcesStressLoss,
    conditional_mse_forces,
    mean_normed_error_forces,
    mean_squared_error_forces,
)
from mace.tools import AtomicNumberTable, torch_geometric
from mace.tools.train import MACELoss
from mace.tools.utils import filter_nonzero_weight

TABLE = AtomicNumberTable([1, 6, 8, 29])


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


# ----------------------------------------------------------------------------- helpers
def _config(n_atoms, seed, fixed=None, atom_w=None, weight=1.0, forces_weight=1.0):
    rng = np.random.default_rng(seed)
    props = {
        "energy": float(rng.normal()),
        "forces": rng.normal(size=(n_atoms, 3)),
    }
    if fixed is not None:
        props["fixed"] = np.asarray(fixed, dtype=np.int32)
    if atom_w is not None:
        props["atom_forces_weight"] = np.asarray(atom_w, dtype=np.float64)
    return Configuration(
        atomic_numbers=np.array([29] * (n_atoms - 1) + [8]),
        positions=np.arange(n_atoms * 3, dtype=float).reshape(n_atoms, 3) * 0.9,
        properties=props,
        property_weights={"energy": 1.0, "forces": forces_weight},
        weight=weight,
        cell=np.eye(3) * 20.0,
        pbc=(False, False, False),
    )


def _batch(configs):
    data = [AtomicData.from_config(c, z_table=TABLE, cutoff=3.0) for c in configs]
    loader = torch_geometric.dataloader.DataLoader(
        dataset=data, batch_size=len(data), shuffle=False, drop_last=False
    )
    return next(iter(loader))


def _pred(batch, seed=123, delta_fixed=None):
    """Prediction = reference + random error; optional huge error on fixed atoms."""
    g = torch.Generator().manual_seed(seed)
    df = torch.randn(batch.forces.shape, generator=g)
    if delta_fixed is not None:
        df[batch.fixed.bool()] = delta_fixed
    de = torch.randn(batch.energy.shape, generator=g)
    return {"forces": batch.forces + df, "energy": batch.energy + de}


def _upstream_force_metric_lists(batch, out):
    """Upstream (667eee4) MACELoss.update force branch, verbatim logic."""
    fs, delta_fs = [batch.forces], [batch.forces - out["forces"]]
    computed = filter_nonzero_weight(
        batch, delta_fs, batch.weight, batch.forces_weight, spread_atoms=True
    )
    return fs, delta_fs, computed


def _metrics(batch, out, loss_fn=None):
    m = MACELoss(loss_fn=loss_fn or WeightedEnergyForcesLoss(1.0, 1.0))
    m.update(batch, out)
    return m.compute()[1]


# ------------------------------------------------------------------- 3. data defaults
def test_defaults_fixed_zero_and_atom_weight_one():
    data = AtomicData.from_config(_config(4, 0), z_table=TABLE, cutoff=3.0)
    assert data.fixed.dtype == torch.long and data.fixed.shape == (4,)
    assert torch.all(data.fixed == 0)
    assert data.atom_forces_weight.dtype == torch.get_default_dtype()
    assert data.atom_forces_weight.shape == (4, 1)
    assert torch.all(data.atom_forces_weight == 1.0)


def test_fixed_and_weights_read_from_ase_arrays():
    atoms = ase.Atoms("Cu3O", positions=np.arange(12.0).reshape(4, 3), cell=[20] * 3)
    atoms.info["REF_energy"] = -1.0
    atoms.arrays["REF_forces"] = np.ones((4, 3))
    atoms.arrays["fixed"] = np.array([1, 1, 0, 0])
    atoms.arrays["atom_forces_weight"] = np.array([1.0, 1.0, 1.0, 5.0])
    keyspec = KeySpecification(
        info_keys={"energy": "REF_energy"}, arrays_keys={"forces": "REF_forces"}
    )
    cfg = config_from_atoms(atoms, key_specification=keyspec)
    data = AtomicData.from_config(cfg, z_table=TABLE, cutoff=3.0)
    assert data.fixed.tolist() == [1, 1, 0, 0]
    assert data.atom_forces_weight.squeeze(-1).tolist() == [1.0, 1.0, 1.0, 5.0]


def test_fixed_bool_and_column_shape_accepted():
    cfg = _config(3, 1)
    cfg.properties["fixed"] = np.array([[True], [False], [False]])
    data = AtomicData.from_config(cfg, z_table=TABLE, cutoff=3.0)
    assert data.fixed.tolist() == [1, 0, 0]


@pytest.mark.parametrize("bad", [np.array([1, 0]), np.zeros((3, 3), dtype=int)])
def test_fixed_wrong_length_raises(bad):
    cfg = _config(3, 2)
    cfg.properties["fixed"] = bad
    with pytest.raises(ValueError, match="'fixed'"):
        AtomicData.from_config(cfg, z_table=TABLE, cutoff=3.0)


def test_atom_forces_weight_wrong_length_or_negative_raises():
    cfg = _config(3, 3, atom_w=[1.0, 2.0])
    with pytest.raises(ValueError, match="atom_forces_weight"):
        AtomicData.from_config(cfg, z_table=TABLE, cutoff=3.0)
    cfg = _config(3, 3, atom_w=[1.0, -2.0, 1.0])
    with pytest.raises(ValueError, match="non-negative"):
        AtomicData.from_config(cfg, z_table=TABLE, cutoff=3.0)


# -------------------------------------------------------- 5a. masked MSE, hand-computed
def test_masked_mse_force_loss_hand_computed():
    c1 = _config(3, 10, fixed=[1, 0, 0], atom_w=[2.0, 1.0, 0.5], weight=1.0)
    c2 = _config(2, 11, fixed=[0, 1], atom_w=[3.0, 1.0], weight=2.0, forces_weight=0.5)
    batch = _batch([c1, c2])
    out = _pred(batch)

    d2 = ((batch.forces - out["forces"]) ** 2).numpy()  # [5, 3]
    w_cfg = np.array([1.0, 1.0, 1.0, 2.0 * 0.5, 2.0 * 0.5])  # weight*forces_weight
    w_atom = np.array([2.0, 1.0, 0.5, 3.0, 1.0])
    free = np.array([False, True, True, True, False])
    expected = (w_cfg[free, None] * w_atom[free, None] * d2[free]).sum() / (3 * free.sum())

    got = mean_squared_error_forces(batch, out).item()
    assert got == pytest.approx(expected, rel=1e-12)
    # The weighted loss module adds the energy term; with energy_weight=0 it
    # must equal forces_weight * L_F.
    lf = WeightedEnergyForcesLoss(energy_weight=0.0, forces_weight=7.0)(batch, out).item()
    assert lf == pytest.approx(7.0 * expected, rel=1e-12)


def test_masked_mse_ignores_errors_on_fixed_atoms():
    c1 = _config(3, 12, fixed=[1, 0, 0])
    c2 = _config(2, 13, fixed=[0, 1])
    batch = _batch([c1, c2])
    a = mean_squared_error_forces(batch, _pred(batch, delta_fixed=0.0)).item()
    b = mean_squared_error_forces(batch, _pred(batch, delta_fixed=1e3)).item()
    assert a == pytest.approx(b, rel=1e-12)


def test_all_atoms_fixed_gives_zero_not_nan():
    batch = _batch([_config(2, 14, fixed=[1, 1])])
    out = _pred(batch)
    for fn in (mean_squared_error_forces, mean_normed_error_forces, conditional_mse_forces):
        val = fn(batch, out)
        assert torch.isfinite(val) and val.item() == 0.0
    huber = WeightedHuberEnergyForcesStressLoss(0.0, 1.0, 0.0)
    batch.stress = torch.zeros(1, 3, 3)
    out["stress"] = torch.zeros(1, 3, 3)
    assert huber(batch, out).item() == 0.0


# -------------------------------------------------- 2. other losses honour atom weights
def test_l2_norm_loss_honours_fixed_and_atom_weights():
    c1 = _config(3, 20, fixed=[0, 1, 0], atom_w=[4.0, 1.0, 0.25])
    batch = _batch([c1])
    out = _pred(batch)
    norms = np.linalg.norm((batch.forces - out["forces"]).numpy(), axis=-1)
    expected = (np.array([4.0, 0.25]) * norms[[0, 2]]).mean()
    assert mean_normed_error_forces(batch, out).item() == pytest.approx(expected, rel=1e-12)
    loss = WeightedEnergyForcesL1L2Loss(energy_weight=0.0, forces_weight=1.0)
    assert loss(batch, out).item() == pytest.approx(expected, rel=1e-12)


def test_huber_loss_honours_atom_weights_and_is_upstream_without_them():
    huber = WeightedHuberEnergyForcesStressLoss(0.0, 1.0, 0.0, huber_delta=0.5)
    c1 = _config(3, 21, fixed=[1, 0, 0], atom_w=[1.0, 2.0, 3.0])
    batch = _batch([c1])
    batch.stress = torch.zeros(1, 3, 3)
    out = _pred(batch)
    out["stress"] = torch.zeros(1, 3, 3)
    el = torch.nn.functional.huber_loss(
        batch.forces, out["forces"], reduction="none", delta=0.5
    ).numpy()
    expected = (np.array([[2.0], [3.0]]) * el[1:]).mean()
    assert huber(batch, out).item() == pytest.approx(expected, rel=1e-12)

    # no fixed, unit weights -> exactly torch's mean Huber (upstream code path)
    b2 = _batch([_config(3, 22)])
    b2.stress = torch.zeros(1, 3, 3)
    o2 = _pred(b2)
    o2["stress"] = torch.zeros(1, 3, 3)
    ref = torch.nn.functional.huber_loss(b2.forces, o2["forces"], reduction="mean", delta=0.5)
    assert huber(b2, o2).item() == ref.item()


def test_conditional_mse_honours_atom_weights():
    c1 = _config(2, 23, atom_w=[2.0, 0.0])
    batch = _batch([c1])
    out = _pred(batch)
    d2 = ((batch.forces - out["forces"]) ** 2).numpy()  # |F_ref| < 100 -> factor 1.0
    expected = (np.array([[2.0], [0.0]]) * d2).mean()
    assert conditional_mse_forces(batch, out).item() == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------- 1. MACELoss force metrics (RMSE/MAE)
def test_maceloss_force_rmse_excludes_fixed_atoms():
    c1 = _config(3, 30, fixed=[1, 0, 0])
    c2 = _config(2, 31, fixed=[0, 1])
    batch = _batch([c1, c2])
    out = _pred(batch, delta_fixed=50.0)  # huge errors on fixed atoms only
    d = (batch.forces - out["forces"]).numpy()
    free = np.array([False, True, True, True, False])
    aux = _metrics(batch, out)
    assert aux["rmse_f"] == pytest.approx(np.sqrt((d[free] ** 2).mean()), rel=1e-12)
    assert aux["mae_f"] == pytest.approx(np.abs(d[free]).mean(), rel=1e-12)
    assert aux["rmse_f"] < 5.0  # would be > 20 if the fixed atoms were counted


def test_maceloss_respects_zero_forces_weight_with_fixed_atoms():
    # config 2 has forces_weight = 0 -> none of its atoms may enter the metric;
    # config 1 keeps the fixed-atom exclusion.
    c1 = _config(3, 32, fixed=[1, 0, 0])
    c2 = _config(2, 33, fixed=[0, 0], forces_weight=0.0)
    batch = _batch([c1, c2])
    out = _pred(batch)
    d = (batch.forces - out["forces"]).numpy()
    aux = _metrics(batch, out)
    assert aux["rmse_f"] == pytest.approx(np.sqrt((d[[1, 2]] ** 2).mean()), rel=1e-12)
    # zero config weight behaves the same
    c3 = _config(2, 33, fixed=[0, 0], weight=0.0)
    batch = _batch([c1, c3])
    out = _pred(batch)
    d = (batch.forces - out["forces"]).numpy()
    assert _metrics(batch, out)["rmse_f"] == pytest.approx(
        np.sqrt((d[[1, 2]] ** 2).mean()), rel=1e-12
    )


def test_maceloss_all_forces_excluded_reports_no_force_metric():
    batch = _batch([_config(2, 34, fixed=[1, 1])])
    aux = _metrics(batch, _pred(batch))
    assert "rmse_f" not in aux or format(aux["rmse_f"]) == "None"


def test_maceloss_concatenates_batches_with_and_without_fixed():
    m = MACELoss(loss_fn=WeightedEnergyForcesLoss(1.0, 1.0))
    b1 = _batch([_config(3, 35, fixed=[1, 0, 0])])
    b2 = _batch([_config(2, 36)])
    o1, o2 = _pred(b1), _pred(b2, seed=5)
    m.update(b1, o1)
    m.update(b2, o2)
    aux = m.compute()[1]
    d = np.concatenate(
        [(b1.forces - o1["forces"]).numpy()[1:], (b2.forces - o2["forces"]).numpy()]
    )
    assert aux["rmse_f"] == pytest.approx(np.sqrt((d ** 2).mean()), rel=1e-12)


# ----------------------------------------- configs without `fixed` == upstream exactly
def test_configs_without_fixed_match_upstream_loss_and_metrics():
    c1 = _config(3, 40)
    c2 = _config(2, 41, forces_weight=0.0)  # upstream filters this in metrics
    c3 = _config(4, 42, weight=0.5)
    batch = _batch([c1, c2, c3])
    out = _pred(batch)

    # loss: upstream mean_squared_error_forces formula
    cw = torch.repeat_interleave(batch.weight, batch.ptr[1:] - batch.ptr[:-1]).unsqueeze(-1)
    cfw = torch.repeat_interleave(batch.forces_weight, batch.ptr[1:] - batch.ptr[:-1]).unsqueeze(-1)
    upstream_loss = torch.mean(cw * cfw * torch.square(batch.forces - out["forces"]))
    assert mean_squared_error_forces(batch, out).item() == upstream_loss.item()

    # metrics: upstream MACELoss.update force branch
    fs, delta_fs, computed = _upstream_force_metric_lists(batch, out)
    assert computed == 1.0
    up_delta = torch.cat(delta_fs).numpy()
    up_fs = torch.cat(fs).numpy()
    aux = _metrics(batch, out)
    assert aux["rmse_f"] == pytest.approx(np.sqrt(np.mean(up_delta ** 2)), rel=1e-12)
    assert aux["mae_f"] == pytest.approx(np.mean(np.abs(up_delta)), rel=1e-12)
    assert aux["q95_f"] == pytest.approx(np.percentile(np.abs(up_delta), 95), rel=1e-12)
    up_rel = np.sqrt(np.mean(up_delta ** 2)) / (np.sqrt(np.mean(up_fs ** 2)) + 1e-9) * 100
    assert aux["rel_rmse_f"] == pytest.approx(up_rel, rel=1e-12)


def test_unit_atom_weights_equal_absent_atom_weights():
    base = [_config(3, 50, fixed=[1, 0, 0]), _config(2, 51)]
    ones = [deepcopy(base[0]), deepcopy(base[1])]
    for c in ones:
        c.properties["atom_forces_weight"] = np.ones(len(c.atomic_numbers))
    b0, b1 = _batch(base), _batch(ones)
    out = _pred(b0)
    assert mean_squared_error_forces(b0, out).item() == mean_squared_error_forces(b1, out).item()


def test_universal_loss_runs_with_masks_and_weights():
    loss = modules.UniversalLoss(1.0, 1.0, 0.0, huber_delta=0.01)
    batch = _batch([_config(3, 60, fixed=[1, 0, 0], atom_w=[1, 2, 1]), _config(2, 61)])
    batch.stress = torch.zeros(2, 3, 3)
    out = _pred(batch)
    out["stress"] = torch.zeros(2, 3, 3)
    a = loss(batch, out).item()
    out_fixed = dict(out)
    out_fixed["forces"] = out["forces"].clone()
    out_fixed["forces"][0] += 1e3  # atom 0 is fixed
    assert np.isfinite(a) and loss(batch, out_fixed).item() == pytest.approx(a, rel=1e-12)
    all_fixed = _batch([_config(2, 62, fixed=[1, 1])])
    all_fixed.stress = torch.zeros(1, 3, 3)
    o = _pred(all_fixed)
    o["stress"] = torch.zeros(1, 3, 3)
    assert np.isfinite(loss(all_fixed, o).item())


# ------------------------------------------------------------- 4. adsorption benchmark
def _write_cp2k_pdb(path: Path, atoms: ase.Atoms, e_ha: float) -> None:
    ase.io.write(str(path), atoms, format="proteindatabank")
    text = path.read_text()
    path.write_text(f"REMARK   Step 1, E = {e_ha:.10f}\n" + text)


@pytest.fixture(name="ads_tree")
def fixture_ads_tree(tmp_path):
    from ase.build import fcc111, molecule

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=6.0)
    slab_dir = tmp_path / "slab"
    slab_dir.mkdir()
    _write_cp2k_pdb(slab_dir / "slab-pos-1.pdb", slab, -10.0)
    (slab_dir / "cp2k.inp").write_text(
        "&MOTION\n &CONSTRAINT\n  &FIXED_ATOMS\n   LIST 1..4\n  &END FIXED_ATOMS\n"
        " &END CONSTRAINT\n&END MOTION\n"
    )
    gas_dir = tmp_path / "CO_gas"
    gas_dir.mkdir()
    co = molecule("CO")
    co.cell = [10, 10, 10]
    _write_cp2k_pdb(gas_dir / "co-pos-1.pdb", co, -1.0)
    ads_dir = tmp_path / "ads"
    ads_dir.mkdir()
    for i in (1, 2, 3):
        d = ads_dir / f"opt_{i}"
        d.mkdir()
        a = slab.copy()
        top = a.positions[:, 2].max()
        a += ase.Atoms("CO", positions=[[1.0 * i, 0.5, top + 1.9], [1.0 * i, 0.5, top + 3.05]])
        _write_cp2k_pdb(d / "x-pos-1.pdb", a, -11.0 - 0.01 * i)
    return tmp_path


class _ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.arange(4, dtype=torch.float64))


def _patched_factory(monkeypatch):
    from ase.calculators.emt import EMT

    import mace.calculators.mace as mace_calc_mod
    from mace.tools import adsorption_benchmark as ab

    monkeypatch.setattr(mace_calc_mod, "MACECalculator", lambda **kwargs: EMT())
    return ab


def test_select_sites_aliases_and_unknown():
    from mace.tools.adsorption_benchmark import select_sites

    cfgs = [{"opt_dir": f"opt_{i}"} for i in (1, 2, 10)]
    assert [c["opt_dir"] for c in select_sites(cfgs, ["opt_2", "site_10"])] == ["opt_2", "opt_10"]
    assert [c["opt_dir"] for c in select_sites(cfgs, [1])] == ["opt_1"]
    assert select_sites(cfgs, None) is cfgs
    with pytest.raises(ValueError):
        select_sites(cfgs, ["opt_7"])


def test_model_fingerprint_tracks_weights():
    from mace.tools.adsorption_benchmark import model_fingerprint

    m = _ToyModel()
    fp1 = model_fingerprint(m)
    assert fp1 == model_fingerprint(deepcopy(m))
    with torch.no_grad():
        m.w[0] += 1e-12
    assert model_fingerprint(m) != fp1


def test_benchmark_csv_has_epoch_and_model_identity(ads_tree, monkeypatch, tmp_path):
    ab = _patched_factory(monkeypatch)
    systems = [{
        "name": "Cu/CO/111", "surface_dir": str(ads_tree / "slab"),
        "gas_dir": str(ads_tree / "CO_gas"), "ads_dir": str(ads_tree / "ads"),
        "valid_sites": ["opt_2"],
    }]
    out = tmp_path / "bench"
    fn = ab.make_adsorption_benchmark_fn(
        output_dir=str(out), systems=systems, combos=["slab-dft_gas-dft_sp"],
        run_tag="unit_run",
    )
    model = _ToyModel()
    fn(7, model, weights_source="ema")
    fn.record_checkpoint(7, "ckpt/unit_run_epoch-7.pt", model, weights_source="ema")
    fp = ab.model_fingerprint(model)

    per = pd.read_csv(out / "Cu_CO_111" / "adsorption_benchmark_epoch0007_slab-dft_gas-dft_sp.csv")
    assert set(per["epoch"]) == {7}
    assert set(per["model_fingerprint"]) == {fp}
    assert set(per["weights_source"]) == {"ema"}
    assert set(per["run_tag"]) == {"unit_run"}
    assert set(per["site_subset"]) == {"all"}
    assert sorted(per["opt_dir"]) == ["opt_1", "opt_2", "opt_3"]  # default unchanged
    grand = pd.read_csv(out / "adsorption_benchmark_epoch0007_all.csv")
    assert {"epoch", "model_fingerprint"} <= set(grand.columns)
    summ = pd.read_csv(out / "adsorption_benchmark_summary.csv")
    assert set(summ["epoch"]) == {7} and set(summ["model_fingerprint"]) == {fp}
    idx = pd.read_csv(out / "checkpoint_index.csv")
    assert idx.loc[0, "model_fingerprint"] == fp and idx.loc[0, "epoch"] == 7


def test_benchmark_site_filter_via_config_key(ads_tree, monkeypatch, tmp_path):
    ab = _patched_factory(monkeypatch)
    systems = [
        {"name": "A", "surface_dir": str(ads_tree / "slab"), "gas_dir": str(ads_tree / "CO_gas"),
         "ads_dir": str(ads_tree / "ads"), "valid_sites": ["opt_2", "opt_3"]},
        {"name": "B", "surface_dir": str(ads_tree / "slab"), "gas_dir": str(ads_tree / "CO_gas"),
         "ads_dir": str(ads_tree / "ads")},  # no held-out sites -> skipped
    ]
    out = tmp_path / "bench_key"
    fn = ab.make_adsorption_benchmark_fn(
        output_dir=str(out), systems=systems, combos=["slab-dft_gas-dft_sp"],
        sites_key="valid_sites",
    )
    fn(1, _ToyModel())
    grand = pd.read_csv(out / "adsorption_benchmark_epoch0001_all.csv")
    assert set(grand["system"]) == {"A"}
    assert sorted(grand["opt_dir"]) == ["opt_2", "opt_3"]
    assert set(grand["site_subset"]) == {"config:valid_sites"}

    out2 = tmp_path / "bench_cli"
    fn2 = ab.make_adsorption_benchmark_fn(
        output_dir=str(out2), systems=systems[1:], combos=["slab-dft_gas-dft_sp"],
        sites=["site_01"],
    )
    fn2(1, _ToyModel())
    g2 = pd.read_csv(out2 / "adsorption_benchmark_epoch0001_all.csv")
    assert list(g2["opt_dir"]) == ["opt_1"]


def test_benchmark_default_numbers_unchanged_and_hartree_option(ads_tree, monkeypatch, tmp_path):
    ab = _patched_factory(monkeypatch)
    sysdef = {"name": "S", "surface_dir": str(ads_tree / "slab"),
              "gas_dir": str(ads_tree / "CO_gas"), "ads_dir": str(ads_tree / "ads")}
    _, dft_default = ab.load_adsorption_system(
        Path(sysdef["surface_dir"]), Path(sysdef["ads_dir"]), ab._normalize_gas_refs(sysdef)
    )
    # E_ads(DFT) = (E_ads - E_slab - E_gas)[Ha] * 27.2114 with the default factor
    exp = (np.array([-11.01, -11.02, -11.03]) + 10.0 + 1.0) * 27.2114
    np.testing.assert_allclose(dft_default["E_ads_dft_eV"].to_numpy(), exp, rtol=0, atol=1e-9)
    _, dft_codata = ab.load_adsorption_system(
        Path(sysdef["surface_dir"]), Path(sysdef["ads_dir"]), ab._normalize_gas_refs(sysdef),
        hartree_to_ev=ab.HA_TO_EV_CODATA2018,
    )
    np.testing.assert_allclose(
        dft_codata["E_ads_dft_eV"].to_numpy(),
        exp / 27.2114 * ab.HA_TO_EV_CODATA2018, rtol=0, atol=1e-9,
    )


def test_train_loop_never_selects_by_adsorption_error():
    """Static check: train() only passes the benchmark result to logging; the
    checkpoint decision uses valid_loss (no return value is consumed)."""
    import importlib
    import inspect

    train_mod = importlib.import_module("mace.tools.train")

    src = inspect.getsource(train_mod.train)
    assert "= adsorption_benchmark_fn(" not in src
    assert "if valid_loss >= lowest_loss" in src
