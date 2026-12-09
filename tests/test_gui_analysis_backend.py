"""Qt-free tests for backend_analysis.py (P2.3, §4.3 rows 4-6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from uqkit.design import MorrisTrajectories, Sobol
from uqkit.exec import SerialExecutor, Study
from uqkit.testing import FlakyModel, IshigamiModel, SyntheticFieldModel, ishigami_exact

from ufe_gui import backend_analysis as ba
from ufe_gui import backend_study as bs


def _ishigami_dataset(tmp_path, n: int, flaky_p: float = 0.0):
    base = IshigamiModel()
    model = FlakyModel(base, p=flaky_p, mode="status", seed=0) if flaky_p > 0 else base
    study = Study(model, Sobol(seed=0), tmp_path / f"ishi_{n}_{int(flaky_p * 100)}", seed=0)
    return study.run(SerialExecutor(), n=n)


def test_pce_sobol_ishigami(tmp_path):
    ds = _ishigami_dataset(tmp_path, n=512)
    res = ba.run_pce_sobol(ds, ["y"], degree=8)
    exact = ishigami_exact()
    assert res["n_used"] == 512 and res["n_dropped"] == 0
    assert np.allclose(res["S1"][:, 0], exact["S1"], atol=0.03)
    assert np.allclose(res["ST"][:, 0], exact["ST"], atol=0.03)


def test_gp_sobol_ishigami(tmp_path):
    ds = _ishigami_dataset(tmp_path, n=256)
    cfg = {
        "kind": "gp",
        "kernel": "matern52",
        "noise_variance": 0.0,
        "shared_kernel": True,
        "n_restarts": 2,
        "seed": 0,
        "cv_method": "kfold",
        "k": 5,
        "cv_seed": 0,
        "outputs": ["y"],
    }
    fit = ba.fit_scalar_surrogate(ds, cfg)
    assert fit.n_used == 256 and fit.n_dropped == 0
    assert fit.cv_metrics["y"]["q2"] > 0.90

    res = ba.run_sobol_gp(fit, N=4096, n_boot=200, seed=0)
    exact = ishigami_exact()
    assert np.allclose(res["ST"][:, 0], exact["ST"], atol=0.06)

    # Exact values inside 95% CIs for at least 5 of 6 indices (3 S1 + 3 ST)
    s1_ci = res["S1_ci"]
    st_ci = res["ST_ci"]
    if s1_ci.ndim == 3:
        s1_ci = s1_ci[:, :, 0]
        st_ci = st_ci[:, :, 0]
    in_ci = 0
    for i in range(3):
        if s1_ci[0, i] <= exact["S1"][i] <= s1_ci[1, i]:
            in_ci += 1
        if st_ci[0, i] <= exact["ST"][i] <= st_ci[1, i]:
            in_ci += 1
    assert in_ci >= 5, f"only {in_ci}/6 exact indices inside 95% CIs"


def test_field_surrogate_cv(tmp_path):
    model = SyntheticFieldModel(n_nodes=120, seed=0, n_comp=1)
    study = Study(model, Sobol(seed=0), tmp_path / "field64", seed=0)
    ds = study.run(SerialExecutor(), n=64)

    cfg = {
        "field_name": "u",
        "energy": 0.999,
        "kernel": "rbf",
        "shared_kernel": True,
        "n_restarts": 1,
        "k": 5,
        "cv_seed": 0,
        "seed": 0,
    }
    ff = ba.fit_field_surrogate(ds, cfg)
    assert ff.n_used == 64 and ff.n_dropped == 0
    assert ff.cv_metrics["cv_q2"] >= 0.95
    assert np.all(np.diff(ff.energy_curve) >= -1e-12)
    assert ff.points is not None and ff.cells is not None

    nom = np.array([0.5, 0.5, 0.14, 1.25])
    pred = ba.predict_field_at_point(ff, nom)
    assert pred["mean"].shape == (120, 1)
    assert pred["std"].shape == (120, 1)
    views = ba.field_views_from_prediction("u", pred["mean"], pred["std"], ds.field_specs["u"])
    assert len(views) == 2

    # Field Sobol on the fitted field surrogate
    fsob = ba.run_field_sobol(ff, N=256, seed=0)
    assert fsob["ST_agg"].shape == (4,)
    fviews = ba.field_sobol_views(fsob, "ST")
    assert len(fviews) == 4


def test_flaky_analysis_hsic_morris_slices_regime_and_persistence(tmp_path):
    # Flaky dataset: analysis drops failed rows and reports them
    ds_flaky = _ishigami_dataset(tmp_path, n=64, flaky_p=0.2)
    expected_ok = int(ds_flaky.valid().sum())
    expected_drop = ds_flaky.n - expected_ok
    assert expected_drop > 0

    cfg = {"kind": "gp", "kernel": "matern52", "n_restarts": 1, "k": 5, "outputs": ["y"], "seed": 0}
    fit = ba.fit_scalar_surrogate(ds_flaky, cfg)
    assert fit.n_used == expected_ok and fit.n_dropped == expected_drop
    assert fit.failures == ds_flaky.failures()

    # Slice predictions
    sl = ba.predict_point_and_slices(fit, np.zeros(3), output_index=0, n_grid=25)
    assert len(sl["slices"]) == 3 and len(sl["slices"][0]["x"]) == 25
    assert "y" in sl["point_mean"] and "y" in sl["point_std"]

    # HSIC given-data
    hres = ba.run_hsic(ds_flaky, ["y"], n_perm=50, seed=0)
    assert hres["normalised"].shape == (3, 1) and hres["n_dropped"] == expected_drop

    # Morris on surrogate
    mres = ba.run_morris(fit, None, ["y"], r=8, levels=4, seed=0, from_dataset=False)
    assert mres["mu_star"].shape == (3, 1) and mres["sigma"].shape == (3, 1)

    # Morris from dataset trajectories
    study_m = Study(IshigamiModel(), MorrisTrajectories(levels=4), tmp_path / "morris_ds", seed=0)
    ds_m = study_m.run(SerialExecutor(), n=24)
    mres_ds = ba.run_morris(None, ds_m, ["y"], from_dataset=True)
    assert mres_ds["method"] == "morris_dataset" and mres_ds["mu_star"].shape == (3, 1)

    # Regime split on campaign CSV
    csv_path = Path(__file__).resolve().parents[1] / "campaign" / "design_stability.csv"
    ds_camp = bs.import_campaign_csv(str(csv_path))
    parts = ba.split_dataset_by_regime(ds_camp, "stable")
    assert set(parts) == {"stable", "unstable"}
    assert parts["unstable"].n == 82 and parts["stable"].n == 46

    # Save & load analysis JSON (no pickles) with CV verification
    store_dir = str(tmp_path / "ishi_64_20")
    out_json = ba.save_analysis(
        str(tmp_path / "analysis.json"),
        store_path=store_dir,
        dataset_hash=str(ds_flaky.meta.get("config_hash", "")),
        scalar_fits={"gp": fit},
        sensitivity={"hsic": hres},
    )
    loaded = ba.load_and_verify_analysis(out_json)
    assert loaded["verified"] is True, loaded["mismatches"]
    assert "gp" in loaded["scalar_fits"]


def test_fit_scalar_job_in_child_process(tmp_path):
    ds = _ishigami_dataset(tmp_path, n=64)
    cfg = {"kind": "gp", "kernel": "matern52", "n_restarts": 1, "k": 5, "outputs": ["y"], "seed": 0}
    job = ba.FitScalarJob(ds, cfg).start()
    job.wait(timeout=30)
    assert job.state == "done", job.error
    assert job.result.cv_metrics["y"]["q2"] > 0.5
