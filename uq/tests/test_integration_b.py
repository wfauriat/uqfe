"""Stage-B integration: design -> Study -> reduce -> surrogate -> validation, on synthetic data."""

import numpy as np

from uqkit.design import LatinHypercube
from uqkit.exec import SerialExecutor, Study
from uqkit.reduce import FieldPCA
from uqkit.surrogate import FieldSurrogate, GaussianProcess
from uqkit.testing import SyntheticFieldModel


def test_design_study_reduce_surrogate_pipeline(tmp_path):
    model = SyntheticFieldModel(120, seed=2)
    ds = Study(model, LatinHypercube(optimize=True, n_iter=200), tmp_path / "s", seed=5).run(
        SerialExecutor(), 80)
    ok = ds.valid()
    U, X = np.asarray(ds.U)[ok], np.asarray(ds.fields["u"])[ok]
    tr, te = slice(0, 60), slice(60, 80)
    fs = FieldSurrogate(FieldPCA(), lambda: GaussianProcess(kernel="matern52", n_restarts=2),
                       rank=8)
    fs.fit(U[tr], X[tr], model.field_specs["u"])
    b = fs.error_budget(U[te], X[te])
    assert abs(b["pythagoras_gap"]) < 1e-9
    assert b["relative_total"] < 0.25
    assert b["relative_truncation"] < b["relative_total"] + 1e-12
