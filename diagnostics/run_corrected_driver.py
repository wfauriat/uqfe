"""Drive the corrected COPY of the study: stages 2-3 (campaign + scalar 5-fold CV), same GP/PCE settings as the original."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("OMP_NUM_THREADS","1")
import json, numpy as np
import run_unsteady_study_corrected as S
from uqkit.dataset import StudyRunner
from uqkit.doe import sample_sobol
from uqkit.surrogates import GaussianProcessSurrogate, PCESurrogate, cross_validate_surrogate
if __name__ == "__main__":
    space = S.make_parameter_space(); X = sample_sobol(space, n=28, seed=42)
    runner = StudyRunner(S.evaluate_unsteady_campaign, checkpoint_path=S.RUNS_DIR/"campaign", max_workers=4)
    ds = None
    for end in (10, 20, 28): ds = runner.run(X[:end], space=space)
    out = {}
    for q in S.SCALAR_QOIS:
        x, y = ds.get_valid_scalars(q)
        gp = cross_validate_surrogate(lambda: GaussianProcessSurrogate(kernel="matern52", mean="constant", n_restarts=3, seed=42), x, y, n_splits=5, seed=42)
        pce = cross_validate_surrogate(lambda: PCESurrogate(degree=3, space=space, method="ridge", alpha=1e-6), x, y, n_splits=5, seed=42)
        out[q] = dict(gp_q2=gp.q2, pce_q2=pce.q2, gp_nrmse=gp.nrmse, gp_cov95=gp.coverage[0.95], y_std=float(np.std(y)))
        print(f"{q:22s} GP Q2={gp.q2:.5f}  PCE Q2={pce.q2:.5f}  NRMSE={gp.nrmse:.3%}", flush=True)
    print("is_shedding all:", bool(np.all(ds.scalars["is_shedding"] > 0.5)), " n_ok:", int(ds.ok_mask().sum()))
    json.dump(out, open(S.RUNS_DIR/"scalar_cv.json","w"), indent=1)
