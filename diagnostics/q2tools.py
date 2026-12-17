import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from uqkit.surrogates import GaussianProcessSurrogate, cross_validate_surrogate
QOIS = ["delta_p_half_period","delta_p_mean","cd_max","cd_mean","strouhal","cl_max","cl_rms"]
def gp_q2(X, y, **kw):
    cv = cross_validate_surrogate(lambda: GaussianProcessSurrogate(kernel="matern52", mean="constant", n_restarts=3, seed=42, **kw), X, y, n_splits=5, seed=42)
    return cv.q2, cv
def table(X, S, qois=QOIS):
    return {q: gp_q2(X, np.asarray(S[q]))[0] for q in qois}
def load_campaign(prefix="camp", n=28):
    X = np.load(DATA/"sobol28_X.npy"); S = {}; runs=[]
    for i in range(n):
        r = load(f"{prefix}_{i:02d}"); runs.append(r)
    for q in runs[0]["scalars"]: S[q] = np.array([r["scalars"][q] for r in runs])
    return X, S, runs
