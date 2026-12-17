"""Step 0: regenerate the 28 Sobol samples of the unsteady study, keeping time histories."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from uqkit.doe import sample_sobol
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_unsteady_study import make_parameter_space, PARAM_NAMES
if __name__ == "__main__":
    space = make_parameter_space()
    X = sample_sobol(space, n=28, seed=42)
    np.save(DATA / "sobol28_X.npy", X)
    jobs = [dict(key=f"camp_{i:02d}", params=dict(zip(PARAM_NAMES, map(float, x)))) for i, x in enumerate(X)]
    run_jobs(jobs, workers=4)
