# uqkit (stages A+B: core, exec, design, reduce, surrogate, validation)

Solver-independent UQ toolkit; see `docs/DECISIONS.md` and `docs/specs/UQ_WRAPPER_SPEC.md`.

    pip install -e uq[test] && python -m pytest uq/tests        # ~15 s (`-m "not slow"` to skip a few)

## Quickstart (one short example per work package)

```python
import numpy as np
from uqkit.exec import SerialExecutor, LocalPoolExecutor, Study
from uqkit.testing import IshigamiModel, SyntheticFieldModel

# U0 core + exec: resumable, crash-safe study (re-running continues where it stopped)
from uqkit.design import MonteCarlo, LatinHypercube, Sobol
model = IshigamiModel()
ds = Study(model, Sobol(seed=0), "runs/ishigami", seed=0).run(SerialExecutor(), 256)
ds.valid().sum(), ds.scalars.shape          # failures are data: ds.status, ds.row_meta

# U1 design: LHS (+maximin), Sobol/Halton, Morris, Saltelli, augmentation, metrics
from uqkit.design import describe, SaltelliMatrices
U = LatinHypercube(optimize=True).generate(model.space, 50, np.random.default_rng(0)); describe(U)

# U2 reduce: weighted POD on a non-uniform mesh, KL of an input field
from uqkit.reduce import FieldPCA
fm = SyntheticFieldModel(150)
ds = Study(fm, LatinHypercube(), "runs/field", seed=1).run(SerialExecutor(), 60)
pca = FieldPCA().fit(np.asarray(ds.fields["u"]), fm.field_specs["u"], energy=0.999)
pca.reconstruction_error(np.asarray(ds.fields["u"])).aggregate

# U3 surrogate + validation: GP / sparse PCE / field surrogate with error budget
from uqkit.surrogate import GaussianProcess, FieldSurrogate
from uqkit.validation import kfold
gp = GaussianProcess(kernel="matern52").fit(ds.U, ds.scalars[:, 0]); mu, sd = gp.predict(ds.U[:5], return_std=True)
fs = FieldSurrogate(FieldPCA(), lambda: GaussianProcess(), rank=8).fit(ds.U, ds.fields["u"], fm.field_specs["u"])
fs.error_budget(ds.U, ds.fields["u"])       # truncation / regression / total
```
