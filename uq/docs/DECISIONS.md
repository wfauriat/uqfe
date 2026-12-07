# Stage A decisions (contract points needing orchestrator sign-off)

Format: context / choice / alternatives. "Sign-off" marks items touching spec section 2.

**D1 Branch.** Spec §9 says branch `uq-wrapper`; the stage brief says commit to `uqfe`. Chose `uqfe` (brief wins). Alt: separate branch.

**D2 Canonical coordinates.** §2.1 allows "unit cube (or standard normal)". Chose the unit cube for *all* parameters (`from_unit`/`to_unit` are inverse-CDF/CDF); Gaussian-specific methods apply `ndtri` themselves. Unbounded marginals clip `u` to `[1e-16, 1-1e-16]` so extremes stay finite. Alt: per-parameter canonical space. Sign-off.

**D3 Discrete parameters.** `Discrete(levels, probs)` has a step CDF; `from_unit` is `ppf` (interval lookup), `to_unit` returns the interval **midpoint**, hence `from_unit(to_unit(x)) == x` exactly but `to_unit(from_unit(u)) != u` (only the cell is preserved). Categorical variables must be numerically coded. `logpdf` is the log mass. `Dataset.U` stores the design's `U`, not the midpoint, when given. Sign-off.

**D4 KL input fields.** `FieldInputSpec` (descriptor only): `field = mean + basis @ (sqrt(eigenvalues) * xi)`, `xi` = the group's parameters in declaration order, conventionally `Normal(0,1)`. Group size must equal the KL rank. The expansion/fit lives in the later `reduce` package. `ParamSpace(params, field_inputs={group: spec})` (spec §2.1 `groups()` returns that dict). Sign-off.

**D5 Roles.** `ParamSpace.select(role)` returns a sub-space (no fixed values for the other parameters). There is no nominal value in `Param`, so a Study over a role subset cannot yet fill the rest: requested contract addition `Param.nominal: float | None` (or a `fixed` dict on the study) before stage B/D use of DESIGN/CALIBRATE roles.

**D6 Dataset.meta.** Spec is ambiguous. `Dataset.meta` = dataset-level dict (schema_version, config_hash, code_version); per-row information (message, config_hash, seed, ...) lives in `Dataset.row_meta` (list of JSON-safe dicts). Sign-off.

**D7 Failure semantics.** Non-OK rows hold NaN outputs and the `status` column records why; `valid()` = `status == OK`. A result that claims OK but has missing keys or non-finite values is stored as `Status.OTHER` with a message. Wrong field *shape* raises (programming error). Per-item exceptions in `Study` become `Status.OTHER` with `"<ExcType>: <msg>"`. Worker crashes (segfault/OOM kill of a pool process) are NOT handled in v1.

**D8 split(frac).** `frac` is the **train** fraction, returns `(train, test)`; optional `stratify` labels keep the fraction per label.

**D9 Storage.** Spec "directory of .npy + manifest.json" is kept; rows are stored as immutable *segments* (atomic rename + atomic manifest replace) so appends are crash-safe and O(chunk). `load(mmap=True)` memory-maps only single-segment stores; `Study.run` compacts at the end. Sparse weights are stored as `.npz`. Alt: single growing file (not crash-safe).

**D10 FieldSpec.** Field order of args is `(name, n_nodes, weights, mesh_id, n_comp=1, coords, t, layout)` (mesh_id is required). Samples always keep the component axis: `(n_nodes, n_comp)` / `(nt, n_nodes, n_comp)`. `mesh_id` is supplied by the producer; `mesh_hash(*arrays)` is a helper. `inner()` has no time weights. SPD is checked cheaply (symmetric + positive diagonal; strictly positive for vectors), not by factorisation.

**D11 Determinism & resumability.** Models must be deterministic functions of theta (stochastic ones take a seed parameter). `Study` stores the unit-cube plan (`plan_U.npy`) and resumes by row count; the config hash covers model (space, outputs, field fingerprints, fidelity, optional `config()`), design (class + optional `config()`) and seed, and a mismatch raises `ConfigMismatchError`. Growing `n` calls `design.generate(space, n_new, rng, existing=plan)` with `rng = default_rng([seed, n_existing])`. Models without `config()` are identified by class + space + outputs only. Alt: hash of model parameters via pickling (fragile).

**D12 Protocols.** `Design` protocol lives in `uqkit.core.model` (stage B will implement it in `uqkit.design`; `generate` returns NEW points). `evaluate_batch`/`gradient` are optional and unused in stage A.

**D13 Executors.** Interface is `map(fn, items) -> list` plus an `n_workers` hint. `LocalPoolExecutor` uses `spawn`, sets thread env vars in the parent while workers start (so children see them before importing numpy) and in the worker initializer, then restores the parent env. The model is pickled with each task batch (cheap for the toy models; revisit for heavy models via a pool initializer).

**D14 (U0.1, accepted by orchestrator) Nominal values and role-subset studies.** `Param.nominal` (validated: finite density at the value, so a `Discrete` nominal must be a level); `ParamSpace.nominal_vector()`; `ParamSpace.embed(theta_sub, sub_space, fixed=None)` fills non-selected parameters from `fixed[name]`, else `nominal`, else raises naming them. `Study(..., space=, fixed=)`: the stored `Dataset` lives in the study (sub-)space; the model always receives full-dimension theta. With only `fixed`, the study space is the model space minus the fixed names. `fixed` and the sub-space enter the config hash. `nominal` is part of `Param.to_config` (hashes of spaces with nominals differ from stage A's).
