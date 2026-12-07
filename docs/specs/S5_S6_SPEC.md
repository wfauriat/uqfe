# S5–S6 spec: phase-invariant QoIs / field extraction and the `uqkit` adapter

Status: **working spec** on feature branch `feat/s5-s6` (2026-12-07).
Scope = PLAN §10 rows **S5** (QoI & phase-invariant field extraction, `FieldGrid` / mass-matrix descriptors) and **S6**
(`ufe.uq`: `uqkit.Model` adapter, warm-worker caching, contract tests, and first real `ufe` + `uqkit` study).
Prototypes `toy/`, `bench/` and the throw-away `integration/` scripts remain untouched.

## 1. Constraints carried over

* Everything from `S1_S2_SPEC.md` §1 and `S3_SPEC.md` §1:
  * Core `ufe` (`mesh`, `fem`, `physics`, `solvers`, `qoi`, `cases`, `runner`) has **no dependency on `uqkit`**.
  * `ufe.uq` is the sole integration boundary; importing `ufe` never imports `uqkit`.
  * `Status` codes and canonical-JSON config hashing match `uqkit` (contract test).
  * Failures are data: non-shedding / non-converged periodic regimes (when `require_shedding=True`) report
    `Status.NO_CONVERGENCE`, never NaN outputs with `Status.OK`.
* Evidence-based S5 output set (`docs/INTEGRATION_PROBE.md`): scalars (`St`, `period`, force statistics, `dp`,
  `cl_growth`) + fields (`vel_mean`, `vel_rms`, `p_mean`, `p_rms`, `omega_mean`, `omega_rms`, complex harmonics at
  $f_0, 2f_0, \dots$, and $K$-phase phase-locked limit cycle anchored at upward lift zero-crossing).
* Consistent FE L2 inner product (PLAN D7): `TaylorHoodOperators` exposes the consistent sparse P1 mass matrix `M1`
  alongside lumped `m1` and consistent P2 mass `M2`.

---

## 2. S5 — QoIs, phase-invariant field extraction, and field metadata

### 2.1 Mathematics

#### Refined phase-0 convention (zero fractional-period bias)
Given lift history $C_L(t)$ on the averaging window $t \ge t_{\text{avg}}$:
1. Pass 1: find upward zero-crossings $t^{(0)}_0 < \dots < t^{(0)}_M$ of $C_L(t) - \operatorname{mean}(C_L)$ by linear
   interpolation between consecutive samples with $c_k < 0 \le c_{k+1}$.
2. Pass 2 (when $M \ge 1$): compute the exact period-averaged mean $\overline{C_L}$ by trapezoidal integration over the
   complete integer cycles $[t^{(0)}_0, t^{(0)}_M]$ (with linearly interpolated endpoints), then recompute the upward
   zero-crossings $t_0 < \dots < t_M$ of $C_L(t) - \overline{C_L}$.

Removing fractional-period mean bias keeps the phase-0 anchor smooth along parameter sweeps (no sawtooth jump as
$T - t_{\text{avg}}$ crosses integer multiples of the shedding period).

#### Scalar QoIs (`ufe.qoi.unsteady_qois`)
Over $t \ge t_{\text{avg}}$ (restricting means/RMS to complete periods $[t_0, t_M]$ by trapezoidal quadrature when
$M \ge 2$, else falling back to $[t_{\text{avg}}, T]$):
* `period` = $\operatorname{mean}(\Delta t_z)$, `period_std` = $\operatorname{std}(\Delta t_z)$, `n_periods` = $M$,
  `St` = $D / (\bar{U} \cdot \text{period})$.
* For each of `cd`, `cl`, `dp`: `<k>_mean`, `<k>_rms` (fluctuation RMS around `<k>_mean`), `<k>_max`, `<k>_min`
  (parabolic peak refinement when peaks exist, else sample extrema), `<k>_amp = 0.5 * (<k>_max - <k>_min)`.
* `dp_half`: Schäfer & Turek $\Delta p(t_0 + 1/(2f))$ when available.
* `cl_growth`: ratio of lift amplitude on the last quarter vs first quarter of the averaging window (stationarity
  diagnostic; $\approx 1.0$ on a saturated limit cycle).

#### Phase-locked Fourier representation (`ufe.qoi.fit_phase_cycle`, `evaluate_phase_cycle`)
For snapshots $S(t_j)$ taken inside $[t_0, t_M]$, map each time to local phase
$\phi_j = (t_j - t_{k_j}) / (t_{k_j+1} - t_{k_j}) \in [0, 1)$ where $t_{k_j} \le t_j < t_{k_j+1}$, and fit $H$ real
Fourier harmonics by least squares:

$$S(\phi) \approx c_0 + \sum_{h=1}^{H} \bigl(a_h \cos(2\pi h\phi) + b_h \sin(2\pi h\phi)\bigr)
  = c_0 + \sum_{h=1}^{H} \operatorname{Re}\!\left(\hat{S}_h e^{2\pi i h\phi}\right), \qquad \hat{S}_h = a_h - i b_h.$$

From this single least-squares fit (`O((2H+1)^2)` normal equations, < 5 ms for all vertex fields stacked):
* `c0`: period-averaged mean field (free of fractional-period leakage).
* `harmonics`: complex array `(H, n_nodes, n_comp)` where `harmonics[h-1] = a_h - 1j * b_h` (so
  `abs(harmonics[h-1])` is the peak amplitude at $h f_0$, and `Re(harmonics), Im(harmonics)` are real phase-locked
  Fourier components).
* `cycle`: array `(K, n_nodes, n_comp)` evaluated at uniform phases $\phi_k = k/K$, $k = 0, \dots, K-1$.
* `rms`: period-averaged fluctuation RMS computed directly from snapshots in $[t_0, t_M]$ with trapezoidal time weights
  (captures both harmonic and any non-harmonic energy; matches Parseval $\sqrt{\frac{1}{2}\sum_h |\hat{S}_h|^2}$ for
  purely periodic signals).
* When `cycle_phases == 0` and `cycle_harmonics == 0`, mean and RMS are accumulated **online** ($O(n_v)$ memory, zero
  snapshot buffer).

#### Field metadata (`ufe.qoi.FieldGrid`)
Solver-side lightweight descriptor (no `uqkit` import):
```python
@dataclass(frozen=True)
class FieldGrid:
    n_nodes: int
    coords: np.ndarray          # (n_nodes, 2) reference node coordinates
    weights: Any                # sparse SPD mass matrix (M1/M2) or 1D lumped weights (m1/mL)
    mesh_id: str                # template mesh identity
    space: str                  # "p1" or "p2"
    mass: str                   # "consistent" or "lumped"
```
Built via `field_grid(ops, space="p1", mass="consistent")` using `ops.M1` / `ops.m1` (for P1 vertices) or `ops.M2` /
`ops.hrz_lumped_mass()` (for P2 velocity dofs).

### 2.2 Config and runner changes

* `SCHEMA_VERSION` bumped `ufe.run/2` → `ufe.run/3` (`READABLE_SCHEMAS = ("ufe.run/1", "ufe.run/2", "ufe.run/3")`, so
  existing `/1` and `/2` configs still load with defaults).
* `OutputConfig` additions (defaults preserve existing behaviour when `t_avg is None`):
  * `t_avg: float | None = None`: start of invariant-extraction window (`None` = legacy summary only).
  * `avg_every: int = 10`: snapshot stride (steps) during $t \ge t_{\text{avg}}$.
  * `cycle_phases: int = 16`: number of phases $K$ (`0` = online mean/RMS only, no cycle/harmonics).
  * `cycle_harmonics: int = 4`: number of harmonics $H$ (`0` = no cycle/harmonics).
  * `require_shedding: bool = False`: if `True`, fewer than 3 crossings or `cl_amp < min_cl_amp` (default `0.02`) raises
    `SolverFailure(Status.NO_CONVERGENCE, ...)`.
  * `min_cl_amp: float = 0.02`: minimum lift amplitude for `require_shedding`.
  * `save_inst_fields: bool = False`: also include instantaneous fields at $t = T$ (`vel_inst`, `p_inst`, `omega_inst`).
* `RunResult`:
  * gains `fields: dict[str, np.ndarray]` (in-memory extracted fields for both steady and unsteady runs; persisted to
    `fields.npz` when `out_dir` is given and `save_fields` or `t_avg is not None`, and loaded back by `load_result`).
* Steady runs with `save_fields=True` populate `res.fields` with `vel (nv, 2)`, `p (nv, 1)`, `omega (nv, 1)` (plus
  optional `vel_p2 (nd, 2)` kept in `steady.npz`).
* Unsteady runs with `t_avg is not None` populate `res.fields` with:
  * `vel_mean (nv, 2)`, `vel_rms (nv, 2)`, `p_mean (nv, 1)`, `p_rms (nv, 1)`, `omega_mean (nv, 1)`, `omega_rms (nv, 1)`
  * when `cycle_phases > 0` and `cycle_harmonics > 0` and $\ge 3$ crossings exist:
    `vel_cycle (K, nv, 2)`, `p_cycle (K, nv, 1)`, `omega_cycle (K, nv, 1)`,
    `vel_harm (H, nv, 2)` (complex), `p_harm (H, nv, 1)` (complex), `omega_harm (H, nv, 1)` (complex),
    `cycle_phases (K,)`.
  * when `save_inst_fields=True`: `vel_inst (nv, 2)`, `p_inst (nv, 1)`, `omega_inst (nv, 1)`.
* Operator caching in `ufe.cases.cylinder_channel`: cache `(mesh, V, Q, ops, probes)` by
  `(canonical_json(MeshConfig), quad_degree)` via `@lru_cache(maxsize=8)` (read-only objects; avoids ~2.3 s/run setup
  overhead in warm workers).

### 2.3 S5 verification & tests

1. Analytic synthetic periodic signals (known mean, RMS, harmonics, non-integer period count in window):
   * 2-pass zero-crossing refinement recovers exact period, phase-0 anchor, mean, RMS, and complex harmonics to
     $O(\Delta t^2)$, free of fractional-period drift.
   * `evaluate_phase_cycle` reconstructs arbitrary phases accurately; Parseval identity matches sample RMS.
   * Online accumulation (`cycle_phases=0`) matches buffered mean/RMS.
2. Consistent P1 mass matrix `M1`: symmetric SPD, row sums equal `m1`, integral of constant 1 equals domain area.
3. Runner tests:
   * `t_avg` enabled writes and reloads `fields.npz`, populates `res.fields` and extended `res.summary`.
   * `require_shedding=True` on a subcritical or too-short run returns `Status.NO_CONVERGENCE` (never NaN with `OK`).
   * `ufe.run/1` and `ufe.run/2` configs still deserialize cleanly into `ufe.run/3`.
4. Smoothness test (slow): Re sweep across the periodic regime verifies `St`, `cd_mean`, `cl_rms`, `vel_mean`,
   `vel_cycle` vary smoothly without phase jumps or fractional-period ripples.

---

## 3. S6 — `ufe.uq` adapter (`uqkit.Model`) and first real `ufe` study

### 3.1 Interface (`src/ufe/uq.py`)

`CylinderModel` implements `uqkit.core.Model`:
* **Parameters:** any `uqkit.ParamSpace` whose parameter names are a subset of `("Ubar", "nu", "tilt")` (extensible in
  S4 to geometry parameters). Defaults provided for `"steady"` (`Ubar ∈ [0.10, 0.30]`, `nu ∈ [0.75e-3, 1.5e-3]`,
  `tilt ∈ [-0.3, 0.3]`, Re ≈ 7–40) and `"unsteady"` (`Ubar ∈ [0.75, 1.25]`, `nu ∈ [0.9e-3, 1.1e-3]`,
  `tilt ∈ [-0.3, 0.3]`, Re ≈ 68–139).
* **Modes:**
  * `mode="steady"`: coupled Newton solver (`solver="steady"`), default scalars `["cd", "cl", "dp", "La"]` (plus
    `"lambda1_re"`, `"lambda1_im"`, `"St_lin"`, `"stable"` when `stability > 0`), default fields
    `("vel", "p", "omega")`.
    Supports `gradient(theta)` via exact S3 forward sensitivities (`qoi_sensitivities`), returning
    `dict[str, np.ndarray]` mapping each scalar in `("cd", "cl", "dp", "La")` to its gradient vector wrt `space.names`.
  * `mode="unsteady"`: IPCS + S5 extraction (`t_avg`, `avg_every`, `cycle_phases`, `cycle_harmonics`,
    `require_shedding=True`), default scalars `["St", "period", "cd_mean", "cd_rms", "cd_amp", "cl_mean", "cl_rms",
    "cl_amp", "dp_mean", "cl_growth"]`, default fields
    `("vel_mean", "vel_rms", "p_mean", "omega_mean", "omega_rms", "vel_cycle", "omega_cycle")`
    (optional fields also supported: `"p_rms"`, `"p_cycle"`, `"vel_harm1"`, `"vel_harm1_amp"`, `"vel_harm2_amp"`,
    `"omega_harm1_amp"`, `"vel_inst"`, `"p_inst"`, `"omega_inst"` — where complex harmonics are exposed as real
    `(nv, 2*n_comp)` `[Re, Im]` or magnitude `(nv, n_comp)` for `FieldSpec` compatibility).
* **Fidelity:** `level="level0"` (`fidelity=0`), `"level1"` (`fidelity=1`), `"level2"` (`fidelity=2`).
* **Mass matrix:** `mass="consistent"` (default, uses `ops.M1`) or `"lumped"` (uses `ops.m1`).
* **Picklability & warm workers:** `CylinderModel` stores only plain config/specs; module-level operator cache in
  `ufe.cases.cylinder_channel` warms up once per spawned worker process.
* **Failure semantics:** maps `ufe.Status` → `uqkit.Status` 1-to-1; validates finiteness and shapes of all declared
  outputs; never returns NaN with `Status.OK`.
* **`config()`:** returns a canonical JSON-safe dict for `uqkit.exec.Study` resumability & config-mismatch detection.

### 3.2 S6 verification & deliverables

1. Unit & contract tests (`tests/test_uq_adapter.py`, skipped cleanly if `uqkit` unavailable):
   * `isinstance(model, uqkit.core.Model)` for both steady and unsteady modes.
   * Picklability (`pickle.loads(pickle.dumps(model))`) and execution through `LocalPoolExecutor(workers=2)` (spawn).
   * Resumable `uqkit.exec.Study` round-trip (run N=4, resume to N=6, reload `Dataset` with sparse `M1` weights, fit
     `FieldPCA` + `FieldSurrogate` + `GaussianProcess`).
   * Exact S3 `model.gradient(theta)` matches central finite differences of `model.evaluate(theta)`.
   * Failure propagation: CFL blow-up (`dt` too large) → `Status.CFL_BLOWUP` row in `Dataset`; non-shedding unsteady
     corner → `Status.NO_CONVERGENCE` row.
   * Warm-worker speedup verified (second steady evaluation significantly faster than cold setup).
2. First real `ufe` + `uqkit` study (`benchmarks/s6_steady_study.py` + summary in `docs/verification/S6_STUDY.md`):
   * Steady Newton campaign (`level0`, 64 Sobol samples, `Re ≤ 45`, `LocalPoolExecutor`), consistent `M1` weighted POD +
     GP surrogates, Sobol sensitivity + active subspace, and calibration against a held-out **`level1`** synthetic truth
     (first non-inverse-crime calibration test!).

---

## 4. Outcome (2026-12-07, branch `feat/s5-s6`)

* **S5 done**:
  * Consistent P1 mass matrix `M1` added to `TaylorHoodOperators` (symmetrised, row sums = `m1` to round-off).
  * `ufe.qoi`: `FieldGrid` / `field_grid`, 2-pass refined `lift_crossings`, `unsteady_qois` (complete-period trapezoidal
    means/RMS, parabolic peaks, `cl_growth`), `PhaseCycleFit` / `fit_phase_cycle` / `evaluate_phase_cycle`, and
    `OnlineFieldStats`.
  * `ufe.config`: schema bumped `ufe.run/2` → `ufe.run/3` (`/1` and `/2` still load cleanly); S5 options added to
    `OutputConfig`.
  * `ufe.runner`: populates `RunResult.fields`, persists/reloads `fields.npz`, enforces `require_shedding` as
    `Status.NO_CONVERGENCE`.
  * `ufe.cases.cylinder_channel`: per-process `@lru_cache` of `(mesh, V, Q, ops, probes)` cuts warm-worker steady
    evaluation cost to **1.56 s/sample** on level 0 (64 samples in **21.5 s** on 6 workers).
* **S6 done**:
  * `ufe.uq.CylinderModel`: picklable `uqkit.core.Model` supporting `steady` and `unsteady` modes, `level0/1/2`
    fidelities, consistent `M1` or lumped `m1` (and `vel_p2` with `M2`), 1-to-1 `Status` mapping, and exact S3 analytic
    `gradient(theta)` for both scalars and fields directly consumed by `uqkit.calibrate.ForwardMap`. Core `ufe` remains
    completely independent of `uqkit` (verified by subprocess import test).
  * First real `ufe` + `uqkit` steady study (`benchmarks/s6_steady_study.py`, report `docs/verification/S6_STUDY.md`):
    * 64/64 OK in 21.5 s (6 warm workers, consistent `M1`).
    * 5-fold CV $Q^2$: `cd` 0.99985, `cl` 0.99988, `dp` 0.999999, **`La` 0.999987 with 90% coverage 1.000** (S3's exact
      P2 `recirculation_point` eliminated the P1 interpolation mesh noise seen in `docs/INTEGRATION_PROBE.md`);
      fields (rank 6): `vel` 0.999986, `p` 0.999988, `omega` 0.999964.
    * Sensitivity: GP-Sobol and PCE-Sobol agree to ~1e-3; $C_D$ active-subspace direction from GP agrees with exact S3
      `model.gradient` to **0.724°**.
    * Non-inverse-crime calibration against a **`level1`** truth: SMC (level-0 GP + variance inflation, 1.4 s) and
      Laplace (direct level-0 FE + exact S3 analytic Jacobians, 45.7 s) agree to 4–5 digits and recover truth within
      `z_err = [1.7, 0.7, 0.02]` (reflecting the 0.4% level-0 vs level-1 `dp` discretisation gap).
  * **Observation for Track U (potential O4):** `uqkit.calibrate.optim.laplace` calls `target.logpdf_z(Z)` on all
    `n_samples` (default 2,000) Laplace draws at the end, which makes `laplace` expensive on direct FE models unless
    `n_samples` is kept small (the MAP and Gauss–Newton covariance are already exact in `diagnostics`).
* **Tests:** 66 fast `ufe` tests (including 7 new S5 tests in `tests/test_qoi_s5.py` and 6 new S6 tests in
  `tests/test_uq_adapter.py`) passing; `ruff` clean across `src/`, `tests/`, `benchmarks/s6_steady_study.py`.
  Note: slow S5 unsteady Re-sweep test (`pytest tests/test_qoi_s5.py -m slow`) is implemented and ready to run on demand.

