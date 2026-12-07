# S3 spec: steady Newton solver, parametric sensitivities, linear stability

Status: **accepted** (2026-12-07): go for S3a + S3b + S3c; decisions of §10 accepted as recommended (schema bump
`ufe.run/2`, Newton default, `OK` + `stable = False` above Re_c).
Scope = PLAN §10 row S3: Newton on the steady Taylor–Hood system (**S3a**), forward parametric sensitivities from the
same Jacobian (**S3b**, "derivatives" in the S3 row), and the optional linear-stability eigenproblem around the steady
state (**S3c**). The three parts are sequential and can be approved separately (§10).

## 1. Constraints carried over

* Everything from `S1_S2_SPEC.md` §1: own the FE/physics, numpy/scipy/numba external, no dependency on `uqkit`;
  `Status` codes and canonical-JSON run identity mirrored (contract test unchanged); fields = dof vectors on the mesh.
* Failures are data: a Newton failure, a singular Jacobian or a failed eigen-solve ⇒ `Status.NO_CONVERGENCE` with a
  message and diagnostics, never NaN outputs with `OK`.
* `SteadyNS` (Picard–Oseen) stays and keeps its results: it is the verification reference and a fallback stage.
* Not built here: adjoint gradients (hook only, §8), geometry/shape derivatives (need S4 morphing), arclength or
  Hopf-point continuation, weakly nonlinear (Landau) analysis, Floquet analysis of the limit cycle, iterative solvers.

## 2. Pre-spec probe *(measured)*

`benchmarks/s3_probe.py` builds Newton and the eigen-solve from the existing `ufe` operators without touching `src/ufe`
(single process, BLAS/OpenMP threads pinned to 1, workstation).

| Check | Level 0 (13.7k unknowns) | Level 1 (22.2k) | Level 2 (41.2k) |
|---|---|---|---|
| Jacobian vs central FD of the residual (random state) | 1e-14 (ε = 1e-3) | 1e-14 | 1e-14 |
| Newton, DFG 2D-1 from the boundary lift (u = 0 inside): iterations to ‖R‖ < 1e-10 | 5 | 5 | 5 |
| residual history (level 0) | 2.6e-2, 2.7e-3, 4.3e-4, 2.5e-5, 9.7e-8, 1.1e-12 | | |
| observed order on the last two steps | 1.98, 2.05 | 1.99, 2.05 | 2.04, 2.05 |
| solve wall time: Newton vs Picard (22 its) | 0.8 s vs 3.5 s | 1.7 s vs 6.5 s | 3.9 s vs 15.3 s |
| setup (mesh + spaces + operators), same process | 2.3 s | 4.2 s | 9.8 s |
| max \|U_Newton − U_Picard\| | 1.3e-10 | 1.3e-10 | 1.3e-10 |
| Newton steps per continuation step in Re (ΔRe = 2.5–10) | 3–4 | 3–4 | 3–4 |
| shift-invert eigen-solve (σ = 4i, 6 eigenvalues) | 2.5–3.3 s | 4.4–5.1 s | 12–15 s |
| leading eigenvalue at Re = 47.5 / 50 (Ubar = 0.2, D = 0.1) | −0.0216 / +0.0232 (± 3.35i) | −0.0229 / +0.0218 | −0.0257 / +0.0189 |
| **Re_c** (linear interpolation on [47.5, 50]) | **48.71** | **48.78** | **48.94** |
| St at onset, ω D / (2π Ubar) | 0.267 | 0.267 | 0.268 |

Level-0 leading eigenvalue over Re (same branch, continuation): Re 40: −0.178; 45: −0.070; 55: +0.104; 60: +0.176;
70: +0.296; 80: +0.394 (imaginary part 3.31 → 3.42).

Findings that shape the spec:
1. The Jacobian block assembles exactly with the existing `form(Qa, Qb, wq, coeff)` (no new FE machinery).
2. At DFG 2D-1 Newton converges from a trivial start; globalisation is needed only for higher Re or far starts (§3.3).
   Newton is ≈ 4× faster than Picard on the solve, which leaves **setup as the dominant cost of a steady run** (a8).
3. The steady branch continues past Re_c (it is computed, but it is unstable): the spec needs a policy for it (§5.3).
4. Re_c is mesh-converged to 0.5 % already on level 0 and is **≈ 48.9 for this geometry** (Re = Ubar D/ν, confined,
   cylinder 0.005 below the channel axis). That is not the unconfined 46–47 quoted in PLAN §5 and the theory document.
   The literature value for this geometry is still to be checked at the source.
5. Eigen-solve times scatter by 10× when two unpinned processes share the machine (19–270 s measured). Thread pinning is
   part of the spec.

## 3. Mathematics

### 3.1 Residual and Jacobian

Unknowns `x = (u_x, u_y, p)` (length `2 n_d + n_v`); parameters `θ` (here ν, Ubar, tilt). Discrete steady residual,
with `N(u)` the convective vector (`TaylorHoodOperators.convect`) and `f` the load:

    R(x; θ) = [ ν K u_c + N_c(u) − D_cᵀ p − f_c ]_{c = x, y} ;  −(D_x u_x + D_y u_y)

Dirichlet dofs `B` carry `x_B = g(θ)`; the equations are `R_F(x) = 0` on the free set `F` (velocity dofs off `B`,
all pressure dofs unless pinned). Jacobian:

    J(x) = [[ νK + C(u) + C'_xx(u),  C'_xy(u),              −D_xᵀ ],
            [ C'_yx(u),              νK + C(u) + C'_yy(u),  −D_yᵀ ],
            [ −D_x,                  −D_y,                   0    ]]

    C(w)_ij = ∫ (w · ∇φ_j) φ_i ,   C'_cd(w)_ij = ∫ φ_j (∂_d w_c) φ_i     (the matrix of (δu · ∇) w)

`C'_cd = form(val, val, wq, ∂_d w_c at the quadrature points)`; Picard is the same system without `C'`.

### 3.2 Newton iteration

`J_FF(x_k) δ = −R_F(x_k)`, `x_{k+1,F} = x_{k,F} + α_k δ`, `x_B = g` throughout (homogeneous increments on `B`).
Stopping rule: `‖R_F(x_k)‖_2 ≤ rtol ‖R_F(x_0)‖_2 + atol` (defaults rtol = 1e-10, atol = 1e-13), reported with the last
relative increment `max|δu| / max|u|`. Observed order per step `q_k = log(r_{k+1}/r_k) / log(r_k/r_{k−1})` is
recorded with the residual history.

### 3.3 Globalisation (in this order; each stage reported in the result)

1. **Start**: user-supplied `x0` (continuation, or warm start from a neighbouring UQ sample), otherwise the Stokes
   solution (one linear solve). The probe started from the bare boundary lift and still converged.
2. **Damping**: backtracking on `φ(α) = ‖R_F(x + αδ)‖_2`. Accept when `φ(α) ≤ (1 − 1e-4 α) φ(0)`. Otherwise halve
   `α`, down to `α_min = 1/64`.
3. **Picard warm-up** (`picard_warmup` steps, default 0) if stage 2 stalls: Picard is globally convergent at moderate Re.
4. **Natural-parameter continuation in Re** (the viscosity ν, all else fixed). Start from Re_0 = min(Re, 20) and take
   geometric steps toward the target, each step warm-started by the previous one. A failed step is halved (≤ 8 halvings).
   Then `NO_CONVERGENCE`.

Divergence detection: non-finite residual, residual growth > 1e6 × initial, or `maxit` (default 25) ⇒ the next stage,
and `NO_CONVERGENCE` after the last one. A singular factorisation (SuperLU `RuntimeError`) counts as a stage failure.

### 3.4 Forward sensitivities (S3b)

At the converged `x(θ)`, differentiate `R_F(x(θ); θ) = 0` with `x_B = g(θ)`:

    J_FF ẋ_F = −( ∂R_F/∂θ + J_FB ġ_B ),   ẋ_B = ġ_B = ∂g/∂θ

* ν: `∂R/∂ν = [K u_x; K u_y; 0]`; Ubar and tilt enter only through `g`. The inflow is linear in Ubar, so
  `∂g/∂Ubar = g/Ubar`. `∂g/∂tilt` is analytic in the case family. Generic Dirichlet callables fall back to central FD
  on `g` (no solve involved).
* One extra factorisation of `J` at the converged state, then **one back-solve per parameter**. Cost is independent of
  the number of QoIs and fields.
* QoI derivatives:
  * forces: `F = −Σ_{i∈cyl} R_i^{mom}(x)` (unchanged definition), so
    `Ḟ = −Σ_{i∈cyl} (J_{i,:} ẋ + ∂R_i/∂θ)`, using the full Jacobian rows of the cylinder dofs;
    `C = 2F/(Ubar² D)` gives `Ċ = 2Ḟ/(Ubar² D) − 2C/Ubar · [θ = Ubar]`;
  * Δp: the probe matrix applied to `ṗ`;
  * recirculation length: `L̇_a = −u̇_x(x_r) / ∂_x u_x(x_r)` at the P2 root. `recirculation_length` refines that root
    with a few secant steps on the P2 function instead of linear interpolation between samples.
* Fields: `ẋ` is itself a dof-vector field (`du/dθ`, `dp/dθ`) and is stored when requested.
* Re as a UQ parameter: the derivatives are with respect to the config parameters (ν, Ubar, tilt). The chain rule to
  Re, or to uqkit's unit-cube coordinates, belongs to the S6 adapter (uqkit `Model.gradient` is an optional extra, so
  the contract does not change).

### 3.5 Linear stability (S3c)

Perturbations `x(t) = x_s + ε v e^{λt}` around the steady state `x_s` satisfy the generalised eigenproblem

    −J_FF(x_s) v = λ M_FF v ,   M = blockdiag(M2, M2, 0)

The singular `M` (pressure, constraint) produces infinite eigenvalues, which shift-invert maps to μ = 0 (harmless).
Solve with ARPACK on `(−J − σM)⁻¹ M` (complex SuperLU factorisation), `λ = σ + 1/μ`. Real `J` ⇒ conjugate pairs; one
member of each pair is reported.

* **Shifts**: `σ ∈ {0, i ω_g, 2i ω_g}`, with `ω_g = 2π · 0.27 · Ubar / D` (onset Strouhal from the probe). Take the
  union, deduplicate, and report the `n_eig` eigenvalues with the largest real part. σ = 0 guards against a real
  (steady, symmetry-breaking) instability; for this off-centre geometry none is expected.
* **Checks**: relative residual `‖J v + λ M v‖ / (|λ| ‖M v‖ + ‖J v‖) ≤ 1e-8` per reported pair; a failed ARPACK run
  or residual check ⇒ `NO_CONVERGENCE` (stability outputs only; the steady solution itself stays `OK`, see §5.3).
* **Critical Reynolds number**: `critical_reynolds(cfg, bracket=(40, 60))`. Continue the steady branch in ν. Run a
  secant/bisection on `Re ↦ Re λ_1(Re)` until `|ΔRe| < 0.01`. Return `Re_c`, `ω_c`, `St_c = ω_c D/(2π Ubar)`
  and the critical mode `v_c`.
* **Scale invariance** (exact, used as a test): at a fixed Re, `λ(Ubar, ν) = (Ubar/Ubar') λ(Ubar', ν')`.
* What it buys for UQ: λ_1(θ) is a smooth stability margin and Re_c(θ) a smooth QoI. Their sign classifies a sample as
  steady or unsteady for about 5 s of compute, against about 60 s for an IPCS run. This is the "transition as its own
  experiment" of PLAN §5.2, done without marching.

## 4. Package changes

| Module | Change |
|---|---|
| `ufe.physics.ns` | `TaylorHoodOperators.convection_matrix(W)` (moved from `SteadyNS`, which delegates) and `convection_jacobian(W)` → sparse `2n_d × 2n_d` block `[[C + C'_xx, C'_xy], [C'_yx, C + C'_yy]]` |
| `ufe.linalg` | `Factorized` accepts complex matrices; `solve(b, trans="N"\|"T")` (transpose solve = adjoint hook, §8) |
| `ufe.solvers.steady` | `SteadyNS.residual(x)`, `.jacobian(x)`, `.solve(method="newton"\|"picard", x0=None, ...)`; Newton with §3.3 globalisation; `SteadyResult` gains `x`, `method`, `residuals`, `orders`, `stages`, `factor` (the factorised `J` at the converged state, for S3b/S3c; not serialised) |
| `ufe.solvers.continuation` | `continue_in(nu_path or Re_path, solver, x0)` → list of states (used by §3.3 stage 4 and by `critical_reynolds`) |
| `ufe.solvers.sensitivity` | `state_sensitivities(solver, result, params)` → `{θ: ẋ}`; `qoi_sensitivities(setup, result, ẋ)` → `{f"d{q}_d{θ}": float}` |
| `ufe.solvers.stability` | `leading_eigenpairs(J, M, free, shifts, n_eig)`; `critical_reynolds(cfg, bracket, tol)` |
| `ufe.cases.cylinder_channel` | `∂g/∂θ` for ν, Ubar, tilt; `solve_steady` passes method/options; `recirculation_length` root refinement; shift guess `ω_g` |
| `ufe.runner`, `ufe.__main__` | steady outputs of §5.2; CLI `python -m ufe critical-re --level level1 [--bracket 40 60]` |
| `ufe.verification` | Kovasznay with Newton (new ladder row) |

## 5. Configuration, outputs, failure policy

### 5.1 Config (schema bump `ufe.run/1 → ufe.run/2`)

| Field | Default | Meaning |
|---|---|---|
| `numerics.steady_method` | `"newton"` | `"newton"` \| `"picard"` (when `solver == "steady"`) |
| `numerics.picard_warmup` | `0` | Picard steps before Newton (stage 3) |
| `numerics.continuation` | `True` | allow stage 4 |
| `outputs.sensitivities` | `[]` | parameters from `{"nu", "Ubar", "tilt"}` |
| `outputs.stability` | `0` | number of eigenvalues to report (0 = off) |
| `outputs.save_fields` | `False` | store `du/dθ`, `dp/dθ` and the leading modes in `steady.npz` |

`numerics.tol`/`maxit` keep their meaning per method. New fields change the canonical JSON of **every** config, so every
hash changes once. The schema version is bumped, and `from_dict` reads `ufe.run/1` configs by filling the new
defaults. Nothing downstream is keyed on `ufe` hashes yet (`integration/` runs on `toy/`), so this is the cheapest moment.
The alternative is to encode the method in the `solver` string (`"newton"`) and keep sensitivities/stability out of the
config, which avoids the hash change but makes requested outputs invisible to the run identity. Not recommended.

### 5.2 Steady run outputs

`summary`: existing `cd, cl, dp, La` plus `method`, `iterations`, `residual`, `stages` (e.g. `"newton"`,
`"newton+continuation"`), `d{q}_d{θ}` for each requested θ and q ∈ {cd, cl, dp, La}, and, when stability > 0,
`lambda1_re`, `lambda1_im`, `St_lin`, `stable`. `steady.npz`: `U`, `p`, and with `save_fields` the arrays `dU_d{θ}`,
`dp_d{θ}`, `eigvals`, `modes_re`, `modes_im` (velocity part, `(n_eig, n_d, 2)`).

### 5.3 Steady solutions above Re_c

A converged steady solution is a correct answer to the steady problem even where it is unstable, so: `Status.OK`, and
`stable = False` when stability was requested. Masking or re-routing to IPCS is a UQ-side decision (the S6 adapter
can map `stable = False` to a regime label). No new `Status` code; the enum is frozen.

## 6. Definition of done

### S3a — Newton

| # | Criterion |
|---|---|
| a1 | Jacobian = central FD of the residual to ≤ 1e-8 relative on a random state (level 0) |
| a2 | DFG 2D-1 from the Stokes start: ≤ 7 iterations on levels 0–2, observed order ≥ 1.8 on the last step above the round-off floor |
| a3 | Newton = Picard solution to ≤ 1e-8 relative; the slow DFG 2D-1 tests pass unchanged with Newton as the default |
| a4 | Kovasznay (Re 40) with Newton: same orders as S2 (3 / 2 / 2), ≤ 6 iterations |
| a5 | Robustness, level 0: Re ∈ {1, 5, 10, 20, 30, 40, 45} OK from the Stokes start; Re = 100 and 150 (unstable branch) OK via stage 4; tilt ∈ [−0.3, 0.3] at Re 40 OK |
| a6 | Forced failure (e.g. Re = 1e4, continuation off, `maxit = 5`) ⇒ `NO_CONVERGENCE`, message names the stage, no NaN in `summary` |
| a7 | Cost recorded, not asserted: level-0 2D-1 Newton solve ≤ ½ of Picard's (probe: 0.8 s vs 3.5 s); assembly vs factorisation split reported. A numba / fixed-pattern Jacobian assembly is added only if assembly > 30 % of Newton time |
| a8 | Per-sample overhead of a steady run (config → mesh → operators → solve → outputs) measured on level 0 in a fresh worker process and with the in-process mesh cache (probe: setup 2.3 s vs Newton 0.8 s). Documented for the S6 adapter: for samples that share the mesh (ν, Ubar, tilt), setup is reused per worker; for geometry samples (S4) the template mesh is reused and only the map changes |

### S3b — sensitivities

| # | Criterion |
|---|---|
| b1 | `d{cd, cl, dp}_d{nu, Ubar, tilt}` match central FD of full Newton solves (rtol 1e-12, relative step 1e-4) to ≤ 1e-5 relative; `dLa_d*` to ≤ 1e-4 |
| b2 | Field sensitivities: ‖du/dθ − FD‖ / ‖FD‖ ≤ 1e-5 (L2 with the P2 mass matrix) |
| b3 | Cost: one extra factorisation + one back-solve per parameter (asserted by counting solver calls, not by timing) |
| b4 | Dimensional-analysis identity (exact for fixed geometry, because C_D, C_L, L_a/D and Δp/Ubar² depend on Re only): `ν dq_dnu + Ubar dq_dUbar = 0` for q ∈ {cd, cl, La} and `= 2 Δp` for Δp, to ≤ 1e-8 relative. This compares the viscous route (∂R/∂ν) with the boundary-data + normalisation route (∂g/∂Ubar, −2C/Ubar), with no FD involved |

### S3c — linear stability

| # | Criterion |
|---|---|
| c1 | Eigenpair residuals ≤ 1e-8 (§3.5); results independent of the shift set to 1e-8 when the leading eigenvalue is found by more than one shift |
| c2 | Scale invariance: λ at (Ubar = 1, ν = 0.1/Re) equals 5 λ at (Ubar = 0.2, ν = 0.02/Re) to ≤ 1e-7 relative (Re = 45) |
| c3 | Sign: stable at Re 40 and 45, unstable at Re 55 and 60 (level 0); leading pair imaginary part 3.3–3.4 at Ubar = 0.2 |
| c4 | `critical_reynolds` on levels 0, 1, 2: Re_c ∈ [48.0, 49.5]; levels 1 and 2 agree to ≤ 0.5 %; St_c ∈ [0.26, 0.275] (probe: 48.71 / 48.78 / 48.94, St 0.267–0.268) |
| c5 | **Independent cross-check with IPCS** (slow test): level 0, Re = 55, Ubar = 1 (λ ≈ 0.52 ± 16.9i from the probe by scaling). Start from the steady state + 1e-4 × Re(mode), no ramp, dt = 5e-4. Fit the lift envelope over the linear stage (amplitude < 1 % of saturation): growth rate within 5 % of Re λ_1, angular frequency within 1 % of Im λ_1. IPCS imposes p = 0 at the outflow, which the steady solver does not (theory doc §4.6), so a growth-rate miss points there first, and the test turns into a measurement of that effect |
| c6 | Cost with threads pinned: eigen-solve ≤ 10 s on level 0, ≤ 30 s on level 1; `critical_reynolds` on level 0 ≤ 1 min |
| c7 | Literature: Re_c for the confined, parabolic-inflow DFG geometry checked at the source (state whether Re uses Ubar or U_max: a factor 1.5) and recorded in `dfg_reference.py`. Tests use c4/c5, not the literature value |

### All parts

Fast suite stays < 1 min (new fast tests: a1, a2 level 0, a4, a6, b1–b3 level 0, c1–c3); new slow tests: a2 levels 1–2,
a5 unstable branch, c4, c5. Ruff clean. Every test and benchmark that runs eigen-solves sets
`OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1` (conftest / benchmark preamble).

## 7. Interfaces (sketch)

```python
S = ufe.cases.cylinder_channel.setup(PRESETS["dfg-2d1"])           # numerics.steady_method = "newton"
r = S.solver.solve(method="newton")                                   # r.residuals, r.orders, r.stages, r.factor
dx = ufe.solvers.sensitivity.state_sensitivities(S.solver, r, ["nu", "Ubar"])
dq = ufe.solvers.sensitivity.qoi_sensitivities(S, r, dx)             # {"dcd_dnu": ..., "dLa_dUbar": ...}
eig = ufe.solvers.stability.leading_eigenpairs(S.solver.jacobian(r.x), S.ops, S.solver.free, shifts, n_eig=6)
crit = ufe.solvers.stability.critical_reynolds(PRESETS["dfg-2d1"].replace(mesh={"level": "level1"}), (40, 60))

res = ufe.runner.run(PRESETS["dfg-2d1"].replace(physics={"nu": 5e-4},
                     outputs={"sensitivities": ["nu", "tilt"], "stability": 4}))
res.summary["dcd_dnu"], res.summary["stable"]
```

## 8. Deliberate choices / hooks for later

* **Forward, not adjoint**, sensitivities: each parameter costs one back-solve (milliseconds) with the factorisation
  already paid, so forward wins until there are hundreds of parameters (KL-expanded inflow fields with only a few QoIs).
  The adjoint needs only `J_FFᵀ` solves, which the transpose-solve hook of `ufe.linalg` provides.
* **Direct solver**: the Jacobian is non-symmetric and indefinite. SuperLU on 2D meshes is fast (probe: < 1 s at level 2
  per factorisation), and block preconditioners stay in the "3D / > 3·10⁵ dofs" row of PLAN §4.
* **Natural-parameter continuation** is enough: the probe saw no fold on the steady branch up to Re 80. Pseudo-arclength
  is added only if a fold appears (e.g. with geometry parameters after S4).
* **Steady force on the unstable branch** above Re_c is a well-defined base-flow quantity, not the time-averaged force of
  the shedding flow. The two must not be mixed in a surrogate (regime label, §5.3).
* **Geometry sensitivities** need the derivative of the operators with respect to mesh motion. They come after S4
  (template + harmonic extension); until then, FD over morphed meshes.
* The theory document §4.6 "Newton's method" paragraph becomes a subsection (per its §"How to update": `C'`, quadratic
  convergence, continuation, solvers for the non-symmetric Jacobian, sensitivities), plus the stability eigenproblem.
  The Re_c ≈ 47 statements in §1 and the bifurcation section get a note giving the measured confined value.

## 9. Work plan

| Step | Content | Size (LOC, incl. tests) |
|---|---|---|
| 1 | `convection_jacobian`, `residual`/`jacobian`, Newton + damping, fallback stages, `SteadyResult` fields; a1–a4, a6 | ~300 |
| 2 | config schema v2, runner outputs, presets (Newton default for `dfg-2d1`), Kovasznay row, a5, a7–a8 | ~150 |
| 3 | sensitivities (state, QoIs, La root refinement); b1–b4 | ~200 |
| 4 | stability: eigenpairs, continuation, `critical_reynolds`, CLI; c1–c4, c6 | ~250 |
| 5 | IPCS growth-rate cross-check (c5), literature check (c7), `DFG_RESULTS.md` / `S2_VERIFICATION.md` regenerated | ~100 |
| 6 | Theory-document update (§8) by a subagent with the orchestrator's review (as for S1–S2); README quickstart; PLAN addendum A.11 | — |

Total ≈ 1,000 LOC. The steps are sequential (shared files), so one session works through them. Step 6 is the only part worth
delegating. Compute: the fast suite grows by ~15 s; slow additions ~6 min (c5 ~1–2 min, c4 on level 2 ~3 min).

## 10. Decisions (requested; all accepted as recommended on 2026-12-07)

1. **Go and scope**: S3a + S3b (the PLAN S3 row) with or without S3c. Recommendation: all three in one go. S3c costs
   ~350 LOC, the probe shows it works with stock scipy, and it gives the cheap regime classifier the UQ track needs
   near Re_c.
2. **Config schema bump** (§5.1: every run hash changes once). Recommendation: accept now, before anything is keyed on
   `ufe` hashes.
3. **Newton as the default** for `solver = "steady"` (Picard kept as `steady_method = "picard"`). Recommendation: yes.
4. **Policy above Re_c** (§5.3): `OK` + `stable = False` (recommended) vs. treating unstable steady states as failures.

## 11. Outcome (2026-12-07)

**S3a, S3b, S3c: done.** Results: `docs/verification/S3_RESULTS.md` (`benchmarks/s3_study.py`); tests `tests/test_newton.py`,
`test_sensitivity.py`, `test_stability.py` (fast) and `tests/test_s3_slow.py` (slow).

| # | Result |
|---|---|
| a1 | Jacobian = central FD of the residual to 1e-13 |
| a2 | DFG 2D-1 from the Stokes start: 4 Newton iterations on levels 0, 1, 2; observed orders 1.85–1.92, 2.02–2.05, 2.05 |
| a3 | Newton = Picard: velocity 3e-10, C_D / Δp / L_a ≤ 4e-11 relative; **C_L 7e-8** (re-scoped to 1e-7: C_L ≈ 0.01 is a small difference of forces, and the default Newton stop leaves ‖R‖ ≈ 1e-12 where Picard runs to 3e-14). The slow DFG 2D-1 tests pass unchanged with Newton as the default |
| a4 | Kovasznay with Newton: 5 / 4 / 4 iterations (Picard 23 / 27 / 27), same orders |
| a5 | Re 1–45 from the Stokes start, plain Newton (≤ 5 iterations); Re 100: plain Newton, 9 iterations (residual 1.7e-3 → 1.6e-4 over 5 slow line-searched steps, then quadratic to 8e-16), Re 150: Newton fails from the Stokes start and continuation in Re (5 steps) recovers it; tilt ±0.3 at Re 40 plain Newton. Both high-Re states are flagged unstable (λ₁ = +0.54, +0.75) |
| a6 | Re = 1e4, continuation off, maxit 5 ⇒ `NO_CONVERGENCE`, message names the Newton and Picard+Newton stages |
| a7 | Newton solve 0.77 / 1.47 / 3.92 s vs Picard 3.39 / 6.21 / 15.5 s (levels 0 / 1 / 2, ≈ 4×). Per Newton step on level 0: Jacobian assembly 17 %, factorisation 83 % ⇒ no numba / fixed-pattern assembly (threshold 30 %) |
| a8 | Level-0 steady sample: 1.3 s in a warm process (mesh cached; operators rebuilt), 5.2 s in a fresh process (imports, numba cache load, mesh generation 2.3 s). **For S6: long-lived workers**, setup reused for samples that share the mesh |
| b1 | all 12 QoI derivatives match central FD within 1e-5 (L_a 1e-4) |
| b2 | velocity sensitivity fields match FD within 1e-5 (mass-matrix L2 norm) |
| b3 | one extra factorisation, one back-solve per parameter (counted) |
| b4 | identity holds to 1e-10 (C_D, Δp), 2e-9 (L_a), **3e-8 (C_L)**; re-scoped test tolerance 1e-7 for C_D, C_L, L_a (1e-8 kept for Δp); same cause as a3: the identity is exact for the discrete equations, and its residual measures the solve tolerance |
| c1 | eigenpair residuals ~1e-14 (≤ 3e-13); leading pair identical from one or three shifts |
| c2 | scale invariance λ(Ubar=1) = 5 λ(Ubar=0.2) to 7e-11 |
| c3 | Re 40, 45 stable, 55, 60 unstable; Im λ 3.31–3.39 |
| c4 | **Re_c = 48.681 / 48.759 / 48.919** (levels 0 / 1 / 2; U_max convention 73.0 / 73.1 / 73.4), St_c 0.2669 / 0.2676 / 0.2681; levels 1–2 within 0.33 %, level 0 within 0.49 % of level 2 |
| c5 | IPCS growth rate 0.52123 vs Re λ 0.52105 (3.6e-4), frequency 16.8941 vs 16.8931 (5.7e-5): the p = 0 outflow condition of IPCS has no visible effect on the instability |
| c6 | eigen-solve (3 shifts, threads pinned, idle machine): 4.9 s level 0, 10.3 s level 1 (29.7 s level 2); `critical_reynolds` 28 / 48 / 132 s on levels 0 / 1 / 2 (7 evaluations each) |
| c7 | **not settled at the source**: no literature value found for this geometry (blockage 0.244, off-centre cylinder, Ubar-based Re); the accessible confined-cylinder literature uses U_max-based Re and centred cylinders (Li & Zhang 2021, arXiv:2111.07498: β = 0.5 → 123.6, β = 0.75 → 108.9; Kumar & Mittal 2006: non-monotonic in β). Recorded in `dfg_reference.py`; tests rely on c4/c5 |

**Deviations from the spec.** (1) a3/b4 tolerances for C_L (and the b4 identity for C_D/L_a) re-scoped from 1e-8 to
1e-7, as explained above; the defaults (Newton `tol` 1e-10 relative) were kept rather than tightened. (2) The
recirculation length is now the Brent-refined root of the P2 trace (200 samples to bracket instead of 2000 with linear
interpolation; same value to 1e-12, 10× cheaper). (3) `leading_eigenpairs` takes a `SteadyResult`, not a bare vector:
during implementation a Jacobian built from a stored state silently used the solver's *current* viscosity (after a
continuation the solver is restored to its own ν); the state's own `nu` is now always used (`jacobian_at`, tested).
(4) Stability-output failures make the run `NO_CONVERGENCE` with the steady QoIs kept in `summary` (one status per run).
(5) c7 (literature Re_c) not settled, see above. (6) Newton stopping reference = residual of the boundary lift
(a data scale independent of the start, so warm starts are not over-solved) instead of the initial residual of §3.2;
`maxit` keeps its config default 60 for both methods instead of 25 (divergence is detected separately). (7) Every
reported eigenpair, not only the leading one, must pass the residual check (fixed after the theory-document review).
(8) The committed `S3_RESULTS.md` sensitivities / Re = 20 eigenvalues were computed at the Picard state (study-script
slip, since fixed); it differs from the Newton state by 3e-10, below the quoted digits.

**Consequences for the UQ track.** Steady samples cost ~1 s (level 0) with exact derivatives in ν, Ubar, tilt for
~0.3 s more, so gradient-based methods (active subspaces with exact gradients, MAP/Laplace/HMC calibration in the steady
regime) become cheap. The confined Hopf point is Re_c ≈ 48.9 (Ubar-based), and λ₁ is a smooth stability margin: steady
boxes should stay below ~45, unsteady ones above ~55, and a sample's regime is classified in ~5 s (λ₁ sign) instead of
an IPCS run. Steady states above Re_c are returned `OK` with `stable = False`, and the S6 adapter must not mix them with
time-averaged unsteady outputs.
