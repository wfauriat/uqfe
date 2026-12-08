# U6 spec: robust optimisation (`uqkit.robust`)

Status: **accepted** (2026-12-08: all defaults of §11 accepted; U6a first). **U6a implemented** (see §12);
U6b pieces 1–3 (GP covariance, surrogate risk paths, surrogate SAA) done (§13–§14); piece 4 (`bayes_opt`) done (§16); integration study U6-I done (§15). Branch `uqfe`.
Scope = PLAN §10 row **U6** and the "Robust optimisation" row of `UQ_WRAPPER_SPEC.md` §3/§5, refined against what
U0–U5 actually built (`uq/docs/DECISIONS.md` D1–D20) and what the campaign of PLAN A.16–A.17 says about cost.
Sections marked **[decide]** need a yes/no from the user/orchestrator before implementation.

## 1. Constraints carried over

* `UQ_WRAPPER_SPEC.md` §0 rules: solver-independent, own code (scipy optimisers allowed, no BoTorch/Optuna/pyDOE-like
  packages; sklearn only as a test oracle), seeded and deterministic, failure is data, known-answer tests, suite < 5 min.
* Work only under `uq/` (`uq/uqkit/robust/`, `uq/uqkit/testing/functions_u6.py`, `uq/tests/test_robust_*.py`),
  plus a decisions entry in `uq/docs/DECISIONS.md`. Run pytest from the repo root (A.15).
* Contract (spec §2) unchanged except the one optional GP addition in §6.1 (**[decide]**).
* Conventions reused, not re-invented:
  * **unit-cube coordinates** for every optimiser and surrogate (D2): design variables are optimised in
    `u_x ∈ [0,1]^{d_x}`; the uncertain sample is `u_ξ ∈ [0,1]^{d_ξ}`; joint surrogates live on `[u_x, u_ξ]`;
  * roles (D14): `Role.DESIGN` and `Role.UNCERTAIN` select the two sub-spaces, everything else is filled by
    `ParamSpace.embed` (`fixed`, else `nominal`); the model always receives full-dimension theta;
  * evaluation adapter: the `Model | Surrogate | FieldSurrogate | callable` → `f(U) -> Y` pattern of
    `uqkit.sensitivity._adapters` (NaN rows for failed runs, `n_calls`/`n_failed` counters, optional executor);
  * true-model runs are appended to a `Dataset` in the joint space (reusable for surrogate fitting, resumable);
  * batch infill reuses `uqkit.design.AcquisitionDesign` (local penalisation) and `MaximinAugment`.

## 2. Problem statement and the mathematics

Design `x ∈ X` (box, DESIGN parameters), uncertain `ξ ~ P` (UNCERTAIN parameters, the prior of the `ParamSpace`),
outputs `J(x, ξ)` (objective) and `g_k(x, ξ)` (constraints), all scalar per run.

```
min_x  ρ_0[ J(x, ξ) ]    s.t.   ρ_k[ g_k(x, ξ) ] ≤ b_k ,  k = 1..K ,   x ∈ X
```

Risk measures act on **losses** (larger = worse). `sense="max"` objectives and `">="` constraints are negated before
the risk measure (so "maximise lift robustly" = minimise CVaR of −C_L).

| Measure | Definition | SAA estimate on weighted sample `(J_j, w_j)`, Σw = 1 | dρ/dJ_j (a.e.) |
|---|---|---|---|
| `Mean()` | E J | Σ w_j J_j | w_j |
| `MeanStd(κ)` | E J + κ sd J | m + κ s (s = weighted sd, no Bessel for weighted, Bessel flag for MC) | w_j + κ w_j (J_j − m)/s |
| `Quantile(α)` (VaR) | inf{t : P(J ≤ t) ≥ α} | weighted order statistic | 1 at the active order statistic, 0 elsewhere (subgradient) |
| `CVaR(α)` | min_t t + E(J − t)₊/(1−α) (Rockafellar–Uryasev) | exact discrete CVaR: weighted tail mean with the fractional atom at VaR | w_j·1[J_j > VaR]/(1−α) + fractional atom |
| `ExceedProb(t)` | P(J > t) | Σ w_j 1[J_j > t] | 0 a.e. (piecewise constant) → only with `smoothing` |

* `CVaR(α, smoothing=ε)` / `ExceedProb(t, smoothing=ε)`: softplus / logistic smoothing with width `ε` relative to the
  sample spread, for gradient-based optimisers; ε = 0 (default) is the exact SAA value.
* Chance constraints `P(g > b) ≤ p` are written **in quantile form** `Quantile(1−p)[g] ≤ b` by default (equivalent,
  continuous in x, a.e. differentiable); `ExceedProb` is kept for reporting and smoothed use. **[decide]**
* `RiskMeasure` protocol: `value(J, w) -> (...)` over the last axis, `weight_grad(J, w) -> (..., N)`, `smooth: bool`,
  `config()`. The chain rule `dρ/dx = Σ_j (dρ/dJ_j) ∂J_j/∂x` turns any output gradient (surrogate, model, FD) into a
  risk gradient; it is also the infill score of §4.3 (which ξ_j the risk is sensitive to).

**Common random numbers (CRN).** The uncertain sample `Ξ = {u_ξ,j, w_j}` is drawn **once** (scrambled Sobol by
default, also LHS/MC/user-given, or Gauss/tensor rules for d_ξ ≤ 2) and reused for every x, so `ρ̂_N(x)` is a
deterministic function of x: repeated calls are bit-identical and optimisers see a smooth (or piecewise-smooth)
landscape instead of noise.

**Statistical honesty.** In-sample `ρ̂_N(x*)` is optimistically biased. Every solve reports an **out-of-sample**
estimate at x* on an independent sample: MC → bootstrap CI over ξ rows; RQMC → `R` independent scrambles, CI from the
replicate spread (default R = 8). Reported: in-sample, out-of-sample, CI, `optimism = out − in` (≥ 0 expected).

## 3. Public interface (sketch)

```python
from uqkit.robust import (RobustProblem, Objective, Constraint, Mean, MeanStd, Quantile, CVaR, ExceedProb,
                          UncertainSample, saa_solve, evaluate_risk, surrogate_saa, bayes_opt,
                          tradeoff_sweep, RobustResult)

prob = RobustProblem(
    model,                                   # Model | Surrogate/FieldSurrogate on the joint cube | callable
    space=None,                              # required for surrogates/callables (full ParamSpace), else model.space
    design=None, uncertain=None,             # names; default: Role.DESIGN / Role.UNCERTAIN of the space
    fixed=None,                              # dict for the remaining parameters (else nominal, else error)
    objective=Objective("cd", CVaR(0.9)),    # output name | callable(Result or Y-row) -> float; sense="min"|"max"
    constraints=[Constraint("re_lam1", Quantile(0.95), "<=", 0.0)],
    failure="penalize",                      # "penalize" | "raise" | "drop" (§5)
)
xi = UncertainSample.sobol(prob, n=64, seed=0)        # or .lhs/.mc/.given(U, w)/.rqmc(n, R, seed)
res = saa_solve(prob, xi, method="slsqp", n_starts=4, seed=0, grad="auto", executor=None, store=None)
oos = evaluate_risk(prob, res.x, UncertainSample.rqmc(prob, n=256, R=8, seed=1))
```

* `RobustProblem.risks(U_x, xi) -> (ρ_0 (n_x,), ρ_k (n_x, K))` and `.samples(U_x, xi) -> J, g (n_x, N[, K])`: the
  `n_x × N` joint points are evaluated in **one** batch (one `predict` call for surrogates; one `executor.map` for
  models; chunked above `max_batch` rows). A per-problem cache keyed by the joint unit-cube row (bytes of the float64
  row) avoids re-running the model; counters `n_model_evals`, `n_cache_hits`, `n_failed`.
* `grad="auto"`: analytic if the evaluator exposes `gradient` on the joint cube (GP, PCE) or the model's
  `gradient(theta)` covers the design names; else forward FD in `u_x` (step 1e-4, cost `d_x·N` per gradient, counted
  and logged); derivative-free methods never ask for gradients.
* `method`: `"slsqp"` (default with constraints), `"trust-constr"`, `"lbfgsb"` (no constraints), `"cobyla"` and
  `"nelder-mead"` (non-smooth measures, cheap evaluators), `"de"` (`scipy.optimize.differential_evolution` with
  `NonlinearConstraint`; global, for multimodal/cheap problems). Multi-start from a scrambled Sobol set in the design
  cube (+ `x0` if given); best **feasible** start wins (least-infeasible if none, flagged).
* `RobustResult` (frozen, `to_dict()`, `__str__`): `x` (physical, design names), `u_x`, `risk` / `constraints`
  (in-sample), `feasible`, `status` (`"ok" | "infeasible" | "max_iter" | "failed"`), `out_of_sample` (when
  requested), `n_model_evals`, `n_failed`, `wall`, `history` (per iterate: u_x, ρ, constraints, n_evals), per-start
  outcomes, `config()` (problem + sample + method; hashed). `evaluate_risk` returns a small `RiskEstimate`
  (value, CI, method, N, R, samples J for plotting the distribution at x).
* `tradeoff_sweep(prob, xi, kappas | alphas)`: re-solves along `MeanStd(κ)` or `CVaR(α)`, warm-started, returns the
  (E J, sd J) / (E J, CVaR) front — the standard "robustness vs performance" picture.

## 4. Three solution routes (what each costs; this is the core of the spec)

### 4.1 Direct SAA on the model (`saa_solve` with a `Model`)

Cost = `N × (iterations × (1 + d_x for FD gradients)) × starts`. For cheap analytic models and for any surrogate.
On the solver: see §7 — feasible for steady level0 with small N and d_x, infeasible for unsteady.

### 4.2 Surrogate-based SAA with risk-aware infill (`surrogate_saa`) — the realistic route for the solver

```
D0 : initial joint design (LHS/Sobol on [u_x,u_ξ], size n0) or an existing Dataset (to_unit of its theta)
loop t = 0..T-1
  fit joint surrogates Ĵ, ĝ_k on D_t (factory, default GaussianProcess(matern52), one per output)
  x_t* = saa_solve(problem on the surrogates, Ξ)             # cheap; analytic GP gradients
  infill (batch b): joint points (u_x*, u_ξ,j) with the largest  |dρ/dJ_j| · σ̂(u_x*, u_ξ,j)   (risk-relevant
         uncertainty: CVaR looks at the tail ξ's, Mean at all, Quantile at one) + 1 maximin point in u_x space
         (exploration), selected with AcquisitionDesign's local penalisation; evaluate the true model; append to D
  stop when |u_x,t* − u_x,t−1*|∞ < tol_x  and  the surrogate risk CI half-width < tol_ρ, or the budget is spent
verify: true model at (x*, fresh Ξ_v) → out-of-sample ρ with CI, z-score against the surrogate prediction
```

* **Surrogate risk uncertainty**: `ρ` is a nonlinear functional of the GP over the N points
  `(u_x*, u_ξ,j)`, so its CI needs **joint** posterior paths (correlated across j), not per-point std. Needs the
  predictive covariance of the GP (§6.1). Paths: `R_p` (default 64) draws `Ĵ ~ N(μ, Σ)` over the N points → `ρ(Ĵ)` →
  mean and 90 % interval. Plug-in `ρ(μ)` is reported as well.
* Result additionally carries the per-iteration surrogate LOO Q², the risk CI history and the verification z-score.

### 4.3 Bayesian optimisation of the risk (`bayes_opt`)

For when `ρ(x)` itself is the black box: each design evaluation = `N_bo` true-model runs at `(x, Ξ)` (CRN),
or a deterministic black box (`N_bo = 1`, no uncertain inputs: the Branin/Rosenbrock acceptance tests).

* GP over `u_x` of `ρ̂(x)` with **heteroscedastic noise** = the bootstrap/RQMC variance of `ρ̂(x)` (per-point `noise`
  of the existing `GaussianProcess.fit`); constraints: independent GPs of `ρ̂_k(x)`.
* Acquisition: expected improvement over the best **posterior mean** at evaluated feasible points (plug-in EI for
  noisy data), times `Π_k P(ρ_k ≤ b_k)` (constrained EI, Schonlau / Gardner); while nothing is feasible: maximise
  `Π_k P(feasible)`. EI maximised by dense Sobol candidates + L-BFGS-B polish of the best 5 (own code, analytic EI
  gradient from `GaussianProcess.gradient` and the std gradient by FD). Batch `q` via local penalisation.
* Init: `max(4, 2 d_x + 2)` Sobol points; budget in design evaluations; returns `RobustResult` with the GP of ρ.
* Which route when: 4.3 needs no joint surrogate (works when J(x, ·) is hard to model jointly, e.g. near a
  bifurcation in ξ) but costs `N_bo` runs per design point; 4.2 shares information across x and is far cheaper when
  the joint surrogate is good (the A.17 campaign says it is: Q² ≥ 0.98 for the main scalars).

### 4.4 Non-goals (v1)

Adjoint/shape gradients through the solver; distributionally robust (Wasserstein/moment) formulations; reliability
methods (FORM/SORM, subset simulation) for very small failure probabilities (p < 1e-3 needs them; v1 targets
p ≥ 0.01, where N ≥ 20/p QMC points suffice); multi-objective beyond the κ/α sweep; discrete/categorical design
variables (raise); stochastic-gradient methods; field-valued objectives other than through a user scalar functional
(a `FieldSurrogate` + functional works through the adapter, but its std is not trusted until O1 is fixed).

## 5. Failure semantics (D7 extended)

* Design parameters must have a **bounded continuous** distribution (Uniform recommended: then `u_x` is affine in x);
  unbounded or `Discrete` design parameters raise `ValueError`. UNCERTAIN parameters may have any distribution.
* `failure="penalize"` (default): if any ξ_j fails at x, every risk at x is `+inf` for derivative-free/DE methods and
  `max(observed) + penalty·spread` for gradient methods; the iterate is marked infeasible; counted. This also
  handles **hidden constraints** (e.g. `MESH_FAIL` at extreme geometries, 7/16 in the wide S4 box).
  `"drop"`: failed rows are removed and weights renormalised, the count is reported (biased: use knowingly).
  `"raise"`: `RobustEvaluationError` with the failing theta.
* In `bayes_opt`, a design point with failures is excluded from the ρ-GP and imputed as worst-observed + margin
  (documented heuristic); in `surrogate_saa`, failed joint rows are kept in the `Dataset` (status) and excluded from
  the fit.
* Infeasible problems return `status="infeasible"` with the least-infeasible point, never an exception.

## 6. Interface additions outside `robust/`

1. **[decide] GP predictive covariance** (U3, non-breaking): `GaussianProcess.predict(U, return_cov=True)` →
   `(mean (n[, m]), cov (n, n))` per output group (shared kernel: one `cov`, scaled per output). Needed for joint
   posterior paths (§4.2). ~30 LOC + test against brute-force conditioning. Alternative without it: per-point std
   only, with an independent-paths approximation that over-states the CI for CVaR (rejected as default).
2. Move `sensitivity._adapters` to `uqkit/core/adapters.py` (re-exported from `sensitivity`, no behaviour change) so
   `robust` does not import from `sensitivity`. Cosmetic; can be skipped.
3. No new dependency.

## 7. Compute budget on the real problem (why §4.2 is the default for the solver)

Measured costs (A.15–A.17): steady level0 run ≈ 2.7–5 s; steady Newton + linear stability ≈ 2.5 s per point
(326 s for 128 points on 4 workers); unsteady run ≈ 2.9 CPU-h / 82 runs ≈ **2 min**. Workstation: 6 workers.

| Route | Runs (d_x = 2, N = 32, FD gradients, 30 iterations, 2 starts) | Steady (≈ 4 s) | Unsteady (≈ 2 min) |
|---|---|---|---|
| 4.1 direct SAA | 32 · 30 · 3 · 2 ≈ 5,800 | ≈ 6.4 CPU-h → ~1 h on 6 workers | ≈ 190 CPU-h: **infeasible** |
| 4.3 BO (30 design evals × N_bo = 32) | 960 | ≈ 1 CPU-h | ≈ 32 CPU-h → ~5 h on 6 workers (marginal) |
| 4.2 surrogate SAA (reuse the 128-point campaign + 6 rounds × 8 infill + 64 verification) | ≈ 110 new | minutes | ≈ 3.7 CPU-h → ~40 min |

So: the library must make 4.2 cheap and trustworthy; 4.1 is the exact reference on analytic tests and on small
steady problems; 4.3 is the fallback when the joint surrogate is poor. Analytic S3 sensitivities do not help here
because the natural design variables are geometric (no analytic gradients, `CylinderModel.gradient` raises).

## 8. Acceptance tests (all synthetic; `uqkit/testing/functions_u6.py`)

Tolerances below were checked numerically before writing this spec.

| # | Test | Known answer | Tolerance |
|---|---|---|---|
| T1 | risk measures on samples | Normal: CVaR_α = μ + σ φ(z_α)/(1−α); Exponential: VaR = −ln(1−α)/λ, CVaR = VaR + 1/λ; weighted vs. replicated-sample equality; `weight_grad` vs FD | 1e-12 exact cases; QMC N = 4096 within 1e-2 |
| T2 | linear-in-ξ problem `J = (x−1)² + x ξ`, ξ ~ N(0,1) ⇒ `ρ(x) = (x−1)² + c|x|`, `x* = max(0, 1 − c/2)` | Mean 1; MeanStd(1) 0.5; MeanStd(2) 0 (kink); Quantile(.9) 0.3592; CVaR(.9) 0.1225; CVaR(.95) 0 | N = 256 Sobol: |x − x*| < 0.02 (measured 0.1138 vs 0.1225 for CVaR .9); N = 4096: < 0.003 |
| T3 | newsvendor `J = c x − p min(x, D)`, D ~ U(0,100), c = 1, p = 4 | Mean: x* = F⁻¹((p−c)/p) = 75; CVaR(.9): x* = F⁻¹((1−α)(p−c)/p) = 7.5 | 1 % with `cobyla`/`de`, N = 1024 |
| T4 | chance constraint: min x s.t. P(ξ > x) ≤ 0.05 | x* = 1.6449 | 0.02 (Quantile form) and 0.05 (smoothed ExceedProb) |
| T5 | CRN determinism | same seed ⇒ bit-identical `RobustResult`; `risks()` repeat calls identical; cache: second solve has 0 model evals | exact |
| T6 | out-of-sample honesty | RQMC CI covers the analytic ρ(x*) in ≥ 85 % of 40 seeds (90 % CI); `optimism ≥ 0` on average | stated |
| T7 | `bayes_opt` deterministic | Branin: best ≤ 0.41 (opt 0.397887) within 40 evals in ≥ 4/5 seeds; Rosenbrock 2-D: ≤ 1e-1 within 60 | stated |
| T8 | `bayes_opt` noisy risk | T2 with CVaR(.9), N_bo = 64: |x − x*| < 0.05 within 25 design evals; constrained variant finds the feasible optimum | stated |
| T9 | `surrogate_saa` | T2/T4 treated as expensive (counting model): x* within 0.03 with ≤ 150 model runs vs ≥ 5,000 for direct SAA; verification z-score |z| < 3; GP-path CI covers the truth | stated |
| T10 | failures | injected `Status != OK` at a region of x: penalize steers away, drop reports counts, raise raises; infeasible problem → `status="infeasible"`; Discrete/unbounded DESIGN param → ValueError | exact |
| T11 | roles/embedding | 5-D space with DESIGN/UNCERTAIN/NUISANCE: nuisance taken from `fixed`/nominal; model receives full theta | exact |

Suite budget: ≤ 60 s for all U6 tests (surrogate tests use small GPs, n ≤ 150).

## 9. Work packages and size

| WP | Content | Size (LOC incl. tests) |
|---|---|---|
| U6a | `risk.py` (measures, smoothing, weight gradients), `problem.py` (RobustProblem, Objective/Constraint, UncertainSample, cache, adapters, failures), `saa.py` (`saa_solve`, `evaluate_risk`, `tradeoff_sweep`), `result.py`, tests T1–T6, T10, T11 | ≈ 650 |
| U6b | GP `return_cov` (§6.1), `surrogate_saa.py`, `bo.py` (constrained noisy EI, batch), tests T7–T9 | ≈ 550 |
| U6-I (orchestrator, after U6b; not library code) | integration study on the cylinder (§10) | script + report |

Total ≈ 1,200 vs 600 in PLAN §10 (the 600 did not include surrogate-SAA or posterior paths). Gate between U6a and
U6b: U6a tests green and reviewed. **[decide]** both, or U6a only first.

## 10. Proposed integration study U6-I (for discussion; needs the user's choice of problem)

"Shape the obstacle to minimise drag while keeping the wake steady under inflow uncertainty":
* DESIGN: `aspect ∈ [0.8, 1.25]`, `angle ∈ ±0.3` (optionally `cy`); UNCERTAIN: `Ubar`, `ν`, `tilt` (campaign ranges);
  fixed: `R` nominal.
* Objective `CVaR_0.9[cd_mean]` (time-mean drag is continuous across the Hopf point, A.17, so one joint GP over both
  regimes); constraint `Quantile_0.95[Re λ₁] ≤ 0` (≤ 5 % probability of shedding), from the stability labels.
* Route 4.2 seeded with the existing 128-point campaign (no new runs to get a first answer), then infill rounds
  with steady Newton + stability runs (cheap) and a final verification at x* (64 runs). Alternative objective for
  the unsteady regime: minimise `CVaR_0.9[cl_rms]` (fatigue) at fixed drag budget.

## 11. Decisions requested

1. GP predictive covariance addition (§6.1). 2. Quantile form as the default for chance constraints (§2).
3. Default `failure="penalize"` (§5). 4. Scope U6a + U6b now, or U6a first (§9). 5. Integration problem of §10
(design/uncertain split, objective, constraint) or another one. 6. Sizes accepted (≈ 1,200 LOC vs 600 planned).

## 12. Outcome of U6a (2026-12-08)

Implemented in `uq/uqkit/robust/` (`risk.py`, `problem.py`, `saa.py`, `result.py`), fixtures in
`uq/uqkit/testing/functions_u6.py`, tests `uq/tests/test_robust_risk.py` (26) and `test_robust_saa.py` (26): all green
in a few seconds; ruff clean. Decisions and deviations: `uq/docs/DECISIONS.md` **D21**.

Measured on the known-answer problems (N = 256 Sobol unless stated; x found vs exact):

| Case | Method (auto) | x | exact |
|---|---|---|---|
| Mean | L-BFGS-B (FD) | 1.0001 | 1 |
| MeanStd(1) / MeanStd(2) | L-BFGS-B | 0.501 / 0.0019 | 0.5 / 0 |
| Quantile(0.9) | Nelder–Mead | 0.3602 | 0.3592 |
| CVaR(0.9) / CVaR(0.95) | Nelder–Mead | 0.1244 / 0.0 | 0.1225 / 0 |
| CVaR(0.9), N = 4096 | Nelder–Mead | within 3e-3 | 0.1225 |
| Newsvendor mean / CVaR(0.9), N = 1024 | auto, COBYLA, DE | 75.04 / 7.47 | 75 / 7.5 |
| Chance constraint, quantile form / smoothed | COBYLA / SLSQP | 1.638 / 1.651 | 1.6449 |

Also verified: RQMC 90 % intervals cover the analytic CVaR in ≥ 34/40 seeds; the mean SAA optimism over 30 MC samples
of size 32 is positive; penalised failure regions are avoided (optimum moves to the region boundary); infeasible and
all-failing problems return `status` instead of raising; roles/`fixed`/`nominal` embedding reaches the model; analytic
surrogate risk gradients equal FD to 1e-3 and drive L-BFGS-B on a GP; the κ-sweep traces the analytic front.
Size: ≈ 1,600 lines including docstrings and tests (estimate was 650; the spec's LOC figures count lines more tightly
than this code base does).

## 13. Outcome of U6b pieces 1–2 (2026-12-08)

* `GaussianProcess.predict(..., return_cov=True)` and `GaussianProcess.sample_paths` (D22; equal to sklearn's
  covariance to 1e-15); `uqkit.robust.surrogate_risk` (D23). Tests: `uq/tests/test_robust_paths.py` (9, ~4.5 s).
* Demo `benchmarks/u6b_surrogate_risk_demo.py` (≈ 40 s) → `docs/verification/u6b_{paths,risk_hist,risk_curve,coverage}.png`
  and `u6b_surrogate_risk.json`. Joint paths are necessary (independent draws: 20–57 % coverage at 8–12 runs); joint
  paths cover at 0.90–1.00 for a bounded ξ; **CVaR with an unbounded ξ needs the GP in Gaussian coordinates** (unit-cube GP:
  coverage 0.80 → 0.47 as data grows; warped: 0.93–1.00). Proposed for piece 3: input warping of unbounded uncertain
  marginals inside `surrogate_saa`.

## 14. Outcome of U6b piece 3 — `surrogate_saa` (2026-12-08)

* `uq/uqkit/robust/surrogate_saa.py` (`surrogate_saa`, `WarpedSurrogate`, `warp_mask`, `SurrogateSAAResult`); decisions D24.
  Tests `uq/tests/test_robust_surrogate_saa.py` (6, ~20 s). Fixture `tail_problem` (2 design variables, Normal ξ with a
  tail penalty on x₂).
* Changes from §4.2: convergence uses the constraint **band width**, not P(feasible) ≥ 0.9 (impossible at an active
  constraint); `min_iter = 2`; infill score floor 0.1 so Quantile/one-hot measures still spread points; training and
  verification runs counted separately.
* Results (`benchmarks/u6b_surrogate_saa_demo.py`, ~60 s → `docs/verification/u6b_ssaa_{iterations,tail}.png`,
  `u6b_surrogate_saa.json`): 1-D tail problem 26 runs vs 41,472 for direct SAA (x* 0.303 vs 0.302, z = −0.03);
  2-D tail problem over 8 seeds, warped: 36–68 runs (vs 106,240), regret ≤ 0.0036; unit-cube GP: regret up to 0.05.

## 15. Outcome of U6-I — robust drag element on the cylinder (2026-12-08)

Script `benchmarks/u6i_cylinder_robust.py` (level0, steady Newton + S3 linear stability per run, 4 workers);
figures `docs/verification/u6i_design_map.png`, `u6i_verification.png`, `u6i_convergence.png`; numbers
`u6i_cylinder_robust.json`; every run in `u6i_training.csv`; cached results `campaign/u6i_results.pkl`
(re-plot without runs; `--rerun` recomputes).

**Change from §10.** The campaign data (128 points) shows drag, lift and stability all improving together with
aspect, so "minimise drag" (or "maximise lift") is a trivial corner solution.  The problem with a real trade-off
is the VIV-avoidance one: **maximise the guaranteed drag CVaR₀.₉ (lower tail of c_D) s.t. Quantile₀.₉₅[Re λ₁] ≤ 0,
i.e. P(shedding) ≤ 5 %** (drag-type flow meter / flow conditioner).  Bluffer shapes give more drag but shed
earlier.  Where the constraint holds the steady branch is the physical flow, so steady c_D is the real drag.

**Set-up.** x = (aspect ∈ [0.8, 1.25], angle ∈ ±0.3); ξ = Ubar ~ N(0.42, 0.025), ν ~ U[0.95, 1.05]e-3,
tilt ~ N(0, 0.05), R ~ N(0.050, 0.0015), cy ~ N(0.205, 0.005) (all clipped to the campaign box; Re 5–95 %
= 37–47).  GP coordinates = the campaign box (all Uniform), so all 128 campaign rows seed the surrogates at
zero cost; the operating law enters only through the fixed 256-point scrambled-Sobol CRN sample, mapped to box
coordinates (`UncertainSample.given`).  R and cy are uncertain (manufacturing / mounting) because the campaign
varied them.

**Results.**

| | robust optimum | nominal optimum (ξ = nominal point) |
|---|---|---|
| design (aspect, angle) | (0.955, −0.14) | (0.838, −0.30) |
| true P(shed), 64 independent runs | **4.7 %** | **42 %** |
| true Q₀.₉₅[Re λ₁] | −0.011 | +0.165 |
| true guaranteed drag (CVaR₀.₉ lower tail) | 3.884 | 4.214 (infeasible) |
| true mean c_D | 4.08 | 4.42 |

* Cost: 32 new solver runs for the optimisation (5 iterations, converged) + 64 verification runs + 64 for the
  nominal-design comparison, 8.5 min on 4 cores.  A direct SAA would need ≈ 256 runs per objective evaluation.
* Verification at x*: true guaranteed drag 3.884 (CI 3.84–3.93) vs surrogate 3.899, z = −0.57.
* The surrogate's P(feasible) at x* is 0.44: expected for an optimum sitting on an active chance constraint
  (a coin flip on which side of the boundary it is); the true-solver check (4.7 %) confirms it.
* Angle is a nearly flat direction (it shifts neither c_D nor Re_c measurably in this box), so the angle of both
  optima is weakly determined; the decision is the aspect, set by the 5 % shedding boundary.
* Deterministic design on nominal conditions sheds 42 % of the time; robustness costs 8 % of guaranteed drag.

## 16. Outcome of U6b piece 4 — `bayes_opt` (2026-12-08)

`uqkit/robust/bo.py`: `bayes_opt(prob, xi=None, max_evals=30, n_init=None, batch=1, sampling="crn"|"fresh",
noise="auto", n_boot=64, n_candidates=None, n_polish=5, surrogate_factory=None, seed=0, feas_tol=1e-6,
x_init=None) -> BayesOptResult` (a `RobustResult` + `surrogates` {"risk", "margin_k"} + `n_design_evals`;
`history` adds `acq` and `noise_var`); `expected_improvement(mu, sd, best)`.  Tests
`uq/tests/test_robust_bo.py` (9); demo `benchmarks/u6b_bayes_opt_demo.py` → `docs/verification/u6b_bo_branin.png`,
`u6b_bo_noisy.png`, `u6b_bayes_opt.json` (≈ 1 min).

Implemented as §4.3 with these changes:

* **Two sampling modes.** `"crn"` (default): one fixed ξ sample for every design, so ρ̂(x) is the deterministic SAA
  risk and the GP interpolates it (no noise).  `"fresh"`: a new scrambled-Sobol sample of size N per design
  (seed `[seed, 17, i]`), ρ̂(x) is a noisy estimate of the *true* risk, GP noise per point = bootstrap variance;
  final design = lowest GP posterior mean among evaluated feasible points (feasibility from the margin GPs'
  means).  The spec's "bootstrap noise on a CRN sample" was tried and dropped: CRN errors are correlated across
  x, so independent-noise smoothing only blurs the SAA function it should match (one seed in five ended at
  0.191 vs SAA optimum 0.131).
* Constraint GPs model the **margins** (≥ 0 feasible), so `<=`/`>=` need no special-casing.
* Acquisition: log of constrained EI (stable log-EI tail: direct form for z > −25, Mills-ratio series beyond);
  dense Sobol candidates (512·d_x, ≤ 4096) + L-BFGS-B polish of the best 5 with an FD gradient (the
  analytic EI gradient was not needed); a design is never re-evaluated.
* Failed design evaluations are imputed at worst observed + 10 % of the range (risk) or below the worst
  margin (constraints) and kept in the GP fit.

**T8 restated.** |x − x*| < 0.05 against the *true* optimum with N = 64 is not achievable by any method:
ρ is flat at x* (slope 0, curvature 2) and the N = 64 SAA optimum itself is up to 0.076 away.  The tests
check what BO can be held to: CRN — BO matches the SAA optimum of the same sample within 0.02 and true regret
< 0.01; fresh — true regret < 0.02; chance constraint — CRN equals the SAA answer, fresh within 0.06 of 1.6449.

**Results.**

| test | result |
|---|---|
| T7 Branin, 40 evals | 5/5 seeds ≤ 0.41 (best 0.3979, gap 1e-6–1e-4); Sobol random search: 1/5 |
| T7 Rosenbrock 2-D, 60 evals | 5/5 seeds ≤ 0.1 (0.0005–0.0035) |
| T8 linear CVaR₀.₉, 25 × 64 | crn = SAA optimum (≤ 0.012), true regret ≤ 0.006; fresh regret ≤ 0.013 |
| chance, 20 × 64, 8 seeds | RMS error vs 1.6449: direct SAA 0.080, crn 0.080 (identical), **fresh 0.030** |
| tail problem, CVaR₀.₉ N = 256, 5 seeds | regret vs direct SAA (106,240 runs): bayes_opt 7,680 runs, ≤ 2e-7; surrogate_saa 36–68 runs, ≤ 4e-3 |

Reading: on a fixed sample BO is a cheap exact solver of the SAA problem (≈ 14× fewer runs than direct SAA on
the tail problem); `surrogate_saa` is another 100× cheaper when the joint surrogate is good, at a regret of
1e-4–4e-3.  The fresh mode is the only route here that averages out the SAA sample error (chance constraint:
RMS 0.030 vs 0.080), at the cost of noise on flat objectives.  Robust test suite: 76 tests, 64 s (Branin T7 is
14 s of it), slightly over the 60 s budget of §8.
