# Integration probe — the UQ library (U0–U3) on real solver data

Date: 2026-12-07. Purpose: test the data contract and the U0–U3 stack on real output of the toy solver *before* building U4–U7 on top of the contract,
and test the central design claim of PLAN §5 (phase-invariant outputs are learnable, instantaneous fields are not). The solver code was not touched; the
adapter (`integration/cylinder_model.py`) is throw-away, the contract mapping it exercises is not.

## Setup

| | steady | unsteady | stress |
|---|---|---|---|
| parameters (Sobol design, all UNCERTAIN) | Ubar 0.10–0.30, nu 0.75–1.5e-3, inflow tilt ±0.3 (Re ≈ 7–40) | Ubar 0.75–1.25, nu 0.9–1.1e-3, tilt ±0.3 (Re ≈ 68–139) | same as unsteady |
| solver | level-0 mesh (2,936 triangles, fixed template), dt 2.2e-3, converged to 1e-7 | dt 3e-4, T = 10, averaging window [6, 10] | dt 7e-4 (deliberately too large) |
| runs / wall (4 workers, cloud container) | 128 / 661 s | 64 / 2,038 s (~115 s per run) | 32 / 247 s |
| statuses | 128 OK | 64 OK | 16 OK, **16 CFL_BLOWUP** |
| outputs | C_D, C_L, Δp, recirculation length; fields u,v / p / vorticity | St, period, force statistics, Δp; fields: time-mean, RMS, instantaneous at t = 10, **phase-locked cycle** (K = 16 phases × u,v,ω; phase 0 = upward lift zero-crossing, 4-harmonic fit) | |

Mesh handling: fields are vertex values on the fixed template mesh, `FieldSpec.weights` = lumped P1 mass; the cycle uses `FieldSpec.t` as the phase axis.
Statistics use `uqkit` only (`FieldPCA`/`SpaceTimePOD` weighted POD, `GaussianProcess` Matérn-5/2 after U3.1, `FieldSurrogate`, `kfold`); 5-fold cross-validation throughout.

## Results

**Steady regime**
* Scalars (Q², out of sample): C_D 0.99998, C_L 0.99997, Δp 1.0000, recirculation length Lr 0.9984 (but 90 %-interval coverage 0.72, see findings).
* Fields (weighted POD rank 6 + GP): Q² velocity 0.99998, pressure 0.99999, vorticity 0.99995; residual energy < 1e-4 after 4–6 modes.
* Fresh solver runs along a Re sweep (13–37, 26 points never in the design): relative field error ≤ 0.21 % (velocity) / ≤ 0.32 % (vorticity), C_D ≤ 5e-4. Animation: `integration/results/p7_steady_sweep_verification.gif`.

**Unsteady regime — the phase pathology on real data** (field Q² against the "predict the mean field" baseline, rank 10, 5-fold)

| representation | surrogate skill | POD modes for 1e-3 residual | residual after 10 modes |
|---|---|---|---|
| time-mean velocity | **0.996** | 5 | 4e-5 |
| RMS velocity fluctuation | **0.999** | 6 | 2e-4 |
| time-mean vorticity | **0.991** | 7 | 2e-4 |
| instantaneous velocity at t = 10 | **0.014 (no skill)** | 24 | 8e-3 |
| instantaneous vorticity at t = 10 | **−0.037 (no skill)** | 34 | 2.9e-2 |

Scalars (Q²): St 0.99996 (range 0.286–0.308), C_D mean 0.9998, C_L rms 0.9985, Δp mean 1.0000.
Held-out example (`p4c`): the surrogate of the instantaneous field collapses to a smooth mean-like flow; its error field *is* the vortex street.

**Unsteady regime — surrogate of the limit cycle, animated** (`integration/results/p6_cycle_verification.gif`, `p6b_cycle_phases.png`)
* Surrogate = space–phase POD of the 16-phase cycle + GP on the coefficients, plus a GP for the shedding period. Cross-validated cycle Q²: 0.980 (rank 4), 0.993 (6), 0.9957 (8), 0.9965 (12), 0.9967 (16).
* Held-out point Ubar = 0.93, nu = 1.02e-3, tilt = +0.12 (Re = 91, not in the design), one fresh solver run: **period error −0.0017 %** (0.364361 vs 0.364367); three periods animated with the surrogate running at *its own* predicted frequency (only the unpredictable phase offset is taken from the solver):
  relative error (weighted norm) **0.8 % velocity, 3.3 % vorticity**, constant over the three periods (mean ≈ max, no drift).

**Failures as data (stress campaign):** 16 of 32 runs blew up, cleanly separated by Ubar ≈ 1.0 independent of nu — the CFL limit dt·U ≈ 1e-3 — and were recorded as `Status.CFL_BLOWUP` rows without disturbing the study (resume, pool, statistics all unaffected).

## Findings

1. **The central design claim holds on real data**: phase-invariant outputs (St, force statistics, time-mean / RMS / cycle fields) are learned to Q² ≥ 0.99; instantaneous fields at fixed time are not learnable at all (Q² ≈ 0) and have a slowly decaying POD spectrum (24–34 modes vs 5–7).
2. **The data contract held with no change**: `FieldSpec` with template-mesh weights, time-resolved `FieldSpec.t` as a phase axis feeding `SpaceTimePOD('joint')` → `FieldSurrogate`, `Result`/`Status`, resumable `Study`, spawn pool, failures as data.
3. **Mesh-noisy QoIs need care**: the recirculation length (linear interpolation of a P1 field on an unstructured mesh) has ≈ 1e-3 noise: Q² 0.998 but interval coverage 0.72 (0.66 with a learned white-noise term). The error is deterministic and mesh-induced, so neither a nugget nor learned noise fixes it. Remedy: a smoother QoI definition (weak-form / integral-based) and/or a calibrated error model.
4. **Vorticity is the weaker field** (3.3 % vs 0.8 % for velocity in the animation): it is a derivative and has ±400 boundary-layer extremes at the cylinder wall; the cycle rank saturated at the largest value tried (16) — rank > 16 and more than 64 training runs are untested.
5. **Stability is a one-line criterion** (dt·U); the plan's rule "dt from the worst-case corner" is confirmed. Failures are therefore predictable and could be designed out, or modelled by a classifier when they are not.
6. **Cost**: ~115 s per unsteady run (≈ 3.4 ms per solver step) on 4 workers of the cloud container; the 128 + 64 + 32 runs took about 50 min in total.
7. Candidate additions to the library (from ad-hoc code in `integration/analyze_probe.py` / `make_cycle_gif.py`): a field cross-validation helper with a "skill vs mean-field baseline" metric (`validation.field_kfold`), rank selection by cross-validation for `FieldSurrogate`, Fourier evaluation of a periodic cycle at arbitrary phase.

## Implications for the plan

* **S5 (QoI and field extraction) can be specified now**: outputs per sample = scalars (St, period, force statistics, Δp) + fields {time-mean, RMS, K = 16 phase-locked cycle (u, v, ω), optionally harmonic-amplitude fields}; phase convention = upward zero-crossing of the mean-removed lift; instantaneous fields only for demonstration.
* **Stage C may proceed on solid ground** (U4 sensitivity on the invariant outputs; U5 calibration against synthetic probes/forces/mean fields rather than instantaneous fields).
* Not yet tested here: geometry parameters (need S4), Re close to the Hopf bifurcation, parameter dimension > 3, parameter ranges that include failures, calibration/sensitivity/robust-optimisation on solver data (U4–U7 not built).

## Reproduce

```bash
cd integration
python run_probe.py steady 128 7 && python run_probe.py unsteady 64 7 && python run_probe.py stress 32 7   # resumable; data in integration/runs (git-ignored)
python analyze_probe.py                      # figures p1–p5 + results/summary.json
python make_steady_sweep_gif.py 26 7         # p7
python make_cycle_gif.py [Ubar nu tilt]      # p6, p6b (runs one extra solver point)
```
