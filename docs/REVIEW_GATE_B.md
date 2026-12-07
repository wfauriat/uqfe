# Review of gate B (UQ library, stages A+B) — orchestrator

Reviewed independently on 2026-12-07 after the UQ session's report: pulled `uqfe`, re-ran the suite (**150 tests pass**, ruff clean; ~4.2 k LOC library, ~1.9 k LOC tests).
Stage C has **not** been started: M1 is a user-review gate.

## Verified against independent ground truth (not just the session's own tests)

| Check | Result |
|---|---|
| PCE (degree 12, 512 Sobol points) on Ishigami | S1 = [0.3139 0.4424 0.0000], ST = [0.5576 0.4424 0.2437], mean 3.5000, var 13.8449 — all equal to the analytic values (4 digits) |
| Weighted POD on strongly non-uniform node weights | reconstruction error identical to an independent weighted SVD (9.2432e-4) and better than the unweighted SVD in the W-norm (9.3979e-4) |
| GP on a rough 2-D function (n = 80, Matérn-5/2) | std(z) 1.07, 2-sd coverage 0.92 (calibrated) |

## Sign-offs
D14–D17 accepted (nominal/embed/role-subset studies; augmentation semantics; reducer contract; surrogate contract).

## Findings to fix (proposed first item of Stage C: "U3.1 hardening")
1. **GP, noise-free smooth regime.** Default `noise_variance=0` gives no nugget: RBF on Branin (n=200) returns *zero predictive variance* at some points (NaN z-scores, 2-sd coverage 0.71).
   Fix: default jitter relative to signal variance, floor on predictive variance (with a warning), regression test on std(z) / coverage for Branin and a Borehole-type function.
2. **GP length-scale / signal-variance degeneracy.** On very smooth functions the fit hits the upper length-scale bound (100 in unit-cube coordinates) with signal variance ~1,500 for data of variance ~0.5; intervals are then conservative (std(z) ≈ 0.3–0.4).
   Fix: tighter length-scale bounds (e.g. ≤ 10–20 in unit coordinates) and/or weak priors; standardise outputs inside `fit`.
3. Known gaps reported by the session (not blocking): no correlated inputs; no second-order PCE Sobol; plain LAR; no downstream-error truncation in `reduce`; KL for scalar fields only; `AcquisitionDesign.config()` hashes a callable by qualname; Morris effects in unit-cube coordinates (U4 must rescale); worker-crash handling (backlog).

## Proposed Stage C (awaiting go)
U3.1 hardening (above) → U4 sensitivity → U5 calibration → U6 robust optimisation → U7 multi-fidelity, with the same lead + sub-agent working mode and a gate after U4/U5 and another after U6/U7.
