# Why do St, cl_max and cl_rms have low cross-validated Q2 in the unsteady study?

Investigation only. No file under `src/` or `scripts/` was modified; nothing was pushed.
Code under test: commit `eafa404` (branch `diag-unsteady`, local). All scripts, data and figures are in `diagnostics/`
(`diagnostics/data/*.pkl` hold the full C_D/C_L/Δp time histories of every run, ~88 MB, not intended for git).

## 1. Summary

**Cause (high confidence, reproduced and fixed on the same simulations):** the study stops the simulations at
`t_end = 6 s` and takes the statistics from the last three shedding periods (≈ 4.8–6 s). For a sizeable part of the box the
vortex street has **not yet reached its limit cycle** by then. The time needed to saturate grows
logarithmically as the obstacle approaches the channel centre line, `cy = H/2 = 0.205` (the symmetry line, which lies
*inside* the box `cy ∈ [0.185, 0.215]`), and grows rapidly as Re falls towards ~70. Nothing in the delivered code detects or flags this:
the run is reported `OK`, `is_shedding=True`, and the half-grown oscillation is reported as if it were the limit cycle.

* 11 of the 28 samples are still growing when the statistics window opens (t = 4 s); 4 are still growing after t = 5 s; **sample #12
  (Re = 72.5, cy = 0.2044) only saturates at t = 7.4 s**, i.e. its whole statistics window (4–6 s) is inside the exponential growth.
* **Replacing just sample #12 by its converged values lifts Q2 from 0.77 / 0.29 / 0.07 to 0.9998 / 0.9990 / 0.9963** (St / cl_max / cl_rms). One bad point
  out of 28 is the whole problem. It is a cliff in input space, not noise, which is why a GP cannot fit it.
* Re-running the study with `t_end = 10 s`, stats from 8 s (a 2-constant change in a copy of the study script)
  gives GP Q2 = **0.9999 (St), 0.9992 (cl_max), 0.9989 (cl_rms)**, 0.99999 (cd_mean, cd_max).

**Classification:** *study settings* (run length / statistics window), compounded by *a missing guard in the delivered code*
(no saturation check, silent zero outputs at the symmetry line). **Not** mesh resolution, **not** time step, **not** mesh-morphing noise, **not**
a formula bug in the statistics/force code. The **surrogate** is a minor contributor: it is brittle (3-D ARD on a ridge variable, see §3g) and
fitting on `(Re, cy)` recovers part of the loss on bad data, but on clean data every GP configuration tried gives Q2 ≥ 0.997.
Separately, the campaign mesh has a real, *smooth* accuracy bias (cl_max −30 % at Re = 100, −17 % at Re = 80) that does
not limit learnability but does matter for calibration (§3d).

## 2. Step 0: what the code computes, and reproduction

Solver (`ufe.periodic_stats.run_periodic_case`): BDF2/AB2 semi-implicit (BDF1 first step), P2/P1, start from **zero velocity**, inflow ramped
by `sin(π/2·t/0.2)` for 0.2 s, **no perturbation**. The only source of symmetry breaking is `cy ≠ H/2`, the checkerboard diagonal pattern of the mesh and round-off.
C_D, C_L are recorded at every step from the weak residual on the obstacle nodes, scaled by `2/(U_bar² D)`, `U_bar = 2/3·U_max`, `D = 2·hy` (actual projected diameter).

Statistics (`compute_phase_independent_outputs`, called with `t_start = t_stats_start = 4.0`):

1. Keep samples with `t ≥ 4.0`. `cl_mean = mean(cl)` over that **whole** span (including any growth phase).
2. Upward crossings of `cl − cl_mean`, linearly interpolated between time steps (dt = 7.5e-4).
   `is_shedding = std(cl) > 1e-3 and ≥ 2 crossings`; otherwise St = cl_* = 0 with status OK.
3. `n_periods = min(3, n_cross − 1)`; the **last** `n_periods+1` crossings define `[t_a, t_b]`. **The effective window is therefore the last 3 periods before `t_end`
   (≈ 4.8–6.0 s here: 3 periods of ~0.4 s), not 4–6 s**; `t_stats_start` only affects `cl_mean` and the crossing search (confirmed: moving the start from 2 to 4 s changes nothing, §3a).
4. **St** `= D·f/U_bar`, `f = 1/mean(diff(crossings))` (= 3 periods / (t_b − t_a)). Frequency estimator = mean zero-crossing spacing about the window mean, with linear
   interpolation: no FFT, no peak fit.
5. **cl_rms** `= np.std` of C_L linearly resampled (`np.interp`) on ≥256 uniform points in `[t_a, t_b)`. (cd_mean, cd_rms, cl_mean likewise.)
6. **cl_max / cd_max** = largest raw sample in `[t_a, t_b]`, refined by a 3-point parabola (includes the mean-lift offset; for cl it is `max`, not amplitude).
7. No test that the amplitude is constant over the window.

Reproduction: I regenerated the 28 Sobol points (`sample_sobol(space, 28, seed=42)`) and reran them with the study's exact settings
(campaign mesh, dt 7.5e-4, t_end 6, stats 4, ramp 0.2, quad 5; 28/28 `OK`, ~23 s/run here vs 53 s in the doc), keeping the histories.
GP = Matérn-5/2, constant mean, 3 restarts, seed 42; 5-fold CV seed 42, exactly as in the script:

| QoI | reproduced Q2 | `STUDY_UNSTEADY.md` |
|---|---|---|
| delta_p_half_period | 0.99988 | 0.99988 |
| delta_p_mean | 0.99952 | 0.99952 |
| cd_max | 0.97822 | 0.97822 |
| cd_mean | 0.94899 | 0.94899 |
| **strouhal** | **0.76626** | 0.76626 |
| **cl_max** | **0.28716** | 0.28716 |
| **cl_rms** | **0.06915** | 0.06915 |

All seven agree to 5 digits, so the diagnosis below applies to the delivered study as published.
(Figures: `fig_step0_scatter.png`, `fig_step0_cl_histories.png`.) In `fig_step0_cl_histories.png` several runs (e.g. #12, #21, #27, #7) visibly grow inside or after the red line at t = 4.

## 3. Step 1 / Step 2: sweeps (study settings, campaign mesh)

### Step 1: Re = 70…110, cy = 0.20, ν = 1e-3, 17 points (`fig_step_Re_sweep.png`)

Smooth for Re ≳ 80; below Re ≈ 77 the C_L peak is still changing in the last period (3.8 % at Re 75, 11 % at Re 70) and
50 % of the final amplitude is reached only at t ≈ 4 s (bottom-right panel). Converged values (t_end = 16) differ from the study-setting values only where this happens:

| Re | St study → converged | cl_max | cl_rms |
|---|---|---|---|
| 70 | 0.2749 → 0.2787 | 0.367 → 0.492 | 0.258 → 0.357 |
| 75 | 0.2800 → 0.2820 | 0.507 → 0.541 | 0.345 → 0.393 |
| 80 | 0.2847 → 0.2849 | 0.575 → 0.579 | 0.411 → 0.420 |
| ≥ 90 | identical | identical | identical |

### Step 2: cy = 0.185…0.215, Re = 100, 17 points (`fig_step_cy_sweep.png`, `fig_step2_meshquality.png`)

* **Away from `cy = 0.205` every output is smooth and almost flat in cy**: St varies by only 1e-4 (0.29305–0.29315); cl_rms by 0.007; cd_mean by 0.018; cl_max is linear in cy (0.62 → 0.72, mean-lift offset).
* **At `cy = 0.2050` exactly (the symmetry line) nothing sheds within 6 s**: `is_shedding = False`, St = cl_max = cl_rms = 0 and status `OK`. Even converged, the onset is at ~13 s at Re 100,
  and at Re 70 there is still no shedding at t = 30 s (round-off seeded growth, C_L ~ 4e-4 at 30 s, `E_sym_re70`).
* Onset time (time at which the C_L envelope reaches 50 % of its final value) vs δ = |H/2 − cy| at Re 100 follows `t50 ≈ 2.1 − 0.47·ln(δ/0.005)` s (`fig_onset_model.png`),
  i.e. a log singularity at δ → 0; at cy = 0.2045 (δ = 5e-4) t50 is already 3.25 s.
* Mesh quality vs cy: **topology hash identical for all 17 cy** (`8d5e5401696c`), 1856 triangles, 3876 P2 nodes, 32 curved triangles, min detJ = 8.6e-5 (constant, far field),
  min angle 11.1°–14.4°, max angle 133.0° (constant), max aspect 4.0–5.2, obstacle-neighbourhood edge length constant to 1e-17, wake edge length changes by 7e-5.
  The mesh morphs smoothly; the O-grid box is `cy ± 0.12`, so only the outer rows stretch.

## 4. Step 3: hypotheses, one change at a time

| | Hypothesis | Test | Verdict |
|---|---|---|---|
| a | statistics window short / flow not saturated | same 28 simulations rerun to t = 16; statistics re-cut with different `t_end` / `t_start` | **CONFIRMED, the cause** |
| b | frequency estimator too coarse | 7 estimators on the same series | no (matters only on non-saturated runs) |
| c | time step | dt halved (3.75e-4), 8 study-window points + 4 long-window points | no (≤ 0.08 %) |
| d | mesh resolution | `fine` mesh, 4 points, same dt as study's fine setting | not the Q2 cause; real smooth bias |
| e | morphing noise vs cy | converged cy sweep, cubic fit residual | no (≤ 6e-4 of the study spread) |
| f | bug in statistics / forces | synthetic signals; benchmark values; diameter check | no bug found |
| g | surrogate | 11 GP variants on bad data and on corrected data | minor, fragile but not the cause |

### (a) Window / saturation: **cause** (`step3a_window.py`, `fig_q2_vs_window.png`, `fig_step3a_saturation.png`, `fig_sweeps_vs_converged.png`)

Same 28 simulations, run once to t = 16 s (`A_long_*`), statistics re-cut (`stats = delivered code`, window = last 3 periods before `t_end`):

| case | St | cl_max | cl_rms | cd_mean | cd_max |
|---|---|---|---|---|---|
| study: t_end 6 (start 4) | 0.7663 | 0.2872 | 0.0691 | 0.9490 | 0.9782 |
| only the start changed: t_end 6, start 2 / 3 | 0.770 / 0.764 | 0.287 | 0.069 | 0.949 | 0.978 |
| t_end 6, start 5 | 0.8725 | 0.2872 | 0.4380 | 0.9774 | 0.9782 |
| t_end 8 (start 6) | 0.9992 | 0.9960 | 0.9857 | 0.9997 | 1.0000 |
| t_end 10 (start 8) | 0.9999 | 0.9992 | 0.9989 | 1.0000 | 1.0000 |
| t_end 12 / 14 / 16 | 0.9999 | 0.9992 | 0.9989 | 1.0000 | 1.0000 |

* "Later start of statistics" alone does nothing (the window is the last 3 periods anyway); it is the **simulated time at which the window sits** that matters.
* Saturation time (last time the C_L peak still grows > 1 %/period): max 7.36 s (#12), next 5.25 s; 11 samples > 4 s, 4 samples > 5 s, 1 sample > 6 s. At t_end 10 the maximum last-period change is 0.011 % (0.88 % at t_end 8).
* **Attribution** (`step3a_attribution.py`): replacing converged values only for

| samples replaced | St | cl_max | cl_rms | cd_mean |
|---|---|---|---|---|
| none (study) | 0.766 | 0.287 | 0.069 | 0.949 |
| **#12 only** (Re 72.5, cy 0.2044) | **0.9998** | **0.9990** | **0.9963** | 1.0000 |
| the 4 with t_sat > 5 s | 0.9999 | 0.9986 | 0.9949 | 1.0000 |
| the 11 with t_sat > 4 s | 0.9999 | 0.9992 | 0.9987 | 1.0000 |

  The outlier #12 has St 0.2726 / cl_rms 0.197 / cl_max 0.331 in the study; converged: 0.2804 / 0.378 / 0.532. (Low-Re *and* near-symmetric makes the onset late.)
* Converged outputs are smooth functions of (Re, cy), including through `cy = 0.205` (converged cl_max at Re 100: 0.692 / 0.694 / 0.695 at cy 0.2045 / 0.2050 [t_end 30] / 0.2055).

### (b) Frequency estimator (`step3b_freq.py`)

Delivered vs zero-crossing (about 0 or about the mean, last 1 or 3 periods), parabolic peak spacing, and zero-padded Hann-FFT with log-parabolic interpolation, all on the same histories (dt = 7.5e-4: ≈450 samples/period).
* Study window: median |Δ St| between estimators 5e-5 (1 % of St's 0.0057 spread) but **up to 3.2e-3 on the unsaturated runs** (#12: 0.2726 delivered vs 0.2742–0.2758 for others), because the frequency drifts during growth, so "the frequency" depends on which part of the growth is sampled. Q2 of St depends on the estimator only through this: 0.77 (delivered) … 0.93 (last-period crossing).
* Converged window (12–16 s): max |Δ| 1.7e-4, Q2 = 0.9999 for six of the estimators, 0.9994 for the 7th. **The estimator is not a cause.**

### (c) Time step (`step3c_dt.py`)

dt 7.5e-4 → 3.75e-4. Study window, 8 points: max relative change St 1e-4, cl_max 7.5e-4, cl_rms 7.7e-4, cd_mean 1e-5; long window, 4 points: 4e-4 (cl_*), 1e-4 (St).
The unsaturated values of #12 reproduce too (0.2726 → 0.2726, cl_rms 0.1974 → 0.1972): the artefact is deterministic, not time-stepping noise.
(`STUDY_UNSTEADY.md` §3.2 attributes the low St Q2 to "time-stepping discretization ripples"; this is not supported.)

### (d) Mesh resolution (`step3d_fine.py`)

`fine` (dt 6.25e-4, t_end 12, window re-cut), 4 points, ~400 s/run for t_end = 12 here. The fifth point (Re 120, U_max = 1.8) **diverged at t = 0.30 s**: the study's fine dt is not CFL-safe there.

| point | mesh | St | cl_max | cl_rms | cd_mean |
|---|---|---|---|---|---|
| Re 100, cy .20 | campaign (converged) | 0.2930 | 0.677 | 0.490 | 3.106 |
| | fine (study window 3.8–5.5) | 0.3004 | 0.967 | 0.693 | 3.189 |
| | fine (converged, 10–12) | 0.3004 | 0.972 | 0.699 | 3.191 |
| Re 100, cy .19 | campaign / fine | 0.2931 / 0.3007 | 0.640 / 0.917 | 0.486 / 0.684 | 3.097 / 3.178 |
| Re 100, cy .21 | campaign / fine | 0.2930 / 0.3004 | 0.709 / 1.006 | 0.490 / 0.699 | 3.106 / 3.191 |
| Re 80, cy .20 | campaign / fine | 0.2849 / 0.2928 | 0.579 / 0.702 | 0.420 / 0.507 | 3.278 / 3.303 |

* The fine mesh at Re 100 is already saturated in the study's fine window (growth 0.2 %); at Re 80 it is not (2.75 % growth, cl_max 0.678 vs 0.702 converged), the same artefact.
* Campaign/fine ratio: cl_max 0.70 at Re 100 (cy-independent to ±1 %) but 0.83 at Re 80; St 0.975 / 0.973. So the campaign mesh has a **real smooth bias, Re-dependent, that makes its lift amplitude and Re-slope too small**
  (dcl_max/dRe ≈ 0.0049 vs 0.0135 per unit Re between Re 80 and 100). This matters for calibration and for any claim about lift, but it does not stop the GP from learning the campaign-mesh
  response: after the window correction Q2 is 0.999 on the campaign mesh. The doc's 30 % cl_max bias (0.677 vs 0.967) is confirmed.

### (e) Morphing noise (`step3e_morph.py`, `fig_step3e_cy_long.png`)

Converged (t_end 16) cy sweep at Re 100, 16 points, cubic fit in cy: residual RMS / study-wide standard deviation (28 converged samples) = St 1.2e-4, cl_max 5.2e-4, cl_rms 5.8e-4, cd_mean 2.9e-5, cd_max 5.3e-4, Δp 1.2e-5.
Together with the constant topology hash and smooth mesh metrics (§3, Step 2): no morphing noise at a level that could matter.

### (f) Bug in statistics or force computation (`step3f_synthetic.py`, `check_steady_D.py`)

* Synthetic C_L = m + A sin(2π f t): with A = 0.7, f = 2.93, m ∈ {0, 0.2} the code returns St = 0.29300 (exact), cl_max = m + 0.7 (exact), cl_rms = 0.4950 (exact). Statistics are right for a periodic signal.
  With an envelope that is still growing it faithfully reports the growing portion (cl_rms 0.046 instead of 0.495): **no formula bug, but no saturation guard**.
* Force/normalisation: on `fine` at Re 100 the code gives St 0.3004, cd_max 3.2205, Δp 2.458, cl_max 0.97, consistent with the published DFG 2D-2 reference ranges as I recall them, not re-verified here (St ≈ 0.295–0.305, cd_max ≈ 3.22–3.24, cl_max ≈ 0.99–1.01); the lift deficit on campaign is a mesh effect, not a formula one.
* **Reference diameter, steady study:** C_D and C_L are normalised with the **actual** diameter `D = 2·hy` of the (varying-radius) obstacle, not a fixed 0.1 m. `scripts/run_steady_study.py::_evaluate_dfg` builds `DFGGeometry(cy, rx, ry=rx)` and passes it to
  `solve_steady_ns`, which calls `extract_dfg_qois(..., geometry=geom)` → `diameter = 2*hy`. Checked numerically: recovering `F_D/(0.5·U_bar²·C_D)` gives 0.0900 / 0.1000 / 0.1100 for rx = 0.045 / 0.05 / 0.055 (also for F_L/C_L).
  (The unsteady study varies only cy, so D = 0.1 there. `U_bar = 2/3·U_max` is used throughout.)

### (g) Surrogate (`step3g_surrogate.py`, `step3g2_converged.py`)

5-fold GP Q2 (St / cl_max / cl_rms):

| variant | on **study** data | on **corrected** data (t_end 10) |
|---|---|---|
| baseline `(U_max, ν, cy)`, Matérn-5/2 | 0.766 / 0.287 / 0.069 | 0.9999 / 0.9992 / 0.9989 |
| inputs `(Re, cy)` | 0.900 / 0.784 / 0.539 | 0.9999 / 0.9999 / 0.9998 |
| inputs `(log Re, cy)` | 0.923 / 0.799 / 0.581 | 1.0000 / 0.9999 / 0.9999 |
| RBF | 0.693 / 0.406 / 0.278 | 0.9999 / 0.9996 / 0.9994 |
| Matérn-3/2 | 0.804 / 0.398 / 0.176 | 0.9998 / 0.9980 / 0.9973 |
| linear mean | 0.798 / 0.484 / 0.210 | 0.9998 / 0.9983 / 0.9979 |
| optimise noise | 0.770 / 0.287 / 0.068 | 0.9999 / 0.9992 / 0.9989 |
| 20 restarts | 0.779 / 0.287 / 0.178 | 0.9999 / 0.9992 / 0.9989 |
| LOO instead of 5-fold | 0.837 / 0.607 / 0.435 | 0.9999 / 0.9995 / 0.9993 |

* On bad data, no GP configuration comes close to 0.99; the best is the (Re, cy) parameterisation (+0.13 / +0.50 / +0.47), because the physics depends on (U_max, ν) only through Re and the GP wastes its few points.
* The full-data fit on study data pins the ν length-scale at ~0 (St: 0, cl_max: 0, cl_rms: 0 in unit-cube units) and the cy length-scale at 0.006–0.055: the optimiser treats the cliff as noise and the ridge variable Re = f(U_max, ν) through an ARD
  that is not rotation-aware. On clean data the length-scales are well behaved (U_max 1.8–2.6, ν 0.002–0.003, cy 0.22–1.5: ν is still tiny, i.e. the GP is again using ν as the Re proxy; harmless here).
* So the surrogate setup is **fragile, not wrong**. It cannot be blamed for the Q2 collapse, because every variant reaches ≥ 0.997 once the data are clean.

## 5. How much each Q2 recovers when the cause is corrected

Copy of the study script `diagnostics/run_unsteady_study_corrected.py` (diff vs `scripts/run_unsteady_study.py`: output dirs redirected under `diagnostics/`; `CAMPAIGN_T_END 6.0 → 10.0`, `CAMPAIGN_T_STATS 4.0 → 8.0`; nothing else).
Driver `run_corrected_driver.py` runs the copy's campaign (28 runs, 28/28 OK and `is_shedding`) and the same scalar GP/PCE 5-fold CV as the original (Matérn-5/2, ridge PCE deg 3).

| QoI | GP Q2 study | **GP Q2 corrected** | GP NRMSE corrected | PCE Q2 study | PCE Q2 corrected |
|---|---|---|---|---|---|
| delta_p_half_period | 0.99988 | **1.00000** | 0.12 % | 0.99921 | 1.00000 |
| delta_p_mean | 0.99952 | **1.00000** | 0.12 % | 0.99604 | 1.00000 |
| cd_max | 0.97822 | **0.99999** | 0.34 % | 0.83498 | 0.99994 |
| cd_mean | 0.94899 | **0.99999** | 0.28 % | 0.69081 | 0.99999 |
| strouhal | 0.76626 | **0.99990** | 0.98 % | −0.60270 | 0.99976 |
| cl_max | 0.28716 | **0.99920** | 2.83 % | −3.04420 | 0.99966 |
| cl_rms | 0.06915 | **0.99887** | 3.36 % | −4.98244 | 0.99972 |

Cost: runs are 10 s instead of 6 s of simulated time (+~65 %); this was a 4-worker, ~5 min campaign.
The earlier statement in the doc that PCE degree 3 "requires larger N" and that lift is limited by "coarse wake-resolution noise" is not borne out: the PCE is equally fine on clean data.

## 6. Proposed fix (not applied)

1. **Study settings (minimum):** `CAMPAIGN_T_END = 10`, `CAMPAIGN_T_STATS = 8` (same for the fine/truth runs and the probes). This fixes this design (max saturation time 7.4 s) but has little margin:
   the box includes `cy = 0.205` and Re down to 66.7, where saturation time is unbounded (§3 Step 2: no shedding at t = 30 s at Re 70, cy = 0.205), so any run near that line can still fail silently.
2. **Delivered code (robust):** in `compute_phase_independent_outputs` / `run_periodic_case`
   * add a saturation test (e.g. relative change of consecutive C_L peaks or window RMS over the last 3 periods < 1 %) and return it as a QoI/flag (`is_saturated`), with a status that is **not** `OK` (or NaN QoIs) when it fails, rather than a silent half-grown value or a 0-valued "not shedding";
   * either extend the run adaptively until the flag is true (cap with a maximum `t_end`), or seed the instability (small initial transverse perturbation / `inflow_asymmetry`, or restart from a saturated state at a nearby parameter) so that the onset time stops diverging at `cy = H/2`;
   * make the statistics window start explicit (`t_a ≥ t_stats_start` as a hard bound) instead of "last 3 periods before `t_end`".
3. **Study hygiene:** record `t_sat`/`is_saturated` per sample in the summary; exclude (or rerun) unsaturated samples rather than feeding them to the GP; apply the same correction to the field surrogates (see "untested"); document that the `cy` range straddles the symmetry line.
4. **Surrogate (optional, robustness):** fit on `(Re, cy)` (or `log Re`) instead of `(U_max, ν, cy)` for non-dimensional QoIs; it is free and was the most effective surrogate-side change on faulty data.
5. **Mesh (separate issue):** campaign-mesh lift is 17–30 % low and its Re-slope 3× too small; calibration on lift should use `fine`, or the study should add a discrepancy term. Use a smaller dt for the fine mesh at U_max ≳ 1.7 (the study's fine dt diverged at U_max = 1.8).

## 7. What remains untested

* **Field surrogates** (`u_mean`, `tke_2d`, `u_harm1_amp`, `u_phase0`, `u_final`) use the same last-3-periods window on the same unsaturated runs; I did not recompute them, so their reported Q2 (0.92–0.998) may also be affected.
* **Sobol indices, Morris, calibration (Laplace / MCMC) and the 4 fine-mesh truths** were not rerun; they were computed from the affected surrogates. In particular the reported `cy` insignificance and the exclusion of lift from calibration (justified by mesh bias) should be revisited.
* The corrected study uses t_end 10 with only 0.6 s margin for #12 (saturates at 7.4 s vs window 8–10 s). Behaviour at the worst corner of the box (Re ≈ 67, `cy ≈ 0.205`) was not simulated to saturation (it did not saturate within 30 s at Re 70).
* The seeding/adaptive-length fix itself was **not** implemented or tested (e.g. effect of `inflow_asymmetry` on the limit-cycle values).
* Fine mesh: only 4 points, one dt; Re-dependence of the fine-mesh onset and the fine-mesh Re ≥ 120 divergence were not explored. A full fine-mesh study (and whether `fine` itself is converged vs `verify`) was not done.
* The learning-curve results (N = 10, 16, 22) and the 5-fold split dependence (other seeds) were not checked; with the corrected data every config I tried gives Q2 ≥ 0.997, so I do not expect a different conclusion.
* The cause of the *exact* onset law (growth rate σ ≈ 2.1 s⁻¹ fit) is an empirical fit of the C_L envelope at Re 100, not a linear-stability computation.

## 8. Files

| file | content |
|---|---|
| `common.py`, `q2tools.py`, `stats_alt.py`, `meshq.py` | helpers (resumable runner with history saving, GP Q2, alternative estimators, mesh quality) |
| `step0_campaign.py`, `step0_q2.py`, `look0.py` | Step 0 reproduction + plots |
| `step12_sweeps.py`, `analysis_sweeps.py`, `step_compare_long.py` | Steps 1, 2 and study-vs-converged overlays |
| `step3_batches.py` (stages A–F) | all long / dt / fine runs |
| `step3a_window.py`, `step3a_attribution.py`, `step3b_freq.py`, `step3c_dt.py`, `step3d_fine.py`, `step3e_morph.py`, `step3f_synthetic.py`, `step3g_surrogate.py`, `step3g2_converged.py`, `check_steady_D.py` | hypothesis tests |
| `run_unsteady_study_corrected.py`, `run_corrected_driver.py` | corrected copy of the study + driver |
| `fig_*.png` | `fig_step_Re_sweep`, `fig_step_cy_sweep`, `fig_step2_meshquality`, `fig_step0_*`, `fig_step3a_saturation`, `fig_q2_vs_window`, `fig_sweeps_vs_converged`, `fig_onset_model`, `fig_step3e_cy_long` |
| `data/*.out`, `data/*.json`, `data/*.log`, `data/*.pkl` | raw outputs (pickles = full histories) |
