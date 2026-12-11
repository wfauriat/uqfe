# Feature Spec: NACA 4-Digit Airfoil Case Family & Spalart–Allmaras (`SA-neg`) RANS Closure

- **Target branch:** `feat/naca-sa` (branched from `main` at `ab43cce`)
- **Status:** **accepted** (2026-12-11)
- **Approved decisions (§7):**
  1. Closed sharp trailing edge ($a_4 = -0.1036$, pinned in `pfix`, NASA TMR convention).
  2. Free-slip outer channel walls ($u_y = 0$, natural $u_x$) by default, with `wall_bc="noslip"` optional.
  3. Validate `SA-neg` at moderate $Re_c = 10^4$ on isotropic DistMesh first, then add structured BL inflation strip for $Re_c = 10^5\text{–}10^6$.
  4. Execution order: land and verify **P1 (NACA laminar + morphing)** first, then build **P2 (`SA-neg`)** on top of it.

---

## 1. Constraints Carried Over

* **Own the stack:** All meshing, curve projection, variable-viscosity assembly, SA-neg residual/Jacobian, SUPG stabilization, and wall-distance computation live in `src/ufe/` using only `numpy`, `scipy`, and optional `numba`.
* **No `uqkit` in core `ufe`:** `src/ufe/uq.py` remains the sole bridge to `uqkit`.
* **Fixed-topology morphing & `template_id`:** Geometry samples of `airfoil_channel` deform one reference template mesh (NACA 0012 at $\alpha = 0^\circ$) via `HarmonicMorpher`, preserving `nv`, `nd`, `cells`, `facets`, and `template_id`.
* **Failures are data:** Non-converged RANS/Newton iterations, singular factorizations, or inverted morphed elements return explicit `Status` codes (`NO_CONVERGENCE`, `MESH_FAIL`, `CFL_BLOWUP`) with diagnostics—never `NaN` flagged `OK`.
* **Backward compatibility:**
  * Existing `cylinder_channel` runs, hashes (when `turbulence` is off/default), and tests must remain bit-identical.
  * Bump `RunConfig` schema `ufe.run/5` → `ufe.run/6` while keeping `/1`–`/5` readable with defaults.
* **Thread pinning:** All benchmarks, studies, and tests pin `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`.

---

## 2. Phased Delivery Plan on `feat/naca-sa`

| Phase | Deliverable | Gate / Verification |
|---|---|---|
| **P1 — NACA Laminar** | Generic `distmesh(...)`, `Naca4` curve, component-wise slip BCs, `airfoil_channel` case + morphing + presets (`naca0012-steady`, `naca0012-stall`) | Mesh quality across `aoa ∈ [-15°, 15°]`, `thickness ∈ [0.08, 0.18]`, `camber ∈ [0, 0.04]`; steady Newton quadratic convergence; stalled IPCS shedding; FD sensitivity check |
| **P2 — `SA-neg` Core** | `TaylorHoodOperators.stiffness_sym(nu_q)`, `ufe.physics.sa` (`SA-neg` residual, Jacobian, SUPG, wall distance), `ufe.solvers.rans` (segregated Picard + PTC + continuation), `TurbulenceConfig` (`ufe.run/6`) | MMS optimal convergence order for variable-$\nu$ NS (P2/P1) and `SA-neg` (P1/P2); Jacobian vs. central FD `< 1e-8`; laminar limit ($\chi_\infty \to 0$) recovers `SteadyNS` |
| **P3 — Verification & RANS NACA** | Turbulent channel / flat-plate log-law check; laminar & `SA-neg` NACA 0012 benchmark script (`benchmarks/naca_sa_study.py`); structured BL inflation strip (`ufe.mesh.inflate`) for high $Re_c$ | Log-law profile match; $C_L(\alpha), C_D(\alpha)$ curves vs. literature ($Re_c = 1000$ laminar, $Re_c = 10^4\text{–}10^5$ SA-neg); mesh-refinement convergence |
| **P4 — UQ & Calibration** | `AirfoilModel` in `src/ufe/uq.py` exposing geometry, physics, and SA closure constants `(cb1, cb2, sigma, kappa, cw2, cw3, cv1)` | Contract test with `uqkit`; smoke Sobol + Bayesian calibration of SA constants on synthetic finer-mesh data |

---

## 3. Part A — NACA 4-Digit Geometry, Meshing & `airfoil_channel`

### 3.1 NACA 4-Digit Parametric Definition (`ufe.mesh.core.Naca4`)

Parameters: chord $c > 0$, maximum thickness ratio $t \in (0.04, 0.30]$ (`0.12`), maximum camber $m \in [0, 0.08]$ (`0.0`), camber position $p \in (0.1, 0.9)$ (`0.4`), quarter-chord pivot $(c_x, c_y)$, and angle of attack $\alpha$ (radians, positive nose-up $\Rightarrow$ CW rotation by $\alpha$).

In normalized chord coordinates $s \in [0, 1]$:
* Closed trailing-edge thickness ($a_4 = -0.1036$):
  $y_t(s) = 5t(0.2969\sqrt{s} - 0.1260s - 0.3516s^2 + 0.2843s^3 - 0.1036s^4)$.
* Camber line $y_c(s)$ and slope $\theta(s) = \arctan(y_c'(s))$.
* Body-frame upper (+) and lower (−) surfaces shifted so quarter-chord is at $(0, 0)$:
  $x_\pm(s) = c(s - 0.25 \mp y_t(s)\sin\theta(s))$, $y_\pm(s) = c(y_c(s) \pm y_t(s)\cos\theta(s))$.
* World coordinates:
  $\mathbf{p}_\pm(s) = (c_x, c_y)^\top + R(-\alpha)(x_\pm(s), y_\pm(s))^\top$.

`Naca4` implements `.sdf(x)`, `.distance(x)`, `.project(x)` (classifying upper/lower surface in body frame, fixing LE/TE exactly), `_curve_digest_entry`, and `Mesh.save`/`load`.

### 3.2 Generic DistMesh Core (`ufe.mesh.distmesh`)

Factor `distmesh(sdf, hf, bbox, pfix, *, h0, snap_fn=None, maxit=600, seed=1, min_angle=10.0)` out of `distmesh_channel` while keeping `distmesh_channel` bit-identical. Pin the 4 outer corners, LE, and TE in `pfix`.

### 3.3 Fixed-Topology Morphing (`airfoil_channel`)

* Reference template $\mathcal{T}_h^0$: NACA 0012 (`chord=0.2, thickness=0.12, camber=0.0, camber_pos=0.4, aoa=0.0`) at `(cx=0.5, cy=0.6)` in `[0, 2.6] x [0, 1.2]`.
* Template airfoil vertices cache `(s, side)` so any target geometry maps smoothly via $\mathbf{d}_{\text{foil}} = \mathbf{p}_{\text{side}}(s; g) - \mathbf{x}_0$.
* Interior displacement solved via `HarmonicMorpher(tmpl, stiff_tags=("airfoil",), stiff_power=1.5)`.
* Free-slip outer walls (`u_y = 0`, natural `u_x`) default; `wall_bc="noslip"` optional.
* QoIs: `cd`, `cl`, `cm` (about quarter-chord), `ld`, `dp`, `St` (unsteady), and `nut_max_ratio` (RANS).

---

## 4. Part B — Variable-Viscosity NS & Spalart–Allmaras (`SA-neg`) Closure

### 4.1 Variable-Viscosity Momentum Operator (`ufe.physics.ns`)

Add `TaylorHoodOperators.stiffness_sym(nu_q)` assembling the symmetric-gradient block $\int_\Omega 2\nu_{\text{eff}} S(\mathbf{u}) : S(\mathbf{v})\,dx$ via `form(...)`. Existing constant-$\nu$ path (`nu * K2`) remains untouched when `turbulence.model == "none"`.

### 4.2 Exact `SA-neg` Equations (`ufe.physics.sa`)

NASA TMR `SA-neg` (Allmaras, Johnson & Spalart 2012, no trip term $f_{t2}=0$):
* Positive branch ($\tilde{\nu} \ge 0$): $\chi = \tilde{\nu}/\nu$, $f_{v1} = \chi^3/(\chi^3 + c_{v1}^3)$, $\nu_t = \tilde{\nu} f_{v1}$, $f_n = 1$, $f_{v2} = 1 - \chi/(1 + \chi f_{v1})$, $\bar{S} = \tilde{\nu} f_{v2} / (\kappa^2 d^2)$, Allmaras smooth $\tilde{S}$ clipping ($c_{v2}=0.7, c_{v3}=0.9$), $r = \min(\tilde{\nu}/(\tilde{S}\kappa^2 d^2), 10)$, $g = r + c_{w2}(r^6 - r)$, $f_w = g((1+c_{w3}^6)/(g^6+c_{w3}^6))^{1/6}$, $P = c_{b1}\tilde{S}\tilde{\nu}$, $D = c_{w1} f_w (\tilde{\nu}/d)^2$.
* Negative branch ($\tilde{\nu} < 0$): $\nu_t = 0$, $f_n = (c_{n1}+\chi^3)/(c_{n1}-\chi^3)$, $P = c_{b1}(1 - c_{t3})\Omega\tilde{\nu}$, $D = -c_{w1}(\tilde{\nu}/d)^2$.
* Standard constants: `cb1=0.1355, cb2=0.622, sigma=2/3, kappa=0.41, cw2=0.3, cw3=2.0, cv1=7.1, cv2=0.7, cv3=0.9, ct3=1.2, cn1=16.0, r_lim=10.0`, `cw1 = cb1/kappa**2 + (1+cb2)/sigma`.
* BCs: $\tilde{\nu}=0$ on no-slip walls/obstacle, $\tilde{\nu}=\chi_\infty\nu$ on inflow ($\chi_\infty=3$), $\partial_n\tilde{\nu}=0$ on outflow/slip walls.
* Wall distance $d(\mathbf{x})$ via `segment_distance` to no-slip wall/obstacle facets.
* P1 (default) or P2 scalar space with SUPG stabilization and exact analytic Jacobian.

### 4.3 Steady RANS Solver (`ufe.solvers.rans`)

Segregated Picard outer loop (variable-$\nu$ `SteadyNS` $\leftrightarrow$ SUPG `SA-neg` with pseudo-transient continuation SER) + natural-parameter continuation in $\nu$ fallback. Reports `Status.NO_CONVERGENCE` on failure.

### 4.4 Config Schema (`ufe.run/6`)

Add `TurbulenceConfig(model="none", chi_inf=3.0, sa_order=1, supg=True, params={})` to `RunConfig` and RANS controls to `NumericsConfig`, keeping `/1`–`/5` readable.
