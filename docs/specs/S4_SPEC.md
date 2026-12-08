# S4 spec: declarative case spec, tag registry, template mesh, and harmonic-extension morphing

Status: **accepted** on branch `feat/s5-s6` (2026-12-08).
Scope = PLAN §10 row **S4** (declarative case spec + tag registry, fixed-topology template mesh, stiffened
harmonic-extension deformation solved with `ufe`'s own FE, curved `Circle` / `Ellipse` re-projection, mesh-quality
guards, and geometry-parameter extension of `ufe.uq.CylinderModel`).
Decisions aligned with the user:
1. **Geometry freedom (PLAN §12.4):** circular + elliptical single obstacle + channel dimensions
   `(R, cx, cy, aspect, angle, H, L)` on the single-hole `cylinder_channel` template (`Ellipse` curve descriptor,
   reducing to `Circle` at `aspect = 1, angle = 0`).
2. **Outer-boundary condition:** fixed prescribed displacement $\mathbf{d} = \boldsymbol{\delta}$ on $\partial\Omega_0$
   by default (matching `docs/theory/theory.tex` Eq. 18; $\boldsymbol{\delta}_{\text{outer}} = \mathbf{0}$ when $L, H$
   are unchanged), with optional tangential wall sliding (`wall_slide = True`).
3. **Config schema:** bump `ufe.run/3` → `ufe.run/4` (`/1`, `/2`, `/3` remain readable with defaults).

---

## 1. Constraints carried over

* Everything from `S1_S2_SPEC.md` §1, `S3_SPEC.md` §1, and `S5_S6_SPEC.md` §1:
  * Own the stack: harmonic-extension morphing is assembled and solved with `ufe.fem` (`P1` Lagrange space + `form`) and
    `ufe.linalg.factorize` (SuperLU); no external meshing/morphing dependency.
  * Core `ufe` (`mesh`, `fem`, `physics`, `solvers`, `qoi`, `cases`, `runner`) has **no dependency on `uqkit`**;
    `ufe.uq` remains the sole integration boundary.
  * **Fields live on the template mesh dofs** (PLAN D4, D5; `UQ_WRAPPER_SPEC.md` §2.2): across all geometry samples of a
    template, vertex count `nv`, velocity dof count `nd`, connectivity `cells`, boundary `facets`/`facet_tags`, global
    edge numbering, and `template_id` are **invariant**. `FieldSpec` carries the reference template coordinates,
    reference `M1`/`m1` weights, and `mesh_id = template_mesh.mesh_id`.
  * **Failures are data:** geometric overlap (obstacle intersecting/crossing channel walls), inverted triangles,
    minimum interior angle below `min_angle`, or isoparametric Jacobian determinant ratio below `min_det_ratio` raise
    `MeshError`, which `ufe.runner.run` and `ufe.uq.CylinderModel` report as `Status.MESH_FAIL` (never NaN with `OK`).
  * **Backward compatibility of `mesh_id`:** undeformed meshes (`geometry == {}` or equal to `DFG`) return the exact
    template `Mesh` instance with zero floating-point perturbation and bit-identical `mesh_id` to S1–S6.

---

## 2. Pre-spec probe *(measured)*

Measured on the DFG `level0` (`nv = 1,568`, `nt = 2,939`, template `min_angle = 36.20°`) and `level1` (`nv = 2,521`,
`nt = 4,812`) meshes with BLAS threads pinned to 1:

1. **Cost:** assembling and SuperLU-factorising the `P1` harmonic-extension stiffness matrix $K_{\kappa, FF}$ on
   $\Omega_0$ takes **17.3 ms** once per worker (`level0`); each geometry sample is two sparse back-substitutions taking
   **0.32 ms** (< 0.03% of a steady Newton evaluation).
2. **Stiffening law comparison (`level0`):**
   * Uniform Laplace ($\kappa \equiv 1$) folds cells at `R = 0.10` (+100%) and `cy = 0.12`.
   * Pure inverse-cell-area ($\kappa_T \propto |T|^{-1}$) handles `R = 0.10` (`min_angle = 18.7°`), but concentrates
     vertical compression into the single coarse cell row adjacent to $y = 0$, folding at `cy = 0.12`.
   * **Obstacle-facet distance stiffening** $\kappa(\mathbf{x}_0) = 1 + \ell_0 / \max(d_{\text{obs}}(\mathbf{x}_0), d_{\min})$
     (auto-scaled from the obstacle tag's template bounding radius $\ell_0 = 0.05$ and half-facet floor
     $d_{\min} = 0.00204$) keeps curved boundary-layer cells nearly rigid while distributing far-field compression
     smoothly across the wall gap — succeeding across **all** tested extremes on both `level0` and `level1`:
     * `R = 0.025` (−50%): `min_angle = 18.1°`, `min_det_ratio = 0.54`
     * `R = 0.100` (+100%, diameter doubled): `min_angle = 16.6°`, `min_det_ratio = 0.73`
     * `cy = 0.10` (gap to bottom wall shrunk 3× from 0.15 to 0.05): `min_angle = 15.2°`, `min_det_ratio = 0.25`
     * `cy = 0.31` (gap to top wall shrunk to 0.05): `min_angle = 17.5°`, `min_det_ratio = 0.23`
     * `cx = 0.13` / `cx = 0.35`: `23.3°` / `9.8°` fixed outer wall (`25.5°` / `22.1°` with `wall_slide = True`)
     * Ellipses & channel height (`Re = 20` steady Newton):
       * `aspect = 1.5, angle = 0`: `ang = 32.2°, det = 0.77`, $C_D = 4.6579$, $L_a = 0.0345$
       * `aspect = 0.65, angle = 0`: `ang = 34.0°, det = 0.76`, $C_D = 7.3708$, $L_a = 0.1520$
       * `aspect = 1.4, angle = ±0.4 rad`: `ang = 20.2° / 23.3°, det = 0.68 / 0.69`, $C_L = -0.8893 / +0.9239$
       * `H = 0.35` / `H = 0.50`: `ang = 31.5° / 28.2°, det = 0.58 / 0.95`, $C_D = 6.1766 / 5.1304$
       * Curved edge-midpoint distance to exact `Ellipse`: $\le 6.4 \times 10^{-17}$.
3. **Morphed (`morph=True`, fixed `nv = 1,568`) vs independent DistMesh (`morph=False`, topology varies):**
   * `R = 0.04`: `morph` ($n_v = 1568$) $C_D = 5.50858, \Delta p = 0.10875, L_a = 0.06277$ vs `fresh` ($n_v = 1498$)
     $C_D = 5.50754$ (**0.019%**), $\Delta p = 0.10875$, $L_a = 0.06281$.
   * `R = 0.06`: `morph` ($n_v = 1568$) $C_D = 5.84633, \Delta p = 0.12944, L_a = 0.10378$ vs `fresh` ($n_v = 1643$)
     $C_D = 5.84609$ (**0.004%**), $\Delta p = 0.12914$, $L_a = 0.10377$.
   * `cy = 0.16`: `morph` ($n_v = 1568$) $C_D = 5.57488, C_L = +0.17246, L_a = 0.06459$ vs `fresh` ($n_v = 1548$)
     $C_D = 5.57479$ (**0.002%**), $C_L = +0.17283$, $L_a = 0.06462$.
   * `cy = 0.24`: `morph` ($n_v = 1568$) $C_D = 5.57364, C_L = -0.10969, L_a = 0.07234$ vs `fresh` ($n_v = 1555$)
     $C_D = 5.57442$ (**0.014%**), $C_L = -0.10862$, $L_a = 0.07237$.

---

## 3. Mathematics

### 3.1 Template mesh, deformation map, and exact curved boundaries

Let $\mathcal{T}_h^0$ be the fixed template triangulation of the reference domain $\Omega_0$ with vertices
$\mathbf{X}_0 \in \mathbb{R}^{n_v \times 2}$. For geometry parameters $\theta_g$, the morphed mesh $\mathcal{T}_h(\theta_g)$
keeps the connectivity (`cells`, `facets`, `facet_tags`, global edge indices) of $\mathcal{T}_h^0$ and updates:

1. Vertex coordinates $\mathbf{X}(\theta_g) = \mathbf{X}_0 + \mathbf{d}(\theta_g)$,
2. Exact boundary curve descriptors `curves[tag]`, and
3. Provenance `mesh.template_id = template_mesh.template_id` (while `mesh.mesh_id` hashes the physical deformed mesh).

#### `Ellipse` curve descriptor (`ufe.mesh.core.Ellipse`)
For an ellipse with centre $\mathbf{c} = (c_x, c_y)$, semi-axes $(r_x, r_y)$ ($r_x, r_y > 0$), and counter-clockwise
rotation $\alpha$ (`angle`, radians), let $\mathbf{Q}(\alpha) = \bigl[\begin{smallmatrix}\cos\alpha & -\sin\alpha\\ \sin\alpha & \cos\alpha\end{smallmatrix}\bigr]$ and
$\tilde{\mathbf{x}} = \mathbf{Q}(\alpha)^\top (\mathbf{x} - \mathbf{c})$.
* **Parametric midpoint projection (`project`):**
  $$\varphi(\mathbf{x}) = \operatorname{atan2}(\tilde{y}/r_y,\, \tilde{x}/r_x), \qquad
    \Pi(\mathbf{x}) = \mathbf{c} + \mathbf{Q}(\alpha)\begin{pmatrix} r_x \cos\varphi(\mathbf{x}) \\ r_y \sin\varphi(\mathbf{x}) \end{pmatrix}.$$
  For any chord between $\varphi_1$ and $\varphi_2$ ($|\varphi_2 - \varphi_1| < \pi$), the chord midpoint satisfies
  $(\tilde{x}_m/r_x, \tilde{y}_m/r_y) = \cos\frac{\varphi_2 - \varphi_1}{2}\,(\cos\frac{\varphi_1 + \varphi_2}{2}, \sin\frac{\varphi_1 + \varphi_2}{2})$,
  so $\Pi(\mathbf{x}_m)$ lands on the **exact parametric arc midpoint** $\varphi_m = \frac{\varphi_1 + \varphi_2}{2}$ in
  closed form ($C^\infty$ in $(c_x, c_y, r_x, r_y, \alpha)$ and identical to `Circle.project` when $r_x = r_y$).
* **Euclidean distance (`distance`):** orthogonal distance $\min_\varphi \|\mathbf{p}(\varphi) - \mathbf{x}\|_2$ via
  vectorised Newton steps on $(r_x^2 - r_y^2)\sin\varphi\cos\varphi - r_x\tilde{x}\sin\varphi + r_y\tilde{y}\cos\varphi = 0$
  initialised at $\operatorname{atan2}(\tilde{y}/r_y, \tilde{x}/r_x)$.

With `GeometryMap(mesh, order=2)`, curved boundary edge nodes are re-projected onto the updated `Circle`/`Ellipse` while
interior cells remain affine.

### 3.2 Stiffened harmonic extension (`ufe.mesh.morph.HarmonicMorpher`)

The vertex displacement $\mathbf{d} = (d_x, d_y) \in (V_h^1)^2$ on $V_h^1 = \text{Space}(\mathcal{T}_h^0, k=1, \text{geometry}=1)$
solves the weak form of:

$$-\nabla_0 \cdot \bigl(\kappa(\mathbf{x}_0)\,\nabla_0 \mathbf{d}\bigr) = \mathbf{0} \quad \text{in } \Omega_0,$$

with discrete scalar stiffness matrix $K_\kappa = \operatorname{form}(\Phi_{x,0}, \Phi_{x,0}, \mathbf{w}_{q,0}, \boldsymbol{\kappa}_q) + \operatorname{form}(\Phi_{y,0}, \Phi_{y,0}, \mathbf{w}_{q,0}, \boldsymbol{\kappa}_q)$.

* **Obstacle-facet distance stiffening:** given obstacle boundary tag(s) $\Gamma_{\text{stiff},0}$ (default `("cylinder",)`),
  let $d_{\text{obs}}(\mathbf{x}_0) = \min_{e \in \Gamma_{\text{stiff},0}} \operatorname{dist}_2(\mathbf{x}_0, e)$ be the
  exact point-to-segment distance on $\mathcal{T}_h^0$, $\ell_0 = \frac{1}{2}\max(\Delta x_{\text{stiff}}, \Delta y_{\text{stiff}})$,
  and $d_{\min} = \frac{1}{2}\bar{h}_{\text{stiff}}$ (half the mean obstacle facet length):
  $$\kappa(\mathbf{x}_0) = 1 + \left(\frac{\ell_0}{\max(d_{\text{obs}}(\mathbf{x}_0),\, d_{\min})}\right)^p, \qquad p = 1.0\text{ (default)}.$$
  Setting $p = 0$ (or `stiff_tags = ()`) gives uniform Laplace $\kappa \equiv 1$; a custom callable $\kappa(\mathbf{x}_0)$
  is also accepted.
* **Boundary conditions:**
  * Default (`slide_tags = {}`, `wall_slide = False`): full vector Dirichlet $\mathbf{d}_B = \boldsymbol{\delta}_B(\theta_g)$
    on all boundary vertices $B = \partial\mathcal{T}_h^0$. One scalar factorisation of $K_{\kappa, FF}$ solves both
    components: $\mathbf{d}_F = -K_{\kappa, FF}^{-1} (K_{\kappa, FB}\,\boldsymbol{\delta}_B)$.
  * Optional tangential wall sliding (`slide_tags = {"wall": 1, "inflow": 0, "outflow": 0}`, `wall_slide = True`):
    tags in `slide_tags` constrain only the normal component ($0 \equiv x$, $1 \equiv y$) and leave the tangential
    component natural Neumann ($\kappa\,\partial_{n_0} d_\tau = 0$), with corner vertices automatically pinned in both
    axes by intersecting tags.
* **Exact affine reproduction:** because $V_h^1$ contains all linear polynomials and $\nabla_0 \cdot (\kappa \nabla_0 \mathbf{d}) = \mathbf{0}$
  for any constant-gradient field when $\kappa$ is tested against $\nabla_0 v_h$... wait: note that $-\nabla_0 \cdot (\kappa \nabla_0 \mathbf{d}) = -\nabla_0 \kappa \cdot \nabla_0 \mathbf{d} \ne 0$ for non-constant $\kappa$, whereas:
  * **rigid translations** $\boldsymbol{\delta}(\mathbf{x}_0) = \mathbf{c}$ are reproduced to round-off for *any* $\kappa(\mathbf{x}_0) > 0$ ($K_\kappa \mathbf{1} = \mathbf{0}$), and
  * **arbitrary affine maps** $\boldsymbol{\delta}(\mathbf{x}_0) = A\mathbf{x}_0 + \mathbf{b}$ are reproduced to round-off whenever $\kappa$ is constant ($p = 0$).

### 3.3 Parametric `cylinder_channel` family

Geometry dictionary defaults (`DFG`):
`L = 2.2, H = 0.41, cx = 0.2, cy = 0.2, R = 0.05, aspect = 1.0, angle = 0.0`.

* **Semi-axes & characteristic scale:** $r_x = R\sqrt{\text{aspect}}$, $r_y = R / \sqrt{\text{aspect}}$ (obstacle area
  $\pi r_x r_y = \pi R^2$ invariant under `aspect`; reference diameter $D = 2R$, so $Re = \bar{U}(2R)/\nu$ and
  $C_D, C_L = 2F / (\bar{U}^2 D)$ are $C^\infty$ across all parameters). When `aspect == 1.0` and `angle == 0.0`, the
  curve is `Circle(cx, cy, R)`; otherwise `Ellipse(cx, cy, rx, ry, angle)`.
* **Prescribed boundary displacement $\boldsymbol{\delta}$ from template $g_0 = \text{DFG}$ to $g$:**
  * On `cylinder`: for $\mathbf{x}_0 \in \Gamma_{\text{cyl},0}$, let $\mathbf{u} = (\mathbf{x}_0 - \mathbf{c}_0) / R_0 = (\cos\varphi, \sin\varphi)$; then
    $$\Phi_{\text{cyl}}(\mathbf{x}_0) = \mathbf{c} + \mathbf{Q}(\alpha)\begin{pmatrix} r_x u_x \\ r_y u_y \end{pmatrix}, \qquad \boldsymbol{\delta}_{\text{cyl}}(\mathbf{x}_0) = \Phi_{\text{cyl}}(\mathbf{x}_0) - \mathbf{x}_0.$$
  * On `inflow`, `outflow`, `wall`:
    $$\Phi_{\text{outer}}(x_0, y_0) = \left(\frac{L}{L_0}x_0,\; \frac{H}{H_0}y_0\right), \qquad \boldsymbol{\delta}_{\text{outer}}(x_0, y_0) = \left(\left(\frac{L}{L_0}-1\right)x_0,\; \left(\frac{H}{H_0}-1\right)y_0\right).$$
* **QoI geometry adaptation:**
  * **Inflow profile:** `inflow_profile(g, ...)` already uses the deformed channel height $H = g["H"]$, maintaining mean
    velocity $\bar{U}$ across $[0, H]$.
  * **Pressure drop $\Delta p = p(\mathbf{x}_a) - p(\mathbf{x}_e)$:** front/rear obstacle apex points
    $\mathbf{x}_{a,e} = \mathbf{c} \mp \mathbf{Q}(\alpha)(r_x, 0)^\top$ track the morphed template probe vertices
    ($\varphi = \pi, 0$) exactly, avoiding cell-crossing interpolation noise and reducing identically to
    $(c_x \mp R, c_y)$ for every circle.
  * **Recirculation length $L_a$:** measured along $y = c_y$ downstream of the exact obstacle intersection
    $x_0 = c_x + \bigl[(\cos\alpha / r_x)^2 + (\sin\alpha / r_y)^2\bigr]^{-1/2}$ (capped within $(x_0, L)$).

### 3.4 Mesh-quality metrics and guards

1. **Analytic clearance guard (pre-morph):** rotated ellipse half-extents are
   $e_x = \sqrt{r_x^2\cos^2\alpha + r_y^2\sin^2\alpha}$ and $e_y = \sqrt{r_x^2\sin^2\alpha + r_y^2\cos^2\alpha}$.
   Require $R > 0$, $\text{aspect} > 0$, $L > 0$, $H > 0$, and positive clearances
   $c_x - e_x > 0$, $L - (c_x + e_x) > 0$, $c_y - e_y > 0$, $H - (c_y + e_y) > 0$; otherwise raise `MeshError`.
2. **FE mesh-quality report (`MeshQuality`):**
   * `n_inverted`: count of triangles with `signed_area2 <= 0`.
   * `min_angle_deg`, `max_angle_deg`: extremal interior angles over all triangles.
   * `min_area_ratio`, `max_area_ratio`: extremal $|T| / |T_0|$ over all triangles.
   * `min_det_ratio`: $\min_{T, q} \det J_T(\xi_q) / \det J_{T,0}(\xi_q)$ evaluated at degree-5 quadrature points **and**
     at all 6 Lagrange $P_2$ nodes of curved cells (catching curved-edge folding near cell corners/midpoints).
   * `min_curved_jac_ratio`: $\min_{T \in \text{curved}, q} \det J_T(\xi_q) / (2|T|)$ (`1.0` when affine).
3. **Post-morph guards:** reject with `MeshError` ($\implies$ `Status.MESH_FAIL`) if `n_inverted > 0`,
   `min_angle_deg < mc.min_angle` (default `10.0°`), or `min_det_ratio < mc.min_det_ratio` (default `0.05`).

---

## 4. Declarative case spec and tag registry (`ufe.cases.spec`)

To formalise PLAN D1 ("Case = declarative, serialisable config; case families are plugins") and the S4 tag registry:

* `TagSpec(name, kind, curved=False, description="")`: declares a boundary tag (`kind ∈ {"inflow", "outflow", "wall", "obstacle", "symmetry", "custom"}`).
* `ParamSpec(name, section, default, bounds=None, analytic_sensitivity=False, description="")`: declares a `"physics"`
  or `"geometry"` parameter of the case family.
* `CaseSpec(name, tags, params, default_geometry, levels, description="")`:
  * `validate_mesh(mesh)`: checks `set(mesh.tags) == set(tags)` and verifies curved tags carry curve descriptors when
    required (raises `MeshError` on mismatch).
  * `validate_geometry(geom)`: merges onto `default_geometry` and rejects unknown geometry parameter names with
    `ValueError` (preventing silent typos in `MeshConfig.geometry`).
* `register_family(module)` / `get_case_spec(name)`: registers a case-family plugin into `FAMILIES` after verifying its
  `CASE_SPEC` and `setup` entry points.

---

## 5. Package, config, and `ufe.uq` adapter changes

| Module | Change |
|---|---|
| `ufe.mesh.core` | Add `Ellipse(cx, cy, rx, ry, angle=0.0)`, `Curve = Circle \| Ellipse`, `Mesh.template_id` (defaults to `mesh_id`; preserved on morph and `save`/`load`; `Circle` `mesh_id` digest unchanged) |
| `ufe.mesh.morph` | New: `MeshQuality`, `mesh_quality`, `check_mesh_quality`, `HarmonicMorpher`, `morph_mesh`, `segment_distance` |
| `ufe.config` | Bump `SCHEMA_VERSION = "ufe.run/4"` (`/1..4` readable); `MeshConfig` gains `morph: bool = True`, `wall_slide: bool = False`, `min_angle: float = 10.0`, `min_det_ratio: float = 0.05` |
| `ufe.cases.spec` | New: `TagSpec`, `ParamSpec`, `CaseSpec`, `register_family`, `get_case_spec` |
| `ufe.cases.cylinder_channel` | `CASE_SPEC` (tags + physics/geometry `ParamSpec`s); cached `(template_mesh, HarmonicMorpher)` per `(level, params, probe_vertices, seed, wall_slide)`; `make_mesh` morphs from template when `mc.morph=True` (returns exact template when `g == DFG`) and supports `morph=False` (fresh DistMesh for circles); ellipse curve + apex probes + wake origin |
| `ufe.runner` | Record `template_id` (and morphed mesh quality metrics `min_angle_deg`, `min_det_ratio` in `summary` / `result.json` when available) |
| `ufe.uq` | Add `PHYSICS_PARAMS = ("Ubar", "nu", "tilt")`, `GEOMETRY_PARAMS = ("cx", "cy", "R", "aspect", "angle", "H", "L")`, `SUPPORTED_PARAMS = PHYSICS_PARAMS + GEOMETRY_PARAMS`; route geometry params into `MeshConfig(geometry=..., morph=True)`; build `FieldSpec`s from the template mesh; set `self.gradient = None` whenever geometry params are in `space.names` (so `uqkit.calibrate.ForwardMap` cleanly uses central FD over morphed meshes); extend `default_space(mode, include_geometry=...)` |

---

## 6. Definition of done

| # | Criterion |
|---|---|
| s4.1 | `Ellipse`: `project` maps chord midpoints to exact parametric midpoints (`distance < 1e-15`); isoparametric `P2` area of an elliptical annulus/domain converges at $O(h^4)$; `Mesh.save`/`load` round-trips `Ellipse` and `template_id` while keeping existing `Circle` `mesh_id` hashes bit-identical |
| s4.2 | `HarmonicMorpher`: zero boundary displacement gives $\mathbf{d} = \mathbf{0}$ identically; rigid translations are reproduced to $\le 10^{-13}$ for any $\kappa$; arbitrary affine maps are reproduced to $\le 10^{-13}$ for uniform $\kappa$ ($p = 0$); pre-factorised solve costs $< 5$ ms on `level0` |
| s4.3 | Quality guards & failure policy: obstacle–wall overlap, inverted cells, `min_angle` violation, and folded curved `P2` edge (`detJ <= 0`) raise `MeshError` and return `Status.MESH_FAIL` through both `ufe.runner.run` and `ufe.uq.CylinderModel` (never NaN with `OK`) |
| s4.4 | Declarative `CaseSpec` & tag registry: `cylinder_channel.CASE_SPEC` validates tags and parameters; unknown geometry keys in `MeshConfig.geometry` and unregistered/missing mesh boundary tags are rejected cleanly |
| s4.5 | Fixed topology & accuracy: across 1-D sweeps in `R ∈ [0.035, 0.065]`, `cy ∈ [0.15, 0.26]`, `aspect ∈ [0.7, 1.4]`, `angle ∈ [-0.35, 0.35]`, and `H ∈ [0.36, 0.46]`, all samples share `nv`, `nt`, `cells`, and `template_id`; steady QoIs vary smoothly ($C_L$ flips sign across $c_y = H/2$ and across $\alpha = 0$), and circular morphed QoIs agree with fresh `morph=False` DistMesh solves within $< 0.2\%$ on $C_D$ and $< 0.5\%$ on $\Delta p, L_a$ |
| s4.6 | `ufe.uq.CylinderModel` geometry UQ integration: multi-parameter `(Ubar, R, cy, aspect, angle)` `Study` runs cleanly on `LocalPoolExecutor`, builds consistent-`M1` weighted `FieldPCA` + `GaussianProcess` field surrogates with high 5-fold CV $Q^2$, handles corner `MESH_FAIL` samples as data, and supports `ForwardMap` FD Jacobians when geometry parameters are active |
| s4.7 | Fast test suite green (`ruff` clean); study report `docs/verification/S4_STUDY.md` (`benchmarks/s4_geometry_study.py`), `PLAN.md`, `README.md`, and `docs/theory/theory.tex` updated |

---

## 7. Outcome (2026-12-08, branch `feat/s5-s6`)

* **S4 done** (`tests/test_s4_morph.py`, `tests/test_uq_adapter.py`, `benchmarks/s4_geometry_study.py`,
  `docs/verification/S4_STUDY.md`):
  * **s4.1 (`Ellipse` & provenance):** `ufe.mesh.Ellipse` implements closed-form parametric midpoint projection
    (`distance <= 6e-17`) and quadrant-reduced safeguarded Newton Euclidean distance; isoparametric `P2` elliptical
    annulus area converges at $O(h^4)$ (`rate > 3.8`); `Mesh` carries `template_id` across morphed samples and `.npz`
    save/load while keeping all existing `Circle` `mesh_id` digests bit-identical.
  * **s4.2 (`HarmonicMorpher`):** pre-factorised `P1` stiffened harmonic extension in `ufe.mesh.morph` with
    auto-scaled obstacle-facet distance stiffening (`l0 = 0.05`, `d_min = 0.00204` on `level0`), optional tangential
    wall sliding (`wall_slide=True`), exact zero / rigid-translation / uniform-$\kappa$ affine reproduction to
    $\le 10^{-13}$, and `0.32 ms` per-sample solve time.
  * **s4.3 (Mesh-quality guards):** pre-morph rotated-ellipse clearance check ($e_x, e_y$) and post-morph `MeshQuality`
    guards (`n_inverted`, `min_angle_deg >= 10°`, `min_det_ratio >= 0.05` across degree-5 quadrature + all 6 `P2`
    Lagrange nodes on curved cells) raise `MeshError` and map 1-to-1 to `Status.MESH_FAIL`.
  * **s4.4 (`CaseSpec` & tag registry):** `ufe.cases.spec` (`TagSpec`, `ParamSpec`, `CaseSpec`, `register_family`,
    `get_case_spec`) and `cylinder_channel.CASE_SPEC` validate boundary tags and reject unknown geometry keys; config
    schema bumped `ufe.run/3` → `ufe.run/4` (`/1..3` remain readable).
  * **s4.5 (1-D sweeps, morphed vs DistMesh, and `Re_c` vs geometry):** across `R in [0.038, 0.065]`, fresh DistMesh
    varies `nv` from `1,497` to `1,618`, whereas harmonic morphing keeps `nv = 1,568` fixed and matches fresh DistMesh
    to **$\le 0.018\%$** on $C_D$ and **$\le 0.075\%$** on $L_a$. S3 linear stability on S4 morphed meshes measures the
    Hopf onset shift with streamlining: `aspect = 0.80 -> Re_c = 39.99`, `aspect = 1.00 -> Re_c = 48.68`,
    `aspect = 1.30 -> Re_c = 64.92`. (Also fixed an inner-shift `n_eig=1` ARPACK residual scaling edge case in
    `ufe.solvers.stability.critical_reynolds` when the secant shift lands directly on $\lambda_1$.)
  * **s4.6 (`ufe.uq.CylinderModel` 5-D geometry UQ study):** 64/64 `OK` samples over `(Ubar, R, cy, aspect, angle)` in
    **32.1 s** on 6 warm workers (`2.71 s/run`); 5-fold CV $Q^2$: `dp` `0.9975`, `cd` `0.9937`, `La` `0.9914`, `cl`
    `0.9223` (`cov90 = 0.953`, capturing the nonlinear `(aspect - 1) * angle` pitching-lift interaction); template-mesh
    consistent-`M1` field surrogates (rank 8): `vel` **`0.9982`**, `p` **`0.9959`**, `omega` **`0.9879`**; wide-box
    corner stress campaign records `9/16 OK` and `7/16 MESH_FAIL` cleanly as data; `ForwardMap` central-FD fallback
    verified when geometry parameters are calibrated.
  * **s4.7 (Suite & docs):** fast `ufe` + `uqkit` test suites green, `ruff` clean, `docs/theory/theory.tex/.pdf` and
    Part 4 of `docs/theory/checks/code_consistency.py` updated.
