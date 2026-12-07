# Toy example: flow past a cylinder in a channel (DFG benchmark geometry)

Prototype built from scratch (numpy/scipy only). Purpose: have one small, visual, physically meaningful
FE problem to exercise every layer we will later wrap in UQ. Accuracy is "benchmark-credible", not "production".

## The problem

Incompressible Navier–Stokes (density 1) on the channel Ω = (0, 2.2) × (0, 0.41) minus a disc of radius 0.05
centred at (0.2, 0.2) (D = 0.1; the cylinder is deliberately off-centre, which triggers shedding without noise):

    ∂u/∂t + (u·∇)u − ν ∇²u + ∇p = 0,    ∇·u = 0          ν = 1e-3

| Boundary | Condition |
|---|---|
| inflow x = 0 | parabolic profile `u = (4 U_m y (H−y)/H², 0)`, `U_m = 1.5 Ū` (smooth ramp-up over t ∈ [0, 0.5]) |
| walls y = 0, H and cylinder | no-slip |
| outflow x = 2.2 | "do-nothing": `ν ∂u/∂n − p n = 0`, i.e. p = 0 weakly |

Reynolds number `Re = Ū D / ν`. Two cases:

| Case | Ū | Re | Regime |
|---|---|---|---|
| `steady` (DFG 2D-1) | 0.2 | 20 | steady, symmetric recirculation bubble |
| `re100` (DFG 2D-2) | 1.0 | 100 | periodic von Kármán street, St ≈ 0.3 |

Quantities of interest: drag/lift coefficients `C = 2F/(Ū² D)`, pressure drop `Δp = p(0.15,0.2) − p(0.25,0.2)`,
Strouhal number `St = f D / Ū` (from lift zero-crossings), plus the full fields (u, v, p, vorticity) on the mesh.

## Mathematics / numerics in one page

* **Mesh** (`mesh.py`): force-equilibrium (DistMesh-style, Persson–Strang) triangulation driven by a size function
  `h(x)`: fine at the cylinder wall (0.004), growing away from it, plus a refined wake corridor. Min angle ≈ 34°.
  The cylinder is a polygon (straight chords): P1 geometry error, see limitations.
* **Spaces** (`fem.py`): Taylor–Hood **P2 velocity / P1 pressure** (inf–sup stable, no stabilisation parameters).
  P2 dofs = vertices + edge midpoints; P1 dofs = vertices (same numbering as the first P2 dofs).
* **Assembly**: every operator is `Q₁ᵀ W Q₂` where `Q` are sparse "evaluate basis (or gradient) at quadrature points"
  matrices and `W = diag(area × weight)`; 7-point degree-5 rule, exact for the P2 convective integrand.
  The same `Q` matrices evaluate the nonlinear convective term at run time with a handful of sparse mat-vecs.
* **Time integration** (`ns.py`): incremental pressure-correction (IPCS) fractional step, Crank–Nicolson diffusion,
  Adams–Bashforth-2 convection (fully explicit), natural outflow:
  1. tentative velocity: `M(u*−uⁿ)/dt + N_AB2 + ν/2 K(u*+uⁿ) = Dᵀpⁿ`
  2. pressure increment: `K_p φ = −(1/dt) D u*`, φ = 0 on outflow
  3. projection: `M(uⁿ⁺¹−u*) = −dt G φ`, `pⁿ⁺¹ = pⁿ + φ`

  All matrices are constant → **factorised once** (SuperLU, COLAMD); a step = 2 velocity back-solves (2 RHS),
  1 pressure back-solve, 1 mass back-solve, ~10 sparse mat-vecs.
* **Forces**: variational (residual) method — sum of the momentum residual over the cylinder dofs. No stress integration,
  no boundary-normal estimation.
* **Cost**: see below. The only constraint on dt is the explicit-convection CFL limit.

## Results

Reference values are quoted from memory of Schäfer & Turek (1996) — to be re-checked against the paper.

**Steady Re = 20** (2,936 triangles, 12 k velocity dofs, 4 ms/step, 30 s of wall time):

| | this code | DFG 2D-1 reference |
|---|---|---|
| C_D | 5.5751 | 5.5795 |
| C_L | 0.01050 | 0.01062 |
| Δp | 0.11704 | 0.11752 |

**Unsteady Re = 100**, t ∈ [4.5, 8]:

| | level 0 (2,936 tri, dt 5e-4) | level 1 (4,811 tri, dt 3.5e-4) | DFG 2D-2 band |
|---|---|---|---|
| St | 0.2989 | 0.3005 | 0.295 – 0.305 |
| C_D,max | 3.2297 | 3.2264 | 3.22 – 3.24 |
| C_L,max | 1.0269 | 1.0031 | 0.99 – 1.01 |
| mean Δp | 2.455 | 2.460 | ≈ 2.46 |
| wall time, 1 core | 77 s (4.8 ms/step) | 176 s (7.7 ms/step) | |

Figures (`results/`): `toy1_mesh.png`, `toy2_steady_re20.png`, `toy3_vonkarman_re100.png`, `toy4_histories.png`,
`toy5_vorticity.gif`, `toy6_level1_re100.png`.

## Known limitations (all deliberate for a first brick)

* **Polygonal cylinder** → P1 geometry error (visible as ~2 % on C_L,max at level 0). Fix: curved (isoparametric P2) boundary elements.
* **Explicit convection**: dt = 1e-3 blew up at t = 0.55 at level 0; dt = 5e-4 is stable (and indistinguishable from 3e-4).
  Fix options: BDF2/EXT2, OIFS/semi-Lagrangian sub-stepping, or semi-implicit with per-step matrices.
* **Non-rotational IPCS**: first-order pressure splitting error, spurious pressure boundary layer. Fix: rotational form.
* **Mesh topology depends on geometry parameters** (re-meshing). UQ over geometry needs a fixed-topology template + morphing.
* **Direct solver**: fine in 2D to a few 10⁵ dofs, not a path to 3D.
* The box is 2D; physics is only valid up to Re ≈ 190 (3D instability beyond).

## Run it

```bash
cd toy
python3 run_cases.py steady level0                                         # ~30 s
python3 -c "import run_cases as r; r.run('re100','level0',T=8.0,dt=5e-4)"  # ~80 s
python3 -c "import run_cases as r; r.run('re100','level1',T=8.0,dt=3.5e-4)" # ~3 min
python3 plot_cases.py --gif && python3 compare_levels.py                   # figures + animation
```
