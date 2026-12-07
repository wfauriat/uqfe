# S1–S2 spec: solver package `ufe` and FE hardening

Status: working spec for the S-track go of 2026-12-07 (PLAN §10). Scope = S1 (package) + S2 (FE hardening + verification ladder).
Prototypes `toy/`, `bench/` and the probe adapter `integration/` stay untouched (the probe keeps running on `toy/`; S6 moves it to `ufe`).

## 1. Constraints carried over (PLAN §1b, §3 lock-in matrix)

* Own the physics/mesh/FE/time stepping; numpy, scipy (sparse, SuperLU, qhull), numba are external. No dependency on `uqkit`
  (independent tracks); the two contract points `ufe` must agree with are **mirrored** and checked by a contract test:
  `Status` codes (`OK=0, CFL_BLOWUP=1, MESH_FAIL=2, NO_CONVERGENCE=3, TIMEOUT=4, OTHER=9`) and canonical-JSON sha256 run identity.
* Fields = dof vectors on a fixed mesh; coordinates `(n, dim)`; boundary tags are strings; coefficients are fields (constants today).
* Element order is a parameter `k` (S2 implements `k ∈ {1, 2}`); geometry order is a separate parameter (1 = affine, 2 = isoparametric).
* Not built here: weak-form DSL, 3D, AMG/iterative solvers, Newton (S3), template mesh + morphing (S4), invariant outputs (S5), adapter (S6).

## 2. Package layout (`src/ufe`, Python ≥ 3.13, installed editable)

| Module | Content |
|---|---|
| `ufe.config` | canonical JSON, `config_hash`, frozen dataclass configs ↔ dict (`RunConfig` = case + mesh + physics + numerics + outputs, `schema_version`) |
| `ufe.status` | `Status` IntEnum (mirrors uqkit), `SolverFailure(status, message)` exception |
| `ufe.mesh` | `Mesh` (points `(nv,2)`, CCW cells `(nt,3)`, boundary facets + string tags, curve descriptors per tag, `mesh_id`); DistMesh-style mesher (re-packaged from `toy/mesh.py`, optional extra fixed points); structured/jittered rectangle and disk/annulus meshes for verification; quality metrics; npz save/load |
| `ufe.fem` | quadrature (Radon 7-pt degree 5 as in the toy; collapsed Gauss–Jacobi of any degree), Lagrange `P_k` on the reference triangle, `Space(mesh, k, geometry)` (dof numbering: vertices, then edges; dof coordinates; dofs by tag), `GeometryMap` (affine or isoparametric P2 with edge nodes projected onto tagged curves), evaluation operators `Q` (values / physical gradients at quadrature points) and forms `Qaᵀ W Qb` |
| `ufe.linalg` | factorised sparse solver behind a small interface (`SuperLU` + COLAMD today) |
| `ufe.physics.ns` | Taylor–Hood operator set (mass, stiffness, divergence/gradient, lumped P1 mass, convective term: sparse path + fused numba kernel on per-quadrature-point gradients) |
| `ufe.solvers.ipcs` | IPCS (CN diffusion + AB2 convection, incremental pressure correction), Dirichlet velocity by tag with `g(x, t)`, pressure Dirichlet by tag or a pinned dof; restart state |
| `ufe.solvers.steady` | coupled steady Stokes / Navier–Stokes (Picard–Oseen iteration) — verification tool for S2 and the base on which S3 adds Newton |
| `ufe.qoi` | variational forces on a tagged boundary, point probes (inverse isoparametric map), Strouhal from lift zero-crossings, vorticity |
| `ufe.cases` | case families as plugins; first family `cylinder_channel` (DFG geometry, mesh levels `level0`/`level1`, inflow profile with tilt, presets `dfg-2d1`, `dfg-2d2`) |
| `ufe.runner` | `run(config, out_dir=None, restart=None) -> RunResult(status, message, history, state, wall, config_hash, mesh_id)`; results keyed by config hash, idempotent; CLI `python -m ufe run cfg.json` / `python -m ufe preset dfg-2d2` |

## 3. S1 — package (definition of done)

1. `ufe` installs editable from the root `pyproject.toml`; `uv sync` installs `ufe` + `uqkit` (path source, dev group) + test tools.
2. **Regression against the prototype**: on the toy's own mesh, `ufe` operators equal `toy/fem.py` operators to round-off, and an IPCS run
   reproduces the toy's (C_D, C_L, Δp) history to ≤ 1e-9 relative over a few hundred steps.
3. Config hash = run identity: equal configs ⇒ equal hash; any field change ⇒ different hash; JSON round trip preserves it.
4. Failures are reported, not NaN: blow-up (non-finite or |u| ≫ inflow scale) ⇒ `Status.CFL_BLOWUP` with time and step; mesh problems ⇒ `MESH_FAIL`.
5. Restart: N steps + save + load + N steps is **bit-identical** to 2N steps; restart refuses a state from another mesh / config.
6. One-command run: `python -m ufe preset dfg-2d2 --level level0 --T 1` works and writes `config.json`, `history.npz`, `result.json`, `state.npz`.
7. `pytest` (fast suite < 1 min; DFG runs marked `slow`), ruff clean (line length 120 for `ufe`; `uq/` keeps 100; rules E F W I B UP).

## 4. S2 — FE hardening and verification ladder (definition of done)

| Test | Expected (measured order = slope over the last two refinements) |
|---|---|
| Poisson MMS, square, P1 / P2 | L2 order 2 / 3, H1 order 1 / 2 |
| Poisson MMS, disk/annulus (curved boundary), P2 affine vs P2 isoparametric | affine ≈ 2 (geometry-limited), isoparametric 3 |
| Stokes MMS, Taylor–Hood | velocity L2 3, H1 2; pressure L2 2 |
| inf–sup | discrete β_h bounded away from 0 and roughly constant over refinements (Taylor–Hood) |
| Kovasznay (exact steady NS, Re = 40) | velocity L2 3, pressure L2 2 (Picard–Oseen steady solver) |
| Taylor–Green vortex (exact unsteady NS) | IPCS temporal order ≈ 2 for velocity (fixed fine mesh, dt halving); pressure order reported |
| DFG 2D-1 (Re 20, steady solver) and 2D-2 (Re 100, IPCS), levels 0 and 1, isoparametric cylinder | QoIs inside the published bands on both levels; the curved boundary removes the ≈ 2 % C_L,max level-0 error seen in the toy |

Reference values are taken from Schäfer & Turek (1996) and later high-accuracy references; they are checked at the source before entering a test.

## 5. Interfaces (sketch)

```python
mesh = ufe.cases.cylinder_channel.make_mesh(MeshConfig(level="level0"))     # tags: inflow, outflow, wall, cylinder
V = ufe.fem.Space(mesh, k=2, geometry=2); Q = ufe.fem.Space(mesh, k=1, geometry=2)
ops = ufe.physics.ns.TaylorHoodOperators(V, Q)
solver = ufe.solvers.ipcs.IPCS(ops, nu, dt, velocity_bc={"inflow": g, "wall": 0, "cylinder": 0}, pressure_bc={"outflow": 0})
state = solver.step(); solver.save_state(path); solver.load_state(path)
res = ufe.runner.run(ufe.cases.presets["dfg-2d2"].replace(...), out_dir="runs/ufe")
```

## 6. Deliberate choices / open points

* The DFG mesh gets extra fixed vertices at the pressure probes (cx ± R, cy), so Δp is a vertex evaluation (no geometric search on the
  curved boundary); arbitrary probes use the inverse isoparametric map. This changes `mesh_id` relative to `toy/` (the probe datasets stay on `toy/`).
* Curved geometry is per-quadrature-point (Jacobian per cell and point); only cells with a tagged curved edge differ from affine.
* Rotational IPCS and BDF2 are not part of S2 unless the Taylor–Green test shows the pressure splitting error matters for the QoIs.
* Mesh generation is deterministic (seeded) but depends on qhull; meshes are therefore also saved with the run (npz) and identified by `mesh_id`.

## 7. Outcome (2026-12-07)

**S1 — done.** All seven points of §3 hold: `uv sync` installs `ufe` + `uqkit` (editable, uqkit as a path source of the
dev group); on the prototype's own mesh the operators equal `toy/fem.py` to round-off (≤ 5e-16 relative) and 400 IPCS
steps reproduce the toy's (C_D, C_L, Δp) history to < 1e-9 relative (same speed); config hash = run identity (also equal
to `uqkit`'s hash on plain data; `Status` codes equal — contract test); blow-up → `CFL_BLOWUP`, bad mesh level →
`MESH_FAIL`, any other exception → `OTHER`; restart is bit-identical and refuses states of other dynamics; CLI works.
Fast suite: 36 tests, ~25 s; ruff clean (line length 120 for `ufe`).

**S2 — done, with one acceptance criterion re-scoped.** Verification ladder (`docs/verification/S2_VERIFICATION.md`):
Poisson P1 2/1, P2 3/2; curved annulus with physical boundary data: straight chords 2.05/1.59 (geometry-limited), isoparametric
3.03/2.02; Stokes Taylor–Hood 3/2/2; inf–sup ≈ 0.44 constant (P1/P1: 0); Kovasznay 3.03/2.03/2.06 (27 Picard iterations);
Taylor–Green IPCS temporal order 2.00 (velocity), 1.01 (pressure: non-rotational incremental scheme, as expected).

DFG (`docs/verification/DFG_RESULTS.md`, `benchmarks/dfg_study.py`):
* **Level 2 (≈ 9k cells, new verification level), isoparametric: every quantity of 2D-1 and 2D-2 inside the 1996 intervals**;
  2D-1 within 0.06 % of the spectral reference values (C_D 5.5793, C_L 0.010625, Δp 0.11747; L_a 0.08459).
* **Level 1: 2D-2 entirely inside the intervals**; 2D-1 Δp = 0.11786 is 0.3 % high (outside [0.1172, 0.1176]).
* **Level 0** (the UQ-campaign mesh): 2D-1 C_L = 0.01038 (2 % low) and 2D-2 C_L,max = 1.030 (2 % high) outside; everything
  else inside.
* Re-scoped criterion: "inside the intervals on two levels" holds for 2D-2 (levels 1, 2) but for 2D-1 only on level 2.
  The out-of-band values are **resolution effects, not geometry**: the time step changes C_L,max by < 1e-4 (dt 5e-4 →
  1.25e-4), the curved boundary by ≤ 0.002, and the point pressure Δp moves by ±0.3 % with local mesh details at levels
  0–1 (with or without vertices at the probes), converging at level 2. The prototype README's attribution of the 2 %
  C_L,max error to the polygonal cylinder was wrong. Under refinement C_L,max decreases 1.030 → 1.005 → 0.990, towards
  FeatFlow's finest exemplary value 0.9859 (itself just below the 1996 interval), so the slow test accepts [0.985, 1.01].
* The isoparametric boundary matters most for C_D (2D-1, level 0: 5.5743 → 5.5781; reference 5.5795).

**Consequences for the UQ track.** Level 0 (relative to level 2) is good to ~0.03–0.15 % on C_D and Δp, ~0.9 % on St and ~2 % on lift; a UQ study on lift-type outputs
should use level 1 (≈ 2× cost) or treat the level as a multi-fidelity axis. Δp and L_r-type point outputs carry a mesh-noise
floor of a few 1e-3 at levels 0–1 (consistent with the probe finding on L_r).

**Deviations from §2.** Solver modules live in `ufe.solvers` (IPCS, steady); `ufe.verification` and
`benchmarks/dfg_study.py` were added; the DFG presets are `dfg-2d1` (steady solver), `dfg-2d1-ipcs` (time-marched, as the
toy) and `dfg-2d2`; mesh levels `level0`, `level1`, `level2`.

**Open (not in S2).** Rotational IPCS (pressure order 1 → ~1.5) if pressure-based outputs need it; Newton (S3) on top of
`SteadyNS`; template mesh + morphing (S4); invariant outputs (S5); moving `integration/` onto `ufe` (S6).
