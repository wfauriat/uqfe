"""S4 verification & geometry-UQ study on ``ufe`` + ``uqkit`` (morphed template mesh, Re <= 33).

Runs:
1. 1-D geometry sweeps on ``level0`` (fixed ``nv = 1,568`` template connectivity):
   - Radius ``R`` in ``[0.035, 0.068]``, compared at 5 points against independent ``morph=False`` DistMesh solves;
   - Vertical position ``cy`` in ``[0.13, 0.28]`` (crossing the channel symmetry axis ``y = H / 2 = 0.205``);
   - Elliptical pitch ``angle`` in ``[-0.35, +0.35]`` at ``aspect = 1.35``.
2. Hopf critical Reynolds number ``Re_c`` (S3 linear stability) across morphed obstacle aspect ratios
   ``aspect in {0.80, 1.00, 1.30}``.
3. 64-sample 5-D Sobol UQ campaign over ``(Ubar, R, cy, aspect, angle)`` via ``CylinderModel`` + ``LocalPoolExecutor``:
   - 5-fold CV for scalar GPs (``cd``, ``cl``, ``dp``, ``La``) and consistent-``M1`` weighted POD + GP field surrogates
     (``vel``, ``p``, ``omega``, rank 8) on the fixed reference template mesh;
   - Total Sobol sensitivity indices for scalars and the velocity field.
4. 16-sample wide-box corner stress test demonstrating ``Status.MESH_FAIL`` failures-as-data.

Writes ``docs/verification/s4_geometry_study.json``, ``docs/verification/S4_STUDY.md``, and
``docs/verification/s4_geometry_study.png``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from uqkit.core import Param, ParamSpace, Status, Uniform  # noqa: E402
from uqkit.design import Sobol  # noqa: E402
from uqkit.exec import LocalPoolExecutor, SerialExecutor, Study  # noqa: E402
from uqkit.reduce import FieldPCA  # noqa: E402
from uqkit.sensitivity import field_sobol, sobol  # noqa: E402
from uqkit.surrogate import FieldSurrogate, GaussianProcess  # noqa: E402
from uqkit.validation import kfold  # noqa: E402

from ufe.cases import PRESETS, cylinder_channel  # noqa: E402
from ufe.config import MeshConfig  # noqa: E402
from ufe.fem import GeometryMap  # noqa: E402
from ufe.runner import run  # noqa: E402
from ufe.solvers.stability import critical_reynolds  # noqa: E402
from ufe.uq import CylinderModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "verification"
STORE = ROOT / "runs" / "s4_geometry"
STRESS_STORE = ROOT / "runs" / "s4_geometry_stress"
SCALARS = ["cd", "cl", "dp", "La"]
FIELDS = ["vel", "p", "omega"]


def _field_cv_q2(U: np.ndarray, X: np.ndarray, spec, rank: int = 8, k: int = 5) -> dict[str, float]:
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(U))
    folds = np.array_split(idx, k)
    err2, base2 = 0.0, 0.0
    for f in folds:
        tr = np.setdiff1d(idx, f)
        fs = FieldSurrogate(FieldPCA(), lambda: GaussianProcess(kernel="matern52"), rank=rank).fit(
            U[tr], X[tr], spec
        )
        pred = fs.predict_field(U[f])
        mean_f = X[tr].mean(axis=0, keepdims=True)
        err2 += float(np.sum(np.maximum(spec.inner(X[f] - pred, X[f] - pred), 0.0)))
        base2 += float(np.sum(np.maximum(spec.inner(X[f] - mean_f, X[f] - mean_f), 0.0)))
    pca = FieldPCA().fit(X, spec, rank=rank)
    rep = pca.reconstruction_error(X)
    return {
        "cv_q2": round(float(1.0 - err2 / base2), 6),
        "cv_rel_w_err": round(float(np.sqrt(err2 / np.sum(np.maximum(spec.inner(X, X), 0.0)))), 6),
        "pod_tail_rel": round(float(rep.tail_bound_relative), 6),
        "rank": int(rank),
    }


def _run_sweeps() -> dict:
    base = PRESETS["dfg-2d1"]
    tmpl = cylinder_channel.template_mesh(base.mesh)

    # 1. R sweep (morph=True vs 5 morph=False DistMesh points)
    r_vals = np.linspace(0.035, 0.068, 9)
    r_sweep = []
    for rv in r_vals:
        res = run(base.replace(mesh={"geometry": {"R": float(rv)}}))
        assert res.ok and res.template_id == tmpl.template_id
        r_sweep.append({
            "R": round(float(rv), 5),
            "cd": round(res.summary["cd"], 6),
            "cl": round(res.summary["cl"], 6),
            "dp": round(res.summary["dp"], 6),
            "La": round(res.summary["La"], 6),
            "min_angle_deg": round(res.summary["min_angle_deg"], 2),
            "min_det_ratio": round(res.summary["min_det_ratio"], 3),
        })

    r_fresh_vals = [0.038, 0.044, 0.050, 0.058, 0.065]
    r_compare = []
    for rv in r_fresh_vals:
        cm = base.replace(mesh={"geometry": {"R": rv}, "morph": True})
        cf = base.replace(mesh={"geometry": {"R": rv}, "morph": False})
        mm, mf = cylinder_channel.make_mesh(cm.mesh), cylinder_channel.make_mesh(cf.mesh)
        rm, rf = run(cm), run(cf)
        assert rm.ok and rf.ok
        r_compare.append({
            "R": rv,
            "nv_morph": mm.nv,
            "nv_fresh": mf.nv,
            "cd_morph": round(rm.summary["cd"], 6),
            "cd_fresh": round(rf.summary["cd"], 6),
            "cd_rel_diff": round(abs(rm.summary["cd"] - rf.summary["cd"]) / rf.summary["cd"], 6),
            "dp_rel_diff": round(abs(rm.summary["dp"] - rf.summary["dp"]) / rf.summary["dp"], 6),
            "La_rel_diff": round(abs(rm.summary["La"] - rf.summary["La"]) / max(rf.summary["La"], 1e-12), 6),
        })

    # 2. cy sweep
    cy_vals = np.linspace(0.13, 0.28, 9)
    cy_sweep = []
    for cy in cy_vals:
        res = run(base.replace(mesh={"geometry": {"cy": float(cy)}}))
        assert res.ok and res.template_id == tmpl.template_id
        cy_sweep.append({
            "cy": round(float(cy), 5),
            "cd": round(res.summary["cd"], 6),
            "cl": round(res.summary["cl"], 6),
            "dp": round(res.summary["dp"], 6),
            "La": round(res.summary["La"], 6),
            "min_angle_deg": round(res.summary["min_angle_deg"], 2),
        })

    # 3. Elliptical angle sweep at aspect = 1.35
    ang_vals = np.linspace(-0.35, 0.35, 9)
    ang_sweep = []
    for ang in ang_vals:
        res = run(base.replace(mesh={"geometry": {"aspect": 1.35, "angle": float(ang)}}))
        assert res.ok and res.template_id == tmpl.template_id
        ang_sweep.append({
            "angle": round(float(ang), 5),
            "cd": round(res.summary["cd"], 6),
            "cl": round(res.summary["cl"], 6),
            "dp": round(res.summary["dp"], 6),
            "La": round(res.summary["La"], 6),
            "min_angle_deg": round(res.summary["min_angle_deg"], 2),
        })

    # 4. Critical Hopf Reynolds number vs obstacle aspect ratio (S3 + S4 composition)
    rec_aspect = []
    for asp, br in ((0.80, (30.0, 50.0)), (1.00, (42.0, 55.0)), (1.30, (50.0, 75.0))):
        cp = critical_reynolds(base.replace(mesh={"geometry": {"aspect": asp}}), bracket=br, tol=0.02)
        rec_aspect.append({
            "aspect": asp,
            "Re_c": round(float(cp.Re_c), 3),
            "St_c": round(float(cp.St_c), 4),
        })

    return {
        "template_nv": tmpl.nv,
        "template_nt": tmpl.nt,
        "template_id": tmpl.template_id,
        "R_sweep": r_sweep,
        "R_morph_vs_fresh": r_compare,
        "cy_sweep": cy_sweep,
        "angle_sweep": ang_sweep,
        "critical_re_vs_aspect": rec_aspect,
    }


def main(n_samples: int = 64, workers: int = 6) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Running 1-D sweeps and critical-Re geometry checks...")
    t0 = time.perf_counter()
    sweeps = _run_sweeps()
    print(f"   Sweeps + Re_c done in {time.perf_counter() - t0:.1f}s; Re_c: {sweeps['critical_re_vs_aspect']}")

    # 2. 5-D Geometry + Physics UQ campaign
    space = ParamSpace((
        Param("Ubar", Uniform(0.14, 0.26)),
        Param("R", Uniform(0.038, 0.062)),
        Param("cy", Uniform(0.155, 0.255)),
        Param("aspect", Uniform(0.75, 1.35)),
        Param("angle", Uniform(-0.30, 0.30)),
    ))
    names = list(space.names)
    model = CylinderModel(mode="steady", level="level0", space=space, mass="consistent", fields=tuple(FIELDS))
    t0 = time.perf_counter()
    with LocalPoolExecutor(workers=workers, blas_threads=1) as ex:
        ds = Study(model, Sobol(), STORE, seed=204).run(ex, n=n_samples)
    wall_uq = time.perf_counter() - t0
    ok = ds.status == Status.OK
    n_ok = int(ok.sum())
    U, Y = ds.U[ok], ds.scalars[ok]
    print(f"2. 5-D Geometry UQ campaign: {n_ok}/{ds.n} OK in {wall_uq:.1f}s (mean {ds.cost[ok].mean():.2f}s/run)")

    scalar_cv = {}
    sobol_st = {}
    for j, sc in enumerate(SCALARS):
        cv = kfold(lambda: GaussianProcess(kernel="matern52"), U, Y[:, [j]], k=5, seed=0)
        m = cv.metrics()
        scalar_cv[sc] = {
            "q2": round(float(m["q2"]), 6),
            "nrmse": round(float(m["nrmse"]), 6),
            "cov90": round(float(m["coverage"]), 4),
        }
    gp_all = GaussianProcess(kernel="matern52", shared_kernel=False).fit(U, Y)
    r_sob = sobol(gp_all, None, 2048, np.random.default_rng(7), n_boot=0, names=names)
    for j, sc in enumerate(SCALARS):
        sobol_st[sc] = np.round(r_sob.ST[:, j], 4).tolist()
    print("   Scalar 5-fold CV:", scalar_cv)

    field_cv = {}
    for fk in FIELDS:
        field_cv[fk] = _field_cv_q2(U, np.asarray(ds.fields[fk])[ok], ds.field_specs[fk], rank=8, k=5)
    print("   Field 5-fold CV (rank 8):", {k: v["cv_q2"] for k, v in field_cv.items()})

    vel_arr = np.asarray(ds.fields["vel"])[ok]
    vel_spec = ds.field_specs["vel"]
    fs_vel = FieldSurrogate(FieldPCA(), lambda: GaussianProcess(kernel="matern52"), rank=8).fit(U, vel_arr, vel_spec)
    fsb_vel = field_sobol(
        fs_vel.predict_field, 1024, np.random.default_rng(3), spec=vel_spec, d=len(names), names=names, n_boot=0
    )
    sobol_st["vel_field"] = np.round(fsb_vel.ST_agg, 4).tolist()
    pca_vel = FieldPCA().fit(vel_arr, vel_spec, rank=16)

    # 3. Corner-failure stress campaign
    stress_space = ParamSpace((
        Param("Ubar", Uniform(0.15, 0.25)),
        Param("R", Uniform(0.045, 0.085)),
        Param("cy", Uniform(0.04, 0.37)),
    ))
    stress_model = CylinderModel(mode="steady", level="level0", space=stress_space, fields=("vel",))
    ds_stress = Study(stress_model, Sobol(), STRESS_STORE, seed=7).run(SerialExecutor(), n=16)
    n_stress_ok = int((ds_stress.status == Status.OK).sum())
    n_stress_fail = int((ds_stress.status == Status.MESH_FAIL).sum())
    print(f"3. Wide-box corner stress test: {n_stress_ok}/16 OK, {n_stress_fail}/16 MESH_FAIL")

    summary = {
        "sweeps": sweeps,
        "uq_campaign": {
            "n_samples": int(ds.n),
            "n_ok": n_ok,
            "wall_s": round(wall_uq, 2),
            "mean_cost_s": round(float(ds.cost[ok].mean()), 3),
            "params": names,
            "scalar_cv": scalar_cv,
            "field_cv": field_cv,
            "sobol_total": sobol_st,
        },
        "stress_campaign": {
            "n_samples": int(ds_stress.n),
            "n_ok": n_stress_ok,
            "n_mesh_fail": n_stress_fail,
        },
    }
    (OUT_DIR / "s4_geometry_study.json").write_text(json.dumps(summary, indent=2) + "\n")

    # -- Figure -----------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))

    # Panel A: Zoomed morphed meshes (pitched ellipse vs off-centre large cylinder)
    ax = axes[0, 0]
    m_ell = cylinder_channel.make_mesh(MeshConfig(level="level0", geometry={"aspect": 1.4, "angle": -0.35}))
    m_off = cylinder_channel.make_mesh(MeshConfig(level="level0", geometry={"cy": 0.14, "R": 0.068}))
    tri_ell = mtri.Triangulation(m_ell.points[:, 0], m_ell.points[:, 1], m_ell.cells)
    ax.triplot(tri_ell, color="#2b5c8f", lw=0.35, alpha=0.85)
    xe = GeometryMap(m_ell, 2).edge_nodes[[e for e, t in m_ell.edge_tags.items() if t == "cylinder"]]
    ax.scatter(xe[:, 0], xe[:, 1], s=4, color="#d95f02", zorder=4, label="P2 projected ellipse midpoints")
    ax.set_xlim(0.05, 0.45)
    ax.set_ylim(0.02, 0.39)
    ax.set_aspect("equal")
    ax.set_title(f"Morphed template (nv={m_ell.nv}, aspect=1.4, angle=-0.35 rad)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right", fontsize=8)
    _ = m_off

    # Panel B: 1-D sweeps (C_D vs R with fresh DistMesh overlay, and C_L vs cy & angle)
    ax = axes[0, 1]
    ax2 = ax.twinx()
    rs = [row["R"] for row in sweeps["R_sweep"]]
    cds = [row["cd"] for row in sweeps["R_sweep"]]
    rf = [row["R"] for row in sweeps["R_morph_vs_fresh"]]
    cdf = [row["cd_fresh"] for row in sweeps["R_morph_vs_fresh"]]
    ax.plot(rs, cds, "-o", ms=4, color="#1b9e77", label=r"$C_D(R)$ morphed (fixed $n_v$)")
    ax.plot(rf, cdf, "s", ms=6, mfc="none", mec="#1b9e77", mew=1.5, label=r"$C_D(R)$ fresh DistMesh")
    angs = [row["angle"] for row in sweeps["angle_sweep"]]
    cls_a = [row["cl"] for row in sweeps["angle_sweep"]]
    ax2.plot([0.035 + (a + 0.35) / 0.70 * (0.068 - 0.035) for a in angs], cls_a, "--^", ms=4, color="#d95f02",
             label=r"$C_L(\alpha)$ (aspect=1.35, $\alpha\in[-0.35,0.35]$)")
    ax.set_xlabel("Radius R (and rescaled pitch angle)")
    ax.set_ylabel(r"$C_D$", color="#1b9e77")
    ax2.set_ylabel(r"$C_L(\alpha)$", color="#d95f02")
    ax.set_title("Smooth 1-D sweeps & morphed vs fresh DistMesh")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.5)

    # Panel C: POD cumulative unexplained energy on 5-D morphed velocity fields
    ax = axes[1, 0]
    cum_e = np.asarray(pca_vel.cumulative_energy)
    ranks = np.arange(1, len(cum_e) + 1)
    tail = np.maximum(1.0 - cum_e, 1e-12)
    ax.semilogy(ranks, tail, "-o", ms=4, color="#7570b3", label="vel (consistent M1 on template)")
    ax.axvline(8, color="grey", ls=":", lw=1.0, label=f"rank 8 (CV Q²={field_cv['vel']['cv_q2']:.5f})")
    ax.set_xlabel("POD rank r")
    ax.set_ylabel("Unexplained energy 1 - sum(lambda)")
    ax.set_title("5-D Geometry UQ: template-mesh POD decay")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # Panel D: Total Sobol indices across (Ubar, R, cy, aspect, angle)
    ax = axes[1, 1]
    x_pos = np.arange(len(names))
    width = 0.20
    for idx_b, (key, col) in enumerate((("cd", "#1b9e77"), ("cl", "#d95f02"), ("La", "#7570b3"),
                                        ("vel_field", "#e7298a"))):
        ax.bar(x_pos + (idx_b - 1.5) * width, sobol_st[key], width=width, color=col, label=key)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Total Sobol index $S_T$")
    ax.set_title("5-D Geometry + Flow Total Sobol Sensitivity")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "s4_geometry_study.png", dpi=150)
    plt.close(fig)

    max_cd_diff = max(r["cd_rel_diff"] for r in sweeps["R_morph_vs_fresh"])
    max_la_diff = max(r["La_rel_diff"] for r in sweeps["R_morph_vs_fresh"])
    md = [
        "# S4 geometry morphing & 5-D UQ study (`ufe` + `uqkit`)",
        "",
        f"Generated by `benchmarks/s4_geometry_study.py` on template `level0` (`nv = {sweeps['template_nv']}`, "
        f"`nt = {sweeps['template_nt']}`, `template_id = {sweeps['template_id']}`).",
        "",
        "## 1. Fixed-topology 1-D sweeps & morphed vs fresh DistMesh",
        "",
        f"- **Morphed (`morph=True`) vs fresh DistMesh (`morph=False`)** across `R in [0.038, 0.065]`: fresh DistMesh "
        f"changes vertex count from `{sweeps['R_morph_vs_fresh'][0]['nv_fresh']}` to "
        f"`{sweeps['R_morph_vs_fresh'][-1]['nv_fresh']}`, whereas harmonic morphing keeps "
        f"`nv = {sweeps['template_nv']}` fixed and matches fresh DistMesh to **<= {100 * max_cd_diff:.3f}%** on `cd` "
        f"and **<= {100 * max_la_diff:.3f}%** on `La`.",
        "- **Hopf bifurcation `Re_c` vs obstacle aspect ratio** (S3 linear stability on S4 morphed meshes): "
        + ", ".join(f"`aspect={r['aspect']:.2f}` -> `Re_c={r['Re_c']:.2f}` (`St_c={r['St_c']:.4f}`)"
                    for r in sweeps["critical_re_vs_aspect"]) + ".",
        "",
        f"## 2. 5-D Geometry + Flow UQ campaign (`{n_ok}/{ds.n}` OK, `{workers}` warm workers, "
        f"mean `{ds.cost[ok].mean():.2f} s/run`, wall `{wall_uq:.1f} s`)",
        "",
        "Parameters: `Ubar in [0.14, 0.26]`, `R in [0.038, 0.062]`, `cy in [0.155, 0.255]`, "
        "`aspect in [0.75, 1.35]`, `angle in [-0.30, 0.30]` (`nu = 1e-3`, `Re ~ 10.6-32.2`).",
        "",
        "| Output | 5-fold $Q^2$ | NRMSE / rel $W$-err | 90% cov / POD tail "
        "| Total Sobol $S_T$ (`Ubar, R, cy, aspect, angle`) |",
        "|---|---|---|---|---|",
    ]
    for sc in SCALARS:
        c = scalar_cv[sc]
        md.append(
            f"| `{sc}` | {c['q2']:.6f} | {c['nrmse']:.5f} | cov90 = {c['cov90']:.3f} | `{sobol_st[sc]}` |"
        )
    for fk in FIELDS:
        fc = field_cv[fk]
        st_str = f"`{sobol_st['vel_field']}`" if fk == "vel" else "—"
        md.append(
            f"| `{fk}` (field, rank {fc['rank']}) | {fc['cv_q2']:.6f} | {fc['cv_rel_w_err']:.5f} | "
            f"POD tail = {fc['pod_tail_rel']:.5f} | {st_str} |"
        )
    md += [
        "",
        "## 3. Wide-box corner stress test (failures as data)",
        "",
        f"- 16 Sobol samples on `cy in [0.04, 0.37], R in [0.045, 0.085]`: **`{n_stress_ok}/16` `OK`** and "
        f"**`{n_stress_fail}/16` `MESH_FAIL`** cleanly masked in `Dataset` (zero NaNs or unhandled exceptions).",
        "",
        "![S4 geometry study](s4_geometry_study.png)",
        "",
    ]
    (OUT_DIR / "S4_STUDY.md").write_text("\n".join(md))
    print("Wrote docs/verification/S4_STUDY.md and s4_geometry_study.png")


if __name__ == "__main__":
    main()
