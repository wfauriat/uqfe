"""Export the campaign surrogates for the interactive HTML/JS viewer (``tools/viewer/index.html``).

Fits (with ``uqkit``) and writes everything the browser needs to predict at any slider setting, with no server:
  * a **regime classifier**: GP of Re(lambda_1) over the 7-D box (all design points, from the linear-stability
    labels); P(unsteady) = Phi(mean / std), and Re_c at the current geometry by bisection in Ubar;
  * per regime, **scalar GPs** (steady: cd, cl, dp, La; unsteady: St, cd_mean, cl_rms, cl_amp, dp_mean) with LOO Q2;
  * per regime, **field surrogates** = consistent-mass weighted POD + one shared-kernel GP on the coefficients
    (steady: vel, p, omega; unsteady: vel_mean, vel_rms, omega_mean, omega_rms, omega_cycle = 16-phase limit cycle);
    fields are dimensionless (u/Ubar, p/Ubar^2, omega D/Ubar, D = 2R) like the rendered campaign images;
  * a **mesh-geometry GP**: POD of the morphed vertex coordinates over (R, cy, aspect, angle), so that a prediction
    is drawn on its own (predicted) obstacle shape;
  * the template triangulation, colour maps (matplotlib LUTs) and colour scales (``colour_limits.json`` from
    ``render_campaign.py`` when present, so canvas and PNG/GIF colours agree), the design table.
Each exported GP is re-evaluated from the exported arrays with the viewer's formulas and compared with
``uqkit``'s prediction at random points (``checks`` in the output; the export fails if they disagree).

Writes OUT/model.js (``window.UQFE_MODEL``), OUT/manifest.js (``window.UQFE_MANIFEST`` from manifest.json, if
present) and OUT/index.html (copied from tools/viewer/).  Open OUT/index.html in a browser (file:// is fine).

    uv run python tools/export_viewer_model.py                         # -> campaign/viewer/
    uv run python tools/export_viewer_model.py --rank-unsteady 12 --rank-cycle 20 --keep-suspects
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import base64  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import solve_triangular  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "benchmarks")]

from campaign_analysis import (  # noqa: E402
    load_field,
    load_runs,
    read_design,
    suspects,
    template_specs,
    to_unit,
)
from campaign_design import BOX, NAMES  # noqa: E402

GEOM_DIMS = [NAMES.index(k) for k in ("R", "cy", "aspect", "angle")]
SCALARS = {"steady": ("cd", "cl", "dp", "La"), "unsteady": ("St", "cd_mean", "cl_rms", "cl_amp", "dp_mean")}
FIELDS = {"steady": ("vel", "p", "omega"),
          "unsteady": ("vel_mean", "vel_rms", "omega_mean", "omega_rms", "omega_cycle")}
CMAPS = ("viridis", "magma", "RdBu_r", "coolwarm")


# ---------------------------------------------------------------------------------------------------------------
def b64(a: np.ndarray, dtype) -> dict:
    a = np.ascontiguousarray(np.asarray(a, dtype=dtype))
    return {"dtype": np.dtype(dtype).name, "shape": list(a.shape),
            "b64": base64.b64encode(a.astype(a.dtype.newbyteorder("<")).tobytes()).decode()}


def gp_new(shared=True):
    from uqkit.surrogate import GaussianProcess

    return GaussianProcess(kernel="matern52", shared_kernel=shared)


def matern52(r2):
    r = np.sqrt(np.maximum(r2, 0.0))
    return (1.0 + np.sqrt(5.0) * r + 5.0 * r2 / 3.0) * np.exp(-np.sqrt(5.0) * r)


def viewer_predict(g: dict, Us: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exactly what the viewer computes (in float64), from the exported dict ``g`` (arrays not yet encoded)."""
    X = Us[:, g["dims"]]
    r2 = (((X[:, None, :] - g["U"][None]) / g["ls"]) ** 2).sum(-1)
    ks = g["s2"] * matern52(r2)
    mean = g["mean"] + g["scale"] * (ks @ g["alpha"])
    v = solve_triangular(g["L"], ks.T, lower=True)
    var = np.maximum(g["s2"] - (v * v).sum(0), g["s2"] * g["nugget"]) * g["scale"] ** 2
    return mean, np.sqrt(var)


def export_gp(gp, U_train: np.ndarray, dims: list[int], names: list[str], rng) -> tuple[dict, dict]:
    """Single-core (shared-kernel) GP -> plain arrays; checked against ``gp.predict`` at random points."""
    if len(gp._cores) != 1:
        raise ValueError("export needs a single shared kernel")
    c = gp._cores[0]
    g = dict(dims=list(dims), U=np.asarray(c.U, float), ls=np.asarray(c.ls, float), s2=float(c.s2),
             nugget=float(max(c.nugget, 1e-12)), scale=float(c.scale), mean=np.asarray(gp.mean_, float),
             alpha=np.asarray(c.alpha, float), L=np.asarray(c.L, float), names=names)
    Uc = rng.uniform(-0.1, 1.1, (64, 7))
    mu_v, sd_v = viewer_predict(g, Uc)
    mu_u, sd_u = gp.predict(Uc[:, dims], return_std=True)
    mu_u = np.asarray(mu_u).reshape(len(Uc), -1)
    sd_u = np.asarray(sd_u).reshape(len(Uc), -1)[:, 0]
    err_m = float(np.max(np.abs(mu_v - mu_u)) / max(np.max(np.abs(mu_u - g["mean"])), 1e-300))
    err_s = float(np.max(np.abs(sd_v - sd_u)) / max(np.max(sd_u), 1e-300))
    if err_m > 1e-8 or err_s > 1e-6:
        raise AssertionError(f"viewer GP formula disagrees with uqkit ({names[:3]}): mean {err_m:.2e} std {err_s:.2e}")
    enc = dict(dims=g["dims"], names=names, ls=g["ls"].tolist(), s2=g["s2"], nugget=g["nugget"], scale=g["scale"],
               mean=g["mean"].tolist(), U=b64(g["U"], np.float64), alpha=b64(g["alpha"], np.float64),
               L=b64(g["L"], np.float64))
    return enc, dict(mean_rel=err_m, std_rel=err_s)


def loo_q2(gp, y):
    mu, _ = gp.loo_predict()
    mu = np.asarray(mu).ravel()
    return float(1 - np.sum((y - mu) ** 2) / np.sum((y - y.mean()) ** 2))


def nondim(name: str, X: np.ndarray, U: float, D: float) -> np.ndarray:
    return X / {"vel": U, "p": U * U, "omega": U / D}[name.split("_")[0]]


def field_surrogate(U, X, spec, rank, rng):
    """Weighted POD + shared-kernel GP on the coefficients; exported as mean, modes, GP."""
    from uqkit.reduce import FieldPCA

    pca = FieldPCA().fit(X, spec, rank=rank)
    C = np.asarray(pca.encode(X))
    rec = np.asarray(pca.decode(C)).reshape(len(X), -1)
    mean, Phi = pca._mean, pca._Phi
    mine = mean[None] + C @ Phi
    if np.max(np.abs(mine - rec)) > 1e-8 * max(np.max(np.abs(rec)), 1e-300):
        raise AssertionError("FieldPCA decode is not mean + C @ Phi")
    gp = gp_new().fit(U, C)
    g, chk = export_gp(gp, U, list(range(7)), [f"c{k}" for k in range(C.shape[1])], rng)
    tail = float(pca.reconstruction_error(X).tail_bound_relative)
    return dict(shape=list(spec.sample_shape), rank=int(C.shape[1]), mean=b64(mean, np.float32),
                modes=b64(Phi, np.float32), gp=g, pod_tail_rel=tail), chk


def colour_limits(fields_by_key: dict[str, list[np.ndarray]], given: dict) -> dict:
    """Viewer keys -> [vmin, vmax]; the render_campaign scales where the key matches, else percentiles."""
    alias = {"omega_cycle": "gif_omega"}
    out = {}
    for k, arrs in fields_by_key.items():
        if alias.get(k, k) in given:
            out[k] = given[alias.get(k, k)]
            continue
        v = np.concatenate([np.ravel(a) for a in arrs])
        signed = k in ("p", "omega", "omega_mean", "omega_cycle")
        x = float(np.percentile(np.abs(v) if signed else v, 90 if k.startswith("omega") and signed else 99))
        out[k] = [-x, x] if signed else [0.0, x]
    return out


def lut(name: str) -> str:
    import matplotlib

    cm = matplotlib.colormaps[name]
    rgb = (np.array([cm(i / 255.0)[:3] for i in range(256)]) * 255).round().astype(np.uint8)
    return base64.b64encode(rgb.tobytes()).decode()


# ---------------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default="campaign")
    ap.add_argument("--out", help="viewer directory (default CAMPAIGN/viewer)")
    ap.add_argument("--rank-steady", type=int, default=8)
    ap.add_argument("--rank-unsteady", type=int, default=10)
    ap.add_argument("--rank-cycle", type=int, default=16)
    ap.add_argument("--rank-mesh", type=int, default=10)
    ap.add_argument("--keep-suspects", action="store_true", help="train the unsteady models on suspect runs too")
    a = ap.parse_args(argv)
    t0 = time.time()
    rng = np.random.default_rng(0)
    out = Path(a.out or os.path.join(a.campaign, "viewer"))
    out.mkdir(parents=True, exist_ok=True)

    design = read_design(os.path.join(a.campaign, "design_stability.csv"))
    runs, _ = load_runs(os.path.join(a.campaign, "runs"), design)
    sus = suspects(runs)
    ok = sorted(i for i, r in runs.items() if r["status"] == "OK")
    print(f"{len(ok)} OK runs ({len(sus)} suspect unsteady runs{' kept' if a.keep_suspects else ' left out'})")
    checks = {}

    # classifier on the design labels
    dl = [d for d in design if np.isfinite(d["lam_re"])]
    Ud = to_unit(np.array([d["theta"] for d in dl]))
    lam = np.array([d["lam_re"] for d in dl])
    gpl = gp_new().fit(Ud, lam[:, None])
    classifier, checks["classifier"] = export_gp(gpl, Ud, list(range(7)), ["lam_re"], rng)
    classifier["loo_q2"] = loo_q2(gpl, lam)

    K = None
    for i in ok:
        if runs[i]["regime"] == "unsteady":
            ph = load_field(runs[i]["path"], "cycle_phases")
            K = None if ph is None else len(ph)
            break
    specs, _ = template_specs(runs[ok[0]]["path"], K)
    rank = {"steady": a.rank_steady, "unsteady": a.rank_unsteady}
    regimes, lim_data = {}, {}
    for reg in ("steady", "unsteady"):
        ids = [i for i in ok if runs[i]["regime"] == reg and (a.keep_suspects or i not in sus)]
        if len(ids) < 8:
            print(f"{reg}: only {len(ids)} runs, skipped")
            continue
        U = to_unit(np.array([design[i]["theta"] for i in ids]))
        sc = {}
        for k in SCALARS[reg]:
            y = np.array([runs[i]["summary"].get(k, np.nan) for i in ids], float)
            m = np.isfinite(y)
            gp = gp_new().fit(U[m], y[m, None])
            sc[k], checks[f"{reg}:{k}"] = export_gp(gp, U[m], list(range(7)), [k], rng)
            sc[k]["loo_q2"] = loo_q2(gp, y[m])
        fl = {}
        for fn in FIELDS[reg]:
            arrs = []
            for i in ids:
                src = "omega_cycle" if fn == "omega_cycle" else fn
                x = load_field(runs[i]["path"], src)
                arrs.append(None if x is None else nondim(fn, x, design[i]["Ubar"], 2 * design[i]["R"]))
            if any(x is None for x in arrs):
                print(f"{reg}:{fn} missing in some runs, skipped")
                continue
            X = np.array(arrs)
            spec = specs[fn] if fn.endswith("_cycle") else specs[fn.split("_")[0]]
            r = a.rank_cycle if fn.endswith("_cycle") else rank[reg]
            fl[fn], checks[f"{reg}:{fn}"] = field_surrogate(U, X, spec, r, rng)
            if fn.startswith("vel"):
                key = "speed" if fn == "vel" else fn.replace("vel", "speed")
                lim_data[key] = [np.hypot(*x.T) for x in X]
            else:
                lim_data[fn] = list(X)
            print(f"  {reg}:{fn}: rank {fl[fn]['rank']}, POD tail {fl[fn]['pod_tail_rel']:.1e}", flush=True)
        regimes[reg] = dict(ids=ids, scalars=sc, fields=fl)
        print(f"{reg}: {len(ids)} runs, {len(sc)} scalars, {len(fl)} fields ({time.time() - t0:.0f} s)", flush=True)

    # mesh geometry: POD of morphed vertex coordinates over (R, cy, aspect, angle); every OK run
    P = np.array([np.load(os.path.join(runs[i]["path"], "mesh.npz"))["points"] for i in ok])
    Ug = to_unit(np.array([design[i]["theta"] for i in ok]))
    from uqkit.core import FieldSpec
    from uqkit.reduce import FieldPCA

    mspec = FieldSpec("xy", P.shape[1], np.ones(P.shape[1]), "mesh", n_comp=2)
    pca = FieldPCA().fit(P, mspec, rank=min(a.rank_mesh, len(ok) - 1))
    C = np.asarray(pca.encode(P))
    gpm = gp_new().fit(Ug[:, GEOM_DIMS], C)
    mesh_gp, checks["mesh"] = export_gp(gpm, Ug[:, GEOM_DIMS], GEOM_DIMS, [f"c{k}" for k in range(C.shape[1])], rng)
    with np.load(os.path.join(runs[ok[0]]["path"], "mesh.npz")) as z:
        cells = z["cells"][:, :3]
    mesh_err = float(np.max(np.linalg.norm(np.asarray(pca.decode(C)).reshape(P.shape) - P, axis=-1)))
    print(f"mesh: rank {C.shape[1]}, max vertex reconstruction error {mesh_err:.1e}")

    man_path = out / "manifest.json"
    given = json.load(open(man_path)).get("colour_limits", {}) if man_path.exists() else {}
    model = dict(
        created=time.strftime("%Y-%m-%d %H:%M"), names=list(NAMES), box={k: list(v) for k, v in BOX.items()},
        nondim="u/Ubar, p/Ubar^2, omega*D/Ubar, D = 2R",
        design=[dict(i=d["i"], u=to_unit(d["theta"]).tolist(), theta=d["theta"].tolist(), Re=d["Re"],
                     lam_re=d["lam_re"] if np.isfinite(d["lam_re"]) else None,
                     run=runs[d["i"]]["status"] if d["i"] in runs else None, suspect=d["i"] in sus)
                for d in design if np.isfinite(d["Re"])],
        classifier=classifier, regimes=regimes,
        mesh=dict(nv=int(P.shape[1]), cells=b64(cells, np.uint16 if P.shape[1] < 65536 else np.uint32),
                  mean=b64(pca._mean, np.float32), modes=b64(pca._Phi, np.float32), gp=mesh_gp,
                  rank=int(C.shape[1]), max_err=mesh_err, H=0.41, L=2.2),
        colour_limits=colour_limits(lim_data, given),
        cmaps={k: lut(k) for k in CMAPS},
        checks=checks, suspects={str(k): v for k, v in sus.items()},
        notes=["GP field std ignores the POD truncation error (uqkit open item O1): it is a lower bound.",
               "Outside the design box the GPs revert to the training mean: treat extrapolation as indicative."],
    )
    for reg in regimes.values():
        reg["ids"] = [int(i) for i in reg["ids"]]
    js = "window.UQFE_MODEL = " + json.dumps(model, separators=(",", ":"), allow_nan=False) + ";\n"
    (out / "model.js").write_text(js)
    if man_path.exists():
        (out / "manifest.js").write_text("window.UQFE_MANIFEST = " + man_path.read_text().strip() + ";\n")
    shutil.copy(ROOT / "tools" / "viewer" / "index.html", out / "index.html")
    worst = max(max(v.values()) for v in checks.values())
    print(f"model.js {len(js) / 1e6:.1f} MB, GP export check: worst relative difference {worst:.1e}; "
          f"{'manifest.js written' if man_path.exists() else 'no manifest.json (run render_campaign.py for images)'}")
    print(f"done in {time.time() - t0:.0f} s -> open {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
