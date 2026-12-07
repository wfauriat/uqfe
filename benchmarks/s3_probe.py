"""S3 pre-spec probe (2026-12-07): Newton on the ``SteadyNS`` blocks and the leading eigenvalue of the linearised
operator, built from the existing ``ufe`` operators without changing ``src/ufe``.  The numbers quoted in
``docs/specs/S3_SPEC.md`` §2 come from this script; it is superseded by the S3 implementation.

    python benchmarks/s3_probe.py level0 40 45 50 55 60 70 80
"""

import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ufe.cases import PRESETS
from ufe.cases.cylinder_channel import setup
from ufe.fem.space import form

level = sys.argv[1] if len(sys.argv) > 1 else "level0"
res = [float(a) for a in sys.argv[2:]] or [45.0, 50.0]
S = setup(PRESETS["dfg-2d1"].replace(mesh={"level": level}))
s, ops = S.solver, S.ops
nd, nv, o = ops.nd, ops.nv, ops._ov
N = 2 * nd + nv
fr = s.free
ub = s.bc_values()
print(f"{level}: nd={nd} nv={nv} N={N}")


def unpack(x):
    return np.column_stack([x[:nd], x[nd:2 * nd]]), x[2 * nd:]


def residual(x, nu):
    U, p = unpack(x)
    r1 = nu * ops.K2 @ U + ops.convect(U) - np.column_stack([ops.Dx.T @ p, ops.Dy.T @ p])
    return np.concatenate([r1[:, 0], r1[:, 1], -(ops.Dx @ U[:, 0] + ops.Dy @ U[:, 1])])


def jacobian(x, nu):
    U, _ = unpack(x)
    A = (nu * ops.K2 + s.convection_matrix(U)).tocsr()
    g = [[o.dx @ U[:, c], o.dy @ U[:, c]] for c in range(2)]          # g[c][d] = d_d w_c
    blk = [[form(o.val, o.val, ops.wq, g[c][d]) + (A if c == d else 0) for d in range(2)] for c in range(2)]
    return sp.bmat([[sp.bmat(blk), s._DT], [s._DT.T, None]]).tocsr()


def lift():
    x = np.zeros(N)
    x[s.B], x[nd + s.B] = ub[:, 0], ub[:, 1]
    return x


def newton(nu, x0, tol=1e-10, maxit=30, verbose=False):
    x, hist = x0.copy(), []
    for _ in range(maxit):
        R = residual(x, nu)
        hist.append(np.linalg.norm(R[fr]))
        if verbose:
            print(f"  |R| = {hist[-1]:.3e}")
        if hist[-1] < tol:
            break
        x[fr] -= spla.splu(jacobian(x, nu)[fr][:, fr].tocsc(), permc_spec="COLAMD").solve(R[fr])
    return x, hist


rng = np.random.default_rng(0)
x, dx = lift() + 0.1 * rng.standard_normal(N), rng.standard_normal(N)
for eps in (1e-3, 1e-5):
    fd = (residual(x + eps * dx, 1e-3) - residual(x - eps * dx, 1e-3)) / (2 * eps)
    err = np.linalg.norm(fd - jacobian(x, 1e-3) @ dx) / np.linalg.norm(fd)
    print(f"Jacobian FD check eps={eps:g}: rel err {err:.1e}")

print("Newton, Re = 20, from the boundary lift (u = 0 inside):")
t0 = time.time()
x, h = newton(1e-3, lift(), verbose=True)
wall = time.time() - t0
r = s.solve(tol=1e-10)
U, _ = unpack(x)
q = [np.log(h[i + 1] / h[i]) / np.log(h[i] / h[i - 1]) for i in range(1, len(h) - 1)]
print(f"  {len(h) - 1} iterations, {wall:.2f} s; observed orders {np.round(q, 2)}; Picard {r.iterations} its; "
      f"max|U_newton - U_picard| = {np.max(np.abs(U - r.U)):.1e}")

Mf = sp.block_diag([ops.M2, ops.M2, sp.csr_matrix((nv, nv))]).tocsr()[fr][:, fr]
sigma = 4.0j                                   # omega ~ 2 pi St Ubar / D ~ 3.4 at Ubar = 0.2, D = 0.1
for Re in res:                                 # continuation in Re (Ubar = 0.2 fixed, nu = Ubar D / Re)
    nu = 0.2 * 0.1 / Re
    t0 = time.time()
    x, h = newton(nu, x)
    tn, t0 = time.time() - t0, time.time()
    Jf = jacobian(x, nu)[fr][:, fr]
    lu = spla.splu((-Jf - sigma * Mf).astype(complex).tocsc(), permc_spec="COLAMD")
    op = spla.LinearOperator(Jf.shape, matvec=lambda v, lu=lu: lu.solve(Mf @ v), dtype=complex)
    lam = sigma + 1 / spla.eigs(op, k=6, which="LM", return_eigenvectors=False, tol=1e-10)
    lead = lam[np.argmax(lam.real)]
    print(f"Re={Re:5.1f}: Newton {len(h) - 1} its ({tn:.1f} s), eigs {time.time() - t0:.1f} s; leading lambda = "
          f"{lead.real:+.4f} {lead.imag:+.4f}i (St = {abs(lead.imag) / (2 * np.pi) * 0.1 / 0.2:.4f})")
