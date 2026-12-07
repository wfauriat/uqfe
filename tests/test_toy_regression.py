"""S1 definition of done: on the prototype's own mesh ufe reproduces toy/ (operators and an IPCS trajectory)."""

import os
import sys

import numpy as np
import pytest

TOY = os.path.join(os.path.dirname(__file__), "..", "toy")


@pytest.fixture(scope="module")
def toy_and_ufe():
    sys.path.insert(0, TOY)
    try:
        from fem import TaylorHood
        from mesh import DFG, distmesh
        from ns import IPCS as ToyIPCS
    finally:
        sys.path.remove(TOY)
    from ufe.cases import cylinder_channel as cc
    from ufe.fem import GeometryMap, Space
    from ufe.physics import TaylorHoodOperators
    from ufe.solvers import IPCS

    P, tri = distmesh(DFG, verbose=False)
    fe = TaylorHood(P, tri, DFG)
    m = cc.mesh_from_points(P, tri)
    geo = GeometryMap(m, 1)
    V, Q = Space(m, 2, geo), Space(m, 1, geo)
    ops = TaylorHoodOperators(V, Q)
    bc = {"inflow": cc.inflow_profile(DFG, 1.0, ramp=0.5), "wall": 0.0, "cylinder": 0.0}
    return fe, ops, ToyIPCS(fe, 1e-3, 5e-4, 1.0), IPCS(ops, 1e-3, 5e-4, bc, force_tags=("cylinder",)), Q


def test_operators_equal_to_roundoff(toy_and_ufe):
    fe, ops, *_ = toy_and_ufe
    assert np.array_equal(fe.t2d, ops.V.cell_dofs)
    for name in ("M2", "K2", "Kp", "Dx", "Dy", "Gx", "Gy"):
        A, B = getattr(fe, name), getattr(ops, name)
        assert abs(A - B).max() <= 1e-14 * abs(A).max(), name
    U = np.random.default_rng(0).standard_normal((fe.nd, 2))
    np.testing.assert_allclose(ops.convect_fast(U), fe.convect_fast(U), rtol=0, atol=1e-14 * abs(U).max())
    np.testing.assert_allclose(ops.convect(U), ops.convect_fast(U), rtol=0, atol=1e-14 * abs(U).max())


def test_ipcs_trajectory_matches(toy_and_ufe):
    from ufe.qoi import point_matrix
    fe, ops, toy, ours, Q = toy_and_ufe
    assert np.array_equal(fe.vel_dir, ours.B) and np.array_equal(fe.p_dir, np.setdiff1d(np.arange(fe.nv), ours.p_free))
    E = point_matrix(Q, [(0.15, 0.2), (0.25, 0.2)])
    h1, h2 = [], []
    for _ in range(400):
        h1.append(toy.step())
        ours.step()
        cd, cl = 2 * ours.forces["cylinder"] / 0.1
        pp = E @ ours.p
        h2.append((cd, cl, pp[0] - pp[1]))
    h1, h2 = np.array(h1), np.array(h2)
    assert np.max(np.abs(h1 - h2) / np.abs(h1).max(axis=0)) < 1e-9
