import numpy as np
import pytest

from ufe.cases import cylinder_channel as cc
from ufe.mesh import Mesh, MeshError, annulus, min_angles, rectangle


def test_rectangle_and_annulus_topology():
    m = rectangle(5, 4, jitter=0.2)
    assert (m.nv, m.nt) == (30, 40) and m.tags == ["bottom", "left", "right", "top"]
    assert m.ne == m.nv + m.nt - 1                       # Euler, simply connected
    a = annulus(3, 24)
    assert a.tags == ["inner", "outer"] and a.ne == a.nv + a.nt      # one hole
    assert np.allclose(a.curves["outer"].distance(a.points[a.vertices_of("outer")]), 0)


def test_mesh_id_and_io(tmp_path):
    m = rectangle(4, 4)
    assert rectangle(4, 4).mesh_id == m.mesh_id != rectangle(4, 5).mesh_id
    m.save(tmp_path / "m.npz")
    m2 = Mesh.load(tmp_path / "m.npz")
    assert m2.mesh_id == m.mesh_id and np.array_equal(m2.cells, m.cells)
    a = annulus(2, 12)
    a.save(tmp_path / "a.npz")
    assert Mesh.load(tmp_path / "a.npz").curves == a.curves


def test_invalid_meshes_raise():
    m = rectangle(2, 2)
    with pytest.raises(MeshError, match="counter-clockwise"):
        Mesh(m.points, m.cells[:, ::-1], m.facets, m.facet_tags)
    with pytest.raises(MeshError, match="boundary edges"):
        Mesh(m.points, m.cells, m.facets[:-1], m.facet_tags[:-1])
    with pytest.raises(MeshError, match="could not be tagged"):
        Mesh.from_triangulation(m.points, m.cells, lambda a, b: np.full(len(a), ""))


def test_dfg_mesh(dfg2d2):
    m = cc.make_mesh(dfg2d2.mesh)
    assert m.tags == ["cylinder", "inflow", "outflow", "wall"]
    assert min_angles(m.points, m.cells).min() > 25
    g = cc.DFG
    for x in ((g["cx"] - g["R"], g["cy"]), (g["cx"] + g["R"], g["cy"])):      # probe points are vertices
        assert np.min(np.hypot(*(m.points - x).T)) < 1e-14
    assert cc.make_mesh(dfg2d2.mesh) is m                                     # cached, deterministic
    with pytest.raises(MeshError, match="unknown mesh level"):
        cc.make_mesh(dfg2d2.replace(mesh={"level": "nope"}).mesh)
