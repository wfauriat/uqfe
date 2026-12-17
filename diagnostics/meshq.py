import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
def mesh_quality(cy, level="campaign", U=1.5, nu=1e-3):
    from ufe.parametric import ParametricCase, build_validated_mesh
    m = build_validated_mesh(ParametricCase(U_max=U, nu=nu, cy=cy), level=level, quad_degree=5)
    mesh = m.mesh; T = mesh.triangles[:, :3]; P = mesh.nodes
    a,b,c = P[T[:,0]],P[T[:,1]],P[T[:,2]]
    e = np.stack([np.hypot(*(b-a).T), np.hypot(*(c-b).T), np.hypot(*(a-c).T)],1)
    area = 0.5*((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]))
    # min angle via law of cosines
    def ang(x,y,z): return np.degrees(np.arccos(np.clip((x*x+y*y-z*z)/(2*x*y),-1,1)))
    angs = np.stack([ang(e[:,0],e[:,2],e[:,1]), ang(e[:,0],e[:,1],e[:,2]), ang(e[:,1],e[:,2],e[:,0])],1)
    # element size near cylinder (centroids within 0.1 of cylinder centre)
    cen=(a+b+c)/3; r=np.hypot(cen[:,0]-0.2, cen[:,1]-cy)
    near = r<0.1
    wake = (cen[:,0]>0.3)&(cen[:,0]<1.0)&(abs(cen[:,1]-cy)<0.1)
    return dict(cy=cy, ok=m.ok, topo=m.topology_hash[:12], n_tri=mesh.n_triangles, n_p2=mesh.n_p2_nodes,
        min_detJ=m.min_det_j, min_angle=float(angs.min()), max_angle=float(angs.max()),
        max_aspect=float((e.max(1)/e.min(1)).max()), min_edge=float(e.min()), max_edge=float(e.max()),
        h_near=float(np.mean(e[near].max(1))), h_wake=float(np.mean(e[wake].max(1))),
        min_area=float(area.min()), area_total=float(area.sum()), n_curved=int(len(mesh.curved_triangles)))
