from q2tools import *
from meshq import mesh_quality
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, glob
def peaks(t,y):
    i=np.where((y[1:-1]>y[:-2])&(y[1:-1]>=y[2:])&(y[1:-1]>0))[0]+1
    return t[i],y[i]
def sat_metric(r):
    """relative change in C_L peak height over the last shedding period (0 = saturated)."""
    h=r["history"]; tp,yp=peaks(h["t"],h["cl"])
    if len(yp)<3: return np.nan
    return (yp[-1]-yp[-2])/yp[-1]
def onset_time(r, frac=0.5):
    """first time the C_L envelope reaches frac of its final peak."""
    h=r["history"]; tp,yp=peaks(h["t"],h["cl"])
    k=np.where(yp>=frac*yp[-1])[0]; return tp[k[0]] if len(k) else np.nan
def collect(prefix):
    keys=sorted(Path(f).stem for f in glob.glob(str(DATA/f"{prefix}_*.pkl")))
    return [load(k) for k in keys]
QQ=["strouhal","cl_max","cl_rms","cd_mean"]
for name,prefix,xf,xl in [("Re","re",lambda r:re_of(r["params"]["U_max"],r["params"]["nu"]),"Re"),("cy","cy",lambda r:r["params"]["cy"],"cy [m]")]:
    R=collect(prefix); x=np.array([xf(r) for r in R])
    fig,ax=plt.subplots(2,3,figsize=(15,8))
    for a,q in zip(ax.flat,QQ):
        v=np.array([r["scalars"][q] if r["scalars"]["is_shedding"]>0.5 else np.nan for r in R]); a.plot(x,v,"o-"); a.plot(x[np.isnan(v)],[np.nanmin(v)]*int(np.isnan(v).sum()),"rx",ms=10,label="no shedding detected (reported as 0)"); a.set_xlabel(xl); a.set_ylabel(q); a.grid(alpha=.3)
    a=ax.flat[4]; a.plot(x,[100*sat_metric(r) for r in R],"o-"); a.set_ylabel("last-period change of C_L peak [%]"); a.set_xlabel(xl); a.grid(alpha=.3); a.axhline(0,c="k",lw=.5)
    a=ax.flat[5]; a.plot(x,[onset_time(r) for r in R],"o-"); a.axhline(4,c="r",ls="--",label="stats start t=4"); a.set_ylabel("t at which |C_L| envelope reaches 50% of final"); a.set_xlabel(xl); a.legend(); a.grid(alpha=.3)
    fig.suptitle(f"{name} sweep, study settings (campaign mesh, dt=7.5e-4, t_end=6, stats from t=4)"); fig.tight_layout(); fig.savefig(f"fig_step_{name}_sweep.png",dpi=110)
    print(f"--- {name} sweep"); print(f"{xl:>8s} St      clmax  clrms  cdmean  satΔ%   t50")
    for xi,r in zip(x,R):
        s=r["scalars"]; print(f"{xi:8.4f} {s['strouhal']:.4f} {s['cl_max']:.3f} {s['cl_rms']:.3f} {s['cd_mean']:.4f} {100*sat_metric(r):6.2f} {onset_time(r):.2f}")
# mesh quality vs cy
cys=[r["params"]["cy"] for r in collect("cy")]
mq=[mesh_quality(c) for c in cys]; json.dump(mq,open(DATA/"meshq_cy.json","w"),indent=1)
print("topology hashes:",set(m["topo"] for m in mq)); 
for k in ["n_tri","min_detJ","min_angle","max_angle","max_aspect","min_edge","h_near","h_wake","area_total"]:
    v=np.array([m[k] for m in mq]); print(f"{k:10s} min={v.min():.6g} max={v.max():.6g}")
fig,ax=plt.subplots(1,4,figsize=(16,3.5))
for a,k in zip(ax,["min_detJ","min_angle","max_aspect","h_near"]):
    a.plot(cys,[m[k] for m in mq],"o-"); a.set_title(k); a.set_xlabel("cy"); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig_step2_meshquality.png",dpi=100)
