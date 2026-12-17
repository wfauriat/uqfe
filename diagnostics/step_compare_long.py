from stats_alt import *
import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def cut(r,te=16.0):
    h={k:np.asarray(v) for k,v in r["history"].items()}; m=h["t"]<=te+1e-9; return {k:v[m] for k,v in h.items()}
def st(r,te=16.0,w=2.0): return orig_stats(cut(r,te),te-w,0.1,(2/3)*r["params"]["U_max"])
def pk(t,y):
    i=np.where((y[1:-1]>y[:-2])&(y[1:-1]>=y[2:])&(y[1:-1]>0))[0]+1; return t[i],y[i]
def t50(r):
    h=r["history"]; tp,yp=pk(np.asarray(h["t"]),np.asarray(h["cl"])); k=np.where(yp>=0.5*yp[-1])[0]; return tp[k[0]]
Rs=[load(Path(f).stem) for f in sorted(glob.glob(str(DATA/"re_*.pkl")))]
Rl=[load(Path(f).stem) for f in sorted(glob.glob(str(DATA/"R_re_*.pkl")))]
Cs=[load(Path(f).stem) for f in sorted(glob.glob(str(DATA/"cy_*.pkl")))]
Cl=[load(Path(f).stem) for f in sorted(glob.glob(str(DATA/"D_cy_*.pkl")))]
re=lambda r: re_of(r["params"]["U_max"],r["params"]["nu"])
fig,ax=plt.subplots(2,4,figsize=(19,8))
for j,q in enumerate(["strouhal","cl_max","cl_rms","cd_mean"]):
    a=ax[0,j]; a.plot([re(r) for r in Rs],[r["scalars"][q] for r in Rs],"o-",c="C3",label="study settings (t_end=6, stats 4-6)")
    a.plot([re(r) for r in Rl],[getattr(st(r),q) for r in Rl],"s-",c="k",label="converged (t_end=16, stats 14-16)"); a.set_xlabel("Re (cy=0.20)"); a.set_ylabel(q); a.grid(alpha=.3)
    a=ax[1,j]; xs=[r["params"]["cy"] for r in Cs]; a.plot(xs,[r["scalars"][q] if r["scalars"]["is_shedding"]>0.5 else np.nan for r in Cs],"o-",c="C3")
    a.plot([r["params"]["cy"] for r in Cl],[getattr(st(r),q) for r in Cl],"s-",c="k"); a.set_xlabel("cy (Re=100)"); a.set_ylabel(q); a.axvline(0.205,c="gray",ls=":"); a.grid(alpha=.3)
ax[0,0].legend(); fig.suptitle("Study-settings sweeps vs converged runs (identical solver, only run length / stats window differ)"); fig.tight_layout(); fig.savefig("fig_sweeps_vs_converged.png",dpi=100)
print("Re sweep, study vs converged:")
for rs in Rs:
    for rl in Rl:
        if abs(re(rs)-re(rl))<1e-6:
            c=st(rl); print(f" Re={re(rs):5.1f}: St {rs['scalars']['strouhal']:.4f}->{c.strouhal:.4f}  cl_max {rs['scalars']['cl_max']:.3f}->{c.cl_max:.3f}  cl_rms {rs['scalars']['cl_rms']:.3f}->{c.cl_rms:.3f}  cd_mean {rs['scalars']['cd_mean']:.4f}->{c.cd_mean:.4f}")
# onset time vs distance from the symmetry line (Re=100)
d=np.array([abs(0.205-r["params"]["cy"]) for r in Cl]); t=np.array([t50(r) for r in Cl]); o=np.argsort(d); 
print("\nRe=100: t50 (C_L envelope reaches 50% of final) vs delta=|H/2-cy|:"); 
for i in o: print(f"  delta={d[i]:.4f}  t50={t[i]:.2f}")
m=d>0; c=np.polyfit(np.log(d[m]),t[m],1); print("fit t50 = %.3f*ln(delta) + %.3f   => e-folding time %.3f s of the envelope, i.e. sigma=%.2f 1/s"%(c[0],c[1],-c[0],-1/c[0]))
# onset vs Re at cy=0.2 (long Re runs)
print("\ncy=0.20: t50 vs Re:",[(round(re(r),0),round(t50(r),2)) for r in Rl])
fig,a=plt.subplots(1,2,figsize=(11,4)); a[0].semilogx(d[m],t[m],"o"); xx=np.logspace(np.log10(d[m].min()),np.log10(d[m].max()),20); a[0].semilogx(xx,np.polyval(c,np.log(xx)),"--"); a[0].axhline(4,c="r",ls="--"); a[0].set_xlabel("|H/2 - cy| [m]"); a[0].set_ylabel("t50 [s]"); a[0].set_title("Re=100: onset time vs symmetry-breaking offset (log law)"); a[0].grid(alpha=.3)
a[1].plot([re(r) for r in Rl],[t50(r) for r in Rl],"o-"); a[1].axhline(4,c="r",ls="--",label="stats window start"); a[1].set_xlabel("Re (cy=0.20)"); a[1].set_ylabel("t50 [s]"); a[1].legend(); a[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig_onset_model.png",dpi=100)
