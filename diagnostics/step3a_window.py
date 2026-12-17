"""(a) Window / saturation: re-cut the stored t_end=16 histories (same simulations, only the statistics window changes)."""
from stats_alt import *
from q2tools import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
X=np.load(DATA/"sobol28_X.npy"); R=[load(f"A_long_{i:02d}") for i in range(28)]
Re=re_of(X[:,0],X[:,1]); cy=X[:,2]
def stats_at(r,t_end,t_start):
    h={k:np.asarray(v) for k,v in r["history"].items()}; m=h["t"]<=t_end+1e-9
    h={k:v[m] for k,v in h.items()}
    return orig_stats(h,t_start,0.1,(2/3)*r["params"]["U_max"])
Q=["strouhal","cl_max","cl_rms","cd_mean","cd_max"]
res={}; 
print("A) fixed t_end=6 (as study), vary only t_stats_start  [same simulations truncated at t=6]")
for ts in [2.0,3.0,4.0,5.0]:
    S={q:np.array([getattr(stats_at(r,6.0,ts),{"strouhal":"strouhal","cl_max":"cl_max","cl_rms":"cl_rms","cd_mean":"cd_mean","cd_max":"cd_max"}[q]) for r in R]) for q in Q}
    res[f"t_end=6,start={ts}"]={q:gp_q2(X,S[q])[0] for q in Q}
print("B) vary t_end (window = last 2 s: t_start=t_end-2)")
for te in [6.0,8.0,10.0,12.0,14.0,16.0]:
    S={q:np.array([getattr(stats_at(r,te,te-2.0),q) for r in R]) for q in Q}
    res[f"t_end={te:g},start={te-2:g}"]={q:gp_q2(X,S[q])[0] for q in Q}
    if te==16.0: Sbest=S
print(f"{'case':28s}"+"".join(f"{q:>10s}" for q in Q))
for k,v in res.items(): print(f"{k:28s}"+"".join(f"{v[q]:10.4f}" for q in Q))
json.dump(res,open(DATA/"step3a_window_q2.json","w"),indent=1)
# saturation of the long runs
def peaks(t,y):
    i=np.where((y[1:-1]>y[:-2])&(y[1:-1]>=y[2:])&(y[1:-1]>0))[0]+1; return t[i],y[i]
sat=[]; 
for r in R:
    tp,yp=peaks(np.asarray(r["history"]["t"]),np.asarray(r["history"]["cl"])); sat.append((yp[-1]-yp[-2])/yp[-1])
print("long-run last-period C_L peak change: max |.| = %.2e%%"%(100*np.max(np.abs(sat))))
# when does each ORIGINAL window become valid?  time at which relative peak growth over one period drops <1%
def t_sat(r,tol=0.01):
    t=np.asarray(r["history"]["t"]); tp,yp=peaks(t,np.asarray(r["history"]["cl"]))
    g=np.abs(np.diff(yp))/yp[1:]; bad=np.where(g>tol)[0]; return tp[bad[-1]+1] if len(bad) else tp[0]
ts=np.array([t_sat(r) for r in R]); np.save(DATA/"t_sat_28.npy",ts)
# the same, for each sample's value at t_end=6/start=4 vs converged
S6={q:np.array([getattr(stats_at(r,6.0,4.0),q) for r in R]) for q in Q}
fig,ax=plt.subplots(1,3,figsize=(16,4.5))
sc=ax[0].scatter(Re,cy,c=ts,cmap="plasma",s=80); ax[0].axhline(0.205,c="k",ls=":"); plt.colorbar(sc,ax=ax[0],label="time at which C_L envelope growth <1%/period [s]")
ax[0].set_xlabel("Re"); ax[0].set_ylabel("cy"); ax[0].set_title("samples; red-ish: saturate after t=4 (stats start)")
bad=ts>4.0; 
for a,q in zip(ax[1:],["cl_rms","strouhal"]):
    a.scatter(Re[~bad],S6[q][~bad],c="C0",label="saturated before t=4"); a.scatter(Re[bad],S6[q][bad],c="C3",label="NOT saturated at t=4")
    a.scatter(Re,Sbest[q],marker="x",c="k",label="t_end=16 (window 14-16)"); a.set_xlabel("Re"); a.set_ylabel(q); a.legend(); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig_step3a_saturation.png",dpi=110)
print("samples with t_sat>4:",[(int(i),round(float(Re[i]),1),round(float(cy[i]),4),round(float(ts[i]),2)) for i in np.where(bad)[0]])
print("samples with t_sat>6:",[(int(i),round(float(ts[i]),2)) for i in np.where(ts>6)[0]])
