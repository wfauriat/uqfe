"""(e) Mesh-morphing noise with cy: converged (t_end=16, window 14-16 by re-cut) cy sweep at Re=100 vs smooth fits."""
from stats_alt import *
from q2tools import *
import glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
keys=sorted(Path(f).stem for f in glob.glob(str(DATA/"D_cy_*.pkl"))); R=[load(k) for k in keys]
cy=np.array([r["params"]["cy"] for r in R]); o=np.argsort(cy); cy=cy[o]; R=[R[i] for i in o]
def st(r,te=16.0): 
    h={k:np.asarray(v) for k,v in r["history"].items()}; m=h["t"]<=te; h={k:v[m] for k,v in h.items()}
    return orig_stats(h,te-2.0,0.1,(2/3)*r["params"]["U_max"])
S=[st(r) for r in R]
Q=["strouhal","cl_max","cl_rms","cd_mean","cd_max","delta_p_mean"]
Y={q:np.array([getattr(s,q) for s in S]) for q in Q}
# study-wide spread of each QoI (std over the 28 converged samples) to put noise in context
X=np.load(DATA/"sobol28_X.npy"); Rl=[load(f"A_long_{i:02d}") for i in range(28)]
Sl={q:np.array([getattr(orig_stats({k:np.asarray(v)[np.asarray(r['history']['t'])<=16] for k,v in r['history'].items()},14.0,0.1,(2/3)*r['params']['U_max']),q) for r in Rl]) for q in Q}
print("cy sweep, Re=100, converged window.   cy points:",len(cy))
print(f"{'QoI':14s}{'range over cy':>14s}{'std over 28 samples':>20s}{'resid RMS poly2':>16s}{'resid RMS poly3':>16s}{'max|resid| poly3':>17s}{'resid/std28':>12s}")
fig,ax=plt.subplots(2,3,figsize=(15,7))
for a,q in zip(ax.flat,Q):
    y=Y[q]; out=[]
    for d in (2,3):
        c=np.polyfit(cy-0.2,y,d); out.append(y-np.polyval(c,cy-0.2))
    print(f"{q:14s}{np.ptp(y):14.3e}{Sl[q].std():20.3e}{np.sqrt(np.mean(out[0]**2)):16.2e}{np.sqrt(np.mean(out[1]**2)):16.2e}{np.abs(out[1]).max():17.2e}{np.sqrt(np.mean(out[1]**2))/Sl[q].std():12.1e}")
    a.plot(cy,y,"o-",label="converged t_end=16"); a.plot(cy,y-out[1],"--",label="poly3 fit"); a.set_title(q); a.set_xlabel("cy"); a.axvline(0.205,c="k",ls=":"); a.grid(alpha=.3)
    # study-window values from the t_end=6 sweep for comparison
ax.flat[0].legend(); fig.tight_layout(); fig.savefig("fig_step3e_cy_long.png",dpi=105)
mq=json.load(open(DATA/"meshq_cy.json")); 
# smoothness of mesh metrics vs cy: second differences relative
for k in ["min_angle","max_aspect","h_near","h_wake","min_detJ"]:
    v=np.array([m[k] for m in mq]); c=np.array([m["cy"] for m in mq]); o2=np.argsort(c); v=v[o2]; c=c[o2]
    p=np.polyfit(c,v,3); print(f"mesh metric {k:10s}: range {np.ptp(v):.3e}, poly3 residual RMS {np.sqrt(np.mean((v-np.polyval(p,c))**2)):.2e}")
