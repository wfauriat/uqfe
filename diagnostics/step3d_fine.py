"""(d) mesh resolution: fine vs campaign at matched physical points, with the stats window re-cut."""
from stats_alt import *
def cut(r,te): 
    h={k:np.asarray(v) for k,v in r["history"].items()}; m=h["t"]<=te+1e-9; return {k:v[m] for k,v in h.items()}
def st(r,te,ts): return orig_stats(cut(r,te),ts,0.1,(2/3)*r["params"]["U_max"])
pairs=[("F_fine_re100_cy0.200","R_re_100.0"),("F_fine_re100_cy0.190","D_cy_0.19000"),("F_fine_re100_cy0.210","D_cy_0.21000"),("F_fine_re080_cy0.200","R_re_080.0")]
print("runtimes fine:",[round(load(k)["runtime"]) for k,_ in pairs],"s; topology",load(pairs[0][0])["topology_hash"][:10])
def pk(t,y):
    i=np.where((y[1:-1]>y[:-2])&(y[1:-1]>=y[2:])&(y[1:-1]>0))[0]+1; return t[i],y[i]
print(f"{'point':24s}{'mesh/window':26s}{'St':>8s}{'cl_max':>8s}{'cl_rms':>8s}{'cd_mean':>9s}{'cd_max':>8s}  peak growth last period")
rows={}
for kf,kc in pairs:
    rf=load(kf)
    # fine at the study's fine window (5.5, 3.8) and at long window (12, 10)
    for lab,(te,ts) in {"fine  study win (5.5,3.8)":(5.5,3.8),"fine  long win (12,10)":(12.0,10.0)}.items():
        o=st(rf,te,ts); tp,yp=pk(np.asarray(cut(rf,te)["t"]),np.asarray(cut(rf,te)["cl"]))
        print(f"{kf[7:]:24s}{lab:26s}{o.strouhal:8.4f}{o.cl_max:8.3f}{o.cl_rms:8.3f}{o.cd_mean:9.4f}{o.cd_max:8.4f}  {100*(yp[-1]-yp[-2])/yp[-1]:6.2f}%")
        rows[(kf,lab)]=o
    if kc and kc.startswith(("R_","D_")):
        rc=load(kc); o=st(rc,16.0,14.0); print(f"{'':24s}{'campaign long (16,14)':26s}{o.strouhal:8.4f}{o.cl_max:8.3f}{o.cl_rms:8.3f}{o.cd_mean:9.4f}{o.cd_max:8.4f}")
        rows[(kf,"camp")]=o
print("\ncampaign/fine ratios on converged windows:")
for kf,kc in pairs:
    if (kf,"camp") in rows:
        a=rows[(kf,"camp")]; b=rows[(kf,"fine  long win (12,10)")]
        print(f"  {kf[7:]:22s} St {a.strouhal/b.strouhal:.4f}  cl_max {a.cl_max/b.cl_max:.3f}  cl_rms {a.cl_rms/b.cl_rms:.3f}  cd_mean {a.cd_mean/b.cd_mean:.4f}  cd_max {a.cd_max/b.cd_max:.4f}")
# onset time on fine
for kf,_ in pairs:
    r=load(kf); t=np.asarray(r["history"]["t"]); tp,yp=pk(t,np.asarray(r["history"]["cl"])); k=np.where(yp>=0.5*yp[-1])[0][0]; print(kf[7:],"fine t50=%.2f s"%tp[k], " fine cl peak at t=5.5: %.3f  final %.3f"%(np.interp(5.5,tp,yp),yp[-1]))
