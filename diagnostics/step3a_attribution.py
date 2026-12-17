"""Which samples carry the damage?  Replace subsets of the study-window values by converged values (t_end=10, 8-10)."""
from stats_alt import *
from q2tools import *
X,S0,runs=load_campaign(); RL=[load(f"A_long_{i:02d}") for i in range(28)]
def st(r,te=10.0):
    h={k:np.asarray(v) for k,v in r["history"].items()}; m=h["t"]<=te+1e-9; h={k:v[m] for k,v in h.items()}; return orig_stats(h,te-2,0.1,(2/3)*r["params"]["U_max"])
S1={q:np.array([getattr(st(r),q) for r in RL]) for q in ["strouhal","cl_max","cl_rms","cd_mean","cd_max"]}
ts=np.load(DATA/"t_sat_28.npy")
subsets={"none (study)":[], "only #12 (still growing at t=6)":[12], "t_sat>5 s (4 samples)":list(np.where(ts>5)[0]), "t_sat>4 s (11 samples)":list(np.where(ts>4)[0]), "all 28":list(range(28))}
Q=["strouhal","cl_max","cl_rms","cd_mean","cd_max"]
print(f"{'values replaced by converged':36s}"+"".join(f"{q:>10s}" for q in Q)); out={}
for k,idx in subsets.items():
    S={q:S0[q].copy() for q in Q}
    for q in Q: S[q][idx]=S1[q][idx]
    out[k]={q:gp_q2(X,S[q])[0] for q in Q}; print(f"{k:36s}"+"".join(f"{out[k][q]:10.4f}" for q in Q))
json.dump(out,open(DATA/"step3a_attribution.json","w"),indent=1)
