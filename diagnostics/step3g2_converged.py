"""(g) Is the surrogate fit the problem?  Vary GP config / inputs on the CORRECTED data (same 28 samples, t_end=10, stats window 8-10)."""
from q2tools import *
from uqkit.surrogates import GaussianProcessSurrogate, cross_validate_surrogate, q2_score
from stats_alt import *
X=np.load(DATA/"sobol28_X.npy"); RL=[load(f"A_long_{i:02d}") for i in range(28)]
def _st(r,te=10.0):
    h={k:np.asarray(v) for k,v in r["history"].items()}; m=h["t"]<=te+1e-9; h={k:v[m] for k,v in h.items()}; return orig_stats(h,te-2,0.1,(2/3)*r["params"]["U_max"])
SO=[_st(r) for r in RL]; S={q:np.array([getattr(s,q) for s in SO]) for q in ["strouhal","cl_max","cl_rms","cd_mean","cd_max"]}
Re=re_of(X[:,0],X[:,1]); cy=X[:,2]
Q=["strouhal","cl_max","cl_rms","cd_mean","cd_max"]
def q2(Xin,y,kernel="matern52",mean="constant",nr=3,opt_noise=False,noise=1e-8,split=5,seed=42):
    f=lambda: GaussianProcessSurrogate(kernel=kernel,mean=mean,n_restarts=nr,seed=seed,optimize_noise=opt_noise,noise_variance=noise)
    return cross_validate_surrogate(f,Xin,y,n_splits=split,seed=42).q2
variants={
 "baseline (Umax,nu,cy) matern52 const":lambda y:q2(X,y),
 "inputs (Re,cy)":lambda y:q2(np.c_[Re,cy],y),
 "inputs (log Re,cy)":lambda y:q2(np.c_[np.log(Re),cy],y),
 "inputs (Re, |cy-H/2|)":lambda y:q2(np.c_[Re,np.abs(cy-0.205)],y),
 "kernel rbf":lambda y:q2(X,y,kernel="rbf"),
 "kernel matern32":lambda y:q2(X,y,kernel="matern32"),
 "mean linear":lambda y:q2(X,y,mean="linear"),
 "optimise noise":lambda y:q2(X,y,opt_noise=True),
 "n_restarts=20":lambda y:q2(X,y,nr=20),
 "LOO CV":lambda y:q2(X,y,split="loo"),
 "(Re,cy), linear mean, optimise noise":lambda y:q2(np.c_[Re,cy],y,mean="linear",opt_noise=True),
}
res={}
print(f"{'variant':45s}"+"".join(f"{q:>10s}" for q in Q))
for k,fn in variants.items():
    res[k]={q:fn(S[q]) for q in Q}; print(f"{k:45s}"+"".join(f"{res[k][q]:10.4f}" for q in Q),flush=True)
# fitted hyperparameters on full data (baseline), scaled inputs
print("\nfull-data GP hyperparameters, baseline inputs (lengthscales in unit-cube units: Umax, nu, cy):")
for q in ["strouhal","cl_max","cl_rms"]:
    g=GaussianProcessSurrogate(kernel="matern52",mean="constant",n_restarts=3,seed=42).fit(X,S[q]); print(q,np.round(g.lengthscales_,3),"sf2",round(g.signal_variance_,3),"noise",g.noise_variance_)
json.dump(res,open(DATA/"step3g_converged_tend10.json","w"),indent=1)
