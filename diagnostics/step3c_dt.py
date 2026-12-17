"""(c) time step halved (dt 7.5e-4 -> 3.75e-4), one change at a time."""
from q2tools import *
X=np.load(DATA/"sobol28_X.npy"); Q=["strouhal","cl_max","cl_rms","cd_mean","cd_max","delta_p_mean"]
def cmp(base,new,idxs,label):
    print(f"\n{label}\n idx   Re     cy    "+"  ".join(f"{q:>20s}" for q in Q[:5]))
    rel=[]
    for i in idxs:
        a=load(f"{base}_{i:02d}")["scalars"]; b=load(f"{new}_{i:02d}")["scalars"]; Re=re_of(X[i,0],X[i,1])
        print(f"{i:3d} {Re:6.1f} {X[i,2]:.4f} "+"  ".join(f"{a[q]:8.4f}->{b[q]:8.4f}" for q in Q[:5]))
        rel.append([(b[q]-a[q])/a[q] for q in Q])
    rel=np.array(rel); print("  max |rel. change|:",{q:f"{np.abs(rel[:,k]).max():.2e}" for k,q in enumerate(Q)})
cmp("camp","B_dt",[12,21,27,7,4,20,1,9],"study window (t_end=6, start 4): dt 7.5e-4 -> 3.75e-4")
cmp("A_long","C_dtlong",[12,21,1,9],"long window (t_end=16, start 12): dt 7.5e-4 -> 3.75e-4")
