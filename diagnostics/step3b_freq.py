"""(b) Frequency estimators on the same stored time series."""
from stats_alt import *
from q2tools import *
import sys
prefix, ts = sys.argv[1], float(sys.argv[2])   # e.g. camp 4.0   |  A_long 12.0
X=np.load(DATA/"sobol28_X.npy"); R=[load(f"{prefix}_{i:02d}") for i in range(28)]
rows=[freq_estimators(r["history"],ts,D=0.1,U_bar=(2/3)*X[i,0]) for i,r in enumerate(R)]
names=list(rows[0]); M=np.array([[r[n] for n in names] for r in rows])
print(f"{prefix}, stats from t={ts}: St by estimator")
print("i   Re    cy    "+" ".join(f"{n[:14]:>14s}" for n in names))
Re=re_of(X[:,0],X[:,1])
for i in np.argsort(Re): print(f"{i:2d} {Re[i]:6.1f} {X[i,2]:.4f} "+" ".join(f"{M[i,j]:14.5f}" for j in range(len(names))))
dev=np.nanmax(np.abs(M-M[:,[0]]),axis=1)
print("max |estimator - delivered| over estimators, per sample: median %.2e  max %.2e"%(np.median(dev),dev.max()))
print("St std across the 28 samples (delivered): %.5f"%M[:,0].std())
print("Q2 (5-fold GP, original inputs) using each estimator:")
for j,n in enumerate(names):
    ok=np.isfinite(M[:,j]);
    print(f"  {n:22s} {gp_q2(X[ok],M[ok,j])[0]:.4f}")
