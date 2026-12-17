"""Hypothesis-test batches (resumable: finished runs are skipped).  usage: step3_batches.py <stage>"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
PN = ("U_max","nu","cy")
def P(U,nu,cy): return dict(U_max=float(U),nu=float(nu),cy=float(cy))
LONG = dict(t_end=16.0, t_stats_start=12.0)
if __name__ == "__main__":
    stage = sys.argv[1]; X = np.load(DATA/"sobol28_X.npy"); jobs=[]
    if stage == "A":    # (a) all 28 samples, only t_end/t_stats changed
        jobs=[dict(key=f"A_long_{i:02d}", params=P(*x), settings=LONG) for i,x in enumerate(X)]
    elif stage == "B":  # (c) dt halved, study t_end, subset
        sub=[12,21,27,7,4,20,1,9]
        jobs=[dict(key=f"B_dt_{i:02d}", params=P(*X[i]), settings=dict(dt=0.000375)) for i in sub]
    elif stage == "C":  # (c) dt halved, long window, subset
        sub=[12,21,1,9]
        jobs=[dict(key=f"C_dtlong_{i:02d}", params=P(*X[i]), settings=dict(dt=0.000375, **LONG)) for i in sub]
    elif stage == "D":  # (e) cy sweep at Re=100, long window
        for cy in [0.185,0.1875,0.19,0.1925,0.195,0.1975,0.20,0.2025,0.2040,0.2045,0.2055,0.2060,0.2075,0.21,0.2125,0.215]:
            jobs.append(dict(key=f"D_cy_{cy:.5f}", params=P(1.5,1e-3,cy), settings=LONG))
    elif stage == "R":  # long Re sweep at cy=0.20
        for Re in [70,75,80,90,100,110]:
            jobs.append(dict(key=f"R_re_{Re:05.1f}", params=P(1.5*Re/100,1e-3,0.20), settings=LONG))
    elif stage == "E":  # onset at the symmetry line cy=H/2 and at the low-Re corner (very long)
        jobs=[dict(key="E_sym_re100", params=P(1.5,1e-3,0.205), settings=dict(t_end=30.0,t_stats_start=26.0)),
              dict(key="E_sym_re70", params=P(1.05,1e-3,0.205), settings=dict(t_end=30.0,t_stats_start=26.0)),
              dict(key="E_re67_cy0.2", params=P(1.25,1.25e-3,0.185+0.015), settings=dict(t_end=16.0,t_stats_start=12.0))]
    elif stage == "F":  # (d) fine mesh, dt as in the study's fine settings, long window (re-cut offline)
        pts=[("F_fine_re100_cy0.200",1.5,1e-3,0.20),("F_fine_re100_cy0.190",1.5,1e-3,0.19),("F_fine_re100_cy0.210",1.5,1e-3,0.21),
             ("F_fine_re080_cy0.200",1.2,1e-3,0.20),("F_fine_re120_cy0.200",1.8,1e-3,0.20)]
        jobs=[dict(key=k, params=P(U,nu,c), settings=dict(level="fine",dt=0.000625,t_end=12.0,t_stats_start=8.0)) for k,U,nu,c in pts]
    print(stage, len(jobs), "jobs"); run_jobs(jobs, workers=4)
