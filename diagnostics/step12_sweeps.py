import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
if __name__ == "__main__":
    jobs=[]
    for Re in np.arange(70,110.01,2.5):  # 17 points
        jobs.append(dict(key=f"re_{Re:05.1f}", params=dict(U_max=1.5*Re/100, nu=1e-3, cy=0.20)))
    cys = sorted(set(np.round(np.concatenate([np.arange(0.185,0.2151,0.0025),[0.2040,0.2045,0.2055,0.2060]]),5)))
    for cy in cys:
        jobs.append(dict(key=f"cy_{cy:.5f}", params=dict(U_max=1.5, nu=1e-3, cy=float(cy))))
    print(len(jobs),"jobs")
    run_jobs(jobs, workers=4)
