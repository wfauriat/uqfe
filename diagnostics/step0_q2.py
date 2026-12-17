from q2tools import *
X,S,runs = load_campaign()
print("status:", set(r["status"] for r in runs), "mean runtime", np.mean([r["runtime"] for r in runs]))
doc = {"delta_p_half_period":0.99988,"delta_p_mean":0.99952,"cd_max":0.97822,"cd_mean":0.94899,"strouhal":0.76626,"cl_max":0.28716,"cl_rms":0.06915}
t = table(X,S)
for q in QOIS: print(f"{q:22s} repro={t[q]:.5f}  doc={doc[q]:.5f}")
json.dump(t, open(DATA/"step0_q2.json","w"), indent=1)
