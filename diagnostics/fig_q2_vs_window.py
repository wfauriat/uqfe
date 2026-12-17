from stats_alt import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
res=json.load(open(DATA/"step3a_window_q2.json"))
keys=[k for k in res if k.startswith("t_end=") and ",start=" in k]
b=[k for k in keys if k.split(",")[1] in ("start=4","start=6","start=8","start=10","start=12","start=14") and float(k.split(",")[0][6:])-float(k.split("=")[-1])==2.0]
fig,ax=plt.subplots(1,2,figsize=(13,4.5))
for q in ["strouhal","cl_max","cl_rms","cd_mean","cd_max"]:
    ax[0].plot([float(k.split(",")[0][6:]) for k in b],[res[k][q] for k in b],"o-",label=q)
ax[0].set_xlabel("t_end [s]  (stats window = last 2 s)"); ax[0].set_ylabel("5-fold GP Q2 (same 28 simulations)"); ax[0].set_ylim(-0.05,1.05); ax[0].axvline(6,c="r",ls="--"); ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_title("Q2 vs run length")
R=[load(f"A_long_{i:02d}") for i in (12,1)]
for r,l in zip(R,["#12  Re=72.5 cy=0.2044 (study Q2 outlier)","#1   Re=103.9 cy=0.2000 (typical)"]):
    ax[1].plot(r["history"]["t"],r["history"]["cl"],lw=.6,label=l)
ax[1].axvspan(4,6,color="r",alpha=.12,label="study stats window"); ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("C_L"); ax[1].legend(fontsize=8); ax[1].set_title("C_L histories"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig_q2_vs_window.png",dpi=105)
