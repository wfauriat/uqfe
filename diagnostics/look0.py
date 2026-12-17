from q2tools import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
X,S,runs = load_campaign()
Re = re_of(X[:,0],X[:,1]); cy=X[:,2]
o=np.argsort(Re)
print("i   Re    cy     St     clmax  clrms  cdmean  nper")
for i in o: print(f"{i:2d} {Re[i]:6.1f} {cy[i]:.4f} {S['strouhal'][i]:.4f} {S['cl_max'][i]:.3f} {S['cl_rms'][i]:.3f} {S['cd_mean'][i]:.3f} {S['n_periods'][i]:.0f}")
fig,ax=plt.subplots(2,2,figsize=(12,8))
for k,q in enumerate(["strouhal","cl_max","cl_rms","cd_mean"]):
    a=ax.flat[k]; sc=a.scatter(Re,S[q],c=cy,cmap="viridis"); a.set_xlabel("Re");a.set_ylabel(q)
plt.colorbar(sc,ax=ax,label="cy"); fig.savefig("fig_step0_scatter.png",dpi=110)
fig,ax=plt.subplots(7,4,figsize=(18,18),sharex=True)
for i,r in enumerate(runs):
    a=ax.flat[i]; h=r["history"]; a.plot(h["t"],h["cl"],lw=.5); a.axvline(4,c="r",lw=.5); a.set_title(f"{i} Re={Re[i]:.0f} cy={cy[i]:.3f}",fontsize=8)
fig.savefig("fig_step0_cl_histories.png",dpi=70)
