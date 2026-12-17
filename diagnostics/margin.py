from stats_alt import *
def pk(t,y):
    i=np.where((y[1:-1]>y[:-2])&(y[1:-1]>=y[2:])&(y[1:-1]>0))[0]+1; return t[i],y[i]
ts=np.load(DATA/"t_sat_28.npy"); print("t_sat (last time C_L peak grows >1pct per period) over 28: max %.2f, 2nd %.2f, n>4: %d, n>6: %d"%(ts.max(),np.sort(ts)[-2],(ts>4).sum(),(ts>6).sum()))
for te in (8,10):
    g=[]
    for i in range(28):
        r=load(f"A_long_{i:02d}"); t=np.asarray(r["history"]["t"]); m=t<=te; tp,yp=pk(t[m],np.asarray(r["history"]["cl"])[m]); g.append(abs(yp[-1]-yp[-2])/yp[-1])
    print(f"t_end={te}: max last-period C_L-peak change over 28 = {100*max(g):.3f}%")
