"""(f) Unit test of the statistics code on synthetic signals with known St, cl_max, cl_rms."""
from stats_alt import *
dt=7.5e-4; t=np.arange(1,6001)*dt
rows=[]
for name,env in [("saturated A=0.7",lambda t:0.7+0*t),
                 ("growing exp (sigma=0.9/s, reaches saturation only at t=6.9) -> unsaturated window", lambda t:0.7*np.minimum(1,0.002*np.exp(0.9*t)))]:
    for f,m in [(2.93,0.0),(2.93,0.2)]:   # f -> St = f*0.1/1.0
        cl=m+env(t)*np.sin(2*np.pi*f*t)
        h=dict(t=t,cd=3+0.0*t,cl=cl,dp=0*t)
        o=orig_stats(h,4.0)
        A=env(t)[-1]
        print(f"{name:48s} m={m}: St={o.strouhal:.5f} (true {f*0.1:.5f}) cl_max={o.cl_max:.4f} (sat. true {m+0.7:.4f}) cl_rms={o.cl_rms:.4f} (sat. true {0.7/np.sqrt(2):.4f})")
