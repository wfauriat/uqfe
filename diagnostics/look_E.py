from stats_alt import *
def pk(t,y):
    i=np.where((y[1:-1]>y[:-2])&(y[1:-1]>=y[2:])&(y[1:-1]>0))[0]+1; return t[i],y[i]
for k in ["E_sym_re100","E_sym_re70","E_re67_cy0.2"]:
    r=load(k); h=r["history"]; t=np.asarray(h["t"]); cl=np.asarray(h["cl"]); tp,yp=pk(t,cl); te=t[-1]
    o=orig_stats({a:np.asarray(b) for a,b in h.items()},te-4,0.1,(2/3)*r["params"]["U_max"])
    print(k,"Re=%.1f cy=%.3f"%(re_of(r["params"]["U_max"],r["params"]["nu"]),r["params"]["cy"]),"t_end",te,"| shedding",o.is_shedding,"St %.4f cl_max %.3f cl_rms %.3f"%(o.strouhal,o.cl_max,o.cl_rms),"| peak cl at t=6: %.3g, 10: %.3g, 16: %.3g, final: %.3g"%tuple(np.interp([6,10,16,te],tp,yp)))
    print("   first t with |cl|>0.05:", t[np.argmax(np.abs(cl)>0.05)] if np.any(np.abs(cl)>0.05) else None)
