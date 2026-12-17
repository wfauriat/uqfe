from stats_alt import *
r=load("F_fine_re100_cy0.200"); h={k:np.asarray(v) for k,v in r["history"].items()}
m=h["t"]<=5.5; o=orig_stats({k:v[m] for k,v in h.items()},3.8,0.1,1.0); print("fine nominal (5.5,3.8): dp_mean %.4f dp_half %.4f cd_max %.4f"%(o.delta_p_mean,o.delta_p_half_period,o.cd_max))
for k in ["D_cy_0.20450","D_cy_0.20550","E_sym_re100"]:
    r=load(k); h={a:np.asarray(b) for a,b in r["history"].items()}; te=16.0; m=h["t"]<=te; o=orig_stats({a:b[m] for a,b in h.items()},te-2,0.1,1.0); print(k,"cl_max(t_end16) %.4f is_shedding %s"%(o.cl_max,o.is_shedding))
r=load("camp_12"); print("camp_12 period/ n_periods:",r["scalars"]["period"],r["scalars"]["n_periods"])
for i in (1,12): r=load(f"camp_{i:02d}"); print(i,"window ≈",6-3*r["scalars"]["period"],"–6")
