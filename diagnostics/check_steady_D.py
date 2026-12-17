"""Which diameter normalises C_D / C_L in the steady study? Recover D_eff = F_D / (0.5 Ubar^2 C_D)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *
from ufe.geometry import DFGGeometry
from ufe.mesh import generate_dfg_mesh
from ufe.steady import SteadyConfig, solve_steady_ns
for rx in (0.045, 0.05, 0.055):
    g = DFGGeometry(cy=0.2, rx=rx, ry=rx)   # exactly how scripts/run_steady_study.py::_evaluate_dfg builds it
    m = generate_dfg_mesh("coarse", g)
    r = solve_steady_ns(m, SteadyConfig(nu=1e-3, u_max=0.3), geometry=g)
    q = r.qois; ub = (2/3)*0.3
    print(f"rx={rx}: actual diameter={2*rx:.3f}  D_eff=F_D/(0.5 Ubar^2 C_D)={q['F_D']/(0.5*ub**2*q['C_D']):.5f}  D_eff(lift)={q['F_L']/(0.5*ub**2*q['C_L']) if abs(q['C_L'])>1e-12 else float('nan'):.5f}  C_D={q['C_D']:.4f}")
