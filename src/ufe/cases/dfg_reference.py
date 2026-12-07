"""DFG benchmark reference data ("flow around a cylinder", 2D cases), checked at the source on 2026-12-07.

* Official estimated intervals for the "exact" values: Schäfer & Turek (1996), "Benchmark computations of laminar flow
  around a cylinder", Notes on Numerical Fluid Mechanics 52, Tables 3 (2D-1) and 4 (2D-2), as reproduced in the
  course document https://www2.karlin.mff.cuni.cz/~hron/NMMO403/dfg_benchmark_results.pdf.
  2D-2 definitions: c_D,max, c_L,max over a period, St = D f / U, Δp at t = t0 + 1/(2f) with t0 the time of c_L,max.
* High-accuracy 2D-1 values: Nabh (1998, spectral methods), as listed on the FeatFlow benchmark page
  https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html
* Hopf point of the steady branch (S3, criterion c7): **no literature value checked at the source for this geometry**
  (blockage D/H = 0.244, cylinder 0.005 below the channel axis, parabolic inflow).  The confined-cylinder literature
  (Chen, Pritchard & Tavener 1995; Sahin & Owens 2004; Kumar & Mittal 2006; Li & Zhang 2021, arXiv:2111.07498) uses
  Re = U_max D / nu = 1.5 Ubar D / nu and centred cylinders, and Re_c depends non-monotonically on the blockage; the
  values found (beta = 0.5: 123.6, beta = 0.75: 108.9, U_max-based) do not cover beta ~ 0.24.  Re_c is therefore
  verified internally (mesh convergence and IPCS growth rate, ``tests/test_s3_slow.py``); measured values in
  ``docs/verification/S3_RESULTS.md``.  The unconfined value (~46-47) does not apply here.
"""

BANDS = {
    "2d1": {"cd": (5.57, 5.59), "cl": (0.0104, 0.0110), "La": (0.0842, 0.0852), "dp": (0.1172, 0.1176)},
    "2d2": {"cd_max": (3.22, 3.24), "cl_max": (0.99, 1.01), "St": (0.295, 0.305), "dp_half": (2.46, 2.50)},
}
REFERENCE_2D1 = {"cd": 5.57953523384, "cl": 0.010618948146, "dp": 0.11752016697}


def in_band(case: str, values: dict) -> dict[str, bool]:
    """``{quantity: lower <= value <= upper}`` for the quantities of ``values`` that have a band."""
    return {k: lo <= values[k] <= hi for k, (lo, hi) in BANDS[case].items() if k in values}
