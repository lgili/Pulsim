"""Where esdirk43 lands a diode turn-off of the ideal DCM buck, against the run length.

Circuit: `python/tests/test_branch_form_trbdf2.py::_ideal_dcm_buck(periods)` (24 V,
ideal switch + branch-form ideal diode, 100 uH, 47 uF, 50 ohm, 30 %, rtol 1e-9). A
turn-off lands on the post-crossing side of i_L = 0; its time error is
|i_L| / |di/dt| with di/dt = -v_out / L while the diode conducts. The engine stops
locating when the bracket is below max(h_min, 1e-4 h) (loc_done,
trbdf2_transient.hpp), so the time error may reach 1e-4 of the landing step.

Measured 2026-12-11 (feat/3.2-finish, 3.1.0 build): worst time error over the run
and its landing step

    periods   trbdf2 (default)          esdirk43
          3   1.5e-13 s  h 1.4e-8 s     4.5e-14 s  h 1.8e-8 s
         10   4.1e-15 s  h 3.5e-9 s     1.3e-13 s  h 2.9e-8 s
         16   3.2e-15 s  h 5.1e-9 s     3.4e-13 s  h 3.8e-8 s   (at 138 us)
         20   1.8e-15 s  h 6.6e-9 s     1.4e-12 s  h 1.6e-7 s   (at 8 us)
         30   7.8e-15 s  h 9.9e-9 s     4.2e-12 s  h 2.0e-7 s   (at 28 us)
         50   4.2e-15 s  h 3.8e-9 s     1.3e-11 s  h 3.0e-7 s
        100   2.0e-15 s  h 6.5e-9 s     4.9e-11 s  h 6.1e-7 s

TR-BDF2 lands every turn-off after a 4-14 ns step whatever the run length;
esdirk43 lands some at the end of a step near h_max = t_end / 1000, so its time
error grows with the run length (roughly as the landing step squared). Both stay
within 1e-4 of the landing step (default <= 1.1e-5, esdirk43 <= 8.9e-5).

Run: PYTHONPATH=<tree>/build/python python3 esdirk43_turnoff_landing_sweep.py
"""
import sys
from pathlib import Path

import numpy as np

import pulsim as p

sys.path.append(str(Path(__file__).resolve().parents[4] / "python"))
from tests import test_branch_form_trbdf2 as m  # noqa: E402

orig = p.simulate
worst = {}
for integ in (None, "esdirk43"):
    for n in (3, 10, 16, 20, 30, 50, 100):
        def sim(*a, _i=integ, **k):
            if _i:
                k["integrator"] = _i
            return orig(*a, **k)
        p.simulate = sim
        try:
            r = m._ideal_dcm_buck(periods=n)
        finally:
            p.simulate = orig
        t, iL, vo = (np.asarray(a) for a in (r.times, r.i("L"), r.v("vout")))
        k = np.where(iL < 0)[0]
        t_err = -iL[k] / (vo[k] / 100e-6)
        h = t[k] - t[k - 1]
        j = int(np.argmax(t_err))
        worst[(integ, n)] = t_err[j]
        print(f"{integ or 'trbdf2':9s} periods {n:3d}: time error {t_err[j]:.1e} s at "
              f"{t[k[j]] * 1e6:6.1f} us, landing step {h[j]:.1e} s, max t_err/h "
              f"{(t_err / h).max():.1e}, {k.size} turn-offs")
        assert (t_err <= 1e-4 * h).all()
# the growth with the run length (bands about the measured values above)
assert worst[("esdirk43", 100)] > 10 * worst[("esdirk43", 20)] > 10 * worst[(None, 20)]
