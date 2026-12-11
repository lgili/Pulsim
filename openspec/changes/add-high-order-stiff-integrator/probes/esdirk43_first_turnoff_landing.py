"""The first diode turn-off of an ideal DCM buck lands 1.35e-12 s late on esdirk43.

Circuit: `python/tests/test_branch_form_trbdf2.py::_ideal_dcm_buck(periods=20)`
(24 V, ideal switch + branch-form ideal diode, 100 uH, 47 uF, 50 ohm, 30 %).
The diode turns off at i_L = 0 with di/dt ~ -9e4 A/s, so the stored landing
sample's i_L is the landing error times di/dt.

Measured 2026-12-11 (feat/3.2-finish, 3.1.0 build), identical on fuzz seeds 0..20:
  trbdf2    min i_L -1.63e-10 A (every turn-off: ~2e-15 s)
  esdirk43  min i_L -1.2838e-7 A at t = 7.998375437e-6 s (the FIRST turn-off,
            1.35e-12 s after trbdf2's 7.998374088e-6 s); the 19 later turn-offs
            -2.6e-10 A (~3e-15 s)
No reinit record on either. Open: why the first ESDIRK landing re-step is not
refined like the later ones (task 4.2: no dense-output bracket yet).

Run: PYTHONPATH=<tree>/build/python python3 esdirk43_first_turnoff_landing.py
"""
import sys
from pathlib import Path

import numpy as np

import pulsim as p

sys.path.append(str(Path(__file__).resolve().parents[4] / "python"))
from tests import test_branch_form_trbdf2 as m  # noqa: E402

orig = p.simulate
for integ in (None, "esdirk43"):
    def sim(*a, _i=integ, **k):
        if _i:
            k["integrator"] = _i
        return orig(*a, **k)
    p.simulate = sim
    r = m._ideal_dcm_buck(periods=20)
    p.simulate = orig
    t, iL = np.asarray(r.times), np.asarray(r.i("L"))
    neg = np.where(iL < -1e-12)[0]
    print(f"{integ or 'trbdf2':9s} min i_L {iL.min():.4e} A at t {t[np.argmin(iL)]:.12e} s; "
          f"{neg.size} negative landings, the others {np.sort(iL[neg])[1:3]}")
