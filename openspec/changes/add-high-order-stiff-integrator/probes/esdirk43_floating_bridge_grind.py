"""esdirk43 cannot finish the floating diode bridge that TR-BDF2 runs in milliseconds.

Circuit: `python/tests/test_bridge_ground_truth.py::_bridge` (325 V 50 Hz, 0.5 ohm +
1 mH, four diodes, 470 uF || 100 ohm floating on a 1 Mohm tie), t_end 40 ms,
rtol 1e-7, atol 1e-10, the first rounding draw of
`test_trbdf2_monotone_times.py::test_floating_bridge_times_increase_under_rounding_fuzz`.

Measured 2026-12-11 (feat/3.2-finish, 3.1.0 build): see ABORT below; the default
integrator finishes both forms (~2960 rows). The conductance form peaks near 1 GB
before its abort: run it alone, under tools/guard.py.

Run: PYTHONPATH=<tree>/build/python python3 esdirk43_floating_bridge_grind.py branch|conductance
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import pulsim as p

sys.path.append(str(Path(__file__).resolve().parents[4] / "python"))
from tests.test_bridge_ground_truth import _bridge  # noqa: E402

# form -> (abort-time band [s], text of the refusal)
ABORT = {"branch": ((16.0e-3, 16.1e-3), "advanced only"),
         "conductance": ((16.2e-3, 16.35e-3), "max_steps")}

form = sys.argv[1]
d = np.random.default_rng(20261119).uniform(-1, 1, 6) * 1e-13
for integ in (None, "esdirk43"):
    kw = {"integrator": integ} if integ else {}
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = p.simulate(_bridge(d, form), t_end=40e-3, engine="trbdf2",
                           rtol=1e-7, atol=1e-10, **kw)
            print(f"{integ or 'trbdf2':9s} {form}: finished, {len(r.times)} rows, "
                  f"{time.perf_counter() - t0:.2f} s")
            assert integ is None, "esdirk43 finished: the defect is gone"
        except p.SimulationAborted as e:
            t_ab = float(np.asarray(e.partial.times)[-1])
            print(f"{integ or 'trbdf2':9s} {form}: ABORTED at t = {t_ab:.6e} s after "
                  f"{time.perf_counter() - t0:.2f} s: {str(e)[:160]}")
            (lo, hi), text = ABORT[form]
            assert integ == "esdirk43" and lo <= t_ab <= hi and text in str(e), (t_ab, str(e)[:200])
