"""``pwl``: a run whose t_end is off the dt grid ends with one short step at t_end.

The run used to stop at the last grid point <= t_end, so no step covered (t_last, t_end]
and a window to t_end read -1.5 ... -3.2 % (RC 1 kOhm / 1 nF at dt 0.1 us to 1.05 us:
the charge -2.8 %). One final step of t_end - t_last now ends the run at t_end.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import pulsim as p


def _rc(t_end, dt=1e-7, **kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R", "in", "c", 1e3)
    b.add_capacitor("C", "c", "gnd", 1e-9, 0.0)
    return p.simulate(b, t_end, engine="pwl", dt=dt, **kw)


def test_the_run_ends_at_t_end_and_its_charge_is_the_closed_form():
    r = _rc(1.05e-6)
    t = np.asarray(r.times)
    assert t[-1] == pytest.approx(1.05e-6, rel=1e-12)
    assert len(t) == 12                                   # 11 grid rows + the short step
    q = -r.integral("i(V)", 0.0, 1.05e-6)                 # charge into C
    exact = 1e-9 * (1.0 - math.exp(-1.05))
    # the trapezoid's own error at dt = tau/10 is 4e-4 (it reads 4.1e-4 at the grid point
    # 1.0 us); before, the run stopped at 1.0 us and read -2.8 %
    assert q == pytest.approx(exact, rel=2e-3)
    assert float(r.v("c")[-1]) == pytest.approx(1.0 - math.exp(-1.05), rel=2e-3)


def test_a_run_on_the_grid_keeps_its_rows():
    r = _rc(1.0e-6)
    t = np.asarray(r.times)
    assert len(t) == 11 and t[-1] == pytest.approx(1.0e-6, rel=1e-12)
