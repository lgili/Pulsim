"""The prototype oracles of the ideal switch on the exact engine, run from rest.

add-exact-propagator-strategy 18.2, add-complementarity-mode-selection 6.5 and
add-branch-form-ideal-switch 8.2 (the parts the engine can pose today). Every
switch and diode is ideal (R_on = 0, g_off = 0). References:

- DCM buck (24 V, 100 uH, 47 uF, 50 ohm, D = 0.3, 100 kHz): the 40-digit orbit
  of add-branch-form-ideal-switch/probes/ideal_dcm_buck.py, v_C = 8.9963970815477 V
  at the rising edge, diode off at 0.79983739563545*T, Floquet multipliers 0 and
  0.9889768767 (the monodromy with the projection saltation).
- CCM boost (12 V, 100 uH, 47 uF, 50 ohm, D = 0.5, 100 kHz): the mpmath orbit of
  add-complementarity-mode-selection/probes/lcp_cases.py (iv), v_C = 24.02019756285 V,
  i_L = 0.6596805174426 A at the rising edge.

Bands are the tasks' (1e-9 V, 1e-9 A, 1e-11*T, 1e-8). Measured on macOS
(2026-12-10): DCM buck v_C +4.4e-12 V, turn-off +6.5e-13*T; boost -1.9e-12 V,
-5.9e-13 A; multipliers 1.1e-16 and -1.2e-10 off. The exact engine solves each
mode in closed form and both orbits contract, so round-off does not accumulate
over the run; the same 1e-9 V absolute bands already hold on every CI platform
in test_exact_branch_form.py.
"""
import warnings

import numpy as np
import pytest

import pulsim as p

T = 1e-5
VC_DCM, TAU_DCM = 8.9963970815477, 0.79983739563545
MU_DCM = 0.9889768767
VC_BOOST, IL_BOOST = 24.02019756285, 0.6596805174426


def _diode(b, name, a, k):
    b.add_diode(name, a, k, None, 0.0, 0.0, 0.0, form="branch", R_on=0.0)


def _buck(vC0=0.0, iL0=0.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_ideal_switch("S", "vin", "sw", 0.0, 0.0)
    _diode(b, "D1", "gnd", "sw")
    b.add_inductor("L", "sw", "vout", 100e-6, iL0)
    b.add_capacitor("C", "vout", "gnd", 47e-6, vC0)
    b.add_resistor("R", "vout", "gnd", 50.0)
    return b


def _run(b, t_end, D):
    sf = p.make_pwm_switch_fn(1 / T, D, b.switch_index_of("S"), b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t_end, engine="dsed", switch_fn=sf)


def _row_at(r, t):
    times = np.asarray(r.times)
    k = int(np.argmin(np.abs(times - t)))
    assert times[k] == pytest.approx(t, abs=1e-15)   # the edge is a stored row
    return k


def test_dcm_buck_from_rest_reaches_the_40_digit_orbit():
    n = 4000
    r = _run(_buck(), n * T, 0.3)
    k = _row_at(r, (n - 1) * T)
    assert abs(np.asarray(r.v("vout"))[k] - VC_DCM) <= 1e-9
    et = np.asarray(r.event_times)
    last = et[et > (n - 1) * T + 0.3 * T + 1e-12] - (n - 1) * T
    assert len(last) == 1     # the diode's turn-off is the period's only event after the gate's fall
    assert abs(last[0] / T - TAU_DCM) <= 1e-11
    assert len(r.reinit_records) == 0   # every turn-off is a located zero, none impulsive


def test_ccm_boost_from_rest_reaches_the_mpmath_orbit():
    n = 20000
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L", "vin", "sw", 100e-6)
    b.add_ideal_switch("S", "sw", "gnd", 0.0, 0.0)
    _diode(b, "D1", "sw", "out")
    b.add_capacitor("C", "out", "gnd", 47e-6, 0.0)
    b.add_resistor("R", "out", "gnd", 50.0)
    r = _run(b, n * T, 0.5)
    k = _row_at(r, (n - 1) * T)
    assert abs(np.asarray(r.v("out"))[k] - VC_BOOST) <= 1e-9
    assert abs(np.asarray(r.i("L"))[k] - IL_BOOST) <= 1e-9


def test_dcm_buck_floquet_multipliers_from_the_exact_period_map():
    """periodic_steady_state refuses the ideal DCM buck (the idle interval's i_L is a
    dependent state, add-branch-form-ideal-switch 8.1), so the monodromy is read by
    central differences of one exact period from the orbit. The map is piecewise
    smooth around the orbit (the events move, the modes do not), so eps = 1e-4 V /
    1e-5 A leaves a truncation far below the band."""
    def period(dv, di):
        r = _run(_buck(VC_DCM + dv, di), T, 0.3)
        return np.array([np.asarray(r.v("vout"))[-1], np.asarray(r.i("L"))[-1]])

    x = period(0.0, 0.0)
    assert abs(x[0] - VC_DCM) <= 1e-9 and abs(x[1]) <= 1e-12   # the constant is the orbit
    M = np.empty((2, 2))
    for j, (dv, di) in enumerate(((1e-4, 0.0), (0.0, 1e-5))):
        M[:, j] = (period(dv, di) - period(-dv, -di)) / (2 * (dv + di))
    mu = np.sort(np.abs(np.linalg.eigvals(M)))
    assert mu[0] <= 1e-8
    assert abs(mu[1] - MU_DCM) <= 1e-8
