"""TR-BDF2: a diode turn-off is located where the run's own trajectory has
zero current, so its time error is the trajectory's error over the current's
slope; and the step after the landing carries no reverse current.

A diode in parallel with a 5 mOhm path carries a decaying inductor current
(L = 100 uH, 10 Ohm, 24 V against an initial 1.517 A) that crosses zero at a
closed-form time. Step ceiling 1 us, so the steps are the tolerance's.
Measured 2026-12-03 (macOS arm64): the located turn-off is 1.4e-10 s /
1.0e-11 s off the closed form at rtol 1e-5 / 1e-7 (bounds 2.7e-9 / 1.0e-10).
A turn-off read from `switch_states` alone lands one step later (its landing
row is the left limit, the new state shows on the next row): 1.27e-7 /
4.4e-8 s, 48x / 430x the bound.
"""
import math

import numpy as np
import pytest

import pulsim as p

L, R, V, I0, G = 100e-6, 10.0, 24.0, 1.517, 200.0
G_OFF = 1e-6


def _circuit():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vs", "s", "gnd", V)
    b.add_diode("D", "gnd", "p", G, G_OFF)
    b.add_resistor("Rp", "gnd", "p", 1.0 / G)
    b.add_inductor("L", "p", "m", L, I0)
    b.add_resistor("R", "m", "s", R)
    return b


def _t_off():
    # both parallel paths conduct until the current's zero: R_t = R + 1/(2G)
    rt = R + 1.0 / (2.0 * G)
    # time of the zero, and di/dt there (-(V/R_t)/tau = -V/L)
    return L / rt * math.log((I0 + V / rt) / (V / rt)), -V / L


@pytest.mark.parametrize("rtol", [1e-5, 1e-7])
def test_turn_off_time_against_closed_form(rtol):
    atol = 1e-8
    r = p.simulate(_circuit(), t_end=10e-6, engine="trbdf2", dt=1e-6, rtol=rtol,
                   atol=atol)
    t_true, slope = _t_off()
    ev = [e.t_estimated for e in r.commutation_events if not e.new_state]
    assert len(ev) == 1
    t = np.asarray(r.times)
    n = int(np.searchsorted(t, ev[0]))
    # each step's local current error is within its tolerance (atol + rtol*I0;
    # one state, so the controller's RMS norm is that state's) and on this
    # decay they add up: the trajectory's current error at the zero is at
    # most ~n of them, the time error that over |slope|. Doubled, plus two
    # cross-platform spreads on an event time (2e-8 relative each).
    bound = 2.0 * n * (atol + rtol * I0) / abs(slope) + 4e-8 * t_true
    assert abs(ev[0] - t_true) <= bound, (ev[0], t_true, bound)


def test_no_reverse_current_after_the_landed_turn_off():
    r = p.simulate(_circuit(), t_end=10e-6, engine="trbdf2", dt=1e-6)
    t = np.asarray(r.times)
    t_e = [e.t_estimated for e in r.commutation_events if not e.new_state][0]
    i_d = np.asarray(r.i("D"))[t > t_e]
    v_max = float(np.abs(np.asarray(r.v("p"))).max())
    # OFF it carries g_off * v_D only (a step taken ON past the zero would
    # carry half the inductor's reverse current, ~-1e-2 A on the next row)
    assert i_d.min() >= -2.0 * G_OFF * v_max, (i_d.min(), G_OFF * v_max)
