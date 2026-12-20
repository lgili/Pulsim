"""The exact engine's law check on a located crossing's own event row.

The locator returns a root on the far side of the crossing, within its time
resolution (t_tol = max(4 ulp(t), 1e-12 of the step)), so the event's left limit
reads the predicate slightly past the threshold: |g'|·t_tol. With a 1 us step and
dv/dt = 3 mA / 10 nF that is 1e-18 s × 3e5 V/s = 3e-13 V, while the law check's
band there (the propagator's relative error × the diode voltage's forced amplitude,
2.3e-16 × 159 V) is 3.6e-14 V. Before 2026-12-04 a sine current into one ideal diode
was refused with DiodeModeInconsistentError ("OFF while forward-biased by 2e-13 V")
88 us into a 400 us run; the trajectory was right (the analytic crossings below).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

import pulsim as p

W = 2 * np.pi * 1e5
A = 1.001


def _circuit(c=10e-9):
    b = p.CircuitBuilder()
    b.add_sine_current_source("I1", "a", "gnd", 1.0, A, 1e5)
    b.add_diode("D", "a", "gnd", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("CD", "a", "gnd", c, 0.0)
    return b


def _crossings(t_end):
    """Turn-off at each zero of 1 + A sin(wt) going negative; turn-on where the
    charge it then puts on CD, the integral of 1 + A sin from the turn-off, is 0."""
    out = []
    t_off = (np.pi + np.arcsin(1 / A)) / W
    while t_off < t_end:
        out.append(t_off)
        q = lambda t, a=t_off: (t - a) - A / W * (np.cos(W * t) - np.cos(W * a))  # noqa: E731
        t_on = brentq(q, t_off + 1e-9, t_off + 5e-6, xtol=1e-22, rtol=1e-15)
        if t_on < t_end:
            out.append(t_on)
        t_off += 1e-5
    return np.asarray(out)


@pytest.mark.parametrize("t_end", [400e-6, 2e-3])
def test_a_sine_current_into_one_ideal_diode_runs_on_the_analytic_crossings(t_end):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_circuit(), t_end, engine="exact")
    _check_crossings(r, t_end)


@pytest.mark.parametrize("k", range(-8, 9))
def test_every_one_ulp_value_of_c_runs_on_the_analytic_crossings(k):
    """C = 10 nF + k ulp, k = -8..8. A one-interval step from the turn-off instant read the
    diode voltage +8.9e-16 V (inside its band B = 3.8e-14 V, on the event side) at its start
    and +5.1 V at its end: the turn-on between them was skipped by the last-fired rule (the
    zero-length re-fire exclusion) and the run was refused later ("OFF while forward-biased").
    Before: 3 of these 17 refused (5 before the projector refinement), and
    13 of 61 fuzz draws of the 2 ms test above. The crossings are C-independent up to
    k ulp (rel 1e-15), far inside the 1e-6 match."""
    t_end = 2e-3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_circuit(10e-9 + k * float(np.spacing(10e-9))), t_end, engine="exact")
    _check_crossings(r, t_end)


def _check_crossings(r, t_end):
    ev = np.asarray(r.event_times)
    ref = _crossings(t_end)
    assert len(ref) == round(2 * t_end / 1e-5)
    # every crossing located, every event on a crossing (rel 1e-6 of the time; the
    # engine resolves ~1e-18 s)
    near = np.abs(ev[:, None] - ref[None, :]) <= 1e-6 * ref[None, :]
    assert near.any(axis=0).all()
    assert near.any(axis=1).all()
    # one event per crossing: a DiodeOn re-fire one ulp after a located turn-off (v_D =
    # +1.8e-15 V of round-off, decided OFF again) is no event; it is reported as a sample
    # break (before: 57 duplicates over 141 draws of C, in 48 runs; 3 at C = 1e-8)
    assert near.sum(axis=0).max() == 1
    brk = np.asarray(r.diagnostics.get("event_breaks", []))
    assert np.isin(brk, np.asarray(r.times)).all()
    # the mode is right between the events: ON at a positive current, OFF reverse-biased
    on = np.asarray(r.switch_states)[:, 0].astype(bool)
    i = np.asarray(r.i("D"))
    v = np.asarray(r.v("a"))
    assert i[on].min() > -1e-9
    assert v[~on].max() < 1e-9
