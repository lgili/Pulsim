"""The exact engine's output grid (add-exact-propagator-strategy 17.1 / 17.2,
design D15; add-unified-event-queue 10.2's exact half).

``dt_out`` stores rows at ``t_start + k*dt_out``, each read from the exact
flow from the start of the step that holds it. The rows are output only: the
run's steps, events, ticks and states are those of the run without them.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim._refusal import UnsupportedError

T = 2e-5


def _dcm_buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet("M1", "vin", "sw")
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, V_th=0.7)
    b.add_inductor("L1", "sw", "out", 100e-6)
    b.add_capacitor("C1", "out", "gnd", 100e-6)
    b.add_resistor("RL", "out", "gnd", 40.0)   # DCM: the diode turns off each period
    f = p.make_pwm_switch_fn(1 / T, 0.3, b.switch_index_of("M1"), b.graph.num_switches)
    return b, f


def _run(t_end, **kw):
    b, f = _dcm_buck()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end, engine="exact", switch_fn=f, **kw)


def _n(r, key):
    st = r.stats
    return st[key] if isinstance(st, dict) else getattr(st, key)


def test_dcm_buck_samples_are_the_exact_flow_and_move_no_event():
    t_end, dt_out = 40 * T, T / 7
    base = _run(t_end)
    grid = _run(t_end, dt_out=dt_out)
    # the event count and the events themselves: the run without samples
    assert _n(grid, "n_mode_events") == _n(base, "n_mode_events") > 80   # + diode turn-offs
    for key in ("n_accept", "n_exact_steps"):
        assert _n(grid, key) == _n(base, key)
    np.testing.assert_array_equal(np.asarray(grid.event_times), np.asarray(base.event_times))
    # the rows: start, every k*dt_out before t_end, every event instant, t_end
    t = np.asarray(grid.times)
    want = np.array([k * dt_out for k in range(math.ceil(t_end / dt_out))] + [t_end])
    assert np.all(np.diff(t) > 0)
    # a step end within rounding of a grid instant is that row (its own time)
    near = np.abs(t[:, None] - want[None, :]) <= 1e-12 * t_end
    assert near.any(axis=0).all()
    on_grid = near.any(axis=1)
    # every other row is an event row of the run without the grid, bit for bit
    bt = np.asarray(base.times)
    gs, bs = np.asarray(grid.states), np.asarray(base.states)
    ev = np.asarray(base.right_limit_index)
    for i in np.flatnonzero(~on_grid):
        j = int(np.searchsorted(bt, t[i]))
        assert bt[j] == t[i] and j in ev
        np.testing.assert_array_equal(gs[i], bs[j])
    assert len(grid.right_limit_index) == len(ev)
    np.testing.assert_array_equal(np.asarray(grid.right_limit_states),
                                  np.asarray(base.right_limit_states))
    common = np.intersect1d(t, bt)
    for tc in common:
        np.testing.assert_array_equal(gs[np.searchsorted(t, tc)], bs[np.searchsorted(bt, tc)])
    # each sample is the exact flow at its instant: a run that ENDS there takes
    # the same steps up to the one holding it and its last step is that flow.
    # Both sides are one evaluation of the same closed form on one machine, so
    # the bound is round-off, not a cross-platform spread.
    scale = 1.0 + np.max(np.abs(gs), axis=0)
    rows = np.flatnonzero(on_grid & ~np.isin(t, bt))   # samples inside a step
    assert rows.size > 200
    for i in rows[::25]:
        ref = _run(t[i])
        np.testing.assert_array_less(np.abs(gs[i] - np.asarray(ref.states)[-1]),
                                     1e-12 * scale + 1e-300)


def test_no_grid_is_the_old_run_bit_for_bit():
    a, b = _run(10 * T), _run(10 * T, dt_out=None)
    np.testing.assert_array_equal(np.asarray(a.times), np.asarray(b.times))
    np.testing.assert_array_equal(np.asarray(a.states), np.asarray(b.states))


def test_an_event_on_a_grid_instant_stores_its_left_limit():
    # dt_out = T: every grid instant is a gate edge (the switch turns on); the
    # row there is the no-grid run's event row: the left limit in states, the
    # right limit in right_limit_states
    base, r = _run(5 * T), _run(5 * T, dt_out=T)
    t, bt = np.asarray(r.times), np.asarray(base.times)
    for k in range(1, 5):
        k = int(np.argmin(np.abs(t - k * T)))
        j = int(np.argmin(np.abs(bt - t[k])))
        assert bt[j] == t[k] and abs(t[k] - round(t[k] / T) * T) <= 1e-12 * T
        np.testing.assert_array_equal(np.asarray(r.states)[k], np.asarray(base.states)[j])
        # right limits are listed by row (right_limit_index)
        rk = int(np.flatnonzero(np.asarray(r.right_limit_index) == k)[0])
        rj = int(np.flatnonzero(np.asarray(base.right_limit_index) == j)[0])
        np.testing.assert_array_equal(np.asarray(r.right_limit_states)[rk],
                                      np.asarray(base.right_limit_states)[rj])
        # the switching node jumps there: left (freewheeling) and right (Vin) differ
        assert r.v("sw")[k] < 1.0 and np.max(np.asarray(r.right_limit_states)[rk]) > 40.0


def test_dt_out_refusals_name_the_option():
    b, f = _dcm_buck()
    for kw in ({"output_rtol": 1e-6}, {"store_every": 2}, {"engine": "pwl", "dt": 1e-7},
               {"engine": "trbdf2"}, {"integrator": "fixed", "dt": 1e-7}):
        kw = {"engine": "exact", **kw}
        with pytest.raises(UnsupportedError) as ei:
            p.simulate(b, 2 * T, switch_fn=f, dt_out=T / 7, **kw)
        assert ei.value.feature in ("dt_out", *kw), kw   # store_every: refused on exact anyway
    with pytest.raises(ValueError, match="dt_out"):
        p.simulate(b, 2 * T, engine="exact", switch_fn=f, dt_out=0.0)
    # a diode-free circuit runs on integrator='auto': re-routing would change the run
    rc = p.CircuitBuilder()
    rc.add_voltage_source("V", "a", "gnd", 1.0)
    rc.add_resistor("R", "a", "b", 1.0)
    rc.add_capacitor("C", "b", "gnd", 1e-6)
    with pytest.raises(UnsupportedError, match="integrator='rk45'"):
        p.simulate(rc, 1e-5, engine="exact", dt_out=1e-6)
    r = p.simulate(rc, 1e-5, engine="exact", integrator="rk45", dt_out=1e-6)
    assert len(r.times) == 11   # no event: the grid only
    v = np.asarray(r.v("b"))
    np.testing.assert_allclose(v, 1 - np.exp(-np.asarray(r.times) / 1e-6), rtol=1e-9, atol=1e-12)


def test_a_20khz_controller_over_1ms_ticks_at_its_instants_with_a_grid():
    # fix-control-tick-semantics: instants k*T_c < t_end, ceil(1 ms / 50 us) = 20
    # (the "21" of the task text was the count before that fix: a tick at t_end).
    b, _ = _dcm_buck()
    q = b.switch_index_of("M1")
    Tc = 1 / 20e3
    duty = [0.3]

    class _Pwm:
        def __call__(self, t):
            m = p.SwitchStateMask(b.graph.num_switches)
            m.set(q, (t / T) % 1.0 < duty[0])
            return m

        def next_edge_after(self, t):
            k = math.floor(t / T)
            for c in (k * T + duty[0] * T, (k + 1) * T):
                if c > t:
                    return c
            return (k + 1) * T + duty[0] * T

    runs = []
    for kw in ({}, {"dt_out": T / 7}):
        seen = []
        duty[0] = 0.3

        def tick(t, x, seen=seen):
            seen.append(t)
            duty[0] = 0.2 if len(seen) % 2 else 0.3   # zero-order hold until the next tick

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 1e-3, engine="exact", switch_fn=_Pwm(), step_observer=tick,
                           controller_period=Tc, **kw)
        runs.append((seen, r))
    (s0, r0), (s1, r1) = runs
    assert len(s0) == len(s1) == 20
    assert s0 == s1
    for k, t in enumerate(s1):
        assert abs(t - k * Tc) <= 1e-12
    assert _n(r0, "n_mode_events") == _n(r1, "n_mode_events")
    np.testing.assert_array_equal(np.asarray(r0.event_times), np.asarray(r1.event_times))
    np.testing.assert_array_equal(np.asarray(r0.states)[-1], np.asarray(r1.states)[-1])


def test_dt_with_output_rtol_and_dt_out_is_dt_with_dt_out():
    """An explicit dt drops output_rtol (the standing policy: an explicit dt keeps the step's
    own samples, with or without dt_out), before dt_out reads it: dt + dt_out + output_rtol
    is the run dt + dt_out, row for row, not a refusal."""
    a = _run(5 * T, dt=T / 20, dt_out=T / 7)
    b = _run(5 * T, dt=T / 20, dt_out=T / 7, output_rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(a.times), np.asarray(b.times))
    np.testing.assert_array_equal(np.asarray(a.states), np.asarray(b.states))
    assert len(a.times) > 5 * 7   # the grid is stored
