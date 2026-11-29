"""Samples are time events with no effect on the run (add-unified-event-queue
task 10.2, design D9): the output grid decides which states are kept, never
which steps or events happen.

- Fixed engine: keeping every 7th step gives the same doubles, at the same
  times, as keeping every step.
- Exact strategy: it has no output grid of its own yet (`dt` is its step cap,
  and its samples are its steps), so what is pinned is that the event counts
  and the states at common times do not depend on that grid.
"""

from __future__ import annotations

import numpy as np
import pytest

import pulsim as p

T = 2e-5


def _buck(duty=0.3, r_load=2.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet("M1", "vin", "sw")
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, V_th=0.7)
    b.add_inductor("L1", "sw", "out", 100e-6)
    b.add_capacitor("C1", "out", "gnd", 100e-6)
    b.add_resistor("RL", "out", "gnd", r_load)
    f = p.make_pwm_switch_fn(1 / T, duty, b.switch_index_of("M1"),
                             b.graph.num_switches)
    return b, f


@pytest.mark.parametrize("r_load", [2.0, 40.0])   # CCM, and DCM (diode events)
@pytest.mark.parametrize("restart", [False, True])
def test_fixed_engine_store_every_keeps_the_same_doubles(restart, r_load):
    # store_every > 1 takes its rows from an OutputSample queue source
    # (task 10.1): the run's events, restarts and counters do not move.
    kw = dict(t_end=20 * T, dt=1e-7, engine="pwl",
              discontinuity_restart=restart)
    b, f = _buck(r_load=r_load)
    r1 = p.simulate(b, switch_fn=f, **kw)
    b, f = _buck(r_load=r_load)
    r7 = p.simulate(b, switch_fn=f, store_every=7, **kw)
    assert dict(r7.counters) == dict(r1.counters)
    assert [(e.t_estimated, e.branch_id, e.new_state) for e in r7.commutation_events] \
        == [(e.t_estimated, e.branch_id, e.new_state) for e in r1.commutation_events]
    t1, t7 = np.asarray(r1.times), np.asarray(r7.times)
    assert 1 < len(t7) < len(t1)
    idx = np.searchsorted(t1, t7)
    np.testing.assert_array_equal(t1[idx], t7)
    np.testing.assert_array_equal(np.asarray(r1.states)[idx],
                                  np.asarray(r7.states))


@pytest.mark.parametrize("r_load", [2.0, 40.0])   # CCM, and DCM (diode events)
def test_exact_events_do_not_depend_on_the_sample_grid(r_load):
    counts, runs = [], []
    for dt in (None, 1e-7, 7e-7):
        b, f = _buck(r_load=r_load)
        kw = dict(t_end=20 * T, engine="exact")
        if dt is not None:
            kw["dt"] = dt
        r = p.simulate(b, switch_fn=f, **kw)
        s = r.stats
        counts.append((s.n_mode_events, s.n_state_events, s.n_gate_events))
        runs.append((np.asarray(r.times), np.asarray(r.states)))
    assert counts[0][0] > 0
    assert counts[1] == counts[0]
    assert counts[2] == counts[0]
    # states at the 7e-7 grid's times, read from the 1e-7 run (rel 1e-6:
    # different step sequences, the same exact flow)
    (t1, x1), (t7, x7) = runs[1], runs[2]
    idx = np.searchsorted(t1, t7 - 1e-12)
    common = np.abs(t1[np.minimum(idx, len(t1) - 1)] - t7) < 1e-12
    assert common.sum() > len(t7) // 2
    scale = np.abs(x1).max(axis=0) + 1e-9
    np.testing.assert_allclose(x1[idx[common]] / scale, x7[common] / scale,
                               rtol=0, atol=1e-6)
