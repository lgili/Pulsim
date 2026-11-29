"""Samples are time events with no effect on the run (add-unified-event-queue
task 10.2, design D9): the output grid decides which states are kept, never
which steps or events happen.

- Fixed engine: keeping every 7th step gives the same doubles, at the same
  times, as keeping every step.
- Exact strategy: the event counts do not depend on the output grid (`dt`).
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


@pytest.mark.parametrize("restart", [False, True])
def test_fixed_engine_store_every_keeps_the_same_doubles(restart):
    kw = dict(t_end=20 * T, dt=1e-7, engine="pwl",
              discontinuity_restart=restart)
    b, f = _buck()
    r1 = p.simulate(b, switch_fn=f, **kw)
    b, f = _buck()
    r7 = p.simulate(b, switch_fn=f, store_every=7, **kw)
    t1, t7 = np.asarray(r1.times), np.asarray(r7.times)
    assert 1 < len(t7) < len(t1)
    idx = np.searchsorted(t1, t7)
    np.testing.assert_array_equal(t1[idx], t7)
    np.testing.assert_array_equal(np.asarray(r1.states)[idx],
                                  np.asarray(r7.states))


@pytest.mark.parametrize("r_load", [2.0, 40.0])   # CCM, and DCM (diode events)
def test_exact_event_counts_do_not_depend_on_the_output_grid(r_load):
    counts = []
    for dt in (None, 1e-7, 7e-7):
        b, f = _buck(r_load=r_load)
        kw = dict(t_end=20 * T, engine="exact")
        if dt is not None:
            kw["dt"] = dt
        s = p.simulate(b, switch_fn=f, **kw).stats
        counts.append((s.n_mode_events, s.n_state_events, s.n_gate_events))
    assert counts[0][0] > 0
    assert counts[1] == counts[0]
    assert counts[2] == counts[0]
