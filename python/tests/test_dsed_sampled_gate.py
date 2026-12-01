"""The exact engine samples a switch_fn without ``next_edge_after`` through
TR-BDF2's ``SampledGate`` (add-unified-event-queue 3.3 / 3.4 / 5.3).

Oracle: a gate whose pulses are known in closed form (period T, phase PH,
width W). Every landed edge is compared with its analytic instant; the
located edge is bisected to 1e-15 s, the bound is 1e-12 s (a missed pulse
would put the nearest landing one pulse width, >= 5e-8 s, away).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

T, PH, N_PER = 10e-6, 0.37e-6, 40   # dt_max default 1e-5: windows of 1 us


def _rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_mosfet("M", "a", "x")
    b.add_resistor("R", "x", "o", 100.0)
    b.add_capacitor("C", "o", "gnd", 1e-6)
    b.add_resistor("RL", "o", "gnd", 1e3)
    return b


def _run(w, **kw):
    b = _rc()
    n, i = b.graph.num_switches, b.switch_index_of("M")

    def gate(t):   # a plain callable: no next_edge_after
        m = p.SwitchStateMask(n)
        m.set(i, t >= PH and ((t - PH) % T) < w)
        return m

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end=N_PER * T, engine="dsed", switch_fn=gate, **kw)
    et = np.asarray(r.event_times)[np.asarray(r.event_types) == 0]
    return r, et, [str(x.message) for x in rec]


def _analytic(w):
    k = np.arange(N_PER)
    return np.sort(np.concatenate([PH + k * T, PH + k * T + w]))


@pytest.mark.parametrize("w", [0.6e-6, 0.3e-6])
def test_a_pulse_inside_one_window_is_landed(w):
    # Narrower than the 1 us window, wider than its 0.25 us sample spacing:
    # the window-end search before 3.3 could not see it.
    r, et, msgs = _run(w)
    an = _analytic(w)
    assert r.stats.n_gate_events == len(an) == len(et)
    assert np.max(np.abs(et - an)) < 1e-12
    assert r.stats.n_gate_undersampled == 0
    assert not [m for m in msgs if "produced a gate pulse" in m]


@pytest.mark.parametrize("integrator", [None, "auto"])
def test_a_seen_pulse_narrower_than_the_spacing_is_counted_and_warned(integrator):
    # 50 ns < 0.25 us: seen only when the walking sample hits one; then the
    # window is capped at 2 x that width and every later pulse is landed.
    # A miss after that would put the nearest landing >= 10 us - 50 ns away.
    w = 50e-9
    r, et, msgs = _run(w, **({} if integrator is None else {"integrator": integrator}))
    assert r.stats.n_gate_undersampled >= 1
    assert r.stats.gate_pulse_min == pytest.approx(w, rel=1e-6)
    assert [m for m in msgs if "produced a gate pulse" in m]
    an = _analytic(w)
    assert len(et) >= 2 and len(et) % 2 == 0
    # from the first landed pulse on, every pulse is landed at its instant
    k0 = int(np.argmin(np.abs(an - et[0])))
    assert np.max(np.abs(et - an[k0:])) < 1e-12
