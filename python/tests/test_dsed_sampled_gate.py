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
    # every warning names the line that called simulate() (this file)
    assert all(x.filename == __file__ for x in rec), [(x.filename, x.lineno) for x in rec]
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


def test_the_python_adapter_fallback_counts_and_warns_narrow_pulses(monkeypatch):
    # engine='dsed' with allow_implicit_segments=True retries a run the native
    # builder adapter (Bridge.11) raised a RuntimeError / ValueError on through
    # the Python adapter (Bridge.10). A gate that raises once is one way there:
    # the native run calls it first and fails, the retry reads it cleanly. That
    # path returned the sampler's counters but left res.stats at 0, silently.
    # (an ideal switch: a circuit with a diode re-raises instead)
    w = 50e-9
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_switch("S", "a", "x", 1e-3, 1e9)
    b.add_resistor("R", "x", "o", 100.0)
    b.add_capacitor("C", "o", "gnd", 1e-6)
    b.add_resistor("RL", "o", "gnd", 1e3)
    n, i = b.graph.num_switches, b.switch_index_of("S")
    raised = []

    def gate(t):
        if t > 1e-6 and not raised:
            raised.append(t)
            raise ValueError("gate glitch")
        m = p.SwitchStateMask(n)
        m.set(i, t >= PH and ((t - PH) % T) < w)
        return m

    seen = []
    orig = p._pulsim.run_auto_native

    def bridge10(*a, **k):
        d = orig(*a, **k)
        seen.append(d)
        return d
    monkeypatch.setattr(p._pulsim, "run_auto_native", bridge10)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end=N_PER * T, engine="dsed", switch_fn=gate,
                       allow_implicit_segments=True)
    assert raised and len(seen) == 1, "the run did not take the fallback path"
    d = seen[0]
    # the oracle is the native dict itself: >= 1 because the walking sample
    # hits a 50 ns pulse (same mechanism as the test above)
    assert d["n_gate_undersampled"] >= 1
    assert r.stats.n_gate_undersampled == d["n_gate_undersampled"]
    assert r.stats.gate_pulse_min == pytest.approx(w, rel=1e-6)
    assert r.stats.gate_sample_spacing_max == d["gate_sample_spacing_max"]
    narrow = [x for x in rec if "produced a gate pulse" in str(x.message)]
    assert len(narrow) == 1
    assert narrow[0].filename == __file__   # attributed to simulate()'s caller
