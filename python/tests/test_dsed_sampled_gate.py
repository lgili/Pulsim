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


def _switch_rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_switch("S", "a", "x", 1e-3, 1e9)
    b.add_resistor("R", "x", "o", 100.0)
    b.add_capacitor("C", "o", "gnd", 1e-6)
    b.add_resistor("RL", "o", "gnd", 1e3)
    return b


def _wide_gate(t):   # two bits for a one-switch circuit
    m = p.SwitchStateMask(2)
    m.set(0, (t % T) < T / 2)
    return m


def _gate_raising_once():
    raised = []

    def gate(t):
        if t > 1e-6 and not raised:
            raised.append(t)
            raise ValueError("gate glitch")
        m = p.SwitchStateMask(1)
        m.set(0, (t % T) < T / 2)
        return m
    return gate


def _gate_raising_runtime(t):
    if t > 1e-6:
        raise RuntimeError("user callback failure")
    m = p.SwitchStateMask(1)
    m.set(0, True)
    return m


@pytest.mark.parametrize("kw", [{"allow_implicit_segments": True}, {"integrator": "bdf2"}],
                         ids=["implicit", "bdf2"])
@pytest.mark.parametrize("gate, exc, msg", [
    (_wide_gate, ValueError, "SwitchStateMask of width 2; this circuit has 1 switch bits"),
    (None, ValueError, "gate glitch"),
    (_gate_raising_runtime, RuntimeError, "user callback failure"),
], ids=["wrong-width", "raises-once", "raises-runtime"])
def test_a_refused_or_failing_native_run_is_not_rerun(kw, gate, exc, msg, monkeypatch):
    # engine='dsed' retried a native run that raised a RuntimeError / ValueError
    # (allow_implicit_segments=True, or integrator='bdf2', on a diode-free circuit)
    # through the Python adapter. That re-ran a mask of the wrong width the native
    # adapter refused and a run whose switch_fn raised once, and returned a result
    # whose res.v("o") raised IndexError. The native error now propagates as it
    # is: same type, same message, and the Python-adapter runners are never called.
    called = []
    for name in ("ped", "bdf2", "auto"):
        monkeypatch.setattr(p._pulsim, f"run_{name}_native",
                            lambda *a, _n=name, **k: called.append(_n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(exc) as ei:
            p.simulate(_switch_rc(), t_end=N_PER * T, engine="dsed",
                       switch_fn=gate or _gate_raising_once(), **kw)
    assert type(ei.value) is exc and msg in str(ei.value)
    assert not called
