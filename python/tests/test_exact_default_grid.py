"""The exact engine's samples without dt (F-X-4): no hidden poll grid.

A switch function whose edge oracle answers +inf (the default constant mask of
a run given no switch_fn) has no edge; without dt it is not polled every
dt_max/10. Before, a 5 V source across 1 ohm for 2 s stored 2,000,002 samples
(the 1 us poll); the step ceiling dt_max (10 us without dt) and, with the
output rule, the rule's chord bound place the samples now. An explicit dt keeps
its exact samples (its dt/10 poll included).
"""
import numpy as np
import pytest

import pulsim

DT_MAX = pulsim._dsed_dispatch._DEFAULTS["dt_max_exact"]   # 10 us: the ceiling without dt
H_BDF2 = pulsim._dsed_dispatch._DEFAULTS["h_bdf2"]


def _resistor():
    b = pulsim.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 5.0)
    b.add_resistor("R", "in", "gnd", 1.0)
    return b


def _first_order(kind):
    """5 V step into R = 1 ohm and C = 1 mF / L = 1 mH: tau = 1 ms either way."""
    b = pulsim.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 5.0)
    b.add_resistor("R", "in", "out", 1.0)
    if kind == "rc":
        b.add_capacitor("C", "out", "gnd", 1e-3)
    else:
        b.add_inductor("L", "out", "gnd", 1e-3)
    return b


def test_resistor_without_dt_steps_on_the_ceiling_not_a_poll():
    r = pulsim.simulate(_resistor(), 0.2, engine="exact")
    t = np.asarray(r.times)
    # the 10 us ceiling's grid plus its end points (was 200,002 on the 1 us poll)
    assert len(t) <= round(0.2 / DT_MAX) + 2
    assert np.diff(t).max() <= DT_MAX * (1 + 1e-9)
    assert np.median(np.diff(t)) > 0.5 * DT_MAX


def test_resistor_with_the_output_rule_stores_the_end_points():
    r = pulsim.simulate(_resistor(), 2.0, engine="exact", output_rtol=1e-5)
    t = np.asarray(r.times)
    assert t[0] == 0.0 and t[-1] == pytest.approx(2.0)
    assert len(t) <= 4                     # a constant: its chord is the whole run
    assert np.allclose(np.asarray(r.states), np.asarray(r.states)[0])


@pytest.mark.parametrize("kind", ["rc", "rl"])
def test_first_order_step_rule_bound_and_promise(kind):
    """The rule's chord bound places the samples, and the promise holds on them."""
    tau, t_end, rtol = 1e-3, 50e-3, 1e-5
    r = pulsim.simulate(_first_order(kind), t_end, engine="exact", output_rtol=rtol)
    t = np.asarray(r.times)
    x = np.asarray(r.v("out") if kind == "rc" else r.i("L"), dtype=float)   # the one state
    # Chord bound h^2 |x''| / 8 <= rtol * 5 on x = 5 (1 - e^{-t/tau}): the chords number
    # int sqrt(|x''| / (8 rtol 5)) dt = 2 sqrt(1 / (8 rtol)) ~ 224; the 10 us step lattice
    # the chord ends sit on and the range-so-far scale add at most ~2x. The rule-off run
    # stores t_end / DT_MAX = 5000 samples.
    assert len(t) < 1000
    exact = lambda s: 5.0 * (1.0 - np.exp(-s / tau))   # noqa: E731
    np.testing.assert_allclose(x, exact(t), rtol=0, atol=1e-9)
    # the promise on a dense read of every stored line (the run's range: 5 V)
    s = np.linspace(0.0, t_end, 200001)
    err = np.abs(np.interp(s, t, x) - exact(s)).max()
    assert err <= rtol * 5.0 * 1.01


def test_bdf2_keeps_its_poll():
    """integrator='bdf2' still polls every h_bdf2 / 10: its poll is its step (a 1 us
    BDF2 step instead would be another trajectory, ~100x the truncation error)."""
    r = pulsim.simulate(_resistor(), 2e-3, engine="exact", integrator="bdf2")
    assert len(r.times) >= round(2e-3 / (H_BDF2 / 10))


def test_explicit_dt_keeps_its_samples():
    """An explicit dt is unchanged: the constant mask is still polled every dt/10."""
    r = pulsim.simulate(_resistor(), 2.0, engine="exact", dt=5e-3)
    t = np.asarray(r.times)
    assert len(t) == 4002
    assert np.median(np.diff(t)) == pytest.approx(5e-4)


class _LateCloseNoOracle:
    """A user gate that closes at 0.5 ms while its next_edge_after says +inf."""

    def __init__(self, n):
        self.n = n

    def __call__(self, t):
        m = pulsim.SwitchStateMask(self.n)
        m.set(0, t >= 0.5e-3)
        return m

    def next_edge_after(self, t):
        return float("inf")


@pytest.mark.parametrize("integrator", ["rk45", "auto", "bdf2"])
def test_a_user_gate_answering_inf_is_still_polled(integrator):
    """+inf from a user's next_edge_after is never read as "no edge": the
    switch closes at 0.5 ms without dt (the dt_max/10 poll finds it)."""
    b = pulsim.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 5.0)
    b.add_switch("S", "in", "out", 1e3, 1e-9)
    b.add_resistor("R", "out", "gnd", 1.0)
    fn = _LateCloseNoOracle(b.graph.num_switches)
    r = pulsim.simulate(b, 1e-3, engine="exact", integrator=integrator, switch_fn=fn)
    # closed: 5 V / (1 mohm + 1 ohm); a switch that never closed reads ~5e-9 A
    assert float(np.asarray(r.i("R"))[-1]) == pytest.approx(5.0 / 1.001, rel=1e-6)


def test_a_monitor_keeps_the_poll():
    """A Monitor ends no step: it reads the first step end at or after its
    instant. Without dt and without the poll that is up to dt_max (10 us)
    late; a run with one keeps the dt_max/10 poll, as with dt = 1e-5."""
    from pulsim.control import Monitor

    def run(**kw):
        b = pulsim.CircuitBuilder()
        b.add_voltage_source("V", "in", "gnd", 5.0)
        b.add_resistor("R", "in", "out", 1.0)
        b.add_capacitor("C", "out", "gnd", 1e-5)
        calls = []
        m = Monitor(lambda t, x: calls.append(t), 2.5e-6)
        r = pulsim.simulate(b, 1e-4, engine="exact", integrator="rk45", step_observer=m, **kw)
        return np.asarray(r.times), np.asarray(calls)
    t0, c0 = run()
    t1, c1 = run(dt=1e-5)
    assert np.array_equal(t0, t1) and np.array_equal(c0, c1)
    assert np.diff(t0).max() <= 1e-6 * (1 + 1e-9)


def test_a_diode_circuit_keeps_the_poll():
    """A diode circuit without dt runs the dt = 1e-5 grid (ceiling 10 us, poll
    1 us): on 10 us steps a bridge dropped a turn-off after a tie
    (test_mode_passivity), so diode circuits keep the poll."""
    def run(**kw):
        b = pulsim.CircuitBuilder()
        b.add_sine_voltage_source("V", "a", "gnd", 0.0, 10.0, 50.0)
        b.add_diode("D", "a", "k", 1e3, 1e-9)
        b.add_resistor("R", "k", "gnd", 10.0)
        return pulsim.simulate(b, 0.03, engine="exact", **kw)
    r0, r1 = run(), run(dt=1e-5)
    assert np.array_equal(np.asarray(r0.times), np.asarray(r1.times))
    assert np.array_equal(np.asarray(r0.states), np.asarray(r1.states))
    assert np.array_equal(np.asarray(r0.event_times), np.asarray(r1.event_times))
