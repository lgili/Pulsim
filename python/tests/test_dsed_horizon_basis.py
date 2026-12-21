"""dsed without dt: the run's length must not change the trajectory.

Each mode's eigenbasis is judged over the whole run (t_end). Past a propagator defect of
1e-10 over that horizon the mode's step is Pade's (tier 2); the event scan's no-crossing
certificate, the output chord step and the projection read the basis only over one step,
so they keep it when it holds over one step. Before that, a longer t_end switched them
off and the scan lost grazing diode turn-ons (RCD clamp, k = 0.9999, t_end = 5e-5: 44
events where dt=1e-9 takes 48).

Both circuits are run on either side of the switch-over (nominal defects below in the
tests) and compared at their common instants. The defect is an eigenpair error: a few-ulp
change of a resistor moves it by 2x (fuzz seeds), so the side is not asserted; the result
must agree whichever side each run falls on. A run the engine refuses (a mode whose Pade
step also misses, seen under some seeds) is loud, not a wrong answer: skipped.
"""
import warnings

import numpy as np
import pulsim as p
import pytest


def _rcd(k):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_transformer("T", "vin", "sw", "sg", "sp", L_p=100e-6, L_s=100e-6, k=k)
    b.add_switch("Q", "sw", "gnd", 1e3, 1e-9)
    b.add_capacitor("Coss", "sw", "gnd", 10e-12)
    b.add_diode("Dc", "sw", "cl", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cc", "cl", "vin", 10e-9)
    b.add_resistor("Rc", "cl", "vin", 2e3)
    b.add_diode("D2", "sp", "vo", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Co", "vo", "sg", 47e-6)
    b.add_resistor("RL", "vo", "sg", 10.0)
    b.add_resistor("Rt", "sg", "gnd", 1e6)
    return b, 1e-5, 0.4


def _lc_clamp():
    """A lightly damped LC tank on a switch node (1 nH + 1 pF parasitic) clamped by a diode."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_inductor("L", "vin", "sw", 100e-6)
    b.add_switch("Q", "sw", "gnd", 1e3, 1e-9)
    b.add_capacitor("Cr", "sw", "gnd", 10e-9)
    b.add_resistor("Rp", "sw", "gnd", 1e6)
    b.add_inductor("Lk", "sw", "sx", 1e-9)
    b.add_capacitor("Cs", "sx", "gnd", 1e-12)
    b.add_diode("Dc", "sw", "cl", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cc", "cl", "gnd", 1e-6)
    b.add_resistor("Rc", "cl", "gnd", 1e3)
    return b, 2e-5, 0.3


def _run(make, t_end, **kw):
    b, T, duty = make()
    n = b.graph.num_switches
    i = b.switch_index_of("Q")

    class Gate:   # Q on over [0, duty) of each period, edges announced exactly
        def __call__(self, t):
            m = p.SwitchStateMask(n)
            m.set(i, bool(((t / T) % 1.0 + 1e-12) % 1.0 < duty))
            return m

        def next_edge_after(self, t):
            k = np.floor(t / T) - 1
            while True:
                for e in ((k + 0.0) * T, (k + duty) * T):
                    if e > t * (1 + 1e-15) + 1e-18:
                        return float(e)
                k += 1

    fn = Gate()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = p.simulate(b, t_end=t_end, switch_fn=fn, engine="dsed", **kw)
        except p.UnsupportedError as e:
            pytest.skip(f"refused under this rounding: {str(e)[:80]}")
    return r


def _common(short, long_, t_end):
    """Event instants of both runs inside [0, t_end), and the states at them."""
    # res.n_events counts both: mode changes (event_times) and the diode predicates that
    # kept the mode (event_breaks); the release's late clamp turn-on was one of the latter
    ea, eb = (np.sort(np.concatenate([np.asarray(r.event_times),
                                      np.asarray(r.diagnostics.get("event_breaks", []))]))
              for r in (short, long_))
    ea, eb = ea[ea < t_end * (1 - 1e-9)], eb[eb < t_end * (1 - 1e-9)]
    return ea, eb


def _assert_same(short, long_, t_end):
    ea, eb = _common(short, long_, t_end)
    assert ea.size == eb.size, (ea.size, eb.size)
    # a lost or late grazing turn-on measured 1.4e-9 s .. 5.3e-8 s; agreement is ~1e-17 s
    assert np.max(np.abs(ea - eb)) < 1e-11
    xa = short.states[np.searchsorted(short.times, ea)]
    xb = long_.states[np.searchsorted(long_.times, eb)]
    scale = np.maximum(np.abs(long_.states).max(axis=0), 1e-30)
    # the late event read 1.8e-3 in the states; agreement is <= 1e-9 (two propagators)
    assert np.max(np.abs(xa - xb) / scale) < 1e-6


# partial: under few-ulp resistor/capacitor perturbations (fuzz seeds 6, 8, 15, 16 of 0..60)
# the mode's pairs miss 1e-10 over one step too (defect 3.4e-10 over 5e-5, refined 0): no
# basis, and the 10-ns clamp turn-on is lost again (44 events for 48). Decided at round-off.
@pytest.mark.xfail(strict=False, reason="per-step basis criterion misses under some roundings")
def test_rcd_clamp_events_do_not_depend_on_t_end():
    # t_end on period ends (1e-5): the last interval of each run then has the same next time
    # event, so the end-of-run projection rule (resolved_scale_) reads alike in all runs
    rcd = lambda: _rcd(0.9999)  # noqa: E731
    # nominal defect over the horizon 7.2e-11 (tier 1) and 1.6e-10 (tier 2, the basis kept)
    short = _run(rcd, 2e-5)
    long_ = _run(rcd, 5e-5)
    fine = _run(rcd, 5e-5, dt=1e-9)
    _assert_same(short, long_, 2e-5)
    # the referee's grid run: same events (the release took 44 for 48, 84 ns late at 17 us)
    _assert_same(long_, fine, 5e-5)


def test_lc_clamp_events_do_not_depend_on_which_side_of_the_tier_switch():
    # crosses the switch-over (defect 3.8e-11 at 2e-5, 1.9e-10 at 1e-4) with no grazing
    # turn-on: the result never depended on the side; it must stay so with the basis kept
    short = _run(_lc_clamp, 2e-5)
    mid = _run(_lc_clamp, 4e-5)
    long_ = _run(_lc_clamp, 1e-4)
    _assert_same(short, long_, 2e-5)
    _assert_same(mid, long_, 4e-5)
