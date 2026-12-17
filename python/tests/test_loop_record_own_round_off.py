"""A loop record's round-off floor is the loop's own (update-3.0-follow-ups, wave 16).

S2 closes C3 (1 uF at delta volts) onto C4 (1 uF at 0 V): the loop moves C3*(delta - v_end)
through S2, 5e-7*delta C. Beside it, S1 closes a 1 kV source onto 1 uF at the same instant:
its impulse current (1e9 A and more) was the largest state entry, and a floor of 16 ulp of
that entry (volts) filed nothing for delta up to 0.1 V (5e-14 C read against 5e-8 C)."""
import warnings

import numpy as np
import pytest

import pulsim as p


def _circuit(delta, beside):
    b = p.CircuitBuilder()
    b.add_capacitor("C3", "x", "gnd", 1e-6, delta)
    b.add_capacitor("C4", "y", "gnd", 1e-6, 0.0)
    b.add_resistor("R4", "y", "gnd", 1e6)
    b.add_ideal_switch("S2", "x", "y", 0.0, 1e-9)
    on = ["S2"]
    if beside:
        b.add_voltage_source("V", "s", "gnd", 1000.0)
        b.add_ideal_switch("S1", "s", "c", 0.0, 1e-9)
        b.add_capacitor("C", "c", "gnd", 1e-6, 0.0)
        b.add_resistor("R", "c", "gnd", 1e3)
        on = ["S1", "S2"]
    ks = [b.switch_index_of(s) for s in on]
    n = b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        for k in ks:
            m.set(k, t >= 1e-6)
        return m
    return b, fn


@pytest.mark.parametrize("engine", ["trbdf2", "pwl"])
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside_1kV"])
@pytest.mark.parametrize("e", range(-12, 1))
def test_loop_books_its_charge_whatever_closes_beside_it(e, beside, engine):
    delta = 10.0 ** e
    b, fn = _circuit(delta, beside)
    kw = dict(dt=1e-9) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=3e-6, engine=engine, switch_fn=fn, **kw)
    # the closed form: what left C3 went through S2 (R4 drains 3e-12 of it over 2 us)
    q = 1e-6 * (delta - float(np.asarray(r.v("x"))[-1]))
    # abs: the loop's own round-off charge, C3 * 16 ulp * delta (approx's default abs 1e-12
    # passed every charge under 1e-12 C, a pwl double booking at delta <= 1e-8 V included)
    tol = 1e-6 * 16 * np.finfo(float).eps * delta
    assert q == pytest.approx(5e-7 * delta, rel=1e-5, abs=tol)
    assert r.integral("i(S2)") == pytest.approx(q, rel=1e-9, abs=tol)
