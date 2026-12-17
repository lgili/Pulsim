"""A 100 V bus closes S onto 1 uF || 100 Ohm while a bare 10 nF sits across S (update-3.0-follow-ups,
wave 17). Cs dumps its 1 uC through S (a capacitor loop) and the bus charges Cl to 100 V through S:
a capacitor a source holds through the closing switch, in no dependent structure. pwl booked V's
1e-4 C nowhere (i(V) -4.0e-6 C), trbdf2 read +4.78e-4 C (the restart's row); dsed was exact.
Closed form, engine-free: V delivers Cl·v(sw)(T) + integral of i(R) (Cs's charge circulates
through S), at 100 V."""
import warnings

import numpy as np
import pytest

import pulsim as p


def _run(engine):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "bus", "gnd", 100.0)
    b.add_ideal_switch("S", "bus", "sw", 0.0, 1e-9)
    b.add_capacitor("Cs", "bus", "sw", 1e-8, 100.0)
    b.add_capacitor("Cl", "sw", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "sw", "gnd", 100.0)
    k, n = b.switch_index_of("S"), b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t >= 1e-6)
        return m
    kw = dict(dt=1e-9) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=5e-6, engine=engine, switch_fn=fn, **kw)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2", "dsed"])
def test_bus_books_the_charge_it_puts_into_a_held_capacitor(engine):
    r = _run(engine)
    q = 1e-6 * float(np.asarray(r.v("sw"))[-1]) + r.integral("i(R)")
    assert q == pytest.approx(1.04e-4, rel=1e-3)   # 1e-4 C at the edge, ~4e-6 C through R
    assert r.integral("i(V)") == pytest.approx(-q, rel=1e-8)
    assert r.integral("v(bus)*i(V)") == pytest.approx(-100.0 * q, rel=1e-8)
