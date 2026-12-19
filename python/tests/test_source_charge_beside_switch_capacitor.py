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


@pytest.mark.parametrize("engine", ["pwl", "trbdf2", "esdirk43", "dsed"])
@pytest.mark.parametrize("delta", [0.0, 1e-6, 1e-4, 1e-3, 1e-2, 1.0, 100.0])
def test_bus_books_a_small_jump_into_the_held_capacitor(delta, engine):
    """Cs across S at delta, Cl at 100 - delta, R 1e15 Ohm: closing S moves Cl by delta, so V
    delivers Cl·delta (R adds at most 100 V/R·T = 5e-19 C). trbdf2 skipped Cl under atol +
    rtol·|v| (delta < 1e-3 V) and its next row read i(V) -5.0e-5 C at delta 1e-4 (closed form
    -1e-10), -4.95e-8 C at delta 0. abs: half the closed form, so a jump booked zero times
    (error Cl·delta) fails at every delta > 0; at delta 0 (nothing to book) Cl * 1e-6 V:
    fuzzed trbdf2 runs drift to 9.1e-13 C there: the right-limit row after the closure reads
    i(V) 0.5..1.3 mA at EVERY delta on both integrators (truth 1e-13 A), booked over the next
    step. Its backward-Euler solve spans 2·h_p ~ 3e-15 s, so its rows carry C/(2h_p)·v ~ 4e10
    A and a solve at the 64-eps refinement floor still leaves ~5e-4 A in the current (wave 20;
    a re-solve from that solve's own slots moved it by 1.4..2.5 mA: open, tasks.md)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "bus", "gnd", 100.0)
    b.add_ideal_switch("S", "bus", "sw", 0.0, 1e-9)
    b.add_capacitor("Cs", "bus", "sw", 1e-8, delta)
    b.add_capacitor("Cl", "sw", "gnd", 1e-6, 100.0 - delta)
    b.add_resistor("R", "sw", "gnd", 1e15)
    k, n = b.switch_index_of("S"), b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t >= 1e-6)
        return m
    kw = dict(dt=1e-9) if engine == "pwl" else {}
    if engine == "esdirk43":
        engine, kw = "trbdf2", {"integrator": "esdirk43"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=5e-6, engine=engine, switch_fn=fn, **kw)
    tol = 0.5 * 1e-6 * delta if delta > 0 else 1e-6 * 1e-6
    assert r.integral("i(V)") == pytest.approx(-1e-6 * delta, rel=1e-6, abs=tol)
