"""A sine source closes S onto an uncharged 1 uF at t_on = 1 us: the re-initialisation puts
q = -C*vs(t_r) through V at the record's instant t_r, so v(a)*i(V) over a window that holds the
instant books vs(t_r)*q = -C*vs(t_r)**2 (closed form, engine-free given t_r). Before, the held
factor took DC sources only and refused the sine. The phase puts vs(t_on) = 10 + 5*sin(pi/3),
4.33 V off the offset, on a 1.57e6 V/s slope (the row after the instant reads it O(h) later).
The window ends 1e-12 s after t_r: the regular part there is <= 1.6 A * 15 V * 1e-12 s = 2.4e-11
J, 1.2e-7 of the impulse. dsed refuses the circuit (a time-varying source in a capacitor loop).
A pulse source whose edge falls at the instant, and a node no source holds, still refuse."""
import math
import warnings

import pytest

import pulsim as p
from pulsim._refusal import UnsupportedError

F, A, OFF, TON, C = 1e5, 5.0, 10.0, 1e-6, 1e-6
PH = math.pi / 3 - 2 * math.pi * F * TON
ENGINES = {"pwl": dict(engine="pwl", dt=1e-9), "trbdf2": dict(engine="trbdf2"),
           "esdirk43": dict(engine="trbdf2", integrator="esdirk43")}


def _vs(t):
    return OFF + A * math.sin(2 * math.pi * F * t + PH)


def _run(b, kw, at="a"):
    b.add_ideal_switch("S", at, "c", 0.0, 1e-9)
    b.add_capacitor("C", "c", "gnd", C, 0.0)
    b.add_resistor("R", "c", "gnd", 1e15)
    k, n = b.switch_index_of("S"), b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t >= TON)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1.5e-6, switch_fn=fn, **kw)
    (rec,) = r.reinit_records
    tr = float(rec.t)
    assert abs(tr - TON) <= 1.1e-9
    return r, tr, tr + 1e-12


def _sine(b, name, pos, neg):
    b.add_sine_voltage_source(name, pos, neg, OFF, A, F, PH)


@pytest.mark.parametrize("engine", list(ENGINES))
def test_sine_source_books_its_value_at_the_instant(engine):
    b = p.CircuitBuilder()
    _sine(b, "V", "a", "gnd")
    r, tr, b1 = _run(b, ENGINES[engine])
    q = r.integral("i(V)", 0.0, b1)
    # the energy is the source's value AT the instant times the booked charge
    assert r.integral("v(a)*i(V)", 0.0, b1) == pytest.approx(_vs(tr) * q, rel=1e-6)
    if engine == "pwl":
        pytest.xfail("pwl's record charge is C*vs(t_r + dt): 1.1e-4 off the closed form")
    assert q == pytest.approx(-C * _vs(tr), rel=1e-6)
    assert r.integral("v(a)*i(V)", 0.0, b1) == pytest.approx(-C * _vs(tr) ** 2, rel=1e-6)


@pytest.mark.parametrize("engine", list(ENGINES))
def test_chains_and_floating_sources(engine):
    # DC V2 on top of sine V1: v(b) = vs + 3, v(b, a) = 3
    b = p.CircuitBuilder()
    _sine(b, "V1", "a", "gnd")
    b.add_voltage_source("V2", "b", "a", 3.0)
    r, tr, b1 = _run(b, ENGINES[engine], at="b")
    q = r.integral("i(V2)", 0.0, b1)
    assert r.integral("v(b)*i(V2)", 0.0, b1) == pytest.approx((_vs(tr) + 3.0) * q, rel=1e-6)
    assert r.integral("v(b, a)*i(V2)", 0.0, b1) == pytest.approx(3.0 * q, rel=1e-6)
    # floating sine V2 on top of DC V1: v(b, a) = vs, v(b) = 4 + vs
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", 4.0)
    _sine(b, "V2", "b", "a")
    r, tr, b1 = _run(b, ENGINES[engine], at="b")
    q = r.integral("i(V2)", 0.0, b1)
    assert r.integral("v(b, a)*i(V2)", 0.0, b1) == pytest.approx(_vs(tr) * q, rel=1e-6)
    assert r.integral("v(a, b)*i(V2)", 0.0, b1) == pytest.approx(-_vs(tr) * q, rel=1e-6)
    assert r.integral("v(b)*i(V2)", 0.0, b1) == pytest.approx((4.0 + _vs(tr)) * q, rel=1e-6)


@pytest.mark.parametrize("engine", list(ENGINES))
def test_an_edge_at_the_instant_or_an_unheld_node_still_refuses(engine):
    b = p.CircuitBuilder()
    _sine(b, "V", "a", "gnd")
    r, _, b1 = _run(b, ENGINES[engine])
    with pytest.raises(UnsupportedError, match="not linear in i"):
        r.integral("v(c)*i(V)", 0.0, b1)
    b = p.CircuitBuilder()   # a pulse source steps 0 -> 10 V at the switch's own instant
    b.add_pulse_voltage_source("V", "a", "gnd", 0.0, 10.0, TON, 1.0)
    r, _, b1 = _run(b, ENGINES[engine])
    with pytest.raises(UnsupportedError, match="not linear in i"):
        r.integral("v(a)*i(V)", 0.0, b1)


def test_dsed_refuses_the_sine_capacitor_loop():
    b = p.CircuitBuilder()
    _sine(b, "V", "a", "gnd")
    with pytest.raises(UnsupportedError, match="time-varying source"):
        _run(b, dict(engine="dsed"))
