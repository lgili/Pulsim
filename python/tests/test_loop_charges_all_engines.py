"""A capacitor loop a gate closes puts its charge through the switches on every engine.

Before (3.1.0): `pwl` and `dsed` recorded a gated loop with no `charges`, so
`res.integral('i(S)')` left the jump out (C1 = 1 uF at 10 V onto C2 = 3 uF at 2 V:
4.0e-10 C on `pwl` / `dsed`, 6.0004e-6 C on `trbdf2`); a switch with another ON
switch at both ends had a NaN charge on `trbdf2` that `res.integral` read as 0
(three in series: 5.001e-6, 1.0e-9, 5.001e-6 C). The record's charges now come from
one KCL rule on every engine (`pwl::loop_charges`: alone at a terminal, then peeled
along a chain), and a charge KCL cannot decide is a RuntimeWarning, not a silent 0.

Oracle: the capacitor that only the switch drains, Q = C1 * (V0 - v_end), on the
same run (each circuit is built once per test).
"""

import warnings

import numpy as np
import pytest

import pulsim as p

ENGINES = ("trbdf2", "pwl", "dsed")


def _run(b, on, t_on, engine, t_end=5e-6):
    n = b.graph.num_switches
    ks = [b.switch_index_of(s) for s in on]

    def fn(t):
        m = p.SwitchStateMask(n)
        for k in ks:
            m.set(k, t >= t_on)
        return m

    kw = dict(dt=1e-9) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # the scheduler's sampled switch_fn note on dsed
        return p.simulate(b, t_end=t_end, switch_fn=fn, engine=engine, **kw)


def _integral(r, dev):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)   # no undecided charge here
        return r.integral(f"i({dev})")


@pytest.mark.parametrize("engine", ENGINES)
def test_gated_loop_charge(engine):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", 1e-6, 10.0)
    b.add_capacitor("C2", "y", "gnd", 3e-6, 2.0)
    b.add_resistor("R", "y", "gnd", 1e4)
    b.add_ideal_switch("S1", "x", "y", 0.0, 1e-9)
    r = _run(b, ["S1"], 1e-6, engine)
    loops = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert len(loops) == 1 and list(loops[0].devices) == ["S1"]
    assert loops[0].charges[0] == pytest.approx(6e-6, rel=1e-4)   # C1*C2/(C1+C2) * 8 V
    q_kcl = 1e-6 * (10.0 - float(np.asarray(r.v("x"))[-1]))
    assert _integral(r, "S1") == pytest.approx(q_kcl, rel=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_series_switches_all_decided(engine):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", 1e-6, 10.0)
    b.add_capacitor("C4", "w", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "w", "gnd", 1e4)
    b.add_ideal_switch("S1", "x", "y", 0.0, 1e-9)
    b.add_ideal_switch("S2", "y", "z", 0.0, 1e-9)
    b.add_ideal_switch("S3", "z", "w", 0.0, 1e-9)
    r = _run(b, ["S1", "S2", "S3"], 1e-6, engine)
    loops = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert len(loops) == 1
    assert sorted(loops[0].devices) == ["S1", "S2", "S3"]
    assert np.all(np.isfinite(loops[0].charges))
    for c in loops[0].charges:
        assert c == pytest.approx(5e-6, rel=1e-4)   # half of C1's 10 uC
    q_kcl = 1e-6 * (10.0 - float(np.asarray(r.v("x"))[-1]))
    for s in ("S1", "S2", "S3"):
        assert _integral(r, s) == pytest.approx(q_kcl, rel=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_loop_closed_at_start(engine):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_capacitor("C", "c", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "c", "gnd", 1e3)
    b.add_ideal_switch("S", "a", "c", 0.0, 1e-9)
    r = _run(b, ["S"], 0.0, engine)
    loops = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert len(loops) == 1 and loops[0].t == 0.0
    # C charged to 10 V at once, then 10 mA through R for 5 us
    assert _integral(r, "S") == pytest.approx(1e-5 + 10.0 / 1e3 * 5e-6, rel=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_undecided_charge_warns(engine):
    # Sa (ideal) in parallel with Sb (R_on = 1 mOhm): the rule counts any ON switch as
    # able to carry an impulse, so the split between them is not decided by KCL
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", 1e-6, 10.0)
    b.add_capacitor("C2", "y", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "y", "gnd", 1e4)
    b.add_ideal_switch("Sa", "x", "y", 0.0, 1e-9)
    b.add_switch("Sb", "x", "y", 1e3, 1e-9)
    r = _run(b, ["Sa", "Sb"], 1e-6, engine)
    loops = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert loops and any(np.isnan(c) for q in loops for c in q.charges)
    with pytest.warns(RuntimeWarning, match=r"i\(Sa\).*not decided by KCL"):
        r.integral("i(Sa)")
