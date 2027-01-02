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


# A voltage source keeps 3.1.0's reading on every engine: its current integral leaves a
# capacitor loop's impulse out (only switches, diodes and Newton devices book it), so a
# v*i input-power probe of a source started across an uncharged capacitor does not refuse.


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 24.0)
    b.add_capacitor("Cin", "in", "gnd", 10e-6)   # IC left at the default
    b.add_ideal_switch("Q", "in", "sw", 0.0, 1e-9)
    b.add_diode("D", "gnd", "sw", form="branch", R_on=0.0, g_off=1e-9)
    b.add_inductor("L", "sw", "out", 47e-6)
    b.add_capacitor("Co", "out", "gnd", 22e-6, 0.0)
    b.add_resistor("R", "out", "gnd", 5.0)
    return b


def _buck_input_energy(engine):
    b = _buck()
    k, n = b.switch_index_of("Q"), b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, (t * 50e3) % 1.0 < 0.45)
        return m

    kw = dict(dt=5e-8) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-4, switch_fn=fn, engine=engine, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return r.integral("v(in)*i(Vin)")   # raised UnsupportedError on dsed before


def test_source_power_of_a_buck_with_cin_across_vin():
    # measured 2026-12-10: pwl (dt = 50 ns) -6.2297932e-3 J, dsed -6.2297669e-3 J, a gap
    # of 4.2e-6 relative (pwl's step error); band 2e-5
    assert _buck_input_energy("dsed") == pytest.approx(_buck_input_energy("pwl"), rel=2e-5)


@pytest.mark.parametrize("engine", ENGINES)
def test_source_current_takes_the_loop_impulse(engine):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_capacitor("C", "c", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "c", "gnd", 1e3)
    b.add_ideal_switch("S", "a", "c", 0.0, 1e-9)
    r = _run(b, ["S"], 0.0, engine)
    # charge balance at node a (only V and S meet): i(V) = -i(S), impulse included. V delivers
    # C*dv = 1e-6 * 10 = 1e-5 C at t = 0 plus 10 V / 1 kOhm * 5 us = 5e-8 C. Measured with the
    # source's charge booked (impulse 3.1): -1.0050000008e-5 (trbdf2), -1.005e-5 (pwl, dsed);
    # 3.1.0 read -5.0e-8 (the regular part only)
    assert _integral(r, "V") == pytest.approx(-(1e-6 * 10.0 + 10.0 / 1e3 * 5e-6), rel=1e-6)
    assert _integral(r, "S") + _integral(r, "V") == pytest.approx(0.0, abs=1e-6 * 1e-5)
    # energy: v(a) = 10 V on both sides of the instant (V holds it), so V's energy is
    # 10 V * 1.005e-5 C; the same probe refuses where the node can jump (test_switch_state_record)
    assert r.integral("v(a)*i(V)") == pytest.approx(-10.0 * 1.005e-5, rel=1e-6)


def test_series_switch_into_a_diode_loop_takes_the_charge_on_pwl():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "s", "gnd", 10.0)
    b.add_ideal_switch("S", "s", "x", 0.0, 1e-9)
    b.add_capacitor("C2", "y", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "y", "gnd", 3.0)
    b.add_diode("D1", "x", "y", form="branch", R_on=0.0, g_off=1e-9)
    n, k = b.graph.num_switches, b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t >= 1e-6)
        return m

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=4e-6, switch_fn=fn, engine="pwl", dt=1e-8)
    (q,) = [q for q in r.reinit_records if q.kind == "capacitor_loop"]
    assert sorted(q.devices) == ["D1", "S", "V"]   # V books its charge (impulse 3.1)
    q_kcl = 1e-6 * float(np.asarray(r.v("y"))[-1]) + r.integral("i(R)")
    assert _integral(r, "S") == pytest.approx(q_kcl, rel=1e-6)
    assert _integral(r, "D1") == pytest.approx(q_kcl, rel=1e-6)
    # KCL at s (only V and S meet): the source carries the same current, the charge included
    assert _integral(r, "S") + _integral(r, "V") == pytest.approx(0.0, abs=1e-6 * q_kcl)
