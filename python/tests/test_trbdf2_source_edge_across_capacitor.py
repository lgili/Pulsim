"""A zero-rise source edge across a capacitor after the start reads the same on trbdf2.

Before: trbdf2 landed on the edge and committed its femtosecond probe across the jump as a
row of -2·C·Δv/h: 0 -> 10 V at 1 us into 1 uF || 1k stored -5.8e9 A at 1 us + 3.45 fs and
res.integral('i(V)') read -1.0185e-5 C against pwl's -4.0e-8 C (a source's zero-time charge
is not counted, task 1.3). Now the edge is recorded as the start is (a capacitor_loop at the
edge listing the source with charge 0) and the state there is the charge-shared one.
"""

import warnings

import numpy as np
import pytest

import pulsim as p


def _pulse(rise=0.0):
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("V", "a", "gnd", 0.0, 10.0, 1e-6, 1.0, 0.0, rise, rise)
    b.add_capacitor("C", "a", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "a", "gnd", 1e3)
    return b, None, ["i(V)"]


def _pwm(rise=0.0, phase=0.0):
    b = p.CircuitBuilder()
    b.add_pwm_voltage_source("V", "a", "gnd", 10.0, 0.0, 1e6, 0.3, phase)
    b.add_capacitor("C", "a", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "a", "gnd", 1e3)
    return b, None, ["i(V)"]


def _with_gate(rise=0.0):
    """The source edge at 1 us is also a gate edge: S closes 1 uF || 1k onto node a."""
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("V", "a", "gnd", 0.0, 10.0, 1e-6, 1.0, 0.0, rise, rise)
    b.add_capacitor("C", "a", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "a", "gnd", 1e3)
    b.add_ideal_switch("S", "a", "b", 0.0, 1e-9)
    b.add_resistor("Rs", "b", "c", 10.0)
    b.add_capacitor("C2", "c", "gnd", 1e-6, 0.0)
    b.add_resistor("R2", "c", "gnd", 1e3)
    n = b.graph.num_switches
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, t >= 1e-6)
        return m
    return b, fn, ["i(V)", "i(S)"]


def _run(build, engine, rise=0.0):
    b, fn, measures = build(rise)
    kw = {"switch_fn": fn} if fn is not None else {}
    if engine == "pwl":
        kw["dt"] = 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=5e-6, engine=engine, **kw), measures


PWM_EDGES = (3e-7, 1e-6, 1.3e-6, 2e-6, 2.3e-6, 3e-6, 3.3e-6, 4e-6, 4.3e-6)
# (builder, the zero-rise edges after the start)
CASES = {
    "pulse": (_pulse, (1e-6,)),
    "pwm": (_pwm, PWM_EDGES),
    # edges before the phase (one and three periods): they were no breakpoints and kept
    # their rows (phase 1e-6: 6.83e11 A at 0.3 us, i(V) +3.41e-5 C; 3.1.0 -7.59e-5 C)
    "pwm_phase_1us": (lambda rise=0.0: _pwm(rise, 1e-6), PWM_EDGES),
    "pwm_phase_3us": (lambda rise=0.0: _pwm(rise, 3e-6), PWM_EDGES),
    "pulse_and_gate_edge": (_with_gate, (1e-6,)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_zero_rise_edge_reads_as_pwl(case):
    print(p.__file__)
    build, edges = CASES[case]
    r, measures = _run(build, "trbdf2")
    ref, _ = _run(build, "pwl")
    # one record per edge, at the edge, the source with the charge it delivers (impulse 3.1):
    # KCL at a (V, C and R meet; R takes none in zero time), C * 10 V = 1e-5 C, out of V's +
    # terminal on a rising edge (-1e-5) and back on a falling one; pwl's record books the same
    recs = [rec for rec in r.reinit_records if rec.t > 0.0]
    assert [rec.t for rec in recs] == pytest.approx(list(edges), abs=1e-15)
    q_pwl = {round(rec.t, 12): dict(zip(rec.devices, rec.charges)).get("V")
             for rec in ref.reinit_records if rec.t > 0.0}
    for rec in recs:
        assert rec.kind == "capacitor_loop" and "C" in rec.states
        q = dict(zip(rec.devices, rec.charges))["V"]
        assert abs(q) == pytest.approx(1e-5, rel=1e-6)
        assert q == pytest.approx(q_pwl[round(rec.t, 12)], rel=1e-6)
    # no stored row above the regular peak: 10 V / 1k (+ 10 V / 10 Ohm into C2's branch)
    peak = 1.1 if case == "pulse_and_gate_edge" else 1.1e-2
    for mname in measures:
        assert float(np.max(np.abs(np.asarray(r[mname])))) < peak, mname
    # measured: 1e-14 C (pulse, pwm) on 4e-8 / 1.5e-8 C; the gate edge's i(S) books C2's
    # regular charge through 10 Ohm (1e-5 C). Band: 1e-6 relative of the 1e-5 C each edge
    # moves, the same as the start's.
    for mname in measures:
        assert r.integral(mname) == pytest.approx(ref.integral(mname), abs=1e-11), mname


@pytest.mark.parametrize("rise", [1e-9, 1e-8, 1e-7])
def test_finite_rise_is_integrated_not_recorded(rise):
    """A ramp's current is regular (C·dv/dt): no record, and the integral is the exact
    C·10 V + 10 V / 1k · (4 us - rise/2). Measured gap 9.7e-11 C at the default tolerances
    (7e-14 C at rtol 1e-8): the controller's, so the band is 2e-10 C (2e-5 of 1e-5 C)."""
    r, _ = _run(_pulse, "trbdf2", rise)
    assert not r.reinit_records
    exact = -(1e-6 * 10.0 + 10.0 / 1e3 * (4e-6 - rise / 2))
    assert r.integral("i(V)") == pytest.approx(exact, abs=2e-10)


@pytest.mark.parametrize("engine", ("trbdf2", "pwl"))
def test_power_across_a_source_edge_refuses(engine):
    """V books C * 10 V = 1e-5 C at its zero-rise edge (impulse 3.1), but v(a) jumps 0 -> 10 V
    inside that record: v(a)*i(V) has no value there (v_right * q = 1e-4 J; the pure-capacitor
    rise limit 1/2 C V^2 = 5e-5 J; the event view's two rows both read 0 V). Refused, where a DC
    source's held node takes v * q (test_loop_charges_all_engines)."""
    r, _ = _run(_pulse, engine)
    with pytest.raises(ValueError, match="not linear in i"):
        r.integral("v(a)*i(V)")
