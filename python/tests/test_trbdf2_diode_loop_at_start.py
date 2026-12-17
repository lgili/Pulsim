"""An ideal diode closing a capacitor loop at t = 0 reads the same on trbdf2.

Before: trbdf2's start rule looked for loops under the mode before the diode settle and
skipped diode loops, so the first step's SDIRK restart carried the charge transfer. Its
5e-17 s row read -(2 + 2*sqrt(2)) * lambda / h (-4.83e11 A for 5e-6 C) and the record
listed no charge: res.integral('i(D1)') -2.0455e-5 C against +5.0125e-6 C on pwl / dsed.
Now the start records the loop as the other engines do (a capacitor_loop at t = 0
whose charge is booked to the diode) and no row carries the impulse.
"""

import warnings

import numpy as np
import pytest

import pulsim as p


def _cdc(ic1, ic2):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", 1e-6, ic1)
    b.add_capacitor("C2", "y", "gnd", 1e-6, ic2)
    b.add_resistor("R", "y", "gnd", 1e3)
    b.add_diode("D1", "x", "y", form="branch", R_on=0.0, g_off=1e-9)
    return b, None, ["i(D1)"]


def _diode_switch(ic1, ic2):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", 1e-6, ic1)
    b.add_capacitor("C2", "y", "gnd", 3e-6, ic2)
    b.add_resistor("R", "y", "gnd", 1e3)
    b.add_ideal_switch("S", "x", "z", 0.0, 1e-9)
    b.add_diode("D1", "z", "y", form="branch", R_on=0.0, g_off=1e-9)
    n = b.graph.num_switches
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, True)
        return m
    return b, fn, ["i(D1)", "i(S)"]


def _bridge(ic, _=None):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "c", 10.0)
    b.add_resistor("Rg", "c", "gnd", 1e6)
    for nm, f, t_ in (("D1", "a", "p"), ("D2", "c", "p"), ("D3", "n", "a"), ("D4", "n", "c")):
        b.add_diode(nm, f, t_, form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("C", "p", "n", 1e-6, ic)
    b.add_resistor("R", "p", "n", 1e3)
    b.add_resistor("Rn", "n", "gnd", 1e6)
    # v(a, c): the floating source's own voltage holds across the start's impulse; v(a)
    # alone moves with the common mode, so v(a)*i(V) refuses once V books its charge
    return b, None, ["i(V)", "i(D1)", "i(D4)", "v(a, c)*i(V)"]


# (builder, the mismatched ICs, the charge-shared ICs a consistent start declares or None)
CASES = {
    "c_d_c": (_cdc, (10.0, 0.0), (5.0, 5.0)),
    "diode_and_switch": (_diode_switch, (10.0, 0.0), (2.5, 2.5)),
    # the declared 10 V bridge is not used: trbdf2 reads it wrong on its own (a diode
    # entering 8 uV off at 1.6 ns, see docs/known-limitations.md)
    "bridge": (_bridge, (0.0,), None),
}


def _run(build, ics, engine):
    b, fn, measures = build(*ics)
    kw = {"switch_fn": fn} if fn is not None else {}
    if engine == "pwl":
        kw["dt"] = 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=5e-6, engine=engine, **kw), measures


@pytest.mark.parametrize("case", sorted(CASES))
def test_diode_loop_at_start_reads_as_pwl_and_dsed(case):
    build, ic0, declared = CASES[case]
    got = {eng: _run(build, ic0, eng) for eng in ("trbdf2", "pwl", "dsed")}
    r, measures = got["trbdf2"]
    # measured: trbdf2 vs pwl / dsed 1.5e-7 (bridge), <= 7.6e-10 (the others) nominal; with
    # every R and C a few ulp off (41 fuzz seeds) the bridge reached 3.9e-6, the others 1.3e-9
    # (pwl vs dsed 5e-10): its floating side is held only by 1 MOhm against 2C/h, so trbdf2's
    # round-off in the common mode moves the 10 mA integral, as on the split DC link. 2e-5 is
    # 5x that spread.
    rel = 2e-5 if case == "bridge" else 1e-6
    for ref in ("pwl", "dsed"):
        for mname in measures:
            assert r.integral(mname) == pytest.approx(got[ref][0].integral(mname), rel=rel), \
                (ref, mname)
    (rec,) = r.reinit_records
    assert rec.kind == "capacitor_loop" and rec.t == 0.0
    # pwl's record: the same devices and charges
    (rec_pwl,) = got["pwl"][0].reinit_records
    assert sorted(rec.devices) == sorted(rec_pwl.devices)
    q = dict(zip(rec.devices, rec.charges))
    for nm, c in zip(rec_pwl.devices, rec_pwl.charges):
        assert q[nm] == pytest.approx(c, rel=1e-9)
    # no row carries the impulse (before: 4.8e11 A); the real currents are mA
    assert max(float(np.max(np.abs(np.asarray(r[m])))) for m in measures if m.startswith("i(")) < 1.0
    if declared is not None:
        # the regular part (the integral less the record's charge) is the declared start's
        r2, _ = _run(build, declared, "trbdf2")
        assert not r2.reinit_records
        for mname in measures:
            dev = mname[2:-1]
            regular = r.integral(mname) - q.get(dev, 0.0)
            # measured: 6.4e-14 / 1.0e-14 C apart on 1.25e-8 / 3.1e-9 C (the mismatched run is the
            # closer to pwl: 1.248439e-8 against the declared 1.248433e-8)
            assert regular == pytest.approx(r2.integral(mname), abs=1e-12), mname


def _src_diode(cin, c1, c2=None):
    """10 V || Cin; an ideal diode from the source into C1 || 1k; optionally one from C2 || 1k
    back into the source node."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_capacitor("Cin", "a", "gnd", 1e-6, cin)
    b.add_diode("D1", "a", "x", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("C1", "x", "gnd", 1e-6, c1)
    b.add_resistor("R1", "x", "gnd", 1e3)
    if c2 is None:
        return b, None, ["i(V)", "i(D1)"]
    b.add_diode("D2", "y", "a", form="branch", R_on=0.0, g_off=1e-9)
    b.add_capacitor("C2", "y", "gnd", 1e-6, c2)
    b.add_resistor("R2", "y", "gnd", 1e3)
    return b, None, ["i(V)", "i(D1)", "i(D2)"]


# (mismatched ICs, the declared consistent start, the diode whose loop moves 5e-6 C,
#  the engines that book it: pwl leaves D2's charge out and dsed refuses the second case)
SRC_CASES = {
    "into_diode": ((0.0, 5.0), (10.0, 10.0), "D1", ("pwl", "dsed")),
    "out_of_diode": ((0.0, 15.0, 15.0), (10.0, 15.0, 10.0), "D2", ()),
}


@pytest.mark.parametrize("case", sorted(SRC_CASES))
def test_source_onto_capacitor_with_a_diode_loop_at_start(case):
    """Before: the share was refused for the diode's charge, so Cin's charging was the first
    step's 5e-17 s row of 9.66e11 A (res.integral('i(V)') -1.7657e-6 C into_diode, -5.0e-5 C
    out_of_diode, for -5.0e-8 C and +2.5e-14 C)."""
    ics, declared, diode, refs = SRC_CASES[case]
    r, measures = _run(_src_diode, ics, "trbdf2")
    loops = {}   # per device, summed over the start's records (V is on two)
    for rec in r.reinit_records:
        for d, c in zip(rec.devices, rec.charges):
            loops[d] = loops.get(d, 0.0) + c
    # the source books what it delivers at t = 0 (impulse 3.1), by charge balance over the
    # capacitors: into_diode Cin 0 -> 10 V (1e-5 C) and C1 5 -> 10 V through D1 (5e-6 C), both
    # from V: -1.5e-5 C; out_of_diode Cin 0 -> 10 V (1e-5 C) less C2 15 -> 10 V back through D2
    # into a (5e-6 C): -5e-6 C. The diode's own record its 5e-6 C (C * dv)
    q_v = sum(c for rec in r.reinit_records for d, c in zip(rec.devices, rec.charges) if d == "V")
    assert q_v == pytest.approx({"into_diode": -1.5e-5, "out_of_diode": -5e-6}[case], rel=1e-9)
    assert loops[diode] == pytest.approx(5e-6, rel=1e-9)
    assert max(float(np.max(np.abs(np.asarray(r[m])))) for m in measures) < 1.0
    # absolute: 1e-6 of the 5e-6 C moved (the integrals sit near 0 C). Measured: 2.5e-14 C
    # (into_diode, vs pwl), 2.6e-13 / 5.2e-13 C (vs the declared start)
    band = 5e-12
    for ref in refs:
        got, _ = _run(_src_diode, ics, ref)
        for mname in measures:
            if ref == "pwl" and mname == "i(V)":
                continue   # pwl leaves Cin's 1e-5 C off V: test_pwl_books_the_source_share_at_start
            assert r.integral(mname) == pytest.approx(got.integral(mname), abs=band), (ref, mname)
    r2, _ = _run(_src_diode, declared, "trbdf2")
    assert not r2.reinit_records
    for mname in measures:
        regular = r.integral(mname) - loops.get(mname[2:-1], 0.0)
        assert regular == pytest.approx(r2.integral(mname), abs=band), mname


@pytest.mark.xfail(strict=True, reason=(
    "pwl's start writes Cin's share (charged straight from V) as a record listing D1 with no "
    "charges, so V's 1e-5 C is not booked: i(V) reads -5.05e-6 C for the balance's -1.505e-5 "
    "(Cin 1e-5 + C1 5e-6 at t = 0, plus 10 V / 1 kOhm over the run); trbdf2 and dsed read it"))
def test_pwl_books_the_source_share_at_start():
    ics, _, _, _ = SRC_CASES["into_diode"]
    r, _ = _run(_src_diode, ics, "pwl")
    assert r.integral("i(V)") == pytest.approx(-1.505e-5, rel=1e-6)
