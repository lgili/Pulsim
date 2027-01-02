"""A voltage source across an uncharged capacitor at the start reads the same on trbdf2.

Before: no ideal element closes the V-C loop, so trbdf2 recorded nothing and its start
probe committed the charging jump as a 1e-16 s trapezoidal row reading -2*C*dv/h
(-4.8e12 A on a buck's Cin). res.integral's trapezoid spread that row over both
neighbouring steps: i(Vin) -2.8996e-3 C on the buck (pwl / dsed -2.5957e-4), i(Vdc)
-4.0039e-2 C on the half bridge (pwl / dsed -3.9314e-5). Now the start is the
charge-shared row 0, recorded as the exact engine records it (a capacitor_loop at t = 0
listing the source with charge 0: a source's current integral reads the regular part on
every engine). Each engine's circuit is built once; the bands are relative.
"""

import re
import warnings

import numpy as np
import pytest

import pulsim as p

from tests._esdirk43_param import generate, trbdf2_integrator  # noqa: E402,F401

# the variable-step event tests also run on integrator='esdirk43'
# (add-high-order-stiff-integrator 4.3; see tests/_esdirk43_param.py)
pytestmark = pytest.mark.usefixtures("trbdf2_integrator")


def pytest_generate_tests(metafunc):
    generate(metafunc)


def _buck(ic):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 24.0)
    b.add_capacitor("Cin", "in", "gnd", 10e-6, ic)
    b.add_ideal_switch("Q", "in", "sw", 0.0, 1e-9)
    b.add_diode("D", "gnd", "sw", form="branch", R_on=0.0, g_off=1e-9)
    b.add_inductor("L", "sw", "out", 47e-6)
    b.add_capacitor("Co", "out", "gnd", 22e-6, 0.0)
    b.add_resistor("R", "out", "gnd", 5.0)
    return b, ["Q"]


def _half_bridge(ic, ic2=None):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "p", "n", 400.0)
    b.add_resistor("Rg", "n", "gnd", 1e6)
    b.add_capacitor("C1", "p", "m", 100e-6, ic)
    b.add_capacitor("C2", "m", "n", 100e-6, ic if ic2 is None else ic2)
    b.add_ideal_switch("S1", "p", "sw", 0.0, 1e-9)
    b.add_ideal_switch("S2", "sw", "n", 0.0, 1e-9)
    b.add_inductor("L", "sw", "o", 1e-3)
    b.add_resistor("R", "o", "m", 10.0)
    return b, ["S1", "S2"]


# (builder, source, its + node, the capacitor IC that matches the source, the charge it
# delivers at t = 0 into the capacitors from IC 0: Cin 10 uF * 24 V; C1 + C2 in series,
# 50 uF * 400 V). The half bridge's source floats (1 MOhm to ground): its power is
# v(p, n)*i(Vdc), held across the instant; v(p) alone moves with the common mode
CASES = {"buck": (_buck, "Vin", "in", 24.0, 10e-6 * 24.0),
         "half_bridge": (_half_bridge, "Vdc", "p, n", 200.0, 50e-6 * 400.0)}


def _run(mk, ic, engine):
    b, sws = mk(ic)
    n = b.graph.num_switches
    ks = [b.switch_index_of(s) for s in sws]

    def fn(t):
        m = p.SwitchStateMask(n)
        ph = (t * 50e3) % 1.0
        m.set(ks[0], ph < 0.45)
        if len(ks) > 1:
            m.set(ks[1], 0.5 <= ph < 0.95)
        return m

    kw = dict(dt=5e-8) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # dsed's sampled switch_fn note
        return b, p.simulate(b, t_end=1e-4, switch_fn=fn, engine=engine, **kw)


def _measures(r, src, node):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return (r.integral(f"i({src})"), r.integral(f"v({node})*i({src})"),
                r.avg(f"i({src})"))


@pytest.mark.parametrize("consistent", [False, True], ids=["ic0", "ic_at_source"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_source_current_and_power_agree_across_engines(case, consistent):
    mk, src, node, v_ok, q0 = CASES[case]
    ic = v_ok if consistent else 0.0
    got = {eng: _run(mk, ic, eng) for eng in ("trbdf2", "pwl", "dsed")}
    m = {eng: _measures(r, src, node) for eng, (_, r) in got.items()}
    # measured on the fix: trbdf2 vs pwl <= 1.9e-6, vs dsed <= 3.9e-6 (every case,
    # the same gaps as with the IC declared, i.e. the engines' own integration error);
    # before, trbdf2 read 11x (buck) and 1000x (half bridge) at IC 0. Over 300 round-off
    # draws of R and C the half bridge at IC 0 stays within 7.6e-6 of pwl (IC 200: 1.48e-5)
    rel = 2e-5
    for ref in ("pwl", "dsed"):
        for a, c in zip(m["trbdf2"], m[ref]):
            assert a == pytest.approx(c, rel=rel), (ref, m)
    _, r = got["trbdf2"]
    # no row carries the charging impulse: the real currents are a few amperes
    assert float(np.max(np.abs(np.asarray(r[f"i({src})"])))) < 100.0
    loops = [q for q in r.reinit_records if q.kind == "capacitor_loop" and q.t == 0.0]
    if consistent:
        assert loops == []
    else:
        assert len(loops) == 1
        # the source books the charge it delivers (impulse 3.1; listed at 0 C before)
        assert list(loops[0].devices) == [src]
        assert list(loops[0].charges) == [pytest.approx(-q0, rel=1e-9)]
        assert loops[0].sample == 0
        dsed_loop = got["dsed"][1].reinit_records[0]
        assert loops[0].dW == pytest.approx(dsed_loop.dW, rel=1e-9)   # 1/2 C dv^2: 2.88e-3 / 4 J


def _series_caps(ic):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_capacitor("C1", "a", "m", 1e-6, ic["C1"])
    b.add_capacitor("C2", "m", "gnd", 3e-6, ic["C2"])
    b.add_resistor("Rm", "m", "gnd", 1e6)
    b.add_resistor("R", "a", "gnd", 1e3)
    return b, None, ["i(V)", "v(a)*i(V)", "i(Rm)"], 5e-6


def _two_sources(ic):
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", 10.0)
    b.add_voltage_source("V2", "b", "a", 5.0)
    b.add_capacitor("C", "b", "gnd", 1e-6, ic["C"])
    b.add_capacitor("C1", "a", "gnd", 2e-6, ic["C1"])
    b.add_resistor("R", "b", "gnd", 1e3)
    return b, None, ["i(V1)", "i(V2)", "v(b)*i(V2)"], 5e-6


def _switched(mk, sws, phases, measures):
    def build(ic):
        b, _ = mk(ic)
        n = b.graph.num_switches
        ks = [b.switch_index_of(s) for s in sws]

        def fn(t):
            m = p.SwitchStateMask(n)
            ph = (t * 50e3) % 1.0
            for k, (lo, hi) in zip(ks, phases):
                m.set(k, lo <= ph < hi)
            return m
        return b, fn, measures, 1e-4
    return build


def _buck_steady(ic):
    # Q OFF at t = 0 with L at 2 A: row 0 turns D on (the start's mode is re-decided)
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 24.0)
    b.add_capacitor("Cin", "in", "gnd", 10e-6, ic["Cin"])
    b.add_ideal_switch("Q", "in", "sw", 0.0, 1e-9)
    b.add_diode("D", "gnd", "sw", form="branch", R_on=0.0, g_off=1e-9)
    b.add_inductor("L", "sw", "out", 47e-6, 2.0)
    b.add_capacitor("Co", "out", "gnd", 22e-6, ic["Co"])
    b.add_resistor("R", "out", "gnd", 5.0)
    return b, ["Q"]


_BUCK_M = ["i(Vin)", "v(in)*i(Vin)", "i(Q)", "i(D)"]
# (builder, the mismatched ICs, each capacitor's terminals)
EQUIV = {
    "buck": (_switched(lambda ic: _buck(ic["Cin"]), ["Q"], [(0.0, 0.45)], _BUCK_M),
             {"Cin": 0.0}, {"Cin": ("in", "gnd")}),
    "half_bridge": (_switched(lambda ic: _half_bridge(ic["C1"], ic["C2"]), ["S1", "S2"],
                              [(0.0, 0.45), (0.5, 0.95)],
                              ["i(Vdc)", "v(p, n)*i(Vdc)", "i(S1)", "i(S2)"]),
                    {"C1": 0.0, "C2": 0.0}, {"C1": ("p", "m"), "C2": ("m", "n")}),
    "series_caps": (_series_caps, {"C1": 0.0, "C2": 0.0}, {"C1": ("a", "m"), "C2": ("m", "gnd")}),
    "two_sources": (_two_sources, {"C": 0.0, "C1": 0.0}, {"C": ("b", "gnd"), "C1": ("a", "gnd")}),
    "buck_redecided": (_switched(_buck_steady, ["Q"], [(0.5, 0.95)], _BUCK_M),
                       {"Cin": 0.0, "Co": 10.0}, {"Cin": ("in", "gnd"), "Co": ("out", "gnd")}),
}


def _sim(build, ic):
    b, fn, measures, t_end = build(ic)
    kw = {} if fn is None else {"switch_fn": fn}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t_end, engine="trbdf2", **kw), measures


@pytest.mark.parametrize("case", sorted(EQUIV))
def test_trbdf2_mismatched_start_runs_as_its_row0_declared(case):
    build, ic0, caps = EQUIV[case]
    r, measures = _sim(build, ic0)

    def v0(n):
        return 0.0 if n == "gnd" else float(np.asarray(r.v(n))[0])
    declared = {c: v0(a) - v0(k) for c, (a, k) in caps.items()}
    r2, _ = _sim(build, declared)
    assert [q.kind for q in r.reinit_records][:1] == ["capacitor_loop"] and not r2.reinit_records
    # the first step is the declared start's, not the probe floor's (1e-14 s before)
    assert r.times[1] == pytest.approx(r2.times[1], rel=1e-6) and r.times[1] > 1e-13
    # measured: identical (rel 0) on every case; before, the half bridge's start probe
    # was committed at the floor on round-off draws, and the re-decided buck read
    # i(Vin) +6.2855e-5 C against -1.0685e-4 C (peak 1.7e11 A). The half bridge's
    # midpoint (1 MOhm to ground) amplifies round-off: two builds whose R and C differ by
    # a few ulp (as a fuzzed run draws them) read up to 1.9e-6 apart, and 300 such draws
    # stay within 1.5e-5 of pwl; so its band is the engines' (2e-5)
    rel = 2e-5 if case == "half_bridge" else 1e-6
    for mname in measures:
        # the mismatched start adds its record's charge (a source's too, impulse 3.1) times the
        # probe's coefficient at the declared row 0: the regular parts are the declared run's
        assert r.integral(mname) - _closed(case, r, mname) == pytest.approx(
            r2.integral(mname), rel=rel), mname
        # and the records book that closed form (subtracting their own charge checked none)
        q = _closed(case, r, re.sub(r"^v\([^)]*\)\*", "", mname))
        booked = sum(c for rec in r.reinit_records if rec.t == 0.0
                     for d, c in zip(rec.devices, rec.charges) if d == mname.split("(")[-1][:-1])
        assert booked == pytest.approx(q, rel=1e-9, abs=1e-15), mname


# The start's charge through each source, by charge balance on the capacitors' jumps from
# the given ICs to row 0 (C·dv; a series chain carries one charge; a source delivers it, -)
START_Q = {
    "buck": {"Vin": -10e-6 * 24.0},                  # Cin 0 -> 24 V across Vin
    "buck_redecided": {"Vin": -10e-6 * 24.0},        # Co starts at its 10 V: no jump
    "half_bridge": {"Vdc": -100e-6 * 200.0},         # C1, C2 in series, 0 -> 200 V each
    "series_caps": {"V": -1e-6 * 7.5},               # C1 0 -> 7.5 V (= C2 3 uF 0 -> 2.5 V)
    "two_sources": {"V2": -1e-6 * 15.0,              # C (b-gnd) 0 -> 15 V through V2 and V1
                    "V1": -1e-6 * 15.0 - 2e-6 * 10.0},   # plus C1 (a-gnd) 0 -> 10 V
}


def _closed(case, r, mname):
    """The closed-form start charge in ``mname`` (i(X) or v(..)*i(X)) times its coefficient at
    row 0 (the declared row: a source-held voltage holds across the instant)."""
    m = re.fullmatch(r"(?:v\(([^)]*)\)\*)?i\((\w+)\)", mname)
    q = START_Q[case].get(m.group(2), 0.0)
    if m.group(1) is None:
        return q
    a, *k = [s.strip() for s in m.group(1).split(",")]
    v = float(np.asarray(r.v(a))[0]) - (float(np.asarray(r.v(k[0]))[0]) if k else 0.0)
    return v * q


def test_trbdf2_start_record_lists_only_the_source_across_the_capacitor():
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", 10.0)
    b.add_capacitor("C", "a", "gnd", 1e-6, 0.0)
    b.add_resistor("R", "a", "gnd", 1e3)
    b.add_voltage_source("V2", "x", "gnd", 5.0)   # shares only ground with C
    b.add_resistor("R2", "x", "gnd", 1e3)
    r = p.simulate(b, t_end=5e-6, engine="trbdf2")
    (rec,) = r.reinit_records
    assert list(rec.devices) == ["V1"] and list(rec.states) == ["C"]
    # charge balance: C * 10 V = 1e-5 C at t = 0 (booked to V1, impulse 3.1) plus
    # 10 V / 1 kOhm * 5 us = 5e-8 C; V2 shares only ground and books nothing
    assert list(rec.charges) == [pytest.approx(-1e-5, rel=1e-9)]
    assert r.integral("i(V1)") == pytest.approx(-(1e-5 + 5.0e-8), rel=1e-6)


def test_trbdf2_start_record_needs_no_device_entry_in_the_loss_summary():
    b, r = _run(_buck, 0.0, "trbdf2")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        s = p.device_loss_summary(b, r)
    assert {e["name"]: e.get("E_impulse_total") for e in s}["Q"] == 0.0


def test_trbdf2_start_record_refused_under_on_impulse_error():
    b, _ = _buck(0.0)
    with pytest.raises(p.UnsupportedError, match="on_impulse='error'"):
        # as pwl / dsed refuse it ("'Q' / 'Vin' makes Cin dependent")
        p.simulate(b, t_end=1e-6, engine="trbdf2", on_impulse="error", undriven="open")
