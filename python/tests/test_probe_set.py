"""add-probes-and-recorders 5.1-5.4: probe names resolved by the kernel
(`record::ProbeSet`) onto the readings it already has.

Every grammar form is checked against the accessor it names on the three
engines; equality is exact where both sides are the same arithmetic on
the same stored rows (routing, not a second law)."""
from __future__ import annotations

import numpy as np
import pytest

import pulsim as p
from pulsim.errors import NetlistError, UnsupportedError

ENGINES = ("pwl", "trbdf2", "exact")


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 5.0)
    sf = p.make_pwm_switch_fn(20e3, 0.4, b.switch_index_of("S"), b.graph.num_switches)
    return b, sf


def _run(engine, **kw):
    b, sf = _buck()
    return b, p.simulate(b, t_end=2e-4, dt=1e-7, switch_fn=sf, engine=engine, **kw)


@pytest.fixture(scope="module", params=ENGINES)
def run(request):
    return request.param, *_run(request.param)


def test_voltages_are_the_stored_node_voltages(run):
    engine, b, r = run
    np.testing.assert_array_equal(r["v(vout)"], r.v("vout"))
    np.testing.assert_array_equal(r["v( sw , vout )"], r.v("sw") - r.v("vout"))


@pytest.mark.parametrize("dev", ["Vin", "S", "D1", "L", "RL"])
def test_current_is_res_i_and_the_pins_are_its_signs(run, dev):
    engine, b, r = run
    i = np.asarray(r.i(dev))
    np.testing.assert_array_equal(r[f"i({dev})"], i)
    np.testing.assert_array_equal(r[f"i({dev}.from)"], i)
    np.testing.assert_array_equal(r[f"i({dev}.to)"], -i)


@pytest.mark.parametrize("dev", ["Vin", "S", "D1", "L", "RL"])
def test_power_is_v_times_the_current_into_from(run, dev):
    engine, b, r = run
    f, to = (b.components()[[c["name"] for c in b.components()].index(dev)]["nodes"])
    names = {int(n["id"]): n["name"] for n in b.graph.nodes} if hasattr(b.graph, "nodes") else {}
    v = (r.v(names.get(int(f), "gnd")) if int(f) >= 0 else 0.0) - (
        r.v(names.get(int(to), "gnd")) if int(to) >= 0 else 0.0)
    np.testing.assert_allclose(r[f"p({dev})"], v * np.asarray(r.i(dev)), rtol=1e-6,
                               atol=1e-9 * float(np.abs(v * np.asarray(r.i(dev))).max()))


def test_res_p_is_the_power_probe(run):
    engine, b, r = run
    for dev in ("S", "D1", "RL"):
        np.testing.assert_array_equal(r.p(dev), r[f"p({dev})"])


def test_mode_bit_is_the_recorded_mask(run):
    engine, b, r = run
    for sw in ("S", "D1"):
        want = np.asarray(r.switch_states[:, b.switch_index_of(sw)], dtype=float)
        np.testing.assert_array_equal(r[f"{sw}.on"], want)


def test_power_balance_over_every_device_but_the_capacitor():
    """Tellegen at every solved row: the sum of p(dev) over the circuit is
    zero; the capacitor's share is -(sum of the others) and is bounded by
    C·v·dv/dt. Checked on a capacitor-free circuit instead: R, L, sources,
    switch, diode, VCCS (signs of every reading kind)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_switch("S", "a", "m", 1e3, 1e-9)
    b.add_diode("D", "gnd", "m", 1e3, 1e-9)
    b.add_inductor("L", "m", "o", 1e-4)
    b.add_resistor("R", "o", "gnd", 2.0)
    b.add_current_source("I", "o", "gnd", 0.5)
    b.add_vccs("G", "o", "gnd", "o", "gnd", 0.1)
    b.add_gyrator("Y", "o", "gnd", "y", "gnd", 0.05)
    b.add_resistor("Ry", "y", "gnd", 20.0)
    sf = p.make_pwm_switch_fn(20e3, 0.5, b.switch_index_of("S"), b.graph.num_switches)
    r = p.simulate(b, t_end=2e-4, dt=1e-7, switch_fn=sf, engine="pwl")
    tot = sum(np.asarray(r[f"p({d})"]) for d in ("V", "S", "D", "L", "R", "I", "G", "Y", "Ry"))
    # the gyrator is lossless: its two ports' powers cancel (round-off)
    # (both bounds: round-off of ~10 products is ~1e-15 of the scale; 1e-9 leaves 1e6 margin)
    assert np.abs(r["p(Y)"]).max() <= 1e-9 * float(np.abs(r["p(Ry)"]).max())
    assert float(np.abs(r["p(Ry)"]).max()) > 1e-3
    scale = float(np.abs(r["p(V)"]).max())
    solved = ~np.asarray(r.switch_states_unsolved, dtype=bool)
    assert np.abs(tot[solved]).max() <= 1e-9 * scale


def test_unknown_names_are_netlist_errors_with_the_nearest_names():
    b, r = _run("pwl")
    with pytest.raises(NetlistError, match=r'"i\(RL1\)".*nearest: RL'):
        r["i(RL1)"]
    with pytest.raises(NetlistError, match=r'no node "vot".*nearest: vout'):
        r["v(vot)"]
    with pytest.raises(NetlistError, match=r'no pin "gate".*valid: from, to'):
        r["i(RL.gate)"]
    with pytest.raises(NetlistError, match="not a PWL switch or diode"):
        r["RL.on"]
    with pytest.raises(NetlistError, match="not a probe name"):
        r["RL"]
    with pytest.raises(NetlistError, match="not a probe name"):
        r["v(a,b,c)"]


def test_a_reading_the_run_did_not_record_names_the_declaration():
    b, r = _run("pwl")
    for probe in ("i(C)", "p(C)", "i(C.to)"):
        with pytest.raises(UnsupportedError, match=r"record_currents=\['C'\]"):
            r[probe]


def test_a_declared_capacitor_reads_its_recorded_trace():
    b, r = _run("pwl", record_currents=["C"])
    i = np.asarray(r.i("C"))
    np.testing.assert_array_equal(r["i(C)"], i)
    np.testing.assert_array_equal(r["i(C.to)"], -i)
    np.testing.assert_array_equal(r["p(C)"], np.asarray(r.device_output("C", "power")))
    np.testing.assert_array_equal(r["C.power"], r["p(C)"])
    with pytest.raises(NetlistError, match="no channel 'charge'.*valid"):
        r["C.charge"]


def test_the_kernel_evaluates_pins_as_python_routes_them():
    """`ProbeSet.evaluate` itself (not res.i) for the pin forms: the same
    readings, so the routing in `_probes` adds no sign of its own."""
    b, r = _run("pwl")
    ps = p._pulsim.probe_compile(b, ["i(RL)", "i(RL.to)", "i(L.from)", "i(Vin.to)"])
    got = ps.evaluate(np.asarray(r.states), np.asarray(r.times))
    for k, name in enumerate(["i(RL)", "i(RL.to)", "i(L.from)", "i(Vin.to)"]):
        np.testing.assert_array_equal(got[:, k], r[name])
    assert [e["source"] for e in ps.entries] == ["linear", "linear", "column", "column"]


def test_a_device_name_the_grammar_cannot_spell_still_reads_res_i():
    """res.i takes the name whole (probe_current), not through the grammar:
    a name with parentheses, or two devices X and X.to, read as before."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 2.0)
    b.add_resistor("R(load)", "a", "gnd", 4.0)
    b.add_resistor("X", "a", "gnd", 1.0)
    b.add_resistor("X.to", "a", "gnd", 2.0)
    r = p.simulate(b, t_end=1e-6, dt=1e-7)
    assert np.asarray(r.i("R(load)"))[-1] == pytest.approx(0.5, rel=1e-9)
    assert np.asarray(r.i("X.to"))[-1] == pytest.approx(1.0, rel=1e-9)
    np.testing.assert_array_equal(r["i(X.to)"], -np.asarray(r.i("X")))  # the grammar: pin `to` of X


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_a_static_newton_kind_reads_its_law_power(engine):
    """An IGBT without a tail is a static law: p() and i() from the kernel's
    static reading, no record needed."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_voltage_source("Vg", "g", "gnd", 15.0)
    b.add_resistor("R", "a", "c", 2.0)
    b.add_igbt_level1("Q", "c", "gnd", "g")
    r = p.simulate(b, t_end=1e-5, dt=1e-7, engine=engine)
    i = np.asarray(r.i("Q"))
    assert i[-1] > 1.0
    np.testing.assert_allclose(r["p(Q)"], r.v("c") * i, rtol=1e-6, atol=1e-9)
