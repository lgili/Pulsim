"""add-probes-and-recorders group 7: probes declared on the circuit
(builder.add_probe, YAML ``probes:``), the declared i(C) as record_currents,
and RecordOptions(what=Probes([...])): only the selected columns are kept."""

import math

import numpy as np
import pytest

import pulsim as p
from pulsim._refusal import UnsupportedError

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

_SW = p.make_pwm_switch_fn(frequency=50e3, duty=0.4, switch_idx=0, num_switches=2)
_ENGINES = [("pwl", {"dt": 1e-7}), ("trbdf2", {})]


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("S", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    return b


def test_add_probe_resolves_at_declaration_and_names_the_nearest():
    b = _buck()
    with pytest.raises(p.NetlistError, match=r'no device "Lx"; nearest: L') as e:
        b.add_probe("i(Lx)")
    assert e.value.suggestions == ["L"]
    with pytest.raises(p.NetlistError, match="not a probe name"):
        b.add_probe("v(out")
    with pytest.raises(p.NetlistError, match='no node "outt"; nearest: out'):
        b.add_probe("v(outt)")
    assert b.probes() == []   # a refused name declares nothing
    assert b.add_probe("v( out )") == "v(out)"
    b.add_probe("i(C)")
    b.add_probe("v(out)")   # declared once
    assert b.probes() == ["v(out)", "i(C)"]


def test_declared_probes_travel_with_the_circuit():
    b = _buck()
    b.add_probe("v(out)")
    b.add_probe("S.on")
    c = b.build()
    text = c.to_yaml()
    assert 'probes:\n  - "v(out)"\n  - "S.on"\n' in text
    assert p.Circuit.from_yaml(text).to_yaml() == text
    with pytest.raises(Exception, match='no device "Q"'):
        p.Circuit.from_yaml(text.replace('"S.on"', '"Q.on"'))


_YAML = (
    "circuit:\n  devices:\n"
    "    - {type: voltage_source, name: V1, from: in, to: gnd, V: 5.0}\n"
    "    - {type: resistor, name: R1, from: in, to: out, R: 1000.0}\n"
    "    - {type: capacitor, name: C1, from: out, to: gnd, C: 1.0e-6}\n"
    '  probes: ["v(out)", "i(C1)"]\n')


def test_yaml_probes_key():
    lc = p.load_yaml_string(_YAML)
    b = getattr(lc, "builder", lc)
    assert b.probes() == ["v(out)", "i(C1)"]
    with pytest.raises(Exception, match=r'circuit\.probes: probe "i\(C9\)": no device "C9"'):
        p.load_yaml_string(_YAML.replace('"i(C1)"', '"i(C9)"'))


@pytest.mark.parametrize("engine,kw", _ENGINES)
def test_declared_capacitor_current_is_record_currents(engine, kw):
    """One mechanism: a declared i(C) records the committed companion current
    exactly as record_currents=["C"]; the stored arrays do not move."""
    ref = p.simulate(_buck(), 2e-4, switch_fn=_SW, record_currents=["C"], **kw)
    b = _buck()
    b.add_probe("i(C)")
    res = p.simulate(b, 2e-4, switch_fn=_SW, **kw)
    assert np.array_equal(res.times, ref.times) and np.array_equal(res.states, ref.states)
    assert np.array_equal(res.i("C"), ref.i("C"))
    assert np.array_equal(res["i(C)"], ref["i(C)"])
    with pytest.raises(UnsupportedError, match=r"add_probe\('i\(C\)'\)"):
        p.simulate(_buck(), 2e-4, switch_fn=_SW, **kw).i("C")


def test_a_state_function_probe_attaches_no_trace():
    b = _buck()
    b.add_probe("v(out)")
    b.add_probe("i(L)")
    res = p.simulate(b, 2e-4, switch_fn=_SW, dt=1e-7)
    ref = p.simulate(_buck(), 2e-4, switch_fn=_SW, dt=1e-7)
    assert getattr(res, "_xdev_trace", None) is None
    assert np.array_equal(res.states, ref.states)


_RECOMPUTABLE = ["v(out)", "v(in,out)", "i(L)", "i(R)", "i(R.to)", "p(R)", "i(S)", "p(D)",
                 "S.on", "D.on", "i(V)"]


@pytest.mark.parametrize("engine,kw", _ENGINES)
def test_selected_columns_equal_the_post_hoc_reading_bit_for_bit(engine, kw):
    full = p.simulate(_buck(), 2e-4, switch_fn=_SW, **kw)
    sel = p.simulate(_buck(), 2e-4, switch_fn=_SW, **kw,
                     recorders=[p.RecordOptions(what=p.Probes(_RECOMPUTABLE))])
    assert np.array_equal(sel.times, full.times)
    for name in _RECOMPUTABLE:
        assert np.array_equal(sel[name], full[name]), name
    with pytest.raises(UnsupportedError, match="what=Probes") as e:
        sel.states
    assert e.value.feature == "what"
    with pytest.raises(UnsupportedError, match="kept only the probes"):
        sel["v(sw)"]


def _kinds(r_g=50.0):
    # static Newton kinds, a gyrator, the four controlled sources, windings
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 1.0, 5.0, 10e3)
    b.add_resistor("R1", "in", "a", 10.0)
    b.add_shockley_diode("D", "a", "gnd")
    b.add_voltage_source("Vdd", "vdd", "gnd", 12.0)
    b.add_resistor("RD", "vdd", "dd", 100.0)
    b.add_mosfet_level1("M", "dd", "gnd", "in", 2e-3, 1.0)
    b.add_gyrator("G", "in", "gnd", "g2", "gnd", 1e-2)
    b.add_resistor("RG", "g2", "gnd", r_g)
    b.add_vcvs("E", "in", "gnd", "e", "gnd", 2.0)
    b.add_resistor("RE", "e", "gnd", 100.0)
    b.add_vccs("Gm", "in", "gnd", "gm", "gnd", 1e-3)
    b.add_resistor("RGm", "gm", "gnd", 1e3)
    b.add_cccs("F", "Vdd", "f", "gnd", 0.5)
    b.add_resistor("RF", "f", "gnd", 10.0)
    b.add_ccvs("H", "Vdd", "h", "gnd", 10.0)
    b.add_resistor("RH", "h", "gnd", 100.0)
    b.add_winding("W1", "in", "w", "m1", "gnd", 20)
    b.add_resistor("RW", "w", "gnd", 20.0)
    b.add_winding("W2", "s", "gnd", "gnd", "m1", 10)
    b.add_resistor("RS", "s", "gnd", 5.0)
    b.add_permeance("Pc", "m1", "gnd", 2.6e-6)
    b.add_transformer("T", "in", "t1", "t2", "gnd", 1e-3, 4e-3, 0.99)
    b.add_resistor("RT1", "t1", "gnd", 5.0)
    b.add_resistor("RT2", "t2", "gnd", 20.0)
    b.add_current_source("I", "gnd", "ci", 0.1)
    b.add_resistor("RI", "ci", "gnd", 10.0)
    b.add_ideal_transformer("X", "in", "x1", "x2", "gnd", 2.0)
    b.add_resistor("RX1", "x1", "gnd", 5.0)
    b.add_resistor("RX2", "x2", "gnd", 50.0)
    b.add_voltage_source("Vbus", "dc", "gnd", 24.0)
    b.add_resistor("RQ", "dc", "c", 10.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 0.0, 15.0, 0.0, 5e-5, 0.0, 1e-6, 1e-6)
    b.add_igbt_level1("Q", "c", "gnd", "g", V_T=5.0, kappa=4.0, v_knee=0.01)
    b.add_resistor("RLs", "in", "ls", 1.0)
    b.add_saturable_inductor("Ls", "ls", "gnd", 1e-4, 2.0, 1e-5)
    b.add_resistor("RCn", "in", "k", 100.0)
    b.add_nonlinear_capacitor("Cn", "k", "gnd", 2e-9, 25.0, 0.5)
    return b


# p(G) of the lossless gyrator is round-off (8e-22 on pwl, 0 on trbdf2): i(G) only
_KIND_PROBES = ([f"{q}({d})" for d in ("D", "M", "E", "Gm", "F", "H", "W1", "W2", "I", "X",
                                        "Q", "Ls", "Cn")
                 for q in ("i", "p")] + ["i(G)"]
                + [f"i({d}.{pin})" for d in ("D", "M", "E", "Gm", "F", "H")
                   for pin in ("from", "to")]
                + ["i(T.p)", "i(T.s)", "p(T.p)"])


@pytest.mark.parametrize("engine,kw", _ENGINES)
def test_selected_columns_of_the_other_kinds_equal_the_post_hoc_reading(engine, kw):
    """7.6's remaining kinds: Shockley diode and Level-1 MOSFET (static
    Newton laws), gyrator, VCVS / VCCS / CCCS / CCVS, magnetic-domain
    windings, a coupled and an ideal transformer, a current source, the
    Level-1 IGBT, a saturable inductor and a nonlinear capacitor."""
    full = p.simulate(_kinds(), 2e-4, engine=engine, **kw)
    sel = p.simulate(_kinds(), 2e-4, engine=engine, **kw,
                     recorders=[p.RecordOptions(what=p.Probes(_KIND_PROBES))])
    assert np.array_equal(sel.times, full.times)
    for name in _KIND_PROBES:
        assert np.array_equal(sel[name], full[name]), name
    # a lossless winding's power is round-off (5e-17 / 5e-20 on macOS arm64,
    # exactly 0 on Linux and Windows): every other probe must carry a signal
    assert all(np.abs(full[n]).max() > 1e-6 for n in _KIND_PROBES
               if n not in ("p(W1)", "p(W2)"))


def test_probes_without_names_takes_the_declared_ones():
    b = _buck()
    b.add_probe("v(out)")
    b.add_probe("i(C)")
    res = p.simulate(b, 2e-4, switch_fn=_SW, dt=1e-7,
                     recorders=[p.RecordOptions(what=p.Probes())])
    ref = p.simulate(_buck(), 2e-4, switch_fn=_SW, dt=1e-7, record_currents=["C"])
    assert list(res._probe_table) == ["v(out)", "i(C)"]
    assert np.array_equal(res["i(C)"], ref.i("C"))
    assert np.array_equal(res["v(out)"], ref["v(out)"])
    with pytest.raises(ValueError, match="declares none"):
        p.simulate(_buck(), 2e-5, switch_fn=_SW, dt=1e-7,
                   recorders=[p.RecordOptions(what=p.Probes())])


@pytest.mark.parametrize("engine,kw", [("pwl", {"dt": 2e-8}), ("trbdf2", {})])
def test_newton_device_current_against_a_1_milliohm_sense_resistor(engine, kw):
    """i() of a Lauritzen diode (a q row: its current needs the committed
    charge rate) equals the current of the 1 mOhm resistor in series with it
    within 1e-6 A at every stored sample (KCL at the node between them)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, 5.0, 100e3)
    b.add_resistor("Rs", "in", "a", 1e-3)
    b.add_lauritzen_diode("D1", "a", "k")
    b.add_resistor("RL", "k", "gnd", 10.0)
    res = p.simulate(b, 2e-5, engine=engine, **kw,
                     recorders=[p.RecordOptions(what=p.Probes(["i(D1)", "i(Rs)", "v(k)"]))])
    i_d, i_s = res["i(D1)"], res["i(Rs)"]
    assert np.max(np.abs(i_s)) > 0.1   # it conducts
    assert np.max(np.abs(i_d - i_s)) <= 1e-6


def _inverter12():
    """A three-phase inverter with an RL-C load: 12 non-ground nodes."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dc", "gnd", 400.0)
    for ph in "abc":
        b.add_switch(f"S{ph}h", "dc", ph, 1e3, 1e-9)
        b.add_switch(f"S{ph}l", ph, "gnd", 1e3, 1e-9)
        b.add_resistor("R" + ph, ph, "m" + ph, 5.0)
        b.add_inductor("L" + ph, "m" + ph, "f" + ph, 2e-3)
        b.add_capacitor("C" + ph, "f" + ph, "star", 1e-6)
    b.add_resistor("Rn", "star", "n", 1.0)
    b.add_resistor("Rg", "n", "gnd", 1e3)
    n = b.graph.num_switches

    def fn(t):
        m = p.SwitchStateMask(n)
        carrier = 2 * abs((t * 10e3) % 1 - 0.5) * 2 - 1
        for j, ph in enumerate("abc"):
            up = 0.8 * math.sin(2 * math.pi * 50 * t - 2 * math.pi * j / 3) > carrier
            m.set(2 * j, up)
            m.set(2 * j + 1, not up)
        return m
    return b, fn


def test_three_probes_store_three_reals_per_row():
    b, fn = _inverter12()
    assert b.graph.num_nodes == 12
    probes = ["i(La)", "v(fa,fb)", "p(Ra)"]
    full = p.simulate(b, 2e-4, dt=1e-7, switch_fn=fn)
    sel = p.simulate(b, 2e-4, dt=1e-7, switch_fn=fn,
                     recorders=[p.RecordOptions(what=p.Probes(probes))])
    rows = len(sel.times)
    assert rows == len(full.times) > 1000
    assert sum(c.nbytes for c in sel._probe_table.values()) == 3 * 8 * rows
    assert sel.states_bytes == 0 < full.states_bytes
    for name in probes:
        assert np.array_equal(sel[name], full[name]), name


def test_selection_on_a_built_circuit_and_a_bare_name():
    b = _buck()
    b.add_probe("i(C)")
    full = p.simulate(b.build(), 2e-4, switch_fn=_SW, dt=1e-7)
    sel = p.simulate(b.build(), 2e-4, switch_fn=_SW, dt=1e-7,
                     recorders=[p.RecordOptions(what=p.Probes())])
    assert np.array_equal(sel["i(C)"], full.i("C"))
    one = p.simulate(b.build(), 2e-4, switch_fn=_SW, dt=1e-7,
                     recorders=[p.RecordOptions(what=p.Probes("v(out)"))])
    assert list(one._probe_table) == ["v(out)"]
    assert np.array_equal(one["v(out)"], full["v(out)"])


def test_declared_probes_enter_the_value_hash_only():
    """Probes change no matrix: two circuits differing only in their declared
    probes share structure_hash and differ in value_hash (the hashes of a
    circuit without probes are compared to the base build in the gate)."""
    plain, probed = _buck(), _buck()
    probed.add_probe("v(out)")
    other = _buck()
    other.add_probe("i(C)")
    c0, c1, c2 = plain.build(), probed.build(), other.build()
    assert c0.structure_hash() == c1.structure_hash() == c2.structure_hash()
    assert len({c0.value_hash(), c1.value_hash(), c2.value_hash()}) == 3
    assert _buck().build().value_hash() == c0.value_hash()
    back = p.Circuit.from_yaml(c1.to_yaml())
    assert (back.structure_hash(), back.value_hash()) == (c1.structure_hash(), c1.value_hash())
