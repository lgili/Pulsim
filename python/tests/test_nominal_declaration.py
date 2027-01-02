"""Declaring nominal values (add-variable-nominal-and-units 2.1-2.3).

``CircuitBuilder.set_nominal`` stores a magnitude per unknown; the fixed
engine's Newton step test reads it (5.2: test_newton_nominal_scaling.py), the
other engines do not (the battery's control test pins bit-identity on them). Here: validation, spellings, the value
hash, YAML both ways, the lowered tables and the rho rule, carrying by name
through a winding / saturable core, and ``suggest_nominals``.
"""
from __future__ import annotations

import math

import pytest

import pulsim as p


def _rl():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 400.0)
    b.add_resistor("R1", "in", "a", 2.0)
    b.add_inductor("L1", "a", "out", 1e-3)
    b.add_capacitor("C", "out", "gnd", 1e-6)
    b.add_resistor("R2", "out", "gnd", 10.0)
    return b


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, -math.inf, 5e-324,
                                   1e-31, 1e31, 1e300])
def test_value_must_be_a_plausible_magnitude(value):
    """Non-finite, zero, negative, subnormal and absurd magnitudes (outside 1e-30 .. 1e30:
    typing mistakes) are refused with the typed options error."""
    b = _rl()
    with pytest.raises(p.OptionsError, match="between 1e-30 and 1e30"):
        b.set_nominal("out", value)
    with pytest.raises(p.OptionsError, match="between 1e-30 and 1e30"):
        b.set_nominal("out", 1.0, through=value)
    assert b.nominal_of("out") is None


def test_the_magnitude_bounds_themselves_are_accepted():
    b = _rl()
    b.set_nominal("out", 1e-30)
    b.set_nominal("L1", 1e30)
    assert (b.nominal_of("out"), b.nominal_of("L1")) == (1e-30, 1e30)


def test_refusals_name_what_is_wrong():
    b = _rl()
    with pytest.raises(p.NetlistError, match='"R1" has no state; set the nominal on its nodes'):
        b.set_nominal("R1", 1.0)
    with pytest.raises(p.NetlistError, match='no node or device of this circuit is named "zz"'):
        b.set_nominal("zz", 1.0)
    with pytest.raises(p.NetlistError, match="named \"L1\""):
        b.set_nominal("v(L1)", 1.0)   # v() names a node
    with pytest.raises(p.NetlistError, match="ground is the reference"):
        b.set_nominal("gnd", 1.0)
    b.set_alias("REF", node="gnd", branch=None)   # an alias of ground is ground
    with pytest.raises(p.NetlistError, match="ground is the reference"):
        b.set_nominal("REF", 1.0)
    with pytest.raises(p.NetlistError, match="ground is the reference"):
        b.nominal_of("REF")
    with pytest.raises(p.OptionsError, match="through= is a node's residual scale"):
        b.set_nominal("L1", 1.0, through=2.0)
    b.add_resistor("out2", "out", "gnd", 1.0)
    b.add_inductor("x", "out", "x", 1e-3)
    b.add_resistor("Rx", "x", "gnd", 1.0)
    with pytest.raises(p.NetlistError, match='both a node and a device; spell "v\\(x\\)" or "i\\(x\\)"'):
        b.set_nominal("x", 1.0)
    b.set_nominal("v(x)", 3.0)
    b.set_nominal("i(x)", 4.0)
    assert (b.nominal_of("v(x)"), b.nominal_of("i(x)")) == (3.0, 4.0)


def test_spellings_replace_and_read_back():
    b = _rl()
    assert b.nominal_of("out") is None and b.nominal_of("L1") is None
    b.set_nominal("v(out)", 100.0)
    b.set_nominal("out", 400.0)            # same node: replaces
    b.set_nominal("i(L1)", 20.0)
    b.set_nominal("V", 30.0)               # a source current is a state
    assert b.nominal_of("out") == b.nominal_of("v(out)") == 400.0
    assert b.nominal_of("L1") == b.nominal_of("i(L1)") == 20.0
    c = b.build()
    assert (c.nominal_of("out"), c.nominal_of("i(L1)"), c.nominal_of("in")) == (400.0, 20.0, None)
    with pytest.raises(p.NetlistError):
        c.nominal_of("nope")


def test_value_hash_folds_nominals_only_when_declared():
    h0, s0 = _rl().build().value_hash(), _rl().build().structure_hash()
    b = _rl()
    b.set_nominal("out", 400.0)
    b.set_nominal("L1", 20.0)
    c = b.build()
    assert c.value_hash() != h0 and c.structure_hash() == s0
    b2 = _rl()   # declaration order does not matter
    b2.set_nominal("L1", 20.0)
    b2.set_nominal("out", 400.0)
    assert b2.build().value_hash() == c.value_hash()
    b2.set_nominal("out", 401.0)
    assert b2.build().value_hash() != c.value_hash()


def test_yaml_round_trip_keeps_nominals():
    b = _rl()
    b.set_nominal("out", 400.0, through=5.0)
    b.set_nominal("i(L1)", 20.0)
    c = b.build()
    text = c.to_yaml()
    assert "nominals:" in text
    c2 = p.Circuit.from_yaml(text)
    assert c2.value_hash() == c.value_hash()
    assert c2.nominal_tables() == c.nominal_tables()
    assert "nominals:" not in _rl().build().to_yaml()
    with pytest.raises(ValueError, match="nominals"):
        p.Circuit.from_yaml(text.replace("value: 20", "value: -20"))


def test_netlist_yaml_takes_a_nominals_map():
    text = (
        "circuit:\n  devices:\n"
        "    - {type: voltage_source, name: V1, from: a, to: gnd, V: 10.0}\n"
        "    - {type: resistor, name: R1, from: a, to: b, R: 1.0}\n"
        "    - {type: inductor, name: L1, from: b, to: gnd, L: 1e-3}\n"
        "  nominals: {a: 10, \"i(L1)\": 2}\n")
    b = p.load_yaml_string(text)
    b = getattr(b, "builder", b)
    assert (b.nominal_of("a"), b.nominal_of("L1")) == (10.0, 2.0)
    with pytest.raises(p.NetlistError, match="no state"):
        p.load_yaml_string(text.replace('"i(L1)": 2', "R1: 2"))


def test_tables_empty_undeclared_and_the_rho_rule():
    b = _rl()
    assert b.build().nominal_tables() == ([], [])
    names = b.state_var_names()   # V(in) V(a) V(out) Is(V) I(L1)
    b.set_nominal("out", 400.0)
    b.set_nominal("a", 50.0, through=7.0)
    b.set_nominal("L1", 20.0)
    nu, rho = b.build().nominal_tables()
    assert len(nu) == len(rho) == len(names)
    col = {n: i for i, n in enumerate(names)}
    assert nu[col["V(out)"]] == 400.0 and nu[col["V(a)"]] == 50.0 and nu[col["I(L1)"]] == 20.0
    assert nu[col["Is(V)"]] == 1.0
    assert nu[col["V(in)"]] == 400.0      # derived: the largest declared in its network
    assert b.nominal_of("in") is None     # ... and not a declaration
    assert rho[col["V(a)"]] == 7.0        # through= overrides
    assert rho[col["V(out)"]] == 20.0     # the declared current incident on it
    assert rho[col["V(in)"]] == 20.0      # derived: the network's declared current
    assert rho[col["I(L1)"]] == 400.0     # a branch row: the larger pin nu_v
    assert rho[col["Is(V)"]] == 400.0     # ... the derived one included
    one = _rl()
    one.set_nominal("out", 400.0)         # no current declared anywhere: nu_v x 1 S
    assert one.build().nominal_tables()[1][col["V(in)"]] == 400.0


def test_device_nominals_follow_the_name_through_coupling_winding_and_core():
    """Declarations are kept by name and lowered at build(), so the state
    layout the coupled pair and the saturable core end up with decides the
    column. A magnetic winding carries no state of its own (its current
    follows from the magnetic network): refused by name, its nodes take one."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "e", "gnd", 0.0, 10.0, 1e3)
    b.add_resistor("Rs", "e", "p", 1.0)
    b.add_winding("W", "p", "gnd", "m1", "gnd", 20)
    b.add_permeance("Pc", "m1", "gnd", 2.6e-6)
    b.add_saturable_inductor("Ls", "e", "q", 1e-3, 2.0)
    b.add_resistor("Rq", "q", "gnd", 1.0)
    b.set_nominal("Ls", 5.0)        # declared before the coupled pair exists
    b.add_inductor("La", "e", "r", 1e-3)
    b.add_inductor("Lb", "s", "gnd", 1e-3)
    b.add_resistor("Rr", "r", "gnd", 1.0)
    b.add_resistor("Rs2", "s", "gnd", 1.0)
    b.add_inductor_coupling("La", "Lb", 0.9)
    b.set_nominal("Lb", 7.0)
    b.set_nominal("m1", 60.0)
    with pytest.raises(p.NetlistError, match='"W" has no state'):
        b.set_nominal("W", 3.0)
    names = b.state_var_names()
    nu, _ = b.build().nominal_tables()
    got = {n: v for n, v in zip(names, nu) if v != 1.0}
    assert got == {"I(Ls)": 5.0, "I(Lb)": 7.0, "V(m1)": 60.0}, (got, names)


def test_suggest_nominals_proposes_and_applies_nothing():
    b = _rl()
    s = p.suggest_nominals(b)
    assert s["v(out)"][0] == s["v(in)"][0] == 400.0
    # summed resistance (the series bound): 400 / (2 + 10), the steady current
    assert s["i(L1)"][0] == pytest.approx(400.0 / 12.0) and "12 Ohm" in s["i(L1)"][1]
    assert s["i(V)"][0] == pytest.approx(400.0 / 12.0)
    assert b.nominal_of("out") is None   # nothing applied
    for k, (v, _) in s.items():
        b.set_nominal(k, v)
    assert b.nominal_of("L1") == pytest.approx(400.0 / 12.0)
    # an initial condition above every source wins; a node no source reaches has none
    b2 = p.CircuitBuilder()
    b2.add_capacitor("C", "c", "gnd", 1e-6, 50.0)
    b2.add_resistor("R", "c", "gnd", 1.0)
    assert p.suggest_nominals(b2) == {"v(c)": (50.0, "initial condition 50 V on a capacitor at c")}
    assert p.suggest_nominals(p.CircuitBuilder()) == {}


def test_suggest_nominals_keeps_domains_and_reads_every_current_source():
    """A VCCS's control pair does not join its output's network (a 400 V
    node never suggests 400 degC), and a sine current source counts."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "x", "gnd", 400.0)
    b.add_resistor("Rx", "x", "gnd", 1.0)
    b.add_vccs("P", "x", "gnd", "gnd", "tj", 0.01)
    b.add_voltage_source("Ta", "ta", "gnd", 25.0)
    b.add_resistor("Rth", "tj", "ta", 1.0)
    b.add_capacitor("Cth", "tj", "ta", 1e-3)
    for n in ("tj", "ta"):
        b.node(n, "thermal")
    s = p.suggest_nominals(b)
    assert s["v(x)"][0] == 400.0 and s["v(tj)"] == (25.0, "largest source 25 degC in its network")
    b2 = p.CircuitBuilder()
    b2.add_sine_current_source("Is", "a", "gnd", 0.0, 3.0, 50.0, 0.0)
    b2.add_resistor("R", "a", "b", 2.0)
    b2.add_inductor("L", "b", "gnd", 1e-3)
    s2 = p.suggest_nominals(b2)
    assert s2["i(L)"] == (3.0, "largest current source 3 in its network")
    # a node fed only by a current source: I x the summed resistance
    assert sorted(s2) == ["i(L)", "v(a)", "v(b)"]
    for n in ("a", "b"):
        assert s2[f"v({n})"][0] == pytest.approx(6.0, rel=1e-6)
        assert "current source 3 times the summed resistance 2" in s2[f"v({n})"][1]


def test_suggest_nominals_gives_no_current_where_no_static_estimate_exists():
    """Review of 6844e6f66: a rectifier's source currents were suggested at
    V / R_load (0.12 A against a 4.8 kA charging peak) and an ESR-limited
    one at V / ESR (185x to 4000x high). A capacitor charged through a
    diode has no static estimate: no suggestion; an ESR is summed with the
    load, not taken alone; resistances spanning > 100x give no estimate."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Va", "a", "gnd", 0.0, 24.0, 50.0, 0.0)
    b.add_inductor("La", "a", "x", 1e-5)
    b.add_diode("D", "x", "dc", 1e3, 1e-9, form="conductance")
    b.add_capacitor("C", "dc", "gnd", 1e-3)
    b.add_resistor("Rl", "dc", "gnd", 200.0)
    s = p.suggest_nominals(b)
    assert "i(La)" not in s and "i(Va)" not in s, s
    assert s["v(dc)"][0] == 24.0   # voltages still suggested
    e = p.CircuitBuilder()
    e.add_voltage_source("V", "in", "gnd", 35.0)
    e.add_inductor("L", "in", "o", 1e-4)
    e.add_resistor("Resr", "o", "m", 0.02)
    e.add_capacitor("C", "m", "gnd", 1e-4)
    e.add_resistor("R", "o", "gnd", 5.0)
    # 0.02 Ohm ESR beside a 5 Ohm load: the span says series or parallel is
    # unknown statically, so no resistance estimate (V / ESR was 1750 A)
    assert "i(L)" not in p.suggest_nominals(e)
    k = p.CircuitBuilder()   # a 1 Ohm load beside a 10k + 10k bleeder (peak 12 A)
    k.add_voltage_source("V", "in", "gnd", 12.0)
    k.add_inductor("L", "in", "o", 1e-4)
    k.add_resistor("R", "o", "gnd", 1.0)
    k.add_resistor("B1", "o", "m", 1e4)
    k.add_resistor("B2", "m", "gnd", 1e4)
    assert "i(L)" not in p.suggest_nominals(k)


def test_nominal_of_names_itself_in_its_refusal():
    """Review of 6844e6f66: nominal_of("zz") raised naming set_nominal."""
    b = _rl()
    for f in (b.nominal_of, b.build().nominal_of):
        with pytest.raises(p.NetlistError, match=r'nominal_of\("zz"\): no node or device'):
            f("zz")
    with pytest.raises(p.NetlistError, match=r'set_nominal\("zz"\)'):
        b.set_nominal("zz", 1.0)
