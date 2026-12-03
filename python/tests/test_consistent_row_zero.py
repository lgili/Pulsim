"""Row 0 of a `pwl` / `trbdf2` run is the start solved, not the start vector as given.

The capacitor voltages and inductor currents are held at their start values; the
other unknowns (node voltages no capacitor holds, source currents) are solved at
t_start under the recorded mode, as the exact engine's row 0. The integration
still starts from the given vector, so every later row is unchanged.

Bounds: row 0 is a linear solve on both sides (dense here, the exact engine's
recovery map there), equal to round-off; rel 1e-6 of the circuit's scale is the
repo's floor for a float pin. A miss reads the whole value (the old row 0: 0 V
where -5 / 12 / 10 V is right).
"""
import warnings

import numpy as np
import pulsim as p
import pytest

ENGINES = ("pwl", "trbdf2")


def _rl():   # i0 = 5 A through R = 1 ohm: v(a) = -5 V at t_start
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    b.add_inductor("L", "a", "gnd", 1e-3, i0=5.0)
    return b, {}


def _rc():   # already consistent: the capacitor holds the only node
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1000.0)
    b.add_capacitor("C", "a", "gnd", 1e-6, c0=5.0)
    return b, {}


def _divider():   # zero start: 12 V source, a divider loaded by a discharged capacitor (mid = 1 V)
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 12.0)
    b.add_resistor("R1", "vin", "mid", 1000.0)
    b.add_resistor("R2", "mid", "gnd", 1000.0)
    b.add_resistor("R3", "mid", "out", 100.0)
    b.add_capacitor("C", "out", "gnd", 1e-6)
    return b, {}


def _on_switch():   # a buck whose switch conducts at t_start: v(sw) = 10 V
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 1e-4)
    b.add_capacitor("C", "out", "gnd", 1e-5)
    b.add_resistor("R", "out", "gnd", 5.0)
    fn = p.make_pwm_switch_fn(1e4, 0.5, b.switch_index_of("S"), b.graph.num_switches)
    return b, {"switch_fn": fn}


def _sine_current():   # a waveform current source at its peak, 2 A: |v(a)| = 2 A·(3 || 1) = 1.5 V
    b = p.CircuitBuilder()
    b.add_sine_current_source("I", "gnd", "a", 0.0, 2.0, 1e3, np.pi / 2)
    b.add_resistor("R", "a", "gnd", 3.0)
    b.add_resistor("R2", "a", "c", 1.0)
    b.add_capacitor("C", "c", "gnd", 1e-6)
    return b, {}


CIRCUITS = {"rl": _rl, "rc": _rc, "divider": _divider, "on_switch": _on_switch,
            "sine_current": _sine_current}
EXPECT = {"rl": {"a": -5.0}, "rc": {"a": 5.0}, "divider": {"vin": 12.0, "mid": 1.0},
          "on_switch": {"vin": 10.0, "sw": 10.0}, "sine_current": {"a": -1.5}}


def _run(make, engine, **kw):
    b, extra = make()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return b, p.simulate(b, t_end=5e-6, dt=1e-7, engine=engine, **extra, **kw)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", sorted(CIRCUITS))
def test_row_zero_is_the_exact_engines(name, engine):
    _, ref = _run(CIRCUITS[name], "dsed")
    _, r = _run(CIRCUITS[name], engine)
    x0, xr = np.asarray(r.states)[0], np.asarray(ref.states)[0]
    scale = max(1.0, np.abs(xr).max())
    assert np.abs(x0 - xr).max() <= 1e-6 * scale, (x0, xr)
    for node, v in EXPECT[name].items():
        assert abs(float(r.v(node)[0]) - v) <= 1e-6 * scale


@pytest.mark.parametrize("engine", ENGINES)
def test_held_entries_and_a_consistent_start_keep_their_bits(engine):
    # the inductor current is held exactly; the RC start was already
    # consistent, so its row 0 is the given vector to the bit
    b, r = _run(_rl, engine)
    assert np.asarray(r.states)[0][1] == 5.0
    b, r = _run(_rc, engine)
    assert np.array_equal(np.asarray(r.states)[0], np.asarray(b.initial_state()))


def test_the_integration_still_starts_from_the_given_vector():
    # pwl's first trapezoid step reads the stale v_L(0) = 0 of the given
    # vector (the known first-order start): i1 = i0 / (1 + h·R/(2L)). Starting
    # from the solved row (v_L = -5 V) would give i0·(1 - a)/(1 + a), 2.5e-3 A off.
    _, r = _run(_rl, "pwl")
    a = 1e-7 * 1.0 / (2 * 1e-3)
    assert abs(float(r.i("L")[1]) - 5.0 / (1 + a)) <= 1e-6 * 5.0


@pytest.mark.parametrize("engine", ENGINES)
def test_explicit_initial_state_is_solved_too(engine):
    b, _ = _rl()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=5e-6, dt=1e-7, engine=engine,
                       initial_state=np.array([0.0, 5.0]))
    x0 = np.asarray(r.states)[0]
    assert x0[1] == 5.0 and abs(x0[0] + 5.0) <= 1e-6 * 5.0


@pytest.mark.parametrize("engine", ENGINES)
def test_inconsistent_declarations_keep_the_given_row(engine):
    # 3 V + 3 V across a 10 V source: no solve holds both capacitors
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_capacitor("C1", "vin", "a", 1e-6, c0=3.0)
    b.add_capacitor("C2", "a", "gnd", 1e-6, c0=3.0)
    b.add_resistor("R", "a", "gnd", 1e3)
    given = np.asarray(b.initial_state())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-6, dt=1e-8, engine=engine)
    assert np.array_equal(np.asarray(r.states)[0], given)


@pytest.mark.parametrize("engine", ENGINES)
def test_resume_row_zero_is_the_snapshot(engine):
    b, _ = _divider()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = p.simulate(b, t_end=2e-6, dt=1e-7, engine=engine)
        b2, _ = _divider()
        second = p.simulate(b2, t_start=2e-6, t_end=4e-6, dt=1e-7, engine=engine,
                            resume_from=first.final_snapshot)
    assert np.array_equal(np.asarray(second.states)[0], first.final_snapshot.x)


def test_dc_operating_point_start_is_untouched():
    b, _ = _divider()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-6, dt=1e-7, engine="pwl", start_from_dc_op=True)
    assert abs(float(r.v("out")[0]) - 6.0) <= 1e-6 * 12.0   # the DC point, not the zero start


def test_a_loss_port_reads_the_solved_start():
    # The start vector places the 400 V source node but leaves sw at 0 V with Q1
    # ON: read there, Q1 would carry 400 V·1e3 S = 4e5 A, and the first step's
    # conduction energy would be h/2·1.6e8 W = 80 J. The loss tracker starts
    # from row 0 (sw = 400 V, v_Q1 = 0): Q1 conducts i_L = 10 A, i²/g_on = 0.1 W,
    # at most 0.1 W·50 µs = 5e-6 J over the run; the bound is 20x that.
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 400.0)
    b.add_switch("Q1", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, 0.0, 0.7)
    b.add_inductor("L", "sw", "vout", 1e-3, 10.0)
    b.add_capacitor("Cout", "vout", "gnd", 100e-6, 200.0)
    b.add_resistor("RL", "vout", "gnd", 20.0)
    b.set_device_losses("Q1", Tj=40.0)
    assert np.asarray(b.initial_state())[0] == 400.0   # the source node is placed
    fn = p.make_pwm_switch_fn(20e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=5e-5, dt=1e-6, engine="pwl", switch_fn=fn)
    assert r.device_energy("Q1")["E_cond_electrical"] <= 1e-4


def test_an_undeclared_capacitor_off_a_placed_source_node_keeps_zero_volts():
    # A declared IC places the DC source nodes in initial_state(); a thermal
    # C_th (undeclared) from the 25 V ambient to T_j keeps 0 V, so T_j starts at
    # 25 °C (it started at 0 °C, C_th at -25 V, and T_j stayed near 0 °C).
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", 1e-6, 10.0)
    b.add_voltage_source("Vamb", "amb", "gnd", 25.0)
    b.add_resistor("Rth", "tj", "amb", 2.0)
    b.add_capacitor("Cth", "tj", "amb", 1e-3)
    b.add_resistor("R", "x", "gnd", 1e3)
    x0 = np.asarray(b.initial_state())
    names = [b.graph.node_name(i) for i in range(b.graph.num_nodes)]
    assert x0[names.index("tj")] == 25.0 and x0[names.index("amb")] == 25.0


def test_an_undeclared_capacitor_to_ground_keeps_its_zero_start():
    # split link, both halves undeclared, an inductor i0 makes the start
    # nonzero: mid stays 0 V (C_bot discharged, C_top across the 400 V), as
    # the zero start; the source does not spread over C_top into mid.
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vp", "gnd", 400.0)
    b.add_capacitor("Ctop", "vp", "mid", 1e-6)
    b.add_capacitor("Cbot", "mid", "gnd", 1e-6)
    b.add_resistor("R", "mid", "gnd", 1e3)
    b.add_inductor("L", "vp", "o", 1e-3, i0=1.0)
    b.add_resistor("Ro", "o", "gnd", 10.0)
    x0 = np.asarray(b.initial_state())
    names = [b.graph.node_name(i) for i in range(b.graph.num_nodes)]
    assert x0[names.index("vp")] == 400.0 and x0[names.index("mid")] == 0.0
