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
    # Legacy subject (restart rule off, the 2.x default): pwl's first trapezoid
    # step reads the stale v_L(0) = 0 of the given vector (the known
    # first-order start): i1 = i0 / (1 + h·R/(2L)). Starting from the solved
    # row (v_L = -5 V) would give i0·(1 - a)/(1 + a), 2.5e-4 A off.
    _, r = _run(_rl, "pwl", discontinuity_restart=False)
    a = 1e-7 * 1.0 / (2 * 1e-3)
    assert abs(float(r.i("L")[1]) - 5.0 / (1 + a)) <= 1e-6 * 5.0
    # The release default restarts at the start: the first step is an SDIRK(2,2)
    # step from the given i0 (it reads no v_L history), i1 = i0·s with
    # s = (1 + c(1/(1 + g) - 1))/(1 + g), g = γhR/L, c = (1 - γ)/γ (measured
    # equal to the bit); the restart-less value above is 2.5e-4 A from it.
    _, r = _run(_rl, "pwl")
    gamma = 1.0 - 1.0 / np.sqrt(2.0)
    g, c = gamma * 1e-7 * 1.0 / 1e-3, (1.0 - gamma) / gamma
    s = (1.0 + c * (1.0 / (1.0 + g) - 1.0)) / (1.0 + g)
    assert abs(float(r.i("L")[1]) - 5.0 * s) <= 1e-6 * 5.0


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
def test_declarations_a_source_contradicts_take_its_charge(engine):
    # 3 V + 3 V across a 10 V source: no solve holds both capacitors. Row 0 used
    # to keep the given vector (a = 3 V) while row 1 read the first step's charge
    # sharing (5 V); it now reads that charge, as the exact engine: a = 3 + 4/2 = 5 V.
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_capacitor("C1", "vin", "a", 1e-6, c0=3.0)
    b.add_capacitor("C2", "a", "gnd", 1e-6, c0=3.0)
    b.add_resistor("R", "a", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-6, dt=1e-8, engine=engine)
        ref = p.simulate(b, t_end=1e-6, dt=1e-8, engine="dsed")
    assert abs(float(r.v("a")[0]) - 5.0) <= 1e-6 * 10.0
    assert abs(float(r.v("a")[0]) - float(ref.v("a")[0])) <= 1e-6 * 10.0
    assert abs(float(r.v("vin")[0]) - 10.0) <= 1e-6 * 10.0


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


def test_an_undeclared_split_link_shares_the_source_by_charge():
    # split link, both halves undeclared, an inductor i0 makes the start
    # nonzero: both capacitors read 0 V before the source's charge is shared, so
    # mid = 400·C_top/(C_top + C_bot) = 200 V, as the exact engine and as the
    # zero start's first step (this placement used to keep mid at 0 V).
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vp", "gnd", 400.0)
    b.add_capacitor("Ctop", "vp", "mid", 1e-6)
    b.add_capacitor("Cbot", "mid", "gnd", 1e-6)
    b.add_resistor("R", "mid", "gnd", 1e3)
    b.add_inductor("L", "vp", "o", 1e-3, i0=1.0)
    b.add_resistor("Ro", "o", "gnd", 10.0)
    x0 = np.asarray(b.initial_state())
    names = [b.graph.node_name(i) for i in range(b.graph.num_nodes)]
    assert x0[names.index("vp")] == 400.0 and abs(x0[names.index("mid")] - 200.0) <= 1e-6 * 400.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = p.simulate(b, t_end=1e-6, dt=1e-8, engine="dsed")
    assert abs(float(ref.v("mid")[0]) - 200.0) <= 1e-6 * 400.0


# --- A source onto capacitors whose declared voltages do not add up to it -----
# 400 V at t_start onto C_top (undeclared) in series with C_bot (c0 = 100 V),
# a 1 MOhm leak on the midpoint a. The exact engine reads C_top at 0 V (an
# undeclared capacitor's minimum-norm value) and then shares the source's
# 400 V by charge: a = 100 + 300/2 = 250 V. It refuses a waveform source in a
# capacitor loop, so its reading is taken with the DC source of the same value.
# Before: a DC source placed C_top at 300 V (a = 100 V at every row); a sine /
# PWM / pulse source left row 0 at the given vector (a = 100 V, vin = 100 V) and the
# first step shared the charge (250 V from row 1). Bound rel 1e-6 of 400 V;
# a miss is 150 V. Over the 1 ns run the leak moves a by 1e-3 V.

def _bus_divider(src, cb=100.0, ct=None):
    b = p.CircuitBuilder()
    if src == "dc":
        b.add_voltage_source("V1", "vin", "gnd", 400.0)
    elif src == "sine":     # 400 V at t = 0 (and at its peak, 5 ms)
        b.add_sine_voltage_source("V1", "vin", "gnd", 0.0, 400.0, 50.0, np.pi / 2)
    elif src == "sine0":    # 0 V at t = 0, 400 V at t = 5 ms
        b.add_sine_voltage_source("V1", "vin", "gnd", 0.0, 400.0, 50.0, 0.0)
    elif src == "pwm":      # PWM high (400 V) at t = 0
        b.add_pwm_voltage_source("V1", "vin", "gnd", 400.0, 0.0, 1e3, 0.5)
    else:                   # a pulse at 400 V from t = 0
        b.add_pulse_voltage_source("V1", "vin", "gnd", 0.0, 400.0, 0.0, 1.0)
    b.add_capacitor("Ct", "vin", "a", 200e-12, c0=ct)
    b.add_capacitor("Cb", "a", "gnd", 200e-12, c0=cb)
    b.add_resistor("R", "a", "gnd", 1e6)
    return b


def _bus_run(b, engine, t_start=0.0, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_start=t_start, t_end=t_start + 1e-9, dt=1e-13, engine=engine, **kw)


@pytest.mark.parametrize("engine", ("pwl", "trbdf2", "dsed"))
@pytest.mark.parametrize("src", ("dc", "sine", "pwm", "pulse"))
def test_a_bus_source_onto_declared_capacitors_shares_its_charge(src, engine):
    r = _bus_run(_bus_divider("dc" if engine == "dsed" else src), engine)
    a, vin = np.asarray(r.v("a")), np.asarray(r.v("vin"))
    assert abs(vin[0] - 400.0) <= 1e-6 * 400.0
    assert abs(a[0] - 250.0) <= 1e-6 * 400.0 and abs(a[1] - 250.0) <= 1e-6 * 400.0


@pytest.mark.parametrize("engine", ("pwl", "trbdf2", "dsed"))
def test_an_undeclared_capacitor_the_declared_ones_determine_keeps_their_voltage(engine):
    # 1 uF undeclared across C_bulk (100 uF at 12 V), no source: the declared
    # value decides both (the exact engine's reading), nothing to share. A
    # placement that read every undeclared capacitor at 0 V would start at
    # 12·100/101 = 11.88 V (review probe of this change).
    b = p.CircuitBuilder()
    b.add_capacitor("Cbulk", "o", "gnd", 100e-6, c0=12.0)
    b.add_capacitor("Cpar", "o", "gnd", 1e-6)
    b.add_resistor("R", "o", "gnd", 10.0)
    assert list(b.initial_state()) == [12.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-6, dt=1e-8, engine=engine)
    assert abs(float(r.v("o")[0]) - 12.0) <= 1e-6 * 12.0   # a miss is 0.12 V


@pytest.mark.parametrize("engine", ENGINES)
def test_a_waveform_bus_source_at_a_later_t_start(engine):
    # the sine reads 0 V at t = 0 and 400 V at t_start = 5 ms: the start is
    # shared at the source's t_start value, as the exact engine with 400 V DC
    r = _bus_run(_bus_divider("sine0"), engine, t_start=5e-3)
    assert float(r.times[0]) == 5e-3
    assert abs(float(r.v("vin")[0]) - 400.0) <= 1e-6 * 400.0
    assert abs(float(r.v("a")[0]) - 250.0) <= 1e-6 * 400.0


@pytest.mark.parametrize("engine", ("pwl", "trbdf2", "dsed"))
def test_an_all_zero_declaration_is_the_zero_start(engine):
    # C_top declared at 0 V is the same reading as undeclared (the exact
    # engine's minimum-norm value is 0 V): the zero start, the source shared by
    # charge, a = 200 V on every engine from row 0 (pwl / trbdf2 row 0 read 0 V)
    r = _bus_run(_bus_divider("dc", cb=None, ct=0.0), engine)
    assert abs(float(r.v("a")[0]) - 200.0) <= 1e-6 * 400.0
    assert abs(float(r.v("a")[1]) - 200.0) <= 1e-6 * 400.0


@pytest.mark.parametrize("engine", ENGINES)
def test_a_current_circulating_through_a_split_link(engine):
    # 48 V across C_up and C_dn (24 V each, consistent), a 10 A source drawing
    # from the midpoint: d/dt of the loop's KVL gives i_up = -i_dn, so the source
    # supplies half the load, 5 A (row 0 used to keep the given 0 A; the
    # T-type benchmark read 0 against -600 A)
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vcc", "gnd", 48.0)
    b.add_capacitor("Cup", "vcc", "mid", 470e-6, c0=24.0)
    b.add_capacitor("Cdn", "mid", "gnd", 470e-6, c0=24.0)
    b.add_current_source("I", "gnd", "mid", 10.0)
    b.add_resistor("R", "mid", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-6, dt=1e-8, engine=engine)
        ref = p.simulate(b, t_end=1e-6, dt=1e-8, engine="dsed")
    x0, xr = np.asarray(r.states)[0], np.asarray(ref.states)[0]
    assert np.abs(x0 - xr).max() <= 1e-6 * 48.0, (x0, xr)
    assert 4.0 <= abs(float(x0[-1])) <= 6.0   # ~5 A (the 1 kOhm takes 24 mA)


def test_a_loss_port_behind_a_waveform_bus_source_reads_no_start_heat():
    # As test_a_loss_port_reads_the_solved_start with a 400 V sine bus (at its
    # peak at t_start) and an undeclared input capacitor across it: the start
    # vector leaves vin and C_in at 0 V; row 0 shares the source's 400 V into
    # C_in, so Q1 (ON) reads v = 0 there and conducts only i_L = 10 A. (The
    # tracker also reads no start heat from the base's row 0, the given vector
    # with vin = sw = 0 V: the energy bound guards, the row-0 reads fail there.)
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vin", "vin", "gnd", 0.0, 400.0, 50.0, np.pi / 2)
    b.add_capacitor("Cin", "vin", "gnd", 10e-6)
    b.add_switch("Q1", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, 0.0, 0.7)
    b.add_inductor("L", "sw", "vout", 1e-3, 10.0)
    b.add_capacitor("Cout", "vout", "gnd", 100e-6, 200.0)
    b.add_resistor("RL", "vout", "gnd", 20.0)
    b.set_device_losses("Q1", Tj=40.0)
    fn = p.make_pwm_switch_fn(20e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)
    for engine in ENGINES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end=5e-5, dt=1e-6, engine=engine, switch_fn=fn)
        assert abs(float(r.v("vin")[0]) - 400.0) <= 1e-6 * 400.0
        assert abs(float(r.v("sw")[0]) - (400.0 - 10.0 / 1e3)) <= 1e-6 * 400.0   # Q1 drops i_L/g_on
        assert r.device_energy("Q1")["E_cond_electrical"] <= 1e-4


# --- The start's charge share with another device in the circuit ------------
# The bus divider above (400 V onto C_top undeclared + C_bot at 100 V) with a
# device that carries no charge from that loop: a VCVS / CCCS / CCVS / ideal
# transformer, a branch-form switch, or a static Newton law (Shockley diode,
# level-1 MOSFET) on its own nodes. Before, any of them anywhere left the start
# vector without the share: a = 100 V on every row (exact engine: 250 V). The
# exact engine refuses the Newton devices; its reading is the same circuit's
# without them (they carry no charge in zero time). Bound rel 1e-6 of 400 V.

def _elsewhere(kind):
    b = _bus_divider("dc")
    if kind == "vcvs":
        b.add_vcvs("E1", "a", "gnd", "e", "gnd", 0.5)
        b.add_resistor("Re", "e", "gnd", 1e3)
    elif kind == "transformer":
        b.add_voltage_source("V2", "p1", "gnd", 10.0)
        b.add_resistor("Rp", "p1", "p2", 1.0)
        b.add_ideal_transformer("T1", "p2", "gnd", "s1", "gnd", 2.0)
        b.add_resistor("Rs", "s1", "gnd", 10.0)
    elif kind == "cccs":
        b.add_voltage_source("V2", "p1", "gnd", 10.0)
        b.add_resistor("Rp", "p1", "gnd", 5.0)
        b.add_cccs("F1", "V2", "f", "gnd", 2.0)
        b.add_resistor("Rf", "f", "gnd", 10.0)
    elif kind == "ccvs":
        b.add_inductor("L2", "q", "gnd", 1e-3, i0=2.0)
        b.add_resistor("Rq", "q", "gnd", 1.0)
        b.add_ccvs("H1", "L2", "h", "gnd", 3.0)
        b.add_resistor("Rh", "h", "gnd", 10.0)
    elif kind == "branch_switch":
        b.add_switch("S1", "vin", "sw", form="branch", R_on=0.0)
        b.add_resistor("Rsw", "sw", "gnd", 1e3)
    elif kind == "shockley":
        b.add_shockley_diode("D1", "vin", "dk")
        b.add_resistor("Rd", "dk", "gnd", 1e3)
    else:   # a level-1 MOSFET
        b.add_voltage_source("Vg", "g", "gnd", 10.0)
        b.add_mosfet_level1("M1", "vin", "ms", "g", 1e-3, 2.0)
        b.add_resistor("Rm", "ms", "gnd", 1e3)
    return b


@pytest.mark.parametrize("engine", ("pwl", "trbdf2", "dsed"))
@pytest.mark.parametrize("kind", ("vcvs", "transformer", "cccs", "ccvs", "branch_switch",
                                  "shockley", "mosfet"))
def test_a_device_off_the_capacitor_loop_keeps_the_charge_share(kind, engine):
    if engine == "dsed" and kind in ("shockley", "mosfet"):
        pytest.skip("the exact engine refuses a Newton device (its reading: the case above)")
    if engine == "trbdf2" and kind == "branch_switch":
        pytest.skip("trbdf2 needs a schedule for the switch")
    b = _elsewhere(kind)
    assert abs(float(np.asarray(b.initial_state())[b.node_id_of("a")]) - 250.0) <= 1e-6 * 400.0
    # the switch's state is not the subject: run it closed, as pwl / exact did
    # with an undriven switch before the release's undriven='refuse'
    kw = {"undriven": "closed"} if kind == "branch_switch" else {}
    a = np.asarray(_bus_run(b, engine, **kw).v("a"))
    assert abs(a[0] - 250.0) <= 1e-6 * 400.0 and abs(a[1] - 250.0) <= 1e-6 * 400.0


@pytest.mark.parametrize("engine", ENGINES)
def test_a_vcvs_charging_a_capacitor_shares_the_charge_its_output_carries(engine):
    # E1 (gain 0.5 from a) drives C_e (100 pF, undeclared): the VCVS draws no
    # current from a, so the charge it puts on C_e comes from its own output.
    # The first step from a sine source at its 400 V peak (left out of the
    # start vector) shares it so: a = 250 V, e = 125 V at row 1; row 0 now reads
    # the same with the DC source. (The exact engine reads 235.29 V / 117.65 V:
    # its start is the least C-weighted change over every capacitor, which
    # couples C_e to a through the gain.) A miss is 150 V (a = 100 V).
    def circuit(src):
        b = _bus_divider(src)
        b.add_vcvs("E1", "a", "gnd", "e", "gnd", 0.5)
        b.add_capacitor("Ce", "e", "gnd", 100e-12)
        return b
    ref = _bus_run(circuit("sine"), engine)
    r = _bus_run(circuit("dc"), engine)
    for res, k in ((ref, 1), (r, 0), (r, 1)):
        assert abs(float(res.v("a")[k]) - 250.0) <= 1e-6 * 400.0
        assert abs(float(res.v("e")[k]) - 125.0) <= 1e-6 * 400.0


@pytest.mark.parametrize("engine", ENGINES)
def test_a_nonlinear_capacitance_the_share_would_charge_keeps_the_old_start(engine):
    # a nonlinear capacitor on a: the share would move its voltage, a charge
    # this projection does not model, so the start stays as before (100 V)
    b = _bus_divider("dc")
    b.add_nonlinear_capacitor("CN", "a", "gnd", 1e-9, 10.0)
    a = np.asarray(_bus_run(b, engine).v("a"))
    assert abs(a[0] - 100.0) <= 1e-6 * 400.0 and abs(a[1] - 100.0) <= 1e-6 * 400.0


# --- A diode the start records OFF but the solved row forward-biases ---------
# 10 V through D (g_on 100 S, V_th 0.7 V) into 10 ohm, zero start: the start
# records D OFF (decided on the given vector, v = 0), the row solved under it
# puts 10 V across D. Row 0 re-decides D ON and is solved under that mode, as
# the exact engine's row 0; the recorded bit of row 0 follows (the run's first
# step still decides from the given vector). Before: row 0 kept the given
# vector (o = 0 V). A miss is the whole 9.2 V.

def _rectifier():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_diode("D", "a", "o", g_on=100.0, g_off=1e-9, V_th=0.7)
    b.add_resistor("R", "o", "gnd", 10.0)
    return b


@pytest.mark.parametrize("engine", ENGINES)
def test_row_zero_redecides_a_diode_its_solved_row_forward_biases(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = p.simulate(_rectifier(), t_end=3e-6, dt=1e-6, engine="dsed")
        r = p.simulate(_rectifier(), t_end=3e-6, dt=1e-6, engine=engine)
    o_ref = float(ref.v("o")[0])
    assert o_ref > 9.0
    assert abs(float(r.v("o")[0]) - o_ref) <= 1e-6 * 10.0
    assert bool(np.asarray(r.switch_states)[0][0]) and bool(np.asarray(ref.switch_states)[0][0])


# --- Static Newton laws: row 0 by a Newton solve, the states held ------------
# The oracle is the integration's own consistent point: row 1 of a 1e-12 s
# step from the same start (the states move by O(dt): 1e-9 of the scale
# here). Before: row 0 kept the given vector (a miss of the whole scale).

def _newton_circuit(kind):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 12.0)
    if kind == "shockley":
        b.add_resistor("R", "vin", "d", 100.0)
        b.add_shockley_diode("D1", "d", "gnd")
    else:
        b.add_voltage_source("Vg", "g", "gnd", 5.0)
        b.add_resistor("Rd", "vin", "d", 100.0)
        b.add_mosfet_level1("M1", "d", "gnd", "g", 1e-2, 2.0)
    b.add_inductor("L", "d", "o", 1e-3, i0=0.01)
    b.add_capacitor("C", "o", "gnd", 1e-6, c0=1.0)
    b.add_resistor("Ro", "o", "gnd", 50.0)
    return b


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ("shockley", "mosfet"))
def test_row_zero_of_a_newton_circuit_is_its_consistent_point(kind, engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oracle = p.simulate(_newton_circuit(kind), t_end=2e-12, dt=1e-12, engine="pwl")
        r = p.simulate(_newton_circuit(kind), t_end=1e-6, dt=1e-7, engine=engine)
    o1, x0 = np.asarray(oracle.states)[1], np.asarray(r.states)[0]
    assert not r.start_row_newton_failed
    assert np.abs(x0 - o1).max() <= 1e-6 * 12.0
    assert abs(float(r.v("vin")[0]) - 12.0) <= 1e-6 * 12.0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ("shockley", "mosfet"))
def test_a_newton_circuit_with_a_source_onto_an_uncharged_capacitor(kind, engine):
    """The held capacitor contradicts the source: Newton finds no descent,
    the capacitor takes the charge share and Newton restarts (before, 300
    iterations and the given row, flagged as a Newton failure)."""
    def build():
        b = _newton_circuit(kind)
        b.add_capacitor("Cin", "vin", "gnd", 1e-6, c0=0.0)
        return b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oracle = p.simulate(build(), t_end=2e-12, dt=1e-12, engine="pwl")
        r = p.simulate(build(), t_end=1e-6, dt=1e-7, engine=engine)
    assert not r.start_row_newton_failed
    assert abs(float(r.v("vin")[0]) - 12.0) <= 1e-6 * 12.0
    # the oracle's source current is its 1e-12 s charging impulse: nodes only
    for nd in ("vin", "d", "o"):
        assert abs(float(r.v(nd)[0]) - float(oracle.v(nd)[1])) <= 1e-6 * 12.0, nd


# A saturable / hysteretic inductor holds its current at the start like a
# linear one (its voltage is the circuit's, so its law is not evaluated). Oracle:
# the same circuit with a linear inductor, whose row 0 is the exact engine's
# (`test_row_zero_is_the_exact_engines`). Before 2026-12-03 row 0 kept the given
# vector with either core: v(a) = 0 V where 2 V is right (a miss of the scale).

def _rc_into(kind):
    b = p.CircuitBuilder()
    b.add_capacitor("C", "b", "gnd", 1e-6, c0=2.0)
    b.add_resistor("R", "b", "a", 1e3)
    if kind == "linear":
        b.add_inductor("L", "a", "gnd", 1e-3)
    elif kind == "saturable":
        b.add_saturable_inductor("L", "a", "gnd", 1e-3, 1.0, 1e-4)
    else:
        p.add_hysteretic_inductor(b, name="L", from_node="a", to_node="gnd",
                                  params=p.reference_material("ferrite_n87"),
                                  N_turns=100, l_m=0.05, A_core=1e-4)
    return b


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ("saturable", "hysteretic"))
def test_row_zero_with_a_saturable_core_is_solved(kind, engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = p.simulate(_rc_into("linear"), t_end=1e-6, dt=1e-7, engine="dsed")
        r = p.simulate(_rc_into(kind), t_end=1e-6, dt=1e-7, engine=engine)
    for nd in ("a", "b"):
        assert abs(float(r.v(nd)[0]) - float(lin.v(nd)[0])) <= 1e-6 * 2.0, nd
    assert abs(float(r.v("a")[0]) - 2.0) <= 1e-6 * 2.0
    assert abs(float(r.i("L")[0])) <= 1e-9


# A node reached only through inductors and current sources: holding the
# inductor currents leaves it no equation, and its voltage is the cut's d/dt
# KCL (the inductor voltages split by 1/L), as the exact engine's row 0. Before
# 2026-12-04 row 0 kept the given 0 V on pwl and trbdf2 (dsed: 1 V and 1.75 V).

def _l_cut(kind):
    b = p.CircuitBuilder()
    if kind in ("isrc", "vcvs"):   # 1 A source into L (i0 = 1 A) into 1 ohm: v(m) = v(o) = 1 V
        b.add_current_source("I", "m", "gnd", 1.0)
        b.add_inductor("L", "m", "o", 1e-6, i0=1.0)
        if kind == "vcvs":   # a VCVS copies v(m) into a second L (i0 = 0) and 1 ohm: v(m) stays 1 V
            b.add_vcvs("E", "m", "gnd", "q", "gnd", 1.0)
            b.add_inductor("L2", "q", "r", 1e-6, i0=0.0)
            b.add_resistor("R2", "r", "gnd", 1.0)
    else:                # 2 V through 1 uH + 3 uH at 1 A into 1 ohm: v(m) = 2 - 1/4 = 1.75 V
        b.add_voltage_source("V", "v", "gnd", 2.0)
        b.add_inductor("L1", "v", "m", 1e-6, i0=1.0)
        b.add_inductor("L2", "m", "o", 3e-6, i0=1.0)
    b.add_resistor("R", "o", "gnd", 1.0)
    return b


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind,vm", (("isrc", 1.0), ("series", 1.75), ("vcvs", 1.0)))
def test_a_node_only_inductors_reach_takes_the_cuts_derivative(kind, vm, engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(_l_cut(kind), t_end=1e-6, dt=1e-7, engine="dsed")
        r = p.simulate(_l_cut(kind), t_end=1e-6, dt=1e-7, engine=engine)
    assert abs(float(ex.v("m")[0]) - vm) <= 1e-6 * 2.0
    assert abs(float(r.v("m")[0]) - vm) <= 1e-6 * 2.0
    assert abs(float(r.v("o")[0]) - 1.0) <= 1e-6 * 2.0


def _series3(sat, i0=0.0):   # 2 V through 1 + 2 + 5 uH at i0 into 1 ohm
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "v", "gnd", 2.0)
    b.add_inductor("L1", "v", "m", 1e-6, i0=i0)
    b.add_inductor("L2", "m", "m2", 2e-6, i0=i0)
    if sat:   # atan law, L(i) = L_0 / (1 + (i/I_sat)^2): 5 uH at i0 (on the knee at 1 A)
        b.add_saturable_inductor("L3", "m2", "o", 5e-6 * (1 + i0**2), 1.0 if i0 else 1e3)
    else:
        b.add_inductor("L3", "m2", "o", 5e-6, i0=i0)
    b.add_resistor("R", "o", "gnd", 1.0)
    return b


# Its slope L(i0), not λ/i0: on the knee (1 A, L_0 = 10 uH) λ/i is 7.85 uH and
# would read m = 1.91 V; the linear twin at 5 uH and the exact engine read 1.875 V.
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("i0,vm,vm2", ((0.0, 1.75, 1.25), (1.0, 1.875, 1.625)))
def test_a_saturable_inductor_in_the_cut_counts_with_its_inductance(i0, vm, vm2, engine):
    x0 = np.asarray(_series3(False, i0).initial_state(), dtype=float)   # the same layout
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(_series3(False, i0), t_end=1e-6, dt=1e-7, engine="dsed")
        r = p.simulate(_series3(True, i0), t_end=1e-6, dt=1e-7, engine=engine, initial_state=x0)
    for nd, v in (("m", vm), ("m2", vm2)):
        assert abs(float(ex.v(nd)[0]) - v) <= 1e-6 * 2.0, nd
        assert abs(float(r.v(nd)[0]) - v) <= 1e-6 * 2.0, nd


# A waveform current source into the cut: its slope at t_start enters (v(m) =
# L·I' + R·I). Before 2026-12-04 the slope was taken as 0: a fresh start read
# 1 V where 1.628 V is right, and a run continued from an earlier run's last
# row lost that row's L·I' (2.0709 -> 1.9921 V).
def _sine_cut(i0=1.0):
    b = p.CircuitBuilder()
    b.add_sine_current_source("I", "m", "gnd", 1.0, 1.0, 1e5)   # 1 + sin(2π·100 kHz·t) A
    b.add_inductor("L", "m", "o", 1e-6, i0=i0)
    b.add_resistor("R", "o", "gnd", 1.0)
    return b


def _sine_exact(t):
    w = 2 * np.pi * 1e5
    return 1e-6 * w * np.cos(w * t) + 1 + np.sin(w * t)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_waveform_source_into_the_cut_enters_with_its_slope(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_sine_cut(), t_end=1e-7, dt=1e-8, engine=engine)
    assert abs(float(r.v("m")[0]) - _sine_exact(0.0)) <= 1e-6 * 2.0


# Near a peak the slope is ~0 and the differences' spread is all truncation:
# the slope still stands (a 2-point test read it as an edge and kept 0 V).
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("t0", (2.5e-6, 2.52e-6, 2.6e-6, 7.5e-6))
def test_a_start_near_a_sine_peak_takes_the_slope(t0, engine):
    i0 = 1 + np.sin(2 * np.pi * 1e5 * t0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_sine_cut(i0), t_start=t0, t_end=t0 + 1e-7, dt=1e-8, engine=engine)
    assert abs(float(r.v("m")[0]) - _sine_exact(t0)) <= 1e-6 * 2.0


def test_a_continuation_through_the_cut_stores_the_row_it_was_given():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r1 = p.simulate(_sine_cut(), t_end=2.3e-6, dt=1e-8, engine="trbdf2")
        r2 = p.simulate(_sine_cut(), t_start=float(r1.times[-1]), t_end=3.3e-6, dt=1e-8,
                        engine="trbdf2", initial_state=np.asarray(r1.states)[-1])
    t1 = float(r1.times[-1])
    assert abs(float(r1.v("m")[-1]) - _sine_exact(t1)) <= 1e-6 * 2.0   # the given row is right
    assert abs(float(r2.v("m")[0]) - float(r1.v("m")[-1])) <= 1e-6 * 2.0


# A VCCS reading a capacitor that joins two cut nodes: the cut's d/dt carries
# gm·i_C/C (0.5 A through 1 uF). Before 2026-12-04 it was dropped: 0.75 V where
# the exact engine reads 1 V (gm = 1 S) and 0 V (gm = -3 S).
def _vccs_cap_cut(gm):
    b = p.CircuitBuilder()
    b.add_current_source("I", "M", "gnd", 1.5)
    b.add_inductor("L1", "M", "o", 1e-6, i0=1.0)
    b.add_resistor("R1", "o", "gnd", 1.0)
    b.add_capacitor("C", "M", "P", 1e-6, c0=0.0)
    b.add_inductor("L2", "P", "q", 1e-6, i0=0.5)
    b.add_resistor("R2", "q", "gnd", 1.0)
    b.add_vccs("G", "M", "P", "M", "gnd", gm)
    return b


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("gm", (1.0, -3.0))
def test_a_capacitor_inside_the_cut_carries_its_current(gm, engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(_vccs_cap_cut(gm), t_end=1e-7, dt=1e-9, engine="dsed")
        r = p.simulate(_vccs_cap_cut(gm), t_end=1e-7, dt=1e-9, engine=engine)
    for nd in ("M", "P"):
        assert abs(float(r.v(nd)[0]) - float(ex.v(nd)[0])) <= 1e-6 * 2.0, nd
