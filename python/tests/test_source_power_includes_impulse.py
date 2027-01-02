"""res.integral("p(V)") of a voltage source includes the zero-time charge (wave 64a-7 item 7).

A 10 V source switched onto an uncharged 1 uF (parallel 1 kOhm) puts C*V = 1e-5 C through
the source in zero time: 1.0e-4 J at 10 V, beside the 1.0e-4 J the resistor takes in 1 ms.
On 94aee20b9 ``i(V)`` and ``v(a)*i(V)`` read the charge and ``p(V)`` did not (-1.0e-4 J for
-2.0e-4 J). Oracle (closed form): -(V^2/R * t + C * V^2) = -2.0e-4 J.
"""
import warnings

import pytest

import pulsim as p

ENGINES = [("pwl", dict(dt=1e-6)), ("trbdf2", {}), ("dsed", {})]


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_source_power_reads_the_charge_delivered_in_zero_time(engine, kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_capacitor("C", "a", "gnd", 1e-6)
    b.add_resistor("R", "a", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # the reading is whole: nothing left to warn about
        r = p.simulate(b, 1e-3, engine=engine, **kw)
        e = r.integral("p(V)")
        assert e == pytest.approx(-2.0e-4, rel=1e-6)                 # -1.0e-4 before
        assert e == pytest.approx(r.integral("v(a)*i(V)"), rel=1e-9)
        assert r.avg("p(V)") == pytest.approx(-0.2, rel=1e-6)
        assert r.integral("p(V)", 1e-4, 1e-3) == pytest.approx(-0.9e-4, rel=1e-6)   # no impulse inside


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_floating_source_in_the_loop_reads_its_own_share(engine, kw):
    # 10 V and a 4 V source in series onto 1 uF: 6 V, 6e-6 C; V2 absorbs 4 V * 6e-6 C
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 10.0)
    b.add_voltage_source("V2", "a", "b", 4.0)
    b.add_capacitor("C", "b", "gnd", 1e-6)
    b.add_resistor("R", "b", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, engine=engine, **kw)
        assert r.integral("p(V2)") == pytest.approx(4.8e-5, rel=1e-6)    # 2.4e-5 before
        assert r.integral("p(V)") == pytest.approx(-1.2e-4, rel=1e-6)    # -6.0e-5 before


@pytest.mark.parametrize("flip", [False, True])
def test_a_source_off_ground_reads_the_same_charge(flip):
    # the review's case: the loop's low rail is tied to ground through 1 MOhm only; the first
    # version read a node difference the impulse reader refuses ("not linear in i(V)")
    b = p.CircuitBuilder()
    if flip:
        b.add_voltage_source("V", "m", "a", -10.0)
    else:
        b.add_voltage_source("V", "a", "m", 10.0)
    b.add_switch("S", "a", "b", 1e3, 1e-9)
    b.add_capacitor("C", "b", "m", 1e-6)
    b.add_resistor("Rl", "b", "m", 1e4)
    b.add_resistor("Rg", "m", "gnd", 1e6)
    fn = p.make_pwm_switch_fn(1e4, 0.5, 0, 1, phase=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-4, engine="pwl", dt=1e-6, switch_fn=fn)
        got = r.integral("p(V)")
        ref = p.simulate(b, 1e-4, engine="dsed", switch_fn=p.make_pwm_switch_fn(1e4, 0.5, 0, 1, phase=0.0))
        # dsed (the conductance-form switch is a 1 mOhm resistor there): -1.005e-4 J
        assert got == pytest.approx(ref.integral("p(V)"), rel=2e-3)
        assert got == pytest.approx(-1.005e-4, rel=5e-3)


# ---- review 2026-12-29a7 (M3): every voltage-source kind --------------------------------

def _sine_onto_c(rail):
    """10 V + 2 V sin(2 pi 1 kHz t) switched onto an uncharged 1 uF at 230 us (pv6.py)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", rail, 10.0, 2.0, 1e3)
    b.add_switch("S", "a", "b", 1e2, 1e-9)
    b.add_capacitor("C", "b", rail, 1e-6)
    b.add_resistor("R", "b", rail, 1e3)
    if rail != "gnd":
        b.add_resistor("Rg", rail, "gnd", 1e6)
    return b, p.make_pwm_switch_fn(1e3, 0.5, 0, 1, 2.3e-4)


def _energy(rail, engine, kw, probe="p(V)"):
    b, fn = _sine_onto_c(rail)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, 5e-4, engine=engine, switch_fn=fn, **kw).integral(probe)


def test_a_sine_source_reads_the_zero_time_charge_at_its_voltage_there():
    """pwl read -1.29e-5 J (the regular part) against dsed's -1.566e-4 J: the fix of round 7
    covered the DC source only. Oracle: engine='dsed' (exact) on the same circuit; the
    1 % band is pwl's own step error at dt 1 us on the 0.1 ms R*C that follows."""
    exact = _energy("gnd", "dsed", {})
    assert exact == pytest.approx(-1.566e-4, rel=5e-3)
    e = _energy("gnd", "pwl", dict(dt=1e-6))
    assert e == pytest.approx(exact, rel=1e-2)
    assert e == pytest.approx(_energy("gnd", "pwl", dict(dt=1e-6), "v(a)*i(V)"), rel=1e-9)


def test_a_sine_source_off_ground_reads_it_too():
    """Both nodes jump with the charge; the voltage across the source at the instant does
    not. It kept the regular part only (round 7's shortcut)."""
    assert _energy("m", "pwl", dict(dt=1e-6)) == pytest.approx(_energy("gnd", "dsed", {}), rel=1e-2)


def _stepped_onto_c(kind, rail):
    """A pulse / PWM source at its 10 V level when the switch closes at 230 us."""
    b = p.CircuitBuilder()
    if kind == "pulse":
        b.add_pulse_voltage_source("V", "a", rail, 0.0, 10.0, 1e-5, 1.0)
    else:
        b.add_pwm_voltage_source("V", "a", rail, 10.0, 0.0, 1e3, 0.9)
    b.add_switch("S", "a", "b", 1e2, 1e-9)
    b.add_capacitor("C", "b", rail, 1e-6)
    b.add_resistor("R", "b", rail, 1e3)
    if rail != "gnd":
        b.add_resistor("Rg", rail, "gnd", 1e6)
    return b, p.make_pwm_switch_fn(1e3, 0.5, 0, 1, 2.3e-4)


@pytest.mark.parametrize("kind", ["pulse", "pwm"])
@pytest.mark.parametrize("rail", ["gnd", "m"])
def test_a_pulse_or_pwm_source_reads_the_zero_time_charge(kind, rail):
    """Oracle: engine='dsed' on the grounded circuit (pulse: -1.26998e-4 J; pwl read the
    regular part only before). 1 %: pwl's step error at dt 1 us, as for the sine source."""
    def energy(rl, engine, kw):
        b, fn = _stepped_onto_c(kind, rl)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return p.simulate(b, 5e-4, engine=engine, switch_fn=fn, **kw).integral("p(V)")
    exact = energy("gnd", "dsed", {})
    assert exact < -1.0e-4   # the charge is in it: 1 uF to 10 V at 10 V is 1.0e-4 J alone
    assert energy(rail, "pwl", dict(dt=1e-6)) == pytest.approx(exact, rel=1e-2)


# ---- review of the 64a-8 fix commits (H3): a source that steps inside the window ------------

def _pulse_onto_c(kind, floating):
    """P onto 1 uF || 1 kOhm; floating: P sits on a 5 V DC source (node m)."""
    b = p.CircuitBuilder()
    lo = "gnd"
    if floating:
        b.add_voltage_source("V1", "m", "gnd", 5.0)
        lo = "m"
    if kind == "pulse@0":
        b.add_pulse_voltage_source("P", "a", lo, 0.0, 10.0, 0.0, 3e-4, 5e-4)
    elif kind == "pwm@0":
        b.add_pwm_voltage_source("P", "a", lo, 10.0, 0.0, 1e3, 0.5, 0.0)
    else:   # the edge inside the window
        b.add_pulse_voltage_source("P", "a", lo, 0.0, 10.0, 1e-4, 3e-4, 5e-4)
    b.add_capacitor("C1", "a", "gnd", 1e-6, c0=0.0)
    b.add_resistor("R1", "a", "gnd", 1e3)
    return b


# closed forms over [0, 2e-4] s, the source at its value just AFTER a step (a DC 10 V source
# from t = 0 is the same circuit as a pulse whose edge is at 0): C dV at 10 V plus 10 V times
# the resistor's current while the source is at 10 V
_C, _R, _T1 = 1e-6, 1e3, 2e-4
_E_SOURCE = {
    ("pulse@0", False): 10 * _C * 10 + 100 / _R * _T1,
    ("pwm@0", False): 10 * _C * 10 + 100 / _R * _T1,
    ("pulse@1e-4", False): 10 * _C * 10 + 100 / _R * 1e-4,
    ("pulse@0", True): 10 * _C * 15 + 10 * 15 / _R * _T1,
    ("pwm@0", True): 10 * _C * 15 + 10 * 15 / _R * _T1,
    # floating, the edge at 1e-4: before it P is at 0 V (no power); the edge moves C by 10 V
    ("pulse@1e-4", True): 10 * _C * 10 + 10 * 15 / _R * 1e-4,
}


@pytest.mark.parametrize("engine, kw", [("pwl", dict(dt=1e-7)), ("trbdf2", {})], ids=["pwl", "trbdf2"])
@pytest.mark.parametrize("kind, floating", sorted(_E_SOURCE))
def test_a_stepping_source_delivers_its_charge_at_its_value_after_the_step(kind, floating, engine, kw):
    """A floating pulse stepping inside the window read -1.5e-5 J for -1.15e-4 J (the rows at
    the step hold the value before it), and a grounded pulse / PWM source across a capacitor
    was refused, even with its edge at t = 0, where it is a DC source (1.2e-4 J)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_pulse_onto_c(kind, floating), _T1, engine=engine, **kw)
        e = -float(r.integral("p(P)"))
    assert e == pytest.approx(_E_SOURCE[(kind, floating)], rel=1e-3)


@pytest.mark.parametrize("floating, exact", [(False, 10 * _C * 10 + 100 / _R * 1e-4),
                                             (True, 10 * _C * 10 + 10 * 15 / _R * 1e-4)])
def test_a_graph_driven_source_that_steps_reads_the_same_convention(floating, exact):
    """A source the control graph drives is a plain 'voltage_source' whose value steps at a
    tick (0 -> 10 V at 1e-4 s here): off ground it read -1.5e-5 J for -1.15e-4 J.
    (`pwl`; on `trbdf2` such a step leaves no record: docs/known-limitations.md.)"""
    b = p.CircuitBuilder()
    lo = "gnd"
    if floating:
        b.add_voltage_source("V1", "m", "gnd", 5.0)
        lo = "m"
    b.add_capacitor("C1", "a", "gnd", _C, c0=0.0)
    b.add_resistor("R1", "a", "gnd", _R)
    ch = p.MixedDomainBlockChain(rate=p.Rate(1e-4))
    ch.add("g", p.Gain(k=1e5), inputs=dict(x="time"), output="y")
    ch.drive_source(b, "y", ("v", "a", lo))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, _T1, engine="pwl", dt=1e-7, step_observer=ch.make_step_observer(b))
        e = -float(r.integral(f"p({b._graph_driven[0]})"))
    assert e == pytest.approx(exact, rel=1e-3)


# ---- review 2026-12-30a9 (item 2): a closing between grid points ----------------------

class _CloseAt:
    def __init__(self, b, t0):
        self.n, self.i, self.t0 = b.graph.num_switches, b.switch_index_of("S"), t0

    def __call__(self, t):
        m = p.SwitchStateMask(self.n)
        m.set(self.i, t >= self.t0)
        return m

    def next_edge_after(self, t):
        return self.t0 if t < self.t0 else float("inf")


def _dc_close_onto_c(floating):
    b = p.CircuitBuilder()
    if floating:
        b.add_voltage_source("V", "in", "m", 10.0)
        b.add_resistor("Rm", "m", "gnd", 1.0)
    else:
        b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_switch("S", "in", "c", 1e2, 1e-9)
    b.add_capacitor("Cb", "c", "gnd", 1e-6, 0.0)
    b.add_resistor("RL", "c", "gnd", 1e3)
    return b


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("t0", [10.0e-6, 10.3e-6, 10.9e-6])
@pytest.mark.parametrize("dt", [0.5e-6, 2e-6])
def test_a_closing_off_the_grid_reads_the_zero_time_charge(floating, t0, dt):
    """The held factor v(in) was looked for on a stored row AT the record's instant; a switch
    closing at 10.3 us with dt = 1 us has none there, and p(V) was refused (UnsupportedError;
    -2.97e-6 J silently before round 8). Oracle: dsed, -1.0297e-4 J grounded at 10.3 us;
    pwl reads it within 1e-5 relative over close 10.0 / 10.3 / 10.5 / 10.9 us x dt
    0.5 / 1 / 2 us (review_2026-12-30a9 e3c_pv.py); a lost charge would read 97 % low."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = _dc_close_onto_c(floating)
        ref = p.simulate(b, 40e-6, engine="dsed", dt=1e-8, switch_fn=_CloseAt(b, t0)).integral("p(V)")
        b = _dc_close_onto_c(floating)
        got = p.simulate(b, 40e-6, engine="pwl", dt=dt, switch_fn=_CloseAt(b, t0)).integral("p(V)")
    assert got == pytest.approx(ref, rel=1e-4)
