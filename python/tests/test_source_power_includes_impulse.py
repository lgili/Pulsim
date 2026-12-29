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
