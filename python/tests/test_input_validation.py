"""Bad input is refused or told at the entry every engine shares (wave 64a-7 item 5).

On 94aee20b9 (and 3.1.0) all of it was accepted silently: add_resistor(R=0) read i = inf,
R = NaN a NaN result, C = 0 ran, simulate(t_end=1e-3, dt=2e-3) returned one row at t = 0,
make_pwm_switch_fn(frequency=-1) built a flat-OFF schedule and duty=1.5 a held switch.
The check sits in CircuitBuilder.build(), which simulate() calls once per run above the
engine dispatch. The 114 references and the 78 GUI example conversions pass it with no
warning and no refusal (measured with the same rule before it landed).
"""
import math
import warnings

import pytest

import pulsim as p

ENGINES = [("pwl", dict(dt=1e-6)), ("trbdf2", {}), ("dsed", {})]


def _rc(R=1e3, C=1e-6, L=None, V=10.0):
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "a", "gnd", V)
    b.add_resistor("R1", "a", "k", R)
    if L is not None:
        b.add_inductor("L1", "k", "m", L)
        b.add_resistor("R2", "m", "gnd", 1.0)
    b.add_capacitor("C1", "k", "gnd", C)
    return b


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
@pytest.mark.parametrize("build, device, text", [
    (lambda: _rc(R=math.nan), "R1", "R = nan"),
    (lambda: _rc(R=math.inf), "R1", "not a finite number"),   # stored G = 0 is finite: see below
    (lambda: _rc(C=math.nan), "C1", "C_farads = nan"),
    (lambda: _rc(L=math.inf), "L1", "L_henries = inf"),
    (lambda: _rc(V=math.nan), "V1", "V = nan"),
    (lambda: _rc(R=0.0), "R1", "R = 0 is no resistor"),
], ids=["R_nan", "R_inf", "C_nan", "L_inf", "V_nan", "R_zero"])
def test_a_value_no_run_can_use_is_refused_naming_device_and_parameter(engine, kw, build, device, text):
    if text == "not a finite number":
        pytest.skip("R = inf is stored as G = 0, an open branch: finite, kept")
    with pytest.raises(p.NetlistError, match=text) as e:
        p.simulate(build(), 1e-4, engine=engine, **kw)
    assert e.value.device == device and f"'{device}'" in str(e.value)


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_negative_or_zero_elements_run_with_one_warning_naming_them(engine, kw):
    b = _rc(R=-5.0, C=1e-6, L=1e-3)
    b.add_capacitor("C0", "m", "gnd", 0.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            p.simulate(b, 1e-5, engine=engine, **kw)
        except p.PulsimError:
            pass   # what the engine makes of a negative resistor is its own matter
    told = [str(x.message) for x in w if "negative or zero element value" in str(x.message)]
    assert len(told) == 1, told
    assert "R1 (R = -5)" in told[0] and "C0 (C = 0)" in told[0] and "L1" not in told[0]


def test_ordinary_values_say_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rc(L=1e-3).build()


def test_a_step_longer_than_the_run_is_refused_on_the_fixed_step_engine():
    with pytest.raises(p.OptionsError, match="dt = 0.002 s is longer than the run") as e:
        p.simulate(_rc(), 1e-3, engine="pwl", dt=2e-3)
    assert e.value.option == "dt"
    r = p.simulate(_rc(), 1e-3, engine="pwl", dt=1e-3)     # one step fits
    assert len(r.times) == 2
    # the variable-step engines read dt as a ceiling: a complete run, kept
    assert float(p.simulate(_rc(), 1e-3, engine="trbdf2", dt=2e-3).times[-1]) == pytest.approx(1e-3)


@pytest.mark.parametrize("make", [
    lambda f, d: p.make_pwm_switch_fn(frequency=f, duty=d, switch_idx=0, num_switches=2),
    lambda f, d: p.make_dead_time_pwm_pair_fn(f, d, 0, 1, 2, 1e-7),
], ids=["pwm", "dead_time_pair"])
def test_pwm_frequency_and_duty_are_checked(make):
    for f in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(p.OptionsError, match="frequency") as e:
            make(f, 0.5)
        assert e.value.option == "frequency"
    with pytest.raises(p.OptionsError, match="duty = nan"):
        make(1e3, math.nan)
    for d, read, held in ((1.5, 1, "ON"), (-0.25, 0, "OFF")):
        with pytest.warns(UserWarning, match=rf"duty = {d} is outside \[0, 1\]; it is read as {read} .*held {held}"):
            make(1e3, d)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for d in (0.0, 0.4, 1.0):
            make(1e3, d)
