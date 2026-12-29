"""A control value that is NaN or inf stops the run on every engine (wave 64a-6).

Before: a block returning NaN as a duty held the switch OFF and the run completed (buck
Vout -> 0), +inf held it ON (23.976 V average), -inf OFF; a NaN reference into a PI left
the integrator NaN while the clamp pinned the duty at its 0.95 limit (Vout 22.78 V) and the
recorded duty showed no NaN. Now the first such value raises NonFiniteControlError (a
ValueError) naming the channel, the block and t.
"""
import math
import warnings

import pytest

import pulsim as p
from pulsim.blockchain import MixedDomainBlockChain, PythonBlock, Rate
from pulsim.control import ClosedLoop

T = 1e-4          # 10 kHz carrier and control rate
T_BAD = 1e-3      # the control value goes bad here
ENGINES = [("pwl", dict(dt=1e-6)), ("trbdf2", {}), ("dsed", {})]


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 24.0)
    b.add_switch("Q", "in", "sw", 1e2, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e2, 1e-9)
    b.add_inductor("L", "sw", "out", 1e-3)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    b.add_resistor("R", "out", "gnd", 10.0)
    return b


def _callback_loop(b, bad):
    g = MixedDomainBlockChain(rate=Rate(T), label_time=True)
    g.add("cb", PythonBlock(lambda t: 0.5 if t < T_BAD else bad), inputs=dict(t="time"),
          output="duty")
    obs = g.make_step_observer(b)
    g._cxx_chain.set_output("duty", 0.5)
    sw = g._cxx_chain.make_pwm_gate(b.graph.num_switches, [("duty", b.switch_index_of("Q"), T, 0.0)])
    return ClosedLoop(switch_fn=sw, step_observer=obs, duty_history=[], error_history=[], period=T)


def _run(b, loop, engine, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, 2 * T_BAD, engine=engine, closed_loops=[loop], **kw)


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "+inf", "-inf"])
def test_a_callback_duty_that_is_not_finite_stops_the_run(engine, kw, bad):
    b = _buck()
    with pytest.raises(p.NonFiniteControlError) as ei:
        _run(b, _callback_loop(b, bad), engine, kw)
    e = ei.value
    assert isinstance(e, ValueError) and isinstance(e, p.PulsimError)
    assert e.channel == "duty" and e.block == "cb"
    # the first tick at or after T_BAD (label time on the 1e-4 grid)
    assert abs(e.t - T_BAD) <= 1e-9 * T_BAD
    assert "duty" in str(e) and "'cb'" in str(e)


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
@pytest.mark.parametrize("ref", ["table", "constant"])
def test_a_nan_reference_into_a_pi_stops_the_run(engine, kw, ref):
    b = _buck()
    pi = p.PIController(Kp=0.02, Ki=20.0, output_min=0.05, output_max=0.95)
    if ref == "table":   # the reference channel itself is refused, at its first NaN tick
        sp = p.LookupTable1D(xs=(0.0, T_BAD, T_BAD, 1.0), ys=(12.0, 12.0, math.nan, math.nan))
    else:                # no channel carries it: the PI's integrator state is refused
        sp = math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loop = p.control.bind_pi_to_switch(b, pi=pi, measured="out", setpoint=sp, switch="Q",
                                           freq=1 / T)
    with pytest.raises(p.NonFiniteControlError) as ei:
        _run(b, loop, engine, kw)
    e = ei.value
    if ref == "table":
        assert (e.channel, e.block) == ("sp", "setpoint")
        assert abs(e.t - T_BAD) <= 1e-9 * T_BAD
    else:
        assert e.block == "pi" and e.detail == "integrator state"
        assert e.t <= T   # the first tick


def test_a_finite_loop_still_runs():
    b = _buck()
    res = _run(b, _callback_loop(b, 0.5), "pwl", dict(dt=1e-6))
    assert res.times[-1] == pytest.approx(2 * T_BAD, rel=1e-12)


def test_the_python_helpers_refuse_too():
    with pytest.raises(p.NonFiniteControlError) as ei:
        p.control.pwm_on(2e-3, T, math.nan)
    assert ei.value.t == 2e-3 and math.isnan(ei.value.value) and ei.value.detail == "PWM duty"
    with pytest.raises(p.NonFiniteControlError):
        p.DutyRegister(0.5).write(math.inf, 0.0)
    pi = p.PIController(Kp=0.02, Ki=20.0, output_min=0.05, output_max=0.95)
    with pytest.raises(p.NonFiniteControlError):
        pi.update(setpoint=math.nan, measured=1.0, dt=1e-4)
