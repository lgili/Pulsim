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


# ---- review 2026-12-29a6 (R2, R4): refused where it is USED -------------------------------

def _graph_loop(b, build):
    g = MixedDomainBlockChain(rate=Rate(T), label_time=True)
    build(g)
    obs = g.make_step_observer(b)
    g._cxx_chain.set_output("duty", 0.5)
    sw = g._cxx_chain.make_pwm_gate(b.graph.num_switches, [("duty", b.switch_index_of("Q"), T, 0.0)])
    return ClosedLoop(switch_fn=sw, step_observer=obs, duty_history=[], error_history=[], period=T)


def _duty_only(g):
    g.add("cb", PythonBlock(lambda t: 0.5), inputs=dict(t="time"), output="duty")


def _duty_and_monitor(g):   # 'eff' is 0/0 at t = 0 and drives nothing
    _duty_only(g)
    g.add("eff", PythonBlock(lambda t: t / t if t > 0 else math.nan), inputs=dict(t="time"),
          output="eff")


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_nan_on_a_channel_nothing_consumes_warns_once_and_the_run_is_unchanged(engine, kw):
    """On 94aee20b9 the monitoring channel aborted all three engines at t = 0 ("a diverged
    controller"); before round 6 the run was byte-identical to the loop without it."""
    import numpy as np
    b = _buck()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(b, 2 * T_BAD, engine=engine, closed_loops=[_graph_loop(b, _duty_and_monitor)], **kw)
    notes = [str(x.message) for x in w if x.category is RuntimeWarning and "control:" in str(x.message)]
    assert len(notes) == 1, notes
    assert "channel 'eff'" in notes[0] and "t = 0 s" in notes[0] and "is nan" in notes[0]
    b0 = _buck()
    r0 = _run(b0, _graph_loop(b0, _duty_only), engine, kw)
    assert np.asarray(r.states).tobytes() == np.asarray(r0.states).tobytes()
    assert np.asarray(r.times).tobytes() == np.asarray(r0.times).tobytes()


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_the_unused_channel_note_is_told_once_per_run_not_once_per_graph(engine, kw):
    """The note was kept per graph: a second run of the same loop object said nothing, so a
    sweep reusing its controller was told about the first point only."""
    b = _buck()
    loop = _graph_loop(b, _duty_and_monitor)
    counts = []
    for _ in range(2):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            p.simulate(b, 2 * T_BAD, engine=engine, closed_loops=[loop], **kw)
        counts.append(sum(x.category is RuntimeWarning and "channel 'eff'" in str(x.message) for x in w))
    assert counts == [1, 1]


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_nan_a_comparator_would_hide_is_refused_at_its_source(engine, kw):
    """NaN > threshold is False: the comparator turns it into a finite duty 0. The source
    channel reaches the PWM duty through that block, so it is refused there, stating the
    fact and what it drives (no guess at the cause)."""
    def build(g):
        g.add("src", PythonBlock(lambda t: 0.3 if t < T_BAD else math.nan), inputs=dict(t="time"),
              output="a")
        g.add("cmp", p.Comparator(threshold=0.5), inputs=dict(input_value="channel:a"), output="duty")
    b = _buck()
    with pytest.raises(p.NonFiniteControlError) as ei:
        _run(b, _graph_loop(b, build), engine, kw)
    e = ei.value
    assert e.block == "src" and e.channel == "a"
    assert e.t == pytest.approx(T_BAD, abs=2 * T)   # two control periods: the tick lands on the engine's grid
    assert "PWM duty of switch index 0" in e.drives and "it drives" in str(e)
    assert "diverged" not in str(e)


class _MyPI(p.PIController):   # a subclass runs through the Python-block adapter
    pass


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_python_pi_refusal_carries_the_time_and_the_block(engine, kw):
    """It read t = nan and block '' (the Python class has no clock)."""
    b = _buck()
    pi = _MyPI(Kp=0.02, Ki=20.0, output_min=0.05, output_max=0.95)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loop = p.control.bind_pi_to_switch(b, pi=pi, measured="out", setpoint=math.nan, switch="Q",
                                           freq=1 / T)
        with pytest.raises(p.NonFiniteControlError) as ei:
            p.simulate(b, 2 * T_BAD, engine=engine, closed_loops=[loop], **kw)
    e = ei.value
    assert math.isfinite(e.t) and 0.0 <= e.t <= 2 * T
    assert e.block and "integrator state" in e.detail and "PWM duty" in e.drives


@pytest.mark.parametrize("bad", [None, "0.5"], ids=["none", "str"])
@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_callback_returning_no_number_is_a_named_value_error(engine, kw, bad):
    """It was an untyped "Unable to cast Python instance of type ..." abort."""
    def my_duty(t):
        return 0.5 if t < T_BAD else bad
    b = _buck()
    with pytest.raises(ValueError, match=r"my_duty' returned (None|'0\.5') \((NoneType|str)\)"):
        _run(b, _graph_loop(b, lambda g: g.add("cb", PythonBlock(my_duty), inputs=dict(t="time"),
                                               output="duty")), engine, kw)


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_duty_read_by_a_python_switch_function_is_a_consumer(engine, kw):
    """The round's own review: bind_pi_to_duty_callable hands the duty to the caller's
    switch function, which the first liveness rule did not see: a NaN set-point ran on with
    one note and the duty at output_max (v(out) 11.06 V for a 5 V set-point)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 12.0)
    b.add_switch("Q", "in", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 100e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    T = 1e-4
    pi = p.PIController(Kp=0.08, Ki=40.0, output_min=0.05, output_max=0.95)
    sp = p.LookupTable1D(xs=(0, 3e-4, 3e-4), ys=(5.0, 5.0, math.nan))
    duty_get, obs, _ = p.control.bind_pi_to_duty_callable(b, pi=pi, measured="out", setpoint=sp, freq=1 / T)
    idx, n = b.switch_index_of("Q"), b.graph.num_switches

    def sw(t):
        m = p.SwitchStateMask(n)
        m.set(idx, p.control.pwm_on(t, T, duty_get()))
        return m

    with pytest.raises(p.NonFiniteControlError, match=r"sink_value\('duty'\)") as e:
        p.simulate(b, 1e-3, engine=engine, switch_fn=sw, step_observer=obs, **kw)
    assert 3e-4 <= e.value.t <= 4.1e-4


# ---- review 2026-12-29a7 (H1, M5): +-inf is judged where it REACHES a consumer ------------

def _const_duty(g, d=0.4):
    g.add("cb", PythonBlock(lambda t: d), inputs=dict(t="time"), output="duty")


def _src(value):
    return lambda g: g.add("src", PythonBlock(value), inputs=dict(t="time"), output="a")


_CLAMPS = {   # each turns +inf (first) / -inf (second) on channel 'a' into the duty 0.4
    "limiter": (lambda g: g.add("c", p.control.Limiter(0.05, 0.4), inputs=dict(x="channel:a"), output="duty"),
                lambda g: g.add("c", p.control.Limiter(0.4, 0.95), inputs=dict(x="channel:a"), output="duty")),
    "comparator": (lambda g: g.add("c", p.Comparator(threshold=0.5, output_high=0.4, output_low=0.1),
                                   inputs=dict(input_value="channel:a"), output="duty"),
                   lambda g: g.add("c", p.Comparator(threshold=0.5, output_high=0.9, output_low=0.4),
                                   inputs=dict(input_value="channel:a"), output="duty")),
    "min_max": (lambda g: g.add("c", PythonBlock(lambda x: min(x, 0.4)), inputs=dict(x="channel:a"), output="duty"),
                lambda g: g.add("c", PythonBlock(lambda x: max(x, 0.4)), inputs=dict(x="channel:a"), output="duty")),
}


def _same_run(r, r0):
    import numpy as np
    return (np.asarray(r.states).tobytes() == np.asarray(r0.states).tobytes()
            and np.asarray(r.times).tobytes() == np.asarray(r0.times).tobytes())


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_one_over_t_into_a_limiter_is_the_clamped_duty(engine, kw):
    """The reviewer's case (c2.py): 1/t is +inf at t = 0 and Limiter(0.05, 0.4) makes it the
    correct duty 0.4. c3a6a3de3 aborted at t = 0 naming block 'src'; before round 6 the run
    was byte-equal to the plain 0.4-duty run."""
    def build(g):
        _src(lambda t: 1.0 / t if t > 0 else math.inf)(g)
        _CLAMPS["limiter"][0](g)
    b, b0 = _buck(), _buck()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)   # no note either: nothing is wrong
        r = _run(b, _graph_loop(b, build), engine, kw)
    assert _same_run(r, _run(b0, _graph_loop(b0, _const_duty), engine, kw))


@pytest.mark.parametrize("clamp", sorted(_CLAMPS))
@pytest.mark.parametrize("sign", [0, 1], ids=["+inf", "-inf"])
@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_an_infinity_a_block_turns_into_a_finite_value_runs(engine, kw, sign, clamp):
    def build(g):
        _src(lambda t: -math.inf if sign else math.inf)(g)
        _CLAMPS[clamp][sign](g)
    b, b0 = _buck(), _buck()
    r = _run(b, _graph_loop(b, build), engine, kw)
    assert _same_run(r, _run(b0, _graph_loop(b0, _const_duty), engine, kw))


@pytest.mark.parametrize("bad", [math.inf, -math.inf], ids=["+inf", "-inf"])
@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_an_infinity_that_reaches_the_duty_is_refused_naming_its_producer(engine, kw, bad):
    """Through a gain it is still infinite where the PWM reads it: refused there (channel
    'duty', what it drives), naming the block that produced it ('src', not the gain)."""
    def build(g):
        _src(lambda t: 0.3 if t < T_BAD else bad)(g)
        g.add("k", p.control.Gain(0.5), inputs=dict(x="channel:a"), output="duty")
    b = _buck()
    with pytest.raises(p.NonFiniteControlError) as ei:
        _run(b, _graph_loop(b, build), engine, kw)
    e = ei.value
    assert e.block == "src" and e.channel == "duty" and "PWM duty" in e.drives
    assert e.t == pytest.approx(T_BAD, abs=2 * T)   # two control periods: the tick lands on the engine's grid


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_nan_an_fmin_like_block_swallows_is_refused_at_its_source(engine, kw):
    """min(0.4, nan) is 0.4: the block hides it. NaN is never a value: refused where it is
    produced."""
    def build(g):
        _src(lambda t: 0.3 if t < T_BAD else math.nan)(g)
        g.add("c", PythonBlock(lambda x: min(0.4, x)), inputs=dict(x="channel:a"), output="duty")
    b = _buck()
    with pytest.raises(p.NonFiniteControlError) as ei:
        _run(b, _graph_loop(b, build), engine, kw)
    assert ei.value.block == "src" and ei.value.channel == "a"


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_channel_a_python_switch_function_reads_with_get_is_used(engine, kw):
    """Review M5 (c2.py): a switch function reading g.get('gs') was no consumer: the NaN
    held the switch OFF (v(out) 3.35 V for 10.5 V) under a note saying it drives no switch."""
    b = _buck()
    g = MixedDomainBlockChain(rate=Rate(T), label_time=True)
    g.add("cb", PythonBlock(lambda t: 1.0 if t < T_BAD else math.nan), inputs=dict(t="time"), output="gs")
    obs = g.make_step_observer(b)
    n, i = b.graph.num_switches, b.switch_index_of("Q")

    def sw(t):
        m = p.SwitchStateMask(n)
        m.set(i, g.get("gs") > 0.5)
        return m

    loop = ClosedLoop(switch_fn=sw, step_observer=obs, duty_history=[], error_history=[], period=T)
    with pytest.raises(p.NonFiniteControlError, match=r"get\('gs'\)") as ei:
        _run(b, loop, engine, kw)
    assert ei.value.block == "cb" and ei.value.t == pytest.approx(T_BAD, abs=2 * T)


# ---- review of the 64a-8 fix commits: WHERE a get() is made, memory, the PWM block ---------

def _logged_loop(b, log):
    """The duty loop with a monitoring channel 'eff' (0/0 at t = 0); a step observer that
    logs it with g.get() when `log` is a list (a Python wrapper either way, so both runs
    hand the engine the same kind of observer)."""
    g = MixedDomainBlockChain(rate=Rate(T), label_time=True)
    _duty_and_monitor(g)
    obs = g.make_step_observer(b)
    g._cxx_chain.set_output("duty", 0.5)
    sw = g._cxx_chain.make_pwm_gate(b.graph.num_switches, [("duty", b.switch_index_of("Q"), T, 0.0)])

    def observer(t, x):
        obs(t, x)
        if log is not None:
            log.append(g.get("eff"))

    return g, ClosedLoop(switch_fn=sw, step_observer=observer, duty_history=[], error_history=[], period=T)


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_logging_a_channel_with_get_from_a_step_observer_is_monitoring(engine, kw):
    """H1: every get() marked its channel used for good, so a step observer logging a
    0/0-at-start efficiency stopped a healthy run at 'eff' on all three engines. A get()
    outside a switch function is monitoring: it never refuses and marks nothing."""
    b, b0, log = _buck(), _buck(), []
    g, loop = _logged_loop(b, log)
    r = _run(b, loop, engine, kw)
    assert _same_run(r, _run(b0, _logged_loop(b0, None)[1], engine, kw))
    assert any(math.isnan(v) for v in log) and math.isfinite(log[-1])   # the NaN was handed out
    assert math.isfinite(g.get("eff"))      # after the run, at top level: a plain read
    with warnings.catch_warnings(record=True) as w:   # the one note is still told, once
        warnings.simplefilter("always")
        b2 = _buck()
        p.simulate(b2, 2 * T_BAD, engine=engine, closed_loops=[_logged_loop(b2, [])[1]], **kw)
    assert sum("channel 'eff'" in str(x.message) for x in w) == 1


def _stateful(kind):
    c = p.control
    return {
        "integrator": lambda g: g.add("m", c.Integrator(1.0), inputs=dict(x="channel:a", dt="dt"), output="i"),
        "integrator_clamped": lambda g: g.add("m", c.Integrator(1.0, 0.0, 0.9),
                                              inputs=dict(x="channel:a", dt="dt"), output="i"),
        "low_pass": lambda g: g.add("m", c.FirstOrderLowPass(1e-4),
                                    inputs=dict(input_value="channel:a", dt="dt"), output="i"),
        "differentiator": lambda g: g.add("m", c.Differentiator(0.2), inputs=dict(x="channel:a", dt="dt"),
                                          output="i"),
        "sample_hold": lambda g: g.add("m", c.SampleHold(5 * T), inputs=dict(input_value="channel:a", t="time"),
                                       output="i"),
        "delay": lambda g: g.add("m", c.DelayBlock(3), inputs=dict(x="channel:a"), output="i"),
        "rate_limiter": lambda g: g.add("m", c.RateLimiter(1e3, 1e3), inputs=dict(target="channel:a", dt="dt"),
                                        output="i"),
    }[kind]


_STATEFUL = ["integrator", "integrator_clamped", "low_pass", "differentiator", "sample_hold", "delay",
             "rate_limiter"]


@pytest.mark.parametrize("kind", _STATEFUL)
@pytest.mark.parametrize("bad", [math.inf, -math.inf], ids=["+inf", "-inf"])
@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_one_tick_of_infinity_is_never_kept_in_a_blocks_memory(engine, kw, bad, kind):
    """H2: memory is a consumer. One tick of +inf into Integrator -> Limiter -> duty left the
    integrator's state at inf for the whole run and the limiter pinned the duty at 0.9
    (v(out) 24.8 V) without a word. A block on the way to a consumer whose stored state
    takes a non-finite value is refused, naming the producer; one that clamps its own state
    and stays finite goes on."""
    seen = {}

    def build(g):
        _src(lambda t: bad if abs(t - T_BAD) < 0.5 * T else 0.0)(g)   # one tick only
        _stateful(kind)(g)
        g.add("lim", p.control.Limiter(0.05, 0.9), inputs=dict(x="channel:i"), output="duty")
        seen["g"] = g

    b = _buck()
    try:
        _run(b, _graph_loop(b, build), engine, kw)
    except p.NonFiniteControlError as e:
        # (a filter that turns the infinity into NaN is refused where it writes that)
        assert e.block == "src" and ("stored state of block 'm'" in e.drives or math.isnan(e.value))
        assert e.t == pytest.approx(T_BAD, abs=2 * T)
        assert kind != "integrator_clamped"       # it clamps its own state: never refused
        return
    assert kind != "integrator"                   # the reviewer's case: must be refused
    assert math.isfinite(seen["g"].get("i"))      # nothing non-finite was left behind


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan], ids=["+inf", "-inf", "nan"])
@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_non_finite_duty_into_a_pwm_block_is_refused(engine, kw, bad):
    """H2: an inf duty into a PwmGenerator block held the switch ON silently (the Python
    pwm_on(inf) refuses): the block's duty is a PWM duty like a registered one."""
    b = _buck()
    g = MixedDomainBlockChain(rate=Rate(T), label_time=True)
    _src(lambda t: 0.4 if t < T_BAD else bad)(g)
    g.add("pwm", p.control.PwmGenerator(1 / T), inputs=dict(duty="channel:a", t="time"), output="gs",
          rate=Rate(1e-6))
    obs = g.make_step_observer(b)
    loop = ClosedLoop(switch_fn=g.gate(b, {"gs": "Q"}), step_observer=obs, duty_history=[], error_history=[],
                      period=T)
    with pytest.raises(p.NonFiniteControlError) as ei:
        _run(b, loop, engine, kw)
    assert ei.value.block == "src" and ei.value.t == pytest.approx(T_BAD, abs=2 * T)


@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_a_get_in_a_switch_function_combined_with_a_loop_gate_decides_a_gate(engine, kw):
    """Own review: simulate() combines a loop's gate with the user's switch_fn in the kernel
    (make_combined_switch_fn), a path that called the Python function outside the guard: its
    get() was a monitoring read there and the NaN held Q2 OFF under the one-time note."""
    b = _buck()
    b.add_switch("Q2", "in", "x", 1e2, 1e-9)
    b.add_resistor("R2", "x", "gnd", 100.0)
    g = MixedDomainBlockChain(rate=Rate(T), label_time=True)
    _duty_only(g)
    g.add("flag", PythonBlock(lambda t: 1.0 if t < T_BAD else math.nan), inputs=dict(t="time"), output="gs")
    obs = g.make_step_observer(b)
    g._cxx_chain.set_output("duty", 0.5)
    n, i2 = b.graph.num_switches, b.switch_index_of("Q2")
    gate = g._cxx_chain.make_pwm_gate(n, [("duty", b.switch_index_of("Q"), T, 0.0)])

    def sw(t):
        m = p.SwitchStateMask(n)
        m.set(i2, g.get("gs") > 0.5)
        return m

    loop = ClosedLoop(switch_fn=gate, step_observer=obs, duty_history=[], error_history=[], period=T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.NonFiniteControlError, match=r"get\('gs'\)") as ei:
            p.simulate(b, 2 * T_BAD, engine=engine, closed_loops=[loop], switch_fn=sw, **kw)
    assert ei.value.block == "flag"


@pytest.mark.parametrize("how", ["set_channel", "slower_rate"])
@pytest.mark.parametrize("engine, kw", ENGINES, ids=[e for e, _ in ENGINES])
def test_an_infinity_that_arrives_from_outside_the_pass_is_not_kept_either(engine, kw, how):
    """Own review: the state counts were taken at the first non-finite WRITE of a pass, after
    the integrator had already stored a value that came from a set_channel or from a slower
    rate group's earlier tick: Integrator -> Limiter stayed silent again. The watch starts
    where the value first appears and lasts until it is gone."""
    b = _buck()
    g = MixedDomainBlockChain(rate=Rate(T), label_time=True)
    if how == "slower_rate":
        g.add("src", PythonBlock(lambda t: math.inf if abs(t - T_BAD) < T else 0.0), inputs=dict(t="time"),
              output="a", rate=Rate(2 * T))
    g.add("m", p.control.Integrator(1.0), inputs=dict(x="channel:a", dt="dt"), output="i")
    g.add("lim", p.control.Limiter(0.05, 0.9), inputs=dict(x="channel:i"), output="duty")
    obs0 = g.make_step_observer(b)
    g._cxx_chain.set_output("duty", 0.5)
    sw = g._cxx_chain.make_pwm_gate(b.graph.num_switches, [("duty", b.switch_index_of("Q"), T, 0.0)])

    def obs(t, x):
        if how == "set_channel":   # held over one control period, so that a tick reads it
            g._cxx_chain.set_channel("a", math.inf if T_BAD <= t < T_BAD + 1.5 * T else 0.0)
        obs0(t, x)

    loop = ClosedLoop(switch_fn=sw, step_observer=obs, duty_history=[], error_history=[], period=T)
    with pytest.raises(p.NonFiniteControlError) as ei:
        _run(b, loop, engine, kw)
    assert "stored state of block 'm'" in ei.value.drives and ei.value.channel == "a"
