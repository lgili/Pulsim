"""Blocks ported to the control graph against their Python classes
(add-compiled-control-graph, task 5): 10^4 random inputs per block,
compared byte for byte; the Python evaluator and its fallback are gone."""

from __future__ import annotations

import warnings
import zlib

import numpy as np
import pytest

import pulsim as p

N = 10_000


def _rng(seed):
    return np.random.default_rng(seed)


# name -> (block factory, {kwarg: sampler(rng) -> value}, output arity)
def _u(lo, hi):
    return lambda r: float(r.uniform(lo, hi))


def _dt(r):
    return float(r.choice([0.0, 1e-6, 1e-5, 3.3e-4]))


CASES = {
    "Comparator": (lambda: p.Comparator(threshold=0.1, hysteresis=0.4,
                                        output_high=5.0, output_low=-1.0),
                   {"input_value": _u(-1, 1)}),
    "RateLimiter": (lambda: p.RateLimiter(slew_up=1e3, slew_down=3e3),
                    {"target": _u(-2, 2), "dt": _dt}),
    "RateLimiter_inf": (lambda: p.RateLimiter(),
                        {"target": _u(-2, 2), "dt": _dt}),
    "SampleHold": (lambda: p.SampleHold(sample_period=2.5e-5),
                   {"input_value": _u(-1, 1), "t": None}),
    "TransferFunction": (lambda: p.TransferFunction(
                             num=(0.2, 0.3, -0.1), den=(-0.5, 0.06)),
                         {"x": _u(-1, 1)}),
    "TransferFunction_fir": (lambda: p.TransferFunction(num=(0.5, 0.5)),
                             {"x": _u(-1, 1)}),
    "StateMachine_toggle": (lambda: p.StateMachine(mode="toggle",
                                                   high_value=2.0),
                            {"trigger": _u(0, 1)}),
    "StateMachine_level": (lambda: p.StateMachine(mode="level"),
                           {"trigger": _u(0, 1)}),
    "StateMachine_sr": (lambda: p.StateMachine(mode="sr_latch"),
                        {"set_": _u(0, 0.7), "reset_": _u(0, 0.7)}),
    "OpAmp": (lambda: p.OpAmp(gain=1e4, rail_min=-12.0, rail_max=12.0),
              {"in_pos": _u(-1e-3, 1e-3), "in_neg": _u(-1e-3, 1e-3)}),
    "LookupTable1D": (lambda: p.LookupTable1D(xs=(-1.0, 0.0, 0.3, 2.0),
                                              ys=(4.0, -1.0, 0.5, 0.25)),
                      {"x": _u(-1.5, 2.5)}),
    "MathBlock_div": (lambda: p.MathBlock(op="div"),
                      {"a": _u(-3, 3), "b": lambda r: float(
                          r.choice([0.0, r.uniform(-2, 2)]))}),
    "MathBlock_sqrt": (lambda: p.MathBlock(op="sqrt"), {"a": _u(-1, 4)}),
    "MathBlock_mul": (lambda: p.MathBlock(op="mul"),
                      {"a": _u(-3, 3), "b": _u(-3, 3)}),
    "MovingAverageFilter": (lambda: p.MovingAverageFilter(alpha=0.83),
                            {"input_value": _u(-1, 1)}),
    "Differentiator": (lambda: p.Differentiator(alpha=0.35),
                       {"x": _u(-1, 1), "dt": _dt}),
    "Integrator": (lambda: p.Integrator(gain=3.0, output_min=-0.5,
                                        output_max=0.5),
                   {"x": _u(-1, 1), "dt": _dt}),
    "FirstOrderLowPass": (lambda: p.FirstOrderLowPass(tau=1e-3),
                          {"input_value": _u(-1, 1), "dt": _dt}),
    "FirstOrderLowPass_state": (lambda: p.FirstOrderLowPass(tau=1e-3,
                                                            state=0.4),
                                {"input_value": _u(-1, 1), "dt": _dt}),
    "FirstOrderLowPass_tau0": (lambda: p.FirstOrderLowPass(tau=0.0),
                               {"input_value": _u(-1, 1), "dt": _dt}),
    # phase in seconds (the carrier starts at t = +phase); t = k*7.3 us
    # walks every carrier position
    "PwmGenerator": (lambda: p.PwmGenerator(frequency=1e5, phase=2.5e-6),
                     {"duty": _u(-0.1, 1.1), "t": None}),
    "PwmGenerator_f0": (lambda: p.PwmGenerator(frequency=0.0),
                        {"duty": _u(-0.1, 1.1), "t": None}),
    "DelayBlock": (lambda: p.DelayBlock(samples=3, initial_value=0.25),
                   {"x": _u(-1, 1)}),
    "PIController": (lambda: p.PIController(Kp=0.3, Ki=40.0,
                                            output_min=-0.2, output_max=0.7),
                     {"setpoint": _u(-1, 1), "measured": _u(-1, 1),
                      "dt": _dt}),
    "Gain": (lambda: p.Gain(k=-2.7), {"x": _u(-1, 1)}),
    "Subtract": (lambda: p.Subtract(), {"a": _u(-1, 1), "b": _u(-1, 1)}),
    "Limiter": (lambda: p.Limiter(output_min=-0.3, output_max=0.6),
                {"x": _u(-1, 1)}),
    "PIDController": (lambda: p.PIDController(
                          Kp=0.7, Ki=50.0, Kd=1e-3, derivative_alpha=0.2,
                          output_min=-0.4, output_max=0.9),
                      {"setpoint": _u(-1, 1), "measured": _u(-1, 1),
                       "dt": _dt}),
}


def _python(block, kwargs_seq, tuple_out=False):
    out = []
    for kw in kwargs_seq:
        y = block.update(**kw)
        out.append(tuple(y) if tuple_out else float(y))
    return out


def _kernel(block, names, kwargs_seq, outputs="y"):
    """Drive the block through a compiled chain: each input is a channel
    the test sets before the evaluation (t from the time input)."""
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ins = {n: ("time" if n == "t" else f"channel:in_{n}") for n in names}
    ch.add("blk", block, inputs=ins, output=outputs)
    obs = ch.make_step_observer(b, dt=1e-6)
    cxx = ch._cxx_chain
    x = np.zeros(1)
    res = []
    outs = outputs if isinstance(outputs, tuple) else (outputs,)
    for k, kw in enumerate(kwargs_seq):
        for n in names:
            if n != "t":
                cxx.set_channel(f"in_{n}", kw[n])
        obs(kw.get("t", k * 1e-6), x)
        vals = tuple(cxx.get_channel(o) for o in outs)
        res.append(vals if isinstance(outputs, tuple) else vals[0])
    return res


@pytest.mark.parametrize("case", list(CASES))
def test_ported_block_is_bit_identical_to_its_python_class(case):
    make, samplers = CASES[case]
    r = _rng(zlib.crc32(case.encode()))
    seq = []
    for k in range(N):
        kw = {}
        for n, f in samplers.items():
            kw[n] = k * 7.3e-6 if f is None else f(r)
        seq.append(kw)
    want = _python(make(), seq)
    got = _kernel(make(), list(samplers), seq)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


# Multi-output blocks (task 5 / item 1): the kernel add_svm / add_clarke /
# add_park / add_pll are different expressions (Clarke (2a-b-c)/3, SVM
# with 0.866 and 1/v_dc, PLL wrapped to [-pi, pi) from omega = 0); the
# Python classes now map to block_laws.h ports of their own code.
TUPLE_CASES = {
    "SpaceVectorModulator": (lambda: p.SpaceVectorModulator(v_dc=400.0),
                             {"v_alpha": _u(-300, 300),
                              "v_beta": _u(-300, 300)}, 3),
    "SpaceVectorModulator_vdc0": (lambda: p.SpaceVectorModulator(v_dc=0.0),
                                  {"v_alpha": _u(-1, 1),
                                   "v_beta": _u(-1, 1)}, 3),
    "ClarkeTransform": (lambda: p.ClarkeTransform(),
                        {"a": _u(-10, 10), "b": _u(-10, 10),
                         "c": _u(-10, 10)}, 3),
    "InverseClarkeTransform": (lambda: p.InverseClarkeTransform(),
                               {"alpha": _u(-10, 10), "beta": _u(-10, 10),
                                "zero": _u(-1, 1)}, 3),
    "ParkTransform": (lambda: p.ParkTransform(),
                      {"alpha": _u(-10, 10), "beta": _u(-10, 10),
                       "theta": _u(-20, 20)}, 2),
    "InverseParkTransform": (lambda: p.InverseParkTransform(),
                             {"d": _u(-10, 10), "q": _u(-10, 10),
                              "theta": _u(-20, 20)}, 2),
    "PLL": (lambda: p.PLL(f_nominal=50.0, Kp=80.0, Ki=900.0),
            {"v_alpha": _u(-1, 1), "v_beta": _u(-1, 1),
             "dt": lambda r: float(r.uniform(1e-6, 3.3e-4))}, 2),
}


@pytest.mark.parametrize("case", list(TUPLE_CASES))
def test_multi_output_block_is_bit_identical_to_its_python_class(case):
    make, samplers, n_out = TUPLE_CASES[case]
    r = _rng(zlib.crc32(case.encode()))
    seq = [{n: f(r) for n, f in samplers.items()} for _ in range(N)]
    want = _python(make(), seq, tuple_out=True)
    got = _kernel(make(), list(samplers), seq,
                  outputs=tuple(f"y{i}" for i in range(n_out)))
    assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


@pytest.mark.parametrize("vdc", [400.0, 0.0, -5.0])
def test_raw_kernel_clarke_and_svm_are_the_one_law(vdc):
    # G29: the kernel structs (CxxClarkeTransform / CxxSpaceVectorModulator,
    # add_clarke / add_svm) call block_laws.h, so they
    # equal the Python classes bit for bit (before: (2a-b-c)/3, 0.866..,
    # 1/v_dc and duty 0.5 at v_dc <= 0)
    from pulsim import _pulsim as _p
    r = _rng(zlib.crc32(b"raw-clarke-svm"))
    ck, svm = _p.CxxClarkeTransform(), _p.CxxSpaceVectorModulator()
    svm.v_dc = vdc
    cp, sp = p.ClarkeTransform(), p.SpaceVectorModulator(v_dc=vdc)
    got, want = [], []
    for _ in range(N):
        a, b, c, va, vb = (float(r.uniform(-300, 300)) for _ in range(5))
        got += [*ck.update(a, b, c), *svm.update(va, vb)]
        want += [*cp.update(a=a, b=b, c=c), *sp.update(v_alpha=va, v_beta=vb)]
    assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


def test_inverse_clarke_zero_defaults_to_zero_and_pll_takes_3_outputs():
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("ic", p.InverseClarkeTransform(), inputs=dict(alpha=1.0, beta=2.0),
           output=("a", "b", "c"))
    ch.add("pll", p.PLL(), inputs=dict(v_alpha=0.0, v_beta=1.0, dt=1e-4),
           output=("th", "w", "f"))
    obs = ch.make_step_observer(b, dt=1e-6)
    obs(0.0, np.zeros(1))
    want = p.InverseClarkeTransform().update(alpha=1.0, beta=2.0)
    assert (ch.get("a"), ch.get("b"), ch.get("c")) == want
    th, w = p.PLL().update(v_alpha=0.0, v_beta=1.0, dt=1e-4)
    assert (ch.get("th"), ch.get("w")) == (th, w)
    assert ch.get("f") == w / (2.0 * 3.141592653589793)


def test_balanced_three_phase_through_clarke_park_is_constant_dq():
    # a,b,c = A cos(wt + phi - 2pi k/3); Park at theta = wt gives
    # d = A cos(phi), q = A sin(phi) (amplitude-invariant Clarke).
    A, phi, w = 3.0, 0.4, 2 * np.pi * 50
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("cl", p.ClarkeTransform(),
           inputs=dict(a="channel:a", b="channel:b", c="channel:c"),
           output=("al", "be", "z"))
    ch.add("pk", p.ParkTransform(),
           inputs=dict(alpha="channel:al", beta="channel:be",
                       theta="channel:th"), output=("d", "q"))
    obs = ch.make_step_observer(b, dt=1e-6)
    cx = ch._cxx_chain
    for t in np.linspace(0.0, 0.04, 401):
        for k, n in enumerate("abc"):
            cx.set_channel(n, A * np.cos(w * t + phi - 2 * np.pi * k / 3))
        cx.set_channel("th", w * t)
        obs(0.0, np.zeros(1))
        assert abs(ch.get("d") - A * np.cos(phi)) < 1e-12
        assert abs(ch.get("q") - A * np.sin(phi)) < 1e-12
        assert abs(ch.get("z")) < 1e-13


def test_svm_duties_closed_form():
    # Min-max zero sequence: d_x = 0.5 + (u_x - (max+min)/2) / v_dc.
    # alpha = m, beta = 0: u = (m, -m/2, -m/2), zero = m/4.
    def run(va, vb, vdc):
        b = p.CircuitBuilder()
        b.add_resistor("R", "a", "gnd", 1.0)
        ch = p.MixedDomainBlockChain()
        ch.add("s", p.SpaceVectorModulator(v_dc=vdc),
               inputs=dict(v_alpha=va, v_beta=vb), output=("da", "db", "dc"))
        ch.make_step_observer(b, dt=1e-6)(0.0, np.zeros(1))
        return ch.get("da"), ch.get("db"), ch.get("dc")
    assert run(100.0, 0.0, 400.0) == (0.6875, 0.3125, 0.3125)
    assert run(0.0, 0.0, 400.0) == (0.5, 0.5, 0.5)
    assert run(1e4, 0.0, 400.0) == (1.0, 0.0, 0.0)          # clamped
    # on the alpha axis d_a = 0.5 + (3/4) alpha / v_dc reaches 1 at
    # alpha = 2 v_dc / 3 (the hexagon's vertex)
    da, db, dc = run(800.0 / 3.0, 0.0, 400.0)
    assert abs(da - 1.0) < 1e-15 and abs(db) < 1e-15 and abs(dc) < 1e-15


def test_pll_locks_to_a_known_frequency():
    # 50 Hz unit vector, PLL nominal 60 Hz, Kp = 100, Ki = 1000, T = 50 us:
    # the q loop is s^2 + Kp s + Ki (zeta = 1.58, slow pole 10.4 /s, so
    # 1 % settling ~ ln(100)/10.4 = 0.44 s); measured |f - 50| < 1e-3 Hz
    # and |theta error| < 1e-3 rad after 1 s.
    f, T = 50.0, 5e-5
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("pll", p.PLL(), inputs=dict(v_alpha="channel:va",
                                       v_beta="channel:vb", dt=T),
           output=("th", "w", "f"))
    obs = ch.make_step_observer(b, dt=1e-6)
    cx = ch._cxx_chain
    n = int(1.0 / T)
    for k in range(n):
        t = k * T
        cx.set_channel("va", np.cos(2 * np.pi * f * t))
        cx.set_channel("vb", np.sin(2 * np.pi * f * t))
        obs(0.0, np.zeros(1))
    t_next = n * T   # theta_hat is the estimate one step ahead
    err = (ch.get("th") - 2 * np.pi * f * t_next + np.pi) % (2 * np.pi) - np.pi
    assert abs(ch.get("f") - f) < 1e-3
    assert abs(err) < 1e-3


def test_sum_with_weights_and_a_tuple_of_inputs():
    r = _rng(3)
    seq = [{"a": r.uniform(-1, 1), "b": r.uniform(-1, 1),
            "c": r.uniform(-1, 1)} for _ in range(N)]
    blk = p.Sum(weights=(0.3, -1.7, 2.1))
    want = [blk.update(inputs=(kw["a"], kw["b"], kw["c"])) for kw in seq]
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("s", p.Sum(weights=(0.3, -1.7, 2.1)),
           inputs=dict(inputs=("channel:a", "channel:b", "channel:c")),
           output="y")
    obs = ch.make_step_observer(b, dt=1e-6)
    got = []
    for kw in seq:
        for n in "abc":
            ch._cxx_chain.set_channel(n, kw[n])
        obs(0.0, np.zeros(1))
        got.append(ch._cxx_chain.get_channel("y"))
    assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


def test_sum_weights_must_match_its_inputs():
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    # 2.0 silently ignored a third input c (w2 = 0); now a build error.
    ch.add("s", p.Sum(), inputs=dict(a=1.0, b=2.0, c=3.0), output="y")
    with pytest.raises(p.ControlGraphBuildError, match="2 weights but 3"):
        ch.make_step_observer(b, dt=1e-6)


def test_signal_mux_and_demux():
    r = _rng(5)
    seq = [{"selector": float(r.uniform(-1.5, 4.5)),
            "v": [float(r.uniform(-1, 1)) for _ in range(3)]}
           for _ in range(N)]
    mux = p.SignalMux()
    want = [mux.update(selector=kw["selector"], inputs=tuple(kw["v"]))
            for kw in seq]
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("m", p.SignalMux(),
           inputs=dict(selector="channel:sel",
                       inputs=("channel:v0", "channel:v1", "channel:v2")),
           output="y")
    ch.add("d", p.SignalDemux(n_outputs=2), inputs=dict(x="channel:y"),
           output=("y0", "y1"))
    obs = ch.make_step_observer(b, dt=1e-6)
    cx = ch._cxx_chain
    got, fan = [], []
    for kw in seq:
        cx.set_channel("sel", kw["selector"])
        for i, v in enumerate(kw["v"]):
            cx.set_channel(f"v{i}", v)
        obs(0.0, np.zeros(1))
        got.append(cx.get_channel("y"))
        fan.append((cx.get_channel("y0"), cx.get_channel("y1")))
    assert np.asarray(got).tobytes() == np.asarray(want).tobytes()
    assert all(a == b == g for (a, b), g in zip(fan, got))


def test_initial_block_state_reaches_the_kernel():
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("pi", p.PIController(Kp=0.0, Ki=1.0, integrator_state=0.25),
           inputs=dict(setpoint=0.0, measured=0.0, dt="dt"), output="u")
    ch.add("cmp", p.Comparator(state=True),
           inputs=dict(input_value=0.0), output="c")
    obs = ch.make_step_observer(b, dt=1e-6)
    obs(0.0, np.zeros(1))
    assert ch.get("u") == 0.25 and ch.get("c") == 1.0


def test_an_unknown_block_kind_is_a_build_error_naming_python_block():
    class Doubler:
        def update(self, *, x):
            return 2 * x

    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("d", Doubler(), inputs=dict(x=1.0), output="y")
    with pytest.raises(p.ControlGraphBuildError, match="PythonBlock"):
        ch.make_step_observer(b, dt=1e-6)


def test_python_block_runs_a_callable_in_the_graph():
    class Doubler:
        def update(self, *, x):
            return 2 * x

    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("g", p.Gain(k=3.0), inputs=dict(x=1.0), output="u")
    ch.add("d", p.PythonBlock(Doubler()), inputs=dict(x="channel:u"),
           output="y")
    ch.add("split", p.PythonBlock(lambda x: (x, -x)),
           inputs=dict(x="channel:y"), output=("p", "n"))
    obs = ch.make_step_observer(b, dt=1e-6)
    obs(0.0, np.zeros(1))
    assert (ch.get("y"), ch.get("p"), ch.get("n")) == (6.0, 6.0, -6.0)


def test_use_kernel_false_is_a_deprecation_error_naming_the_replacement():
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("g", p.Gain(k=2.0), inputs=dict(x=1.0), output="y")
    with pytest.raises(DeprecationWarning, match="record_channel.*PythonBlock"):
        ch.make_step_observer(b, dt=1e-6, use_kernel=False)


def test_channels_registered_before_the_build_are_recorded():
    # 2.0 dropped a record_channel made before make_step_observer on the
    # kernel path (the converter notebooks used use_kernel=False for it).
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain()
    ch.add("g", p.Gain(k=2.0), inputs=dict(x=1.0), output="y")
    ch.record_channel("y")
    obs = ch.make_step_observer(b, dt=1e-6)
    for k in range(3):
        obs(k * 1e-6, np.zeros(1))
    assert list(ch.get_channel_history("y")) == [2.0, 2.0, 2.0]


def test_comparator_hysteresis_is_python_exact_at_the_band_edge():
    # threshold + half band exactly: Python keeps LOW (strict >).
    blk = p.Comparator(threshold=0.5, hysteresis=0.2)
    assert _kernel(blk, ["input_value"], [{"input_value": 0.6}]) == [0.0]


@pytest.mark.parametrize("engine,kw", [("pwl", {"dt": 1e-7}),
                                       ("trbdf2", {})])
def test_python_calls_per_run_are_the_python_blocks_evaluations(engine, kw):
    """Counter gate (task 9.1): a 10 kHz group over 2 ms ticks 20 times
    on either engine (one evaluation per tick, also at dt = 0.1 us); a
    graph with no PythonBlock makes no Python call during the run, and
    one PythonBlock adds exactly one call per tick."""
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_control_graph_characterisation import PyCallsDuringRun
    for with_py in (False, True):
        b = p.CircuitBuilder()
        b.add_voltage_source("V1", "in", "gnd", 1.0)
        b.add_resistor("R", "in", "out", 1e3)
        b.add_capacitor("C", "out", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain(rate=p.Rate(1e-4))
        ch.add("g", p.Gain(k=2.0), inputs=dict(x="out"), output="u")
        ch.add("i", p.Integrator(), inputs=dict(x="channel:u", dt="dt"),
               output="y")
        calls = []
        if with_py:
            ch.add("py", p.PythonBlock(lambda y: calls.append(y) or y),
                   inputs=dict(y="channel:y"), output="z")
        # A driven source: its b_extra and next_jump_after run in C++.
        b.add_resistor("Rd", "drv", "gnd", 1e3)
        ch.drive_source(b, "y", ("v", "drv", "gnd"))
        obs = ch.make_step_observer(b)
        with PyCallsDuringRun() as c:
            p.simulate(b, 2e-3, engine=engine, step_observer=obs, **kw)
        n_blocks = 3 if with_py else 2
        assert ch.tick_counts == [20]
        assert ch._cxx_chain.n_block_evals == 20 * n_blocks
        assert len(calls) == (20 if with_py else 0)
        assert (c.n > 0) == with_py, (engine, with_py, c.n)


def _rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "in", "gnd", 1.0)
    b.add_resistor("R", "in", "out", 1e3)
    b.add_capacitor("C", "out", "gnd", 1e-6)
    return b


def test_a_reused_observer_restarts_its_tick_grid():
    # Before: the second simulate() saw tick instants from the first run
    # (k = 20 at t >= 2 ms) and never ticked again.
    b = _rc()
    ch = p.MixedDomainBlockChain(rate=p.Rate(1e-4))
    ch.add("g", p.Gain(k=2.0), inputs=dict(x="out"), output="u")
    obs = ch.make_step_observer(b)
    for _ in range(2):
        p.simulate(b, 2e-3, engine="pwl", dt=1e-6, step_observer=obs)
    assert ch.tick_counts == [40]


@pytest.mark.parametrize("tick", [
    "label",
    None,
], ids=["label", "default"])
def test_a_rate_period_below_the_fixed_step_is_refused(tick):
    b = _rc()
    ch = p.MixedDomainBlockChain(rate=p.Rate(5e-8))
    ch.add("i", p.Integrator(), inputs=dict(x="out", dt="dt"), output="y")
    kw = {"control_tick": tick} if tick else {}
    with pytest.raises(p.ControlGraphBuildError, match="shorter than the fixed"):
        p.simulate(b, 1e-5, engine="pwl", dt=1e-7,
                   step_observer=ch.make_step_observer(b), **kw)


def test_a_pwm_inheriting_a_controller_rate_is_refused():
    def chain(pwm_rate):
        ch = p.MixedDomainBlockChain(rate=p.Rate(1e-4))
        ch.add("pi", p.PIController(Kp=0.1, Ki=10.0),
               inputs=dict(setpoint=1.0, measured="out", dt="dt"),
               output="d")
        ch.add("pwm", p.PwmGenerator(frequency=1e5),
               inputs=dict(duty="channel:d", t="time"), output="g",
               rate=pwm_rate)
        return ch
    b = _rc()
    with pytest.raises(p.ControlGraphBuildError, match="PwmGenerator 'pwm'"):
        chain(None).make_step_observer(b)
    chain(p.Rate(1e-7)).make_step_observer(b)   # its own rate: fine


def test_controller_period_with_a_rated_chain_is_refused():
    b = _rc()
    ch = p.MixedDomainBlockChain(rate=p.Rate(1e-4))
    ch.add("g", p.Gain(k=2.0), inputs=dict(x="out"), output="u")
    with pytest.raises(ValueError, match="Drop controller_period"):
        p.simulate(b, 1e-3, engine="pwl", dt=1e-6, controller_period=1e-4,
                   step_observer=ch.make_step_observer(b))


@pytest.mark.parametrize("delay,on", [(0.0, True), ("one_sample", False)])
def test_a_switch_gate_honours_compute_delay(delay, on):
    # The gate is a circuit sink: a one_sample group's output reaches it
    # at the next tick; the signal itself is current.
    b = _rc()
    ch = p.MixedDomainBlockChain(rate=p.Rate(1e-4, compute_delay=delay))
    ch.add("g", p.Gain(k=1.0), inputs=dict(x=1.0), output="gate")
    obs = ch.make_step_observer(b)
    sw = ch.make_pwm_switch_fn("gate", num_switches=1)
    obs(0.0, np.zeros(3))
    assert ch.get("gate") == 1.0
    assert sw(0.0).get(0) is on


def test_runtime_faults_are_value_errors():
    b = _rc()
    ch = p.MixedDomainBlockChain()
    ch.add("m", p.SignalMux(),
           inputs=dict(selector="channel:sel", inputs=(1.0, 2.0)), output="y")
    obs = ch.make_step_observer(b, dt=1e-6)
    ch._cxx_chain.set_channel("sel", float("nan"))
    with pytest.raises(ValueError, match="selector is not finite"):
        obs(0.0, np.zeros(3))   # Python's int(nan) raises too
    ch = p.MixedDomainBlockChain()
    ch.add("py", p.PythonBlock(lambda: (1.0, 2.0, 3.0)), inputs={},
           output=("a", "b"))
    obs = ch.make_step_observer(b, dt=1e-6)
    with pytest.raises(ValueError, match="3 values for 2 outputs") as e:
        obs(0.0, np.zeros(3))
    assert not isinstance(e.value, p.ControlGraphBuildError)


@pytest.mark.parametrize("engine,rated", [("pwl", False), ("pwl", True), ("trbdf2", True)])
def test_sample_hold_takes_every_sample_on_the_grid(engine, rated):
    """13.29: sample k at the first step at or after k*P. Re-anchored on the step that fired,
    ten 1e-6 steps measuring just under 1e-5 lost a sample about every other period (94149 of
    1e5 periods, the last 58.5 ms late). Now one sample per period, each within a step of
    k*P, and the Python class takes the same samples."""
    n, dt, period = 3000, 1e-6, 1e-5
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain(rate=p.Rate(dt)) if rated else p.MixedDomainBlockChain()
    ch.add("sh", p.SampleHold(sample_period=period), inputs=dict(input_value="time", t="time"),
           output="sh")
    ch.record_channel("sh", n * 12)
    kw = dict(dt=dt) if engine == "pwl" else {}
    obs = ch.make_step_observer(b, **({"dt": dt} if engine == "pwl" else {}))
    p.simulate(b, n * period, engine=engine, step_observer=obs, **kw)
    s = np.unique(np.asarray(ch.get_channel_history("sh")))   # the sample instants
    k = np.arange(len(s))
    assert len(s) in (n, n + 1)        # k = 0 .. n-1, and k = n if the last step lands on n*P
    lag = s - k * period
    assert lag.min() >= -1e-9 * period and lag.max() < dt, (lag.min(), lag.max())
    py = p.SampleHold(sample_period=period)
    ts = np.arange(0, 12 * n + 1) * (period / 12)
    ys = np.unique([py.update(input_value=t, t=t) for t in ts])
    assert len(ys) == n + 1 and np.all(np.abs(ys - np.arange(n + 1) * period) < period / 12)


# A 3.1.0 snapshot (`final_snapshot` pickled by pulsim 3.1.0) of the graph below after
# 50.5 us on pwl at dt = 1 us: its SampleHold held (period, value, last sample time).
_SNAP_310_SAMPLE_HOLD = (
    "gASVlQIAAAAAAACMDnB1bHNpbS5fcHVsc2ltlIwOU29sdmVyU25hcHNob3SUk5QpgZQojA5Tb2x2ZXJTbmFwc2hv"
    "dJRLBUc/Cjbi6xxDLIwWbnVtcHkuX2NvcmUubXVsdGlhcnJheZSMDF9yZWNvbnN0cnVjdJSTlIwFbnVtcHmUjAdu"
    "ZGFycmF5lJOUSwCFlEMBYpSHlFKUKEsBSwOFlGgIjAVkdHlwZZSTlIwCZjiUiYiHlFKUKEsDjAE8lE5OTkr/////"
    "Sv////9LAHSUYolDGAEAAAAAAPA/AAAAAAAA8D8AAAAAAACwvJR0lGJdlChHP/AAAAAAAABHPKcAAAAAAABlXZQo"
    "SwFLAEsASwBLAEsASwBligliKf5rIPMA6ABdlF2USwCITowScHVsc2ltLmNvbnRyb2xsZXJzlEsBXZRCHwEAAAEA"
    "AABDR1NQAQAAAAAAAAACAAAAAAAAAHNo8WjjiLX45D6iJvp8lBEHP6Im+nyUEQc/AQAAAAAAAACiJvp8lBEHPwAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMgAAAAAAAAAyAAAAAAAAADMAAAAAAAAAAgAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAA8P8AAAAAAAAAAAAyAAAAAAAAADIAAAAAAAAAAAAAAAAA8P8AAAAAAAAAwDsBAAAA"
    "AAAAAKIm+nyUEQc/LEMc6+I2Cj8AAAAAAAAAAI3ttaD3xrA+AgAAAAAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAlF2UhpRhh5QoRwAAAAAAAAAASzJHPrDG96C17Y2JdJROXZRHPrDG96C17Y1h"
    "XZRLMmFdlE50lGIu"
)


def test_a_3_1_0_sample_hold_snapshot_loads_by_migration():
    """Review 2026-12-11p M2: the SampleHold's state became (held value, t_0, k), and a
    3.1.0 snapshot was refused as "the state of other controllers than this run's". It is
    now read in the 3.1.0 layout and migrated: t_0 = the last sample time, k = 1. 3.1.0's
    law had drifted to its last sample at 44 us (input = time), so the resumed run samples at
    54, 64, ..., 94 us and holds 9.4e-5 at 0.1 ms."""
    import base64
    import pickle

    dt = 1e-6
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "b", 1.0)
    b.add_capacitor("C", "b", "gnd", 1e-6)
    ch = p.MixedDomainBlockChain(rate=p.Rate(dt))
    ch.add("sh", p.SampleHold(sample_period=1e-5), inputs=dict(input_value="time", t="time"),
           output="sh")
    obs = ch.make_step_observer(b)
    snap = pickle.loads(base64.b64decode("".join(_SNAP_310_SAMPLE_HOLD)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.simulate(b, 1e-4, engine="pwl", dt=dt, step_observer=obs, t_start=snap.t,
                   resume_from=snap)
    assert ch._cxx_chain.get_channel("sh") == pytest.approx(9.4e-5, rel=1e-9)


def test_a_3_1_0_pickle_of_the_python_sample_hold_migrates():
    """pulsim.control.SampleHold pickled by 3.1.0 held `_last_sample_t`: it unpickles to
    t_0 = that time and k = 1, so it samples one period after its last sample. The bytes
    are a real 3.1.0 pickle (made on the 3.1.0 build: period 1e-5, called at k * 1e-6 for
    k = 0..55, so its last sample was taken at 55 us and holds 55)."""
    import pickle

    old = (b"\x80\x04\x95m\x00\x00\x00\x00\x00\x00\x00\x8c\x0epulsim.control\x94\x8c\n"
           b"SampleHold\x94\x93\x94)\x81\x94}\x94(\x8c\rsample_period\x94G>\xe4\xf8\xb5\x88"
           b"\xe3h\xf1\x8c\x05state\x94G@K\x80\x00\x00\x00\x00\x00\x8c\x0e_last_sample_t\x94"
           b"G?\x0c\xd5\xf9\x9c8\xb0Jub.")
    sh = pickle.loads(old)
    assert (sh._t0, sh._k, sh.state) == (5.4999999999999995e-05, 1.0, 55.0)
    got = [(k, sh.update(input_value=float(k), t=k * 1e-6)) for k in range(56, 86)]
    changes = [k for (k, v), (_, v0) in zip(got[1:], got) if v != v0]
    assert got[0][1] == 55.0 and changes == [65, 75, 85], changes


def test_an_integrator_with_output_min_above_output_max_is_refused():
    """Review 2026-12-11p L1: with output_min > output_max the Python class and the C++
    block returned output_min without a word. All three implementations refuse it now."""
    with pytest.raises(ValueError, match="output_min"):
        p.control.Integrator(output_min=1.0, output_max=-1.0).update(x=0.0, dt=1e-6)
    cxx = p._pulsim.CxxIntegrator()
    cxx.output_min, cxx.output_max = 1.0, -1.0
    with pytest.raises(ValueError, match="output_min"):
        cxx.update(0.0, 1e-6)
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain(rate=p.Rate(1e-6))
    ch.add("i", p.control.Integrator(output_min=1.0, output_max=-1.0),
           inputs=dict(x="time", dt="dt"), output="y")
    with pytest.raises(Exception, match="output_min"):
        p.simulate(b, 1e-5, engine="pwl", dt=1e-6, step_observer=ch.make_step_observer(b))


def test_a_sample_hold_fed_an_accumulated_time_samples_on_the_grid():
    """Review 2026-12-11p L3: a user's own loop feeding t += dt drifts from n*dt by up to half
    an ulp per call, past the 64-ulp slack: over 1e5 steps of 1e-6 s at a 1e-5 s period,
    1219 of 10001 samples came one step late. The slack now adds half an ulp per call since
    the anchor: the same samples as the product time n*dt."""
    dt, T, N = 1e-6, 1e-5, 100_000

    def taken(accumulate):
        sh = p.control.SampleHold(sample_period=T)
        t, out = 0.0, []
        for n in range(N + 1):
            if sh.update(input_value=float(n), t=t if accumulate else n * dt) == float(n):
                out.append(n)
            t += dt
        return out

    exact = taken(False)
    assert len(exact) == N // 10 + 1
    assert taken(True) == exact


@pytest.mark.parametrize("t0", [1.0, 1000.0])
@pytest.mark.parametrize("engine", ["pwl", "trbdf2", "dsed", "class"])
def test_no_sample_hold_sample_comes_early_from_a_large_start_time(engine, t0):
    """Review 2026-12-11u M1: the accumulated-time slack (half an ulp of |t| per call) grew
    with n |t| for callers passing exact times too: pwl from t = 1000 s at 1 ns steps took
    2113 of 3000 samples up to 3 steps early, the class from 1 s after 8.9e6 calls. The
    drift term is now capped at 1/1024 of the mean call spacing. Every sample (its held value
    is the call's time) lands on a due time t0 + k*T to within the ulp of t (2.3e-13 s at
    1000 s, 2.3e-5 of T), never a step (0.1 T) early or late. pwl from t = 1 s at 1 ns was also
    refused ("Rate period shorter than the fixed solver step": the inferred step read 1 ulp
    long)."""
    dt, T, n = 1e-9, 1e-8, 12000   # the old slack read its first early sample at ~8900 calls
    if engine == "class":
        sh = p.control.SampleHold(sample_period=T)
        s = np.unique([sh.update(input_value=t0 + m * dt, t=t0 + m * dt) for m in range(3 * n)])
    else:
        b = p.CircuitBuilder()
        b.add_voltage_source("V", "a", "gnd", 1.0)
        b.add_resistor("R", "a", "b", 1.0)
        b.add_capacitor("C", "b", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain(rate=p.Rate(dt))
        ch.add("sh", p.SampleHold(sample_period=T), inputs=dict(input_value="time", t="time"),
               output="sh")
        ch.record_channel("sh", 2 * n + 10)
        kw = dict(dt=dt) if engine == "pwl" else {}
        obs = ch.make_step_observer(b, **kw)
        if engine == "dsed":   # it runs the gate from 0: no controller at a later start
            with pytest.raises(p.UnsupportedError, match="t_start"):
                p.simulate(b, t0 + n * dt, engine=engine, t_start=t0, step_observer=obs)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p.simulate(b, t0 + n * dt, engine=engine, t_start=t0, step_observer=obs, **kw)
        s = np.unique(np.asarray(ch.get_channel_history("sh")))
    k = (s - t0) / T
    assert len(s) >= n * dt / T and np.all(np.abs(k - np.round(k)) < 1e-3), (len(s), np.max(np.abs(k - np.round(k))))
    assert np.all(np.diff(np.round(k)) == 1)
