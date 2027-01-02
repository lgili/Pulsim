"""add_c_block output wires that drive switches (3.1.0).

``("gate", switch)``: the switch is ON while the output is > 0.5, edges at
the block's steps. ``("duty", switch, freq[, phase])``: the output is the
duty of a carrier whose edges the engines land. The oracle is the mean of
a resistive load behind each switch: V_in * (ON fraction).
"""

from __future__ import annotations

import functools
import math
import warnings

import pytest

import pulsim as p

VIN, T_END = 10.0, 2e-3
# Per block step (50 us): S1 by duty 0.3 of a 10 kHz carrier; S2 ON two
# steps, OFF two (50 % at 5 kHz, a counter in *state); a 5 V reference.
CODE = """
long n = (long)(size_t)*state; *state = (void*)(size_t)(n + 1);
out[0] = 0.3;
out[1] = (n % 4) < 2;
out[2] = 0.5 * in[0];
"""
WIRES = [("duty", "S1", 10e3), ("gate", "S2"), ("v", "r", "gnd")]


def _circuit():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", VIN)
    b.add_switch("S1", "in", "a", 1e8, 1e-12)
    b.add_resistor("R1", "a", "gnd", 10.0)
    b.add_switch("S2", "in", "c", 1e8, 1e-12)
    b.add_resistor("R2", "c", "gnd", 10.0)
    b.add_resistor("R3", "r", "gnd", 1e3)
    return b


def _with_block(**kw):
    b = _circuit()
    kw = {"code": CODE, **kw}
    h = p.add_c_block(b, inputs=[("v", "in")], outputs=WIRES, dt=50e-6, **kw)
    return b, h


def _means(res):
    return res.avg("v(a)"), res.avg("v(c)"), float(res.v("r")[-1])


@pytest.mark.parametrize("engine, kw", [("pwl", dict(dt=1e-6)),
                                        ("trbdf2", {})])
def test_one_block_drives_a_pwm_switch_a_gated_switch_and_a_source(engine, kw):
    # no switch_fn: the block is the circuit's only driver, on both engines
    b, h = _with_block()
    res = p.simulate(b, T_END, engine=engine, **kw)
    a, c, r = _means(res)
    assert a == pytest.approx(0.3 * VIN, rel=1e-4)
    assert c == pytest.approx(0.5 * VIN, rel=1e-4)
    assert r == pytest.approx(0.5 * VIN, rel=1e-9)
    assert h.n_fires == 40
    if engine == "trbdf2":      # 20 carrier periods * 2 + 20 gate edges
        assert res.stats.n_gate_events == 60


def test_a_second_run_starts_the_block_over():
    b, _ = _with_block()
    first = _means(p.simulate(b, T_END, dt=1e-6))
    assert _means(p.simulate(b, T_END, dt=1e-6)) == first


def test_a_circuit_from_build_keeps_the_gates():
    b, _ = _with_block()
    a, c, _r = _means(p.simulate(b.build(), T_END, dt=1e-6))
    assert (a, c) == pytest.approx((0.3 * VIN, 0.5 * VIN), rel=1e-4)


def test_a_python_step_drives_a_gate_too():
    b = _circuit()

    def step(t, dt, inp, out, state):
        state["n"] = state.get("n", -1) + 1
        out[0] = 1.0 if state["n"] % 4 == 0 else 0.0     # 25 %
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        p.add_c_block(b, inputs=[], outputs=[("gate", "S1")], dt=50e-6,
                      fn=step)
    res = p.simulate(b, T_END, dt=1e-6)
    assert res.avg("v(a)") == pytest.approx(0.25 * VIN, rel=1e-4)
    assert res.avg("v(c)") == pytest.approx(0.0, abs=1e-6)   # S2: no driver


def test_the_callers_switch_fn_keeps_its_own_switches():
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3)], dt=50e-6,
                  code="out[0] = 0.3;")
    sf = p.make_pwm_switch_fn(20e3, 0.6, num_switches=2,
                              switch_idx=int(b.switch_index_of("S2")))
    res = p.simulate(b, T_END, dt=1e-6, switch_fn=sf)
    assert res.avg("v(a)") == pytest.approx(0.3 * VIN, rel=1e-4)
    assert res.avg("v(c)") == pytest.approx(0.6 * VIN, rel=1e-4)


def test_the_phase_shifts_the_carrier():
    # same duty, carrier delayed by a quarter period: S1 is OFF at t = 0
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3, 25e-6)],
                  dt=50e-6, code="out[0] = 0.3;")
    res = p.simulate(b, T_END, dt=1e-6)
    v = res.v("a")
    assert v[10] == pytest.approx(0.0, abs=1e-6)        # t = 10 us
    assert v[40] == pytest.approx(VIN, rel=1e-6)        # t = 40 us
    assert res.avg("v(a)") == pytest.approx(0.3 * VIN, rel=1e-2)


def test_a_resumed_run_continues_the_gates():
    def build():
        b = _circuit()

        def step(t, dt, inp, out, state):
            state["n"] = state.get("n", -1) + 1
            out[0] = 0.2 + 0.05 * (state["n"] % 7)       # a moving duty
            out[1] = 1.0 if state["n"] % 3 == 0 else 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            p.add_c_block(b, inputs=[], dt=50e-6, fn=step,
                          outputs=[("duty", "S1", 20e3), ("gate", "S2")])
        return b
    b = build()        # one builder: every run without resume_from starts over
    whole = p.simulate(b, T_END, dt=5e-7)
    first = p.simulate(b, T_END / 2, dt=5e-7)
    second = p.simulate(b, T_END, dt=5e-7, resume_from=first.final_snapshot)
    n = len(second.times)
    for node in ("a", "c"):
        assert list(second.v(node)) == list(whole.v(node)[-n:])
    assert 0.0 < whole.avg("v(a)") < VIN       # the leg did switch


def test_yaml_wires():
    b = _circuit()
    p.wire_c_blocks_from_yaml(b, [{
        "name": "mod", "inputs": [], "dt": 50e-6, "lang": "c",
        "outputs": [["duty", "S1", 10e3], ["gate", "S2"]],
        "code": "out[0] = 0.3; out[1] = 1.0;"}])
    res = p.simulate(b, T_END, dt=1e-6)
    assert res.avg("v(a)") == pytest.approx(0.3 * VIN, rel=1e-4)
    assert res.avg("v(c)") == pytest.approx(VIN, rel=1e-4)


@pytest.mark.parametrize("wire, text", [
    (("gate", "nope"), "not a controlled switch"),
    (("gate", "R1"), "not a controlled switch"),
    (("gate",), "a switch output wire is"),
    (("duty", "S1"), "a switch output wire is"),
    (("duty", "S1", 0.0), "carrier frequency"),
    (("duty", "S1", float("nan")), "carrier frequency"),
])
def test_a_bad_switch_wire_is_refused_by_name(wire, text):
    b = _circuit()
    with pytest.raises(ValueError, match=text):
        p.add_c_block(b, inputs=[], outputs=[wire], dt=50e-6,
                      code="out[0] = 1.0;")
    assert not getattr(b, "_c_blocks", None)


def _names(b):
    g = b.graph
    return [g.branch_name(i) for i in range(g.num_branches)]


@pytest.mark.parametrize("wires, text", [
    ([("v", "r", "gnd"), ("gate", "nope")], "not a controlled switch"),
    ([("v", "r", "gnd"), ("gate", "D1")], "a diode has no gate"),
    ([("v", "r", "gnd"), ("duty", "S1", 1e4), ("gate", "S1")],
     "two output wires drive switch 'S1'"),
    ([("v", "r", "gnd"), ("x", "r", "gnd")], "is not"),
])
def test_a_refused_block_leaves_the_builder_as_it_was(wires, text):
    b = _circuit()
    b.add_diode("D1", "gnd", "a", 1e3, 1e-9)
    before = _names(b)
    with pytest.raises(ValueError, match=text):
        p.add_c_block(b, inputs=[], outputs=wires, dt=50e-6,
                      code="out[0] = 1.0;")
    assert _names(b) == before          # no source left behind
    p.add_c_block(b, inputs=[], outputs=[("v", "r", "gnd"), ("gate", "S1")],
                  dt=50e-6, code="out[0] = 2.0; out[1] = 1.0;")
    assert p.simulate(b, 1e-4, dt=1e-6).v("r")[-1] == pytest.approx(2.0)


def test_a_second_block_cannot_take_a_driven_switch():
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 1e4)], dt=50e-6,
                  code="out[0] = 0.3;", name="A")
    with pytest.raises(ValueError, match=r"already driven by C block .A. \(#0\) output 0"):
        p.add_c_block(b, inputs=[], outputs=[("gate", "S1")], dt=1e-4,
                      code="out[0] = 1.0;", name="B")


def test_two_blocks_at_their_own_rates():
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3)], dt=50e-6,
                  code="out[0] = 0.3;", name="A")
    h = p.add_c_block(b, inputs=[], outputs=[("gate", "S2")], dt=20e-6,
                      name="B", code="""
        long n = (long)(size_t)*state; *state = (void*)(size_t)(n + 1);
        out[0] = (n % 5) < 2;""")
    res = p.simulate(b, T_END, dt=1e-6)
    assert res.avg("v(a)") == pytest.approx(0.3 * VIN, rel=1e-4)
    assert res.avg("v(c)") == pytest.approx(0.4 * VIN, rel=1e-4)
    assert h.n_fires == 100


def test_the_variable_step_engine_lands_the_edges():
    # duty 0.3 of a 100 us carrier: OFF edges at 30 us + k * 100 us, each a
    # stored instant; the gate of S2 moves at the block steps 100 us apart
    b, _ = _with_block()
    res = p.simulate(b, T_END, engine="trbdf2")
    t, va, vc = res.times, res.v("a"), res.v("c")
    falls = [t[i] for i in range(1, len(t)) if va[i - 1] > 5.0 > va[i]]
    assert len(falls) == 20
    assert falls == pytest.approx([30e-6 + k * 100e-6 for k in range(20)],
                                  abs=1e-7)
    s2 = [t[i] for i in range(1, len(t)) if vc[i - 1] > 5.0 > vc[i]]
    assert s2 == pytest.approx([100e-6 + k * 200e-6 for k in range(10)],
                               abs=1e-7)


@pytest.mark.parametrize("engine, kw", [("pwl", dict(dt=1e-6)),
                                        ("trbdf2", {})])
@pytest.mark.parametrize("name", ["S1.duty", "R1.R"])
def test_sensitivities_are_refused_by_name(engine, kw, name):
    # the block's duty is no parameter of the run (the probe of the gate's
    # period never ended: the block does not tick there)
    b, _ = _with_block()
    with pytest.raises(p.UnsupportedError) as ei:
        p.simulate(b, T_END, engine=engine, sensitivities=[name], **kw)
    assert ei.value.feature in ("sensitivities", "c_blocks")


def test_the_exact_engine_still_refuses_the_block():
    b, _ = _with_block()
    with pytest.raises(p.UnsupportedError) as ei:
        p.simulate(b, T_END, engine="dsed")
    assert ei.value.feature == "c_blocks"


# ---- update-c-block-wire-validation -----------------------------------------

def _held_pi(b, switch):
    """A bind_pi_to_switch loop whose duty is pinned at 0.6 by its limits."""
    pi = p.PIController(Kp=0.0, Ki=0.0, output_min=0.6, output_max=0.6)
    return p.control.bind_pi_to_switch(b, pi=pi, measured="a", setpoint=5.0,
                                       switch=switch, freq=10e3)


@pytest.mark.parametrize("engine, kw", [("pwl", dict(dt=1e-6)),
                                        ("trbdf2", {})])
@pytest.mark.parametrize("form", ["closed_loops", "switch_fn"])
def test_a_closed_loop_on_a_block_driven_switch_is_refused(engine, kw, form):
    # before: the two gates were OR-ed, S1 ran at the loop's 60 % and the
    # block's 30 % was lost without a word
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3)], dt=50e-6,
                  code="out[0] = 0.3;", name="MOD")
    loop = _held_pi(b, "S1")
    run = (dict(closed_loops=[loop]) if form == "closed_loops" else
           dict(switch_fn=loop.switch_fn, step_observer=loop.step_observer))
    with pytest.raises(ValueError, match=r"switch 'S1' is driven by C block "
                       r"'MOD' \(#0\) output 0 and by .*bind_pi_to_switch"):
        p.simulate(b, T_END, engine=engine, **run, **kw)


def test_a_control_graph_gate_on_a_block_driven_switch_is_refused():
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("gate", "S2")], dt=50e-6,
                  code="out[0] = 1.0;", name="EN")
    ch = p.MixedDomainBlockChain(rate=p.Rate(50e-6))
    ch.add("k", p.Gain(k=1.0), inputs=dict(x="node:in"), output="on")
    obs = ch.make_step_observer(b)
    gate = ch.gate(b, {"on": "S2"})
    with pytest.raises(ValueError, match=r"switch 'S2' is driven by C block "
                       r"'EN' \(#0\) output 0 and by switch_fn "
                       r"\(MixedDomainBlockChain.gate\)"):
        p.simulate(b, T_END, dt=1e-6, switch_fn=gate, step_observer=obs)


def test_a_closed_loop_on_another_switch_runs_beside_the_block():
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3)], dt=50e-6,
                  code="out[0] = 0.3;")
    res = p.simulate(b, T_END, dt=1e-6, closed_loops=[_held_pi(b, "S2")])
    assert res.avg("v(a)") == pytest.approx(0.3 * VIN, rel=1e-4)
    assert res.avg("v(c)") == pytest.approx(0.6 * VIN, rel=1e-4)


def test_a_plain_switch_fn_on_a_block_driven_switch_is_or_ed():
    # documented: a switch both set is ON when either says ON. Block ON in
    # [0, 30) us, switch_fn ON in [50, 110) us of each 100 us: 80 % in all
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3)], dt=50e-6,
                  code="out[0] = 0.3;")
    sf = p.make_pwm_switch_fn(10e3, 0.6, num_switches=2, phase=50e-6,
                              switch_idx=int(b.switch_index_of("S1")))
    res = p.simulate(b, T_END, dt=1e-6, switch_fn=sf)
    assert res.avg("v(a)") == pytest.approx(0.8 * VIN, rel=1e-4)


@pytest.mark.parametrize("wire", [("gate", 0), ("gate", 1), ("gate", True),
                                  ("gate", 0.0), ("duty", 0, 10e3)])
def test_a_switch_index_is_refused_with_a_name_hint(wire):
    b = _circuit()
    with pytest.raises(ValueError, match=r"outputs\[0\] .*give the switch by "
                       "name"):
        p.add_c_block(b, inputs=[], outputs=[wire], dt=50e-6,
                      code="out[0] = 1.0;")
    assert not getattr(b, "_c_blocks", None)


@pytest.mark.parametrize("wire", [("duty", "S1", "fast"),
                                  ("duty", "S1", 1e4, "late"),
                                  ("duty", "S1", None)])
def test_a_frequency_or_phase_that_is_no_number_is_refused(wire):
    b = _circuit()
    with pytest.raises(ValueError, match="carrier frequency must be"):
        p.add_c_block(b, inputs=[], outputs=[wire], dt=50e-6,
                      code="out[0] = 1.0;")


@pytest.mark.parametrize("engine, kw", [("pwl", dict(dt=1e-6)),
                                        ("trbdf2", {})])
@pytest.mark.parametrize("duty, on", [("1.5", 1.0), ("-0.5", 0.0)])
def test_a_duty_outside_zero_one_is_clamped(engine, kw, duty, on):
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3)], dt=50e-6,
                  code=f"out[0] = {duty};")
    res = p.simulate(b, T_END, engine=engine, **kw)
    assert res.avg("v(a)") == pytest.approx(on * VIN, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("engine, kw", [("pwl", dict(dt=1e-6)),
                                        ("trbdf2", {})])
@pytest.mark.parametrize("duty", ["NAN", "INFINITY"])
def test_a_duty_that_is_no_number_is_refused(engine, kw, duty):
    """Wave 64a-6: a NaN duty was clamped to 0 (OFF) and the run completed; now
    the C block's output channel refuses it at its first tick."""
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3)], dt=50e-6,
                  code=f"out[0] = {duty};")
    with pytest.raises(p.NonFiniteControlError) as ei:
        p.simulate(b, T_END, engine=engine, **kw)
    assert ei.value.t == 0.0 and ei.value.block


def test_a_phase_acts_modulo_the_period():
    def run(phase):
        b = _circuit()
        p.add_c_block(b, inputs=[], outputs=[("duty", "S1", 10e3, phase)],
                      dt=50e-6, code="out[0] = 0.3;")
        return list(p.simulate(b, T_END, dt=1e-6).v("a"))
    ref = run(25e-6)
    assert run(125e-6) == pytest.approx(ref, abs=1e-6)
    assert run(-75e-6) == pytest.approx(ref, abs=1e-6)


@pytest.mark.parametrize("wire, text", [
    (["gate", 0], "give the switch by name"),
    (["gate", "nope"], "not a controlled switch"),
    (["duty", "S1", 0.0], "carrier frequency"),
    (["duty", "S1", "fast"], "carrier frequency"),
])
def test_yaml_refusals_name_the_entry(wire, text):
    b = _circuit()
    spec = [{"name": "ok", "inputs": [], "dt": 50e-6, "lang": "c",
             "outputs": [["gate", "S2"]], "code": "out[0] = 1.0;"},
            {"name": "bad", "inputs": [], "dt": 50e-6, "lang": "c",
             "outputs": [wire], "code": "out[0] = 1.0;"}]
    with pytest.raises(ValueError, match=r"^c_blocks\[1\]: .*outputs\[0\]"
                       ) as ei:
        p.wire_c_blocks_from_yaml(b, spec)
    assert text in str(ei.value)


def test_yaml_string_with_a_bad_frequency():
    b = _circuit()
    yml = """
c_blocks:
  - name: mod
    inputs: []
    outputs: [[duty, S1, -10e3]]
    dt: 5.0e-5
    lang: c
    code: "out[0] = 0.3;"
"""
    with pytest.raises(ValueError, match=r"^c_blocks\[0\]: .*carrier"):
        p.wire_c_blocks_from_yaml(b, yml)


# ---- frequency-domain analyses with a switch-driving block -------------------

FSW, D = 20e3, 0.4
FREQS = [1000.0, 2000.0]


def _buck(drive):
    """A synchronous buck at duty 0.4, 20 kHz, its two gates from a C block
    (drive = 'code' or 'fn') or from the same PWM as a switch_fn."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 12.0)
    b.add_switch("S1", "in", "sw", 1e8, 1e-3)
    b.add_switch("S2", "gnd", "sw", 1e8, 1e-3)
    b.add_inductor("L", "sw", "out", 200e-6)
    b.add_capacitor("C", "out", "gnd", 20e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    wires = [("duty", "S1", FSW), ("duty", "S2", FSW, D / FSW)]
    if drive == "code":
        p.add_c_block(b, inputs=[], outputs=wires, dt=1 / FSW,
                      code=f"out[0] = {D}; out[1] = {1 - D};")
        return b, None
    if drive == "fn":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            p.add_c_block(b, inputs=[], outputs=wires, dt=1 / FSW,
                          fn=lambda t, dt, i, o, s: o.__setitem__(
                              slice(None), [D, 1 - D]))
        return b, None
    i1, i2 = int(b.switch_index_of("S1")), int(b.switch_index_of("S2"))
    return b, p.make_combined_switch_fn(2, [
        p.make_pwm_switch_fn(FSW, D, num_switches=2, switch_idx=i1),
        p.make_pwm_switch_fn(FSW, 1 - D, num_switches=2, switch_idx=i2,
                             phase=D / FSW)])


def test_run_fra_runs_the_block_like_a_switch_fn():
    from pulsim.fra import run_fra

    def fra(drive):
        b, sf = _buck(drive)
        k = int(b.node_id_of("out"))
        return run_fra(b, frequencies=FREQS, injection_state_idx=k,
                       injection_amplitude=0.05, measurements=[k], dt=5e-7,
                       periods_settle=8, periods_measure=4, switch_fn=sf).H[0]
    ref = fra("switch_fn")
    assert abs(ref[0]) > 0.1                    # a real response, not noise
    assert fra("code") == pytest.approx(ref, rel=1e-6)


def _ac(drive):
    b, sf = _buck(drive)
    k, n = int(b.node_id_of("out")), int(b.pool.state_size(b.graph))

    def excite(t, eps, f):
        v = [0.0] * n
        v[k] = eps * math.sin(2 * math.pi * f * t)
        return v
    return p.run_ac_sweep(b, freqs=FREQS, excite_fn=excite, output_idx=k,
                          dt=5e-7, perturbation_amplitude=0.05,
                          cycles_per_point=4, settling_cycles=4,
                          switch_fn=sf, verbose=False).H


def test_run_ac_sweep_runs_a_python_block_like_a_switch_fn():
    # run_ac_sweep starts from the operating point: the block warns it is 0
    with pytest.warns(RuntimeWarning, match="start_from_dc_op"):
        h = _ac("fn")
    assert h == pytest.approx(_ac("switch_fn"), rel=1e-6)


def test_run_ac_sweep_refuses_an_uncopyable_block_before_any_run():
    # before: the first frequency ran, then its first resume window raised
    # a refusal about "resume"
    b, _ = _buck("code")
    k = int(b.node_id_of("out"))
    n = int(b.pool.state_size(b.graph))   # a full-size list: a regression
    with pytest.raises(p.UnsupportedError,   # fails here instead of crashing
                       match=r"run_ac_sweep .*C block 'CBLK' \(#0\): a "
                       r"code= / lib= step.*run_fra") as ei:
        p.run_ac_sweep(b, freqs=FREQS, excite_fn=lambda t, e, f: [0.0] * n,
                       output_idx=k, dt=5e-7, verbose=False)
    assert ei.value.feature == "controller_state"
    assert b._c_blocks[0].n_fires == 0            # nothing ran


def test_steady_state_refuses_an_uncopyable_block_by_name():
    b, _ = _buck("code")
    with pytest.raises(p.UnsupportedError, match="steady_state .*CBLK"):
        p.steady_state(b, period=1 / FSW, dt=5e-7)


def test_periodic_steady_state_refuses_a_switch_only_block_by_name():
    b, _ = _buck("code")
    with pytest.raises(p.UnsupportedError,
                       match=r"C block\(s\) CBLK .*switches"):
        p.periodic_steady_state(b, period=1 / FSW)



# ---- review follow-ups: wrapped drivers, two loops, mna, dc op, yaml -------

def _block_on(b, sw="S1", name="MOD"):
    p.add_c_block(b, inputs=[], outputs=[("duty", sw, 10e3)], dt=50e-6,
                  code="out[0] = 0.3;", name=name)


@pytest.mark.parametrize("wrap", ["partial", "combined", "combined_twice"])
def test_a_wrapped_loop_on_a_block_driven_switch_is_refused(wrap):
    # before: each of these ran S1 at the loop's 60 %, the block's 30 % lost
    b = _circuit()
    _block_on(b)
    sf = _held_pi(b, "S1").switch_fn
    sf = {"partial": lambda: functools.partial(sf),
          "combined": lambda: p.make_combined_switch_fn(2, [sf]),
          "combined_twice": lambda: p.make_combined_switch_fn(
              2, [p.make_combined_switch_fn(2, [sf])])}[wrap]()
    with pytest.raises(ValueError, match=r"switch 'S1' is driven by C block "
                       r"'MOD' \(#0\) output 0 and by switch_fn "
                       r"\(.*bind_pi_to_switch\)"):
        p.simulate(b, T_END, dt=1e-6, switch_fn=sf)


def test_a_combined_graph_gate_on_a_block_driven_switch_is_refused():
    # the form gate()'s docstring gives; before: S2 ON 99 % of the time
    b = _circuit()
    _block_on(b, "S2")
    ch = p.MixedDomainBlockChain(rate=p.Rate(50e-6))
    ch.add("k", p.Gain(k=1.0), inputs=dict(x="node:in"), output="on")
    obs = ch.make_step_observer(b)
    sf = p.make_combined_switch_fn(2, [ch.gate(b, {"on": "S2"})])
    with pytest.raises(ValueError, match=r"switch 'S2' is driven by C block "
                       r"'MOD' \(#0\) output 0 .*MixedDomainBlockChain.gate"):
        p.simulate(b, T_END, dt=1e-6, switch_fn=sf, step_observer=obs)


def test_a_hand_written_wrapper_is_opaque_and_or_ed():
    # documented limit: pulsim cannot see into a function you write
    b = _circuit()
    _block_on(b)
    loop = _held_pi(b, "S1")

    def mine(t):
        return loop.switch_fn(t)
    res = p.simulate(b, T_END, dt=1e-6, switch_fn=mine,
                     step_observer=loop.step_observer)
    assert res.avg("v(a)") == pytest.approx(0.6 * VIN, rel=1e-4)


@pytest.mark.parametrize("engine, kw", [("pwl", dict(dt=1e-6)),
                                        ("trbdf2", {})])
def test_two_closed_loops_on_one_switch_are_refused(engine, kw):
    # before: OR-ed, S1 at 60 %, the 0.3 loop lost
    b = _circuit()
    pi = p.PIController(Kp=0.0, Ki=0.0, output_min=0.3, output_max=0.3)
    la = p.control.bind_pi_to_switch(b, pi=pi, measured="a", setpoint=5.0,
                                     switch="S1", freq=10e3)
    lb = _held_pi(b, "S1")
    with pytest.raises(p.OptionsError, match=r"switch 'S1' \(bit 0\) is "
                       r"driven by closed_loops\[0\] \(bind_pi_to_switch\) "
                       r"and by closed_loops\[1\]"):
        p.simulate(b, T_END, engine=engine, closed_loops=[la, lb], **kw)


def test_two_closed_loops_on_two_switches_still_run():
    b = _circuit()
    pi = p.PIController(Kp=0.0, Ki=0.0, output_min=0.3, output_max=0.3)
    la = p.control.bind_pi_to_switch(b, pi=pi, measured="a", setpoint=5.0,
                                     switch="S1", freq=10e3)
    res = p.simulate(b, T_END, dt=1e-6, closed_loops=[la, _held_pi(b, "S2")])
    assert res.avg("v(a)") == pytest.approx(0.3 * VIN, rel=1e-4)
    assert res.avg("v(c)") == pytest.approx(0.6 * VIN, rel=1e-4)


def _rc(feedback):
    """1 V through 1k into x, 10 uF to ground; x is loaded by 1k, as a
    resistor or as a block injecting -v(x)/1k (the same circuit)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 1.0)
    b.add_resistor("R1", "in", "x", 1e3)
    b.add_capacitor("C1", "x", "gnd", 10e-6)
    if feedback:
        p.add_c_block(b, inputs=[("v", "x")], outputs=[("i", "x", "gnd")],
                      dt=1e-6, code="out[0] = in[0] / 1000.0;", name="FB")
    else:
        b.add_resistor("R2", "x", "gnd", 1e3)
    return b


def test_mna_kernel_refuses_a_block_that_drives_a_source():
    # before: |H| at 10 Hz read 0.847 (the block left out) against 0.477
    b = _rc(True)
    with pytest.raises(p.UnsupportedError,
                       match=r"run_mna_sweep: C block 'FB' \(#0\) drives "
                       "controlled sources") as ei:
        p.run_mna_sweep(b, output_idx=int(b.node_id_of("x")), freqs=[10.0],
                        v_in_branch_id=b.branch_id_of("Vin"))
    assert ei.value.feature == "c_blocks"
    ref = _rc(False)
    h = p.run_mna_sweep(ref, output_idx=int(ref.node_id_of("x")),
                        freqs=[10.0], v_in_branch_id=ref.branch_id_of("Vin")).H
    exact = 0.5 / abs(1 + 1j * 2 * math.pi * 10.0 * 500.0 * 10e-6)
    assert abs(h[0]) == pytest.approx(exact, rel=1e-6)   # 0.4770


def test_mna_kernel_holds_a_gate_only_block_at_the_mask():
    def h(drive):
        b, _ = _buck(drive)
        m = p.SwitchStateMask(2)
        m.set(int(b.switch_index_of("S1")), True)
        return p.run_mna_sweep(b, output_idx=int(b.node_id_of("out")),
                               freqs=FREQS, v_in_branch_id=0, mask=m).H
    assert h("code") == pytest.approx(h("switch_fn"), rel=1e-9)


def test_dc_op_start_with_a_block_warns_what_it_assumed():
    # the operating point takes every block output at 0: a 5 V reference
    # into a 1k/1k divider starts at v(y) = 0, not 2.5 V
    b = p.CircuitBuilder()
    b.add_resistor("Ra", "ref", "y", 1e3)
    b.add_resistor("Rb", "y", "gnd", 1e3)
    p.add_c_block(b, inputs=[], outputs=[("v", "ref", "gnd")], dt=1e-5,
                  code="out[0] = 5.0;", name="REF")
    with pytest.warns(RuntimeWarning, match=r"start_from_dc_op=True.*C block "
                      r"'REF' \(#0\).*every block output at 0") as rec:
        res = p.simulate(b, 1e-4, dt=1e-6, start_from_dc_op=True)
    assert rec[0].filename == __file__          # the caller's line
    assert res.v("y")[0] == pytest.approx(0.0, abs=1e-9)
    assert res.v("y")[-1] == pytest.approx(2.5, rel=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        p.simulate(b, 1e-4, dt=1e-6)            # no operating point: silent


@pytest.mark.parametrize("entry, text", [
    ({"outputs": [5]}, r"^c_blocks\[0\] outputs\[0\]: 5 is not a wire"),
    ({"dt": "abc"}, r"^c_blocks\[0\] dt: could not convert"),
    ({"inputs": [["v", "nonode"]]},
     r"^c_blocks\[0\]: add_c_block\('m'\): inputs\[0\] = \('v', 'nonode'\): "
     r".*nonode"),
    ({"code": "out[0] = ;"}, r"^c_blocks\[0\] code: .*compile failed"),
    ({"dt": None, "file": "/nonexistent/step.c"},
     r"^c_blocks\[0\] file: "),
])
def test_every_yaml_refusal_names_the_entry_and_key(entry, text):
    b = _circuit()
    blk = {"name": "m", "inputs": [], "outputs": [["gate", "S1"]],
           "dt": 50e-6, "lang": "c", "code": "out[0] = 1.0;", **entry}
    if blk.get("dt") is None:
        blk["dt"] = 50e-6
        blk.pop("code")
    with pytest.raises((ValueError, TypeError, IndexError, RuntimeError,
                        OSError), match=text):
        p.wire_c_blocks_from_yaml(b, [blk])


def test_yaml_numeric_string_frequency_is_accepted():
    # PyYAML reads 20e3 (no dot) as the string '20e3'
    b = _circuit()
    p.wire_c_blocks_from_yaml(b, """
c_blocks:
  - inputs: []
    outputs: [[duty, S1, 10e3]]
    dt: 5.0e-5
    lang: c
    code: "out[0] = 0.3;"
""")
    res = p.simulate(b, T_END, dt=1e-6)
    assert res.avg("v(a)") == pytest.approx(0.3 * VIN, rel=1e-4)


def test_two_unnamed_blocks_are_told_apart_by_position():
    b = _circuit()
    p.add_c_block(b, inputs=[], outputs=[("gate", "S2")], dt=50e-6,
                  code="out[0] = 1.0;")
    p.add_c_block(b, inputs=[], outputs=[("gate", "S1")], dt=50e-6,
                  code="out[0] = 1.0;")
    with pytest.raises(ValueError, match=r"already driven by C block 'CBLK' "
                       r"\(#1\) output 0"):
        p.add_c_block(b, inputs=[], outputs=[("gate", "S1")], dt=50e-6,
                      code="out[0] = 1.0;")


def _pi_at(b, sw, d):
    pi = p.PIController(Kp=0.0, Ki=0.0, output_min=d, output_max=d)
    return p.control.bind_pi_to_switch(b, pi=pi, measured="a", setpoint=5.0,
                                       switch=sw, freq=10e3)


def test_combining_two_loops_on_one_switch_is_refused_at_combine_time():
    # before: switch_fn=make_combined_switch_fn([la, lb]) with no
    # closed_loops= ran S1 at the 0.6 loop's duty, the 0.3 loop lost
    b = _circuit()
    la, lb = _pi_at(b, "S1", 0.3), _pi_at(b, "S1", 0.6)
    with pytest.raises(p.OptionsError, match=r"make_combined_switch_fn\(\): "
                       r"switch bit 0 is driven by fns\[0\] "
                       r"\(bind_pi_to_switch\) and by fns\[1\]"):
        p.make_combined_switch_fn(2, [la.switch_fn, lb.switch_fn])
    # a plain schedule on the same switch still combines (no known switches)
    sf = p.make_combined_switch_fn(2, [la.switch_fn, p.make_pwm_switch_fn(
        10e3, 0.6, num_switches=2, switch_idx=0, phase=50e-6)])
    assert sf.has_edges


@pytest.mark.parametrize("wrap", ["partial", "combined"])
def test_one_loop_passed_twice_is_one_driver(wrap):
    # before: closed_loops=[loop] plus a partial of its gate as switch_fn
    # was refused as two drivers
    b = _circuit()
    loop = _pi_at(b, "S1", 0.3)
    sf = (functools.partial(loop.switch_fn) if wrap == "partial"
          else p.make_combined_switch_fn(2, [loop.switch_fn]))
    res = p.simulate(b, T_END, dt=1e-6, closed_loops=[loop], switch_fn=sf)
    assert res.avg("v(a)") == pytest.approx(0.3 * VIN, rel=1e-4)
