"""add_c_block output wires that drive switches (3.1.0).

``("gate", switch)``: the switch is ON while the output is > 0.5, edges at
the block's steps. ``("duty", switch, freq[, phase])``: the output is the
duty of a carrier whose edges the engines land. The oracle is the mean of
a resistive load behind each switch: V_in * (ON fraction).
"""

from __future__ import annotations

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
    with pytest.raises(ValueError, match="already driven by a C block"):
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
