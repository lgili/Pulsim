"""Regression coverage for ``add-python-closed-loop-helper`` (v1.5).

Each test maps to a Scenario block in
``openspec/changes/archive/2026-11-30-add-python-closed-loop-helper/specs/python-bindings/spec.md``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as ps


# ---------------------------------------------------------------------------
# Buck factory — reused across tests
# ---------------------------------------------------------------------------
def _build_buck(*, vin: float = 12.0, R_L: float = 8.0):
    b = ps.CircuitBuilder()
    b.add_voltage_source("V1", "vin", "gnd", vin)
    b.add_mosfet_with_body_diode(
        "Q1", "vin", "sw", R_on=1e-3, R_off=1e9, V_F=0.7,
    )
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, V_th=0.7)
    b.add_inductor("L1", "sw", "vout", 220e-6)
    b.add_capacitor("Cout", "vout", "gnd", 220e-6)
    b.add_resistor("R_L", "vout", "gnd", R_L)
    return b


# ---------------------------------------------------------------------------
# Requirement: PI-PWM Closed-Loop Binding Helper
# ---------------------------------------------------------------------------
class TestBindPiToSwitch:
    def test_buck_converges_to_setpoint(self):
        # Spec scenario: "Wrap a buck closed-loop in one call" —
        # V_in=12, V_ref=5 → ideal duty ≈ 0.4167.
        b = _build_buck()
        pi = ps.PIController(
            Kp=0.08, Ki=40.0, output_min=0.05, output_max=0.95,
        )
        loop = ps.bind_pi_to_switch(
            b, pi=pi,
            measured=lambda x: x[b.node_id_of("vout")],
            setpoint=5.0,
            switch="Q1",
            freq=10e3,
        )
        res = ps.simulate(
            b, t_end=20e-3, dt=2e-6,
            switch_fn=loop.switch_fn,
            step_observer=loop.step_observer,
        )
        # Steady-state within ±5 % of 5 V.
        v_out_ss = np.mean(res.v("vout")[-1000:])
        assert abs(v_out_ss - 5.0) / 5.0 < 0.05, (
            f"V_out steady-state {v_out_ss:.3f} V off target 5 V")
        # Duty trace lands near 5/12 ≈ 0.4167 (±10 %).
        final_duty = loop.duty_history[-1][1]
        assert 0.375 < final_duty < 0.46, (
            f"final duty {final_duty:.4f} off 0.4167")

    def test_histories_track_per_cycle_updates(self):
        # Spec scenario: "Histories track per-cycle updates" — 10 ms
        # × 10 kHz = 100 PWM cycles.
        b = _build_buck()
        pi = ps.PIController(Kp=0.08, Ki=40.0)
        loop = ps.bind_pi_to_switch(
            b, pi=pi,
            measured=lambda x: x[b.node_id_of("vout")],
            setpoint=5.0,
            switch="Q1",
            freq=10e3,
        )
        res = ps.simulate(
            b, t_end=10e-3, dt=2e-6,
            switch_fn=loop.switch_fn,
            step_observer=loop.step_observer,
        )
        assert 99 <= len(loop.duty_history) <= 101, (
            f"expected ~100 PWM ticks, got {len(loop.duty_history)}")
        # Timestamps monotonically non-decreasing.
        ts = [t for t, _ in loop.duty_history]
        assert ts == sorted(ts)
        # Span covers at least 9.5 ms.
        assert ts[-1] - ts[0] >= 9.5e-3
        # Error history is the same length.
        assert len(loop.error_history) == len(loop.duty_history)
        _ = res  # silence unused warning

    def test_a_lookup_table_setpoint_runs_in_the_kernel_like_the_callable(self):
        """A pulsim.LookupTable1D on time is the setpoint's kernel form: the
        same ticks and errors as the deprecated callable, and no warning."""
        import warnings

        runs = {}
        for kind in ("callable", "table"):
            b = _build_buck()
            sp = ((lambda t: 5.0 if t < 4e-3 else 6.0) if kind == "callable"
                  else ps.LookupTable1D(xs=(0.0, 4e-3, 4e-3), ys=(5.0, 5.0, 6.0)))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                loop = ps.bind_pi_to_switch(
                    b, pi=ps.PIController(Kp=0.08, Ki=40.0, output_min=0.05,
                                          output_max=0.95),
                    measured="vout", setpoint=sp, switch="Q1", freq=10e3)
                ps.simulate(b, t_end=8e-3, dt=2e-6, switch_fn=loop.switch_fn,
                            step_observer=loop.step_observer)
            runs[kind] = (list(loop.error_history),
                          [x.category for x in w if x.category is DeprecationWarning])
        assert runs["callable"][1] and not runs["table"][1]
        assert runs["table"][0] == runs["callable"][0]
        # the 1 V step reaches the error within one tick of 4 ms
        ts = np.array([t for t, _ in runs["table"][0]])
        es = np.array([e for _, e in runs["table"][0]])
        near = (ts > 3.85e-3) & (ts < 4.25e-3)
        assert np.diff(es[near]).max() > 0.9, es[near]

    def test_switch_by_int_index(self):
        # bind_pi_to_switch accepts an integer index too — fallback
        # for callers that haven't migrated to named lookups.
        b = _build_buck()
        pi = ps.PIController(Kp=0.08, Ki=40.0)
        loop = ps.bind_pi_to_switch(
            b, pi=pi,
            measured=lambda x: x[b.node_id_of("vout")],
            setpoint=5.0,
            switch=b.switch_index_of("Q1"),  # int, not str
            freq=10e3,
        )
        assert callable(loop.switch_fn)
        # Quick sanity: invoke the switch_fn at t=0 to confirm it
        # returns a valid mask (no crash).
        mask = loop.switch_fn(0.0)
        assert mask is not None

    def test_freq_validation(self):
        b = _build_buck()
        pi = ps.PIController(Kp=0.08, Ki=40.0)
        with pytest.raises(ValueError, match="freq must be"):
            ps.bind_pi_to_switch(
                b, pi=pi,
                measured=lambda x: 0.0,
                setpoint=5.0, switch="Q1", freq=0.0,
            )

    def test_unknown_switch_raises(self):
        b = _build_buck()
        pi = ps.PIController(Kp=0.08, Ki=40.0)
        with pytest.raises(IndexError):
            ps.bind_pi_to_switch(
                b, pi=pi,
                measured=lambda x: 0.0,
                setpoint=5.0, switch="Q_unknown", freq=10e3,
            )


# ---------------------------------------------------------------------------
# Requirement: closed_loops= composition + conflict detection
# ---------------------------------------------------------------------------
class TestComposition:
    def test_composes_closed_loops_with_extra_switch_fn(self):
        # v1.6.5 (T1.1 fix): closed_loops + an extra user switch_fn
        # must compose via mask-OR so a closed-loop stage can run
        # alongside another openly-switched stage in the same call.
        # Pre-fix this raised ``ValueError("pass closed_loops OR
        # switch_fn/step_observer, not both")``. See
        # `test_closed_loops_compose_switch_fn.py` for the full
        # composition contract; this case is the spec scenario
        # "Composing closed_loops with an extra callback".
        b = _build_buck()
        pi = ps.PIController(Kp=0.08, Ki=40.0)
        loop = ps.bind_pi_to_switch(
            b, pi=pi,
            measured=lambda x: x[b.node_id_of("vout")],
            setpoint=5.0, switch="Q1", freq=10e3,
        )

        def custom_fn(_t):
            # Empty mask contribution — the loop still owns Q1; the
            # user contributes nothing extra. The point is that the
            # call itself must SUCCEED rather than rejecting.
            return ps.SwitchStateMask(b.graph.num_switches)

        res = ps.simulate(
            b, t_end=1e-3, dt=1e-6,
            closed_loops=[loop],
            switch_fn=custom_fn,
        )
        assert res.num_steps() > 0

    def test_closed_loops_single(self):
        # Single-loop composition path should give the same result as
        # the explicit switch_fn + step_observer pair.
        b = _build_buck()
        pi = ps.PIController(
            Kp=0.08, Ki=40.0, output_min=0.05, output_max=0.95,
        )
        loop = ps.bind_pi_to_switch(
            b, pi=pi,
            measured=lambda x: x[b.node_id_of("vout")],
            setpoint=5.0, switch="Q1", freq=10e3,
        )
        res = ps.simulate(
            b, t_end=20e-3, dt=2e-6,
            closed_loops=[loop],
        )
        v_out_ss = np.mean(res.v("vout")[-1000:])
        assert abs(v_out_ss - 5.0) / 5.0 < 0.05


# ---------------------------------------------------------------------------
# Requirement: bind_pi_to_duty_callable
# ---------------------------------------------------------------------------
class TestDutyCallable:
    def test_duty_get_evolves(self):
        # bind_pi_to_duty_callable returns the duty as a 0-arg getter
        # that callers can compose into custom switch_fns.
        b = _build_buck()
        pi = ps.PIController(
            Kp=0.08, Ki=40.0, output_min=0.05, output_max=0.95,
        )
        duty_get, observer, history = ps.bind_pi_to_duty_callable(
            b, pi=pi,
            measured=lambda x: x[b.node_id_of("vout")],
            setpoint=5.0, freq=10e3,
        )

        T_PWM = 100e-6
        Q1_idx = b.switch_index_of("Q1")
        n = b.graph.num_switches

        def switch_fn(t):
            mask = ps.SwitchStateMask(n)
            phase = (t % T_PWM) / T_PWM
            if phase < duty_get():
                mask.set(Q1_idx, True)
            return mask

        res = ps.simulate(
            b, t_end=20e-3, dt=2e-6,
            switch_fn=switch_fn,
            step_observer=observer,
        )
        v_out_ss = np.mean(res.v("vout")[-1000:])
        assert abs(v_out_ss - 5.0) / 5.0 < 0.05
        assert len(history) >= 100
        # Final duty close to ideal.
        assert 0.35 < history[-1][1] < 0.5


class TestBenchmarkParity:
    def test_helper_and_hand_rolled_runners_match_exactly(self):
        import importlib.util
        from pathlib import Path

        bench_path = (
            Path(__file__).resolve().parents[1]
            / "benchmarks"
            / "bench_closed_loop_helper.py"
        )
        if not bench_path.is_file():
            pytest.skip("python/benchmarks/bench_closed_loop_helper.py not present")

        spec = importlib.util.spec_from_file_location(
            "bench_closed_loop_helper", bench_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        v_helper = mod.run_helper_buck()
        v_hand = mod.run_hand_rolled_buck()
        assert np.isfinite(v_helper)
        assert np.isfinite(v_hand)
        assert v_helper == pytest.approx(v_hand, rel=1e-9)   # two code paths: not bit-equal


def test_lookup_table_refuses_decreasing_xs_and_keeps_steps():
    """Review L7: a decreasing xs pair is refused at construction (it used to
    return ys[-1] silently past the pair, Python and kernel alike); a repeated
    x is a step that reads the last ys given for it."""
    from pulsim.control import LookupTable1D, LookupTableError

    with pytest.raises(LookupTableError, match="non-decreasing"):
        LookupTable1D(xs=(0.0, 1.5e-3, 1e-3), ys=(0.0, 1.0, 2.0))
    with pytest.raises(LookupTableError, match="ys"):
        LookupTable1D(xs=(0.0, 1.0), ys=(0.0,))
    step = LookupTable1D(xs=(0.0, 1.0, 1.0, 1.0, 2.0), ys=(0.0, 0.0, 3.0, 5.0, 5.0))
    assert step.update(x=0.5) == 0.0
    assert step.update(x=1.0) == 5.0
    assert step.update(x=1.5) == 5.0
    assert isinstance(LookupTableError("x"), ValueError)


def _buck():
    b = ps.CircuitBuilder()   # one circuit for both runs (the fuzz plugin draws per add)
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("Q1", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L1", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("R", "vout", "gnd", 5.0)
    return b


def _pi_loop(b):
    pi = ps.PIController(Kp=0.02, Ki=150.0, output_min=0.05, output_max=0.95)
    return ps.bind_pi_to_switch(b, pi=pi, measured="vout", setpoint=12.0,
                                switch="Q1", freq=100e3)


@pytest.mark.parametrize("tick", ["state", "label"])
def test_a_wrapped_observer_ticks_as_the_native_one(tick):
    """update-3.0-follow-ups 13.17: bind_pi_to_switch's observer passed as is, or inside
    a function of yours, gives the same ticks and bit-identical duty on pwl, under each
    control_tick. Wrapped, the graph is not seen by simulate(); it now takes the run's
    mode. Before: under 'state' it ran in label time, 21 ticks against 20 over 200 us
    (one at t_end) and the duty 1.9e-4 apart; with label time dropped for every such
    graph (8c5f087d) the same 1.9e-4 moved to 'label'."""
    b = _buck()
    kw = {} if tick == "state" else {"control_tick": "label"}

    def run(wrap):
        loop = _pi_loop(b)
        obs = (lambda t, x: loop.step_observer(t, x)) if wrap else loop.step_observer
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            ps.simulate(b, t_end=2e-4, dt=1e-7, switch_fn=loop.switch_fn,
                        step_observer=obs, **kw)
        return np.asarray(loop.duty_history, dtype=float)
    native, wrapped = run(False), run(True)
    assert len(native) == len(wrapped) == 20
    assert np.array_equal(native, wrapped)


def test_a_graph_ticked_by_hand_keeps_its_label_time():
    """A graph your own code ticks outside simulate() is user code: it keeps 3.1.0's
    label time, a tick at each call whose label reaches the next period, the last call
    included. 51 calls at 0, 1, .., 50 us of a 100 kHz loop tick at 0, 10, .., 50 us on
    3.1.0 (measured); 8c5f087d had dropped the last (0 .. 40 us)."""
    b = _buck()
    loop = _pi_loop(b)
    x = np.zeros(len(b.state_var_names()))
    for k in range(51):
        loop.step_observer(k * 1e-6, x)
    t = [round(float(tk) * 1e6, 9) for tk, _ in loop.duty_history]
    assert t == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
