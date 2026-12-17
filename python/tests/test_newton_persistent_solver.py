"""update-newton-persistent-solver: per-run Newton counters on the result.

Counters only, no wall-clock assertion (task 7.2)."""
import numpy as np
import pulsim as p


def _shockley_buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("Q1", "vin", "sw", 1e3, 1e-9)
    b.add_shockley_diode("D1", "gnd", "sw", 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 10.0)
    fn = p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)
    return b, fn


def test_newton_counters_one_analysis_per_run():
    b, fn = _shockley_buck()
    res = p.simulate(b, switch_fn=fn, t_end=2e-4, dt=1e-7, engine="pwl")
    nw = res.newton
    trace = np.asarray(nw.iterations_per_solve)
    assert nw.solves > 0
    assert trace.dtype == np.uint16
    assert trace.size == nw.solves
    assert int(trace.sum()) == nw.iterations
    assert nw.analyses == 1                       # one pattern for the run
    # one factorisation per iteration, unless J is the last factorised one bit for bit
    assert nw.factorizations + nw.factor_skips == nw.iterations
    assert nw.lm_attempts == 0


def test_identical_jacobian_is_not_refactored():
    # 24 V: the OFF diode's I_S*exp(v/V_T) underflows to exactly 0 below v ~ -19.3 V, so J is
    # J_lin + G_min bit for bit while Q1 is ON and its factor is kept
    b, fn = _shockley_buck()
    res = p.simulate(b, switch_fn=fn, t_end=1e-3, dt=1e-7, engine="pwl")
    nw = res.newton
    assert nw.factorizations + nw.factor_skips == nw.iterations
    assert nw.factor_skips >= 0.2 * nw.iterations
    assert nw.analyses == 1


def test_newton_counters_zero_without_newton():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_resistor("R", "a", "b", 1.0)
    b.add_capacitor("C", "b", "gnd", 1e-6)
    res = p.simulate(b, t_end=1e-5, dt=1e-7, engine="pwl")
    assert res.newton.solves == 0
    assert np.asarray(res.newton.iterations_per_solve).size == 0
