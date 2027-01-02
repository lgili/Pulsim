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
    assert nw.factorizations + nw.factor_skips + nw.partial_refactors == nw.iterations
    assert nw.lm_attempts == 0


def test_identical_jacobian_is_not_refactored():
    # 24 V: the OFF diode's I_S*exp(v/V_T) underflows to exactly 0 below v ~ -19.3 V, so J is
    # J_lin + G_min bit for bit while Q1 is ON and its factor is kept
    b, fn = _shockley_buck()
    res = p.simulate(b, switch_fn=fn, t_end=1e-3, dt=1e-7, engine="pwl")
    nw = res.newton
    assert nw.factorizations + nw.factor_skips + nw.partial_refactors == nw.iterations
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


def _rect(N):
    # the rectifier ladder of update-linear-time-assembly/probes/golden_baseline.py
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 100.0, 50.0)
    b.add_shockley_diode("D1", "a", "n0", 1e-9)
    for k in range(N):
        b.add_inductor(f"L{k}", f"n{k}", f"m{k}", 1e-5)
        b.add_resistor(f"R{k}", f"m{k}", f"n{k+1}", 0.1)
        b.add_capacitor(f"C{k}", f"n{k+1}", "gnd", 1e-6)
    b.add_capacitor("Co", f"n{N}", "gnd", 1e-4)
    b.add_resistor("RL", f"n{N}", "gnd", 50.0)
    return b, p.make_combined_switch_fn(b.graph.num_switches, [])


def test_rectifier_ladder_refactors_only_the_device_columns():
    """Speed plan item 6 (5.3): the diode's columns are ordered last and only they are
    redone while the mask and dt hold. Measured (483 unknowns): 1321 iterations before and
    after; full factorisations 1296 -> 4, partial 0 -> 1292, the rest kept factors."""
    b, sw = _rect(160)
    nw = p.simulate(b, 4e-4, 1e-6, engine="pwl", switch_fn=sw).newton
    assert nw.factorizations + nw.partial_refactors + nw.factor_skips == nw.iterations
    assert nw.partial_refactors >= 0.9 * nw.iterations
    assert nw.factorizations <= 10
    assert nw.analyses == 1


def test_trbdf2_rectifier_full_factor_about_once_per_solve():
    """trbdf2's J_lin changes with h, so a solve starts with a full factorisation at most;
    its later iterations are partial. Measured (483 unknowns): 264 full for 2189 solves,
    5679 partial (5933 full before)."""
    b, sw = _rect(160)
    nw = p.simulate(b, 4e-4, engine="trbdf2", switch_fn=sw).newton
    assert nw.factorizations + nw.partial_refactors + nw.factor_skips == nw.iterations
    assert nw.factorizations <= nw.solves + 5
    assert nw.partial_refactors >= 0.5 * nw.iterations
