"""`pulsim.design`: what a record says about its KPIs' accuracy.

Every route but `pss` on `dsed` reaches the ENGINE's orbit: its settle
distance (or shooting residual) is a distance to that orbit, not an
error of the KPIs. The DCM buck on `trbdf2` settled to 1.9e-10 while
its `p_out` was 2.3e-5 off the exact orbit, and the record said
nothing else. Now `counters['kpi_accuracy']` says the KPIs carry the
engine's error, and `SteadySpec(error_estimate=True)` measures it
(`counters['kpi_error']`) by a second evaluation with the engine
refined. Oracle: `method='pss'` on `dsed` (exact stepper).

Measured 2026-12-03 (macOS arm64), true / estimated error of `p_out`:
DCM buck trbdf2 2.33e-5 / 1.84e-5; pin_quadrature buck pwl T/200
8.74e-3 / 8.75e-3 (dt / 2 alone read 1.3e-2, and at T/800 5.7e-6 for a
true 8.3e-4: the gate-edge error does not shrink with dt, hence the
refined run also restarts at edges); CCM buck pwl T/200 `ripple_v`
1.00e-4 / 1.00e-4. The bounds below are a factor 3 either way: a refinement
that missed the error would read it 100x low (the T/800 case above).
"""

import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim.design import Evaluator, SteadySpec

T = 1e-5


def dcm_buck(d):
    """The 50-digit DCM buck of `_pss_reference` (multiplier 0.989)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 50.0)
    return b, p.make_pwm_switch_fn(1 / T, 0.3, b.switch_index_of("S"),
                                   b.graph.num_switches)


def quad_buck(d):
    """The DCM buck of probes/pin_quadrature.py (`test_design_pin_quadrature`)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "x", d.get("L", 20e-6))
    b.add_resistor("RLs", "x", "vout", 0.01)
    b.add_capacitor("C", "vout", "gnd", d.get("C", 47e-6))
    b.add_resistor("RL", "vout", "gnd", d.get("R", 50.0))
    return b, p.make_pwm_switch_fn(1 / T, 0.5, b.switch_index_of("S"),
                                   b.graph.num_switches)


CCM = dict(L=100e-6, R=1.0)      # quad_buck in CCM


def _ev(build, engine="auto", method="pss", estimate=False, **kw):
    return Evaluator(build, period=T, loads=("RL",), output="vout",
                     engine=engine, steady=SteadySpec(
                         method=method, error_estimate=estimate), **kw)


def _rel(rec, truth, k):
    return abs(rec.kpis[k] / truth.kpis[k] - 1)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_the_exact_route_makes_no_accuracy_statement():
    r = _ev(dcm_buck).evaluate({})
    assert r.counters["route"] == "pss/dsed"
    assert "kpi_accuracy" not in r.counters and "kpi_error" not in r.counters


def test_the_transient_route_says_its_kpis_carry_the_engines_error():
    truth = _ev(dcm_buck).evaluate({})
    r = _ev(dcm_buck, "trbdf2", "transient").evaluate({})
    assert r.status == "ok" and r.counters["route"] == "transient/trbdf2"
    c = r.counters
    # the old name of the settle figure still reads the same number
    assert c["settle_distance"] == c["settle_error"] <= 1e-6
    # the case the statement is for: settled to ~1e-10, p_out ~2e-5 off
    assert _rel(r, truth, "p_out") > 100 * c["settle_distance"]
    assert c["kpi_accuracy"].startswith("not estimated")
    assert "trbdf2" in c["kpi_accuracy"] and "rtol 1e-05" in c["kpi_accuracy"]
    assert "kpi_error" not in c


# release: the DCM pwl cells are the restart-less fixed step's gate-edge error
# (the numbers above); under the release defaults the rule is on and that error
# is second order (test_the_release_pwl_estimate_below)
NO_RULE = {"discontinuity_restart": False}


@pytest.mark.parametrize("build, design, engine, opts, k", [
    (dcm_buck, {}, "trbdf2", {}, "p_out"),
    (quad_buck, {}, "pwl", {"dt": T / 200, **NO_RULE}, "p_out"),
    (quad_buck, {}, "pwl", {"dt": T / 800, **NO_RULE}, "p_out"),
    (quad_buck, CCM, "pwl", {"dt": T / 200}, "ripple_v"),
    (quad_buck, {}, "pwl", {"dt": T / 200, **NO_RULE}, "ripple_v"),
])
def test_the_error_estimate_is_of_the_order_of_the_true_error(
        build, design, engine, opts, k):
    truth = _ev(build).evaluate(design)
    plain = _ev(build, engine, "transient", options=opts).evaluate(design)
    r = _ev(build, engine, "transient", True, options=opts).evaluate(design)
    assert r.status == "ok", r.reason
    # the KPIs and the design id do not move; only the counters grow
    assert r.kpis == plain.kpis and r.design_id == plain.design_id
    assert r.counters["simulations"] > plain.counters["simulations"]
    assert r.counters["kpi_accuracy"].startswith("estimated")
    true = abs(r.kpis[k] - truth.kpis[k])
    est = r.counters["kpi_error"][k]
    assert true / 3 <= est <= 3 * true, (true, est)


RELEASE_PWL = dict(discontinuity_restart=True,     # next_defaults' pwl set
                   enable_substep_state_correction=True,
                   control_tick="state",            # release: mode_selection='auto' is opt-in
                   device_path="interface")


@pytest.mark.parametrize("design, n, tol, k", [
    ({}, 200, 1e-6, "p_out"), ({}, 800, 1e-6, "p_out"),
    ({}, 200, 1e-6, "ripple_v"), ({}, 200, 1e-8, "p_out"),
    ({}, 800, 1e-8, "p_out"), (CCM, 200, 1e-6, "ripple_v"),
    ({"C": 270e-6}, 200, 1e-6, "ripple_i.L"),
])
def test_with_the_restart_rule_the_estimate_sees_the_settles_share(
        design, n, tol, k):
    """With the rule the DCM buck is second order and at tol 1e-6 the
    settle sets the error (p_out 1.6e-6 off at T/200 and T/800; 1.0e-7
    and 6.4e-9 at tol 1e-8). A refined run at the same tol repeated that
    share: kpi_error read 21x (T/200) and 350x (T/800) low, ripple_v 70x.
    It now settles 100x below the settle distance reached (or tol): a run
    that stopped far under tol (C 270 uF: 4.4e-9 at tol 1e-6) read
    ripple_i.L 20x low with tol / 100. Measured est / true 0.72 to 1.0
    (DCM), 0.75 to 1 (CCM ripples), 0.89 to 0.97 (C 270 uF, p_out 0.51) with
    'auto'; release (the settle, 2026-12-05): 0.74 to 1.02, 0.995, 0.967."""
    truth = _ev(quad_buck).evaluate(design)
    r = Evaluator(quad_buck, period=T, loads=("RL",), output="vout",
                  engine="pwl", options=dict(RELEASE_PWL, dt=T / n),
                  steady=SteadySpec(method="transient", tol=tol,
                                    error_estimate=True)).evaluate(design)
    assert r.status == "ok", r.reason
    note = r.counters["kpi_accuracy"]
    assert "settle's share" in note
    assert float(note.split(", tol ")[1].split("|")[0].strip()) <= tol / 100
    true = abs(r.kpis[k] - truth.kpis[k])
    assert true / 3 <= r.counters["kpi_error"][k] <= 3 * true, true


def test_the_fixed_step_pss_route_estimate():
    truth = _ev(quad_buck).evaluate({})
    r = _ev(quad_buck, "pwl", "pss", True,
            options={"dt": T / 200}).evaluate({})
    assert r.counters["route"] == "pss/pwl"
    true = abs(r.kpis["p_out"] - truth.kpis["p_out"])     # 1e-7 relative
    assert true / 3 <= r.counters["kpi_error"]["p_out"] <= 3 * true


def test_a_refined_run_that_does_not_finish_is_said_not_estimated():
    # settles at 1024 periods to tol 1e-4 (1.2e-5); the refined run needs
    # tol 1e-6, more than 1024 periods: not within max_periods. A missing estimate
    # is said, never a number; the record keeps its KPIs
    r = Evaluator(dcm_buck, period=T, loads=("RL",), engine="dsed",
                  steady=SteadySpec(method="transient", tol=1e-4,
                                    max_periods=1024,
                                    error_estimate=True)).evaluate({})
    assert r.status == "ok" and "kpi_error" not in r.counters
    assert r.counters["kpi_accuracy"].startswith("not estimated")
    assert "not_settled" in r.counters["kpi_accuracy"]


def test_the_trbdf2_pss_route_is_refined_from_its_own_tolerance():
    """pss on trbdf2 runs at rtol 1e-10 when unset (not simulate's 1e-5);
    the note names it and the estimate refines it to 1e-11. Since a gate
    edge's mode change commits its probe by backward Euler (2026-12-16) the
    ripple_v errors sit below the 1e-7 relative the accuracy note says is not
    resolved (it was 1.1e-7 true, 1.2e-7 estimated): measured true 1.4e-9 at
    rtol 1e-10, 1.0e-8 at 1e-11, 2.9e-8 at 1e-9, 1.8e-9 at 1e-12, so the 3x
    agreement is not a property there. Pinned: both stay under that floor."""
    truth = _ev(dcm_buck).evaluate({})
    plain = _ev(dcm_buck, "trbdf2", "pss").evaluate({})
    assert "rtol 1e-10, atol 1e-13" in plain.counters["kpi_accuracy"]
    r = _ev(dcm_buck, "trbdf2", "pss", True).evaluate({})
    assert r.status == "ok" and r.kpis == plain.kpis
    assert "rtol 1e-11, atol 1e-14" in r.counters["kpi_accuracy"]
    floor = 1e-7 * abs(truth.kpis["ripple_v"])
    assert abs(r.kpis["ripple_v"] - truth.kpis["ripple_v"]) <= floor
    assert r.counters["kpi_error"]["ripple_v"] <= floor
    assert "not resolved" in r.counters["kpi_accuracy"]


@pytest.mark.parametrize("design, rtol", [(CCM, 1e-5), (CCM, 1e-6),
                                          ({}, 1e-5)])
def test_an_explicit_trbdf2_pss_rtol_is_refined_with_the_step_ceiling(
        design, rtol):
    """At an explicit rtol the T/100 step ceiling sets the error (CCM
    p_out 7.0e-5 at 1e-5 and 6.3e-5 at 1e-6); rtol / 10 alone read it 10x
    low on the CCM buck and 120x low on the DCM one. Measured estimate /
    true: CCM 0.5 and 0.9, DCM p_out 0.7."""
    truth = _ev(quad_buck).evaluate(design)
    r = _ev(quad_buck, "trbdf2", "pss", True,
            options={"rtol": rtol}).evaluate(design)
    assert r.status == "ok", r.reason
    assert f"dt {T / 200:g}" in r.counters["kpi_accuracy"]
    true = abs(r.kpis["p_out"] - truth.kpis["p_out"])
    assert true / 3 <= r.counters["kpi_error"]["p_out"] <= 3 * true, true


def test_a_shooting_refusal_for_a_looser_closure_is_retried_once_looser():
    """The trbdf2 period map has jumps above the shooting's 1e-9 closure:
    Newton 2-cycled across one, or not, by round-off, and the evaluation
    failed with "the orbit error estimate 9.957e-08 stopped decreasing ...
    Loosen rtol" (every Linux and Windows run of the first cell; draw 3
    below on macOS arm64; 4 to 14.5 % of 200 draws at 1e-12, whatever the
    engine's rtol). The shared shooting loop now relaxes the default
    closure tenfold, at most twice, and records `reached_rtol`, which
    the Evaluator copies to `counters["pss_rtol"]`: 0 of 1200 fail,
    none needs the second."""
    rng = np.random.default_rng(7)
    reached = set()
    for i in range(6):
        d = {} if i == 0 else {k: v * (1 + rng.uniform(-1, 1) * 1e-12)
                               for k, v in (("L", 20e-6), ("C", 47e-6), ("R", 50.0))}
        r = _ev(quad_buck, "trbdf2", "pss", options={"rtol": 1e-5}).evaluate(d)
        assert r.status == "ok", (i, r.reason)
        reached.add(r.counters["pss_rtol"])
    assert reached <= {1e-9, 1e-8}, reached


def test_the_exact_engine_transient_estimate_reads_the_settle_part():
    truth = _ev(dcm_buck).evaluate({})
    r = _ev(dcm_buck, "dsed", "transient", True).evaluate({})
    assert r.counters["route"] == "transient/dsed"
    assert "tol 1e-08, 4000 samples per period" in r.counters["kpi_accuracy"]
    true = abs(r.kpis["p_out"] - truth.kpis["p_out"])
    # both below 1e-8 relative: the settle tolerance is the only error
    assert true <= 1e-8 * truth.kpis["p_out"]
    assert r.counters["kpi_error"]["p_out"] <= 1e-8 * truth.kpis["p_out"]


def test_a_noise_floor_is_named_in_the_not_settled_reason():
    """pwl T/200 on the DCM buck: 4.4e-3 -> 2.8e-5 -> 1.6e-5 over the
    last doublings; a slow mode would square its ratio each time.
    release: the restart-less fixed step's floor (with the rule, the
    default, this buck settles to 2.8e-10)."""
    r = _ev(dcm_buck, "pwl", "transient",
            options={"dt": T / 200, **NO_RULE}).evaluate({})
    assert r.status == "failed" and r.reason.startswith("not_settled")
    assert "noise floor of the pwl engine" in r.reason
    assert "raise SteadySpec.max_periods" not in r.reason
    # a record without KPIs makes no statement about them
    assert "kpi_accuracy" not in r.counters


@pytest.mark.parametrize("max_periods", [512, 300])
def test_a_slow_mode_is_not_called_a_noise_floor(max_periods):
    # 256 -> 512 periods on the 0.989 mode: 5.9e-2 -> 3.5e-3, the ratio
    # squaring; 256 -> 300 is no doubling (it read 5.9e-2 -> 3.7e-2 and
    # was once called a floor)
    r = Evaluator(dcm_buck, period=T, loads=("RL",), engine="dsed",
                  steady=SteadySpec(method="transient",
                                    max_periods=max_periods)).evaluate({})
    assert r.status == "failed" and r.reason.startswith("not_settled")
    assert "noise floor" not in r.reason
    assert "raise SteadySpec.max_periods" in r.reason


def test_an_unset_tolerance_option_reads_the_default():
    # None is "unset" (as in simulate): the statement formatted it and raised
    r = _ev(dcm_buck, "trbdf2", "transient", True,
            options={"rtol": None, "atol": None}).evaluate({})
    assert r.status == "ok", r.reason
    assert "rtol 1e-06, atol 1e-09" in r.counters["kpi_accuracy"]
