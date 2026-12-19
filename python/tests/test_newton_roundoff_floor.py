"""Newton acceptance at roundoff level (add-newton-roundoff-acceptance).

Two series inductors and a Shockley diode on the fixed engine (core
review numerics/p7b_roundoff.py). At small dt the companion
conductance 2L/dt makes one ulp of the inductor current a residual far
above tol_res, so ||dx|| and the residual sit on powers of two and the
solve aborted although the iterate was exact to roundoff. A solve that
ends at the budget is now accepted when its row-wise backward error is
at most 8 eps, ||dx|| stagnated, and ||dx|| <= 1e-6 |x|.
"""

import math
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

import pulsim as p


VT = 0.025852                       # add_shockley_diode's default V_T (I_S 1e-12, n 1, G_min 1e-12)


def _run(dt, L, n=200):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_resistor("R", "in", "a", 10.0)
    b.add_inductor("L1", "a", "m", L, 0.9)
    b.add_inductor("L2", "m", "d", L, 0.9)
    b.add_shockley_diode("D", "d", "gnd")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end=n * dt, dt=dt, engine="pwl",
                       max_dt_halvings=0)
    return r, [str(w.message) for w in caught]


# (L, dt, needs the acceptance today). Measured before this change: 100 uH
# aborts at 1e-11, 1e-12, 1e-13 s (||dx|| 1.863e-9, 1.490e-8, 1.192e-7);
# 10 mH aborts at 1e-9 ... 1e-11 s. On the in-house LU of the Newton
# workspace (update-newton-persistent-solver A2, integration batch 5)
# 100 uH at 1e-11 s converges without a stall (418 iterations, no
# acceptance); with Eigen::SparseLU it aborted. The stall is roundoff
# luck; the other cases still need the acceptance. Release defaults (the
# restart rule's SDIRK start, device_path='interface'): 100 uH at 1e-11 s
# stalls again (7 acceptances) — the same roundoff luck, the other way.
#
# None: rounding decides. Here one ulp of 0.9 A in the companion term (2L/dt) i is
# 2.2e-16 x 0.9 x 2L/dt = 3.6e-8 .. 4e-6 V (100 uH at 1e-12, 1e-13 s; 10 mH at
# 1e-9, 1e-12 s: 2L/dt = 2e8 .. 2e10 ohm), 36 .. 4000 x the 1e-9 V Newton
# tolerance, so whether a solve stalls is the cancellation's luck. Under the fuzz
# plugin (8 ulp on R) the stall flips on seeds 0..60: 15, 16, 10 and 26 of 61 draws
# (10 mH at 1e-12 s: 0 or 88 acceptances); the answer below holds on every draw
# (worst |rel| 5.3e-6, 10 mH at 1e-12 s). The five other cases never flip and keep
# the check (the control: a False case that stalled, or a True one that did not).
CASES = [(100e-6, 1e-10, False), (100e-6, 1e-11, True),
         (100e-6, 1e-12, None), (100e-6, 1e-13, None),
         (10e-3, 1e-8, False), (10e-3, 1e-9, None), (10e-3, 1e-10, True),
         (10e-3, 1e-11, True), (10e-3, 1e-12, None)]


@pytest.mark.parametrize("L, dt, needs_acceptance", CASES)
def test_roundoff_stall_completes_and_is_reported(L, dt, needs_acceptance):
    r, msgs = _run(dt, L)
    n_acc = r.newton_roundoff_accepts
    if needs_acceptance is not None:
        assert (n_acc > 0) == needs_acceptance
    if n_acc > 0:
        assert r.newton_roundoff_omega_max <= 8 * np.finfo(float).eps
        assert any("accepted" in m and "8 eps" in m for m in msgs), msgs
    # The answer is the physics, not noise. Truth: the ODE linearised at
    # i0 = 0.9 A (the change over 200 steps is <= 3e-5 relative), so
    # (i_end - 0.9) L / dt = 100 (1 - v_D) (1 - e^-x) / x, x = t_end / tau.
    # The restart-less fixed step was 0.25 % low (28.754 vs 28.826: its
    # trapezoidal start loses half a step); the restart rule's start is
    # exact. Measured with the rule: |rel| <= 4.5e-6 (roundoff at 1e-12 s).
    v_d = brentq(lambda v: 1e-12 * math.expm1(v / VT) + 1e-12 * v - 0.9, 0.0, 2.0,
                 xtol=1e-15)
    r_d = 1 / (1e-12 * math.exp(v_d / VT) / VT + 1e-12)
    x = 100 * (dt / L) * (10.0 + r_d)
    k = (np.asarray(r.i("L1"))[-1] - 0.9) * L / dt
    assert k == pytest.approx(100 * (1 - v_d) * -math.expm1(-x) / x, rel=1e-5)


def test_a_run_that_converged_is_untouched():
    """Acceptance is evaluated only where the solve used to throw: a
    run with no stall records no acceptance (and so takes the path it
    took before, bit for bit)."""
    r, _ = _run(1e-8, 10e-3)
    assert r.newton_roundoff_accepts == 0
    assert r.newton_roundoff_omega_max == 0.0


def test_the_run_budget_is_an_option_and_its_abort_is_typed():
    """10 mH at dt = 1e-11 s accepts at roundoff (>= 20 of 50 steps on every
    fuzz draw, seeds 0..60; 100 uH at 1e-13 s, the subject before, stalls on
    only 45 of 61). With the budget at 2 the third consecutive acceptance
    raises the typed NewtonRoundoffBudgetExceeded (61 of 61 draws), a
    SimulationAborted carrying the partial result; the default (130) is not
    reached in 50 steps."""
    assert issubclass(p.NewtonRoundoffBudgetExceeded, p.SimulationAborted)
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_resistor("R", "in", "a", 10.0)
    b.add_inductor("L1", "a", "m", 10e-3, 0.9)
    b.add_inductor("L2", "m", "d", 10e-3, 0.9)
    b.add_shockley_diode("D", "d", "gnd")
    kw = dict(t_end=50e-11, dt=1e-11, engine="pwl", max_dt_halvings=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert p.simulate(b, **kw).newton_roundoff_accepts > 2
        with pytest.raises(p.NewtonRoundoffBudgetExceeded,
                           match="3 consecutive") as ei:
            p.simulate(b, newton_roundoff_budget=2, **kw)
    assert ei.value.partial is not None
    with pytest.raises(ValueError, match="newton_roundoff_budget"):
        p.simulate(b, newton_roundoff_budget=0, **kw)


# On trbdf2 an accept at the iterate's OWN rounding is not counted by the run
# budget (add-newton-roundoff-acceptance design D6), including a run whose state
# stays large from step to step: a 1e12 V source charging an RC through a
# Shockley diode takes 2008 accepts and completes at the default budget (130;
# 3.1.0 raised NewtonRoundoffBudgetExceeded). The run is right, not only
# finished: v(o) = V/2 (1 - exp(-t/tau)), tau = (R1 || R2) C = 0.5 us, the
# diode's ~17 V drop being 3e-11 of V/2. Measured 2026-12-11: largest error
# 1.0e-5 of V/2 (the default rtol's local error on the rise), the end value
# 1.6e-11; the bounds are 10x and 60x those.
def test_trbdf2_budget_exempts_a_run_at_a_large_state_and_it_is_right():
    b = p.CircuitBuilder()
    b.add_voltage_source("V1", "s", "gnd", 1e12)
    b.add_shockley_diode("D1", "s", "a", I_S=1e-12, n=1.2)
    b.add_resistor("R1", "a", "o", 1e3)
    b.add_capacitor("C1", "o", "gnd", 1e-9)
    b.add_resistor("R2", "o", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 10e-6, engine="trbdf2")
    assert r.newton_roundoff_accepts > 130
    t = np.asarray(r.times)
    ref = 5e11 * (1.0 - np.exp(-t / 0.5e-6))
    vo = np.asarray(r.v("o"))
    assert np.abs(vo - ref).max() / 5e11 < 1e-4
    assert abs(vo[-1] - ref[-1]) / 5e11 < 1e-9


@pytest.mark.parametrize("bleed", [None, "mid"])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_a_row_inside_tol_res_does_not_decline_the_roundoff_acceptance(integrator, bleed):
    """ll11_llc_resonant_converter at its own t_end (2 ms: the step ceiling is 2 us) is idle
    from its DC start until 4.6 us (S_hi holds mid and Cr at 400 V, every current ~1e-12 A).
    There S_hi opens: mid, res and prim are held only by 2 g_off = 2e-8 S, so Newton's step
    on their common mode is round-off / 2e-8 S (42 V at the step floor) while every row's
    residual is at its own rounding. The rectifier node sec2 (1e-27 A of terms) read its
    1.6e-31 A residual as 4.5e4 eps of its own scale, declined the acceptance down to h_min
    and aborted the run at 4.6 us on both integrators. A row inside the absolute tol_res is
    converged as the plain test reads it (only the dx test failed, which is what the
    acceptance judges): the run now crosses that dead band. It still stops at 9.6 us, where
    S_lo opens on the tank's 5.6 A with no body diode or C_oss (docs/known-limitations.md)."""
    import re  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(bench), str(bench / "tools")]
    import v1_reader  # noqa: PLC0415
    case = v1_reader.load(bench / "circuits/switching/isolated/ll11_llc_resonant_converter.yaml")
    b, sfn, _ = case.build()
    if bleed:
        # a 1 GOhm bleed from mid to ground is no path for the tank's amperes: the hint
        # must still name S_lo (it fell silent because any resistor counted as a path)
        b.add_resistor("Rbleed", bleed, "0", 1e9)
    kw = {"integrator": "esdirk43"} if integrator == "esdirk43" else {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p.simulate(b, case.t_end, engine="trbdf2", switch_fn=sfn,
                       initial_state=case._dc_start(b, sfn), **kw)
    except p.SimulationAborted as e:
        t_abort = float(re.search(r"at t = ([0-9.eE+-]+)", str(e)).group(1))
        assert t_abort > 9e-6, str(e)[:200]
        # the abort is the circuit's: it names the opened switch and the cure
        assert "'S_lo'" in str(e) and "give that current a path" in str(e), str(e)[-600:]
        # oracle for that claim, independent of the message: the tank carries
        # amperes into the opening (the run up to just before it is clean)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 9.59e-6, engine="trbdf2", switch_fn=sfn,
                           initial_state=case._dc_start(b, sfn), **kw)
        assert abs(np.asarray(r.i("Lleak_prim"))[-1]) > 1.0
    else:
        pytest.fail("ll11 finished: the abort this test grades did not happen")


@pytest.mark.parametrize("integrator", [None, "esdirk43"])
def test_a_budget_abort_on_a_capacitor_node_gets_no_lost_path_hint(integrator):
    # A 12 V boost with its output capacitor precharged to 300 V (25x the source),
    # aborted by max_newton_iterations=2: the high node is a capacitor node held to
    # ground by C and R, and the cause is the Newton budget, so the "inductor current
    # lost its path" hint must not appear (it did on both integrators before).
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "0", 12.0)
    b.add_inductor("L", "in", "sw", 100e-6)
    b.add_switch("S", "sw", "0", g_on=1e3, g_off=1e-9)
    b.add_shockley_diode("D", "sw", "o")
    b.add_capacitor("C", "o", "0", 10e-6, 300.0)
    b.add_resistor("R", "o", "0", 1e3)
    sf = p.make_pwm_switch_fn(frequency=100e3, duty=0.9, switch_idx=b.switch_index_of("S"),
                              num_switches=b.graph.num_switches)
    kw = {"integrator": integrator} if integrator else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.SimulationAborted) as ei:
            p.simulate(b, 1e-4, engine="trbdf2", switch_fn=sf, max_newton_iterations=2, **kw)
    assert "lost its path" not in str(ei.value) and "give that current a path" not in str(ei.value)


@pytest.mark.parametrize("extra", [None, "isrc_R"])
@pytest.mark.parametrize("integrator", [None, "esdirk43"])
def test_a_budget_abort_with_a_precharged_inductor_gets_no_lost_path_hint(integrator, extra):
    # The boost above with 5 A in L at t = 0 and the switch never on: sw sits one diode
    # drop above the 300 V capacitor, held to ground by the conducting diode and C. The
    # hint fired there (sw at 300.8 V, 25x the source) because any diode cut the path.
    # isrc_R: a 1 A source into 1 kOhm at a node h of its own (1000 V, the peak): the
    # resistor holds h (1e-3 S against 1e-9 S off-paths), yet the hint fired and named
    # S, which does not touch h.
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "0", 12.0)
    b.add_inductor("L", "in", "sw", 100e-6, 5.0)
    b.add_switch("S", "sw", "0", g_on=1e3, g_off=1e-9)
    b.add_shockley_diode("D", "sw", "o")
    b.add_capacitor("C", "o", "0", 10e-6, 300.0)
    b.add_resistor("R", "o", "0", 1e3)
    if extra:
        b.add_current_source("Ih", "0", "h", 1.0)
        b.add_resistor("Rh", "h", "0", 1e3)
    kw = {"integrator": integrator} if integrator else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(p.SimulationAborted) as ei:
            p.simulate(b, 1e-4, engine="trbdf2", max_newton_iterations=2, undriven="open", **kw)
    assert "lost its path" not in str(ei.value) and "give that current a path" not in str(ei.value)
