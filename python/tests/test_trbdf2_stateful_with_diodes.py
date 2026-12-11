"""Stateful devices next to a diode, on the variable-step engine.

TR-BDF2 settles the initial diode bits with a zero-time probe solve
before its first step, and re-probes at every diode event and gate
landing. Those probes go through `trap_solve`, which handed the
LINEAR part its step size and left the five stateful devices reading
`(dev_h, coss_h)` — assigned only inside the step loop, so 0 in the
settle and STALE in the probes.

A saturable inductor or a PMSM divides by that step in its stamp. In
any circuit with a diode — a flyback, a forward, an LLC, the
rectifier this test builds — the settle divided by zero and the
process died with SIGSEGV (measured, exit 139). A Coss produced NaN
diode bits instead, silently, because the settle discards the
solve's result. The refusal that used to keep saturable inductors off
this engine had been hiding it; PR #132 lifted the refusal and this
is what was underneath.

`trap_solve` now sets the pair itself, at the one choke point every
trapezoidal solve passes through — the same shape as the fixed
engine's `refresh_dt` fix.

WHY THE FIRST TESTS STOP AT 0.4 ms. They pin the settle and the
first turn-on (0.4 ms of a 1 kHz drive), which is what crashed; the
switched diode's TURN-OFF with an inductor in series is covered
separately further down.

That turn-off was once reported as a second engine defect: "a plain
linear L-D-RC rectifier lands at half the fixed engine's output". It
does not. The figure came from an unweighted `.mean()` over TR-BDF2's
adaptive grid, which clusters samples after each turn-off (3.04 V
sample mean vs 6.35 V time-weighted; the fixed engine gives 6.33 V).
`test_switched_diode_turn_off_with_series_inductor_on_trbdf2` shows
the engines agree once the average is time-weighted (see CHANGELOG
2.0.0 and `pulsim.time_average`). What remains real is narrower: a
femtosecond landing step after the turn-off puts a ~1.5 kV,
4.4e-12 s artefact on the INTERNAL node of the linear case (the
output is untouched) -- the strict xfail at the bottom. The flux
devices' former diode chatter is gone (6 events in 3 cycles).
"""

import math
import warnings

import numpy as np
import pytest

import pulsim as p


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


def _rectifier(kind):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", v_dc=0.0, v_amplitude=20.0,
                              frequency=1e3, phase=0.0)
    if kind == "gapped":
        b.add_gapped_core_inductor("Lc", "a", "m", N=25, Ae=76e-6, le=72e-3,
                                   lg=0.5e-3, B_sat=0.35)
    elif kind == "atan":
        b.add_saturable_inductor("Lc", "a", "m", 111e-6, 6.0, 1e-6)
    else:
        b.add_inductor("Lc", "a", "m", 111e-6)
    b.add_diode("D", "m", "o", 1e3, 1e-9, 0.7)
    b.add_resistor("R", "o", "gnd", 2.0)
    b.add_capacitor("C", "o", "gnd", 10e-6)
    return b


def _run(kind, engine, t_end, **extra):
    kw = (dict(dt=2e-7, **extra) if engine == "pwl"
          else dict(dt=4e-6, rtol=1e-6, atol=1e-9))
    res = p.simulate(_rectifier(kind), t_end=t_end, engine=engine, **kw)
    t = np.asarray(res.times)
    v_o = np.asarray(res.v("o"))
    i = np.asarray(res.i("Lc"))
    assert np.all(np.isfinite(v_o)) and np.all(np.isfinite(i))
    return t, v_o, i


@pytest.mark.parametrize("kind", ["atan", "gapped"])
def test_flux_device_beside_a_diode_settles_and_turns_on(kind):
    """Used to be exit 139. Through the settle and the first turn-on,
    up to but not including the first turn-off."""
    t_ref, v_ref, i_ref = _run(kind, "pwl", 0.4e-3)
    t_var, v_var, i_var = _run(kind, "trbdf2", 0.4e-3)
    assert i_ref.max() > 3.0                     # conducting hard
    if kind == "gapped":
        assert i_ref.max() > 8.0                 # and past the knee
    # Compare on the fixed grid: interpolate the variable trace.
    v_i = np.interp(t_ref, t_var, v_var)
    i_i = np.interp(t_ref, t_var, i_var)
    m = t_ref > 0.1e-3
    assert np.abs(v_i[m] - v_ref[m]).max() < 2e-2 * np.abs(v_ref).max()
    assert np.abs(i_i[m] - i_ref[m]).max() < 2e-2 * np.abs(i_ref).max()


def _pmsm_with_diode(engine):
    b = p.CircuitBuilder()
    for k, node in enumerate(("ua", "ub", "uc")):
        b.add_sine_voltage_source(f"Vs_{'abc'[k]}", node, "gnd",
                                  v_dc=0.0, v_amplitude=12.0,
                                  frequency=30.0,
                                  phase=-2.0 * math.pi / 3.0 * k)
    b.add_pmsm_mna("M1", "ua", "ub", "uc", "nn", "w", "th",
                   R_s=0.5, L_d=1e-3, L_q=3e-3, psi_pm=0.05,
                   pole_pairs=4, J=1e-3, B=1e-4)
    # An unrelated rectifier with NO series inductance, so the engine
    # has a diode to settle without the turn-off defect in play.
    b.add_sine_voltage_source("Vr", "r", "gnd", v_dc=0.0, v_amplitude=5.0,
                              frequency=1e3, phase=0.0)
    b.add_diode("Dr", "r", "rc", 1e3, 1e-9, 0.7)
    b.add_resistor("Rr", "rc", "gnd", 10.0)
    kw = (dict(dt=2e-7) if engine == "pwl"
          else dict(dt=4e-6, rtol=1e-6, atol=1e-9))
    res = p.simulate(b, t_end=0.02, engine=engine, **kw)
    w = np.asarray(res.v("w"))
    assert np.all(np.isfinite(w))
    return float(w[-1])


def test_pmsm_beside_a_diode_runs_on_trbdf2():
    """Same division, same crash; the PMSM stamp reads dev_h too."""
    ref = _pmsm_with_diode("pwl")
    got = _pmsm_with_diode("trbdf2")
    assert abs(ref) > 5.0
    # 3.7e-3 measured: the rectifier forces event probes the plain
    # PMSM run never sees, and each costs the adaptive engine a step.
    assert _rel(got, ref) < 8e-3, (got, ref)


def _dc(t, y, t0):
    """TIME-WEIGHTED average over [t0, t_end].

    Not `y[t > t0].mean()`. TR-BDF2's grid is adaptive and clusters
    hard around events — after a diode turn-off it takes tens of
    femtosecond-sized steps — so an unweighted mean over samples
    counts those instants as heavily as a microsecond of conduction.
    That metric, not the engine, is what said this rectifier "lands
    at half the fixed engine's output":

        kind     engine   sample mean   time-weighted
        linear   pwl           6.3295          6.3308
        linear   trbdf2        3.0408          6.3482
        atan     trbdf2        3.3101          6.3617
        gapped   trbdf2        9.7514          6.3494

    Sampled at fixed instants the two engines agree to four digits
    the whole way through (15.4227 vs 15.4219 at 0.2 ms, 3.1506 vs
    3.1506 at 0.53 ms, 0.0986 vs 0.0985 at 0.6 ms).
    """
    m = t >= t0
    tt, yy = t[m], y[m]
    return float(np.trapezoid(yy, tt) / (tt[-1] - tt[0]))


@pytest.mark.parametrize("kind", ["atan", "gapped"])
def test_the_fixed_step_default_runs_a_flux_device_behind_a_diode(kind):
    """F-Y-2 (closed by the restart line's flux-form jump test, 03c64ac5, merged 0261b7dc): the
    default run was refused ('the event moves saturable_inductor Lc by -4.52e-07 A in an
    instant' at 0.5312 ms; gapped -2.79e-07 A) - the residual of a located diode turn-off.
    Truth: the diode turns the core off at zero current, no jump: no record, and the DC output
    is the restart-less step's (measured 3.0e-5 relative apart, atan 6.34071 / 6.34090 V)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_rectifier(kind), t_end=3e-3, engine="pwl", dt=2e-7)
    assert list(r.reinit_records) == []
    t_ref, v_ref, _ = _run(kind, "pwl", 3e-3, discontinuity_restart=False)
    dc = _dc(np.asarray(r.times), np.asarray(r.v("o")), 2e-3)
    assert _rel(dc, _dc(t_ref, v_ref, 2e-3)) < 1e-4


@pytest.mark.parametrize("kind", ["linear", "atan", "gapped"])
def test_switched_diode_turn_off_with_series_inductor_on_trbdf2(kind):
    """The engines agree on this rectifier. They always did — the
    metric was wrong. Also pinned: the flux devices no longer chatter
    (this once reported 839,262 diode events for `atan` and 93,998 for
    `gapped`; it is 6 for all three now, which is 3 cycles x on+off)."""
    # release: the subject is trbdf2; its fixed-step reference with a flux
    # device is the restart-less step (the default agrees with it: F-Y-2 above)
    t_ref, v_ref, _ = _run(kind, "pwl", 3e-3, **(
        {} if kind == "linear" else {"discontinuity_restart": False}))
    t_var, v_var, _ = _run(kind, "trbdf2", 3e-3)
    dc_ref = _dc(t_ref, v_ref, 2e-3)
    dc_var = _dc(t_var, v_var, 2e-3)
    assert dc_ref > 5.0
    assert _rel(dc_var, dc_ref) < 2e-2, (dc_var, dc_ref)


def test_the_six_runs_agree_through_res_avg():
    """The PR #140 regression through the result's own measure: three
    inductor kinds on two engines, `res.avg("v(o)", 2e-3, 3e-3)`.
    Measured 2026-12-11: 6.3290 ... 6.3409 V, spread 1.9e-3 (the sample
    mean over trbdf2 reads 2.74 / 3.17 / 9.67 V)."""
    avgs = []
    # the 1.9e-3 whole-set spread is model to model (atan 6.341 V against
    # linear 6.330, gapped 6.329); per model the engines agree to ~4e-5
    for kind in ("linear", "atan", "gapped"):
        for engine in ("pwl", "trbdf2"):
            kw = (dict(dt=2e-7) if engine == "pwl"
                  else dict(dt=4e-6, rtol=1e-6, atol=1e-9))
            if engine == "pwl" and kind != "linear":
                kw["discontinuity_restart"] = False   # the reference above
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = p.simulate(_rectifier(kind), t_end=3e-3, engine=engine, **kw)
            avgs.append(res.avg("v(o)", 2e-3, 3e-3))
    assert min(avgs) > 5.0
    assert max(avgs) / min(avgs) - 1.0 < 3e-3, avgs
    for pwl_avg, trbdf2_avg in zip(avgs[::2], avgs[1::2]):
        assert trbdf2_avg == pytest.approx(pwl_avg, rel=5e-4), avgs


def test_no_kilovolt_artefact_on_the_internal_node():
    """Was a strict xfail: a diode turn-off landed up to 1e-4 h past its
    current zero left ~2 uA in the inductor with only g_off to go
    through, and the femtosecond steps that followed recorded the
    L*g_off mode (-1539 V). The turn-off is now bracketed until
    i/g_off is inside the run's voltage tolerance (DECISIONS 16)."""
    # rtol 2e-6 / atol 2e-9: the density rtol 1e-6 had before
    # update-trbdf2-error-control doubled the estimate (1460 V here). At
    # 1e-6 the new step sequence happens to miss the spike (20 V). The
    # default tolerances showed 1897 V; re-measured 2026-12-02 they show
    # 20.0 V, with and without dt=4e-6.
    _assert_internal_node_is_sane("linear", rtol=2e-6, atol=2e-9)


@pytest.mark.parametrize("kind", ["atan", "gapped"])
def test_a_flux_device_in_the_same_place_has_no_artefact(kind):
    """The saturable and gapped cores do NOT spike (20.1 V and 20.6 V
    peak): their L collapses as the current leaves, so 2L/h at the
    landing step is small. Only the constant-L inductor turns the
    residual microamps into kilovolts. Pinned so the fix for the
    linear case is not written in a way that regresses these."""
    _assert_internal_node_is_sane(kind)


def _assert_internal_node_is_sane(kind, rtol=1e-6, atol=1e-9):
    res = p.simulate(_rectifier(kind), t_end=3e-3, dt=4e-6, rtol=rtol,
                     atol=atol, engine="trbdf2")
    v_m = np.abs(np.asarray(res.v("m")))
    # Nothing in this circuit can exceed the 20 V source by much.
    assert float(v_m.max()) < 40.0, float(v_m.max())


# ---- gate edge beside a PWL diode, one stateful device each ----
# update-trbdf2-post-event-restart refreshes every device's derivative
# slot from the post-edge probe (the probe goes through trap_solve, so
# the device step and stage are set). Each run must complete, refresh
# at the gate edges, and agree with the fixed engine. A Newton probe at
# the edge can fail to converge (its step is far below the roundoff
# floor of the inductor row, add-newton-roundoff-acceptance); the
# refresh is then skipped, so the count is not one per edge. The
# Lauritzen case aborted at h_min before the refresh (t = 135 us).
# An IGBT-tail case is not here: in this circuit it aborts at h_min at
# the first turn-off with and without the refresh (the documented
# stall). The saturable-inductor buck has its own test below.
def _gated_buck(kind, engine):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    load = "out"
    if kind == "coss":
        b.add_nonlinear_capacitor("Cj", "vin", "sw", 1e-9, 1.0)
    elif kind == "lauritzen":
        b.add_lauritzen_diode("DL", "out", "x")
        load = "x"
    b.add_resistor("RL", load, "gnd", 2.0)
    n, k, T = b.graph.num_switches, b.switch_index_of("S"), 1e-5

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, bool((t / T) - np.floor(t / T + 1e-9) < 0.5 - 1e-9))
        return m
    # trbdf2 at the defaults. Until the failed cascade probes were
    # handled (TR-BDF2 event follow-up) the Lauritzen case stalled at
    # h_min at t = 15 us here and ran at doubled tolerances.
    kw = dict(dt=T / 400) if engine == "pwl" else {}
    return p.simulate(b, t_end=20 * T, engine=engine, switch_fn=fn, **kw)


@pytest.mark.parametrize("kind", ["coss", "lauritzen"])
def test_gate_edge_refreshes_a_stateful_device(kind):
    var = _gated_buck(kind, "trbdf2")
    st = var._trbdf2_stats
    assert st["n_gate_events"] >= 38
    assert st["n_derivative_refreshes"] >= st["n_gate_events"] // 2
    ref = _gated_buck(kind, "pwl")
    out = []
    for r in (var, ref):
        t = np.asarray(r.times)
        v = np.asarray(r.v("out"))
        assert np.all(np.isfinite(v))
        m = t > 10e-5
        out.append(np.trapezoid(v[m], t[m]) / (t[m][-1] - t[m][0]))
    assert _rel(out[0], out[1]) < 2e-2


def test_saturable_buck_inductor_keeps_its_current_at_turn_off():
    """A saturable inductor as the buck's own inductor. The edge
    cascade's probe is a 2e-16 s trap step, where 2L/h = 1e12 ohm puts
    one ulp of inductor current far above Newton's absolute tolerances.
    A failed probe's state was its warm start; the cascade decided the
    diode bits on it, the freewheeling diode never turned on and one
    step under all-OFF bits cut 10 A to zero (7.68 V reported, 11.13 V
    measured with roundoff acceptance off and the fix removed). Probes
    now climb 100x per Newton failure and a cascade with no converged
    probe refuses by name; the C++ test "a failed Newton probe at a
    gate edge is retried" runs it with roundoff acceptance off."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_saturable_inductor("L", "sw", "out", 100e-6, 20.0, 10e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    b.add_resistor("RL", "out", "gnd", 2.0)
    n, k, T = b.graph.num_switches, b.switch_index_of("S"), 1e-5

    def fn(t):
        m = p.SwitchStateMask(n)
        m.set(k, bool((t / T) - np.floor(t / T + 1e-9) < 0.5 - 1e-9))
        return m
    res = p.simulate(b, t_end=20 * T, engine="trbdf2", switch_fn=fn)
    t = np.asarray(res.times)
    v = np.asarray(res.v("out"))
    m = t > 10 * T
    tw = float(np.trapezoid(v[m], t[m]) / (t[m][-1] - t[m][0]))
    # engine='pwl', dt = T/400: 12.8491 V; trbdf2 measured 12.8507 V.
    assert abs(tw - 12.8491) < 1e-3 * 12.8491, tw
    assert res._trbdf2_stats["n_gate_events"] >= 38
