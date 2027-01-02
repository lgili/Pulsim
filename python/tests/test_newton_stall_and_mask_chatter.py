"""Two engine defects, characterised: the Newton stall at h_min and
the diode-mask chatter inside Newton.

Both were queued as "the absolute tolerances are too tight at a stiff
step". Measurement says they are two different defects, and that the
absolute step tolerance is LOAD-BEARING.

DEFECT 1 — TR-BDF2 stalls at h_min after a hard switching edge.
`test_saturable_transformer.py::test_engines_agree_below_saturation`
(a strict xfail) aborts with

    Newton failed at t = 4e-06 with h already at h_min —
    failed to converge after 50 iterations
    (||dx||_inf = 8.787e-08 worst at node T1.pm,
     ||residual||_inf = 7.629e-06 worst at the branch equation of
     current through inductor T1.m)

T1.m is a LINEAR inductor row, stamped in conductance form and so
scaled by 2L/h: at h_min that residual is a current error of ~1e-13 A.
The circuit is 48 V, so the step is nine converged digits. Both norms
are at their noise floor and the run aborts anyway, because
`tol_newton_dx` and `tol_newton_res` are ABSOLUTE
(solver/options.hpp:83-87). `nonlinear_solve.hpp` already carries a
scale-relative RESIDUAL acceptance — gated behind the absolute step
test, so it never fires here.

Three ways to make the step test scale-aware were implemented and
measured; all three are refuted, which is why this is pinned:

* dx scaled by the RHS norm (the scale the residual branch uses):
  far too loose. |b_constant| reaches ~1e7 at a landing step, so the
  gate becomes 1e-9·1e7 = 1e-2 — a ten-millivolt step accepted as
  converged. The flyback then returned 3.53 V against the fixed
  engine's 15.31 V, and the TR-BDF2 controller ground on a Lauritzen
  recovery until max_steps (10 M steps; the suite went from 168 s to
  602 s), because every accepted-but-unconverged iterate perturbs the
  LTE estimate the step controller runs on.
* dx scaled by the SOLUTION norm: too tight. The stall sits at
  8.787e-08 on a 48 V circuit and 1e-9·48 = 4.8e-08 still rejects it.
* dx per unknown, SPICE-style (|dx_i| <= 1e-6·|x_i| + abstol): clears
  the stall, and breaks something that matters. The DC
  operating-point cascade depends on the absolute test to FAIL:
  `test_dc_operating_point.py::test_gmin_stepping_solves_what_the_direct_solve_cannot`
  pins that the direct solve cannot do a stiff diode chain, so `auto`
  falls through to gmin stepping. With the relative test the direct
  solve "converges" — residual 1.07e-11, genuinely a root — to a
  DIFFERENT root, 10.67 V away from the homotopy's answer, and the
  cascade stops there. Five tests (3 Python, 2 C++) pin that
  fall-through. An absolute step test is what keeps Newton from
  stopping on a spurious branch of a multi-root system, so making it
  relative trades an abort for a silent wrong operating point.

What that leaves: the fix was NOT a tolerance change. Cured in the
TR-BDF2 event follow-up: the zero-time diode cascades decided the diode
bits on probes whose Newton solve had FAILED (the warm start, read as a
state). Probes are now retaken longer and a cascade with no converged
probe refuses by name; the flyback completes at 15.3104 V against
15.31 V on the fixed engine.

DEFECT 2 — the fixed engine failed at 20, 10, 5 and 2 ns in the PSFB
rectifier whenever a Newton device is in the primary. This was filed as
diode-mask chatter inside Newton; measurement says otherwise. Neither
engine decides a diode inside Newton (the mask is fixed for the whole
solve), and the failing solve bounces the iterate by 0.01-8 V at nodes
vout and rect_neg while the residual sits at its round-off floor
(1e-11 A). The secondary is held to ground only by the preflight's
1 GOhm tie and, with the rectifier off, the output by 1e-9 S OFF diodes:
its potential is a near-null direction of the Jacobian, and the delta
form J dx = -f turns the residual's rounding into a step of
rounding / 1e-9 S every iteration, so the absolute dx test never passes.
An explicit 10 MOhm tie from rect_neg to ground made the same circuit run
at 10 and 2 ns. A linear primary never runs Newton, so it never checks
dx.

The cure: a step whose Newton failure survives the whole dt-halving
ladder walks the ladder once more with each failed solve retried in
Newton's direct form (x solved from a right-hand side with no cancelling
J x term), which reached a bit-for-bit fixed point in two iterations;
its acceptance tests are the delta form's. A run that completed before
never takes that second walk. The saturable primary now runs at 20, 10
and 5 ns and reads the linear primary's value within 0.14 % at each step
(1.5-2 ms averages: -0.14, -0.08 and -0.004 %).

A third walk retries what the direct form cannot finish with the
preflight's tie of the isolated secondary stiffened to 1 kOhm (as the
island's only path to ground it carries no current in exact arithmetic),
accepting a solve when the original equations' residual passes the
existing test (their step test does not: the tie sets the island's
potential), and warns. The
hysteretic primary now runs at 20 and 10 ns. Still open: hysteretic at 5
and 2 ns, saturable at 2 ns. Tied, the direct form still cycles with
period 2 (by 0.5-1.5 mV) in a part held only by OFF devices (1e-9 S
against ~1e6 S companions), which no tie makes exact; pinned below.
release: all of this is the restart-less fixed step's (2.0, and
next_defaults.legacy()); with the release defaults every primary runs at
10, 5 and 2 ns without the retry.
"""

from __future__ import annotations

import sys
from pathlib import Path
import warnings

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "tools"))
import next_defaults  # noqa: E402

V_BUS, F_PWM, PHASE = 100.0, 100e3, 1.0
N_PRIMARY, L_M_PATH, A_CORE, L_GAP = 12, 0.10, 3.5e-4, 1.5e-3


def _psfb(primary, rectifier="pwl"):
    """The plant of examples/scripts/run_psfb_hysteretic_inloop.py,
    with the primary inductor and the rectifier diode kind swapped."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vbus", "vbus", "gnd", V_BUS)
    for name, frm, to in [("HS_A", "vbus", "mid_a"), ("LS_A", "mid_a", "gnd"),
                          ("HS_B", "vbus", "mid_b"), ("LS_B", "mid_b", "gnd")]:
        b.add_switch(name, frm, to, g_on=1e3, g_off=1e-9)
    for name, a, c in [("D_HS_A", "mid_a", "vbus"), ("D_LS_A", "gnd", "mid_a"),
                       ("D_HS_B", "mid_b", "vbus"), ("D_LS_B", "gnd", "mid_b")]:
        b.add_diode(name, a, c, 1e3, 1e-9)
    if primary == "hysteretic":
        p.add_hysteretic_inductor(
            b, name="L_leak", from_node="mid_a", to_node="pri_pos",
            params=p.reference_material("ferrite_n87"), N_turns=N_PRIMARY,
            l_m=L_M_PATH, A_core=A_CORE, l_gap=L_GAP)
    elif primary == "saturable":
        b.add_saturable_inductor("L_leak", "mid_a", "pri_pos", 37.7e-6, 30.0, 1e-6)
    else:
        b.add_inductor("L_leak", "mid_a", "pri_pos", 37.7e-6)
    b.add_transformer("T1", p_from="pri_pos", p_to="mid_b",
                      s_from="sec_pos", s_to="sec_neg",
                      L_p=40e-6, L_s=10e-6, k=0.99)
    quad = [("D1", "sec_pos", "rect_pos"), ("D2", "sec_neg", "rect_pos"),
            ("D3", "rect_neg", "sec_pos"), ("D4", "rect_neg", "sec_neg")]
    for name, a, c in quad:
        if rectifier == "shockley":
            b.add_shockley_diode(name, a, c, I_S=1e-12)
        else:
            b.add_diode(name, a, c, 1e3, 1e-9)
    b.add_inductor("L_out", "rect_pos", "vout", 100e-6)
    b.add_capacitor("C_out", "vout", "rect_neg", 47e-6)
    b.add_resistor("R_L", "vout", "rect_neg", 10.0)
    return b


def _sim(primary, dt, rectifier="pwl", r_ground=None):
    """``r_ground``: an explicit resistor from the floating output's
    negative rail to ground (then the preflight adds no tie)."""
    b = _psfb(primary, rectifier)
    if r_ground is not None:
        b.add_resistor("R_ground", "rect_neg", "gnd", r_ground)
    sw = p.make_phase_shift_full_bridge_fn(
        switching_frequency=F_PWM, phase_shift=PHASE,
        leg_a_hs_idx=0, leg_a_ls_idx=1, leg_b_hs_idx=2, leg_b_ls_idx=3,
        num_switches=b.graph.num_switches, dead_time=100e-9)
    return p.simulate(b, t_end=0.2e-3, dt=dt, switch_fn=sw, engine="pwl")


def _run(primary, dt, rectifier="pwl"):
    return float(np.asarray(_sim(primary, dt, rectifier).v("vout"))[-1])


def _v_out(res):
    """The output across C_out (the floating output's own reference)."""
    return float(np.asarray(res.v("vout"))[-1] - np.asarray(res.v("rect_neg"))[-1])


def test_at_a_moderate_step_every_primary_agrees():
    """The control: at 50 ns all three run and land together, so the
    Newton devices are not the problem per se."""
    v = {k: _run(k, 50e-9) for k in ("linear", "saturable", "hysteretic")}
    assert v["saturable"] == pytest.approx(v["linear"], rel=0.01), v
    assert v["hysteretic"] == pytest.approx(v["linear"], rel=0.05), v


# release: both primaries survive the step under the release defaults (it
# aborted near t = 1.5 us at 10, 5 and 2 ns on 2.0: the legacy cells below).
# Last v(vout), re-measured 2026-12-04 (the same on 59baa934 and after the
# integration-11 merge; the 2026-11-23 figures were older): saturable 6.8581 /
# 6.8831 / 6.8628 V at 10 / 5 / 2 ns; hysteretic 6.6888 / 6.7179 / 6.7605 V;
# linear 6.8509 V. The hysteretic core's loop loss lowers the output: its
# reference is its own run at 50 ns, 6.7001 V (measured 1.7e-3 from it).
@pytest.mark.parametrize("primary,ref,rel", [("saturable", "linear", 0.02),
                                             ("hysteretic", "hysteretic", 5e-3)])
def test_a_newton_device_survives_a_stiff_step(primary, ref, rel):
    v = _run(primary, 10e-9)
    assert v == pytest.approx(_run(ref, 10e-9 if ref == "linear" else 50e-9), rel=rel), v


@pytest.mark.parametrize("primary", ["saturable", "hysteretic"])
def test_a_newton_device_survives_2ns_on_the_release_defaults(primary):
    """release: the smallest step the legacy cells below abort at runs under
    the release defaults. Measured 6.8628 / 6.7605 V against the same
    primary at 50 ns (6.8635 / 6.7001 V): 1e-4 and 0.9 %. The
    last sample moves with dt by 0.7 % on the linear primary (6.8509 /
    6.8759 / 6.8986 V at 10 / 5 / 2 ns) and 0.9 % on the hysteretic one, so
    this is not an accuracy check: the 2 % bound only refuses a wrong
    waveform, and an abort is the miss this cell is for."""
    v = _run(primary, 2e-9)
    assert v == pytest.approx(_run(primary, 50e-9), rel=0.02), v


# release: the direct-form retry's cells are the restart-less fixed step's
# (the release defaults never reach the retry on this circuit, above), so
# they run under next_defaults.legacy().
@pytest.mark.parametrize("dt", [10e-9, 5e-9])
def test_a_saturable_primary_survives_a_stiff_step(dt):
    """Aborted at 1.5 us before the direct-form retry; now runs and lands
    on the linear primary at the same step (measured: +0.004 % at 10 ns,
    +0.04 % at 5 ns; the bound is 1 %)."""
    with next_defaults.legacy():
        v = _run("saturable", dt)
        assert v == pytest.approx(_run("linear", dt), rel=0.01), v


@pytest.mark.parametrize("dt", [20e-9, pytest.param(10e-9, marks=pytest.mark.xfail(
    strict=False, raises=p.SimulationAborted,
    reason="round-off draw under the 2.x defaults: 5 of 24 perturbations at 1e-12 abort at 10 ns "
           "(open; fuzz seeds 0..20 on 2026-12-11: 3 of 21 abort, the nominal run passes)"))])
def test_a_hysteretic_primary_runs_with_the_floating_subnet_tied(dt):
    """Aborted before the tie retry (the direct form flips between two
    iterates); now the third ladder walk stiffens the preflight's tie of
    the isolated secondary, says so once, and lands within 1 % of the same
    circuit with an explicit 1 kOhm from rect_neg to ground (measured:
    -0.19 % at 20 ns, -0.16 % at 10 ns over 1.5-2 ms) and within 2 % of
    its own 50 ns value. release: the tie retry is the restart-less fixed
    step's last walk (with the release defaults this circuit completes
    without it), so the cell runs under next_defaults.legacy().
    Whether a step reaches the tie walk is decided at round-off: Linux
    (CI, 2026-12-05) completes the 20 ns cell by re-taking 26 steps at a
    smaller step and never ties, and with V_BUS, A_CORE and L_GAP moved by
    1e-12 macOS ties on 11 of 24 draws at 20 ns and on 15 of 24 at 10 ns
    (4 run without, 5 abort: that cell is not strict). A tie taken must be
    said once and bounded; a run without one must say nothing. The values
    held on every completed draw of both paths. The release defaults took
    no tie and no abort on 24 of 24 draws at both steps."""
    with next_defaults.legacy():
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = _sim("hysteretic", dt)
        said = sum("floating subnet tied" in str(w.message)
                   and issubclass(w.category, RuntimeWarning) for w in rec)
        c = res.counters
        if c["newton_tie_accepts"]:
            assert said == 1, said
            # what was accepted left at most this on the original equations; the
            # scale-relative test bounds it by 1e-9 * max(|x|, |b|) (|b| ~ 1e7)
            assert 0 < c["newton_tie_residual_max"] < 1e-9 * 1e7, c
            assert res.diagnostics["newton_tie"]["accepts"] == c["newton_tie_accepts"]
        else:
            assert said == 0 and c["newton_tie_residual_max"] == 0.0, c
        v = _v_out(res)
        assert v == pytest.approx(_v_out(_sim("hysteretic", dt, r_ground=1e3)), rel=0.01), v
        assert v == pytest.approx(_v_out(_sim("hysteretic", 50e-9)), rel=0.02), v


def test_the_tie_walk_is_reached_on_some_round_off_draw(monkeypatch):
    """The tie walk's own bookkeeping, which one run reaches or not by
    round-off (the test above): the first of 16 draws at 1e-12 that ties is
    checked. macOS ties on 11 of 24 draws at 20 ns and 15 of 24 at 10 ns, so
    no tie in 16 is a 1e-5 event; a 10 ns draw that aborts is skipped."""
    this, rng = sys.modules[__name__], np.random.default_rng(5)
    base = {k: getattr(this, k) for k in ("V_BUS", "A_CORE", "L_GAP")}
    with next_defaults.legacy():
        for i in range(16):
            for k, v in base.items():
                monkeypatch.setattr(this, k, v * (1 + rng.uniform(-1, 1) * 1e-12))
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                try:
                    res = _sim("hysteretic", 20e-9 if i % 2 == 0 else 10e-9)
                except p.SimulationAborted:
                    continue
            c = res.counters
            if c["newton_tie_accepts"]:
                assert sum("floating subnet tied" in str(w.message) for w in rec) == 1
                assert 0 < c["newton_tie_residual_max"] < 1e-9 * 1e7, c
                assert res.diagnostics["newton_tie"]["accepts"] == c["newton_tie_accepts"]
                return
    pytest.fail("no draw of 16 reached the tie walk")


@pytest.mark.parametrize("primary,dt", [("saturable", 10e-9),
                                        # release: the hysteretic cells the tie test above
                                        # runs under legacy() need no tie with the defaults
                                        ("hysteretic", 20e-9), ("hysteretic", 10e-9)])
def test_a_completed_run_takes_no_tie(primary, dt):
    """The tie retry is the last walk of a step that would abort: a run
    that completed before never reaches it."""
    c = _sim(primary, dt).counters
    assert c["newton_tie_accepts"] == 0, c
    assert c["newton_tie_residual_max"] == 0.0, c


# Whether the direct form reaches a fixed point or cycles is decided at
# round-off, so these still-open aborts are not strict.
# Fuzz seeds 0..20 (ulp-perturbed R and C, macOS, 2026-12-11): saturable 2 ns
# aborts on 12 of 21 seeds, hysteretic 5 ns on 6 of 21 (nominal: both pass).
@pytest.mark.xfail(strict=False,
                   reason="the run still aborts (hysteretic 2 ns at 1.5 us; "
                          "on 2 ms runs saturable 2 ns at 1.61 ms and "
                          "hysteretic 5 ns at 391 us, so these 0.2 ms runs may "
                          "pass): with the secondary's tie stiffened the direct "
                          "form still cycles with period 2 (by 0.5-1.5 mV, "
                          "residual 3e-9-1e-8 A) in a part held only by OFF "
                          "devices (1e-9 S against ~1e6 S companions), where no "
                          "tie is exact; see the module docstring")
@pytest.mark.parametrize("primary,dt", [("saturable", 2e-9),
                                        ("hysteretic", 5e-9),
                                        ("hysteretic", 2e-9)])
def test_a_newton_device_survives_a_stiffer_step(primary, dt):
    with next_defaults.legacy():
        v = _run(primary, dt)
        assert v == pytest.approx(_run("linear", dt), rel=0.05), v


def test_the_control_smooth_diodes_make_the_same_circuit_converge():
    """Swap only the rectifier's four PWL diodes for smooth Shockley
    junctions and the saturable primary runs at 10 ns and agrees with
    the linear reference. (This was read as proof of a mask chatter; the
    measured cause is the floating output's potential, see above.)"""
    v_lin = _run("linear", 10e-9, rectifier="shockley")
    v_sat = _run("saturable", 10e-9, rectifier="shockley")
    assert v_sat == pytest.approx(v_lin, rel=0.005), (v_sat, v_lin)


# V_out references, tied: linear 6.78870 V (trbdf2 rtol 1e-7 and the exact engine's last
# sample agree); saturable 6.797498 V (this run at 5 and 2 ns, to 1e-6; trbdf2 aborts on it)
@pytest.mark.parametrize("primary,v_ref", [("linear", 6.78870), ("saturable", 6.797498)])
def test_the_split_on_a_tied_secondary_has_no_late_turn_off(primary, v_ref):
    """Restart rule + split at 10 ns. On the preflight's 1 GOhm tie the floating
    output sets the shortest piece to 0.62 dt, so a rectifier turn-off up to that
    close to a step end is taken there carrying its current (8.9 mA through the
    OFF diodes: a -1.73e7 V right limit at pri_pos, or ~1e-9 J cut records on the
    saturable primary; docs/known-limitations.md). The documented workaround, a
    resistor from rect_neg to ground, makes it 0.0036 dt: no warning, no record,
    and V_out on its converged value."""
    b = _psfb(primary)
    b.add_resistor("R_ground", "rect_neg", "gnd", 1e7)
    sw = p.make_phase_shift_full_bridge_fn(
        switching_frequency=F_PWM, phase_shift=PHASE,
        leg_a_hs_idx=0, leg_a_ls_idx=1, leg_b_hs_idx=2, leg_b_ls_idx=3,
        num_switches=b.graph.num_switches, dead_time=100e-9)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=0.2e-3, dt=10e-9, switch_fn=sw, engine="pwl",
                         discontinuity_restart=True, enable_substep_state_correction=True)
    assert not [str(w.message) for w in rec if "reached" in str(w.message)]
    assert len(res.reinit_records) == 0
    assert res.counters["split_piece_min_dt"] < 0.01
    t = np.asarray(res.times)
    d = np.asarray(res.v("vout")) - np.asarray(res.v("rect_neg"))
    m = t >= 0.19e-3
    # the last period's time average (measured within 1e-6 of v_ref; untied it was
    # -0.10 / +0.21 / +0.03 % off at 10 / 5 / 2 ns on the linear primary)
    assert np.trapezoid(d[m], t[m]) / (t[m][-1] - t[m][0]) == pytest.approx(v_ref, rel=1e-4)


def _release(b, dt, switch_fn, recorders=()):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=0.2e-3, dt=dt, switch_fn=switch_fn, engine="pwl",
                         discontinuity_restart=True, enable_substep_state_correction=True,
                         recorders=list(recorders))
    return res, [str(w.message) for w in rec if "reached" in str(w.message)]


# the untied bridge's late rectifier turn-off at 10 ns (the step after it)
_T_LATE, _WIN = 125.76e-6, (125.0e-6, 126.0e-6)


def test_a_late_turn_off_row_is_not_read_as_a_value_of_the_run():
    """Untied, 10 ns: a rectifier turn-off 0.62 dt from the step end is taken
    there with its leftover kept; its solved right limit read that current
    through the OFF diodes (-1.73e7 V at pri_pos). The next step starts from
    the states, not that row: it is not published, so no reader interpolates
    toward it or counts it (res.at, res.minmax, the in-loop recorder, the
    overvoltage warning)."""
    b = _psfb("linear")
    sw = p.make_phase_shift_full_bridge_fn(
        switching_frequency=F_PWM, phase_shift=PHASE,
        leg_a_hs_idx=0, leg_a_ls_idx=1, leg_b_hs_idx=2, leg_b_ls_idx=3,
        num_switches=b.graph.num_switches, dead_time=100e-9)
    rec = p.Recorder("w", ["v(pri_pos)"], keep="none", windows=[_WIN])
    res, reached = _release(b, 10e-9, sw, [rec])
    assert not reached
    t = np.asarray(res.times)
    v = np.asarray(res.v("pri_pos"))
    k = int(np.searchsorted(t, _T_LATE - 1e-15))
    assert t[k] == pytest.approx(_T_LATE, rel=1e-9)
    # the late turn-off itself, in the step that ends there (else the test proves nothing)
    assert any(not c.new_state and 0.0 < _T_LATE - c.t_estimated < 10e-9
               for c in res.commutation_events)
    ri = list(res.right_limit_index)
    # that row alone, the other events keep theirs (18 to 163 rows over 40 value draws at a
    # few ulps before this change's stalled-pin rule, 26 to 178 after: the regime the
    # bridge's round-off picks; at least 20 on every draw after)
    assert k not in ri and len(ri) >= 20
    # a late row is withheld (counters' right_limit_late; 47 to 54 on 61 value draws), and one
    # whose solve fails is counted once as any failed row (right_limit_late_failed, 0 to 43:
    # which pins converge is the round-off's regime). The other fallbacks plus the published
    # rows do not depend on that regime: 183 to 197 over those draws (the fallbacks alone 19
    # to 199). Late failures left uncounted, or counted twice, move that sum by their number:
    # bounds 180 and 200 catch it in the regimes where they number 15 to 43;
    # with 0 to 2 of them only the counters themselves tell
    c = res.counters
    assert 1 <= c["right_limit_late"] and 0 <= c["right_limit_late_failed"] <= c["right_limit_late"]
    assert c["right_limit_late_failed"] <= res.n_right_limit_fallbacks
    assert 180 <= res.n_right_limit_fallbacks - c["right_limit_late_failed"] + len(ri) <= 200
    lo, hi = sorted((v[k], v[k + 1]))
    band = 1e-6 * (1.0 + abs(lo) + abs(hi))
    mid = res.at("v(pri_pos)", 0.5 * (t[k] + t[k + 1]))
    assert lo - band <= mid <= hi + band
    m = (t >= _WIN[0]) & (t <= _WIN[1])
    lo, hi = v[m].min(), v[m].max()
    band = 1e-6 * (1.0 + abs(lo) + abs(hi))
    rmin, rmax = res.minmax("v(pri_pos)", *_WIN)
    assert lo - band <= rmin and rmax <= hi + band
    w = res.recorded["w"].windows["v(pri_pos)"]
    assert lo - band <= w["min"][0] and w["max"][0] <= hi + band


def test_the_untied_bridge_minmax_stays_in_its_stored_range():
    """A gate edge's right limit pinned L_leak and the primary (in series
    through pri_pos) and, with D2 / D3 ON, the secondary and L_out (in series
    through them): the voltage there read the g_off leak, -48.7 / +356 V at
    pri_pos (stored -13.9..115.8 V). Those currents are no longer pinned."""
    b = _psfb("linear")
    sw = p.make_phase_shift_full_bridge_fn(
        switching_frequency=F_PWM, phase_shift=PHASE,
        leg_a_hs_idx=0, leg_a_ls_idx=1, leg_b_hs_idx=2, leg_b_ls_idx=3,
        num_switches=b.graph.num_switches, dead_time=100e-9)
    res, _ = _release(b, 10e-9, sw)
    v = np.asarray(res.v("pri_pos"))
    rmin, rmax = res.minmax("v(pri_pos)")
    assert v.min() - 1e-6 * abs(v.min()) <= rmin and rmax <= v.max() * (1 + 1e-6)


def test_the_tied_bridge_gate_edges_read_no_overvoltage():
    """5 ns, 10 MOhm from rect_neg to ground: a phase-shift edge inside a step
    read -7.0e4 V at pri_pos (61.59 us; the exact engine's right limit there is
    100.19 V) and warned; +2.6e4 / +9.5e3 V at 111.49 / 181.49 us."""
    b = _psfb("linear")
    b.add_resistor("R_ground", "rect_neg", "gnd", 1e7)
    sw = p.make_phase_shift_full_bridge_fn(
        switching_frequency=F_PWM, phase_shift=PHASE,
        leg_a_hs_idx=0, leg_a_ls_idx=1, leg_b_hs_idx=2, leg_b_ls_idx=3,
        num_switches=b.graph.num_switches, dead_time=100e-9)
    rec = p.Recorder("r", ["v(pri_pos)"])
    res, reached = _release(b, 5e-9, sw, [rec])
    assert not reached
    v = np.asarray(res.v("pri_pos"))
    lo, hi = v.min(), v.max()   # -0.63 .. 100.62 V
    # margin: 1 % of the stored span (1.0 V); the rows measured within 2.2 mV of the
    # exact engine's right limits, the defect was 7e4 V
    band = 0.01 * (hi - lo)
    rmin, rmax = res.minmax("v(pri_pos)")
    assert lo - band <= rmin and rmax <= hi + band
    a = res.recorded["r"]
    ev, right = np.asarray(a.event_t), np.asarray(a.event_right["v(pri_pos)"])
    assert np.all((right >= lo - band) & (right <= hi + band))
    (k,) = np.flatnonzero(np.abs(ev - 61.5915494309e-6) < 1e-12)
    assert right[k] == pytest.approx(100.1916, abs=band)   # the exact engine's right limit


def _series_through_a_diode(**kw):
    """L1 -> ON diode -> transformer primary, an always-OFF switch at the diode's
    anode (its only other path): {m, n} is a node set only L1, the primary and
    OFF devices feed. A half bridge drives it at 100 kHz."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 100.0)
    b.add_switch("S", "in", "a", g_on=1e3, g_off=1e-9)
    b.add_switch("S2", "gnd", "a", g_on=1e3, g_off=1e-9)
    b.add_inductor("L1", "a", "m", 10e-6)
    b.add_diode("D", "m", "n", 1e3, 1e-9)
    b.add_switch("Sx", "m", "gnd", g_on=1e3, g_off=1e-9)
    b.add_transformer("T", p_from="n", p_to="out", s_from="s", s_to="gnd",
                      L_p=40e-6, L_s=10e-6, k=0.95)
    b.add_resistor("Rs", "s", "gnd", 10.0)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    i_s, i_s2 = b.switch_index_of("S"), b.switch_index_of("S2")

    def sw(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        hi = (t % 10e-6) < 5e-6
        m.set(i_s, hi)
        m.set(i_s2, not hi)
        return m
    rec = p.Recorder("r", ["v(m)", "v(a)", "v(out)", "v(s)", "i(L1)"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end=200e-6, dt=10e-9, switch_fn=sw, recorders=[rec],
                         engine="pwl", **kw)
    return res, res.recorded["r"]


@pytest.mark.parametrize("kw", [{}, dict(discontinuity_restart=True),
                                dict(discontinuity_restart=True,
                                     enable_substep_state_correction=True)],
                         ids=["pwl", "rule", "rule+split"])
def test_a_node_set_fed_only_by_inductors_divides_by_inductance(kw):
    """At each leg edge L1 and the primary carry one current (the OFF switch's
    1 nS aside), so they share v(a) - v(out) by inductance: with the secondary at
    its row voltage v_s, di/dt = (v_a - v_out - i/g_on - (M/L_s) v_s) /
    (L1 + L_p - M^2/L_s) and v_m = v_a - L1 di/dt. The rule's right limit pinned
    both currents and read the leak: v_m stayed at its left value (28 V off)."""
    res, a = _series_through_a_diode(**kw)
    R = {n: np.asarray(a.event_right[n]) for n in ("v(m)", "v(a)", "v(out)", "v(s)", "i(L1)")}
    lp, ls, k1, l1 = 40e-6, 10e-6, 0.95, 10e-6
    mm = k1 * np.sqrt(lp * ls)
    on = np.abs(R["i(L1)"]) > 1e-3   # the diode conducts
    assert on.sum() >= 30
    di = (R["v(a)"] - R["v(out)"] - R["i(L1)"] / 1e3 - mm * R["v(s)"] / ls) / (l1 + lp - mm * mm / ls)
    expected = R["v(a)"] - l1 * di
    # bound: 1e-4 of the largest stored v(m) (95 V): measured 6e-6 V (rule) and
    # 1.6e-4 V (pwl, the sample's own right limit); the formula neglects the
    # 1 nS leaks (1e-7 A). The pinned row read 28 V off.
    bound = 1e-4 * np.max(np.abs(res.v("m")))
    assert np.max(np.abs(R["v(m)"][on] - expected[on])) <= bound


@pytest.mark.parametrize("split", [False, True], ids=["rule", "rule+split"])
def test_a_cut_set_row_reads_its_currents_at_the_instant_not_one_eps_later(split):
    """inductor_chain_step: 5 V -> 100 Ohm -> 10 mH -> out -> 20 mH, both currents 0 at t = 0.
    The row's {out} set is cut, so the currents are published at 0 while n1 would read the
    ε step's current through the 100 Ohm: 4.99998 V (rule+split) and 3.33332 V at out before
    the extrapolation over ε; the row is 5 V and 5·2/3 exactly (measured 3.4e-11 relative)."""
    import sys
    from pathlib import Path
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(bench), str(bench / "tools")]
    import v1_reader
    case = v1_reader.load(bench / "circuits/magnetics/inductor_chain_step.yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = case.run("pwl", discontinuity_restart=True, enable_substep_state_correction=split)
    assert list(res.right_limit_index)[:1] == [0]
    row = np.asarray(res.right_limit_states)[0]
    v = {n: row[i] for i, n in enumerate(("in", "n1", "out"))}
    assert v["in"] == pytest.approx(5.0, rel=1e-6)   # the source past its 1 ns edge at ε
    # bound 1e-6 relative (the cross-platform floor for a pin): a miss reads 3.5e-6 (n1) / 3.4e-6 (out)
    assert v["n1"] == pytest.approx(5.0, rel=1e-6)
    assert v["out"] == pytest.approx(5.0 * 2.0 / 3.0, rel=1e-6)


def test_a_real_overvoltage_still_warns_and_shows_in_minmax():
    """The control: an inductor's switch opens into 1 kOhm at 0.1 ms with
    6.3 A (from a 1 V source). The right limit there, 6.3 kV, is the state
    the next step starts from (the current continuous, the voltage i*R): it
    is still published, warns, and is min/max's peak."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R", "in", "a", 0.1)
    b.add_inductor("L", "a", "sw", 1e-5)
    b.add_switch("S", "sw", "gnd", g_on=1e3, g_off=1e-9)
    b.add_resistor("R_snub", "sw", "gnd", 1e3)
    on = p.SwitchStateMask(b.graph.num_switches)
    on.set(b.switch_index_of("S"), True)
    off = p.SwitchStateMask(b.graph.num_switches)
    res, reached = _release(b, 10e-9, lambda t: on if t < 0.1e-3 else off)
    assert reached
    t = np.asarray(res.times)
    k = int(np.searchsorted(t, 0.1e-3 - 1e-15))
    i_open = float(np.asarray(res.i("L"))[k])
    assert i_open > 6.0
    assert res.minmax("v(sw)")[1] == pytest.approx(1e3 * i_open, rel=1e-3)


# ---------------------------------------------------------------------------
# The abort message must not send the user into a wrong answer.
#
# It used to say: when the RELATIVE figures look converged, "pass
# tol_newton_dx / tol_newton_res sized to your circuit rather than
# assuming the solve is wrong". On DEFECT 1's flyback that advice
# (tol_newton_dx=1e-5, tol_newton_res=1e-4) completes and reports
# V_out = 3.53 V against the fixed engine's 15.31 V. The abort is
# reached in well under a second, so this pins the message, not the
# stall.

_FLYBACK_CORE = dict(N_p=25, N_s=13, Ae=76e-6, le=72e-3, lg=0.5e-3,
                     B_sat=0.35)


def _snubbed_flyback():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_switch("Q1", "sw", "gnd", 1e3, 1e-9)
    b.add_resistor("Rsn", "sw", "sn1", 47.0)
    b.add_capacitor("Csn", "sn1", "gnd", 2.2e-9)
    b.add_saturable_transformer("T1", "vin", "sw", "sec_neg", "sec_anode",
                                L_leak_p=5e-6, **_FLYBACK_CORE)
    b.add_diode("D1", "sec_anode", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", "sec_neg", 100e-6)
    b.add_resistor("R_L", "vout", "sec_neg", 5.0)
    b.add_resistor("Rgnd", "sec_neg", "gnd", 1e-6)
    q = b.switch_index_of("Q1")
    n = b.graph.num_switches

    def sf(t, T=10e-6):
        m = p.SwitchStateMask(n)
        m.set(q, (t % T) / T < 0.4)
        return m

    return b, sf


@pytest.mark.parametrize("engine", [None, "trbdf2"])
def test_the_newton_abort_does_not_recommend_loosening_tolerances(engine):
    # The flyback no longer stalls; a Newton budget of 2 iterations makes
    # every stage fail so the run reaches h_min and shows the message.
    b, sf = _snubbed_flyback()
    kw = {} if engine is None else {"engine": engine}
    with pytest.raises(p.SimulationAborted) as exc:
        p.simulate(b, t_end=1e-3, switch_fn=sf, max_newton_iterations=2,
                   **kw)
    msg = str(exc.value)
    assert "h already at h_min" in msg or "no converged probe" in msg, msg
    assert "dx/|x| =" in msg and "res/|b| =" in msg, msg
    # The refuted advice is gone, and the message says why.
    assert "sized to your circuit" not in msg, msg
    assert "Do not loosen tol_newton_dx / tol_newton_res" in msg, msg
    assert "silently wrong" in msg, msg
    # The safe next step is there.
    assert "engine='pwl' with an explicit dt" in msg, msg


def test_the_fixed_engine_abort_does_not_send_the_user_to_a_smaller_dt():
    """DEFECT 2's remaining abort on the fixed engine. A smaller dt makes
    it worse (2 ns aborts, 5 ns and above run), so the message must not
    suggest one, and it must name the known limitation and the measured
    workarounds, and that the tie retry was tried and why it cannot help.
    release: the abort is the pre-release defaults' (next_defaults.legacy();
    under the release defaults the circuit runs at 10, 5 and 2 ns)."""
    with pytest.raises(p.SimulationAborted) as exc, next_defaults.legacy():
        _run("hysteretic", 2e-9)
    msg = str(exc.value)
    assert "preflight tie stiffened to 1 kOhm" in msg, msg
    assert "where no tie is exact" in msg, msg
    assert "solve_with_newton" in msg, msg
    assert "sized to your circuit" not in msg, msg
    assert "Do not loosen tol_newton_dx / tol_newton_res" in msg, msg
    assert "a smaller dt if" not in msg, msg
    assert "nearly floating subnet" in msg, msg
    assert "a smaller dt makes it worse" in msg, msg
    assert "resistor from the floating output" in msg, msg
    assert "KNOWN_LIMITATIONS.md" in msg, msg


def test_a_newton_abort_without_an_isolated_subnet_keeps_its_message():
    """The flyback's secondary is grounded (Rgnd): no preflight tie, so the
    tie retry has nothing to stiffen and the abort reads as before it."""
    b, sf = _snubbed_flyback()
    with pytest.raises(p.SimulationAborted) as exc:
        p.simulate(b, t_end=1e-4, dt=1e-8, switch_fn=sf,
                   max_newton_iterations=2, engine="pwl")
    msg = str(exc.value)
    assert "solve_with_newton" in msg, msg
    assert "nearly floating subnet" in msg, msg
    assert "tie stiffened" not in msg, msg
    assert "no tie is exact" not in msg, msg


# ---------------------------------------------------------------------------
# The default route on the saturable primary must END: refuse or finish.
#
# Without dt, t_end = 10 us: the chatter guard gave up at t = 2.4e-14 s and
# set the step floor h_lo = 1e-7 of the span (1e-12 s); Newton failed at that
# floor, the retry shrank h to 2.5e-13 and the next attempt clamped it back to
# 1e-12: the same failed solve, about 44,000 times a second, until max_steps
# (10 M attempts, about 4 min; killed after 3). A Newton failure at the floor now retakes the step shorter
# and the run reaches the h_min refusal in about a second. In a child process
# so a regression is a timeout here, not a hung suite.

_CHILD = """
import sys
sys.path.insert(0, sys.argv[1])
import pulsim as p
from test_newton_stall_and_mask_chatter import _psfb, F_PWM, PHASE
b = _psfb("saturable")
sw = p.make_phase_shift_full_bridge_fn(
    switching_frequency=F_PWM, phase_shift=PHASE, leg_a_hs_idx=0, leg_a_ls_idx=1,
    leg_b_hs_idx=2, leg_b_ls_idx=3, num_switches=b.graph.num_switches,
    dead_time=100e-9)
try:
    p.simulate(b, t_end=1e-5, switch_fn=sw)
    print("FINISHED")
except p.SimulationAborted as e:
    print("REFUSED max_steps" if "max_steps" in str(e) else "REFUSED")
"""


def test_a_newton_failure_at_the_chatter_floor_does_not_loop():
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = dict(os.environ)
    env["PYTHONPATH"] = (str(Path(p.__file__).parents[1]) + os.pathsep
                         + env.get("PYTHONPATH", ""))
    here = str(Path(__file__).parent)
    out = subprocess.run([sys.executable, "-c", _CHILD, here], env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    last = out.stdout.strip().splitlines()[-1]
    # Any refusal but the max_steps one: which refusal ends this run is
    # decided at round-off; the stall ended (if at all) at max_steps.
    assert last in ("FINISHED", "REFUSED"), out.stdout


# The hysteretic primary's last sample over round-off draws (release defaults, pwl).
# Measured 2026-12-18 (pyline_work3/r12.py, r12b.py; R_L and C_out, or every R and C, moved
# by a few ulp; draw 0 nominal): v_out mean / peak-to-peak
#   4 ns  6.698992496 / 2.18e-4 over 24 draws; 6.699013573 / 4.31e-4 over 120 (all complete)
#   2 ns  6.698826393 / 6.09e-5 over 24 draws; 6.698817762 / 6.09e-5 over 60 (all complete)
#   1 ns  6.698768186 / 2.92e-5 (8 of 24 complete; 16 refuse by name: the restart cannot
#                                carry a Jiles-Atherton core's jump in flux)
# No independent reference exists at a finer step: dsed and esdirk43 refuse the core,
# trbdf2 aborts at t ~ 4e-14 s, pwl refuses at 0.5 ns and aborts at 1.49 us with
# discontinuity_restart=False. The step's own error is therefore a Richardson estimate
# from the three 24-draw means: ratio 2.85 (order 1.5), limit 6.6987368 V, error 2.56e-4 V
# at 4 ns and 9.0e-5 V at 2 ns. The spread shrinks with dt as that error does, but it is
# NOT below it at 4 ns: 1.7x the estimate there, 0.68x at 2 ns (the draw picks the order of the
# rectifier's two-diode turn-off, an O(local error) shift of the trajectory). The 12-17
# target (1.46e-5 V) was one 2 ns draw minus one 1 ns draw, not an error. This test pins
# the measured spread so it cannot grow (a branch flip or a refusal would).
_HYST_LIMIT = 6.6987368
# K = 1.5, not 1.2: the 120 draws were taken on macOS arm64. Linux CI (ubuntu-24.04, Python
# 3.10-3.13, run 50438375867) read a spread of 5.184e-4 V on this test's own draws, 1.203 x
# the macOS 120-draw spread, and failed K = 1.2 by 0.2 %. The spread is the extreme of a
# round-off-decided distribution (which diode of the pair turns off first), so another
# platform samples it differently. Worst Linux |draw - limit| was 6.2e-4 V (1.11 x).
_HYST_P2P_4NS = 1.5 * 4.31e-4       # K = 1.5 x the 120-draw spread at 4 ns
_HYST_DEV_4NS = 1.5 * 5.54e-4       # K = 1.5 x the worst |draw - limit| over those draws


def test_the_hysteretic_primary_spreads_over_round_off_by_its_measured_band(monkeypatch):
    """Six draws at 4 ns (the cheapest step; 3 s each): all complete, their spread stays
    within the measured round-off spread, and each lies within the measured band of the
    Richardson limit (numbers above)."""
    orig = {m: getattr(p.CircuitBuilder, m) for m in ("add_resistor", "add_capacitor")}
    vals = []
    for s in range(6):
        rng = np.random.default_rng(s + 1)

        def ulp(meth, s=s, rng=rng):
            def wrap(self, *a, **kw):
                a = list(a)
                if s and len(a) > 3 and isinstance(a[3], float):
                    a[3] *= 1 + int(rng.integers(-8, 9)) * 2.2e-16
                return orig[meth](self, *a, **kw)
            return wrap
        for m in orig:
            monkeypatch.setattr(p.CircuitBuilder, m, ulp(m))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            vals.append(_v_out(_sim("hysteretic", 4e-9)))
    v = np.array(vals)
    assert np.ptp(v) <= _HYST_P2P_4NS, v
    assert np.max(np.abs(v - _HYST_LIMIT)) <= _HYST_DEV_4NS, v
