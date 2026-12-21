"""add-probes-and-recorders 3.1: ``result.events`` (EventRows), requested with
``Recorder(..., event_rows=True)``: the whole state and switch mask on both
sides of every event, on pwl, trbdf2 and the exact engine.

Bounds used below (each derived next to its assert):
* KCL of a right state: the state was solved under the right mask, so the
  residual is the solve's round-off, ~1e-16 relative to the largest branch
  current at the node; asserted at 1e-9 of it (cross-platform band).
* rectifier mode consistency: v_s = 100 sin(2 pi 50 t) moves 3.2e4 V/s at a
  zero crossing; a row resolved within one pwl step (1 us) or trbdf2's
  landing (< 1 us) sees at most 0.032 V of the wrong sign; asserted at 0.05 V.
"""
from __future__ import annotations

import numpy as np
import pytest

import pulsim as p

from .test_recorders import _buck, _rectifier

from tests._esdirk43_param import generate, trbdf2_integrator  # noqa: E402,F401

# the variable-step event tests also run on integrator='esdirk43'
# (add-high-order-stiff-integrator 4.3; see tests/_esdirk43_param.py)
pytestmark = pytest.mark.usefixtures("trbdf2_integrator")


def pytest_generate_tests(metafunc):
    generate(metafunc)

RUNS = {"pwl": dict(engine="pwl", dt=1e-6),
        "pwl-rule": dict(engine="pwl", dt=1e-6, discontinuity_restart=True),
        "trbdf2": dict(engine="trbdf2", rtol=1e-7, atol=1e-10),
        "exact": dict(engine="exact")}
_WANT = p.Recorder("ev", [], event_rows=True)
_G_ON, _G_OFF = 1e3, 1e-9   # _rectifier's diodes


def _run(case, eng, recorders=(_WANT,)):
    if case == "rect":
        b, extra, t_end = _rectifier(), {}, 40e-3
    else:
        b, fn = _buck()
        extra, t_end = dict(switch_fn=fn), 1e-4
    kw = dict(RUNS[eng], **extra)
    if recorders:
        kw["recorders"] = list(recorders)
    return b, p.simulate(b, t_end=t_end, **kw)


@pytest.mark.parametrize("eng", sorted(RUNS))
def test_rectifier_right_states_obey_the_post_event_mode(eng):
    b, res = _run("rect", eng)
    ev = res.events
    assert len(ev) >= 3
    col = {n: k for k, n in enumerate(b.state_var_names())}
    bit = {d: b.switch_index_of(d) for d in ("D1", "D2", "D3", "D4")}
    diodes = {"D1": ("s", "dp"), "D2": ("gnd", "dp"), "D3": ("dn", "s"),
              "D4": ("dn", "gnd")}

    def v(x, n):
        return 0.0 if n == "gnd" else x[col[f"V({n})"]]

    def kcl(x, on):
        """KCL residuals at dp (D1, D2 in; RL out) and dn (RL, D3/D4 out, Rtie), and the
        scale of the dp currents, with each diode read in the mode ``on[d]``."""
        i = {d: (_G_ON if on[d] else _G_OFF) * (v(x, a) - v(x, c))
             for d, (a, c) in diodes.items()}
        i_rl = (v(x, "dp") - v(x, "dn")) / 100.0
        i_tie = v(x, "dn") / 1e6
        return (i["D1"] + i["D2"] - i_rl, i_rl - i["D3"] - i["D4"] - i_tie,
                max(abs(i["D1"]) + abs(i["D2"]) + abs(i_rl), 1e-12))

    def bound(scale):
        # floor 1e-15 A (1e-3 of the 1e-12 A current floor): at the 10 ms zero crossing every
        # current is <= 1.2e-16 A and trbdf2's stored right limit, now the row's right state,
        # leaves 1.3e-19 A at dn (measured; its D3 drop off by 1.3e-22 V); 7.7e3x margin
        return max(1e-9 * scale, 1e-15)

    for k in range(len(ev)):
        x, m = ev.right_states[k], ev.right_masks[k]
        on = {d: bool(m[bit[d]]) for d in diodes}
        for d, (a, c) in diodes.items():
            vd = v(x, a) - v(x, c)
            # an OFF diode carries g_off * v (<= 1e-7 A here) and is not
            # forward-biased; an ON one conducts forward (bound: module doc)
            if on[d]:
                assert vd >= -0.05, (eng, k, d, vd)
            else:
                assert vd <= 0.05, (eng, k, d, vd)
        kcl_dp, kcl_dn, scale = kcl(x, on)
        assert abs(kcl_dp) <= bound(scale), (eng, k, kcl_dp)
        assert abs(kcl_dn) <= bound(scale), (eng, k, kcl_dn)
        # control: the check can fail on this row, even where every current is ~1e-16 A
        # (the zero-crossing rows): one diode read in the wrong mode breaks KCL past the
        # bound (measured >= 1.2e-11 A at the 10 ms row of trbdf2, 1.4e-10 on exact)
        wrong = [kcl(x, {**on, d: not on[d]}) for d in diodes]
        assert any(max(abs(w[0]), abs(w[1])) > bound(w[2]) for w in wrong), (eng, k)
    assert set(ev.resolution.tolist()) <= {"exact", "settled", "within_dt"}
    assert np.all(ev.t_right >= ev.t)
    at_t = ev.resolution != "within_dt"
    assert np.all(ev.t_right[at_t] == ev.t[at_t])


@pytest.mark.parametrize("eng", sorted(RUNS))
def test_buck_limits_differ_only_where_the_physics_jumps(eng):
    b, res = _run("buck", eng)
    ev = res.events
    col = {n: k for k, n in enumerate(b.state_var_names())}
    q1 = b.switch_index_of("Q1")
    gate = ev.left_masks[:, q1] != ev.right_masks[:, q1]
    assert gate.sum() >= 15, (eng, ev)   # 19 edges in 100 us at 100 kHz
    # rows AT the instant (pwl without the restart rule: its right-limit
    # solve at the grid point where the new stamp starts, task 3.1)
    at_t = gate & (ev.resolution != "within_dt")
    assert at_t.sum() >= 15, (eng, ev)
    # capacitor voltage and inductor current are continuous at an instant.
    # trbdf2's settled right side is its post-event probe, a solve that
    # moves the states within the run's own tolerance (rtol |x| + atol;
    # seen 1.6e-8 V on 10 V at rtol 1e-7); the exact engine and the
    # restart rule's lines keep them to round-off (1e-9 relative band)
    rt, at = (1e-7, 1e-10) if eng == "trbdf2" else (1e-9, 1e-12)
    for name in ("V(vout)", "I(L)"):
        lv, rv = ev.left_states[at_t, col[name]], ev.right_states[at_t, col[name]]
        assert np.all(np.abs(rv - lv) <= rt * np.abs(lv) + at), (eng, name)
    # the switch node jumps at every gate edge (24 V input, L current > 0:
    # Q1 on gives ~24 V, the freewheeling diode ~0 V)
    jump = np.abs(ev.right_states[gate, col["V(sw)"]] - ev.left_states[gate, col["V(sw)"]])
    assert np.all(jump >= 12.0), (eng, jump)
    # Q1's bit in the right mask is the gate the next step runs under
    on = ev.right_masks[gate, q1]
    vsw = ev.right_states[gate, col["V(sw)"]]
    assert np.all(np.where(on, vsw > 20.0, vsw < 4.0)), (eng, vsw, on)


def test_three_engines_agree_on_the_buck_edges():
    rows = {e: _run("buck", e)[1].events for e in ("pwl", "trbdf2", "exact")}
    ex, tr, pw = rows["exact"], rows["trbdf2"], rows["pwl"]
    b, _ = _buck()
    vsw = b.state_var_names().index("V(sw)")
    assert len(ex) >= 15
    for k in range(len(ex)):
        te = ex.t[k]
        # trbdf2 lands gate edges: same instant within its landing (1 ns)
        j = int(np.argmin(np.abs(tr.t - te)))
        assert abs(tr.t[j] - te) <= 1e-9, te
        assert np.array_equal(tr.right_masks[j], ex.right_masks[k]), te
        # rtol 1e-7 on a 24 V node; 1e-3 relative is far above that
        assert abs(tr.right_states[j, vsw] - ex.right_states[k, vsw]) <= 24e-3, te
        # pwl takes the edge at the grid point where the step stamped with
        # the new mask starts: within one step (dt = 1 us) before it
        hit = (pw.t <= te + 1e-12) & (te <= pw.t + 1e-6 + 1e-12)
        assert hit.any(), te
        j = int(np.nonzero(hit)[0][0])
        assert np.array_equal(pw.right_masks[j], ex.right_masks[k]), te


@pytest.mark.parametrize("eng", ["pwl", "pwl-rule", "trbdf2"])
def test_requesting_event_rows_changes_no_stored_value(eng):
    _, plain = _run("buck", eng, recorders=())
    _, rows = _run("buck", eng)
    assert not hasattr(plain, "events")
    for name in ("times", "states", "switch_states"):
        a, c = np.asarray(getattr(plain, name)), np.asarray(getattr(rows, name))
        assert a.shape == c.shape and np.array_equal(a, c, equal_nan=True), name


def test_event_rows_next_to_a_probe_recorder():
    _, res = _run("buck", "pwl", recorders=(_WANT, p.Recorder("v", ["v(vout)"])))
    assert list(res.recorded) == ["v"]
    assert len(res.events) >= 15
    assert res.events.right_states.shape[1] == res.states.shape[1]


def test_a_recorder_with_no_probes_and_no_event_rows_is_refused():
    with pytest.raises(ValueError, match="no probes"):
        _run("buck", "pwl", recorders=(p.Recorder("x", []),))


@pytest.mark.parametrize("eng", ["pwl", "trbdf2"])
def test_a_probe_recorder_reads_the_same_with_event_rows(eng):
    """The event-rows readings move the feed off its batched / unit-only
    fast paths; the probe recorder next to them must not change."""
    rec = p.Recorder("v", ["v(vout)", "i(L)"], windows=[(2e-5, 9e-5)])
    _, a = _run("buck", eng, recorders=(rec,))
    _, b = _run("buck", eng, recorders=(rec, _WANT))
    ra, rb = a.recorded["v"], b.recorded["v"]
    for name in ("times", "event_t", "event_t_right"):
        assert np.array_equal(getattr(ra, name), getattr(rb, name)), name
    for pr in rec.probes:
        assert np.array_equal(ra[pr], rb[pr])
        assert np.array_equal(ra.event_left[pr], rb.event_left[pr])
        assert np.array_equal(ra.event_right[pr], rb.event_right[pr])
        for f in ("integral", "avg", "rms"):
            assert np.array_equal(ra.windows[pr][f], rb.windows[pr][f]), (pr, f)


def test_pwl_right_limits_at_source_jumps_with_no_mask_change():
    """Task 3.1: a PWM source edge that changes no mask gets a row; its right
    state holds v_C / i_L (the solve pins them to 1e-9 of their scale) and
    satisfies the resistor's law with the post-edge source value."""
    b = p.CircuitBuilder()
    b.add_pwm_voltage_source("V1", "in", "gnd", 10.0, 0.0, 100e3, 0.3)
    b.add_resistor("R1", "in", "out", 100.0)
    b.add_capacitor("C1", "out", "gnd", 1e-7)
    b.add_inductor("L1", "out", "gnd", 1e-3)
    kw = dict(t_end=3e-5, engine="pwl", dt=1e-7)
    res = p.simulate(b, recorders=[_WANT], **kw)
    plain = p.simulate(b, **kw)
    assert np.array_equal(res.states, plain.states)
    assert np.array_equal(res.times, plain.times)
    ev = res.events
    col = {n: k for k, n in enumerate(b.state_var_names())}
    # under the restart rule (the release default) each edge is taken at its own
    # instant: the start edge at 0, 3, 10, 13, 20, 23 us; the edge at t_end =
    # 30 us is outside the run (before the release: one dt = 0.1 us early,
    # 2.9 .. 29.9 us, no row at 0). The start edge's left limit is row 0, the
    # start solved at t_start (V(in) = the source's 10 V there, test_consistent_
    # row_zero), so it shows no jump; it read the zero given vector before row 0
    # was solved.
    edges = np.array([0, 3, 10, 13, 20, 23]) * 1e-6
    assert len(ev) == edges.size, ev
    assert np.all(np.abs(ev.t - edges) <= 1e-12), ev.t
    assert np.all(ev.resolution == "settled") and np.array_equal(ev.t_right, ev.t)
    assert np.array_equal(ev.left_states[0], np.asarray(res.states)[0])
    vin_l, vin_r = ev.left_states[:, col["V(in)"]], ev.right_states[:, col["V(in)"]]
    assert vin_l[0] == pytest.approx(10.0, rel=1e-9) and vin_r[0] == pytest.approx(10.0, rel=1e-9)
    assert np.allclose(np.abs(vin_r - vin_l)[1:], 10.0, rtol=1e-9)
    for name in ("V(out)", "I(L1)"):
        lv, rv = ev.left_states[:, col[name]], ev.right_states[:, col[name]]
        assert np.all(np.abs(rv - lv) <= 1e-8 * np.max(np.abs(lv)) + 1e-15), name
    x = ev.right_states
    i_r = (x[:, col["V(in)"]] - x[:, col["V(out)"]]) / 100.0
    # the source's branch current is minus the resistor's (round-off band)
    assert np.all(np.abs(x[:, col["Is(V1)"]] + i_r) <= 1e-9 * np.abs(i_r).max())
