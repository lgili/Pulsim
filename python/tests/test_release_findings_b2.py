"""Release finding F-4-4: recorder window integrals on restart-rule steps.

The fixed engine's restart rule (``discontinuity_restart=True``) takes
three SDIRK(2,2) steps after an event; such a step is not a trapezoid
between its ends. Group B gave each restart step its LINES (the start
right limit 2·w1·X1 + (1 − 2·w1)·X2, the events inside the step), whose
trapezoid is the integrator's own quadrature. The in-loop recorder is fed
those lines, with the capacitor's companion current at each line point
(the stage currents' same combination), and the stored-array pass reads
the same lines through ``pulsim.with_event_limits``.

Truths: the window charge of a capacitor is C·Δv (an identity of the
integrator: round-off for windows whose ends are step ends); the buck's
energy balance from recorder outputs (Tellegen; supplied = dissipated +
stored change); the in-loop and the stored-array feeds agree; the exact
engine's window statistics on a piecewise-linear circuit.
"""

from __future__ import annotations

import functools
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_recorder_device_readings as m  # noqa: E402

RULE = dict(engine="pwl", discontinuity_restart=True,
            enable_substep_state_correction=True)


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


def _run(fac, recs, **kw):
    b, fn, t_end, _, _ = fac()
    extra = {} if fn is None else {"switch_fn": fn}
    return b, _quiet(p.simulate, b, t_end, recorders=recs, **RULE, **extra, **kw)


@pytest.mark.parametrize("circ", [
    # was parked under F-4-4: the buck's window charge missed C dv by 1.07e-6 of scale under
    # control_tick='state'; within the 1e-11 below since merge 0261b7dc (F-4-4 stays open
    # for its mid-step / right-limit cells: test_release_findings_b, test_recorder_device_readings)
    "buck",
    "rectifier"])
def test_window_charge_is_c_dv_at_step_ends(circ):
    """Windows whose ends are stored samples: ∫i_C = C·(v_C(b) − v_C(a))
    to round-off, with the samples' own (left-limit) capacitor voltages."""
    fac = {"buck": m._buck, "rectifier": m._rectifier}[circ]
    _, _, t_end, _, caps = fac()
    (cap, (nodes, c)), = caps.items()
    n = round(t_end / 1e-6)
    ks = [(int(0.07 * n), int(0.29 * n)), (int(0.31 * n), int(0.97 * n)), (1, n)]
    b, fn, _, _, _ = fac()
    extra = {} if fn is None else {"switch_fn": fn}
    res0 = _quiet(p.simulate, b, t_end, dt=1e-6, **RULE, **extra)
    t = np.asarray(res0.times)
    wins = [(t[a], t[z]) for a, z in ks]
    _, res = _run(fac, [p.Recorder("r", [f"i({cap})"], keep="none", windows=wins)], dt=1e-6)
    assert res.recorder_feed["mode"] == "in-loop", res.recorder_feed
    np.testing.assert_array_equal(np.asarray(res.times), t)   # the same run
    na, _, nb = nodes.partition(",")
    v = np.asarray(res.v(na)) - (np.asarray(res.v(nb)) if nb else 0.0)
    q = res.recorded["r"].windows[f"i({cap})"]["integral"]
    for k, (a, z) in enumerate(ks):
        dq = c * (v[z] - v[a])
        scale = c * np.max(np.abs(v))
        # round-off of a (z - a)-term sum: |fl(sum) - sum| <= (z - a) u sum|C dv| (u = eps/2). The
        # rectifier's whole run (40000 steps) bounds it at 1.85e-13 > 1e-11 scale; measured 1.18e-13
        # since the integration merge 2045996c (the restart / split steps' pieces add the terms)
        u = np.finfo(float).eps / 2
        tol = max(1e-11 * scale, (z - a) * u * np.sum(np.abs(c * np.diff(v[a:z + 1]))))
        assert abs(q[k] - dq) <= tol, (k, q[k], dq, (q[k] - dq) / dq)


def _bridge_cf_scaled(kc):
    """test_recorder_device_readings' bridge with Cf scaled by 1 + kc·2.2e-16."""
    b, fn, t_end, kcl, caps = m._rectifier()
    if kc:
        b = p.CircuitBuilder()
        b.add_sine_voltage_source("Vac", "s", "gnd", 0.0, 100.0, 50.0)
        for nm, a, c in (("D1", "s", "dp"), ("D2", "gnd", "dp"), ("D3", "dn", "s"), ("D4", "dn", "gnd")):
            b.add_diode(nm, a, c, 1e3, 1e-9)
        b.add_capacitor("Cf", "dp", "dn", 100e-6 * (1 + kc * 2.2e-16))
        b.add_resistor("RL", "dp", "dn", 100.0)
        b.add_resistor("Rtie", "dn", "gnd", 1e6)
    return b, t_end


@pytest.mark.parametrize("kc", [0, -2], ids=["nominal", "cf_minus_2ulp"])
def test_rectifier_every_step_window_charge_is_c_dv(kc):
    """Every step of the bridge's run as its own window: ∫i(Cf) = C·Δv at round-off. A
    restart step with a diode on in stage 1 only (off -> on -> off) was fed by its ends,
    whose trapezoid is not the step's quadrature: D4, flipping on at the floating DC side's
    round-off, had its stage 2 kept as backward Euler at 5.994 ms (Cf 2 ulps low; 23 of 60
    ulp draws), a first-order 2.79e-11 C (2.79e-7 V) outside the window. That state is the
    method's (the flip itself: docs/known-limitations.md). Bound: a line piece's charge
    combines a few stage-current differences, C·(v_x − v_y)/(γh) times weights of total
    below 6, each difference within 2u·|v| (measured 26.6u·C·|v| on a plain step, 84u on
    a cut step over 25 ulp draws); 64u a piece and StepLines' 10 pieces a step:
    640u·C·max|v| (7e-16 C at 100 V), 4e4 times below the miss. Steps holding a located
    event (inner_events) add a crossing taken unmoved, whose leftover current the bound
    above does not cover: worst 1.393e-15 C at 5.981 / 25.981 ms (1.39e-13 of C·max|v|,
    ~1255u; Cf at 0, -2, +3, -5 ulps: 1.39e-13 / 1.40e-13 / 1.39e-13 / 5.7e-15, 2026-12-18),
    round-off scale, not a modelled leak. Banded at 1e-12·C·max|v| (1e-14 C). Control: a
    leftover current I held over each event step (I·h added to its miss) is flagged on every
    one of them at I = 2e-8 A (2e-14 C, 2x the band); 1e-9 A (1e-15 C) is below the band's
    resolution (0 of 11 flagged, 2026-12-19). Switching the event split off is no control:
    its three missing steps (5.6e-7 C) are not in inner_events, the 640u bound catches them."""
    b, t_end = _bridge_cf_scaled(kc)
    c = 100e-6 * (1 + kc * 2.2e-16)
    t = np.asarray(_quiet(p.simulate, b, t_end, dt=1e-6, **RULE).times)
    rec = p.Recorder("r", ["i(Cf)"], keep="none", windows=list(zip(t[:-1], t[1:])))
    res = _quiet(p.simulate, b, t_end, dt=1e-6, recorders=[rec], **RULE)
    np.testing.assert_array_equal(np.asarray(res.times), t)   # the same run
    v = np.asarray(res.v("dp")) - np.asarray(res.v("dn"))
    q = np.asarray(res.recorded["r"].windows["i(Cf)"]["integral"])
    tol = 640 * (np.finfo(float).eps / 2) * c * np.maximum(np.abs(v[:-1]), np.abs(v[1:]))
    ie = np.asarray(res.inner_events["after"], dtype=int)
    assert ie.size, "no event steps: the event band below is not exercised"

    def flagged(miss):
        off = miss > tol
        off[ie] = miss[ie] > 1e-12 * c * np.max(np.abs(v))
        return off

    miss = np.abs(q - c * np.diff(v))
    bad = np.nonzero(flagged(miss))[0]
    assert not len(bad), [(int(k), float(q[k] - c * (v[k + 1] - v[k]))) for k in bad[:5]]
    leak = miss.copy()
    leak[ie] += 2e-8 * np.diff(t)[ie]            # control: a 20 nA leftover over each event step
    assert flagged(leak)[ie].all(), (ie, leak[ie])


def _mid_step_residue(fac, dt):
    _, _, t_end, _, caps = fac()
    (cap, (nodes, c)), = caps.items()
    wins = [(0.07 * t_end + 1.234e-9, 0.29 * t_end + 4.321e-9),
            (0.31 * t_end + 2.2e-9, 0.97 * t_end)]
    vq = f"v({nodes})"
    _, res = _run(fac, [p.Recorder("r", [f"i({cap})"], keep="none", windows=wins)], dt=dt)
    _, res2 = _run(fac, [p.Recorder("r", [vq], keep="times",
                                    times=[x for w in wins for x in w])], dt=dt)
    q = res.recorded["r"].windows[f"i({cap})"]["integral"]
    ends = res2.recorded["r"][vq]
    dq = np.array([c * (ends[2 * k + 1] - ends[2 * k]) for k in range(len(wins))])
    return np.abs(q - dq) / np.abs(dq)


def test_window_charge_over_mid_step_windows():
    """test_recorder_device_readings' mid-step windows under the rule. A
    window end INSIDE a step reads the step's line there: no identity on
    any step that is not a trapezoid. Rectifier: no end lies in a restart
    step, the trapezoidal residue (2e-4 as on the trapezoidal engine).
    Buck: window 0 starts 1.2 ns into the restart step after the 70 us
    gate edge, and window 1 ends AT the 970 us edge, where keep='times'
    reads the right limit; both read the restart line's start value
    (2·w1·X1 + (1 − 2·w1)·X2, the right limit to O(h²)) as v_C until
    F-Z-12 (7.4e-4 / 1.7e-3 at 1 us). Now keep='times' reads states (the
    right limit, the states' line), while ∫i_C is the step's quadrature,
    whose line holds the other-mode stage 1 over w1·h on a mixed step: a
    window end δ into it misses C·(v_q(a+δ) − v_s(a+δ)) = C·O(|v(X1) − v0|)
    = O(h), first order — 4.6e-6 / 2.6e-5 at 1 us, half that at 0.5 us."""
    r = _mid_step_residue(m._rectifier, 1e-6)
    assert np.all(r <= 2e-4), r
    r1, r2 = _mid_step_residue(m._buck, 1e-6), _mid_step_residue(m._buck, 5e-7)
    assert np.all(r1 / r2 > 1.8) and np.all(r1 <= 2e-3), (r1, r2)


def _energy(dt):
    b, fn, t_end, _, _ = m._buck()
    A, B = m.A, m.B
    res = _quiet(p.simulate, b, t_end, switch_fn=fn, dt=dt, **RULE, recorders=[
        p.Recorder("e", m._BUCK_P, keep="none", windows=[(A, B)]),
        p.Recorder("s", ["v(out)", "i(L)"], keep="times", times=[A, B])])
    e = {q: res.recorded["e"].windows[q]["integral"][0] for q in m._BUCK_P}
    s = res.recorded["s"]
    stored = (0.5 * 100e-6 * np.diff(s["i(L)"] ** 2)[0]
              + 0.5 * 10e-6 * np.diff(s["v(out)"] ** 2)[0])
    supplied = -e["p(V)"]
    return e, stored, supplied


def test_buck_energy_balance_from_recorder_outputs():
    """supplied − dissipated − stored change: 3.57e-2 of supplied before,
    3.0e-5 now (1.4e-5 without the rule), second order (7.6e-6 at dt/2):
    the stored change reads v, i at B, 4 ns into a restart step, on the
    line's start value (test_window_charge_over_mid_step_windows).
    Tellegen on the same records."""
    e, stored, supplied = _energy(1e-6)
    dissipated = e["p(S1)"] + e["p(D1)"] + e["p(R)"]
    resid = supplied - dissipated - stored
    assert abs(resid) <= 1e-4 * supplied, resid / supplied
    e2, stored2, supplied2 = _energy(5e-7)
    resid2 = supplied2 - e2["p(S1)"] - e2["p(D1)"] - e2["p(R)"] - stored2
    assert abs(resid / supplied) > 3.0 * abs(resid2 / supplied2), (resid, resid2)
    assert abs(sum(e.values())) <= 1e-9 * supplied
    react = e["p(L)"] + e["p(C)"] - stored
    assert abs(react) <= 1e-4 * supplied, react / supplied


_FEED_PROBES = ["v(out)", "i(L)", "i(R)", "v(sw)", "i(S1)", "i(D1)", "v(out)*i(L)"]
# SDIRK restart steps: stage 1 backward Euler over gamma*h
_GAMMA = 1.0 - 1.0 / np.sqrt(2.0)


@functools.lru_cache(maxsize=1)
def _feeds():
    from pulsim._recorders import record_result
    b, fn, t_end, _, _ = m._buck()
    wins = [(m.A, m.B), (0.05e-3 + 7e-10, 0.95e-3)]
    recs = [p.Recorder("w", _FEED_PROBES, keep="every", windows=wins, period=1e-4)]
    res = _quiet(p.simulate, b, t_end, switch_fn=fn, dt=1e-6, **RULE, recorders=recs)
    return res, res.recorded["w"], _quiet(record_result, res, recs)["w"]


def test_in_loop_and_stored_array_feeds_agree():
    """The same recorder over the same rule run: fed in the loop, and
    fed from the stored arrays (F-Z-12). Sample-type outputs (kept rows,
    min / max, event rows) are states of the trajectory in both feeds:
    bit for bit equal. Integral-type outputs: the test below."""
    res, loop, arr = _feeds()
    assert res.recorder_feed["mode"] == "in-loop", res.recorder_feed
    assert len(res.inner_events["times"]) > 0       # the split's events are fed
    np.testing.assert_array_equal(loop.times, arr.times)
    jumps = loop.event_resolution != "within_dt"
    assert np.all(jumps), "a lined step's commutation is its jump rows, no bracket"
    assert arr.event_t.size > 0
    for q in _FEED_PROBES:
        np.testing.assert_array_equal(loop[q], arr[q], err_msg=q)
        for kind in ("windows", "periods"):
            for f in ("min", "t_min", "max", "t_max"):
                np.testing.assert_array_equal(getattr(loop, kind)[q][f],
                                              getattr(arr, kind)[q][f], err_msg=(q, kind, f))


@pytest.mark.parametrize("what", [
    "event_t", "event_right", "windows.integral", "windows.avg", "windows.rms",
    "periods.integral", "periods.avg", "periods.rms"])
def test_in_loop_and_stored_array_feeds_agree_on_events_and_windows(what):
    """F-Z-12. Events are facts of the run: the same rows in both feeds
    (before the fix the loop reported every restart step's quadrature start
    as a jump: 123 rows against the stored pass's 41). Integrals: the loop
    takes each restart step's SDIRK quadrature (held other-mode stage on a
    mixed step), the stored pass the trapezoid of the states. On a step of
    length h they differ by h*(w1*(Y1 - y0) + (1/2 - w1)*(Y2 - y0)), w1 <=
    1 - gamma: at most h*(2(1 - gamma) - 1/2)*2*max|y| when the stage
    values lie within the record's range; summed over the run's restart
    steps (measured slack >= 337x, v(sw) periods' rms)."""
    res, loop, arr = _feeds()
    if what == "event_t":
        np.testing.assert_array_equal(loop.event_t, arr.event_t)
        np.testing.assert_array_equal(loop.event_t_right, arr.event_t_right)
        return
    dt, nr = 1e-6, res.n_restart_steps
    assert nr > 0
    c = nr * dt * (2.0 * (1.0 - _GAMMA) - 0.5) * 2.0
    for q in _FEED_PROBES:
        if what == "event_right":
            np.testing.assert_array_equal(loop.event_left[q], arr.event_left[q], err_msg=q)
            np.testing.assert_array_equal(loop.event_right[q], arr.event_right[q], err_msg=q)
            continue
        big = float(np.max(np.abs(arr[q])))
        kind, f = what.split(".")
        a, b = getattr(loop, kind)[q], getattr(arr, kind)[q]
        span = b["t1"] - b["t0"]
        if f == "integral":
            assert np.all(np.abs(a[f] - b[f]) <= c * big), (q, f)
        elif f == "avg":
            assert np.all(np.abs(a[f] - b[f]) <= c * big / span), (q, f)
        else:   # rms: |r_a^2 - r_b^2| * span is the integrals' gap of y^2
            gap = np.abs(a[f] ** 2 - b[f] ** 2) * span
            assert np.all(gap <= c * big * big), (q, f)


def test_window_integrals_converge_second_order():
    """Products (v·i) included: the rule run's window integrals against a
    tight variable-step reference (trbdf2 rtol 1e-10, which agrees with
    the rule run at dt/16 to 3e-8 on i(L), v(out), p(R)), at dt and dt/2:
    second order (ratio >= 3; measured 3.6-6.0, -> 4 down to dt/8;
    p(R) and v(out) are 1e-7 off already at dt and reach the asymptote
    later). The exact engine is not used here: on this
    buck it differs from both by 1e-4 on i(L) (a model difference of its
    own, see fixes/group-b2.md)."""
    b, fn, t_end, _, _ = m._buck()
    wins = [(m.A, m.B)]
    probes = ["p(V)", "p(L)", "p(C)", "p(S1)", "p(D1)", "i(L)"]
    rec = [p.Recorder("w", probes, keep="none", windows=wins)]
    ref = _quiet(p.simulate, b, t_end, switch_fn=fn, engine="trbdf2", rtol=1e-10,
                 atol=1e-13, recorders=rec)
    x = {q: ref.recorded["w"].windows[q]["integral"][0] for q in probes}
    # energies against the supplied energy, the charge against itself
    scale = {q: abs(x["i(L)"] if q == "i(L)" else x["p(V)"]) for q in probes}
    errs = []
    for dt in (1e-6, 5e-7):
        b, fn, _, _, _ = m._buck()
        r = _quiet(p.simulate, b, t_end, switch_fn=fn, dt=dt, **RULE, recorders=rec)
        errs.append([abs(r.recorded["w"].windows[q]["integral"][0] - x[q]) / scale[q]
                     for q in probes])
    errs = np.asarray(errs)
    print("window errors (relative)", errs, file=sys.stderr)
    assert np.all(errs[0] < 1e-3), errs
    assert np.all(errs[0] / np.maximum(errs[1], 1e-300) > 3.0), errs


@pytest.mark.parametrize("kind", ["nonlinear_capacitor", "lauritzen_diode"])
def test_stateful_reading_takes_restart_steps_as_lines(kind):
    """A stateful device's reading reads the committed histories (no value
    inside a step from them alone): the engine gives its current at the
    restart lines' points (StepLines::s_*), so its feed takes restart steps
    line by line like every other (it took them whole before, and every other
    probe of the run lost its lines), and KCL against the series resistor
    holds at every sample and on both sides of every event row (the
    reviewer's finding: line points read end-of-step histories), and the two
    window integrals agree."""
    b = m._NEWTON[kind]()
    res = _quiet(p.simulate, b, 2e-3, dt=2e-6, **RULE,
                 recorders=[p.Recorder("r", ["i(Rs)", "i(X)"], windows=[(1e-4, 1.9e-3)])])
    assert res.recorder_feed["mode"] == "in-loop", res.recorder_feed
    assert res.recorder_feed["n_jumps"] > 0, res.recorder_feed
    assert res.n_restart_steps > 0
    a = res.recorded["r"]
    scale = np.max(np.abs(a["i(Rs)"]))
    # the companion's floor at a nonlinear capacitor: 8·C·eps·|v|/h (C = 1 uF,
    # |v| <= 5 V), h the step or, at an event row, the shortest line
    h = np.diff(a.times)
    floor = 8 * 1e-6 * m.EPS * 5.0 / h if kind == "nonlinear_capacitor" else 0.0
    assert np.all(np.abs(a["i(Rs)"] - a["i(X)"])[1:] <= 1e-6 * scale + floor)
    ev_floor = 8 * 1e-6 * m.EPS * 5.0 / np.min(h) if kind == "nonlinear_capacitor" else 0.0
    for side in (a.event_left, a.event_right):
        assert np.all(np.abs(side["i(Rs)"] - side["i(X)"]) <= 1e-6 * scale + ev_floor)
    w = a.windows
    assert w["i(X)"]["integral"][0] == pytest.approx(w["i(Rs)"]["integral"][0], rel=1e-6)
