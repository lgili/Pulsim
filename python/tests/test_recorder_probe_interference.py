"""A probe never changes another probe's reading (in-loop recorders, fixed
engine).

Property: for every probe kind the recorder supports, adding that probe to a
recorder (or as a second recorder of the run) leaves every other probe bit
for bit what it was — the kept rows and their times, the event rows, every
window and period statistic — and leaves the run's stored arrays untouched.
Each probe is a column of its own over the rows the engine hands the feed, so
no summation order is shared between probes and the bound is equality.

Checked on the C_oss buck of ``test_release_findings_de.py`` (a turn-off at
28 us whose restart step is cut at the diode clamp), on a plain buck and on a
Lauritzen diode's reverse recovery, with the release's fixed-engine options
passed explicitly and with today's defaults.

The stateful devices (a nonlinear capacitor, a Lauritzen diode) read the
committed histories, which have no value inside a step: a recorder holding one
took the restart rule's steps whole, and every other probe of the run lost its
lines (the source's charge over the C_oss turn-off window moved by -8.18e-7 C
at dt = 1e-7, rule without the split). The engine now gives their currents at
the line points (StepLines::s_*), as it gives the linear capacitors'; the
tests below also check those currents: by charge (C_oss over a turn-off and a
turn-on) and by KCL (the switch node; the diode against its series resistor
through a recovery).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).resolve().parent))

_RULE = dict(discontinuity_restart=True, enable_substep_state_correction=True,
             control_tick="state", device_path="interface")
_OPTS = {"release": _RULE,
         "release_no_split": dict(_RULE, enable_substep_state_correction=False),
         "defaults": {}}


def _coss():
    from test_loss_port_seams import _stateful_with_loss
    b, fn = _stateful_with_loss(True, True)
    base = ["i(Vin)", "v(sw)", "v(vin,sw)", "i(L)", "i(RL)", "p(RL)", "v(out)*i(L)"]
    extra = ["v(out)", "v(sw,out)", "i(C)", "i(S)", "p(S)", "i(D)", "p(D)",
             "i(Vamb)", "i(Rth)", "v(vin)*i(Vin)", "i(Coss)", "p(Coss)"]
    return b, fn, 4e-5, 1e-7, [(2.7e-5, 3.2e-5), (1.9e-5, 2.5e-5)], base, extra


def _recovery():
    """A Lauritzen diode driven forward (5 V through 10 Ohm), then reversed
    at 10 us (and forward again at 20 us): its stored charge recovers."""
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("V", "in", "gnd", 5.0, -5.0, 1e-5, 1e-5, 2e-5)
    b.add_resistor("Rs", "in", "mid", 10.0)
    b.add_lauritzen_diode("X", "mid", "gnd", tau=1e-6, T_M=1e-8)
    b.add_capacitor("Cp", "mid", "gnd", 1e-10)
    b.add_resistor("Rp", "mid", "gnd", 1e3)
    base = ["i(V)", "v(mid)", "i(Rs)", "i(X)", "p(Rs)"]
    extra = ["i(Cp)", "p(Cp)", "i(Rp)", "p(X)", "v(in,mid)", "v(in)*i(V)"]
    return b, None, 4e-5, 1e-7, [(0.95e-5, 1.5e-5), (1.9e-5, 2.6e-5)], base, extra


def _buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 24.0)
    b.add_switch("S1", "in", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "out", 100e-6)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    b.add_resistor("R", "out", "gnd", 5.0)
    b.add_current_source("Ik", "out", "gnd", -0.1)
    b.add_sine_current_source("Is", "out", "gnd", 0.0, 0.05, 3e3)
    b.add_resistor("Rx", "out", "x", 50.0)
    b.add_shockley_diode("Dx", "x", "gnd")
    fn = p.make_pwm_switch_fn(20e3, 0.4, b.switch_index_of("S1"), b.graph.num_switches)
    base = ["i(V)", "v(sw)", "i(L)", "v(out)", "p(R)", "v(in)*i(V)"]
    extra = ["v(in,sw)", "i(S1)", "p(S1)", "i(D1)", "i(C)", "p(C)", "i(R)",
             "i(Ik)", "i(Is)", "v(out)*i(Is)", "i(Dx)", "p(Dx)", "i(Rx)"]
    return b, fn, 4e-4, 1e-6, [(1.03e-4, 1.97e-4), (2.0e-4, 3.0e-4)], base, extra


_CIRCUITS = {"coss": _coss, "buck": _buck, "recovery": _recovery}


def _run(fac, opts, probes, own=False):
    """`own`: the last probe in a second recorder of the same run."""
    b, fn, t_end, dt, windows, _, _ = fac()
    recs = [p.Recorder("r", probes[:-1] if own else probes, windows=windows,
                       period=t_end / 4)]
    if own:
        recs.append(p.Recorder("own", probes[-1:], windows=windows))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end, switch_fn=fn, engine="pwl", dt=dt, **opts,
                         recorders=recs)
    assert res.recorder_feed["mode"] == "in-loop", res.recorder_feed
    return res


def _assert_same(a, b, probes):
    """Recording b's columns `probes` are recording a's, bit for bit."""
    ra, rb = a.recorded["r"], b.recorded["r"]
    np.testing.assert_array_equal(ra.times, rb.times)
    np.testing.assert_array_equal(ra.event_t, rb.event_t)
    np.testing.assert_array_equal(ra.event_t_right, rb.event_t_right)
    for q in probes:
        np.testing.assert_array_equal(ra.values[q], rb.values[q], err_msg=q)
        np.testing.assert_array_equal(ra.event_left[q], rb.event_left[q], err_msg=q)
        np.testing.assert_array_equal(ra.event_right[q], rb.event_right[q], err_msg=q)
        for f in ("integral", "avg", "rms", "min", "t_min", "max", "t_max"):
            np.testing.assert_array_equal(ra.windows[q][f], rb.windows[q][f], err_msg=(q, f))
            np.testing.assert_array_equal(ra.periods[q][f], rb.periods[q][f], err_msg=(q, f))
    # the probe never reaches the run itself
    np.testing.assert_array_equal(np.asarray(a.times), np.asarray(b.times))
    np.testing.assert_array_equal(np.asarray(a.states), np.asarray(b.states))


_BASE = {}


def _base(circ, opt):
    key = (circ, opt)
    if key not in _BASE:
        fac = _CIRCUITS[circ]
        _BASE[key] = _run(fac, _OPTS[opt], fac()[5])
    return _BASE[key]


@pytest.mark.parametrize("opt", sorted(_OPTS))
@pytest.mark.parametrize("circ", sorted(_CIRCUITS))
def test_an_added_probe_leaves_the_others_bit_identical(circ, opt):
    fac = _CIRCUITS[circ]
    base = fac()[5]
    a = _base(circ, opt)
    if opt != "defaults":
        assert a.n_restart_steps > 0     # the restart steps' lines are exercised
        assert a.recorder_feed["n_jumps"] > 0
    for q in fac()[6]:
        b = _run(fac, _OPTS[opt], base + [q])
        _assert_same(a, b, base)
        _assert_same(a, _run(fac, _OPTS[opt], base + [q], own=True), base)
        # and the other order: the added probe first
        c = _run(fac, _OPTS[opt], [q] + base)
        _assert_same(a, c, base)


_C0, _V0 = 1e-9, 25.0   # C_oss = C0 / (1 + v/V0)^0.5 (test_loss_port_seams)


def _q_oss(v):
    return 2.0 * _C0 * _V0 * (np.sqrt(1.0 + v / _V0) - 1.0)


def _coss_run(dt):
    b, fn = _coss()[:2]
    probes = ["i(S)", "i(Coss)", "i(D)", "i(L)"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, 4e-5, switch_fn=fn, engine="pwl", dt=dt, **_RULE, recorders=[
            p.Recorder("r", probes, windows=[(2.7e-5, 3.2e-5), (1.9e-5, 2.5e-5)])])
    assert res.recorder_feed["n_jumps"] > 0, res.recorder_feed
    return res


@pytest.mark.parametrize("dt", [1e-7, 2.5e-8])
def test_coss_current_integrates_to_its_charge(dt):
    """The recorder's i(Coss) over a window is the device's charge change
    q(v(t1)) - q(v(t0)) read from the stored states: the restart lines'
    stage currents are its charge-conserving companion's, so this is an
    identity of the method (measured 4e-16 of Q_oss). Turn-off (28 us): the
    load current charges C_oss to 48 V in 2.164 ns, Q_oss(48 V) = 3.54e-8 C;
    it read -4.5e-11 C (the whole-step trapezoid of a current that is ~0 at
    both step ends) before the lines carried it. Turn-on (20 us): the
    discharge through the switch's 1 mOhm (tau ~ 1 ps) is an impulse the run
    records (reinit_records, lambda = -3.54e-8 C), outside the window
    integral (its regular part): integral + lambda = the charge change.
    Bound 1e-6 of Q_oss (a lost line moves it by ~1)."""
    res = _coss_run(dt)
    a = res.recorded["r"]
    t = np.asarray(res.times)
    vs = np.asarray(res.v("vin")) - np.asarray(res.v("sw"))
    qo = _q_oss(48.0)
    dq = [_q_oss(np.interp(t1, t, vs)) - _q_oss(np.interp(t0, t, vs))
          for t0, t1 in ((2.7e-5, 3.2e-5), (1.9e-5, 2.5e-5))]
    i_off, i_on = a.windows["i(Coss)"]["integral"]
    assert dq[0] == pytest.approx(qo, rel=1e-3)          # it did charge up
    assert abs(i_off - dq[0]) < 1e-6 * qo, (i_off, dq[0])
    (rec,) = [r for r in res.reinit_records if 1.9e-5 < r.t < 2.5e-5]
    assert rec.states == ["Coss"]
    assert abs(i_on + rec.lambda_ - dq[1]) < 1e-6 * qo, (i_on, rec.lambda_, dq[1])


@pytest.mark.parametrize("dt", [1e-7, 2.5e-8])
def test_kcl_at_the_switch_node_on_every_row_and_window(dt):
    """i(S) + i(Coss) + i(D) - i(L) = 0 at the switch node on every kept
    row and on both sides of every event row (the restart lines' rows: the
    right limits read the ε solve's own companion currents), each row to
    1e-9 of its largest current plus 1e-9 A (the switch's g_on·48 V·eps
    floor is 1e-11 A; measured 5.6e-11 A on rows near zero current, 3e-11
    relative at the turn-on's right limit, where i(Coss) is the 4.8e4 A
    discharge), and over each window (the lines' quadrature) to 1e-9 of the
    window's charge scale. A stateful current read off its line is amperes
    off."""
    a = _coss_run(dt).recorded["r"]

    def kcl(d):
        return d["i(S)"] + d["i(Coss)"] + d["i(D)"] - d["i(L)"]

    def scale(d):
        return np.max(np.abs(np.vstack([d[q] for q in ("i(S)", "i(Coss)", "i(D)", "i(L)")])), axis=0)

    for d in (a.values, a.event_left, a.event_right):
        assert np.all(np.abs(kcl(d)) <= 1e-9 * scale(d) + 1e-9), np.max(np.abs(kcl(d)))
    w = {q: a.windows[q]["integral"] for q in ("i(S)", "i(Coss)", "i(D)", "i(L)")}
    assert np.all(np.abs(kcl(w)) <= 1e-9 * np.abs(w["i(L)"])), kcl(w)


@pytest.mark.parametrize("dt", [1e-7, 2.5e-8])
def test_lauritzen_recovery_current_against_its_series_resistor(dt):
    """Through the reverse recovery at 10 us (forward 0.43 A, reverse peak
    about -0.57 A, stored charge recovered through Rs) i(X) equals the
    series resistor's current (a reading of the state alone, minus the 0.1 nF
    and 1 kOhm beside it) on every row and in the window's charge, to 1e-9
    of the scale (measured 1e-13 A). At an event row's right limit (the ε
    solve, a Newton solve here) KCL holds to the solve's own tolerance: its
    tol_newton_dx = 1e-9 V times the node's conductance, dominated by
    Cp/ε (ε = 1e-3·γ·dt): 3.5e-9 A at dt = 1e-7 (measured 1.7e-9), 1.4e-8 A
    at 2.5e-8 (measured 6.8e-10); bound 10x that. A recovery current read off
    its line is 0.1-0.5 A off."""
    b, _, t_end, _, windows, _, _ = _recovery()
    probes = ["i(Rs)", "i(X)", "i(Cp)", "i(Rp)"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end, engine="pwl", dt=dt, **_RULE,
                         recorders=[p.Recorder("r", probes, windows=windows)])
    assert res.recorder_feed["n_jumps"] > 0, res.recorder_feed
    a = res.recorded["r"]
    assert a.windows["i(X)"]["min"][0] < -0.5          # it recovers
    sc = np.max(np.abs(a.values["i(Rs)"]))

    def kcl(d):
        return d["i(Rs)"] - d["i(X)"] - d["i(Cp)"] - d["i(Rp)"]

    assert np.all(np.abs(kcl(a.values)) <= 1e-9 * sc), np.max(np.abs(kcl(a.values)))
    gamma = 1.0 - 1.0 / np.sqrt(2.0)
    g_node = 1e-10 / (1e-3 * gamma * dt) + 1.0 / 10.0 + 1.0 / 1e3
    for d in (a.event_left, a.event_right):
        assert np.all(np.abs(kcl(d)) <= 10.0 * g_node * 1e-9), np.max(np.abs(kcl(d)))
    w = {q: a.windows[q]["integral"] for q in probes}
    assert np.all(np.abs(kcl(w)) <= 1e-9 * np.abs(w["i(Rs)"])), kcl(w)
