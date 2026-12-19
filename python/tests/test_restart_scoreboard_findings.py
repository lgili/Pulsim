"""Findings of the restart-rule scoreboard investigation
(openspec/changes/update-number-changing-release/fixes/restart-scoreboard.md).

The storage convention (release group B): a stored sample at an event is the
LEFT limit and ``result.right_limit_states`` holds the RIGHT limit, the
state value one instant after the event; ``pulsim.with_event_limits``
inserts it one ulp after the event as a value of the trajectory. F-SB-1 (the
quadrature line's start stored as the right limit) is fixed:
test_restart_right_limit.py.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p


def _rc_closing():
    # 10 V -> ideal switch -> 1 ohm -> 1 uF from 0 V; the gate closes at 2.25 us, dt = tau/2
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_ideal_switch("S", "vin", "a", 0.0, 0.0)
    b.add_resistor("R", "a", "c", 1.0)
    b.add_capacitor("C", "c", "gnd", 1e-6, 0.0)
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(1)
        m.set(k, t >= 2.25e-6)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=6e-6, engine="pwl", dt=0.5e-6, switch_fn=fn,
                          # the rule alone: the default split would place the edge
                          discontinuity_restart=True, enable_substep_state_correction=False)


def test_a_continuous_state_has_equal_left_and_right_limits():
    r = _rc_closing()
    assert r.right_limit_index is not None and len(r.right_limit_index) > 0
    v = p.with_event_limits(r)
    t, vc = np.asarray(v.times), np.asarray(v.v("c"))
    # each right-limit row sits one ulp after its left limit
    k = np.flatnonzero(t[1:] == np.nextafter(t[:-1], np.inf))
    assert k.size == len(r.right_limit_index)
    np.testing.assert_allclose(vc[k + 1], vc[k], rtol=0.0, atol=1e-9)


# ---- findings of the exact scoreboard's triage (three-part measure, 2026-11-20) ----

import dataclasses  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
RESTART = dict(discontinuity_restart=True)
SPLIT = dict(discontinuity_restart=True, enable_substep_state_correction=True)


def _netlist(rel, t_end):
    sys.path[:0] = [str(BENCH / "tools"), str(BENCH)]
    import v1_reader
    return dataclasses.replace(v1_reader.load(BENCH / rel), t_end=t_end)


def _flips(res, device, builder_index, col):
    """(instant, left, right, entered state) at each flip of ``device`` in
    ``with_event_limits(res)``: the instant is the row before the change, the
    right value the one-ulp row after it (None when the engine records none)."""
    v = p.with_event_limits(res)
    t = np.asarray(v.times)
    s = np.asarray(v.switch_states)[:, builder_index]
    y = np.asarray(col(v))
    others = np.delete(np.asarray(v.switch_states), builder_index, axis=1)
    out = []
    for j in np.flatnonzero(s[1:] != s[:-1]):
        right = y[j + 1] if t[j + 1] == np.nextafter(t[j], np.inf) else None
        forced = bool(np.any(others[j + 1] != others[j]))   # another switch flips at the same instant
        out.append((t[j], y[j], right, bool(s[j + 1]), forced))
    return out


F_SB_2 = pytest.mark.xfail(strict=True, reason=(
    "finding F-SB-2: a switch_fn edge inside a pwl step is not placed at the edge: the split rule "
    "applies it from the START of the step it falls in (vcswitch_resistor: the gate crosses its "
    "threshold 0.5 ns into a 100 ns step, delta = -0.005 h), the restart rule from the next step "
    "(+0.995 h); control_tick='state' with the split rule places it exactly. "
    "docs/known-limitations.md, 'Non-default configurations: open marks', row for the restart-alone cell: 'Restart rule on, split off (F-SB-2)'"))


# release: placed exactly under the default control_tick='state' (split and restart: the split
# follows the rule by default). The integration line's restart-alone case (split named off:
# the edge goes to the nearer grid point, -0.005 h) stays a strict F-SB-2 xfail
@pytest.mark.parametrize("kw", [SPLIT, RESTART,
                                pytest.param({**RESTART, "enable_substep_state_correction": False},
                                             marks=F_SB_2)],
                         ids=["split", "restart", "restart-alone"])
def test_a_scheduled_switch_edge_is_placed_at_the_edge(kw):
    edge, h = 20.0005e-6, 1e-7                      # vcswitch_resistor: 1 ns ramp, threshold at its middle
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_switch("S", "vin", "out", 1000.0, 1e-9)
    b.add_resistor("R", "out", "gnd", 100.0)
    k = b.switch_index_of("S")
    fn = p.make_pwm_switch_fn(20e3, 0.6, k, b.graph.num_switches, edge)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=30e-6, engine="pwl", dt=h, switch_fn=fn, **kw)
    on = [f for f in _flips(r, "S", k, lambda v: v.v("out")) if f[3]]
    assert len(on) == 1
    assert abs(on[0][0] - edge) <= 1e-3 * h, (on[0][0] - edge) / h


# ll06, restart and split, checked over the whole 2 ms run: every natural (DCM) turn-off is
# continuous (the row is the state value x(t_e+), F-SB-1). From 1.76 ms ll06 is in continuous
# conduction: each D1 turn-off there is FORCED by S1's turn-on at the gate edge and V(sw) truly jumps from -i_L/120 V to
# (5760 - i_L)/120.0001 V (no state moves, so no record): the exact engine has the same jumps,
# pwl+split 47.99978 V vs dsed 47.99978 V at 1.76 ms (3.3e-6 V apart; the bound is 0.048 V).
# These forced turn-offs were what the earlier F-SB-3 mark on ll06-restart saw at 2 ms: not a defect
@pytest.mark.parametrize("rel,engine,kw,t_end,col,scale", [
    ("circuits/switching/buck/ll06_buck_vcswitch.yaml", "pwl", RESTART, 2e-3, "sw", 48.0),
    ("circuits/switching/buck/ll06_buck_vcswitch.yaml", "pwl", SPLIT, 2e-3, "sw", 48.0),
], ids=["ll06-restart", "ll06-split"])
def test_a_collapsed_transient_at_a_turn_off_is_recorded(rel, engine, kw, t_end, col, scale):
    case = _netlist(rel, t_end)
    b, _, _ = case.build()
    k = b.switch_index_of("D1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = case.run(engine, **kw)
    # a turn-off with no right-limit row is not checked (restart alone stores 72 of ll06's 99)
    offs = [f for f in _flips(r, "D1", k, lambda v: v.v(col)) if not f[3] and f[2] is not None]
    assert offs
    recs = np.array([rec.t for rec in (r.reinit_records or [])])
    exact = None
    for te, left, right, _, forced in offs:
        if forced:   # a real jump made by another switch: the exact engine's right limit is the oracle
            if exact is None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exact = [f for f in _flips(case.run("dsed"), "D1", k, lambda v: v.v(col))
                             if not f[3] and f[2] is not None]
            (ref,) = [f[2] for f in exact if abs(f[0] - te) <= 2 * case.dt]   # two resolutions
            assert abs(right - ref) <= 1e-3 * scale, (te, right, ref)
            continue
        # the column is continuous at the turn-off: right == left, or a projection is reported there
        reported = recs.size and np.any(np.abs(recs - te) <= 4 * np.spacing(te))
        assert abs(right - left) <= 1e-3 * scale or reported, (te, left, right)


def test_a_sub_step_transient_at_a_dsed_turn_off_lands_on_its_closed_form():
    """diode_half_wave_rl_load on dsed (was the strict F-SB-3 cell above, whose "right == left
    or a record" target ignored the engine's record threshold). At the 10.0999 ms natural
    turn-off i_L = 0 and v_in = v_out(t-) = -0.314 V; after it the RL sees the source through
    g_off = 1e-6 S (tau = L*g_off = 1 ns), so the OFF steady state is i_L = v_in/(1/g_off + R),
    v_out = R*i_L = -3.138e-6 V: that is the right limit, not the left one. The state moved
    by 3.1e-7 A, 1/2*L*i^2 = 4.9e-17 J, 1e-13 of the peak stored 5.0e-4 J; dsed records a
    move only above 1e-3 of the current scale (~2000 A here), so no record by design.
    Measured 2026-12-18: right limit rel 1.7e-11 from the closed form; bands rel 1e-9 and
    energy <= 1e-9 x peak. Control: a right limit 3e-9 off the closed form (3x the band,
    the left limit -0.314 V sits 1e5 x away and constrains nothing) is refused."""
    R, L, g_off = 10.0, 1e-3, 1e-6
    case = _netlist("circuits/diodes/diode_half_wave_rl_load.yaml", 0.012)
    b, _, _ = case.build()
    k = b.switch_index_of("D1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = case.run("dsed")
    v = p.with_event_limits(r)
    t, v_in, i_l = np.asarray(v.times), np.asarray(v.v("in")), np.asarray(v.i("L1"))
    offs = [f for f in _flips(r, "D1", k, lambda w: w.v("out")) if not f[3] and not f[4]]
    assert offs and all(f[2] is not None for f in offs)
    e_peak = 0.5 * L * np.max(i_l ** 2)
    for te, left, right, _, _ in offs:
        i_cf = v_in[np.flatnonzero(t == te)[0]] / (1.0 / g_off + R)
        # abs=0: approx's default abs 1e-12 is rel 3e-7 at these 3 uV and hid the band
        assert right == pytest.approx(R * i_cf, rel=1e-9, abs=0), (te, right, R * i_cf)
        assert right * (1 + 3e-9) != pytest.approx(R * i_cf, rel=1e-9, abs=0)   # control
        assert 0.5 * L * i_cf ** 2 <= 1e-9 * e_peak, (te, i_cf, e_peak)


# F-SB-4 closed on the restart line (every crosser is refined on trial solves): the mark is gone
def test_the_split_rule_locates_a_diode_turn_on():
    case = _netlist("circuits/diodes/diode_rectifier.yaml", 3e-5)
    b, _, _ = case.build()
    k = b.switch_index_of("D1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = case.run("pwl", **SPLIT)
    on = [f[0] for f in _flips(r, "D1", k, lambda v: v.v("out")) if f[3] and f[0] > 1e-5]
    truth = 2.4375423059672187e-05                  # exact_truth (mpmath), the D1+ after the first discharge
    assert abs(on[0] - truth) <= 1e-2 * case.dt, (on[0] - truth) / case.dt
