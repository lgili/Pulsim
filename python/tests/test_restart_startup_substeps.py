"""A start-up transient faster than the step (pwl + split): a sine source charges a
capacitor from 0 V through a diode, tau = C/g_on = dt/10 (or dt/30). SDIRK's stage 2
turned the diode off by its own overshoot (R(-10) = -0.20) and the backward-Euler
re-take, 0.66 V short of the charge, kept it on: the turn-off was located at 1.2044*dt
(three_phase_diode_rectifier) for a truth of 0.6299*dt. Neither one-step method
resolves the mode; when the backward-Euler stage's own fast error (read from the
stages, one mode) is at least the margin it keeps, the step is re-taken as sub-steps
(counters["restart_substeps"]). Truth: the closed form of the linear ODE."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

A, F, PH, C, R, DT = 24.0, 100.0, 2 * np.pi / 3, 1e-3, 200.0, 50e-6
GAMMA = 1 - 1 / np.sqrt(2)
C3 = ((1 - 2 * GAMMA) ** 3 + 2 * GAMMA**3) / 3   # SDIRK's log-amplitude error per z^3


def _truth(g, t):
    w = 2 * np.pi * F
    al = (g + 1 / R) / C
    k, th = g / C * A / np.hypot(al, w), np.arctan2(w, al)
    vp = lambda tt: k * np.sin(w * tt + PH - th)   # noqa: E731
    return vp(t) - vp(0.0) * np.exp(-al * t)


def _t_off(g):
    lo, hi = 1e-9, 4 * DT
    for _ in range(200):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if A * np.sin(2 * np.pi * F * m + PH) > _truth(g, m) else (lo, m)
    return lo


def _run(g, dt):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, A, F, PH)
    b.add_diode("D", "in", "out", g, 1e-6)
    b.add_capacitor("C", "out", "gnd", C, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=8 * DT, dt=dt, engine="pwl", discontinuity_restart=True,
                          enable_substep_state_correction=True)


def _v_end_of_first_step(g, dt):
    # after the turn-off the capacitor discharges into R (g_off*V = 2e-5 A of 0.1 A: 1e-6 V)
    te = _t_off(g)
    return _truth(g, dt) if dt <= te else _truth(g, te) * np.exp(-(dt - te) / (R * C))


def _bound(g, dt):
    # up to 2^max_dt_halvings = 64 pieces, |z_s| <= z/63; the fast mode's log amplitude
    # is off by C3*z*z_s^2, which moves the crossing by tau*C3*z*z_s^2 = C3*dt*z_s^2
    # (2x: the slow content's own O(dt^2) and the pieces' ceiling)
    return 2 * C3 * dt * (dt * (g + 1 / R) / C / 63) ** 2


@pytest.mark.parametrize("g,dt", [(200.0, DT), (600.0, DT / 4)])   # tau = dt/10, dt/7.5
def test_the_startup_turn_off_is_located_on_resolved_substeps(g, dt):
    r = _run(g, dt)
    t_off = [e.t_estimated for e in r.commutation_events if not e.new_state][0]
    assert abs(t_off - _t_off(g)) <= _bound(g, dt), (t_off / dt, _t_off(g) / dt)   # was +0.57 / +1.18 dt
    assert 0 < r.counters["restart_substeps"] <= 63 * 8   # at most 63 extra per step
    v1 = float(np.asarray(r.v("out"))[1])
    assert abs(v1 - _v_end_of_first_step(g, dt)) <= 1e-3 * A, v1   # was 0.66 / 1.02 V off


def _bound_located(g, dt):
    # every piece up to the turn-off is a sub-step of z_s = dt/(63*tau): SDIRK's log
    # amplitude is off by C3*z_s^3 per piece, C3*z_s^2*t/tau by t, which moves the crossing
    # by tau times that: C3*z_s^2*t_off (2x: the pieces' ceiling and the slow content)
    return 2 * C3 * (dt * (g + 1 / R) / C / 63) ** 2 * _t_off(g)


@pytest.mark.parametrize("dt", [DT / 2, DT / 4])
def test_a_later_stiff_step_locates_on_resolved_substeps(dt):
    # the first step (sub-stepped) and the step after it, whose turn-off is real (backward
    # Euler confirms it): located on single SDIRK trials of z = -5 / -2.5 it was early by
    # 0.0185 / 0.0366 dt (c3*dt*theta^3*z^2: the trial's R(z*theta) against e^(z*theta));
    # that step is sub-stepped too now. Was +1.00 / +1.49 dt before any sub-stepping.
    r = _run(200.0, dt)
    t_off = [e.t_estimated for e in r.commutation_events if not e.new_state][0]
    assert abs(t_off - _t_off(200.0)) <= _bound_located(200.0, dt), (t_off - _t_off(200.0)) / dt
    assert r.counters["restart_substeps"] >= 2 * 63   # the start-up step and the one after


@pytest.mark.xfail(strict=True, reason="tau = dt/30 < gamma^2*dt: the start's probe reads the charge as "
                   "a jump (a capacitor_loop record at t = 0): no conduction interval, no turn-off "
                   "(DECISIONS: a fast start-up charge read as an impulse)")
def test_a_turn_off_inside_stage_one_is_located():
    r = _run(600.0, DT)
    assert any(not e.new_state for e in r.commutation_events)


def test_a_resolved_startup_is_not_substepped():
    # tau = 4*dt: the mode is resolved by the step, nothing is re-taken
    r = _run(200.0, DT / 40)
    assert r.counters["restart_substeps"] == 0


def _rig(g, dt, losses=False):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, A, F, PH)
    b.add_diode("D", "in", "out", g, 1e-6)
    b.add_capacitor("C", "out", "gnd", C, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    if losses:
        b.set_device_losses("D", Tj=25.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=8 * DT, dt=dt, engine="pwl", discontinuity_restart=True,
                          enable_substep_state_correction=True)


@pytest.mark.parametrize("g,dt", [(200.0, DT), (200.0, DT / 2), (200.0, DT / 4)])
def test_a_substepped_turn_off_has_its_event_row(g, dt):
    # the pieces are the step's lines: the located turn-off is an inner event row (it was
    # missing: 64 pieces overflowed the 9-row store), at the time the sub-steps found, with
    # a left limit in the ON law and a right limit in the OFF law (KCL at node "in":
    # the source's branch current is -i_D)
    r = _rig(g, dt)
    t_off = [e.t_estimated for e in r.commutation_events if not e.new_state][0]
    # every step up to the turn-off's own is sub-stepped (63 extra pieces each, the cap)
    assert r.counters["restart_substeps"] >= 63 * int(np.ceil(t_off / dt))
    ie = r.inner_events
    (j,) = np.flatnonzero(np.asarray(ie["times"]) == t_off)
    lft, rgt = np.asarray(ie["left_states"])[j], np.asarray(ie["right_states"])[j]
    assert bool(np.asarray(ie["left_switch_states"])[j][0]) and not bool(np.asarray(ie["right_switch_states"])[j][0])
    # (v_in, v_out, i_V): round-off of a 24 V difference read through g_on is 200*24*1e-15
    assert abs(lft[2] + g * (lft[0] - lft[1])) <= 1e-6 * abs(lft[2]) + g * A * 1e-15
    assert abs(rgt[2] + 1e-6 * (rgt[0] - rgt[1])) <= 1e-6 * abs(rgt[2]) + 1e-6 * A * 1e-15
    assert rgt[1] == pytest.approx(lft[1], abs=1e-12 * A)   # the capacitor is continuous


def _e_cond_truth(g, n=400001):
    t = np.linspace(0.0, _t_off(g), n)
    i = g * (A * np.sin(2 * np.pi * F * t + PH) - _truth(g, t))
    return float(np.trapezoid(i * i / g, t))


@pytest.mark.parametrize("g,dt", [(200.0, DT), (200.0, DT / 4), (600.0, DT / 4)])
def test_a_substepped_step_books_its_losses_per_piece(g, dt):
    # each piece's line carries its own quadrature: the conduction energy is the mode's
    # i^2/g with SDIRK's log-amplitude error c3*z_s^2*|lambda|*t per piece; weighted by
    # e^(2*lambda*t) that is c3*z_s^2 relative (2x: the slow content). Measured 9.5e-4 /
    # 6.2e-5 / 5.4e-4 for 1.0e-3 / 6.4e-5 / 5.7e-4 predicted (the 0.2 J start-up charge)
    r = _rig(g, dt, losses=True)
    z_s = dt * (g + 1 / R) / C / 63
    e = r.device_energy("D")["E_cond_electrical"]
    assert e == pytest.approx(_e_cond_truth(g), rel=2 * C3 * z_s**2)
