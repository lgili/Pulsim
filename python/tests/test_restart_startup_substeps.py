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


def _z_followed(g, dt):
    # substep_run follows the mode over Ze = min(Z, ln(J/tol)) time constants in 63 pieces
    # (the rest one piece): J the probe's jump (~ the source at t = 0), tol its noise band
    z = dt * (g + 1 / R) / C
    j = A * np.sin(PH)
    return min(z, np.log(j / (1e-8 * (1 + 2 * j))))


@pytest.mark.parametrize("k", [5, 10, 12, 15, 30, 100, 1000])   # tau = dt/k, gamma^2*dt = dt/11.66
def test_a_startup_charge_faster_than_the_window_is_substepped_not_an_impulse(k):
    # tau < gamma^2*dt was read by the start's probe as a jump (a capacitor_loop record at
    # t = 0 booking ~1/2*C*V^2 to D, no turn-off): v(dt) +0.243 / +0.201 / +0.111 / +0.041 /
    # +0.0097 V at k = 12 / 15 / 30 / 100 / 1000, a cliff at k = 11.66 (+2.8e-4 V at 11.5).
    # A capacitor charged through PWL diodes only is sub-stepped instead: no cliff.
    g = k * C / DT
    r = _rig(g, DT, losses=True)
    assert len(r.reinit_records) == 0
    ze = _z_followed(g, DT)
    z_s, tau = ze / 63, C / (g + 1 / R)
    # inside the first step the crossing moves by tau*c3*Ze*z_s^2 (see _bound; 2x the slow
    # content); k = 5 turns off in the second step (theta = 0.117 into it), located on a
    # single SDIRK trial of z*theta: c3*dt*theta^3*z^2 (see substep_judge; 2x)
    t_off = [e.t_estimated for e in r.commutation_events if not e.new_state][0]
    th = _t_off(g) / DT - 1
    bound = 2 * C3 * tau * ze * z_s**2 if th < 0 else 2 * C3 * DT * th**3 * (DT / tau) ** 2
    assert abs(t_off - _t_off(g)) <= bound, (t_off - _t_off(g)) / DT
    v1 = float(np.asarray(r.v("out"))[1])
    assert abs(v1 - _v_end_of_first_step(g, DT)) <= 1e-3 * A, v1
    # the conduction energy (see test_a_substepped_step_books_its_losses_per_piece) and
    # the balance: source energy (closed form) = conduction + stored + resistor
    e = r.device_energy("D")["E_cond_electrical"]
    assert e == pytest.approx(_e_cond_truth(g), rel=2 * C3 * z_s**2)
    t, v = np.asarray(r.times), np.asarray(r.v("out"))
    out = e + 0.5 * C * v[-1] ** 2 + np.trapezoid(v * v / R, t)
    assert out == pytest.approx(_e_src_truth(g), rel=2 * C3 * z_s**2)


def test_without_the_split_the_fast_charge_stays_an_impulse():
    # the rule alone keeps the record (unchanged): 1/2*C*J^2 booked to D, and the capacitor
    # holds J while the truth follows the falling source to t_off: the stored energy is
    # high by ~C*V*|dv_src/dt|*t_off (2x: the record's own excess over E_cond)
    g = 30 * C / DT
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, A, F, PH)
    b.add_diode("D", "in", "out", g, 1e-6)
    b.add_capacitor("C", "out", "gnd", C, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    b.set_device_losses("D", Tj=25.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=8 * DT, dt=DT, engine="pwl", discontinuity_restart=True,
                       enable_substep_state_correction=False)
    (rec,) = r.reinit_records
    assert rec.kind == "capacitor_loop" and rec.cause == "D" and rec.t == 0.0
    j = A * np.sin(PH)
    assert rec.dW == pytest.approx(0.5 * C * j**2, rel=1e-2)
    t, v = np.asarray(r.times), np.asarray(r.v("out"))
    out = r.device_energy("D")["E_cond_electrical"] + rec.dW + 0.5 * C * v[-1] ** 2 + np.trapezoid(v * v / R, t)
    slope = abs(A * 2 * np.pi * F * np.cos(PH))
    assert abs(out - _e_src_truth(g)) <= 2 * C * j * slope * _t_off(g)


def _mosfet_rig(r_on, split, loop="M", t_gate=2 * DT):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "n1", "gnd", C, 10.0)
    b.add_capacitor("C2", "n2", "gnd", C, 0.0)
    if loop == "M":
        b.add_mosfet("M", "n1", "n2", r_on)
    elif loop == "MD":   # a diode in series: the dominant capacitor sees D only
        b.add_mosfet("M", "n1", "m", r_on)
        b.add_diode("D", "m", "n2", 1e3, 1e-9)
    else:
        b.add_diode("D", "n1", "m", 1e3, 1e-9)
        b.add_mosfet("M", "m", "n2", r_on)
    b.add_resistor("R", "n2", "gnd", 1e6)
    ns, k = b.graph.num_switches, b.switch_index_of("M")

    class Gate:   # next_edge_after: an edge inside a step is the split's event there
        def __call__(self, t):
            m = p.SwitchStateMask(ns)
            m.set(k, t >= t_gate - 1e-15)
            return m

        def next_edge_after(self, t):
            return t_gate if t < t_gate else float("inf")

    fn = Gate()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=6 * DT, dt=DT, switch_fn=fn, engine="pwl", discontinuity_restart=True,
                          enable_substep_state_correction=split)


@pytest.mark.parametrize("t_gate", [2 * DT, 2.4 * DT])   # at a step start, inside a step
@pytest.mark.parametrize("loop", ["M", "MD", "DM"])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("r_on", [1e-3, 1 / 300])   # tau = C/2*R_on = dt/100000, dt/30
def test_a_gate_closing_onto_a_charged_capacitor_keeps_its_impulse(r_on, split, loop, t_gate):
    # the control: a switch the gate closes is the model's instant; its loop (the MOSFET
    # and its body diode) is not sub-stepped and books 1/2*C_eq*dV^2 = 25 mJ to M (the
    # same 0.0249999999675 / 0.0249999999383 J before and after the change). With a
    # diode in series the dominant capacitor sees only D: the gate edge keeps the impulse
    # (review: C1 -M- D - C2 was sub-stepped, 63 pieces, no record; at an edge inside a
    # step, 126 pieces)
    r = _mosfet_rig(r_on, split, loop, t_gate)
    (rec,) = r.reinit_records
    # (the rule alone takes an edge inside a step at that step's start)
    t_rec = t_gate if split else np.floor(t_gate / DT + 1e-9) * DT
    assert rec.kind == "capacitor_loop" and rec.t == pytest.approx(t_rec, rel=1e-9)
    assert rec.cause == "M" if loop == "M" else rec.cause in ("M", "D")
    assert rec.dW == pytest.approx(0.5 * (C / 2) * 10.0**2, rel=1e-6 if loop == "M" else 1e-2)
    assert r.counters["restart_substeps"] == 0


def test_a_resolved_startup_is_not_substepped_with_the_judge_off(monkeypatch):
    # tau = 4*dt: the mode is resolved by the step; with the inrush judge off
    # (PULSIM_INRUSH_SUBSTEP=0, the off switch since 64a-10) nothing is re-taken
    monkeypatch.setenv("PULSIM_INRUSH_SUBSTEP", "0")
    r = _run(200.0, DT / 40)
    assert r.counters["restart_substeps"] == 0


def test_the_inrush_judge_is_on_by_default_and_sub_steps_that_start_up(monkeypatch):
    """Round 64a-8. "Resolved" at tau = 4*dt still leaves v(out) +1.05e-2 V off the closed
    form after the first step and the diode's energy +0.30 % high (+3.0 % at tau = dt). The
    inrush judge sub-steps it: +4.1e-4 V, +0.021 % (+0.010 % at tau = dt). On by default
    since round 64a-10 (no reference reading moved away from dsed, two toward it; the
    device x h/tau energy matrix no worse in any cell); PULSIM_INRUSH_SUBSTEP=0 turns it off."""
    dt = DT / 40

    def err(r):
        return abs(float(np.interp(dt, np.asarray(r.times), np.asarray(r.v("out")))) - _truth(200.0, dt))

    monkeypatch.delenv("PULSIM_INRUSH_SUBSTEP", raising=False)
    r1 = _run(200.0, dt)
    assert r1.counters["restart_substeps"] > 0 and err(r1) < 2e-3
    monkeypatch.setenv("PULSIM_INRUSH_SUBSTEP", "0")
    r0 = _run(200.0, dt)
    assert r0.counters["restart_substeps"] == 0 and err(r0) > 5e-3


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


@pytest.mark.parametrize("g,dt", [(200.0, DT), (200.0, DT / 2), (200.0, DT / 4), (600.0, DT), (20000.0, DT)])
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


def _e_src_truth(g, n=400001):
    t = np.linspace(0.0, _t_off(g), n)
    vs = A * np.sin(2 * np.pi * F * t + PH)
    return float(np.trapezoid(vs * g * (vs - _truth(g, t)), t))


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
