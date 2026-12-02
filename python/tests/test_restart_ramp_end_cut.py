"""A current that ramps to zero inside a restart piece is cut there, not dropped as an impulse.

A boost cell: 12 V, L = 50 uH, a 0.25 us gate pulse each 10 us (i_pk = 60 mA), an exponential
(Shockley, Newton) freewheel diode into C = 1 uF || 1 kOhm held at v0. After the turn-off the
current falls at r = (12 - v0 - V_D)/L and ends at theta = i_pk/|r| inside the piece [10.25,
10.5] us (h = 0.25 us, gamma*h = 73 ns). For theta < 1.185*gamma*h the restart probe's jump test
reads that ramp as a jump: it used to book a `cut_set` and discard the 60 mA (the charge
1/2*i*theta never reached the output). It is now cut at theta (piece A on the slope, piece B
from rest) while theta >= gamma^2*h (what the probe can tell from a fast mode); below that the
impulse stays (the rule's own resolution), and a genuine cut still books 1/2*L*i^2.

Charge bound (derived): the scheme integrates a linear ramp exactly; the ramp's curvature is
the diode's forward voltage moving over the conduction, at most n*V_T*ln(i_pk/I_S) against
|v_L|, so |Q - Q_fine| <= 2*(n*V_T*ln(i_pk/I_S)/|v_L|) * 1/2*i_pk*theta (a factor 2 margin), and
the step-end output voltage moves by that over C.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import pulsim as p

L, C, R, VIN, IS, N = 50e-6, 1e-6, 1e3, 12.0, 1e-12, 1.2
DT, TE, TB = 0.5e-6, 10.25e-6, 10.5e-6
IPK = VIN * 0.25e-6 / L


def _run(v0, k, diode=True, dt=DT, sign=1):
    """sign = -1: the mirror cell (-12 V, the diode reversed, v0 < 0: the current ramps
    up from -i_pk to rest)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", sign * VIN)
    b.add_inductor("L", "vin", "sw", L)
    b.add_switch("S", "sw", "gnd", 50.0, 1e-7)
    if diode:
        b.add_shockley_diode("D", *(("sw", "out") if sign > 0 else ("out", "sw")), I_S=IS, n=N)
    b.add_capacitor("C", "out", "gnd", C, sign * v0)
    b.add_resistor("R", "out", "gnd", R)
    fn = p.make_pwm_switch_fn(100e3, 0.025, b.switch_index_of("S"), b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, 10e-6 + 2 * dt, engine="pwl", dt=dt / k, switch_fn=fn,
                          discontinuity_restart=True, enable_substep_state_correction=True)


def _edge(r, tb=TB, sign=1):
    t = np.asarray(r.times)
    v = sign * np.asarray(r.v("out"))
    m = (t >= TE - 0.25e-6 - 1e-13) & (t <= tb + 1e-13)
    q = C * (v[m][-1] - v[m][0]) + np.trapezoid(v[m], t[m]) / R   # into C || R over [10, tb]
    cs = [rec for rec in r.reinit_records if rec.kind == "cut_set" and TE - 0.3e-6 < rec.t < tb]
    return q, float(np.interp(tb, t, v)), cs


def _bound(v0):
    vl = v0 + 0.7 - VIN   # |v_L| during the ramp
    theta = IPK * L / vl
    return 2 * (N * 0.02585 * math.log(IPK / IS) / vl) * 0.5 * IPK * theta, theta


def test_a_ramp_ending_at_0p3_h_is_cut_not_dropped():
    v0 = 52.0   # theta = 0.31 h: inside the jump test's window, above gamma^2*h
    q, vb, cs = _edge(_run(v0, 1))
    q_f, vb_f, cs_f = _edge(_run(v0, 200))
    bq, theta = _bound(v0)
    assert 0.25 < theta / 0.25e-6 < 0.35 and not cs_f
    assert not cs   # no impulse: the current reached the output
    assert abs(q - q_f) <= bq   # the base delivered 0.089 nC of 2.24
    assert abs(q - 0.5 * IPK * theta) <= 0.1 * 0.5 * IPK * theta
    assert abs(vb - vb_f) <= bq / C


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("dt", [0.5e-6, 1e-6, 2e-6])
@pytest.mark.parametrize("f", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.86, 0.9, 0.95])
def test_a_ramp_ending_anywhere_in_the_piece_is_within_the_bound(f, dt, sign):
    """The ramp ends at theta = f*h of the restart piece h = dt - 0.25 us (the gate edge at
    10.25 us splits the step [10, 10 + dt]). The probe's jump test reads theta < 1.185*gamma*h
    (0.35 h); a later end up to 3*gamma*h (0.88 h) is read from the probe's stages and cut
    there; one after 0.88 h is integrated across. Before the late read the base was outside
    the bound from 0.36 h to 0.80 h (+17 % charge at 0.70 h, -24 % at 0.36 h; 2.8 bounds at
    0.5 h). A cut that lands short of theta leaves the rest of the current to piece B's
    probe, an impulse of at most 1/2*L*i_r^2, i_r the curvature's share of i_pk (the bound's
    own factor): a cut missed altogether books 1/2*L*i_pk^2. The bound grows with theta/|v_L|:
    at h = 0.75 and 1.75 us the base's +20 % stays inside it, so there the cut count is the
    check; it is not decided at round-off (the probe's rest test reads |D3| <= 3e-5 of the
    move against its 1e-2, the kink test 4.3 times its threshold or more up to 0.8 h)."""
    h = dt - 0.25e-6
    v0 = VIN - 0.7 + IPK * L / (f * h)
    tb = 10e-6 + dt
    r = _run(v0, 1, dt=dt, sign=sign)
    q, _, cs = _edge(r, tb, sign)
    q_f, _, _ = _edge(_run(v0, 200, dt=dt, sign=sign), tb, sign)
    bq, theta = _bound(v0)
    assert abs(theta - f * h) < 1e-3 * h
    assert abs(q - q_f) <= bq
    i_r = 2 * (N * 0.02585 * math.log(IPK / IS) / (v0 + 0.7 - VIN)) * IPK
    assert all(rec.dW <= 0.5 * L * i_r**2 for rec in cs)
    if 0.4 <= f <= 0.8:   # the late window this read closes: cut (2 = both periods' edges)
        assert r.counters["n_restart_cuts"] == 2


def test_a_ramp_shorter_than_gamma2_h_stays_an_impulse():
    v0 = 200.0   # theta = 0.07 h < gamma^2*h = 0.086 h: unresolved, the rule's impulse
    _, _, cs = _edge(_run(v0, 1))
    assert len(cs) == 1 and cs[0].t == pytest.approx(TE, abs=1e-12)
    assert cs[0].dW == pytest.approx(0.5 * L * IPK**2, rel=1e-3)


def test_a_genuine_cut_still_books_its_energy():
    _, _, cs = _edge(_run(36.0, 1, diode=False))
    assert len(cs) == 1
    assert cs[0].dW == pytest.approx(0.5 * L * IPK**2, rel=1e-3)


def test_the_ramp_end_probe_adds_no_user_callback_call():
    """The probe that reads the ramp's rate (one BE stage of eps = 1e-3*gamma*h from the
    piece start) keeps a b_extra_fn at its stage-1 value, as the start's other probe
    solves do: a stateful callback is called once per solve time, never at t + eps
    (before: one extra call at 10.25 us + 7.3e-11 s per probe). The probe's Newton
    solves are not the run's: the round-off accept count is the run's own (0 here)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", VIN)
    b.add_inductor("L", "vin", "sw", L)
    b.add_switch("S", "sw", "gnd", 50.0, 1e-7)
    b.add_shockley_diode("D", "sw", "out", I_S=IS, n=N)
    b.add_capacitor("C", "out", "gnd", C, 52.0)
    b.add_resistor("R", "out", "gnd", R)
    fn = p.make_pwm_switch_fn(100e3, 0.025, b.switch_index_of("S"), b.graph.num_switches)
    n = b.pool.state_size(b.graph)
    ts = []

    def bx(t):
        ts.append(t)
        return [0.0] * n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 11e-6, engine="pwl", dt=DT, switch_fn=fn, b_extra_fn=bx,
                       discontinuity_restart=True, enable_substep_state_correction=True)
    ts = np.asarray(ts)
    assert r.counters["n_restart_cuts"] >= 1   # the probe ran (the ramp's cut)
    assert not np.any((ts > TE) & (ts < TE + 1e-9))
    assert np.array_equal(np.asarray(r.v("out")), np.asarray(_run(52.0, 1).v("out")))
    assert r.newton_roundoff_accepts == 0
