"""A pulse ramp into a diode-only capacitor (pwl + rule + split): the ramp's corners are events.

A pulse source (0 -> 24 V, rise time tr) charges C = 1 mF through a PWL diode (tau = C/g_on
<< dt) into R = 200 Ohm. Truth (closed form): the diode conducts from the ramp start; the
capacitor lags the ramp by s*tau (s = 24/tr), conducting i = C*s, and the lag decays over tau
after the ramp's end; the diode's conduction energy is the integral of g*(u - v)^2. A ramp
corner is no jump, so it was not an event: the split's sub-steps (sized for the fast mode)
ended with one piece across the ramp's end, and SDIRK integrated across the corner: E_cond
-41 % to -74 % at tau = dt/1000, -33 % at tau = dt/100, tr = 0.3*dt (a sample 6.9e-3 V off).
The corners are now events of the split; a corner alone is no time event (the state and the
sources are continuous there), so the piece after the ramp's end, whose decay the probe reads
as a jump, is sub-stepped like a start-up charge (no record).

Bound (derived): the ramp's own piece starts with the lag building up over tau; for
tau > gamma^2 * tr the probe reads no jump there and one SDIRK piece of z = -tr/tau carries it
(open: docs/known-limitations.md). Its error is in the build-up's energy, at most the build-up
deficit itself, 1.5*tau*(C*s)^2/g = 1.5*C*(s*tau)^2, plus the decay's 1/2*C*(s*tau)^2: 2*C*(s*tau)^2.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

V, C, R, DT = 24.0, 1e-3, 200.0, 50e-6


def _run(g, tr, t0, losses=True, split=True):
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("V", "in", "gnd", 0.0, V, t0, 1.0, 0.0, tr, 0.0)
    b.add_diode("D", "in", "out", g, 1e-6)
    b.add_capacitor("C", "out", "gnd", C, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    if losses:
        b.set_device_losses("D", Tj=25.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t0 + 6 * DT, dt=DT, engine="pwl", discontinuity_restart=True,
                          enable_substep_state_correction=split)


def _truth(g, tr, t0, ts):
    """v(ts) and the diode's conduction energy: exact for a piecewise-linear input on each
    sub-interval of a fine grid (C v' = g(u - v) - v/R; the diode stays on, v < u)."""
    a, b = (g + 1 / R) / C, g / C
    t = np.unique(np.concatenate([np.linspace(t0, t0 + tr, 20001), np.linspace(t0, ts[-1], 200001), ts]))
    u = np.clip((t - t0) / tr, 0.0, 1.0) * V
    v = np.zeros_like(t)
    for i in range(1, len(t)):
        h = t[i] - t[i - 1]
        e = np.exp(-a * h)
        s = (u[i] - u[i - 1]) / h
        v[i] = e * v[i - 1] + b / a * (u[i] - e * u[i - 1]) - b * s / a**2 * (1 - e)
    return np.interp(ts, t, v), np.trapezoid(g * np.maximum(u - v, 0.0) ** 2, t)


@pytest.mark.parametrize("t0", [10 * DT, 10.37 * DT])
@pytest.mark.parametrize("k,trf", [(1000, 0.03), (1000, 0.1), (1000, 0.3), (100, 0.1), (100, 0.3)])
def test_a_pulse_ramp_into_a_diode_capacitor_books_its_conduction(k, trf, t0):
    g, tr = C * k / DT, trf * DT
    r = _run(g, tr, t0)
    t = np.asarray(r.times)
    v = np.asarray(r.v("out"))
    m = t > t0
    vt, e_true = _truth(g, tr, t0, t[m])
    e = r.device_energy("D")["E_cond_electrical"]
    tau, s = C / g, V / tr
    assert not [x for x in r.reinit_records if x.t >= t0]   # no impulse: the conduction is resolved
    assert abs(e - e_true) <= 2 * C * (s * tau) ** 2, (e, e_true)   # was -41 % .. -74 %
    # the samples sit past the ramp: its lag has decayed (exp(-tr/tau) of s*tau at most)
    assert np.max(np.abs(v[m] - vt)) <= 1e-6 * V


@pytest.mark.parametrize("split", [True, False])
def test_an_ideal_edge_into_a_diode_capacitor_keeps_its_impulse(split):
    """tr = 0: the source's jump is the model's instant; the capacitor_loop record holds
    1/2*C*V^2, the tau -> 0 limit of the conduction's energy (closed form at tau = dt/1000:
    0.28802 J, -7.6e-5 from the record)."""
    g, t0 = C * 1000 / DT, 10 * DT
    r = _run(g, 0.0, t0, split=split)
    recs = [x for x in r.reinit_records if x.t >= t0]
    assert len(recs) == 1 and recs[0].kind == "capacitor_loop" and recs[0].t == pytest.approx(t0, abs=1e-12)
    assert recs[0].dW == pytest.approx(0.5 * C * V**2, rel=1e-3)
    assert r.counters["restart_substeps"] == 0


@pytest.mark.parametrize("ulps", [-1, 0, 1])
def test_a_jump_within_snap_of_another_sources_corner_stays_a_time_event(ulps):
    """review: an ideal edge 1 ulp after another source's ramp corner was skipped by the
    corners' sequence and taken as a corner (no record, 63 sub-steps)."""
    g, t0, r1 = C * 1000 / DT, 10.37 * DT, 0.2 * DT
    corner = t0
    for _ in range(abs(ulps)):
        corner = np.nextafter(corner, -np.inf if ulps > 0 else np.inf)
    ts = corner - r1
    while ts + r1 != corner:
        ts = np.nextafter(ts, np.inf if ts + r1 < corner else -np.inf)
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("V", "in", "gnd", 0.0, V, t0, 1.0, 0.0, 0.0, 0.0)
    b.add_pulse_voltage_source("VA", "a", "gnd", 0.0, 1.0, ts, 1.0, 0.0, r1, 0.0)
    b.add_resistor("RA", "a", "gnd", 1e3)
    b.add_diode("D", "in", "out", g, 1e-6)
    b.add_capacitor("C", "out", "gnd", C, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=t0 + 3 * DT, dt=DT, engine="pwl", discontinuity_restart=True,
                       enable_substep_state_correction=True)
    recs = [x for x in r.reinit_records if x.t >= t0 - DT]
    assert len(recs) == 1 and recs[0].kind == "capacitor_loop"
    assert recs[0].dW == pytest.approx(0.5 * C * V**2, rel=1e-3)


def test_the_rule_without_the_split_keeps_its_ramp_impulse():
    """Without the split a corner is no event (unchanged): the rule alone reads the ramp as a
    jump and books 1/2*C*V^2 (50x the conduction at tr = 0.1*dt, tau = dt/1000)."""
    g, tr, t0 = C * 1000 / DT, 0.1 * DT, 10 * DT
    r = _run(g, tr, t0, split=False)
    recs = [x for x in r.reinit_records if x.t >= t0]
    assert len(recs) == 1 and recs[0].kind == "capacitor_loop"
