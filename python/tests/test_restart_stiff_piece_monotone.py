"""A located diode turn-off can excite a mode its piece does not resolve: on a DCM
buck the switch node, held only by the two off-conductances, relaxes with
tau = L*(g_off,S + g_off,D) = 0.094 ns. SDIRK's amplification is negative for
h/tau > 1 + sqrt(2), so the 2 ns piece after the turn-off overshot the
equilibrium and stored V(sw) = 26.48 V on a 24 V buck (pwl + split, dt 0.2 us;
26.54 V at dt/2, dt/4). Such a piece's stage 2 is now re-taken as backward
Euler and kept when its local error is the smaller in the stored-energy norm;
the kept state is SDIRK's slow content with backward Euler's fast mode, counted
in counters["restart_monotone_pieces"] (attempts in "stage2_retries")."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

VIN, G_ON, G_OFF = 24.0, 200.0, 1e-6


def _buck(dt, form="conductance", g_off=G_OFF, R=200.0, t_end=8e-4, engine="pwl", **kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", VIN)
    if form == "conductance":
        b.add_switch("S", "vin", "sw", G_ON, g_off)
        b.add_diode("D", "gnd", "sw", G_ON, g_off)
    else:
        b.add_switch("S", "vin", "sw", form="branch", R_on=1 / G_ON, g_off=g_off)
        b.add_diode("D", "gnd", "sw", g_off=g_off, form="branch", R_on=1 / G_ON)
    b.add_inductor("L", "sw", "out", 47e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6, 0.0)
    b.add_resistor("R", "out", "gnd", R)
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        m.set(k, (t / 2e-5) % 1.0 < 0.49 - 1e-9)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if engine != "pwl":
            return p.simulate(b, t_end=t_end, dt=dt, engine=engine, switch_fn=fn, **kw)
        return p.simulate(b, t_end=t_end, dt=dt, engine="pwl", switch_fn=fn,
                          discontinuity_restart=True, enable_substep_state_correction=True, **kw)


# 1-4 ns: the located turn-off's piece is shorter than the mode (z ~ -1 on it at 210.104 us),
# so the full step after it met the mode at -8 V from rest: SDIRK's R(-21.3) = -0.149 stored
# 24.47 V there (25.52 V at 350.2 us; 26.37 / 24.18 / 24.75 / 28.03 V at dt 1 / 2.5 / 3.25 / 0.7 ns).
# That step is judged too now. (Some other dt still exceed the bound on the piece's own row: SDIRK
# kept there at z just below -(1 + sqrt2), where its local error is the smaller; docs/known-limitations.md)
@pytest.mark.parametrize("dt", [2e-7, 1e-7, 5e-8, 4e-9, 3.25e-9, 2.5e-9, 2e-9, 1e-9, 7e-10])
def test_the_switch_node_stays_inside_its_physical_range(dt):
    r = _buck(dt)
    v = np.asarray(r.v("sw"))
    # bound: an ON device adds at most |i_L|/g_on beyond the rails (V_f = 0); OFF, the
    # node is a conductance divider of the rails plus i_L/(2 g_off) relaxing to V(out)
    eps = np.max(np.abs(np.asarray(r.i("L")))) / G_ON
    # was 26.48 / 26.54 / 26.54 V (and 25.52 / 26.37 V at 2 / 1 ns). At 1 ns the maximum, 24.049 V,
    # 0.016 V inside the bound, is the row at the end of a located turn-off's piece (690.371 us), not a
    # step after it: that row keeps the piece's own error (exact 21.41 V; docs/known-limitations.md).
    # Its z = -2.91 sits 0.12 from the -3.036 switch-over to backward Euler (which lowers it), and
    # the row moves smoothly with the piece length: not a decision at round-off
    assert v.max() <= VIN + eps, v.max()
    assert v.min() >= -eps, v.min()
    assert r.counters["restart_monotone_pieces"] > 0   # 34-39 at 0.05-0.2 us; 50-67 at 0.7-4 ns


@pytest.mark.parametrize("sens", [None, ["R.R"]], ids=["plain", "sensitivities"])
def test_the_step_after_a_short_piece_follows_the_exact_engine(sens):
    # dt 2 ns, the turn-off at 210.1039 us: its piece is 0.096 ns (z = -1.0 on it, not judged)
    # and the full step after it met -8.0 V of the mode. SDIRK stored V(sw) 1.19 V above the
    # exact engine there; judged, it keeps backward Euler's lag, 8 V * R_b(-21.3) = 0.07 V.
    # With the sensitivities on the carried re-take records its own stage (the same rows)
    kw = {} if sens is None else {"sensitivities": sens}
    r, ex = _buck(2e-9, t_end=2.12e-4, **kw), _buck(2e-9, t_end=2.12e-4, engine="dsed")
    t, v = np.asarray(r.times), np.asarray(r.v("sw"))
    te, ve = np.asarray(ex.times), np.asarray(ex.v("sw"))
    k = np.searchsorted(t, 210.1039e-6)     # the piece's end row (its own error is the piece's)
    err = np.abs(v[k + 1:k + 4] - np.interp(t[k + 1:k + 4], te, ve))
    # measured 0.069 / 0.010 / 0.009 V; 0.2 V is 3x the lag and 1/6 of the miss
    assert err.max() < 0.2, err             # was 1.19 / 0.18 / 0.15 V


def test_no_stiff_piece_no_retake():
    # branch form without off-conductances: no fast mode at the turn-off, nothing re-taken
    r = _buck(2e-7, form="branch", g_off=0.0)
    assert r.counters["restart_monotone_pieces"] == 0
    assert np.max(r.v("sw")) <= VIN + 1e-9


def test_a_rejected_retake_records_the_sdirk_stage_for_the_sensitivities():
    # g_off = 1e-8: the first DCM turn-off's piece reads z ~ -7e4, where SDIRK's overshoot
    # (|R| ~ 7e-5) is below backward Euler's slow error: the re-take is made and rejected
    run = dict(t_end=1.5e-4)   # (the next on-to-off stage 2 refuses the sensitivities)
    r = _buck(2e-7, g_off=1e-8, sensitivities=["R.R"], **run)
    assert r.counters["stage2_retries"] >= 1
    assert r.counters["restart_monotone_pieces"] == 0
    # a rejected re-take leaves SDIRK's stage, with or without the sensitivities
    plain = _buck(2e-7, g_off=1e-8, **run)
    assert np.array_equal(np.asarray(r.v("out")), np.asarray(plain.v("out")))
    d = 1e-6
    fd = (np.asarray(_buck(2e-7, g_off=1e-8, R=200 * (1 + d), **run).v("out"))[-1]
          - np.asarray(_buck(2e-7, g_off=1e-8, R=200 * (1 - d), **run).v("out"))[-1]) / (400 * d)
    # bound: this circuit's runs agree with the central difference to 2.7e-6 (kept,
    # rejected, no re-take alike: the located times' linearization and the difference's
    # round-off); 1e-4 leaves a 30x margin
    assert r.sens("out", "R.R")[-1] == pytest.approx(fd, rel=1e-4)


def _ring(dt, w_dt0=10.0, kz=0.6, t_end=1e-3):
    # the DCM buck with a node capacitance at sw: after the diode turns off, L and Cp
    # ring at w = w_dt0 / 0.2 us; Rp = Z0 / kz damps it (zeta = kz / 2) and starts the
    # ring with both v_sw and i_L off their equilibrium
    w = w_dt0 / 2e-7
    cp = 1.0 / (w * w * 47e-6)
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", VIN)
    b.add_switch("S", "vin", "sw", G_ON, G_OFF)
    b.add_diode("D", "gnd", "sw", G_ON, G_OFF)
    b.add_capacitor("Cp", "sw", "gnd", cp, 0.0)
    b.add_resistor("Rp", "sw", "gnd", np.sqrt(47e-6 / cp) / kz)
    b.add_inductor("L", "sw", "out", 47e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6, 0.0)
    b.add_resistor("R", "out", "gnd", 200.0)
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        m.set(k, (t / 2e-5) % 1.0 < 0.49 - 1e-9)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=t_end, dt=dt, engine="pwl", switch_fn=fn,
                          discontinuity_restart=True, enable_substep_state_correction=True)


@pytest.mark.parametrize("dt", [1.9e-7, 2.1e-7])
def test_an_under_resolved_ring_is_not_re_taken_into_a_worse_state(dt):
    # w*h of the pieces after the turn-offs: 8-10. The ring passes the ratio test and
    # reads a smaller backward-Euler error from the real-mode fit, but that fit does not
    # predict the backward-Euler stage (a complex pair): 17 / 18 pieces were kept, with
    # local errors against the closed form up to 1.71x SDIRK's. Now SDIRK's stage stands.
    r = _ring(dt)
    assert r.counters["stage2_retries"] > 0          # the ratio test still fires (30 / 38)
    assert r.counters["restart_monotone_pieces"] == 0
