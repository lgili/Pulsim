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
# That step is judged too now. 7.5e-10 / 1.45e-9 / 1.85e-9 stored 24.639 / 24.656 / 24.656 V on the
# piece's own row (SDIRK kept at z just below -(1 + sqrt2)): that row takes the mode's exact decay now
# (0 of 191 dt from 0.5 to 10 ns above the bound, 16 before)
@pytest.mark.parametrize("dt", [2e-7, 1e-7, 5e-8, 4e-9, 3.25e-9, 2.5e-9, 2e-9, 1.85e-9, 1.45e-9, 1e-9,
                                7.5e-10, 7e-10])
def test_the_switch_node_stays_inside_its_physical_range(dt):
    r = _buck(dt)
    v = np.asarray(r.v("sw"))
    # bound: an ON device adds at most |i_L|/g_on beyond the rails (V_f = 0); OFF, the
    # node is a conductance divider of the rails plus i_L/(2 g_off) relaxing to V(out)
    eps = np.max(np.abs(np.asarray(r.i("L")))) / G_ON
    # was 26.48 / 26.54 / 26.54 V (and 25.52 / 26.37 V at 2 / 1 ns). At 1 ns the maximum was 24.049 V,
    # the row at the end of a located turn-off's piece (690.371 us, exact 21.41 V, z = -2.91): that
    # row takes the mode's exact decay now (test below)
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


def _piece_end_rows(r, L=47e-6):
    """(row index, row, closed form, z) for each piece after a located zero-current turn-off: the
    closed form of the OFF mode (tau = 2*g_off*L, V(out) held over the piece) started from the
    current the piece integrates from, the cut's left limit, so only the piece's integration
    error is graded. (The right-limit row is the slow manifold of that 2e-13 s mode, as the
    exact engine's: v(sw) = v(out) and the leak current; the piece still decays the mode.)"""
    w = p.with_event_limits(r)
    t, il, vo = np.asarray(w.times), np.asarray(w.i("L")), np.asarray(w.v("out"))
    tg, vg = np.asarray(r.times), np.asarray(r.v("sw"))
    idx, tau, out = np.searchsorted(t, tg), 2 * G_OFF * L, []
    for kg in range(1, len(tg)):
        j = idx[kg]
        # (the start-up's first turn-off at t ~ 0 is not a DCM piece)
        if j < 2 or tg[kg] < 1e-5 or t[j - 1] <= tg[kg - 1] or abs(il[j - 1]) > 1e-3:
            continue
        h = tg[kg] - t[j - 1]
        # the switch OFF over the piece (_buck's gate): not a gate edge's piece
        if not 0 < h < tg[kg] - tg[kg - 1] or (tg[kg] - h / 2) / 2e-5 % 1.0 < 0.49:
            continue
        i_eq = G_OFF * VIN - 2 * G_OFF * vo[j - 1]
        i_end = i_eq + (il[j - 2] - i_eq) * np.exp(-h / tau)
        out.append((kg, vg[kg], (G_OFF * VIN - i_end) / (2 * G_OFF), -h / tau))
    return out


@pytest.mark.parametrize("dt", [1e-9, 1.45e-9, 3e-9, 5.45e-9])
def test_the_short_piece_end_row_takes_the_exact_decay_of_its_mode(dt):
    # The row at the end of the piece after a located turn-off kept the integrator's amplification
    # error on the fast mode, (R(z) - e^z) * f, f ~ 22.7 V: 2.64 / 2.62 / 2.40 / 2.78 V off at
    # 1 / 1.45 / 3 / 5.45 ns (backward Euler's lag; SDIRK's overshoot put 1.45 ns above the bound).
    # With z < -(1 + sqrt2) the row is moved along x_s - x_b to the mode's exact decay. Measured:
    # 2.2e-6 / 3.5e-6 / 6.9e-6 / 1.24e-5 V (the closed form holds V(out) over the piece, an
    # O(h * dV(out)/dt) approximation). 1e-3 V is 80x the largest, 1/2400 of the old error.
    # The row is a combination of two solves at the same instant and sources, and its capacitor
    # currents are the same combination of theirs: KCL at `out` closes on those rows as on the
    # others. Measured 2.8e-9 .. 2.6e-7 A on them (1.1e-9 .. 2.2e-7 A before the change; up to
    # 5.2e-5 A on the untouched rows of the same runs); bound 1e-6 A, 4x the largest
    r = _buck(dt, record_currents=["C"])
    rows = [(k, v, c) for k, v, c, z in _piece_end_rows(r) if z < -(1 + np.sqrt(2)) - 0.05]
    assert len(rows) >= 20, len(rows)
    err = max(abs(v - c) for _, v, c in rows)
    assert err < 1e-3, err
    k = [k for k, _, _ in rows]
    kcl = (np.asarray(r.i("L")) - np.asarray(r.i("C")) - np.asarray(r.v("out")) / 200.0)[k]
    assert np.abs(kcl).max() < 1e-6, kcl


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
    # a rejected re-take leaves SDIRK's stage, with or without the sensitivities. Without them
    # the piece's end row also takes its mode's exact decay (kink_correct, skipped with the
    # sensitivities: no recorded derivative) where the one-mode fit holds, which at a few ulps
    # it does on some value draws: at z ~ -7e4 the mode is gone from both second stages, so
    # the move is round-off, at most 1.5e-12 V on out over 40 draws (0 on the nominal one).
    # Bound 1e-9 V, 680x that
    plain = _buck(2e-7, g_off=1e-8, **run)
    assert np.abs(np.asarray(r.v("out")) - np.asarray(plain.v("out"))).max() <= 1e-9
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


def test_a_corrected_row_keeps_the_inductor_volt_second_balance():
    """The corrected end row moves the inductor current by L·k·(i_s − i_b); the step's integral
    of every state quantity is moved with it (the same combination of the two solves'
    quadratures), so ∫v_L dt = L·Δi holds over each period of an in-loop recorder and over the
    run (res.integral, res.avg). The row moved alone left 4.6e-10 V·s per period and 1.3e-9 V·s
    over the run; an uncorrected run's error (the restart pieces' quadrature and the sums'
    round-off) is 5.4e-15 and 2.1e-14 V·s. Bound 1e-12 V·s: 185x above the latter, 460x under
    the former"""
    r = _buck(3e-9, t_end=2e-4, recorders=[p.Recorder("q", ["v(sw) - v(out)"], keep="none", period=2e-5)])
    assert r.counters["restart_monotone_pieces"] >= 1   # (a corrected piece, else nothing is tested)
    per = r.recorded["q"].periods["v(sw) - v(out)"]
    i0, i1 = np.asarray(r.at("i(L)", per["t0"])), np.asarray(r.at("i(L)", per["t1"]))
    assert np.abs(per["integral"] - 47e-6 * (i1 - i0)).max() <= 1e-12
    il = np.asarray(r.i("L"))
    flux = 47e-6 * (il[-1] - il[0])
    assert abs(r.integral("v(sw)") - r.integral("v(out)") - flux) <= 1e-12
    assert abs((r.avg("v(sw)") - r.avg("v(out)")) * 2e-4 - flux) <= 1e-12
