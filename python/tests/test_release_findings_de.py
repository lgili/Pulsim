"""Release findings, groups D and E (and F-6-1): the variable-step engine
and the control tick. Each test reproduces a finding of
openspec/changes/update-number-changing-release (open ones: update-3.0-follow-ups group 9) with the
release behaviour turned on EXPLICITLY on the PR line, against an
independent truth; the trace evidence is in
openspec/changes/update-number-changing-release/fixes/group-de.md."""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

sys.path.insert(0, str(Path(__file__).parent))

# ---- F-4-5: the loss port next to a nonlinear C_oss on trbdf2 ----------------
# test_loss_port_seams' circuit: a 50 kHz buck, a conductance-form switch
# (g_on = 1e3 S) with C_oss = C0/(1 + v/V0)^0.5 across it, a branch-form
# freewheel diode, E_on = E_off = 1e-4 J (one table knot).
C0, V0, R_ON, G_OFF = 1e-9, 25.0, 1e-3, 1e-9


def _e_oss(v):
    """∫_0^v u·C(u) du for C(u) = C0/(1 + u/V0)^0.5, closed form: the
    energy C_oss holds at v, all of it dissipated in the channel when the
    switch turns on into it (tau = R_on·C_oss ≈ 0.6 ps)."""
    f = lambda w: (2.0 / 3.0) * w ** 1.5 - 2.0 * w ** 0.5   # noqa: E731
    return C0 * V0 ** 2 * (f(1.0 + v / V0) - f(1.0))


def _coss_buck(loss=True):
    from test_loss_port_seams import _stateful_with_loss
    return _stateful_with_loss(loss, True)


def _run_coss(t_end=4e-4, **kw):
    b, fn = _coss_buck()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end, switch_fn=fn, **kw)


def _conduction_truth(r):
    """The channel's energy from the run's own electrical trajectory (which
    every engine resolves; the junction does not feed back): R_on·∫i_L² over
    each ON interval + g_off·∫v² over each OFF interval + E_oss(v) at each
    turn-on, v the switch voltage just before it."""
    t = np.asarray(r.times)
    i_l = np.asarray(r.i("L"))
    v = np.asarray(r.v("vin")) - np.asarray(r.v("sw"))
    e = 0.0
    for k in range(20):                      # 50 kHz, D = 0.4, 0.4 ms
        a, c, z = k * 2e-5, k * 2e-5 + 8e-6, (k + 1) * 2e-5
        s = (t > a + 1e-9) & (t < c)
        tt = np.r_[a, t[s], c]
        e += R_ON * np.trapezoid(np.interp(tt, t, i_l) ** 2, tt)
        s = (t > c) & (t < z)
        tt = np.r_[c, t[s], z]
        e += G_OFF * np.trapezoid(np.interp(tt, t, v) ** 2, tt)
        if k > 0:
            e += _e_oss(v[np.searchsorted(t, a - 1e-12) - 1])
    return e


@pytest.mark.parametrize("kw", [
    dict(rtol=1e-6, atol=1e-9),              # the finding's call
    dict(),                                  # the defaults
    dict(rtol=1e-8, atol=1e-11),
    dict(integrator="esdirk43"),
])
def test_coss_turn_on_energy_is_e_oss_on_the_variable_step_engine(kw):
    """F-4-5: 7.40 J (T_j 6806 °C) where the truth is 4.04e-3 J. Cause: the
    TR-BDF2 error estimate had no row for the nonlinear capacitor's charge,
    so the step after a turn-on (1 ns) never resolved the 0.6 ps channel /
    C_oss discharge and the loss port's quadrature read its start power
    (48 V · 48 kA) over the whole step. Fixed by the q rows of
    update-trbdf2-error-control (ecb07507): the controller resolves the
    discharge and the port books E_oss."""
    r = _run_coss(engine="trbdf2", **kw)
    d = r._device_losses[0]
    # the turn-on AT t_end = 0.4 ms belongs to the run that starts there
    # (the half-open window; it read 20 before, see test_an_edge_at_t_end_*)
    assert d.n_on == 19 and d.n_off == 20
    assert d.E_on == pytest.approx(19 * 1e-4, rel=1e-12)
    assert d.E_off == pytest.approx(20 * 1e-4, rel=1e-12)
    truth = _conduction_truth(r)
    # E_oss is 29 % of it (the finding was +1.7e5). Within 0.14 % at these
    # four calls since the gate edge restarts by the SDIRK step (group-d3.md;
    # +2 .. +5 % with the committed trapezoidal probe).
    assert d.E_cond_electrical == pytest.approx(truth, rel=1e-2)
    # every joule booked reaches the junction (or is pending at t_end)
    assert r.heat_injected + r.heat_pending == pytest.approx(
        d.E_on + d.E_off + d.E_cond_electrical, rel=1e-9)
    assert float(np.asarray(r.v("tj")).max()) < 30.0


@pytest.mark.parametrize("kw", [dict(), dict(integrator="esdirk43")])
def test_coss_conduction_energy_to_1pc_at_defaults(kw):
    """F-4-5 remainder (group-d3.md): the landed gate edge committed a
    trapezoidal probe from the pre-edge slots (+4.4 %); it now restarts by the
    SDIRK step from the committed state: +0.06 % (trbdf2), +0.14 % (esdirk43)."""
    r = _run_coss(engine="trbdf2", **kw)
    assert r._device_losses[0].E_cond_electrical == pytest.approx(_conduction_truth(r), rel=1e-2)


def test_coss_loss_port_energy_does_not_depend_on_rtol():
    heats = [_run_coss(engine="trbdf2", rtol=rt, atol=rt * 1e-3).heat_injected
             for rt in (1e-3, 1e-5, 1e-7)]
    # the spread is the first step after each turn-on (0.7 uJ of 4 mJ;
    # it was 6.56 J .. 7.40 J)
    assert max(heats) - min(heats) < 1e-3 * max(heats)


def test_coss_turn_on_energy_on_one_edge_is_e_oss():
    """One turn-on at t = 20 us (the second), resolved: the channel's energy
    over [19.9, 21] us is E_oss(v_left) + R_on·∫i_L² to the first step's
    error."""
    kw = dict(engine="trbdf2", rtol=1e-6, atol=1e-9)
    a, b = _run_coss(1.99e-5, **kw), _run_coss(2.1e-5, **kw)
    t = np.asarray(b.times)
    v = np.asarray(b.v("vin")) - np.asarray(b.v("sw"))
    i_l = np.asarray(b.i("L"))
    j = np.searchsorted(t, 2e-5) - 1
    on = t > 2e-5 + 1e-9
    truth = _e_oss(v[j]) + R_ON * (np.trapezoid(i_l[on] ** 2, t[on])
                                   + i_l[j] ** 2 * (t[on][0] - 2e-5))
    de = (b._device_losses[0].E_cond_electrical
          - a._device_losses[0].E_cond_electrical)
    assert de == pytest.approx(truth, rel=3e-2)


_ENGINES = {"pwl": dict(engine="pwl", dt=1e-7, discontinuity_restart=True),
            "trbdf2": dict(engine="trbdf2")}


def _switch_row(b, r, t_from, t_to):
    d = r._device_losses[0]
    s = [e for e in p.device_loss_summary(b, r, t_from=t_from, t_to=t_to)
         if e.get("name") == "S"][0]
    return d.n_on, d.E_on, r.heat_injected + r.heat_pending, s["n_turn_on_events"]


@pytest.mark.parametrize("first, second", [
    ("trbdf2", "trbdf2"), ("pwl", "trbdf2"), ("pwl", "pwl")])
def test_an_edge_at_t_end_is_booked_once_by_the_run_that_starts_at_it(first, second):
    """A turn-on exactly at t_end = 0.4 ms (50 kHz): each run books the
    edges of its half-open window [t_start, t_end), its kernel counter, E_on
    and junction heat as its loss summary. Before, trbdf2's kernel booked
    the edge in the run that lands it (20 turn-ons, E_on 2.0e-3; its summary
    19) and the fixed engine (restart rule) in the next one. The edge is in
    the snapshot (the tracker's state), so the resumed run's cumulative
    counter books it once: 20 at 0.41 ms, as the uninterrupted run.
    (trbdf2 -> pwl on that edge is refused by name.)"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, fn = _coss_buck()
        r1 = p.simulate(b, 4e-4, switch_fn=fn, **_ENGINES[first])
        n1, e1, h1, s1 = _switch_row(b, r1, 0.0, 4e-4)
        r2 = p.simulate(b, 4.1e-4, t_start=4e-4, resume_from=r1.final_snapshot,
                        switch_fn=fn, **_ENGINES[second])
        n2, e2, h2, s2 = _switch_row(b, r2, 4e-4, 4.1e-4)
        b0, fn0 = _coss_buck()
        r0 = p.simulate(b0, 4.1e-4, switch_fn=fn0, **_ENGINES[second])
        n0, e0, h0, s0 = _switch_row(b0, r0, 0.0, 4.1e-4)
    assert (n1, s1) == (19, 19)                  # [0, 0.4 ms): 19 turn-ons
    assert e1 == pytest.approx(19e-4, rel=1e-12)
    assert (n2, s2) == (20, 1) and (n0, s0) == (20, 20)
    assert e2 == pytest.approx(e0, rel=1e-12)
    # heat: a lost or doubled edge moves it by E_on = 1e-4 J (2.4 % of it);
    # the trbdf2 seam (its step controller restarts) moved it 1.7e-5 rel
    assert h2 == pytest.approx(h0, rel=1e-3)
    if first == "trbdf2":   # its heat is its window's (the identity above)
        d = r1._device_losses[0]
        assert h1 == pytest.approx(d.E_on + d.E_off + d.E_cond_electrical,
                                   rel=1e-9)


@pytest.mark.xfail(strict=True, reason=(
    "release finding F-4-5 (fixed engine, restart rule OFF: the 2.x default, an "
    "opt-out since the release): at dt = 1e-7 the 0.6 ps channel / C_oss "
    "discharge collapses inside one step; the energy C_oss held (E_oss, 29 % of "
    "the channel's conduction energy here) is dissipated by the step's numerical "
    "damping and booked nowhere (2.92e-5 J against 4.17e-5 J). Without the rule "
    "there is no impulse probe to see it; with the rule (the default) it is the "
    "switch's E_impulse (test below; +0.65 % of the truth at the defaults). "
    "docs/known-limitations.md, 'Non-default configurations: open marks', row 'Restart rule off (F-4-5)'"))
def test_coss_turn_on_energy_on_the_fixed_engine():
    r = _run_coss(engine="pwl", dt=1e-7, discontinuity_restart=False)
    d = r._device_losses[0]
    assert d.E_cond_electrical + d.E_impulse == pytest.approx(_conduction_truth(r), rel=5e-2)


_RULE = dict(discontinuity_restart=True, enable_substep_state_correction=True,
             control_tick="state", device_path="interface")   # the release's pwl options


@pytest.mark.parametrize("dt", [1e-7, 5e-8])
def test_coss_turn_on_energy_is_the_switchs_impulse_under_the_restart_rule(dt):
    """F-4-5 under the release options: the restart's probe reports each
    unresolved C_oss collapse as a capacitor_loop record caused by S, and
    the loss port books its dW to S as E_impulse (not E_cond: the
    regular part starts after the collapse). Measured: each record within
    8e-4 of E_oss(v at the edge's left row); E_cond + E_impulse +0.58 %
    (1e-7) / +0.25 % (5e-8) of the truth, whose E_oss reads the row one
    step before the edge (off where the off-state rings); without E_impulse
    -28 %."""
    r = _run_coss(engine="pwl", dt=dt, **_RULE)
    d = r._device_losses[0]
    t = np.asarray(r.times)
    v = np.asarray(r.v("vin")) - np.asarray(r.v("sw"))
    recs = list(r.reinit_records)
    assert len(recs) == 19 and {x.cause for x in recs} == {"S"}
    e_oss = [_e_oss(v[np.searchsorted(t, x.t - 1e-12)]) for x in recs]
    for x, e in zip(recs, e_oss):
        assert x.dW == pytest.approx(e, rel=2e-3)
    assert d.E_impulse == pytest.approx(sum(x.dW for x in recs), rel=1e-12)
    assert d.E_cond_electrical + d.E_impulse == pytest.approx(_conduction_truth(r), rel=2e-2)
    # booked to the junction once: the heat is the four categories' sum
    assert r.heat_injected + r.heat_pending == pytest.approx(
        d.E_on + d.E_off + d.E_cond_electrical + d.E_impulse, rel=1e-9)


def _w_sat(i, l0=100e-6, i_sat=6.0, l_res=1e-6):
    """∫ i dλ of the atan law λ = L_res·i + (L0 − L_res)·I_sat·atan(i/I_sat)."""
    return 0.5 * l_res * i * i + 0.5 * (l0 - l_res) * i_sat ** 2 * np.log1p((i / i_sat) ** 2)


def _turn_on_balance(dt, t0=1.9e-5, t1=2.5e-5):
    """Source energy − stored-energy change − every booked loss (RL, D, S's
    conduction and impulse) over [t0, t1], all read by the library's per-step
    lines (the source through res.integral: the restart steps' quadrature
    starts)."""
    b, fn = _coss_buck()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 4e-5, switch_fn=fn, engine="pwl", dt=dt, **_RULE)
        s = {e["name"]: e for e in p.device_loss_summary(b, r, switch_fn=fn, t_from=t0, t_to=t1)}
    t = np.asarray(r.times)
    k0, k1 = (int(np.searchsorted(t, x - 1e-12)) for x in (t0, t1))
    e_src = -48.0 * r.integral("i(Vin)", t[k0], t[k1])
    i_l, v_c = np.asarray(r.i("L")), np.asarray(r.v("out"))
    v_s = np.asarray(r.v("vin")) - np.asarray(r.v("sw"))

    def stored(k):
        return _w_sat(i_l[k]) + 0.5 * 47e-6 * v_c[k] ** 2 + _e_oss(v_s[k])

    loss = sum(s[n]["E_total"] + s[n].get("E_impulse_total", 0.0) for n in ("RL", "D", "S"))
    return e_src - (stored(k1) - stored(k0)) - loss, s["S"].get("E_impulse_total", 0.0)


def test_coss_turn_on_energy_is_booked_once_in_the_run_balance():
    """The run's energy balance over one turn-on under the release options:
    a C_oss energy booked nowhere or twice moves it by about E_oss (7.76e-7 J)
    whatever the step (the rule-off run reads -1.09·E_oss at every dt).
    Measured residual +0.0424·E_oss at dt = 1e-7 and +0.0110·E_oss at 5e-8
    (0.164 at 2e-7, 0.0031 at 2.5e-8: the lines' second-order truncation,
    ratio 4 per halving), so the bounds are that series with a 1.5x margin
    and the ratio is held to 3..5; the window's source energy is 1.56e-3 J,
    round-off is 1e-12 of it. The source read from the state starts (the
    right limit, a line from the pre-edge current) read +0.261 / +0.065."""
    eo = _e_oss(48.0)
    (r1, imp1), (r2, imp2) = _turn_on_balance(1e-7), _turn_on_balance(5e-8)
    assert imp1 == pytest.approx(eo, rel=2e-3) and imp2 == pytest.approx(eo, rel=2e-3)
    assert abs(r1) < 0.065 * eo and abs(r2) < 0.017 * eo, (r1 / eo, r2 / eo)
    assert 3.0 < r1 / r2 < 5.0, (r1, r2)


def test_coss_turn_off_energy_closes_in_the_run_balance():
    """One turn-off (2.8e-5, i_L = 16.4 A): the load current charges C_oss to
    48 V in 2.164 ns (a fine trbdf2 run), losslessly: the source gives
    48·Q_oss = 2.19 E_oss, C_oss keeps 1.00 and ∫v_sw·i_L = 1.19 goes to the
    inductor. The edge's mode decision turned the diode on at once and the
    probe carried the ramp as a move: the inductor never got its ∫v_sw·dt
    (i_L 4.4e-3 A low per edge) and the source's charge sat on no line, so
    the window read -0.96 / -0.99 / -1.00 E_oss at dt = 1e-7 / 5e-8 /
    2.5e-8. The step is now cut where the diode clamps (2.164 ns, as the
    truth). Measured +0.0596 / +0.0236 / +0.0146: the ON interval's
    second-order truncation (+0.0423 at 1e-7, ratio 4) plus the edge's
    (0.2 us around it: +0.0175 / +0.0120 at 1e-7 / 2.5e-8, tending to
    +0.0117, the ramp piece's own: one 2.164 ns step whatever dt; 0.0023 at
    dt = 1e-9 once dt resolves it). Bounds: that series with a 1.5x margin;
    a booked-nowhere or twice E_oss moves it by about 1."""
    eo = _e_oss(48.0)
    r1, _ = _turn_on_balance(1e-7, 2.7e-5, 3.2e-5)   # the turn-off at 2.8e-5 only
    r2, _ = _turn_on_balance(2.5e-8, 2.7e-5, 3.2e-5)
    assert abs(r1) < 0.09 * eo and abs(r2) < 0.022 * eo, (r1 / eo, r2 / eo)


def test_coss_turn_off_ramp_reaches_the_inductor():
    """The turn-off's i_L step (row after the edge minus row at it) against a
    trbdf2 rtol 1e-9 run read at the same instants: the ramp's ∫v_sw·dt / L
    = +4.4e-3 A missing before at every dt; measured -4.1e-5 A off now at
    1e-7 and 2.5e-8 (the ramp piece's truncation). Bound 10x either way."""
    b, fn = _coss_buck()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr = p.simulate(b, 2.82e-5, switch_fn=fn, engine="trbdf2", rtol=1e-9, atol=1e-12)
        for dt in (1e-7, 2.5e-8):
            r = p.simulate(b, 2.82e-5, switch_fn=fn, engine="pwl", dt=dt, **_RULE)
            t, i_l = np.asarray(r.times), np.asarray(r.i("L"))
            k = int(np.searchsorted(t, 2.8e-5 - 1e-12))
            ref = np.interp(t[k:k + 2], np.asarray(tr.times), np.asarray(tr.i("L")))
            assert abs(np.diff(i_l[k:k + 2])[0] - np.diff(ref)[0]) < 4.4e-4, dt


def test_coss_whole_run_energy_closes_in_the_run_balance():
    """[0, 40 us]: the first step, two turn-offs, one turn-on. Measured
    +0.178 / +0.0623 E_oss at dt = 1e-7 / 5e-8 (+0.0333 at 2.5e-8, toward
    the two ramp pieces' 2 x 0.0117); it was -1.85 / -1.96 (a turn-off's
    -1 each). Bounds: 1.5x the measured; source energy 4.1e-3 J, round-off
    1e-12 of it."""
    eo = _e_oss(48.0)
    r1, _ = _turn_on_balance(1e-7, 0.0, 4e-5)
    r2, _ = _turn_on_balance(5e-8, 0.0, 4e-5)
    assert abs(r1) < 0.27 * eo and abs(r2) < 0.094 * eo, (r1 / eo, r2 / eo)


# ---- F-4-7: control_tick='state' and the run's last tick ---------------------
def _rc():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R", "in", "out", 10.0)
    b.add_capacitor("C", "out", "gnd", 10e-6)
    return b


DT = 1e-6


def _fires(engine, tick, period, offset, n_steps):
    b = _rc()
    ch = p.MixedDomainBlockChain(rate=p.Rate(period, offset=offset))
    ch.add("i", p.Integrator(), inputs=dict(x=1.0, dt="dt"), output="y")
    kw = {"dt": DT} if engine in ("pwl", "dsed") else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.simulate(b, n_steps * DT, engine=engine, control_tick=tick,
                   step_observer=ch.make_step_observer(b), **kw)
    return int(ch._cxx_chain.tick_counts()[1])


CASES = [(1.0, 0.0), (2.0, 0.0), (2.5, 0.0), (3.0, 1.0)]   # (period, offset) / dt


@pytest.mark.parametrize("engine", ["pwl", "trbdf2", "dsed"])
@pytest.mark.parametrize("period,offset", CASES)
def test_both_tick_modes_fire_the_same_instants(engine, period, offset):
    """F-4-7: under control_tick='state' the fixed engine dropped the tick at
    t_end - dt (n steps, period dt: n - 1 fires). The count identity: ticks
    at t0 + offset + k*T, every one before t_end fires — on the fixed engine
    every one whose state the run reaches (tau <= t_end - dt: a tick inside
    the last step reads a state the run does not have, and a resumed run
    takes it)."""
    for n in range(1, 12):
        t_end = n * DT
        if engine == "pwl":
            want = math.floor((t_end - DT - offset * DT) / (period * DT) + 1e-9) + 1
        else:
            want = math.ceil((t_end - offset * DT) / (period * DT) - 1e-9)
        want = max(want, 0)
        got = [_fires(engine, m, period * DT, offset * DT, n)
               for m in ("label", "state")]
        assert got == [want, want], (n, got, want)


@pytest.mark.parametrize("tick", ["label", "state"])
@pytest.mark.parametrize("period", [1.0, 2.5])
def test_a_split_run_fires_the_uninterrupted_runs_ticks(tick, period):
    """A tick inside the fixed engine's last step (2.5 dt at t_end = 3 dt) is
    the resumed run's first: a split at any step fires the same count."""
    def run(splits):
        b = _rc()
        ch = p.MixedDomainBlockChain(rate=p.Rate(period * DT))
        ch.add("i", p.Integrator(), inputs=dict(x=1.0, dt="dt"), output="y")
        obs, snap = ch.make_step_observer(b), None
        for n in splits:
            snap = p.simulate(b, n * DT, dt=DT, control_tick=tick,
                              step_observer=obs, resume_from=snap).final_snapshot
        return int(ch._cxx_chain.tick_counts()[1])
    full = run([11])
    assert full == math.ceil(11 / period - 1e-9)
    assert [run([n, 11]) for n in (3, 4, 5, 6)] == [full] * 4


def test_the_c_block_fires_on_every_tick_before_t_end_under_state_ticks(tmp_path):
    """F-4-7's call: a C block of period dt over ten steps fires ten times."""
    import test_control_graph_export_c as X
    from pulsim.c_export import export_c
    so = X._build(tmp_path, export_c(X._pi_pwm(p.Rate(DT)), X._rc(),
                                     outputs=["y"]), "pipwm10")
    b = X._rc()
    h = p.add_c_block(b, inputs=[("v", "out")], outputs=[("v", "sw", "gnd")],
                      dt=DT, lib=str(so))
    p.simulate(b, 10 * DT, dt=DT, control_tick="state")
    assert h.n_fires == 10


# ---- F-6-1: steady_state's default probe on the restart engine ---------------
def test_the_default_probe_finds_the_orbit_to_1e_8_on_the_restart_engine():
    """F-6-1: the columns carry the period map's round-off over the probe
    (1.9e-8 at the default probe on the restart engine). One chord step on
    the verify run's residual takes the answer to the map's floor. The
    restart engine of F-6-1 is the rule alone (named since the split follows
    it by default: the grid gate flips mid-step, test_steady_state)."""
    import test_steady_state as S
    b = S._buck()
    r = p.steady_state(b, period=S.T, dt=S.DT, switch_fn=S._grid_gate(b),
                       discontinuity_restart=True, enable_substep_state_correction=False)
    assert r.residual < 1e-10
    assert r.drift < 1e-10
    # the same orbit at a probe 1000x larger (the columns' error 1000x smaller)
    big = p.steady_state(S._buck(), period=S.T, dt=S.DT,
                         switch_fn=S._grid_gate(b), probe_scale=0.1,
                         discontinuity_restart=True, enable_substep_state_correction=False)
    np.testing.assert_allclose(r.history, big.history, rtol=0, atol=1e-10)


def test_the_default_probe_on_the_legacy_engine_reaches_the_floor():
    import test_steady_state as S
    b = S._buck()
    # release: "the legacy engine" is the restart-less step, named explicitly
    r = p.steady_state(b, period=S.T, dt=S.DT, switch_fn=S._grid_gate(b),
                       discontinuity_restart=False)
    assert r.residual < 1e-12 and r.drift < 1e-12   # was 7.6e-10 / 7.2e-10
    assert r.n_period_runs == 4 + 2 + 2 + 8        # + the chord's one run


# ---- F-3-4: trbdf2, branch-form switch AND diode, snubbed saturable flyback --
def _flyback_branch(form_s, form_d):
    from test_saturable_transformer import CORE
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_switch("Q1", "sw", "gnd", 1e3, 1e-9, form=form_s)
    b.add_resistor("Rsn", "sw", "sn1", 47.0)
    b.add_capacitor("Csn", "sn1", "gnd", 2.2e-9)
    b.add_saturable_transformer("T1", "vin", "sw", "sec_neg", "sec_anode",
                                L_leak_p=5e-6, **CORE)
    b.add_diode("D1", "sec_anode", "vout", 1e3, 1e-9, V_th=0.7, form=form_d)
    b.add_capacitor("Cout", "vout", "sec_neg", 100e-6)
    b.add_resistor("R_L", "vout", "sec_neg", 5.0)
    b.add_resistor("Rgnd", "sec_neg", "gnd", 1e-6)
    return b


def _flyback_dc(form_s, form_d, **kw):
    b = _flyback_branch(form_s, form_d)
    q, n, period = b.switch_index_of("Q1"), b.graph.num_switches, 1e-5

    def sf(t):
        m = p.SwitchStateMask(n)
        m.set(q, (t % period) / period < 0.4)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=1e-3, switch_fn=sf, **kw)
    t, v = np.asarray(r.times), np.asarray(r.v("vout"))
    m = t > 0.8e-3
    return float(np.trapezoid(v[m], t[m]) / (t[m][-1] - t[m][0]))


_PAIRS = [("conductance", "conductance"), ("branch", "branch"),
          ("conductance", "branch"), ("branch", "conductance")]


@pytest.mark.parametrize("forms,integrator", [
    *[(f, "esdirk43") for f in _PAIRS], *[(f, "trbdf2") for f in _PAIRS],
])
def test_branch_form_flyback_runs_on_trbdf2(forms, integrator):
    """F-3-4: SimulationAborted (Newton at h_min, t = 0.41 ms) with BOTH
    devices in the branch form (b9e46778); with the TR-BDF2 q rows merged
    (ecb07507) that pair runs and branch switch / conductance diode aborts
    instead (t = 0.47 ms). Fixed by the SDIRK restart with stateful kinds
    (test_release_findings_d2.py). Truth: the fixed engine at dt = 1e-8, 15.3095 V
    (test_saturable_transformer); esdirk43 15.31034 V on all four pairs."""
    kw = {"integrator": "esdirk43"} if integrator == "esdirk43" else {}
    dc = _flyback_dc(*forms, engine="trbdf2", rtol=1e-6, atol=1e-9, **kw)
    assert dc == pytest.approx(15.3095, rel=2e-4)
