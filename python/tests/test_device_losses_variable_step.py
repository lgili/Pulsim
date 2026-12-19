"""add-in-kernel-event-losses 3.1-3.3 and the impulsive category: loss ports
on the variable-step engine (trbdf2) and impulsive re-initialisation energy
booked into the junction of the element that carried it.

The cross-engine truth is closed form: an RL chopper (no output capacitor,
one state i_L; each mode is di/dt = a - b i) with PWL conductance devices
and E = k·v·i tables (bilinear interpolation reproduces v·i exactly), so
the event energy at the exact commutation points and ∫v·i of each device
are sums of exponentials. Loss data here is synthetic.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import pulsim as p

VIN, GON, GOFF, LL, RL = 24.0, 100.0, 1e-6, 100e-6, 2.0
FSW, DUTY, NPER = 20e3, 0.5, 20
T_END = NPER / FSW + 10e-6
KON, KOFF = 2e-7, 3e-7   # J / (V·A), synthetic


def _kvi(k):
    return p.LossTable(v_axis=[0.0, 50.0], i_axis=[0.0, 20.0], tj_axis=[25.0, 125.0],
                       energy=np.array([[[0.0, 0.0], [0.0, 0.0]],
                                        [[0.0, 0.0], [k * 1000, k * 1000]]]))


def _rl_chopper(losses=True, thermal=None):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", VIN)
    b.add_switch("S1", "in", "sw", GON, GOFF)
    b.add_diode("D1", "gnd", "sw", GON, GOFF)
    b.add_inductor("L", "sw", "out", LL)
    b.add_resistor("R", "out", "gnd", RL)
    if thermal is not None:
        r_th, c_th = thermal
        b.add_voltage_source("Vamb", "amb", "gnd", 25.0)
        b.add_resistor("Rth", "tj", "amb", r_th)
        b.add_capacitor("Cth", "tj", "amb", c_th)
    if losses:
        for n in ("S1", "D1"):
            kw = dict(junction="tj") if thermal is not None and n == "S1" else dict(Tj=25.0)
            b.set_device_losses(n, E_on=_kvi(KON), E_off=_kvi(KOFF), **kw)
    fn = p.make_pwm_switch_fn(FSW, DUTY, b.switch_index_of("S1"), b.graph.num_switches)
    return b, fn


def _mode(s_on):
    gs, gd = (GON, GOFF) if s_on else (GOFF, GON)
    c0, c1 = gs * VIN / (gs + gd), -1.0 / (gs + gd)   # v_sw = c0 + c1 i
    return gs, gd, c0, c1, c0 / LL, (RL - c1) / LL      # di/dt = a - b i


def _devices(s_on, i):
    gs, gd, c0, c1, _, _ = _mode(s_on)
    vsw = c0 + c1 * i
    return (VIN - vsw, gs * (VIN - vsw)), (-vsw, -gd * vsw)


def _truth():
    """Event energy and ∫v·i per device over [0, T_END], closed form."""
    i, t, s_on = 0.0, 0.0, True
    ev = {"S1": 0.0, "D1": 0.0}
    cond = {"S1": 0.0, "D1": 0.0}
    while True:
        T = min(DUTY / FSW if s_on else (1 - DUTY) / FSW, T_END - t)
        gs, gd, c0, c1, a, bb = _mode(s_on)
        A, B = a / bb, i - a / bb
        e1 = -math.expm1(-bb * T) / bb
        e2 = -math.expm1(-2 * bb * T) / (2 * bb)
        m1, m2 = A * T + B * e1, A * A * T + 2 * A * B * e1 + B * B * e2
        u0 = VIN - c0
        cond["S1"] += gs * (u0 * u0 * T - 2 * u0 * c1 * m1 + c1 * c1 * m2)
        cond["D1"] += gd * (c0 * c0 * T + 2 * c0 * c1 * m1 + c1 * c1 * m2)
        i = A + B * math.exp(-bb * T)
        t += T
        if t >= T_END - 1e-15:
            return ev, cond
        (vsl, isl), (vdl, idl) = _devices(s_on, i)
        (vsr, isr), (vdr, idr) = _devices(not s_on, i)
        if s_on:   # S1 off: v after, i before; D1 on: v before, i after
            ev["S1"] += KOFF * abs(vsr) * abs(isl)
            ev["D1"] += KON * abs(vdl) * abs(idr)
        else:
            ev["S1"] += KON * abs(vsl) * abs(isr)
            ev["D1"] += KOFF * abs(vdr) * abs(idl)
        s_on = not s_on


def _kernel(res, n):
    ev = res.loss_events(n)
    keep = ev["t"] > 1e-12            # the run's start is not a commutation
    return float(np.sum(ev["E"][keep])), res.device_energy(n)["E_cond_electrical"], int(keep.sum())


def _run(engine, **kw):
    b, fn = _rl_chopper()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, T_END, switch_fn=fn, engine=engine, **kw)


@pytest.mark.parametrize("engine,kw,tol_ev,tol_cond", [
    # pwl reads an edge's two sides one dt apart: first order in dt
    ("pwl", dict(dt=1e-7), 1.5e-3, 1.5e-3),
    ("trbdf2", dict(rtol=1e-6, atol=1e-9, dt=2.5e-7), 2e-5, 2.5e-5),
    # integrator='esdirk43': conduction on its stage weights b, the same
    # event sites (add-high-order-stiff-integrator)
    pytest.param("trbdf2", dict(rtol=1e-6, atol=1e-9, dt=2.5e-7, integrator="esdirk43"),
                 2e-5, 2.5e-5, id="esdirk43"),
    # the exact engine: the event limits and ∫v·i in closed form (measured
    # 2e-15; the bound stays above 1e-12 for other platforms' libm)
    ("dsed", {}, 1e-10, 1e-10),
])
def test_event_and_conduction_energy_converge_to_the_closed_form_truth(engine, kw, tol_ev, tol_cond):
    ev, cond = _truth()
    res = _run(engine, **kw)
    for n in ("S1", "D1"):
        e_ev, e_cond, k = _kernel(res, n)
        assert k == 2 * NPER, (n, k)
        assert e_ev == pytest.approx(ev[n], rel=tol_ev), n
        assert e_cond == pytest.approx(cond[n], rel=tol_cond), n


@pytest.mark.parametrize("kw,lo,hi", [
    # the restart-less step reads an edge's two sides one dt apart: first order
    # (1.89e-7 J -> 4.70e-8 J of 1.4639e-3 J for dt / 4: ratio 4.03)
    (dict(discontinuity_restart=False), 2.5, 6.0),
    # release: the restart rule reads the edge at its limits: second order
    # (2.96e-10 J -> 1.85e-11 J: ratio 15.98)
    ({}, 12.0, 20.0),
], ids=["restart-less", "default"])
def test_pwl_event_energy_order_in_dt(kw, lo, hi):
    ev, _ = _truth()
    err = [abs(_kernel(_run("pwl", dt=dt, **kw), "S1")[0] - ev["S1"]) for dt in (1e-7, 2.5e-8)]
    assert lo < err[0] / err[1] < hi


@pytest.mark.parametrize("integ", [None, "esdirk43"])
def test_trbdf2_ledger_and_junction_receive_the_recorded_heat(integ):
    """Closed loop on trbdf2: heat_injected + heat_pending = every event and
    conduction energy of S1 (the ledger), and the thermal network received
    it (C·ΔT + ∫(T - T_amb)/R dt) to the run's accuracy."""
    r_th, c_th = 5.0, 1e-4
    b, fn = _rl_chopper(thermal=(r_th, c_th))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, T_END, switch_fn=fn, engine="trbdf2", rtol=1e-6, atol=1e-9,
                         integrator=integ)
    e = res.device_energy("S1")
    recorded = e["E_on"] + e["E_off"] + e["E_cond_electrical"]
    assert res.heat_injected + res.heat_pending == pytest.approx(recorded, rel=1e-12)
    t = np.asarray(res.times)[1:]          # row 0 is the unsolved seed
    tj = np.asarray(res.v("tj"))[1:]
    network = c_th * (tj[-1] - tj[0]) + np.trapezoid(tj - 25.0, t) / r_th
    assert network == pytest.approx(res.heat_injected, rel=2e-3)
    assert res.heat_pending < 0.05 * recorded


def test_trbdf2_record_only_port_leaves_the_run_bit_identical():
    """A port with a fixed Tj and no heat node only observes: the trbdf2
    run is byte for byte the run without it (same binary, same path)."""
    b0, fn0 = _rl_chopper(losses=False)
    b1, fn1 = _rl_chopper(losses=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = p.simulate(b0, T_END, switch_fn=fn0, engine="trbdf2")
        r1 = p.simulate(b1, T_END, switch_fn=fn1, engine="trbdf2")
    assert np.asarray(r0.times).tobytes() == np.asarray(r1.times).tobytes()
    assert np.asarray(r0.states).tobytes() == np.asarray(r1.states).tobytes()
    assert r1.heat_injected == 0.0


def test_trbdf2_resume_continues_the_loss_record():
    """Item 4 on trbdf2: the resumed run's record continues the first run's
    (events, ledgers, heat in flight); trbdf2 resumes to its tolerance, so
    the totals agree with the uninterrupted run to that tolerance.
    rtol 1e-8 (was 1e-6, where this run aborted before DECISIONS 17)."""
    kw = dict(engine="trbdf2", rtol=1e-8, atol=1e-11)
    b, fn = _rl_chopper(thermal=(5.0, 1e-4))
    t1 = 10.3 / FSW
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = p.simulate(b, T_END, switch_fn=fn, **kw)
        first = p.simulate(b, t1, switch_fn=fn, **kw)
        snap = first.final_snapshot
        second = p.simulate(b, T_END, switch_fn=fn, t_start=snap.t, resume_from=snap, **kw)
    ef, es = full.device_energy("S1"), second.device_energy("S1")
    assert (es["n_on"], es["n_off"]) == (ef["n_on"], ef["n_off"])
    # measured 4e-6 (the resumed trajectory differs at rtol); 5e-5 for platforms
    assert es["E_on"] + es["E_off"] == pytest.approx(ef["E_on"] + ef["E_off"], rel=5e-5)
    assert es["E_cond_electrical"] == pytest.approx(ef["E_cond_electrical"], rel=5e-5)
    assert second.heat_injected + second.heat_pending == pytest.approx(
        full.heat_injected + full.heat_pending, rel=5e-5)
    # Tj: each commutation's energy reaches the junction as an impulse at its edge
    # (LossTracker::kick, update-3.0-follow-ups 13.23), so which step follows the edge no
    # longer matters. Before, it was a power over that step: a turn-on followed by a
    # 2.65e-7 s or a 7e-11 s step (decided at round-off) left Tj 5.07e-4 K apart. Measured
    # since: |dTj| <= 5.3e-6 K over 18 ulp draws of R and C, <= 1.1e-6 K resuming exactly
    # at an edge; rtol 1e-8 truncation alone (the full runs over those draws spread 4.4e-6 K).
    # Bound 1e-4 K: the band this test had before the bimodal delivery, ~20x the spread.
    assert abs(np.asarray(second.v("tj"))[-1] - np.asarray(full.v("tj"))[-1]) <= 1e-4


def test_trbdf2_commutation_heat_is_an_impulse_at_the_edge():
    """update-3.0-follow-ups 13.23: an edge's energy reaches the thermal network at the
    edge instant, as on the exact engine, whatever step follows it. rtol 1e-8: Tj 32.2078910
    K against the exact engine's 32.2078893 (32.2083838 when it was a power over the next
    step); the booked energy equals heat_injected + heat_pending to round-off."""
    b, fn = _rl_chopper(thermal=(5.0, 1e-4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr = p.simulate(b, T_END, switch_fn=fn, engine="trbdf2", rtol=1e-8, atol=1e-11)
        ex = p.simulate(b, T_END, switch_fn=fn, engine="dsed")
    tj_tr, tj_ex = np.asarray(tr.v("tj"))[-1], np.asarray(ex.v("tj"))[-1]
    # measured 1.7e-6 K; the power-over-a-step delivery read 4.9e-4 K
    assert abs(tj_tr - tj_ex) <= 5e-5, (tj_tr, tj_ex)
    e = tr.device_energy("S1")
    booked = e["E_on"] + e["E_off"] + e["E_cond_electrical"] + e["E_impulse"]
    assert tr.heat_injected + tr.heat_pending == pytest.approx(booked, rel=1e-12, abs=0)


def _chopper_heat(LL=LL, d1_junction=False, ladder=False):
    """The RL chopper with S1 (and D1, if asked) heating one junction node: a Foster
    stage (5 Ohm || 100 uF), or a Cauer ladder (20 uF, 2 Ohm, 1 mF, 3 Ohm), whose second
    stage keeps the power-over-a-step delivery."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", VIN)
    b.add_switch("S1", "in", "sw", GON, GOFF)
    b.add_diode("D1", "gnd", "sw", GON, GOFF)
    b.add_inductor("L", "sw", "out", LL)
    b.add_resistor("R", "out", "gnd", RL)
    b.add_voltage_source("Vamb", "amb", "gnd", 25.0)
    if ladder:
        b.add_capacitor("C1", "tj", "amb", 2e-5)
        b.add_resistor("R1", "tj", "m", 2.0)
        b.add_capacitor("C2", "m", "amb", 1e-3)
        b.add_resistor("R2", "m", "amb", 3.0)
    else:
        b.add_resistor("Rth", "tj", "amb", 5.0)
        b.add_capacitor("Cth", "tj", "amb", 1e-4)
    b.set_device_losses("S1", E_on=_kvi(KON), E_off=_kvi(KOFF), junction="tj")
    b.set_device_losses("D1", E_on=_kvi(KON), E_off=_kvi(KOFF),
                        **(dict(junction="tj") if d1_junction else dict(Tj=25.0)))
    return b, p.make_pwm_switch_fn(FSW, DUTY, b.switch_index_of("S1"), b.graph.num_switches)


def _tr_and_exact(kw, **circuit):
    out = []
    for engine, k in (("trbdf2", kw), ("dsed", {})):
        b, fn = _chopper_heat(**circuit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.append(p.simulate(b, T_END, switch_fn=fn, engine=engine, **k))
    return out


def test_an_edge_s_heat_is_a_jump_in_the_stored_junction_temperature():
    """Review 2026-12-11p L4: the heat balance holds whatever the delivery, so it tests
    nothing about the impulse. This does: at each S1 edge the stored T_j steps from the row
    at the edge to the edge's sample by E/C_th (measured 1 - 5e-8 .. 1 + 6e-9 on all 40
    edges; 0 when the energy was a power over the next step)."""
    b, fn = _rl_chopper(thermal=(5.0, 1e-4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, T_END, switch_fn=fn, engine="trbdf2")
    t, tj = np.asarray(r.times), np.asarray(r.v("tj"))
    ev = r.loss_events("S1")
    keep = ev["t"] > 1e-12
    assert keep.sum() == 2 * NPER
    for te, e in zip(ev["t"][keep], ev["E"][keep]):
        k = int(np.searchsorted(t, te))
        assert t[k] == te
        assert (tj[k + 1] - tj[k]) * 1e-4 == pytest.approx(e, rel=1e-6), te


@pytest.mark.parametrize("kw", [{}, dict(rtol=1e-8, atol=1e-11)], ids=["defaults", "rtol1e-8"])
def test_a_kicked_junction_costs_the_interpolation_test_no_rejects(kw):
    """Review 2026-12-11p M1: the junction network's source current carries the heat
    booked over the step before as a power over this one (E/h) and each edge's impulse
    jumps its node, so the stage-point interpolation test rejected steps around every
    edge: 320 rejects at the defaults, 732 at rtol 1e-8 (3.1.0 + the test: 192 / 672).
    A kicked thermal network is left to the LTE: 0 / 0, and 0 rejects on round-off draws
    0..60 (before wave 12, 8 on 33 draws at rtol 1e-8: the start probe wrote one ulp of Cth's
    25 V nodes as a 2C*ulp/h = 0.70 mA slot, now kept at its init value). The stored peak is the exact
    engine's (measured within 3.1e-6 K; 3.4e-5 K before) and T_j at the end within
    2.6e-5 K at the defaults, 2.6e-7 K at rtol 1e-8."""
    tr, ex = _tr_and_exact(kw)
    st = tr._trbdf2_stats
    assert st["n_interp_rejects"] == 0 and st["n_reject"] == 0
    tj, tx = np.asarray(tr.v("tj")), np.asarray(ex.v("tj"))
    assert abs(tj.max() - tx.max()) <= 2e-5
    assert abs(tj[-1] - tx[-1]) <= (1e-4 if not kw else 5e-6)


@pytest.mark.parametrize("k", [0, 1, -1, 3])
def test_start_probe_keeps_a_noise_capacitor_slot(k, monkeypatch):
    """13.31: Cth x (1 + k 2.2e-16). At k = 1 the 1.01e-15 s start probe moved Cth by one ulp
    of its 25 V nodes (-3.55e-15 V), wrote it as the slot 2C dv/h = -0.70 mA, and the first
    step was retaken 8 times (1.0e-8 -> 1.39e-11 s). The slot keeps its init value."""
    o = p.CircuitBuilder.add_capacitor

    def cap(self, *a, **kw):
        a = list(a)
        if a[0] == "Cth":
            a[3] = a[3] * (1.0 + k * 2.2e-16)
        return o(self, *a, **kw)
    monkeypatch.setattr(p.CircuitBuilder, "add_capacitor", cap)
    b, fn = _chopper_heat()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, T_END, switch_fn=fn, engine="trbdf2", rtol=1e-8, atol=1e-11)
    t = np.asarray(r.times)
    assert r._trbdf2_stats["n_reject"] == 0
    assert t[2] - t[1] > 1e-9


def test_a_junction_with_a_power_delivered_stage_keeps_the_interpolation_test():
    """A Cauer ladder's second stage is not kicked (old delivery): the test keeps sizing
    the step after each edge (137 interpolation rejects, as before). With the test off
    there its T_j drifted 0.034 K off the exact engine; 0.0147 K with it."""
    tr, ex = _tr_and_exact({}, ladder=True)
    assert tr._trbdf2_stats["n_interp_rejects"] > 50
    assert abs(np.asarray(tr.v("tj"))[-1] - np.asarray(ex.v("tj"))[-1]) <= 0.02


@pytest.mark.parametrize("kw", [{}, dict(rtol=1e-8, atol=1e-11)], ids=["defaults", "rtol1e-8"])
def test_two_commutations_in_one_step_reach_one_junction(kw):
    """S1's turn-off and D1's turn-on at the same edge both heat `tj`: both energies are
    kicked once (the balance to round-off) and T_j follows the exact engine (measured 6.3e-6
    K at the defaults, 1.7e-6 K at rtol 1e-8; before: 4.5e-5 / 6.7e-7)."""
    tr, ex = _tr_and_exact(kw, d1_junction=True)
    booked = sum(tr.device_energy(n)["E_on"] + tr.device_energy(n)["E_off"]
                 + tr.device_energy(n)["E_cond_electrical"] + tr.device_energy(n)["E_impulse"]
                 for n in ("S1", "D1"))
    assert tr.heat_injected + tr.heat_pending == pytest.approx(booked, rel=1e-12, abs=0)
    assert abs(np.asarray(tr.v("tj"))[-1] - np.asarray(ex.v("tj"))[-1]) <= 5e-5


def test_commutations_located_by_rejected_steps_are_kicked_once():
    """DCM (L = 10 uH): D1 turns off at its zero current inside a step; the step is
    rejected and retaken to land there (5 or 11 rejects at rtol 1e-8, the 6 more on the draws
    whose start probe leaves round-off in Cth's slot, see above; 5394 when the interpolation
    test read the junction). Energies booked on a rejected attempt are not kicked twice:
    the balance holds to round-off and T_j follows the exact engine (6.3e-6 K)."""
    tr, ex = _tr_and_exact(dict(rtol=1e-8, atol=1e-11), LL=10e-6, d1_junction=True)
    assert tr.device_energy("D1")["n_off"] == NPER
    assert tr._trbdf2_stats["n_reject"] > 0
    booked = sum(tr.device_energy(n)["E_on"] + tr.device_energy(n)["E_off"]
                 + tr.device_energy(n)["E_cond_electrical"] + tr.device_energy(n)["E_impulse"]
                 for n in ("S1", "D1"))
    assert tr.heat_injected + tr.heat_pending == pytest.approx(booked, rel=1e-12, abs=0)
    assert abs(np.asarray(tr.v("tj"))[-1] - np.asarray(ex.v("tj"))[-1]) <= 5e-5


def test_loss_ports_are_in_the_circuit_hash():
    """Item 5: two circuits that differ only in a loss model never hash
    equal; a circuit without one keeps its hashes (hashed when present)."""
    def h(**kw):
        b, _ = _rl_chopper(losses=False)
        if kw:
            b.set_device_losses("S1", **kw)
        c = b.build()
        return c.structure_hash(), c.value_hash()

    base = h()
    assert base == h()
    a = h(Tj=25.0, E_on=_kvi(KON))
    assert a != base
    assert h(Tj=25.0, E_on=_kvi(2 * KON))[1] != a[1]       # a table value
    assert h(Tj=125.0, E_on=_kvi(KON))[1] != a[1]          # the temperature
    assert h(Tj=25.0, E_off=_kvi(KON))[0] != a[0]          # which table


# ---- an unflipped device's right limit at a diode landing (gate-edge line) --
# 325 V / 50 Hz half-wave rectifier, RC load; Q3 is never gated (g_off 1e-2 S)
# across the diode, so every diode landing is an event Q3 does not flip. Truth:
# engine='pwl' + loss port at dt 1e-6 / 5e-7 / 2.5e-7 reads 96.470079186 /
# 96.470079394 / 96.470079366 J. Writing Q3's right-limit reading at once
# made the landing step (booked after the event) end on it: -1.57e-4 J on
# trbdf2, -4.6e-5 J on esdirk43; pending until the next step: -1.75e-5 /
# -2.0e-6 J (= the 14f numbers).
@pytest.mark.parametrize(("kw", "tol"), [
    (dict(engine="trbdf2"), 5e-5),
    (dict(engine="trbdf2", integrator="esdirk43"), 1e-5),
], ids=["trbdf2", "esdirk43"])
def test_unflipped_device_conduction_across_diode_landings(kw, tol):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 325.0, 50.0)
    b.add_resistor("Rs", "a", "a2", 0.5)
    b.add_diode("D1", "a2", "k", 1e3, 1e-9)
    b.add_capacitor("C", "k", "gnd", 470e-6)
    b.add_resistor("RL", "k", "gnd", 100.0)
    b.add_switch("Q3", "a2", "k", 1e3, 1e-2)
    b.set_device_losses("Q3", Tj=25.0)
    fn = p.make_combined_switch_fn(b.graph.num_switches, [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=0.1, switch_fn=fn, **kw)
    assert len(r.commutation_events) == 9
    assert abs(r.device_energy("Q3")["E_cond_electrical"] - 96.4700794) < tol


def _two_phase_loss_ports():
    """Two interleaved switches, each with its own C_oss and junction, on one
    ambient source (synthetic 1e-4 J edges)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    for k in ("1", "2"):
        b.add_switch("S" + k, "vin", "sw" + k, 1e3, 1e-9)
        b.add_nonlinear_capacitor("Coss" + k, "vin", "sw" + k, 1e-9, 25.0, 0.5)
        b.add_diode("D" + k, "gnd", "sw" + k, form="branch", R_on=1e-3, g_off=1e-9)
        b.add_saturable_inductor("L" + k, "sw" + k, "out", 100e-6, 6.0, 1e-6)
    b.add_capacitor("C", "out", "gnd", 47e-6)
    b.add_resistor("RL", "out", "gnd", 2.5)
    b.add_voltage_source("Vamb", "amb", "gnd", 25.0)
    t = p.LossTable(v_axis=[48.0], i_axis=[1.0], tj_axis=[25.0], energy=np.full((1, 1, 1), 1e-4))
    for k in ("1", "2"):
        b.add_resistor("Rth" + k, "tj" + k, "amb", 2.0)
        b.add_capacitor("Cth" + k, "tj" + k, "amb", 1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b.set_device_losses("S" + k, junction="tj" + k, E_on=t, E_off=t)
    n = b.graph.num_switches
    fn = p.make_combined_switch_fn(n, [p.make_pwm_switch_fn(50e3, 0.4, b.switch_index_of("S1"), n),
                                       p.make_pwm_switch_fn(50e3, 0.4, b.switch_index_of("S2"), n,
                                                            phase=1e-5)])
    return b, fn


def test_trbdf2_two_loss_ports_run_through_the_thermal_rounding():
    # At a C_oss turn-on's femtosecond steps 2 C_th/h = 5e11 S puts 1.4e13
    # terms in the ambient row: its source current is resolvable only to
    # ~1e-2 A, Newton sat at 6.1e-5 A and was declined (dx cap 1e-6·48 V)
    # down to h_min at t = 50 us. Measured: 7.94834e-3 J here, 7.94832e-3 at
    # rtol 1e-8 (2.6e-6 relative over a 100x tolerance change).
    runs = []
    for kw in ({}, {"rtol": 1e-6, "atol": 1e-9}):
        b, fn = _two_phase_loss_ports()
        r = p.simulate(b, 4e-4, switch_fn=fn, engine="trbdf2", **kw)
        runs.append(r)
        X = np.asarray(r.states)
        for k in "12":
            d = r.device_energy("S" + k)
            # S1's turn-on AT t_end = 0.4 ms belongs to the next run (the
            # half-open window): 19 x 1e-4 (2e-3 before); S2's are at 10 + 20j us
            e_on = 1.9e-3 if k == "1" else 2e-3
            assert d["E_on"] == pytest.approx(e_on) and d["E_off"] == pytest.approx(2e-3)
            # a passive RC junction cannot rise above its booked energy / C_th
            rise = X[:, b.node_id_of("tj" + k)].max() - 25.0
            assert 0.0 < rise <= (d["E_on"] + d["E_off"] + d["E_cond_electrical"]) / 1e-3
    assert runs[0].heat_injected == pytest.approx(runs[1].heat_injected, rel=1e-5)
