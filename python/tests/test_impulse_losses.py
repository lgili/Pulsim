"""add-branch-form-ideal-switch task 6.4 (last clause): the impulsive
re-initialisation energy is a loss category of its own, booked to the switch
that entered the dependent mode, on every engine that records it (pwl,
trbdf2; dsed refuses the branch form today, its records would be read the
same way through `impulse_losses`).

Energy balance: source energy = resistor + switch conduction + impulsive
energy + change of stored energy. The step that carries the pulse is a
discrete artefact (the current jumps inside it; a linear interpolation of
its samples has no circuit meaning), so the balance is taken around it: the
record's dW is the stored energy that step removes. What is left is the
quadrature error of the samples, O(h^2).
"""
import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim.losses import device_loss_summary, impulse_losses

C1, C2, V1, V2 = 1e-6, 3e-6, 10.0, 2.0


def _caploop(engine, h=1e-7, steps=50):
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", C1, V1)
    b.add_capacitor("C2", "y", "gnd", C2, V2)
    b.add_ideal_switch("S", "x", "y", 0.0, 1e-9)
    m = p.SwitchStateMask(1)
    m.set(0, True)
    kw = dict(dt=h, discontinuity_restart=True) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=steps * h + 1e-3 * h, engine=engine,
                       switch_fn=lambda t: m, auto_regularize=False, **kw)
    return b, r


def _cutset(engine, N=20, **extra):
    tau = 1e-3
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 10.0)
    b.add_ideal_switch("S", "vin", "a", 0.0, 0.0)
    b.add_resistor("R", "a", "b", 1.0)
    b.add_inductor("L", "b", "gnd", 1e-3)
    k = b.switch_index_of("S")

    def fn(t):
        m = p.SwitchStateMask(1)
        m.set(k, t < 5e-3 - 1e-9)
        return m
    kw = dict(dt=tau / N, discontinuity_restart=True, **extra) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=8e-3, engine=engine, switch_fn=fn, **kw)
    return b, r


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_capacitor_loop_energy_is_booked_to_the_switch_and_closes_the_balance(engine):
    b, r = _caploop(engine)
    (rec,) = r.reinit_records
    s = {e["name"]: e for e in device_loss_summary(b, r)}
    assert s["S"]["E_impulse_total"] == pytest.approx(24e-6, rel=1e-9)
    assert s["S"]["n_impulses"] == 1
    assert s["S"]["P_impulse_avg"] == pytest.approx(
        24e-6 / (s["S"]["t_window_end"] - s["S"]["t_window_start"]), rel=1e-9)
    v1, v2 = r.v("x")[-1], r.v("y")[-1]
    dW = 0.5 * C1 * V1**2 + 0.5 * C2 * V2**2 - 0.5 * C1 * v1**2 - 0.5 * C2 * v2**2
    assert s["S"]["E_impulse_total"] + s["S"]["E_total"] == pytest.approx(dW, rel=1e-10)
    imp = impulse_losses(b, r)
    assert list(imp) == ["S"] and imp["S"]["records"][0] is not None


def _caploop_closing(h, k_close=10, steps=40, **kw):
    # the switch closes at a gate edge mid-run, after leaking g_off while open
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", C1, V1)
    b.add_capacitor("C2", "y", "gnd", C2, V2)
    b.add_ideal_switch("S", "x", "y", 0.0, 1e-9)
    t_c = (k_close + 0.5) * h

    def fn(t):
        m = p.SwitchStateMask(1)
        m.set(0, t >= t_c)
        return m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=steps * h + 1e-3 * h, engine="pwl", dt=h, switch_fn=fn,
                       discontinuity_restart=True, auto_regularize=False, **kw)
    return b, r


@pytest.mark.parametrize("h", [1e-8, 1e-7, 3e-7, 1e-6, 1e-5])
def test_capacitor_loop_jump_and_conduction_partition_the_pulse_step_at_any_dt(h):
    # DECISIONS #42: the pulse step starts from its post-jump end sample, so the
    # impulsive energy and the conduction integral (the g_off leak before the
    # edge) add up to the stored-energy drop over the whole run, pulse step
    # included, at any step
    b, r = _caploop_closing(h)
    (rec,) = r.reinit_records
    s = {e["name"]: e for e in device_loss_summary(b, r)}
    t = np.asarray(r.times)
    v1, v2 = r.v("x"), r.v("y")
    W = 0.5 * C1 * np.asarray(v1) ** 2 + 0.5 * C2 * np.asarray(v2) ** 2
    # the stored-energy change over the loss window itself: it starts at the first
    # solved sample (t_window_start = h), so the leak over (0, h] is in neither side
    k0 = int(np.searchsorted(t, s["S"]["t_window_start"]))
    dW = W[k0] - W[-1]
    assert s["S"]["E_impulse_total"] == pytest.approx(rec.dW, rel=1e-15)
    # rel 1e-13 of dW ~ 2.4e-18 J, no abs floor: the head closes to <= 4e-19 J; the
    # b9e46778 ledger (half the pulse step's pre-jump power on top of the impulse)
    # was 3.2e-16 J off at h = 1e-8 and 3.2e-13 J at 1e-5
    assert s["S"]["E_impulse_total"] + s["S"]["E_total"] == pytest.approx(dW, rel=1e-13, abs=0)
    # the regular part: the g_off leak from the window start h to the gate edge,
    # which the engine locates at t_c = 10.5 h (rec.t), not at the step end 11 h.
    # Closed form for the open switch (tau = C1 C2 / (C1 + C2) / g_off = 750 s):
    # E = g (V1 - V2)^2 tau/2 (e^{-2h/tau} - e^{-2 t_c/tau}); measured within 3.1e-15
    # of it at h = 1e-8 .. 1e-5 (trapezoid error (h/tau)^2/12 < 1e-15); the band
    # is the cross-platform floor. Control: the ten-step leak (h, 11h] the test
    # used to expect is 5.26 % above it
    g, tau = 1e-9, C1 * C2 / (C1 + C2) / 1e-9
    E = -g * 64 * tau / 2 * np.exp(-2 * h / tau) * np.expm1(-2 * (rec.t - h) / tau)
    assert rec.t == pytest.approx(10.5 * h, rel=1e-12, abs=0)
    assert s["S"]["E_total"] == pytest.approx(E, rel=1e-6, abs=0)
    assert s["S"]["E_total"] != pytest.approx(10 * g * 64 * h, rel=1e-6, abs=0)


@pytest.mark.parametrize("split", [False, True])
def test_the_pulse_step_conducts_its_end_power_only(split):
    # the cut-set: R's conduction over the whole run equals the sum of the
    # windows around the pulse step plus that step's own conduction.
    # Rule alone (split off, the edge on the grid): the step's end power times h
    # (the current is zero after the jump: nothing), not a line from the
    # pre-jump 9.93 A (R*i^2*h/2 = 2.5e-3 J at tau/20 counted on top of dW).
    # With the split (the release default) the edge (5 ms - 1 ns = 99.99998 h)
    # is located inside the step: the step conducts the pre-edge piece (a, t_e)
    # as the trapezoid of its ends i(a), i(t_e-) = |lambda|/L, then nothing
    # (4.931e-3 J; measured 2.0e-8 of it apart: t_e is the located instant, read
    # back from the record)
    b, r = _cutset("pwl", enable_substep_state_correction=split)
    t, i = np.asarray(r.times), np.asarray(r.i("R"))
    (rec,) = r.reinit_records
    k = rec.sample if rec.sample > 0 else int(np.searchsorted(t, rec.t, side="right"))
    a, c = t[k - 1], t[k]

    def E(lo=None, hi=None):
        return {e["name"]: e for e in device_loss_summary(b, r, t_from=lo, t_to=hi)}["R"]["E_total"]
    if not split:
        step = 1.0 * i[k] ** 2 * (c - a)
        assert E() == pytest.approx(E(t[0], a) + E(c, t[-1]) + step, rel=1e-12)
    else:
        assert a < rec.t < c and i[k] == 0.0
        i_e = abs(rec.lambda_) / 1e-3
        step = 1.0 * 0.5 * (i[k - 1] ** 2 + i_e ** 2) * (rec.t - a)
        assert E() - E(t[0], a) - E(c, t[-1]) == pytest.approx(step, rel=1e-7)


def _balance(b, r):
    t, i = np.asarray(r.times), np.asarray(r.i("S"))
    (rec,) = r.reinit_records
    k = rec.sample if rec.sample > 0 else int(np.searchsorted(t, rec.t, side="right"))
    a, c = t[k - 1], t[k]                    # the step that carries the pulse

    def part(lo, hi):
        s = {e["name"]: e for e in device_loss_summary(b, r, t_from=lo, t_to=hi)}
        m = (t >= lo) & (t <= hi)
        return float(np.trapezoid(10.0 * i[m], t[m])), s["R"]["E_total"] + s["S"]["E_total"]

    src1, diss1 = part(t[0], a)
    src2, diss2 = part(c, t[-1])
    E_imp = impulse_losses(b, r)["S"]["E_impulse_total"]
    # the energy the cut removes: 1/2 L i_L(t_e-)^2 at the edge. With the split (the
    # release default) t_e is the located 99.99998 h and i_L(t_e-) = |lambda|/L, the
    # run's own (closed form 10(1 - e^-t/tau) to its trapezoid error, ~7e-6 at tau/20);
    # since F-Z-1 (e09405a1) the record is taken there, not from i_L(t_{k-1}) (9.92924 A
    # at N = 20: 3.4e-5 J short). Rule alone the edge is on the grid: t_e = t_{k-1}.
    i_e = abs(rec.lambda_) / 1e-3
    if a < rec.t:
        assert i_e == pytest.approx(10 * (1 - np.exp(-rec.t / 1e-3)), rel=2e-5)
    else:
        assert i_e == pytest.approx(r.i("L")[k - 1], rel=1e-12)
    assert E_imp == pytest.approx(0.5 * 1e-3 * i_e ** 2, rel=1e-9)
    if a < rec.t:
        # the located edge's pre-edge piece (a, t_e) conducts: its source energy (the
        # trapezoid of its ends, i_S(t_e-) = i_e) and its dissipation belong to the balance
        src1 += 10.0 * 0.5 * (i[k - 1] + i_e) * (rec.t - a)
        diss1 += part(a, c)[1]
    # i_L = 0 at the start and at the end: no stored-energy change overall
    return (src1 + src2 - diss1 - diss2 - E_imp) / (src1 + src2)


def test_cutset_balance_on_pwl_closes_to_second_order():
    e20, e40 = (_balance(*_cutset("pwl", N)) for N in (20, 40))
    # measured -2.57e-5 / -6.48e-6
    assert abs(e20) <= 1.3e-4   # measured -2.57e-5
    assert abs(e20 / e40) >= 3.5


def test_cutset_balance_on_trbdf2():
    assert abs(_balance(*_cutset("trbdf2"))) <= 5e-6    # measured -3.2e-7


def test_the_impulse_counts_in_the_window_its_step_starts_in():
    b, r = _cutset("pwl")
    t_rec = r.reinit_records[0].t
    before = {e["name"]: e for e in device_loss_summary(b, r, t_to=t_rec)}
    after = {e["name"]: e for e in device_loss_summary(b, r, t_from=t_rec)}
    assert before["S"]["n_impulses"] == 0 and before["S"]["E_impulse_total"] == 0.0
    assert after["S"]["n_impulses"] == 1


def test_no_records_the_ideal_element_reports_zero_impulse_explicitly():
    # a run without re-initialisation: the branch-form element still carries the
    # category (0 J, not a missing key); every other entry is as it was
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "a", "gnd", 1.0)
    b.add_ideal_switch("S", "a", "k", 0.0, 0.0)
    b.add_resistor("R", "k", "gnd", 1.0)
    m = p.SwitchStateMask(1)
    m.set(0, True)
    r = p.simulate(b, t_end=1e-5, dt=1e-6, engine="pwl", switch_fn=lambda t: m)
    assert len(r.reinit_records) == 0
    by = {e["name"]: e for e in device_loss_summary(b, r)}
    assert by["S"]["E_impulse_total"] == 0.0 and by["S"]["n_impulses"] == 0
    assert by["S"]["P_impulse_avg"] == 0.0
    assert by["S"]["P_avg"] == pytest.approx(0.0, abs=1e-12)   # ideal: no conduction loss
    assert "E_impulse_total" not in by["R"]


def test_thermal_summary_reports_ideal_elements_with_their_impulse():
    # the capacitor loop: 6 uJ booked to the ideal switch S, no conduction loss;
    # the thermal summary keeps S (it used to drop it: g_on = inf) and heats it
    # with the impulsive energy as a constant offset, as P_sw_avg
    from pulsim.thermal import FosterStage, device_thermal_summary
    b, r = _caploop("pwl")
    loss = {e["name"]: e for e in device_loss_summary(b, r)}["S"]
    th = device_thermal_summary(
        b, r, thermal_specs={"S": {"stages": [FosterStage(R_th_K_per_W=1.0, tau_s=1e-6)]}})
    assert [e["name"] for e in th] == ["S"]
    e = th[0]
    assert e["form"] == "branch"
    assert e["P_cond_avg"] == pytest.approx(loss["P_avg"], rel=1e-9, abs=1e-15)   # thermal E_cond vs loss summary: two summation paths
    assert e["P_impulse_avg"] == loss["P_impulse_avg"] > 0
    assert e["P_total_avg"] == pytest.approx(e["P_cond_avg"] + e["P_impulse_avg"], rel=1e-12)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
def test_a_loss_port_on_an_ideal_switch_carries_its_impulse_into_the_junction(engine):
    """Item 3 of the in-kernel event losses: the capacitor loop's impulsive
    energy ½·C1C2/(C1+C2)·ΔV² is a loss of the switch that closed it. With a
    loss port on S it is booked as E_impulse, joins the heat ledger and
    reaches the junction (C_th·ΔT + leak), and the summary says so."""
    b = p.CircuitBuilder()
    b.add_capacitor("C1", "x", "gnd", C1, V1)
    b.add_capacitor("C2", "y", "gnd", C2, V2)
    b.add_ideal_switch("S", "x", "y", 0.0, 1e-9)
    b.add_voltage_source("Vamb", "amb", "gnd", 25.0)
    b.add_resistor("Rth", "tj", "amb", 1e9)        # adiabatic
    c_th = 1e-6
    b.add_capacitor("Cth", "tj", "amb", c_th)
    t = p.LossTable(v_axis=[10.0], i_axis=[1.0], tj_axis=[25.0], energy=np.full((1, 1, 1), 1e-9))
    m = p.SwitchStateMask(b.graph.num_switches)
    m.set(b.switch_index_of("S"), True)
    kw = dict(dt=1e-7, discontinuity_restart=True) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b.set_device_losses("S", junction="tj", E_on=t, E_off=t)
        r = p.simulate(b, t_end=50e-7 + 1e-10, engine=engine, switch_fn=lambda _: m,
                       auto_regularize=False, **kw)
    dW = 0.5 * C1 * C2 / (C1 + C2) * (V1 - V2) ** 2
    assert sum(x.dW for x in r.reinit_records) == pytest.approx(dW, rel=1e-9)
    e = r.device_energy("S")
    assert e["E_impulse"] == pytest.approx(dW, rel=1e-9)
    heat = e["E_on"] + e["E_off"] + e["E_cond_electrical"] + e["E_impulse"]
    assert r.heat_injected + r.heat_pending == pytest.approx(heat, rel=1e-12)
    assert r.heat_injected == pytest.approx(dW, rel=1e-6)   # + 1e-9 J of table
    tj = np.asarray(r.v("tj"))
    # from Cth's initial 0 V (tj = 25 V): the jump is at t = 0, so trbdf2's row 1 (5e-11 s)
    # already holds its heat since the loop entry is recorded at the start (row 1 read 25 V)
    assert c_th * (tj[-1] - 25.0) == pytest.approx(r.heat_injected, rel=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        by = {x["name"]: x for x in device_loss_summary(b, r)}
    assert by["S"]["impulse_in_junction"] is True


def test_a_decimated_pulse_interval_moves_no_row():
    # store_every = 4 stores t = 0, 4h, 8h, 12h, ...: the pulse step (11h, 12h] is
    # the last of the stored interval (8h, 12h]; its first three steps conducted
    # from the pre-jump state, so the interval's start row is not replaced
    # (the edge at 10.5h, a mid-step tie: the restart rule takes it at the
    # nearer grid point, the step end 11h (F-SB-2), so the pulse step is
    # (11h, 12h]; at 11.5h it would be (12h, 13h], ending on no stored sample)
    # rule alone (split named off): the subject is an on-grid pulse step. With the
    # split (the default) the edge is located at 10.5h, the record is at that inner
    # instant on no stored sample (sample -1) and no row moves either:
    # test_a_located_pulse_moves_no_decimated_row
    from pulsim._result_views import _reinit_step_starts
    _, r = _caploop_closing(1e-6, k_close=10, store_every=4,
                            enable_substep_state_correction=False)
    assert r.reinit_records
    t = np.asarray(r.times)
    # the case under test: a stored pulse sample whose interval spans earlier steps
    assert any(0 < rec.sample < t.size and t[rec.sample - 1] < rec.t - 0.5e-6
               for rec in r.reinit_records)
    x = np.asarray(r.states)
    st, _ = _reinit_step_starts(r, x, None)
    assert st is x


def test_a_located_pulse_moves_no_decimated_row():
    from pulsim._result_views import _reinit_step_starts
    _, r = _caploop_closing(1e-6, k_close=10, store_every=4)
    (rec,) = r.reinit_records
    assert rec.t == pytest.approx(10.5e-6, rel=1e-6) and rec.sample == -1
    x = np.asarray(r.states)
    st, _ = _reinit_step_starts(r, x, None)
    assert st is x
