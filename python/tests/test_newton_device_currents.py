"""``res.i`` of the Newton kinds against a 1 mOhm sense resistor
(add-unified-device-interface 9.2 / 9.4).

The static kinds (smooth diode, level-1 MOSFET, level-1 IGBT without a
tail) read the kernel's device law at each stored state
(``static_device_readings``, the reading the in-loop recorders take); the
Shockley diode keeps its Python form of the same law; the saturable inductor
is its own state column. Each current, and the energy ∫v·i dt (trapezoid on
the run's own grid: time-weighted), must match the sense resistor's on
``pwl`` and ``trbdf2``. Kinds whose current needs a stored charge the states
do not hold (Lauritzen diode, IGBT tail, nonlinear capacitor) read the
kernel's per-row table (9.1).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

RS = 1e-3


def _base(drive_hz=1e3, amp=10.0):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, amp, drive_hz)
    b.add_resistor("R", "in", "s", 5.0)
    b.add_resistor("Rs", "s", "a", RS)   # the sense resistor
    return b


def _mosfet():
    b = _base()
    b.add_voltage_source("Vg", "g", "gnd", 6.0)
    b.add_mosfet_level1("M", "a", "gnd", "g", K=0.2, V_T=2.0, with_body_diode=False)
    return b, "M", ("a", "gnd")


def _igbt():
    b = _base()
    b.add_voltage_source("Vg", "g", "gnd", 15.0)
    b.add_igbt_level1("Q", "a", "gnd", "g")
    return b, "Q", ("a", "gnd")


def _smooth_diode():
    b = _base()
    b.add_nonlinear_diode("D", "a", "gnd", p.IdealDiodeParams(0.7, 0.05, 1e-6, 20.0),
                          allow_non_passive=True)
    return b, "D", ("a", "gnd")


def _shockley():
    b = _base()
    b.add_shockley_diode("D", "a", "gnd")
    return b, "D", ("a", "gnd")


def _saturable():
    b = _base(amp=1.0)
    b.add_saturable_inductor("L", "a", "gnd", 1e-3, 0.05, 1e-4)
    return b, "L", ("a", "gnd")


CASES = {"mosfet_level1": _mosfet, "igbt_level1": _igbt,
         "nonlinear_diode": _smooth_diode, "shockley_diode": _shockley,
         "saturable_inductor": _saturable}


def _run(make, engine):
    b, name, (na, nb) = make()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if engine == "pwl":
            r = p.simulate(b, 2e-3, dt=1e-6, engine="pwl")
        else:
            r = p.simulate(b, 2e-3, engine="trbdf2")
    return r, name, na, nb, b


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("kind", list(CASES))
def test_newton_current_and_energy_against_a_sense_resistor(kind, engine):
    r, name, na, nb, b = _run(CASES[kind], engine)
    t = np.asarray(r.times, float)
    i_dev = np.asarray(r.i(name), float)
    i_ref = np.asarray(r.i("Rs"), float)
    scale = float(np.max(np.abs(i_ref)))
    assert scale > 1e-2, "the device must conduct (control)"
    v = np.asarray(r.v(na), float) - (0.0 if nb == "gnd" else np.asarray(r.v(nb), float))
    # the device current at each stored state: KCL through the sense
    # resistor, which reads (v_s − v_a)/1 mΩ (a 1e-12 V difference is 1e-9 A)
    # Row 0 is the zero start, not a solve: the smooth diode's non-passive
    # law reads -1.2e-5 A at v = 0 there while the resistor reads 0.
    np.testing.assert_allclose(i_dev[1:], i_ref[1:], rtol=0, atol=1e-6 * scale)
    e_dev = np.trapezoid(v * i_dev, t)
    e_ref = np.trapezoid(v * i_ref, t)
    e_abs = np.trapezoid(np.abs(v * i_ref), t)
    assert abs(e_dev - e_ref) <= 1e-4 * e_abs, (e_dev, e_ref, e_abs)
    if kind in ("mosfet_level1", "igbt_level1", "nonlinear_diode"):
        # 9.3: the loss and thermal summaries list the static Newton kinds
        e = [d for d in p.device_loss_summary(b, r) if d["name"] == name]
        assert len(e) == 1 and e[0]["kind"] == kind
        # the summary integrates the product of the piecewise-linear v and i
        # (not the trapezoid of v·i): the same quadrature on the resistor
        v0, v1, i0, i1 = v[:-1], v[1:], i_ref[:-1], i_ref[1:]
        e_pl = np.sum(np.diff(t) * (2 * v0 * i0 + 2 * v1 * i1 + v0 * i1 + v1 * i0) / 6)
        assert abs(e[0]["E_total"] - e_pl) <= 1e-4 * e_abs, (e[0], e_pl)
        stages = [p.FosterStage(R_th_K_per_W=0.5, tau_s=1e-4)]
        th = p.device_thermal_summary(
            b, r, thermal_specs={name: {"stages": stages}})
        assert len(th) == 1 and th[0]["kind"] == kind
        P_avg = e_pl / (t[-1] - t[0])
        assert th[0]["P_cond_avg"] == pytest.approx(P_avg, rel=1e-4, abs=1e-4 * e_abs / t[-1])


def test_thermal_summary_lists_a_tailed_igbt():
    # 9.2: its current is the kernel table's (it warned and left it out before)
    b = _base()
    b.add_voltage_source("Vg", "g", "gnd", 15.0)
    b.add_igbt_level1("X", "a", "gnd", "g", tau_tail=1e-6, k_tail=0.3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-4, dt=1e-6, engine="pwl")
    st = [p.FosterStage(R_th_K_per_W=0.5, tau_s=1e-4)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out = p.device_thermal_summary(b, r, thermal_specs={"X": {"stages": st}})
    assert len(out) == 1 and out[0]["kind"] == "igbt_level1" and out[0]["P_cond_avg"] > 0


_STORED = {
    "lauritzen_diode": lambda b: b.add_lauritzen_diode("X", "a", "gnd"),
    "nonlinear_capacitor": lambda b: b.add_nonlinear_capacitor("X", "a", "gnd", 1e-6, 20.0),
    "igbt_tail": lambda b: (b.add_voltage_source("Vg", "g", "gnd", 15.0),
                            b.add_igbt_level1("X", "a", "gnd", "g", tau_tail=1e-6, k_tail=0.3)),
}


@pytest.mark.parametrize("run", ["pwl", "pwl_store5", "trbdf2"])
@pytest.mark.parametrize("kind", list(_STORED))
def test_kinds_with_a_stored_charge_read_the_kernel_table(kind, run):
    """9.1: their pin current needs the committed charge / rate, so the
    kernel records it at every stored row. KCL through the sense resistor
    (its current is (v_s - v_a)/1 mOhm: a 1e-12 V difference is 1e-9 A) and
    p = v·i of the same row (``device_output``)."""
    b = _base()
    _STORED[kind](b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if run == "trbdf2":
            r = p.simulate(b, 2e-3, engine="trbdf2")
        else:
            r = p.simulate(b, 2e-3, dt=1e-6, engine="pwl",
                           store_every=5 if run == "pwl_store5" else 1)
    i_dev = np.asarray(r.i("X"), float)
    i_ref = np.asarray(r.i("Rs"), float)
    scale = float(np.max(np.abs(i_ref)))
    assert scale > 1e-2, "the device must conduct (control)"
    assert i_dev.shape == i_ref.shape
    np.testing.assert_allclose(i_dev, i_ref, rtol=0, atol=1e-6 * scale)
    v = np.asarray(r.v("a"), float)
    pw = np.asarray(r.device_output("X", "power"), float)
    np.testing.assert_allclose(pw, v * i_dev, rtol=1e-9, atol=1e-12 * scale * np.max(np.abs(v)))
    # 9.2: the loss summary and res.power read the same current: the absorbed
    # energy is the sense resistor's product integral (same quadrature)
    t = np.asarray(r.times, float)
    v0, v1, i0, i1 = v[:-1], v[1:], i_ref[:-1], i_ref[1:]
    e_pl = np.sum(np.diff(t) * (2 * v0 * i0 + 2 * v1 * i1 + v0 * i1 + v1 * i0) / 6)
    e_abs = np.trapezoid(np.abs(v * i_ref), t)
    e = [d for d in p.device_loss_summary(b, r) if d["name"] == "X"]
    assert len(e) == 1 and e[0]["kind"] == ("igbt_level1" if kind == "igbt_tail" else kind)
    assert abs(e[0]["E_total"] - e_pl) <= 1e-6 * e_abs, (e[0], e_pl, e_abs)
    assert r.power("X") == pytest.approx(e[0]["E_total"] / (t[-1] - t[0]), rel=1e-9)


def test_stored_charge_row_zero_of_a_seeded_run():
    """Row 0 of a run started from a state: the histories seeded from it,
    as the engine seeds them (the capacitor at rest carries no current)."""
    b = _base()
    b.add_nonlinear_capacitor("X", "a", "gnd", 1e-6, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = p.simulate(b, 1e-4, dt=1e-6, engine="pwl")
        x0 = np.asarray(r0.states, float)[-1]
        r = p.simulate(b, 1e-4, dt=1e-6, engine="pwl", initial_state=x0)
    i = np.asarray(r.i("X"), float)
    assert np.isfinite(i).all() and i[0] == 0.0


def test_stored_charge_row_zero_of_a_dc_start():
    """A DC start seeds the stored charge at the DC point: row 0 is the DC
    current (review of dev9: it read 3x the resistor's current)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 2.0)
    b.add_resistor("R", "in", "a", 1.0)
    b.add_lauritzen_diode("D", "a", "gnd", tau=1e-4, T_M=5e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-4, dt=1e-6, engine="pwl", start_from_dc_op=True)
    i_r = np.asarray(r.i("R"), float)
    np.testing.assert_allclose(r.i("D"), i_r, rtol=0, atol=1e-6 * np.abs(i_r).max())


def test_stored_charge_rows_at_trbdf2_diode_events():
    """trbdf2 stores a post-event row after a PWL diode commutes: the table
    has it too (review of dev9: res.i refused 5 such rows)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, 10.0, 1e3)
    b.add_diode("D1", "in", "k", g_on=1e3, g_off=1e-9)
    b.add_inductor("L", "k", "o", 1e-3)
    b.add_resistor("RL", "o", "gnd", 10.0)
    b.add_resistor("Rq", "in", "q", 100.0)
    b.add_lauritzen_diode("DL", "q", "gnd", tau=1e-6, T_M=5e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-3, engine="trbdf2")
    i_r = np.asarray(r.i("Rq"), float)
    i_d = np.asarray(r.i("DL"), float)
    assert i_d.shape == i_r.shape
    # the post-event row reads the charge committed at the event (a probe
    # step earlier): measured 8e-15 of the peak; bound as the sense tests
    np.testing.assert_allclose(i_d, i_r, rtol=0, atol=1e-6 * np.abs(i_r).max())


def test_no_kernel_table_without_a_stored_charge_kind():
    """A circuit without such a kind attaches no table (no per-step work)."""
    b, name, _ = _mosfet()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-4, dt=1e-6, engine="pwl")
    assert getattr(r, "_xdev_trace", None) is None


def _inductive(kind):
    """The sense-resistor circuit behind a 2 mH inductor: a state, so
    trbdf2's step control has something to refine (a purely resistive
    circuit runs at its step ceiling)."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "in", "gnd", 0.0, 10.0, 1e3)
    b.add_inductor("Lx", "in", "m", 2e-3)
    b.add_resistor("R", "m", "s", 5.0)
    b.add_resistor("Rs", "s", "a", RS)
    if kind == "mosfet_level1":
        b.add_voltage_source("Vg", "g", "gnd", 6.0)
        b.add_mosfet_level1("X", "a", "gnd", "g", K=0.2, V_T=2.0, with_body_diode=False)
    elif kind == "igbt_level1":
        b.add_voltage_source("Vg", "g", "gnd", 15.0)
        b.add_igbt_level1("X", "a", "gnd", "g")
    else:
        b.add_shockley_diode("X", "a", "gnd")
    return b


@pytest.mark.parametrize("kind", ["mosfet_level1", "igbt_level1", "shockley_diode"])
def test_adaptive_grid_loss_equals_the_fixed_grid_loss(kind):
    # 9.4: the summary integrates v·i time-weighted (product of the
    # piecewise-linear traces), so a trbdf2 grid gives the pwl figure.
    # The retired non-passive smooth diode is left out: behind an inductor
    # its pwl run aborts (Newton), so there is nothing to compare.
    e, h = {}, {}
    for eng, kw in (("pwl", dict(dt=2.5e-7)), ("trbdf2", dict(dt=1e-4))):
        b = _inductive(kind)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 2e-3, engine=eng, **kw)
        e[eng] = [d for d in p.device_loss_summary(b, r) if d["name"] == "X"][0]["E_total"]
        h[eng] = np.diff(np.asarray(r.times, float))
    assert e["pwl"] > 1e-4                         # it dissipates (control)
    # the grid did adapt: far more points than the 20 steps at its ceiling
    assert h["trbdf2"].size > 100 and np.median(h["trbdf2"]) < 0.5 * 1e-4
    assert abs(e["trbdf2"] / e["pwl"] - 1) <= 5e-3, e


@pytest.mark.parametrize("route", ["esdirk43", "exact"])
def test_mosfet_current_on_esdirk43_and_the_exact_engine(route):
    # integration 14l: the static-law reading on the other two routes.
    # esdirk43 runs the Level-1 MOSFET, so res.i must match the sense
    # resistor; the exact engine refuses a Newton kind by name at simulate().
    b, name, _ = _mosfet()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if route == "exact":
            with pytest.raises(p.UnsupportedError) as ei:
                p.simulate(b, 2e-3, engine="exact")
            assert name in str(ei.value)
            return
        r = p.simulate(b, 2e-3, engine="trbdf2", integrator="esdirk43")
    i_dev = np.asarray(r.i(name), float)
    i_ref = np.asarray(r.i("Rs"), float)
    scale = float(np.max(np.abs(i_ref)))
    assert scale > 1e-2, "the device must conduct (control)"
    np.testing.assert_allclose(i_dev[1:], i_ref[1:], rtol=0, atol=1e-6 * scale)


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("kind", list(_STORED))
def test_stored_charge_row_zero_of_a_resumed_run(kind, engine):
    """A resumed run's row 0 reads the charge the snapshot carries (it read
    the seed rule before: the current of a capacitor at rest). The seam row
    of the second half equals the first half's last row: the same state and
    the same committed histories, so only round-off separates them."""
    b = _base()
    _STORED[kind](b)
    kw = {"dt": 1e-6} if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = p.simulate(b, 3.3e-4, engine=engine, **kw)
        r = p.simulate(b, 6e-4, engine=engine, t_start=3.3e-4,
                       resume_from=a.final_snapshot, **kw)
    scale = float(np.max(np.abs(np.asarray(a.i("Rs"), float))))
    i_end = float(np.asarray(a.i("X"), float)[-1])
    assert abs(i_end) > 1e-3 * scale, "the seam must carry a current (control)"
    np.testing.assert_allclose(np.asarray(r.i("X"), float)[0], i_end, rtol=1e-6, atol=1e-9 * scale)
    p_end = float(np.asarray(a.device_output("X", "power"), float)[-1])
    np.testing.assert_allclose(np.asarray(r.device_output("X", "power"), float)[0], p_end,
                               rtol=1e-6, atol=1e-9 * scale * 10.0)
    # KCL through the sense resistor at the seam row too
    i_rs = float(np.asarray(r.i("Rs"), float)[0])
    assert abs(float(np.asarray(r.i("X"), float)[0]) - i_rs) < 1e-6 * scale


def _composite(**kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 20.0)
    b.add_resistor("RL", "in", "x", 5.0)
    b.add_resistor("Rs", "x", "d", RS)
    b.add_pwm_voltage_source("Vg", "g", "gnd", 10.0, 0.0, 2e5, 0.5)
    kw.setdefault("C_gd", 1e-9)
    kw.setdefault("C_ds", 2e-9)
    b.add_power_mosfet("M", "d", "gnd", "g", K=5.0, V_T=3.0, C_gs=1e-9, R_g=2.0, **kw)
    return b


_COMPOSITES = {
    "linear": {}, "r_d": {"R_d": 0.05}, "shockley_body": {"body_diode": {"model": "shockley"}},
    "lauritzen_body": {"body_diode": {"model": "lauritzen"}},
    "nonlinear_cds": {"C_ds": p.ChargeLaw.junction(2e-9, 20.0, 0.5)},
}


@pytest.mark.parametrize("engine", ["pwl", "trbdf2"])
@pytest.mark.parametrize("case", list(_COMPOSITES))
def test_power_mosfet_composite_drain_current(case, engine):
    """9.2: the composite's res.i is its drain-pin current, KCL over its parts
    at the internal drain (channel + C_ds - C_gd - body), or R_d's current;
    record_currents=['M'] declares its linear C_gd / C_ds. Against the 1 mOhm
    sense resistor in series with the drain pin (1e-12 V is 1e-9 A)."""
    b = _composite(**_COMPOSITES[case])
    kw = {"dt": 2e-9} if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-5, engine=engine, record_currents=["M"], **kw)
    i_ref = np.asarray(r.i("Rs"), float)
    scale = float(np.abs(i_ref).max())
    assert scale > 1.0, "the device must conduct (control)"
    i_m = np.asarray(r.i("M"), float)
    # From row 1: a start row solved through static laws (the linear, R_d and
    # Shockley-body cases, since 2026-12-03) carries the source's current into
    # C_ds (i(Rs) = 20 / 5.001 A at row 0), while a capacitor's reading at row 0
    # is its start companion (0 A at the zero start): KCL through a capacitor
    # holds from row 1 there (docs/known-limitations.md, a capacitor's res.i).
    np.testing.assert_allclose(i_m[1:], i_ref[1:], rtol=0, atol=1e-6 * scale)
    if case == "r_d":   # the sum of the parts is R_d's current too
        parts = (np.asarray(p._pulsim.static_device_readings(
            b.graph, b.pool, np.asarray(r.states, float), b.branch_index_of("M"))[0])
            + r.i("M.cds") - r.i("M.cgd"))
        # KCL at d' holds to the Newton residual of the row (measured 2.2e-8 of
        # the peak at one trbdf2 row, 7e-12 elsewhere): the sense tests' bound
        np.testing.assert_allclose(parts[1:], i_m[1:], rtol=0, atol=1e-6 * scale)
    e = [d for d in p.device_loss_summary(b, r) if d["name"] == "M"]
    assert len(e) == 1 and r.power("M") == pytest.approx(e[0]["P_avg"], rel=1e-12)
    assert e[0]["P_avg"] > 0


def test_power_mosfet_composite_needs_its_capacitors_declared():
    b = _composite()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-6, dt=2e-9, engine="pwl")
    with pytest.raises(p.UnsupportedError, match=r"record_currents=\['M'\]"):
        r.i("M")
    with pytest.warns(UserWarning, match="left out"):
        assert [d for d in p.device_loss_summary(b, r) if d["name"] == "M"] == []


def test_record_currents_of_an_fq_device_mosfet_is_still_refused():
    # review: only the composite's name declares capacitors; the f/q device has none
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 10.0)
    b.add_resistor("R", "in", "d", 5.0)
    b.add_voltage_source("Vg", "g", "gnd", 10.0)
    b.add_power_mosfet("M", "d", "gnd", "g", K=5.0, V_T=3.0, C_gs=1e-9, C_gd=1e-9,
                       C_ds=1e-9, fq_device=True)
    with pytest.raises(ValueError, match="not a linear capacitor"):
        p.simulate(b, 1e-6, dt=1e-9, engine="pwl", record_currents=["M"])
