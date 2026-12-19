"""Post-hoc diode conduction state: the ON stamp is a pure conductance.

A PWL ``SwitchedDiode`` is ``g_on`` or ``g_off`` between its terminals —
no voltage offset in the stamp — and ``V_th`` only gates the OFF→ON
commutation (``switched_diode.hpp``: OFF→ON iff ``v_D >= V_th``, ON→OFF
iff ``g_on·v_D <= 0``). A conducting diode therefore sits at
``i / g_on`` (48 A → 48 mV), far INSIDE ``0 < v_D < V_th``.

``result.i()``, ``device_loss_summary`` and ``device_thermal_summary``
each rebuilt the state as ``v_D > V_th``. Measured at 82c567b1 on the
capacitor-input bridge below (``engine='pwl'``, ``dt = 1 µs``):

    V_th = 0.0:  BR__D1 i_peak 47.99 A, duty 0.106, P_avg 0.0975 W
    V_th = 0.7:  BR__D1 i_peak 0.0000 A, duty 0.000, P_avg 3.9e-5 W

with V_dc identical (312.38 V) and no warning — a zero in a loss table.
On ``engine='auto'`` the same rule invented phantoms instead: the
summary reported a 700.0 A peak (``g_on · V_th`` on an event landing
stored with the pre-flip mask) while ``result.i()`` said 0.0017 A, and
at ``V_th = 0`` a 3417 A peak on a diode the solver had stamped OFF.

These tests pin the shared diode state (``pulsim._diode_state``, which
now reads the kernel's per-sample record of the stamped mask,
``SimulationResult.switch_states``) against what the result itself can
prove: Kirchhoff's current law on the DC side, the state variables
(source and inductor currents), and agreement across engines and across
``V_th``. The record's own reproducers live in
``test_switch_state_record.py``.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

import pulsim as p
from pulsim import _diode_state
from pulsim.losses import _time_fraction

T_END = 0.06
C_DC = 470e-6
R_LOAD = 1000.0
DIODES = ("BR__D1", "BR__D2", "BR__D3", "BR__D4")


def _bridge(V_th: float) -> p.CircuitBuilder:
    """325 V / 50 Hz, 1 mΩ source, bridge (helper defaults g_on=1e3,
    g_off=1e-9), 470 µF || 1 kΩ. The AC side floats so the DC rail can
    be grounded — with ``dc_neg`` floating instead, ``engine='auto'``
    cannot factor the all-OFF mask at its 6e-14 s first step."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "b", v_dc=0.0, v_amplitude=325.0,
                              frequency=50.0, phase=0.0)
    b.add_resistor("Rs", "s", "a", 1e-3)
    p.topology.add_bridge_rectifier(b, "BR", ac_a="a", ac_b="b",
                                    dc_pos="p", dc_neg="gnd", V_th=V_th)
    b.add_capacitor("C", "p", "gnd", C_DC)
    b.add_resistor("RL", "p", "gnd", R_LOAD)
    return b


@functools.lru_cache(maxsize=None)
def _run_bridge(V_th: float, engine: str, **extra):
    b = _bridge(V_th)
    kw = (dict(engine="pwl", dt=1e-6) if engine == "pwl"
          else dict(engine=engine) if engine == "exact" else {})
    with warnings.catch_warnings():
        # The fixed engine's V_th=0 mask-cycle notice and the auto
        # engine's sliding-mode notice are about the SIMULATION, not
        # the reporting under test.
        warnings.simplefilter("ignore")
        r = p.simulate(b, T_END, **kw, **extra)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = p.device_loss_summary(b, r)
        currents = {d: np.asarray(r.i(d)) for d in DIODES}
    msgs = [str(w.message) for w in caught
            if issubclass(w.category, RuntimeWarning)]
    return b, r, summary, currents, msgs


def _entry(summary, name):
    return next(e for e in summary if e["name"] == name)


ENGINES = ("pwl", "auto")
VTHS = (0.7, 0.0)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("V_th", VTHS)
def test_bridge_diode_charge_closes_against_the_dc_side(V_th, engine):
    """∫(i_D1 + i_D2) dt must equal the charge the DC side absorbed —
    ∫ v_p/R_L dt + C·Δv_p — computed from node voltages alone; the
    return pair D3 + D4 must carry the same charge back. Every integral
    is the result's own (``res.avg``: each step as the engine took it).
    A plain trapezoid of the stored rows is not: by the storage
    convention they are each event's LEFT limit, and with the restart
    rule a step after an event starts elsewhere; on pwl (dt = 1 µs) it
    reads +6.14e-3 at V_th = 0.7 (the old F-5-4 mark) where ``res.avg``
    reads -3.4e-12 (2026-12-09; V_th = 0: -1.0e-5 against -3.4e-12). The
    auto engine's coarse adaptive grid reads +2.2e-4 / -6.6e-5, hence 1e-3."""
    _, r, _, _, _ = _run_bridge(V_th, engine)
    t = np.asarray(r.times)
    span = float(t[-1] - t[0])
    q = {d: r.avg(f"i({d})") * span for d in DIODES}
    v_p = np.asarray(r.v("p"))
    q_dc = r.avg("v(p)") * span / R_LOAD + C_DC * (v_p[-1] - v_p[0])
    q_in = q["BR__D1"] + q["BR__D2"]
    q_ret = q["BR__D3"] + q["BR__D4"]
    tol = 1e-9 if engine == "pwl" else 1e-3
    assert q_dc > 0.1
    assert abs(q_in - q_dc) <= tol * q_dc, (q_in, q_dc)
    assert abs(q_ret - q_dc) <= tol * q_dc, (q_ret, q_dc)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("V_th", VTHS)
def test_bridge_diode_currents_match_the_source_state(V_th, engine):
    """The source current is a STATE variable — not reconstructed. At
    every sample the AC-side diodes must carry exactly it: −i_Vac =
    i_D1 − i_D4 (node a) = i_D2 ... with the sign of the AC half-wave.
    This is also what makes the V_th = 0.7 turn-on spike (below) a
    property of the simulation, not of the reporting."""
    _, r, _, cur, _ = _run_bridge(V_th, engine)
    i_src = -np.asarray(r.i("Vac"))
    err = np.abs(i_src - (cur["BR__D1"] - cur["BR__D4"]))
    assert float(err.max()) <= 1e-6 * float(np.abs(i_src).max())


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("V_th", VTHS)
def test_bridge_summary_reports_conduction_and_agrees_with_result_i(
        V_th, engine):
    from pulsim._result_views import with_inner_events, with_right_limits
    _, r, summary, _, _ = _run_bridge(V_th, engine)
    # release: the peak is the right limit of a located turn-on, which the
    # trace as the engine took it holds (V_th = 0.7: 465.33 A on pwl, 466.664 A
    # on the exact engine, 466.665 A on trbdf2 (auto), whose summary reads the
    # diode-event right limits for the peak since 2026-12-03 (at the event instant
    # since 2026-12-04; 466.656 A before) — 462.28 A from
    # its rows before); the raw samples miss it (398.95 A / 463.81 A: the
    # parked F-6-2 / F-5-6 below).
    took = with_right_limits(with_inner_events(r))
    for name in DIODES:
        e = _entry(summary, name)
        assert e["duty_conducting"] > 0.02, (name, e)
        assert e["P_avg"] > 1e-3, (name, e)
        assert e["i_avg"] > 0.05, (name, e)
        # result.i() and the summary come from one reconstruction; the peak
        # also reads the stored right limits (a turn-on's jump), as
        # with_event_limits shows them (the rows alone on pwl).
        assert e["i_peak"] == pytest.approx(
            float(np.abs(np.asarray(took.i(name))).max()), rel=1e-12)
    for e in summary:
        if "i_rms" in e:
            assert e["i_rms"] <= e["i_peak"] * (1 + 1e-12), e


def test_bridge_peak_is_the_turn_on_right_limit(monkeypatch):
    """On trbdf2 ('auto') a turn-on's jump peaks at its stored right limit:
    V_th = 0.7 lets each pair's 1.4 V drive 1.4 / (Rs + 2/g_on) = 466.7 A
    into the 3 mOhm loop. Measured 2026-12-04: D2 / D4 read 462.2837 A from
    the rows, 466.6652 A at the right limit (`with_event_limits`; 466.6565 A
    when it was the probe h_p past the event), the exact engine 466.6642 A. Bound: the right limit is that loop's current,
    so a local error of rtol·V_C (1e-5 · 325 V) on the capacitor reads
    1.08 A; doubled, 2.17 A. The rows' 4.38 A miss on D2 is twice that, and
    the test above holds the right-limit view exactly.

    Only the peak reads them: every other field equals the rows-only
    reading (the right limits start no step, step_start_limits)."""
    import pulsim.losses as losses
    # interp_tol=0: the rows' miss is the contrast this test needs. TR-BDF2's
    # stage-point interpolation test (3.2) resolves the rows themselves to
    # 466.22 A, 0.44 A under the right limit (measured 2026-12-11).
    b, r, s, cur, _ = _run_bridge(0.7, "auto", interp_tol=0.0)
    _, _, sx, _, _ = _run_bridge(0.7, "exact")
    for name in DIODES:
        assert abs(_entry(s, name)["i_peak"] - _entry(sx, name)["i_peak"]) <= 2.17
    assert _entry(s, "BR__D2")["i_peak"] > float(np.abs(cur["BR__D2"]).max()) + 1.0
    # a window: the largest |i| of both limits of each event inside it; an
    # event AT t_to is outside (its left limit ends the window)
    t_e = _entry(s, "BR__D2")["t_i_peak"]
    for a, z in ((0.03, 0.05), (t_e - 2e-3, t_e), (t_e, t_e + 2e-3)):
        sw = {e["name"]: e for e in p.device_loss_summary(b, r, t_from=a, t_to=z)}
        for name in DIODES:
            lo, hi = r.minmax(f"i({name})", a, z)
            assert sw[name]["i_peak"] == pytest.approx(max(-lo, hi), rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(losses, "_event_limit_peaks", lambda *a: None)
        rows = p.device_loss_summary(b, r)
    moved = 0
    for e, e0 in zip(s, rows):
        assert e.keys() == e0.keys()
        for k, v0 in e0.items():
            if k == "i_peak":
                assert e[k] >= v0, (e["name"], e[k], v0)
                moved += e[k] > v0
            elif k != "t_i_peak":
                assert e[k] == v0 or (v0 != v0 and e[k] != e[k]), (e["name"], k)
    assert moved >= 2   # D2, D4
    # origins unknown (set from Python): the time filter picks the same ones
    b2 = _bridge(0.7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r2 = p.simulate(b2, T_END, interp_tol=0.0)   # as r above
        r2.right_limit_index = r2.right_limit_index
        r2._diode_state_cache = None
        assert r2.gate_edge_right_limits == -1
        monkeypatch.undo()
        s2 = p.device_loss_summary(b2, r2)
    assert [(e["i_peak"], e["t_i_peak"]) for e in s2 if "i_peak" in e] == [
        (e["i_peak"], e["t_i_peak"]) for e in s if "i_peak" in e]


@pytest.mark.parametrize("engine", ENGINES)
def test_bridge_v_th_does_not_change_the_reported_charge(engine, request):
    """V_th = 0.7 and V_th = 0 simulate the same DC side (V_dc agrees
    to 0.01 V), so each diode's average current must agree. Measured:
    0.2 % (pwl). 1 % leaves room for the start-up cycle, where V_th
    delays the first turn-on. Duty differs physically by the time v_D
    takes to rise through V_th each half-cycle (measured 0.0026 pwl,
    0.0083 auto incl. the auto engine's own V_th=0 defect) — 0.015.

    The peaks and RMS are NOT compared: at V_th = 0.7 every turn-on
    collapses the diode voltage from 0.7 V to i/g_on into a ~3 mΩ loop,
    a ~345 A spike the V_th = 0 circuit does not have (the source-state
    test above shows it is in the simulation, not the reporting)."""
    _, r7, s7, _, _ = _run_bridge(0.7, engine)
    _, r0, s0, _, _ = _run_bridge(0.0, engine)
    for name in DIODES:
        e7, e0 = _entry(s7, name), _entry(s0, name)
        if engine == "pwl":
            assert e7["i_avg"] == pytest.approx(e0["i_avg"], rel=1e-2)
        assert abs(e7["duty_conducting"] - e0["duty_conducting"]) < 0.015


@pytest.mark.parametrize("V_th", VTHS)
def test_bridge_duty_agrees_across_engines_or_warns(V_th):
    """Time-weighted duty must not depend on how the engine clusters
    its samples. Measured at V_th = 0.7: pwl 0.1030 vs auto 0.1030
    (D1), 0.0292 vs 0.0293 (D2); the old sample-weighted auto figure
    was 0.0027. At V_th = 0 the auto engine holds D1/D3 OFF while
    forward-biased by up to 3.4 V for ~1.3 ms (a missed commutation —
    see _diode_state) and its duty legitimately differs; that run must
    then SAY so."""
    _, _, s_pwl, _, _ = _run_bridge(V_th, "pwl")
    _, _, s_auto, _, msgs = _run_bridge(V_th, "auto")
    for name in DIODES:
        d_pwl = _entry(s_pwl, name)["duty_conducting"]
        d_auto = _entry(s_auto, name)["duty_conducting"]
        if V_th > 0:
            assert abs(d_pwl - d_auto) < 0.002, (name, d_pwl, d_auto)
        if abs(d_pwl - d_auto) > 0.005:
            assert any("commutation rule forbids" in m for m in msgs), (
                name, d_pwl, d_auto, msgs)


def test_auto_engine_v_th_threshold_landing_is_not_a_phantom():
    """82c567b1 reported i_peak = 700.0017 A (= g_on · V_th) for
    BR__D1 on engine='auto' while result.i() said 0.0017 A: an OFF→ON
    event landing is stored with the pre-flip (OFF) mask at v_D just
    past V_th. The reported peak must now be a current the source
    actually delivered, judged on the event-limit view as on the exact
    engine below: the diode right limit is the state at the turn-on instant
    (466.66519 A on BR__D1, 2026-12-04), above every stored row (466.66508 A)."""
    _, r, summary, _, _ = _run_bridge(0.7, "auto")
    i_src_peak = float(np.abs(np.asarray(p.with_event_limits(r).i("Vac"))).max())
    for name in ("BR__D1", "BR__D3"):
        assert _entry(summary, name)["i_peak"] <= i_src_peak * (1 + 1e-9)


def test_exact_engine_v_th_threshold_landing_is_not_a_phantom():
    """The release branch's parked test on engine='exact', judged against
    the event-limit view: a row at the D1 turn-on is its left limit, the
    peak (466.664 A) is the right limit, so the stored rows alone (254 A)
    would refuse a current the source did deliver."""
    _, r, summary, _, _ = _run_bridge(0.7, "exact")
    i_src_peak = float(np.abs(np.asarray(
        p.with_event_limits(r).i("Vac"))).max())
    for name in ("BR__D1", "BR__D3"):
        assert _entry(summary, name)["i_peak"] <= i_src_peak * (1 + 1e-9)


def test_peak_is_attained_at_its_reported_instant():
    """i_peak can be an event's right limit (larger than every stored row):
    t_i_peak is then that event's instant and with_event_limits holds the
    peak there."""
    _, r, summary, _, _ = _run_bridge(0.7, "exact")
    t_ev = np.asarray(r.times)[np.asarray(r.right_limit_index)]
    view = p.with_event_limits(r)
    vt = np.asarray(view.times)
    for name in ("BR__D1", "BR__D3"):
        e = _entry(summary, name)
        assert e["i_peak"] > float(np.abs(np.asarray(r.i(name))).max())
        assert e["t_i_peak"] in t_ev
        # the right limit sits one ulp after the event in the view
        at = np.abs(vt - e["t_i_peak"]) <= 2 * np.spacing(e["t_i_peak"])
        got = float(np.abs(np.asarray(view.i(name)))[at].max())
        assert got == pytest.approx(e["i_peak"], rel=1e-9, abs=0.0)


def test_peak_without_events_is_the_stored_row_maximum():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "s", "gnd", v_dc=0.0, v_amplitude=10.0,
                              frequency=1e3, phase=0.0)
    b.add_resistor("R", "s", "m", 2.0)
    b.add_inductor("L", "m", "gnd", 1e-3)
    r = p.simulate(b, 3e-3, engine="exact")
    assert len(r.right_limit_index) == 0
    i = np.abs(np.asarray(r.i("L")))
    e = _entry(p.device_loss_summary(b, r), "L")
    assert e["i_peak"] == float(i.max())
    assert e["t_i_peak"] == float(np.asarray(r.times)[int(np.argmax(i))])


def test_the_v_th_0_engine_defect_is_reported_not_hidden():
    """engine='auto' at V_th = 0 stores D1 OFF with v_D up to +3.4 V
    (the crossing signal was already positive when the step began, so
    no sign change was seen). The old rule turned that into a 3417 A
    phantom peak. Now the current follows what the solver stamped and
    a RuntimeWarning names the diode."""
    _, r, summary, _, msgs = _run_bridge(0.0, "auto")
    i_src_peak = float(np.abs(np.asarray(r.i("Vac"))).max())
    assert _entry(summary, "BR__D1")["i_peak"] <= i_src_peak * (1 + 1e-9)
    # which diode the sliding mode leaves in a forbidden state follows the round-off
    # (D1 on 3 samples before 2026-12-17's probe-solve refinement, D3 on 2 after):
    # every one that has a violation is named, and no other
    traces = _diode_state.diode_state_traces(_bridge(0.0), r)
    for bid, name in zip((2, 3, 4, 5), DIODES):
        named = any(f"'{name}'" in m and "commutation rule forbids" in m for m in msgs)
        assert named == (traces[bid].n_rule_violations > 0), (name, msgs)


# ---------------------------------------------------------------------
# Three-phase VSI freewheel diodes (V_f is a forward drop)
# ---------------------------------------------------------------------

def _vsi(V_f: float):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "bp", "bn", 300.0)
    b.add_resistor("Rgnd", "bn", "gnd", 1e-3)
    vsi = p.add_three_phase_vsi(b, "INV", vdc_pos="bp", vdc_neg="bn",
                                out_a="ua", out_b="ub", out_c="uc",
                                R_on=0.05, V_f=V_f)
    b.add_inductor("Lload", "ua", "mid", 2e-3)
    b.add_resistor("Rload", "mid", "bn", 5.0)
    b.add_resistor("Rb", "ub", "bn", 1e6)
    b.add_resistor("Rc", "uc", "bn", 1e6)
    hs = vsi.high_side_switch_indices[0]
    n_sw = b.graph.num_switches

    def chop(t, fsw=5e3, duty=0.5):
        m = p.SwitchStateMask(n_sw)
        if ((t * fsw) % 1.0) < duty:
            m.set(hs, True)
        return m
    return b, vsi, chop


@functools.lru_cache(maxsize=None)
def _run_vsi(V_f: float, engine: str):
    b, vsi, chop = _vsi(V_f)
    kw = dict(engine="pwl", dt=2e-6) if engine == "pwl" else {}
    r = p.simulate(b, 4e-3, switch_fn=chop, **kw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = p.device_loss_summary(b, r, switch_fn=chop)
    return b, vsi, r, summary, [str(w.message) for w in caught]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("V_f", (0.7, 0.0))
def test_vsi_freewheel_diode_carries_the_inductor_current(V_f, engine):
    """With the high side open, the low-side diode is the inductor's
    only path: i_Dla must equal the inductor STATE current there, and
    its duty must match the 50 % off-time."""
    b, vsi, r, summary, msgs = _run_vsi(V_f, engine)
    assert not msgs, msgs
    t = np.asarray(r.times)
    i_l = np.asarray(r.i("Lload"))
    i_dl = np.asarray(r.i(vsi.diode_names[1]))
    m = t >= 2e-3
    assert float(i_l[m].min()) > 20.0
    # Every sample where the diode is reported conducting at all must
    # carry the full inductor current (HS open, LS never gated).
    sel = m & (np.abs(i_dl) > 1e-3)
    assert sel.sum() > 10
    assert np.allclose(i_dl[sel], i_l[sel], rtol=1e-6, atol=1e-6)
    e = _entry(summary, vsi.diode_names[1])
    assert 0.45 < e["duty_conducting"] < 0.55, e
    assert e["P_avg"] > 1.0, e      # ~R_d · i² · 0.5 ≈ 0.05 · 30² / 2
    hs = _entry(summary, "INV__HSa")
    assert 0.48 < hs["duty_closed"] < 0.52, hs


@pytest.mark.parametrize("engine", ENGINES)
def test_vsi_v_f_is_a_drop(engine):
    """V_f is the diode's PSIM forward drop (it was passed as the
    turn-on threshold V_th before): the ON diode is R_d in series with
    V_f, so its loss is V_f·i_avg + R_d·i_rms², and the drop adds about
    V_f·i_avg over the V_f = 0 run (measured 28.56 vs 19.12 W on pwl,
    28.67 vs 19.23 W on auto). The identity is exact on same-stamp
    steps; the fixed engine's gate-edge flip steps are trapezoids of
    their end powers while i_avg / i_rms integrate them as a current
    ramp: measured 4.5e-3 on pwl (dt = 2 us), 2.7e-5 on auto."""
    *_, s7, _ = _run_vsi(0.7, engine)
    *_, s0, _ = _run_vsi(0.0, engine)
    e7 = _entry(s7, "INV__Dla")
    e0 = _entry(s0, "INV__Dla")
    assert e7["V_f"] == 0.7 and e7["V_th"] == 0.0
    assert e7["P_avg"] == pytest.approx(
        0.7 * e7["i_avg"] + 0.05 * e7["i_rms"] ** 2,
        rel=1e-2 if engine == "pwl" else 1e-4)
    assert e7["P_avg"] - e0["P_avg"] == pytest.approx(
        0.7 * e7["i_avg"], rel=0.05)


# ---------------------------------------------------------------------
# Single diode, and the case the result cannot decide
# ---------------------------------------------------------------------

def _half_wave(V_th: float, with_vcvs: bool = False):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "a", "gnd", v_dc=0.0, v_amplitude=10.0,
                              frequency=1e3, phase=0.0)
    b.add_diode("D1", "a", "k", 1e3, 1e-9, V_th=V_th)
    b.add_resistor("RL", "k", "gnd", 10.0)
    if with_vcvs:
        # A device whose terminal currents the reconstruction does not
        # model: KCL is switched off for the whole circuit.
        b.add_vcvs("E1", "k", "gnd", "e", "gnd", 1.0)
        b.add_resistor("Re", "e", "gnd", 1e3)
    return b


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("V_th", VTHS)
def test_single_diode_current_is_the_load_current(V_th, engine):
    """Series diode + resistor: i_D must BE the resistor current,
    sample by sample, whatever V_th is (82c567b1: zero at V_th=0.7)."""
    b = _half_wave(V_th)
    kw = dict(engine="pwl", dt=1e-6) if engine == "pwl" else {}
    r = p.simulate(b, 5e-3, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        i_d = np.asarray(r.i("D1"))
        s = p.device_loss_summary(b, r)
    i_r = np.asarray(r.v("k")) / 10.0
    assert np.allclose(i_d, i_r, rtol=1e-6, atol=1e-6)
    e = _entry(s, "D1")
    assert e["i_peak"] > 0.9, e
    assert 0.35 < e["duty_conducting"] < 0.55, e


def test_vcvs_on_the_circuit_no_longer_hides_the_band_state():
    """A device whose terminal currents the old KCL inference did not
    model (a VCVS) switched the inference off and left the band samples
    to a hysteresis fill, with a warning. The recorded stamp needs no
    inference: the diode is the load current, silently."""
    b = _half_wave(0.7, with_vcvs=True)
    r = p.simulate(b, 5e-3, engine="pwl", dt=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        i_d = np.asarray(r.i("D1"))
        s = p.device_loss_summary(b, r)
    assert np.allclose(i_d, np.asarray(r.v("k")) / 10.0,
                       rtol=1e-6, atol=1e-6)
    assert _entry(s, "D1")["i_peak"] > 0.9


def test_v_th_zero_without_kcl_is_still_exact_and_quiet():
    """V_th = 0 with a VCVS on the circuit: exact and quiet as well."""
    b = _half_wave(0.0, with_vcvs=True)
    r = p.simulate(b, 5e-3, engine="pwl", dt=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        i_d = np.asarray(r.i("D1"))
    assert np.allclose(i_d, np.asarray(r.v("k")) / 10.0,
                       rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------
# Reverse recovery, switch duty on the adaptive grid, time weighting
# ---------------------------------------------------------------------

def _buck(V_th: float):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_switch("Q1", "vin", "sw", g_on=1e3, g_off=1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9, V_th=V_th)
    b.add_inductor("L1", "sw", "out", 100e-6)
    b.add_capacitor("C1", "out", "gnd", 100e-6)
    b.add_resistor("RL", "out", "gnd", 2.0)
    T = 1 / 50e3
    q1 = b.switch_index_of("Q1")

    def pwm(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        m.set(q1, (t % T) < 0.5 * T)
        return m
    return b, pwm, T


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("V_th", VTHS)
def test_buck_reverse_recovery_uses_the_blocked_voltage(V_th, engine):
    """Hard-switched freewheel diode: every turn-off is followed by the
    full 48 V across it, so E_rr = Q_rr · 48 V per event. 82c567b1
    evaluated |v_D| AT the interpolated current zero (~1 mV) and
    reported E_sw_total = 0.0 on pwl, and found no turn-off at all when
    V_th = 0.7 (the fixed engine records events from v_D − V_th sign
    changes, which a conducting diode with V_th > 0 never makes)."""
    b, pwm, T = _buck(V_th)
    kw = dict(engine="pwl", dt=T / 200) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 2e-3, switch_fn=pwm, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        s = p.device_loss_summary(b, r, switch_fn=pwm,
                                  diode_specs={"D1": {"Q_rr": 100e-9}})
    d = _entry(s, "D1")
    n = d["n_turn_off_events"]
    assert 98 <= n <= 100, d
    assert d["E_sw_total"] == pytest.approx(n * 100e-9 * 48.0, rel=0.01)
    assert 0.49 < d["duty_conducting"] < 0.51, d


def test_trbdf2_switch_mask_is_sampled_at_the_step_midpoint():
    """engine='auto' commits a gate-edge landing with the PRE-edge mask
    (switch_fn is evaluated at t + h/2). Re-evaluating switch_fn at the
    sample time read the post-edge state: 82c567b1 reported Q1
    duty_closed = 0.4545 for a 50 % PWM and raised the closed-loop
    desync warning on a stateless switch_fn."""
    b, pwm, _ = _buck(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # the subject is the TR-BDF2 mask, named
        r = p.simulate(b, 2e-3, switch_fn=pwm, engine="trbdf2")
    assert r.engine_used == "trbdf2"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = p.device_loss_summary(b, r, switch_fn=pwm)
        i_q = np.asarray(r.i("Q1"))
    q = _entry(s, "Q1")
    assert q["duty_closed"] == pytest.approx(0.5, abs=2e-3)
    # KCL at the switch node: i_Q1 = i_L + i_D (diode gnd→sw).
    i_d = np.asarray(r.i("D1"))
    i_l = np.asarray(r.i("L1"))
    assert np.allclose(i_q + i_d, i_l, rtol=1e-6, atol=1e-6)


def test_time_fraction_weights_by_time_not_samples():
    """Ten samples clustered in the first 1 % of the run must not
    outvote the long stride after them. ``mask[k]`` is the state of
    the step ENDING at sample k (right-hold): the long last step is
    OFF, so it contributes nothing — the trapezoid credited it half."""
    t = np.concatenate([np.linspace(0.0, 0.01, 10), [1.0]])
    m = np.array([True] * 10 + [False])
    assert _time_fraction(m, t) == pytest.approx(0.01)
    assert _time_fraction(~m, t) == pytest.approx(0.99)
    assert m.mean() > 0.9
    tu = np.linspace(0.0, 1.0, 101)
    mu = tu < 0.25
    assert _time_fraction(mu, tu) == pytest.approx(mu.mean(), abs=0.01)


# ---------------------------------------------------------------------
# Boost: recovery voltage and duty on the adaptive grid
# ---------------------------------------------------------------------

def _boost(R_load: float, V_th: float, form: str = "conductance"):
    """12 V → boost, 100 µH, 100 kHz at D = 0.5, 47 µF. R_load = 20 Ω
    is CCM in steady state (V_out ≈ 23 V); 500 Ω is DCM (≈ 45.4 V),
    where the diode turns off at its current zero and leaves the
    switch node held only by g_off."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 12.0)
    b.add_inductor("L1", "vin", "sw", 100e-6)
    b.add_switch("Q1", "sw", "gnd", g_on=1e3, g_off=1e-9, form=form)
    b.add_diode("D1", "sw", "out", 1e3, 1e-9, V_th=V_th, form=form)
    b.add_capacitor("C1", "out", "gnd", 47e-6)
    b.add_resistor("RL", "out", "gnd", R_load)
    T = 1e-5
    q1 = b.switch_index_of("Q1")

    def pwm(t):
        m = p.SwitchStateMask(b.graph.num_switches)
        m.set(q1, (t % T) < 0.5 * T)
        return m
    return b, pwm, T


@functools.lru_cache(maxsize=None)
def _run_boost(R_load: float, V_th: float, engine: str):
    b, pwm, T = _boost(R_load, V_th)
    kw = dict(engine="pwl", dt=T / 100) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 3e-3, switch_fn=pwm, **kw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = p.device_loss_summary(b, r, switch_fn=pwm,
                                  diode_specs={"D1": {"Q_rr": 100e-9}})
    msgs = [str(w.message) for w in caught
            if issubclass(w.category, RuntimeWarning)]
    return b, pwm, r, _entry(s, "D1"), msgs


@pytest.mark.parametrize("V_th", VTHS)
@pytest.mark.parametrize("R_load", (20.0, 500.0))
def test_boost_recovery_energy_agrees_across_engines(R_load, V_th):
    """V_R is the SETTLED blocked voltage. Taking |v_D| on the first
    blocking sample read the femtosecond transient engine='auto'
    steps through after a current-zero landing (5275 V on a 45 V
    boost) and inflated E_sw_total 17× (CCM) to 130× (DCM); on
    engine='pwl' it read one phase of the trapezoidal rule's undamped
    stiff-mode alternation (5.76 V / 63.56 V around 34.66 V).
    Measured after the fix: CCM 6.953e-4 J (pwl) vs 6.991e-4 J
    (auto), DCM 9.913e-4 vs 9.934e-4 J — 2 % covers both."""
    *_, d_pwl, m_pwl = _run_boost(R_load, V_th, "pwl")
    *_, d_auto, m_auto = _run_boost(R_load, V_th, "auto")
    assert not m_pwl and not m_auto, (m_pwl, m_auto)
    assert d_pwl["n_turn_off_events"] == d_auto["n_turn_off_events"]
    assert d_auto["E_sw_total"] == pytest.approx(d_pwl["E_sw_total"],
                                                 rel=0.02)


@pytest.mark.parametrize("engine", ENGINES)
def test_boost_dcm_recovery_voltage_is_v_out_minus_v_in(engine):
    """In DCM the switch node settles at V_in once the inductor current
    is zero, so the diode blocks V_out − V_in. Every steady-state
    turn-off must report that (measured 34.66 V pwl, 34.74 V auto),
    not a transient sample."""
    from pulsim.losses import _diode_turn_offs
    b, pwm, r, _, _ = _run_boost(500.0, 0.0, engine)
    bid = next(c["branch_id"] for c in b.components() if c["name"] == "D1")
    tr = _diode_state.diode_state_traces(b, r, switch_fn=pwm)[bid]
    t = np.asarray(r.times)
    offs = [o for o in _diode_turn_offs(tr, t) if o["t"] > 2e-3]
    assert len(offs) >= 90
    v_out = np.asarray(r.v("out"))
    for o in offs:
        expect = float(np.interp(o["t"], t, v_out)) - 12.0
        assert o["V_R"] == pytest.approx(expect, rel=0.01), (o, expect)


@pytest.mark.parametrize("V_th", VTHS)
@pytest.mark.parametrize("R_load", (20.0, 500.0))
def test_boost_duty_agrees_across_engines(R_load, V_th, request):
    """Right-hold weighting of the per-step conducting flag. The old
    trapezoid credited only half of a long ON step that ended on a
    current-zero landing stored at v_D ≈ −4e-9 V: DCM duty 0.1679
    (auto) vs 0.2219 (pwl) at V_th = 0. Measured after the fix:
    0.2218 vs 0.2219 (DCM), 0.4678 vs 0.4681 (CCM)."""
    *_, d_pwl, _ = _run_boost(R_load, V_th, "pwl")
    *_, d_auto, _ = _run_boost(R_load, V_th, "auto")
    assert abs(d_pwl["duty_conducting"] - d_auto["duty_conducting"]) \
        < 0.002, (d_pwl["duty_conducting"], d_auto["duty_conducting"])


# ---------------------------------------------------------------------
# V_th = 0 chatter on the fixed engine
# ---------------------------------------------------------------------

def _half_wave_rl():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "a", "gnd", v_dc=0.0, v_amplitude=100.0,
                              frequency=50.0, phase=0.0)
    b.add_diode("D1", "a", "k", 1e3, 1e-9, V_th=0.0)
    b.add_resistor("R", "k", "m", 10.0)
    b.add_inductor("L", "m", "gnd", 50e-3)
    return b


def test_v_th_zero_chatter_is_not_conduction_or_recovery():
    """An RL-loaded half-wave rectifier: once the inductor current has
    reached zero the fixed engine chatters the V_th = 0 diode ON/OFF on
    alternate samples at v_D ≈ 1e-10 V (≈ 1e-7 A). That is not
    conduction (duty 0.6812 pwl vs 0.6682 auto before; 0.6688 vs
    0.6690 after) and not 732 reverse recoveries (3 turn-offs in three
    50 Hz periods on both engines)."""
    out = {}
    for engine in ENGINES:
        b = _half_wave_rl()
        kw = dict(engine="pwl", dt=1e-6) if engine == "pwl" else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 0.06, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            # t_rr = 5 µs: resolved by pwl's 1 µs grid, so no
            # unresolved-recovery warning either.
            s = p.device_loss_summary(
                b, r, diode_specs={"D1": {"Q_rr": 1e-7, "t_rr": 5e-6}})
        out[engine] = _entry(s, "D1")
    assert out["pwl"]["n_turn_off_events"] == 3
    assert out["auto"]["n_turn_off_events"] == 3
    assert abs(out["pwl"]["duty_conducting"]
               - out["auto"]["duty_conducting"]) < 0.002
    assert out["pwl"]["i_rms"] == pytest.approx(out["auto"]["i_rms"],
                                                rel=1e-3)


# ---------------------------------------------------------------------
# KCL reach: the ground node and series capacitors
# ---------------------------------------------------------------------

def test_bridge_with_floating_dc_side_resolves_through_ground():
    """AC side grounded, DC side floating: D3/D4 meet the source only
    at ground. The KCL inference first needed a ground balance here
    (D3 i_peak 49.68 A, D2 P_avg 0.00076 W, 6 warnings without one);
    the recorded stamp matches the DC-referenced bridge and the charge
    closes to ~4e-12, silently."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "gnd", v_dc=0.0, v_amplitude=325.0,
                              frequency=50.0, phase=0.0)
    b.add_resistor("Rs", "s", "a", 1e-3)
    p.topology.add_bridge_rectifier(b, "BR", ac_a="a", ac_b="gnd",
                                    dc_pos="p", dc_neg="n", V_th=0.7)
    b.add_capacitor("C", "p", "n", C_DC)
    b.add_resistor("RL", "p", "n", R_LOAD)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, T_END, engine="pwl", dt=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        s = p.device_loss_summary(b, r)
        for d in DIODES:
            r.i(d)   # must read without a warning
    _, _, s_ref, _, _ = _run_bridge(0.7, "pwl")
    for name in DIODES:
        assert _entry(s, name)["i_peak"] == pytest.approx(
            _entry(s_ref, name)["i_peak"], rel=1e-3)
        assert _entry(s, name)["duty_conducting"] == pytest.approx(
            _entry(s_ref, name)["duty_conducting"], abs=1e-3)
    t = np.asarray(r.times)
    v_dc = np.asarray(r.v("p")) - np.asarray(r.v("n"))
    q_dc = np.trapezoid(v_dc / R_LOAD, t) + C_DC * (v_dc[-1] - v_dc[0])
    # The charge is read from the summary (measured 3e-11 on the release defaults). A plain
    # trapezoid of the stored samples misses a turn-on located inside a step: +6.1e-3 at
    # dt = 1e-6 with the event split, 3.3e-4 through with_event_limits (release notes).
    q_in = (_entry(s, "BR__D1")["i_avg"] + _entry(s, "BR__D2")["i_avg"]) * (t[-1] - t[0])
    assert abs(q_in - q_dc) <= 1e-8 * q_dc


@pytest.mark.parametrize("engine", ENGINES)
def test_villard_doubler_resolves_through_the_series_capacitor(engine):
    """Villard doubler at V_th = 0.7: the node between the pump
    capacitor, D1 and D2 must balance against the source resistor's
    current. The KCL inference once left D2 with 110-154 unresolved
    samples and a 6.9 A error there; with the recorded stamp the node
    balances to ~1e-10 A, silently."""
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "gnd", v_dc=0.0, v_amplitude=100.0,
                              frequency=50.0, phase=0.0)
    b.add_resistor("Rs", "s", "a", 0.1)
    b.add_capacitor("C1", "a", "x", 100e-6)
    b.add_diode("D1", "gnd", "x", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D2", "x", "o", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("C2", "o", "gnd", 100e-6)
    b.add_resistor("RL", "o", "gnd", 10e3)
    kw = dict(engine="pwl", dt=1e-6) if engine == "pwl" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.1, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        i1 = np.asarray(r.i("D1"))
        i2 = np.asarray(r.i("D2"))
    i_rs = (np.asarray(r.v("s")) - np.asarray(r.v("a"))) / 0.1
    assert float(np.abs(i_rs).max()) > 5.0
    assert float(np.abs(i_rs + i1 - i2).max()) <= 1e-6 * float(
        np.abs(i_rs).max())


def test_trbdf2_rule_check_envelope_matches_the_full_read():
    """simulate()'s trbdf2 rule check reads the diode law only where a
    verdict needs it (an ON landing that is reverse-biased; the law at
    those rows and at the ON sample of the largest v_D first). That
    shortcut must give the verdicts of the full read, ``|i| <=
    max(|i[rest]|)``, for every landing set — including sets the one-row
    bound cannot settle (the largest currents themselves), which take the
    full read."""
    from pulsim import _result_views as views
    b = _bridge(0.7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.02, engine="trbdf2")
    assert r.engine_used == "trbdf2"
    st, t = views.states_as_array(r), views.times_as_array(r)
    ref = _diode_state._build(b, r, st, t)
    rng = np.random.default_rng(7)
    shortcut = full = 0
    for bid, tr_ref in ref.items():
        i_ref = np.abs(tr_ref.current)
        closed = tr_ref.closed
        top = np.argsort(np.where(closed, i_ref, -1.0))[-3:]
        cases = [(np.isin(np.arange(t.size), top), None)]
        for _ in range(4):
            cases.append((closed & (rng.random(t.size) < 0.01), rng.random(t.size) < 0.5))
        for on_land, rest in cases:
            on_land &= closed
            if rest is None:
                rest = ~on_land
            rest &= ~on_land
            tr = _diode_state._build(b, r, st, t)[bid]   # fresh: law not read yet
            got = _diode_state._on_landings_in_envelope(tr, on_land, rest, st, t)
            env = i_ref[rest].max() if rest.any() else 0.0
            np.testing.assert_array_equal(got, on_land & (i_ref <= env))
            shortcut += tr.i_law is None
            full += tr.i_law is not None
    assert shortcut > 0 and full > 0   # both the one-row bound and the full read ran


def test_diode_traces_do_not_keep_their_result_alive():
    """The traces cached on a result read its states lazily through a weak
    reference: holding the states view (whose base is the result) made a
    cycle through numpy arrays that no collection frees."""
    import gc
    import weakref
    b = _bridge(0.7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.005, engine="trbdf2")
    traces = _diode_state.diode_state_traces(b, r)
    assert traces and all(tr.i_law is None for tr in traces.values())
    tr0 = next(iter(traces.values()))
    assert np.isfinite(tr0.current).all()   # a lazy read gives the kernel's current
    ref = weakref.ref(r)
    del r, traces, tr0
    gc.collect()
    assert ref() is None


# ---------------------------------------------------------------------
# A step counted by its start row alone is time-weighted
# ---------------------------------------------------------------------

class _Times:
    def __init__(self, t):
        self.times = t


def _trace_with_times(t, i):
    """A conductance-form trace (g_on = 1, V_f = 0, stamp ON throughout) whose
    forward current is ``i`` at the sample times ``t``."""
    i = np.asarray(i, dtype=float)
    tr = _diode_state.DiodeStateTrace(branch_id=0, name="D", g_on=np.ones(i.size), g_off=1e-9,
                                      V_th=0.0, v=i, closed=np.ones(i.size, bool))
    res = _Times(np.asarray(t, dtype=float))
    tr._ref = lambda: res
    return tr


def test_a_held_residual_does_not_count_the_step_after_it():
    """boost_pfc_open_loop on pwl: the right-limit row after a turn-off holds the
    residual a located current zero leaves (5e-5 A of 25 A, falling at 6e4 A/s:
    gone in ~1 ns); the either-end rule counted the 2 us step after it."""
    # 10 A falling 1 A/us down to a 2e-5 A residual at t = 10 us, then a 2 us step
    t = [0.0, 1e-6, 10e-6, 12e-6, 14e-6]
    tr = _trace_with_times(t, [10.0, 9.0, 2e-5, 1e-12, 1e-12])   # thr = 1e-5 A
    np.testing.assert_array_equal(tr.conducting, [True, True, True, False, False])


def test_a_current_ramping_to_zero_still_counts_its_last_step():
    """The either-end rule's own case: the current falls at its incoming rate and
    reaches zero at the end of the step (hold = the whole step)."""
    t = [0.0, 1e-6, 2e-6, 3e-6]
    tr = _trace_with_times(t, [3.0, 2.0, 0.4, 1e-12])   # 1.6 A/us: holds 0.25 of the step
    np.testing.assert_array_equal(tr.conducting, [True, True, True, False])
    tr = _trace_with_times(t, [2.0, 1.0, 0.6, 1e-12])   # 0.4 A/us: holds 1.5 steps, counted
    np.testing.assert_array_equal(tr.conducting, [True, True, True, True])


def test_a_turn_off_landing_counts_its_step_whole():
    """voltage_doubler on pwl: the step ends ON the located zero (stamp ON there,
    OFF after): the engine says the diode conducted to that end."""
    t = [0.0, 50e-6, 100e-6, 100.166e-6, 150e-6]
    i = [4.7e-2, 2.4e-2, 1.8e-5, 4.8e-10, -6e-9]
    tr = _trace_with_times(t, i)
    tr.closed = np.array([True, True, True, True, False])
    tr.v = np.asarray(i)
    np.testing.assert_array_equal(tr.conducting, [True, True, True, True, False])


def _pfc_d1(engine):
    import sys
    from pathlib import Path
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(bench / "tools")]
    import v1_reader
    case = v1_reader.load(bench / "circuits/switching/boost/boost_pfc_open_loop.yaml")
    b, sfn, _ = case.build()
    kw = dict(engine=engine, t_start=case.t_start, switch_fn=sfn)
    if engine == "pwl":
        kw["dt"] = case.dt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, case.t_end, **kw)
        duty = next(e for e in p.device_loss_summary(b, r)
                    if e["name"] == "D1")["duty_conducting"]
    cond = np.asarray(_diode_state.diode_state_trace(
        b, _views_solved(r), 1, warn=False).conducting)
    return duty, int(np.sum(cond[:-1] & ~cond[1:])), case


def _views_solved(r):
    from pulsim import _result_views
    return _result_views.solved_part(r)


def test_pfc_bridge_diode_duty_matches_the_exact_engine_on_pwl():
    """Measured: pwl 0.460007 before (0.0013 above), 0.458700 after; dsed 0.458759."""
    d_pwl, n_off, case = _pfc_d1("pwl")
    d_ex, _, _ = _pfc_d1("dsed")
    T = case.t_end - case.t_start
    # half a step per turn-off: the rule's bound when the incoming fall rate holds
    assert abs(d_pwl - d_ex) <= n_off * 0.5 * case.dt / T
    # each held residual counted a whole step before: 0.0013 above, 22x the gap now
    assert abs(d_pwl - d_ex) <= 2e-4
