"""Pins the common-mode voltage of tutorial 03's flyback secondary in the cut rows.

The secondary (``sec_gnd``, ``sec_pos``, ``vout``) floats, tied to ground only by the
automatic 1 GOhm tie (or a user's weak tie). The solve of a restart-rule cut's right-limit
row used to return round-off noise in that common mode (``sec_gnd`` at about 5.4e12 V on the
event rows of ``with_event_limits``, and a voltage-sanity warning naming it); the row now
takes one exact step of the island's KCL (``step/island_cm.hpp``). The diagnosis and the cure
are in ``openspec/changes/update-3.0-follow-ups/design.md`` ("Flyback: the common-mode voltage
in the cut rows"), update-3.0-follow-ups task 7.3.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p


def _run_b(t_end, dt=1e-7, tie=None, cap=None, grounded=False, engine="pwl"):
    """Tutorial 03's flyback (docs/tutorials/03-flyback-isolated.md); returns the builder too."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    sg = "gnd" if grounded else "sec_gnd"
    b.add_transformer("T1", "vin", "sw_pri", sg, "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", sg, 47e-6)
    b.add_resistor("R_L", "vout", sg, 10.0)
    if tie is not None and not grounded:
        b.add_resistor("R_iso", "sec_gnd", "gnd", tie)
    if cap is not None and not grounded:
        b.add_capacitor("C_iso", "sec_gnd", "gnd", cap)
    pwm = p.make_pwm_switch_fn(100e3, 0.40, b.switch_index_of("Q1"), b.graph.num_switches)
    kw = {"dt": dt} if engine == "pwl" else {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=t_end, engine=engine, switch_fn=pwm, **kw)
    return b, res, [str(x.message) for x in w]


def _run(t_end, dt=1e-7, tie=None, **kw):
    _, res, msgs = _run_b(t_end, dt=dt, tie=tie, **kw)
    return res, msgs


@pytest.mark.parametrize("dt, tie", [(1e-7, None), (1e-7, 1e6), (5e-8, None)],
                         ids=["tutorial", "tie_1MOhm", "dt_5e-8"])
def test_flyback_cut_rows_keep_the_common_mode(dt, tie):
    res, _ = _run(2e-3, dt=dt, tie=tie)
    view = p.with_event_limits(res)
    sg = np.asarray(view.v("sec_gnd"))
    assert np.abs(sg).max() <= 1.0
    assert np.abs(np.asarray(view.v("vout"))).max() <= 12.0
    # sec_pos is bounded through its differential (with |sec_gnd| <= 1 V above): that reaches
    # -22.8 V on the grid while Q1 conducts (the reflected input) and at most -145.3 V on
    # three of Dout's turn-off rows in 2 ms (58.0 V at dt = 5e-8; its residual current
    # through g_off, the same before and after the common-mode cure), so 12 V was no bound
    sp = np.asarray(view.v("sec_pos"))
    assert np.abs(sp - sg).max() <= 200.0


def test_flyback_no_warning_names_sec_gnd():
    _, msgs = _run(2e-3)
    bad = [m for m in msgs if "sec_gnd reached" in m]
    assert not bad, bad[0][:300]


def test_flyback_output_voltage():
    res, _ = _run(10e-3)
    t = np.asarray(res.times)
    d = np.asarray(res.v("vout")) - np.asarray(res.v("sec_gnd"))
    m = t >= 5e-3
    v_o = np.trapezoid(d[m], t[m]) / (t[m][-1] - t[m][0])
    assert v_o == pytest.approx(10.4116, rel=1e-4)


def test_flyback_cut_rows_carry_an_injected_common_mode():
    """A current drawn out of the secondary (b_extra_fn) sets its common mode through the tie:
    1 uA out of ``sec_gnd`` over a 1 MOhm tie holds it at -1 V, on the cut rows too (the
    island's KCL step counts the injection)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw_pri", "sec_gnd", "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", "sec_gnd", 47e-6)
    b.add_resistor("R_L", "vout", "sec_gnd", 10.0)
    b.add_resistor("R_iso", "sec_gnd", "gnd", 1e6)
    n, k = b.pool.state_size(b.graph), b.node_id_of("sec_gnd")
    inj = [0.0] * n
    inj[k] = 1e-6

    pwm = p.make_pwm_switch_fn(100e3, 0.40, b.switch_index_of("Q1"), b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end=2e-4, dt=1e-7, switch_fn=pwm, b_extra_fn=lambda _t: inj)
    view = p.with_event_limits(res)
    assert len(view.times) > len(res.times)   # the cut rows are there
    # (row 0 is the zero start the run was given)
    assert np.abs(np.asarray(view.v("sec_gnd"))[1:] + 1.0).max() <= 0.1


def test_flyback_preserves_grid_sw_pri_cuts_and_losses():
    """Against the same flyback with its secondary grounded: the differential output, the
    cut rows of ``sw_pri``, the cut records and the loss summary agree."""
    b_flt, res, _ = _run_b(2e-3, dt=1e-7, tie=1e6)
    b_gnd, gref, _ = _run_b(2e-3, dt=1e-7, grounded=True)

    assert np.abs(np.asarray(res.v("sec_gnd"))).max() <= 1e-3
    dv_flt = np.asarray(res.v("vout")) - np.asarray(res.v("sec_gnd"))
    dv_gnd = np.asarray(gref.v("vout"))
    assert np.max(np.abs(dv_flt - dv_gnd)) <= 1e-5

    view = p.with_event_limits(res)
    gview = p.with_event_limits(gref)
    sw_flt = np.asarray(view.v("sw_pri"))
    sw_gnd = np.asarray(gview.v("sw_pri"))
    assert np.median(np.abs(sw_flt[np.abs(sw_flt) > 1e6])) == pytest.approx(
        np.median(np.abs(sw_gnd[np.abs(sw_gnd) > 1e6])), rel=1e-5)
    recs_flt = [r for r in res.reinit_records if r.kind == "cut_set"]
    recs_gnd = [r for r in gref.reinit_records if r.kind == "cut_set"]
    assert len(recs_flt) == len(recs_gnd) == 200
    assert recs_flt[0].lambda_ == pytest.approx(recs_gnd[0].lambda_, rel=1e-6)
    assert recs_flt[0].dW == pytest.approx(recs_gnd[0].dW, rel=1e-6)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s_flt = {e["name"]: e for e in p.device_loss_summary(b_flt, res)}
        s_gnd = {e["name"]: e for e in p.device_loss_summary(b_gnd, gref)}
    assert s_flt["Dout"]["i_peak"] == pytest.approx(s_gnd["Dout"]["i_peak"], rel=1e-4)
    assert s_flt["Dout"]["P_avg"] == pytest.approx(s_gnd["Dout"]["P_avg"], rel=1e-4)
    assert s_flt["R_iso"]["i_peak"] <= 1e-7


@pytest.mark.parametrize("kw", [{"cap": 100e-12}, {"tie": 1.0}], ids=["cap_100pF", "tie_1Ohm"])
def test_flyback_non_floating_controls_remain_clean(kw):
    res, msgs = _run(2e-3, dt=1e-7, **kw)
    view = p.with_event_limits(res)
    assert np.abs(np.asarray(view.v("sec_gnd"))).max() <= 1e-3
    assert np.abs(np.asarray(view.v("vout"))).max() <= 12.0
    assert not [m for m in msgs if "sec_gnd reached" in m or "sec_pos reached" in m]


@pytest.mark.parametrize("tie", [None, 1e6], ids=["auto_1G", "tie_1MOhm"])
def test_flyback_trbdf2_keeps_secondary_common_mode(tie):
    res, msgs = _run(5e-4, tie=tie, engine="trbdf2")
    view = p.with_event_limits(res)
    assert np.abs(np.asarray(res.v("sec_gnd"))).max() <= 1e-6
    assert np.abs(np.asarray(view.v("sec_gnd"))).max() <= 1e-3
    assert np.abs(np.asarray(view.v("vout"))).max() <= 12.0
    assert not [m for m in msgs if "sec_gnd reached" in m or "sec_pos reached" in m]


_TIES = {"two_equal": {"sec_gnd": 1e6, "sec_pos": 1e6},
         "three_unequal": {"sec_gnd": 1e6, "sec_pos": 2e6, "vout": 5e5}}


def _run_ties(ties, engine):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw_pri", "sec_gnd", "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", "sec_gnd", 47e-6)
    b.add_resistor("R_L", "vout", "sec_gnd", 10.0)
    for i, (node, r) in enumerate(ties.items()):
        b.add_resistor(f"R_tie{i}", node, "gnd", r)
    pwm = p.make_pwm_switch_fn(100e3, 0.40, b.switch_index_of("Q1"), b.graph.num_switches)
    kw = {"dt": 1e-7} if engine == "pwl" else {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=2e-3, engine=engine, switch_fn=pwm, **kw)
    return p.with_event_limits(res), [str(x.message) for x in w]


def _right_limit_rows(view):
    t = np.asarray(view.times)
    return np.nonzero(t[1:] == np.nextafter(t[:-1], np.inf))[0] + 1


@pytest.mark.parametrize("case", list(_TIES))
def test_flyback_secondary_with_several_ties_keeps_its_common_mode(case):
    """A tie from the node the winding alone brings into the island (``sec_pos``) made the
    common-mode correction refuse the island: the fixed engine's cut rows read sec_gnd 3912 V off
    (two 1 MOhm ties; 5.5e4 V with three unequal ties). The only path out of the secondary is its
    ties, so on every row sum(v_k / R_k) = 0 (closed form); expressed in volts across the first
    tie. Bound 1e-3 V: the grid rows meet it to 1.4e-4 V (their integration error). The node
    values themselves are graded against dsed in the next test."""
    ties = _TIES[case]
    view, msgs = _run_ties(ties, "pwl")
    r0 = next(iter(ties.values()))
    kcl = sum(np.asarray(view.v(n)) * (r0 / r) for n, r in ties.items())
    assert len(_right_limit_rows(view)) > 100
    assert np.abs(kcl).max() <= 1e-3
    assert not [m for m in msgs if "sec_gnd reached" in m or "sec_pos reached" in m]


@pytest.mark.parametrize("case", list(_TIES))
def test_flyback_several_ties_cut_rows_match_dsed(case):
    """The fixed engine's right-limit rows at the switch edges against dsed's (the exact
    engine) at the same instants: within 0.1 V on each secondary node (measured 0.021 V with two
    ties, 0.044 V with three; the differential's own error on those rows), 3912 V before."""
    ties = _TIES[case]
    pv, _ = _run_ties(ties, "pwl")
    dv, _ = _run_ties(ties, "dsed")
    pr, dr = _right_limit_rows(pv), _right_limit_rows(dv)
    tp, td = np.asarray(pv.times)[pr], np.asarray(dv.times)[dr]
    j = np.clip(np.searchsorted(td, tp), 0, len(td) - 1)
    m = np.abs(td[j] - tp) < 1e-12
    assert m.sum() > 100
    for n in ("sec_gnd", "sec_pos", "vout"):
        a = np.asarray(pv.v(n))[pr][m]
        e = np.asarray(dv.v(n))[dr][j[m]]
        assert np.abs(a - e).max() <= 0.1, n


def _inductor_island(L, Rq):
    """2 mF between p and n charged to 100 V, 1 MOhm from each to ground; an inductor from p to
    q, 1 MOhm from q to ground (q is held only through the inductor) and optionally Rq from q to
    n; a pulse edge elsewhere at 2 us - 3 ps opens the cut rows."""
    b = p.CircuitBuilder()
    b.add_capacitor("Ci", "p", "n", 2e-3, 100.0)
    b.add_resistor("Rp", "p", "gnd", 1e6)
    b.add_resistor("Rn", "n", "gnd", 1e6)
    b.add_inductor("Li", "p", "q", L)
    if Rq is not None:
        b.add_resistor("Rq", "q", "n", Rq)
    b.add_resistor("Rg", "q", "gnd", 1e6)
    b.add_pulse_voltage_source("Vp", "u", "gnd", 0.0, 10.0, t_start=2e-6 - 3e-12, pulse_width=1.0)
    b.add_resistor("Ru", "u", "w", 10.0)
    b.add_capacitor("Cw", "w", "gnd", 1e-7)
    return b


@pytest.mark.parametrize("L, Rq", [(1.0, None), (1e-3, None), (1e-3, 1e3)],
                         ids=["1H_alone", "1mH_alone", "1mH_Rq"])
def test_cut_rows_of_an_island_with_a_tie_from_its_inductor_node(L, Rq):
    """The island was refused (a resistor leaves it from q, which only the inductor brings in):
    its cut rows read p and n 0.26-0.38 V off dsed. Review: a uniform shift moved q with the
    island (q 0.218 V off with 1 H, 0.0086 V before). On the cut rows the inductor's current is
    held, so q follows the island by g_in / (g_in + g_out) of its shift: 0 when only the
    inductor joins it, about 1 with 1 kOhm into the island. Measured now at most 0.0139 V (q,
    with Rq; p and n 0.0069 V), q unchanged where only the inductor joins it. Bound 0.05 V on
    every node of every cut row (dsed on a 1 ns grid, read at the row's instant): below each
    failure above by 4x or more."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(_inductor_island(L, Rq), t_end=4e-6, engine="dsed", dt=1e-9)
        r = p.simulate(_inductor_island(L, Rq), t_end=4e-6, dt=1e-7)
    view = p.with_event_limits(r)
    rl = _right_limit_rows(view)
    assert len(rl) >= 1
    t, te = np.asarray(view.times)[rl], np.asarray(ex.times)
    for n in ("p", "n", "q"):
        e = np.interp(t, te, np.asarray(ex.v(n)))
        assert np.abs(np.asarray(view.v(n))[rl] - e).max() <= 0.05, n
