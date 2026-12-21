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
from unittest import mock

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
    k_flt, k_gnd = _right_limit_rows(view), _right_limit_rows(gview)
    assert len(k_flt) == len(k_gnd) > 400
    assert np.abs(np.asarray(view.times)[k_flt] - np.asarray(gview.times)[k_gnd]).max() <= 1e-12
    sw_flt = np.asarray(view.v("sw_pri"))[k_flt]
    sw_gnd = np.asarray(gview.v("sw_pri"))[k_gnd]
    # the turn-off rows are the state after the leakage collapse now (34.1 V at most; they
    # read i·R_off, 2.4e8..1.7e9 V, before): the same on both, to the differential's 1e-5 V
    assert np.abs(sw_flt - sw_gnd).max() <= 1e-5
    assert np.abs(sw_flt).max() < 40.0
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
    # 1e-6 V, or at a probe-sized step h eps·(2 L_s/h)·max|i(Dout)| (5.8e-5 V at 5e-15 s):
    # an envelope, not a derivation. What it covers is the weak-tie island's common-mode
    # round-off on turn-off rows at 5e-15 s, which the full refinement of a weakly held
    # mask (sw_pri held by 1e-9 S leaks) enlarges: measured 2026-12-17 by tie 1 kOhm
    # 1.4e-17 V, 1 MOhm 9.5e-7 V, 1 GOhm (auto) 1.9e-6 V, 1 TOhm 6e-8 V; 5.8e-11 V
    # (auto) with only the trapezoidal solves refined. Not monotone in the tie, so no
    # r/G_tie bound is claimed (review 2026-12-17h, item C: open).
    t = np.asarray(res.times)
    sg = np.abs(np.asarray(res.v("sec_gnd")))[1:]
    h = np.diff(t)
    i_max = float(np.abs(np.asarray(res.i("Dout"))).max())
    bound = np.maximum(1e-6, np.finfo(float).eps * 2 * 200e-6 / np.where(h > 0, h, np.inf) * i_max)
    assert np.all(sg <= bound)
    assert np.abs(np.asarray(view.v("sec_gnd"))).max() <= 1e-3
    assert np.abs(np.asarray(view.v("vout"))).max() <= 12.0
    assert not [m for m in msgs if "sec_gnd reached" in m or "sec_pos reached" in m]


_TIES = {"two_equal": {"sec_gnd": 1e6, "sec_pos": 1e6},
         "three_unequal": {"sec_gnd": 1e6, "sec_pos": 2e6, "vout": 5e5}}


def _run_ties(ties, engine, dt=None, ks=None, t_end=2e-3, r_load=10.0, duty=0.40, **opts):
    """ks: an ulp draw, 1 + k·2.2e-16 on Cout, R_L and each tie in turn (pulsim_wt/tools/
    fuzzplug.py's perturbation, written out)."""
    f = iter([1.0 + k * 2.2e-16 for k in ks] if ks else [])
    g = lambda: next(f, 1.0)  # noqa: E731
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw_pri", "sec_gnd", "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", "sec_gnd", 47e-6 * g())
    b.add_resistor("R_L", "vout", "sec_gnd", r_load * g())
    for i, (node, r) in enumerate(ties.items()):
        b.add_resistor(f"R_tie{i}", node, "gnd", r * g())
    pwm = p.make_pwm_switch_fn(100e3, duty, b.switch_index_of("Q1"), b.graph.num_switches)
    kw = {"dt": 1e-7} if engine == "pwl" else {} if dt is None else {"dt": dt}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=t_end, engine=engine, switch_fn=pwm, **kw, **opts)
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


def _matched_edge_rows(ties):
    """pwl's and dsed's right-limit rows at the same instants, as {node: (pwl, dsed)} arrays."""
    pv, _ = _run_ties(ties, "pwl")
    dv, _ = _run_ties(ties, "dsed")
    pr, dr = _right_limit_rows(pv), _right_limit_rows(dv)
    tp, td = np.asarray(pv.times)[pr], np.asarray(dv.times)[dr]
    j = np.clip(np.searchsorted(td, tp), 0, len(td) - 1)
    m = np.abs(td[j] - tp) < 1e-12
    assert m.sum() > 100
    return {n: (np.asarray(pv.v(n))[pr][m], np.asarray(dv.v(n))[dr][j[m]])
            for n in ("sec_gnd", "sec_pos", "vout")}


def _same_mode(rows):
    """Rows on which both engines hold the same secondary winding voltage (within 1 V).

    At a turn-off that cuts the leakage inductance, dsed's row is the state after the 2e-14 s
    leakage mode (output diode ON). The fixed engine's row held the inductor currents and, on
    some edges decided at round-off, had the diode OFF (33 V apart); it is the state after the
    collapse now (the test after the next one), so every matched row is in the same mode."""
    wp = rows["sec_pos"][0] - rows["sec_gnd"][0]
    we = rows["sec_pos"][1] - rows["sec_gnd"][1]
    return np.abs(wp - we) < 1.0


@pytest.mark.parametrize("case", list(_TIES))
def test_flyback_several_ties_cut_rows_match_dsed(case):
    """The fixed engine's right-limit rows at the switch edges against dsed's (the exact
    engine) at the same instants: within 0.1 V on each secondary node (measured 0.021 V with two
    ties, 0.044 V with three; the differential's own error on those rows), 3912 V before.
    Every matched row is in the same mode as dsed's (see ``_same_mode``; the turn-off rows had
    the diode OFF on some edges before), at least 200 rows."""
    rows = _matched_edge_rows(_TIES[case])
    same = _same_mode(rows)
    assert same.sum() >= 200 and same.all(), (same.sum(), same.size)
    for n, (a, e) in rows.items():
        assert np.abs(a - e)[same].max() <= 0.1, n


@pytest.mark.parametrize("ties", [None, {"sec_gnd": 1e6}, _TIES["two_equal"], _TIES["three_unequal"]],
                         ids=["grounded", "one_tie", "two_equal", "three_unequal"])
def test_flyback_turn_off_cut_rows_are_after_the_leakage_collapse(ties):
    """A turn-off cuts the leakage inductance (k = 0.95): a fast mode, tau = L_leak*g_off ~ 1e-14
    s, collapses into the record (`cut_set`). The cut row held the inductor currents (the model's
    own t+): v(sw_pri) = i*R_off, 2.4e8..1.7e9 V, the output diode still OFF (-22.8 V) on all 200
    edges with a grounded secondary, on 151 of 199 with one tie, and with three ties a row on 26
    of 200 edges only (174 counted fallbacks; round-off decided which). dsed's row is the state
    after the collapse, diode ON. A conductance-form jump on a mode below the row's own eps now
    gives the row after the collapse (x0 + J, the regular part's start): every turn-off edge has
    its row, diode ON, within 7.7e-5 V of dsed's row at the same instant on sw_pri, sec_pos and
    vout (measured; the two engines' trajectories differ by that much there). Bound 1e-3 V."""
    if ties is None:
        _, res, _ = _run_b(2e-3, dt=1e-7, grounded=True)
        _, ex, _ = _run_b(2e-3, dt=1e-7, grounded=True, engine="dsed")
        view, dview = p.with_event_limits(res), p.with_event_limits(ex)
    else:
        view, _ = _run_ties(ties, "pwl")
        dview, _ = _run_ties(ties, "dsed")
    k, kd = _right_limit_rows(view), _right_limit_rows(dview)
    t, td = np.asarray(view.times), np.asarray(dview.times)
    t_off = np.arange(200) * 1e-5 + 0.4e-5     # 100 kHz, D = 0.4
    on_edge = [k[np.abs(t[k] - x) < 1e-9] for x in t_off]
    assert all(len(e) == 1 for e in on_edge), sum(len(e) == 0 for e in on_edge)
    rows = np.array([e[0] for e in on_edge])
    j = kd[np.clip(np.searchsorted(td[kd], t[rows]), 0, len(kd) - 1)]
    assert np.abs(td[j] - t[rows]).max() < 1e-12
    for n in ("sw_pri", "sec_pos", "vout"):
        assert np.abs(np.asarray(view.v(n))[rows] - np.asarray(dview.v(n))[j]).max() <= 1e-3, n
    vd = (np.asarray(view.v("sec_pos")) - np.asarray(view.v("vout")))[rows]
    assert vd.min() > -1.0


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
    failure above by 4x or more; plus what the row inherits. The regular steps leave this
    island's common mode to round-off (the 'not corrected' warning, docs/known-limitations.md):
    about u·C/(h·g_ties)·V, 18.8 V on the 3 ps step before the 2 us row on one value draw at a
    few ulps. Over that step it moves the winding's current by δv·h/L, which the cut row holds
    (h cancels): q = i·Rg inherits u·C·V·Rg/(L·g_ties) per ulp, 0.02 V at 1 mH (measured
    0.0563 V on q, 0.028 V on p and n, over 40 draws), 2e-5 V at 1 H. Allowance: q's error on
    the stored row at the same instant, which carries it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(_inductor_island(L, Rq), t_end=4e-6, engine="dsed", dt=1e-9)
        r = p.simulate(_inductor_island(L, Rq), t_end=4e-6, dt=1e-7)
    view = p.with_event_limits(r)
    rl = _right_limit_rows(view)
    assert len(rl) >= 1
    t, te = np.asarray(view.times)[rl], np.asarray(ex.times)
    q = np.asarray(view.v("q"))
    held = np.abs(q[rl - 1] - np.interp(t, te, np.asarray(ex.v("q"))))   # the stored row's, same instant
    assert held.max() <= 0.1   # the inherited error itself: 0.056 V measured at 1 mH (40 draws)
    for n in ("p", "n", "q"):
        e = np.interp(t, te, np.asarray(ex.v(n)))
        assert (np.abs(np.asarray(view.v(n))[rl] - e) - held).max() <= 0.05, n


def _edge(b):
    b.add_pulse_voltage_source("Vp", "u", "gnd", 0.0, 10.0, t_start=2e-6 - 3e-12, pulse_width=1.0)
    b.add_resistor("Ru", "u", "w", 10.0)
    b.add_capacitor("Cw", "w", "gnd", 1e-7)


def _core(b, s="", tie=1e6):
    b.add_capacitor("Ci" + s, "p" + s, "n" + s, 2e-3, 100.0)
    if tie is not None:
        b.add_resistor("Rp" + s, "p" + s, "gnd", tie)
        b.add_resistor("Rn" + s, "n" + s, "gnd", tie)


def _chain(tie):
    """q (through L1 from p) and r (through L2 from n), joined by 1 kOhm, each tied to ground."""
    b = p.CircuitBuilder()
    _core(b, tie=tie)
    b.add_inductor("L1", "p", "q", 1.0)
    b.add_inductor("L2", "n", "r", 1.0)
    b.add_resistor("Rqr", "q", "r", 1e3)
    b.add_resistor("Rg", "q", "gnd", tie)
    b.add_resistor("Rr", "r", "gnd", tie)
    _edge(b)
    return b


def _middle(tie):
    """p -L1- m -1 kOhm- q -L2- n: m and q only the windings bring in, a tie on q alone."""
    b = p.CircuitBuilder()
    _core(b, tie=tie)
    b.add_inductor("L1", "p", "m", 1.0)
    b.add_resistor("Rmq", "m", "q", 1e3)
    b.add_inductor("L2", "q", "n", 1.0)
    b.add_resistor("Rg", "q", "gnd", tie)
    _edge(b)
    return b


def _cut_row_errors(mk, nodes, dt=1e-7):
    """Per node: the largest error of the pwl cut rows against dsed (1 ns grid, read at the row's
    instant), and the rows' times."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.simulate(mk(), t_end=4e-6, engine="dsed", dt=1e-9)
        r = p.simulate(mk(), t_end=4e-6, dt=dt)
    view = p.with_event_limits(r)
    rl = _right_limit_rows(view)
    t, te = np.asarray(view.times)[rl], np.asarray(ex.times)
    return {n: float(np.abs(np.asarray(view.v(n))[rl] - np.interp(t, te, np.asarray(ex.v(n)))).max(initial=0.0))
            for n in nodes}, t


@pytest.mark.parametrize("mk, tie", [(_chain, 1e6), (_chain, 1e9), (_middle, 1e6)],
                         ids=["chain_1M", "chain_1G", "middle_1M"])
def test_winding_only_nodes_joined_to_each_other_keep_their_cut_rows(mk, tie):
    """Review (2026-12-09): a weight g_in / (g_in + g_out) per loose node assumed every neighbour
    in the island moves with it, so a resistor between two winding-only nodes moved nodes that
    were right: chain q, r 2.9e-5 -> 0.0448 V (1 MOhm ties) and 4.8e-19 -> 3.2e-3 V (1 GOhm),
    middle m, q 2e-5 -> 0.090 V. The weights now solve every winding-only node's own KCL
    together. Measured now: at most 2.9e-5 V on every node (p and n were 0.0896 / 0.135 V off
    before the correction). Bound 1e-3 V on each node: below every failure above by 3x or more."""
    nodes = ("p", "n", "q", "r") if mk is _chain else ("p", "n", "m", "q")
    err, t = _cut_row_errors(lambda: mk(tie), nodes)
    assert len(t) >= 1
    for n in nodes:
        assert err[n] <= 1e-3, (n, err)


def test_a_resistor_into_a_second_island_from_a_winding_only_node_is_refused():
    """Review: a resistor from a loose node into a second corrected island moved its far end
    with that island's shift, which the weight did not see (pa, na 0.399 -> 0.577 V off). That
    case is refused again, as before the weights: no shift, and the run's note names it."""
    def mk():
        b = p.CircuitBuilder()
        _core(b, "a")
        _core(b, "b")
        b.add_inductor("La", "pa", "qa", 1.0)
        b.add_resistor("Rga", "qa", "gnd", 1e6)
        b.add_inductor("Lb", "pb", "qb", 1.0)
        b.add_resistor("Rgb", "qb", "gnd", 1e6)
        b.add_resistor("Rqb", "qb", "nb", 1e3)
        b.add_resistor("Rab", "qa", "qb", 1e3)
        _edge(b)
        return b
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        p.simulate(mk(), t_end=4e-6, dt=1e-7)
    notes = [str(w.message) for w in wl if "floating capacitor island" in str(w.message)]
    assert any("'Rab'" in s and "pa" in s and "pb" in s for s in notes), notes


def _two_islands(a_kind, with_a=True):
    """Island B: an ordinary loose-node island (p, n tied, q through Lb tied to ground). Island
    A beside it (no resistor between them) that cannot be shifted:
    'unheld': a chain whose core has no tie (p, n reach ground only through L1, L2: the cut
    row leaves both inductor currents unpinned, a balanced set);
    'singular': q reaches its core only through a diode with g_off = 0 that is OFF, so its
    weight and the island's shift equation are 0."""
    b = p.CircuitBuilder()
    if with_a and a_kind == "unheld":
        _core(b, "a", tie=None)
        b.add_inductor("L1", "pa", "qa", 1.0)
        b.add_inductor("L2", "na", "ra", 1.0)
        b.add_resistor("Rqr", "qa", "ra", 1e3)
        b.add_resistor("Rq", "qa", "gnd", 1e6)
        b.add_resistor("Rr", "ra", "gnd", 1e6)
    elif with_a:
        _core(b, "a", tie=None)
        b.add_inductor("La", "pa", "qa", 1.0)
        b.add_resistor("Rga", "qa", "gnd", 1e6)
        b.add_diode("Da", "na", "qa", 1e3, 0.0)
    _core(b, "b")
    b.add_inductor("Lb", "pb", "qb", 1.0)
    b.add_resistor("Rgb", "qb", "gnd", 1e6)
    _edge(b)
    return b


@pytest.mark.parametrize("a_kind", ["unheld", "singular"])
def test_an_island_that_cannot_be_shifted_costs_only_itself(a_kind):
    """Review: one solve over every island's shift returned with no shift for any island when
    one island's equation was singular; an inductor at a winding-only node that the cut row
    leaves unpinned breaks the weight's premise (its current held). Each resistor-joined group of
    islands is solved on its own now and such a group is left as it was (not shifted). Measured:
    B's cut rows read 0.0135 V (unheld A beside it) and 0.0896 V (singular A) off dsed when
    A stopped B's correction, 0.0043 V with or without A now. Graded on B's closed form: only
    its three 1 MOhm ties leave it, so on every row v(pb) + v(nb) + v(qb) = 0. B's cut rows meet
    it to 1e-14 V with or without A; before the correction they read 0.036 V (beside an unheld
    A) to 0.71 V. Bound 1e-6 V. (B's error against dsed is not compared between two runs: it is
    mostly what the regular steps leave of B's common mode, round-off, 0.0043 or 0.0085 V by
    the value draw.) A row not published must be a counted fallback: beside the unheld A the
    edge row's solve still stops short on a few value draws at a few ulps (6 of 61 fuzzed
    draws with the unheld A, 4 with the singular one; 16 of 61 with the unheld A before the
    stalled-pin floor; see the test below)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_two_islands(a_kind), t_end=4e-6, dt=1e-7)
    view = p.with_event_limits(r)
    rl = _right_limit_rows(view)
    assert len(rl) >= 1 or r.n_right_limit_fallbacks >= 1, (len(rl), r.n_right_limit_fallbacks)
    kcl = sum(np.asarray(view.v(n)) for n in ("pb", "nb", "qb"))[rl]
    assert np.abs(kcl).max(initial=0.0) <= 1e-6, kcl


def test_the_edge_row_beside_an_unheld_island_is_published_or_counted(monkeypatch):
    """The ε row's pins were tested to 1e-9 of the largest winding current only. Beside the
    unheld island, island B's winding Lb (3.2e-5 A) sits behind 1 MOhm ties next to C/ε = 7e7 S
    rows: the solve's forward error there is 0.1-0.6 V on B's nodes, 3e-12..1.7e-11 A on Lb
    through ε/L (the refinement step's own correction), so its pin passed or not by a few ulps
    in the values (here Cia 1 - 1.7e-15, Rqr 1 - 1.1e-15, ...): no 2 us edge row (nor start
    row), n_right_limit_fallbacks 1, on 11 of 40 draws (3.0.1 too). A residual within that
    measured error now counts as converged once the passes stall (no 2x gain over the
    Anderson depth): the row on this draw. Over 61 draws of the next test's circuit at up to
    8 ulps (seeded here) 4 still drop it; on another stream of draws 6 of 61
    (16 there before): the unheld core's two winding currents meet its KCL only to
    ~1e-6 there and their pins diverge (docs/known-limitations.md). Every dropped row is
    counted."""
    vals = dict(Cia=0.0019999999999999966, Rqr=999.9999999999989, Rq=1000000.0000000009,
                Rr=1000000.0000000002, Cib=0.0020000000000000035, Rpb=1000000.0000000009,
                Rnb=1000000.0000000012, Rgb=999999.9999999983, Ru=9.999999999999993,
                Cw=1.0000000000000006e-07)
    b = p.CircuitBuilder()
    b.add_capacitor("Cia", "pa", "na", vals["Cia"], 100.0)
    b.add_inductor("L1", "pa", "qa", 1.0)
    b.add_inductor("L2", "na", "ra", 1.0)
    for n, a, c in (("Rqr", "qa", "ra"), ("Rq", "qa", "gnd"), ("Rr", "ra", "gnd")):
        b.add_resistor(n, a, c, vals[n])
    b.add_capacitor("Cib", "pb", "nb", vals["Cib"], 100.0)
    for n, a in (("Rpb", "pb"), ("Rnb", "nb")):
        b.add_resistor(n, a, "gnd", vals[n])
    b.add_inductor("Lb", "pb", "qb", 1.0)
    b.add_resistor("Rgb", "qb", "gnd", vals["Rgb"])
    b.add_pulse_voltage_source("Vp", "u", "gnd", 0.0, 10.0, t_start=2e-6 - 3e-12, pulse_width=1.0)
    b.add_resistor("Ru", "u", "w", vals["Ru"])
    b.add_capacitor("Cw", "w", "gnd", vals["Cw"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=4e-6, dt=1e-7)
    t = np.asarray(p.with_event_limits(r).times)[_right_limit_rows(p.with_event_limits(r))]
    # this draw publishes it (Mac); another platform's round-off is another draw
    assert np.any(np.abs(t - 2e-6) < 1e-11) or r.n_right_limit_fallbacks >= 1
    rng = np.random.default_rng(0)
    for meth in ("add_resistor", "add_capacitor"):   # each value moved by up to 8 ulps
        orig = getattr(p.CircuitBuilder, meth)

        def drawn(self, *a, _o=orig, **kw):
            a = list(a)
            a[3] = a[3] * (1.0 + int(rng.integers(-8, 9)) * 2.2e-16)
            return _o(self, *a, **kw)
        monkeypatch.setattr(p.CircuitBuilder, meth, drawn)
    for _ in range(61):   # (4 of 61 drop it, measured; not bounded: under the fuzz plugin's
        # own extra ulps 13 of 61, so a count does not separate from the 16 before)
        b = _two_islands("unheld")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, t_end=4e-6, dt=1e-7)
        v = p.with_event_limits(r)
        has = any(v.times[i] > 1e-6 for i in _right_limit_rows(v))
        assert has or r.n_right_limit_fallbacks >= 1


def test_a_changed_resistor_inside_the_island_reaches_the_weights():
    """Review: the weights were computed once, at the first cut row, from the resistors and
    diodes then; a step hook that changed one inside the island left them stale. They are read
    at each row now. Rq (q to n, inside the island) goes 1 -> 10 MOhm at 1 us (refactor_parametric);
    L = 1 MH keeps the inductor current near 0, so dsed with 10 MOhm from the start is the
    reference for the 2 us edge row. Measured: 2e-5 V on every node (0.0188 V on p and n before
    the correction; the 1 MOhm weight, 0.5 for 0.09, would move q by about 0.4 of the island's
    shift). Bound 1e-3 V."""
    def mk(rq):
        b = p.CircuitBuilder()
        _core(b)
        b.add_inductor("Li", "p", "q", 1e6)
        b.add_resistor("Rq", "q", "n", rq)
        b.add_resistor("Rg", "q", "gnd", 1e6)
        _edge(b)
        return b
    b = mk(1e6)
    rid = b.branch_id_of("Rq")

    def hook(cache):
        done = []

        def obs(t, _x):
            if not done and t >= 1e-6 - 1e-12:
                cache.refactor_parametric(rid, 1e7)
                done.append(t)
        return obs, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=4e-6, dt=1e-7, on_cache=hook)
        ex = p.simulate(mk(1e7), t_end=4e-6, engine="dsed", dt=1e-9)
    view = p.with_event_limits(r)
    rl = [k for k in _right_limit_rows(view) if view.times[k] > 1e-6]
    assert len(rl) >= 1
    t, te = np.asarray(view.times)[rl], np.asarray(ex.times)
    for n in ("p", "n", "q"):
        e = np.interp(t, te, np.asarray(ex.v(n)))
        assert np.abs(np.asarray(view.v(n))[rl] - e).max() <= 1e-3, n


def _diode_flip(anode_n, L=1.0, amp=1000.0, rd=1e5, gd=1e3, two=False):
    """A diode from a winding-only node q into the island (n) that the edge drives forward (or
    reverse) at the cut row itself, through Rd into p. two: and Dr (q -> n, V_th = 2000 V)."""
    def mk():
        b = p.CircuitBuilder()
        _core(b)
        b.add_inductor("Li", "p", "q", L)
        b.add_resistor("Rg", "q", "gnd", 1e6)
        if anode_n:
            b.add_diode("Dq", "n", "q", gd, 1e-9)
        else:
            b.add_diode("Dq", "q", "n", gd, 1e-9)
        if two:
            b.add_diode("Dr", "q", "n", gd, 1e-9, V_th=2000.0)
        b.add_pulse_voltage_source("Vp", "u", "gnd", 0.0, amp, t_start=2e-6 - 3e-12, pulse_width=1.0)
        b.add_resistor("Rd", "u", "p", rd)
        return b
    return mk


@pytest.mark.parametrize("kw", [dict(anode_n=True), dict(anode_n=False, amp=-1000.0),
                                dict(anode_n=True, L=1e-3), dict(anode_n=True, rd=1e3),
                                dict(anode_n=False, L=1e-3, amp=-1000.0), dict(anode_n=True, gd=1.0)],
                         ids=["on", "off", "on_1mH", "on_rd1k", "off_1mH", "on_g1"])
def test_a_diode_the_shift_turns_on_is_on_in_the_cut_row(kw):
    """Review (2026-12-09): the row's mode was decided on the round-off common mode, so the
    shift left Dq OFF with 732 V forward on it (on_1mH: p read 840.96 V for 784.615 V, q 8.52 V
    for 684.615 V). Such a diode is now flipped in the row's mode, its nodes moved onto their
    KCL in it, and the island shifted again. Reference: dsed's own right limit at the edge.
    Measured now: every case within 1e-4 V. Bound 1e-3 V. Still open: an ON diode carrying a
    reverse current below g_on times the 1e-6-of-the-voltages band (two=True, -1000 V: Dq ON at
    -8.6e-4 A, q -853.85 V for 6.03 V; the engine's tighter band flipped the flyback's diode).
    Also open: on_1mH drops the edge row on a few value draws at a few ulps (the ε row's mode
    re-decision cycles on Dq past its 4 rounds, also before this change, at 3feccddf); such a row must be a counted
    fallback, and every published row is graded."""
    mk = _diode_flip(**kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex = p.with_event_limits(p.simulate(mk(), t_end=4e-6, engine="dsed", dt=1e-9))
        r = p.simulate(mk(), t_end=4e-6, dt=1e-7)
    te = np.asarray(ex.times)
    k = int(np.argmax(te > 2e-6 - 3e-12 - 1e-13))
    k = k + 1 if te[k + 1] - te[k] < 1e-12 else k   # dsed's right limit at the edge
    view = p.with_event_limits(r)
    rl = [i for i in _right_limit_rows(view) if view.times[i] > 1e-6]   # the edge's
    assert len(rl) >= 1 or r.n_right_limit_fallbacks >= 1
    for n in ("p", "n", "q") if rl else ():
        a, e = float(np.asarray(view.v(n))[rl][-1]), float(np.asarray(ex.v(n))[k])
        assert abs(a - e) <= 1e-3, (n, a, e)


@pytest.mark.parametrize("rqn", [None, 1e4], ids=["q_tied", "q_joined"])
def test_a_changed_resistor_between_the_island_and_ground_is_shifted_with_its_new_value(rqn):
    """Review (2026-12-09): a hook that changed a resistor from the island to ground left the
    shift's inverse stale, so the cut rows after it were not shifted at all. Rx (p to ground)
    goes 1 kOhm -> 1 GOhm at 1 us, leaving the island held by 1 MOhm ties; L = 1 MH keeps the
    winding current near 0, so dsed with 1 GOhm from the start is the reference for the 2 us edge
    row (as in the test above). The inverse is now rebuilt from the live values. q_tied: p was
    0.303 V off, now 2.4e-5 V (q 4.7e-5 V); q_joined (q's weight follows Rqn) 4e-8 V before and
    after. Bound 1e-3 V on each node."""
    def mk(rp):
        b = p.CircuitBuilder()
        _core(b)
        b.add_resistor("Rx", "p", "gnd", rp)
        b.add_inductor("Li", "p", "q", 1e6)
        b.add_resistor("Rg", "q", "gnd", 1e6)
        if rqn:
            b.add_resistor("Rqn", "q", "n", rqn)
        _edge(b)
        return b
    b = mk(1e3)
    rid = b.branch_id_of("Rx")

    def hook(cache):
        done = []

        def obs(t, _x):
            if not done and t >= 1e-6 - 1e-12:
                cache.refactor_parametric(rid, 1e9)
                done.append(t)
        return obs, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=4e-6, dt=1e-7, on_cache=hook)
        ex = p.simulate(mk(1e9), t_end=4e-6, engine="dsed", dt=1e-9)
    view = p.with_event_limits(r)
    rl = [k for k in _right_limit_rows(view) if view.times[k] > 1e-6]
    assert len(rl) >= 1
    t, te = np.asarray(view.times)[rl], np.asarray(ex.times)
    for n in ("p", "n", "q"):
        e = np.interp(t, te, np.asarray(ex.v(n)))
        assert np.abs(np.asarray(view.v(n))[rl] - e).max() <= 1e-3, (n, np.asarray(view.v(n))[rl], e)


# ---- the variable-step engine: every stored row (not only cut rows) ----

def _tie_kcl(res, ties):
    """The secondary's only paths out are its ties, so on every solved row sum(v_k / R_k) = 0
    (closed form); expressed in volts across the first tie."""
    r0 = next(iter(ties.values()))
    return np.abs(sum(np.asarray(res.v(n)) * (r0 / r) for n, r in ties.items()))


@pytest.mark.parametrize("case", list(_TIES))
def test_flyback_trbdf2_with_several_ties_keeps_its_common_mode(case):
    """trbdf2 refused the island (a tie from sec_pos, which only the winding brings in): each
    short step's solve set its common mode to round-off, sec_gnd 1058 V on the 2 fs first step
    (two ties; the diode then read 1.06e3 V forward and the run warned of a missed commutation)
    and the closed-form KCL off by more than 1 mV on 8572 of 12721 rows. Its rows are ordinary
    solves, so sec_pos follows the island by its KCL's share with its winding's dt/(2L) as one
    more link (step/island_cm.hpp). Measured now at most 1.2e-13 V (1059 V / 1587 V before);
    bound 1e-6 V."""
    ties = _TIES[case]
    view, msgs = _run_ties(ties, "trbdf2")
    assert _tie_kcl(view, ties).max() <= 1e-6
    assert not [m for m in msgs if "floating capacitor island" in m or "forbids" in m]


@pytest.mark.parametrize("case", list(_TIES))
def test_flyback_trbdf2_several_ties_rows_match_dsed(case):
    """trbdf2's rows more than 1 ns after every switch edge and diode event against dsed (1 ns
    grid): measured 6.5e-5 V / 8.8e-5 V (two / three ties; 1.2e-3 V / 2.2e-4 V before). Closer
    than 1 ns the secondary's leakage-and-tie mode (L_s(1 - k^2) / 2 MOhm ~ 10 ps) is resolved
    here and instant on dsed: up to 16.8 V there, both before and after. Bound 1e-3 V."""
    ties = _TIES[case]
    view, _ = _run_ties(ties, "trbdf2")
    ex, _ = _run_ties(ties, "dsed", dt=1e-9)
    err = _far_from_events_err(view, ex)
    assert max(err.values()) <= 1e-3, err


def _far_from_events_err(view, ex, min_far=2000, rows=True):
    """Per secondary node: trbdf2's rows more than 1 ns after every switch edge (100 kHz, D = 0.4)
    and Dout's located events against dsed's 1 ns grid. A row ON an edge (the landing that ends
    there) belongs to it: arange puts the edge a rounding after it (1.6340000000000002e-3)."""
    t, te = np.asarray(view.times), np.asarray(ex.times)
    ev = np.sort(np.concatenate([np.arange(0.0, 2e-3 + 1e-9, 1e-5), np.arange(4e-6, 2e-3, 1e-5),
                                 [c.t_estimated for c in view.commutation_events]]))
    k = np.maximum(np.searchsorted(ev, t + 1e-15, side="right") - 1, 0)
    far = (t - ev[k] > 1e-9) & rows
    assert far.sum() > min_far
    return {n: float(np.abs(np.asarray(view.v(n))[far] - np.interp(t[far], te, np.asarray(ex.v(n)))).max())
            for n in ("sec_gnd", "sec_pos", "vout")}


@pytest.mark.parametrize("mk, ties", [
    (lambda: _inductor_island(1.0, None), ("p", "n", "q")),
    (lambda: _inductor_island(1e-3, 1e3), ("p", "n", "q")),
    (lambda: _chain(1e6), ("p", "n", "q", "r")),
    (lambda: _middle(1e6), ("p", "n", "q")),
], ids=["inductor_1H", "inductor_1mH_Rq", "chain_1M", "middle_1M"])
def test_trbdf2_islands_with_winding_only_ties_keep_their_rows(mk, ties):
    """The cut-row circuits above on trbdf2 (every 1 MOhm tie a path out): the refused island's
    rows read p and n 14-78 V off dsed and the closed-form KCL 28-217 V off. Measured now: KCL
    at most 2.1e-12 V, every node within 0.041 V of dsed (q's own integration error at the
    pulse edge, the same before). Bounds 1e-6 V and 0.1 V."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(mk(), t_end=4e-6, engine="trbdf2")
        ex = p.simulate(mk(), t_end=4e-6, engine="dsed", dt=1e-9)
    assert _tie_kcl(r, dict.fromkeys(ties, 1e6)).max() <= 1e-6
    t, te = np.asarray(r.times), np.asarray(ex.times)
    for n in ties:
        e = np.interp(t, te, np.asarray(ex.v(n)))
        assert np.abs(np.asarray(r.v(n)) - e).max() <= 0.1, n


# ---- the trbdf2 correction under ulp-perturbed values: fuzz draws that broke it, written out ----
_DRAWN = {"two_equal": {"sec_gnd": 1e6, "sec_pos": 1e6},
          "three_unequal": {"sec_gnd": 1e6, "sec_pos": 2.2e6, "vout": 4.7e5}}


@pytest.mark.parametrize("case, ks", [
    ("three_unequal", [4, 8, 6, 0, 7]), ("three_unequal", [4, -3, -5, 8, -6]),
    ("two_equal", [-6, -6, 5, 0]), ("two_equal", [-6, 3, 2, 3]),
], ids=["three_a", "three_b", "two_a", "two_b"])
def test_flyback_trbdf2_several_ties_under_ulp_perturbed_values(case, ks):
    """Cout, R_L and each tie scaled by 1 + k·2.2e-16 (seeded draws that broke earlier trees).
    A solve's raw common mode (~eps·C/(h·g), 1e5 V at 2 fs) moved sec_pos, which a winding alone
    brings in, by only w·alpha: read by Dout it held the diode OFF across a turn-off edge (a 2 fs
    row at 6.3e4 V, three_a); committed as the winding's slot it compounded step to step (1e283 V
    and 'non-finite step at t = 0', two_a / two_b); a turn-off decided on a femtosecond probe
    held 1.4 mA in the winding, a right limit of 1377 V (two_a). The base reads 1058 V to 1e286 V
    here. Properties: every row and right limit within the circuit's bound (dsed's peak 26.3 V;
    bound 30 V), the ties' closed-form KCL to round-off (bound 1e-6 V), rows far from events
    within 1e-3 V of dsed (measured <= 2.3e-4 V over 120 draws)."""
    ties = _DRAWN[case]
    view, msgs = _run_ties(ties, "trbdf2", ks=ks)
    assert max(np.abs(np.asarray(view.v(n))).max() for n in ("sec_gnd", "sec_pos", "vout")) <= 30.0
    assert _tie_kcl(view, {n: r * (1.0 + k * 2.2e-16) for (n, r), k in zip(ties.items(), ks[2:])}).max() <= 1e-6
    assert not [m for m in msgs if "floating capacitor island" in m or "forbids" in m]
    ex, _ = _run_ties(ties, "dsed", dt=1e-9, ks=ks)
    err = _far_from_events_err(view, ex)
    assert max(err.values()) <= 1e-3, err


def test_flyback_trbdf2_one_tie_keeps_its_rows_under_ulp_perturbed_values():
    """One 1 MOhm tie, Cout / R_L / tie scaled by 1 + k·2.2e-16 (k = 4, -3, -5). This island has
    no node a winding alone brings in: its shift is uniform, the raw solves' differences are
    exact and only the stored rows are corrected (as before this fix; 61 draws bit for bit).
    Correcting its every solve, as the two-tie islands are, put the step after a gate edge
    0.9 mV off (a 2 fs probe's capacitor slot at round-off; 5 of 165 draws, 9.1e-4 V on the far
    rows). Far rows against dsed: measured 2.0e-4 V (165 draws: max 2.0e-4 V); bound 3e-4 V."""
    ties = {"sec_gnd": 1e6}
    view, _ = _run_ties(ties, "trbdf2", ks=[4, -3, -5])
    ex, _ = _run_ties(ties, "dsed", dt=1e-9, ks=[4, -3, -5])
    err = _far_from_events_err(view, ex)
    assert max(err.values()) <= 3e-4, err


@pytest.mark.parametrize("case", list(_TIES))
def test_flyback_esdirk43_several_ties_keeps_its_rows(case):
    """Review (2026-12-09): esdirk43 keeps the stored-row correction: rows from 0.1 us on and
    more than 1 ns from an event within 4.7e-4 V of dsed (three ties 6.4e-4 V); bound 2e-3 V.
    Still open (documented, not a correction defect): Q1 turning on at t = 0 starts the island's
    common mode on its L_leak/R_tie mode (tau ~ 2e-11 s, 0 -> 11.4 V). When the start takes the
    initial h = t_end·1e-5 = 2e-8 s straight after the t = 0 edge (8 of 61 ulp draws; every draw
    if each stage is corrected), ESDIRK43's stability function leaves R(z) ~ 4.5e-3 of that jump
    in the 20 ns row (0.0514 V); its state estimate sees the mode as uA on the secondary current,
    below atol (with a sec_gnd tie alone: 2e-4 V). Bound 0.1 V there (about 2x)."""
    ties = _TIES[case]
    view, _ = _run_ties(ties, "trbdf2", integrator="esdirk43")
    ex, _ = _run_ties(ties, "dsed", dt=1e-9)
    t, te = np.asarray(view.times), np.asarray(ex.times)
    late = t >= 1e-7
    for n in ("sec_gnd", "sec_pos", "vout"):
        d = np.abs(np.asarray(view.v(n)) - np.interp(t, te, np.asarray(ex.v(n))))
        assert d[(t > 1e-9) & ~late].max() <= 0.1, n
    err = _far_from_events_err(view, ex, min_far=500, rows=late)
    assert max(err.values()) <= 2e-3, err


@pytest.mark.parametrize("kl, ks", [(0, None), (1, [8, 7, 2]), (4, [0, 8, -2])],
                         ids=["nominal", "draw_a", "draw_b"])
def test_flyback_trbdf2_tied_only_from_sec_pos_keeps_its_rows(kl, ks):
    """One 1 MOhm tie, from sec_pos (the node only the winding brings in): no current leaves
    the island but through it, so v(sec_pos) = 0 exactly, and the island's shift is that tie's
    KCL over sec_pos's weight w (~1e-3 behind Dout OFF on a fs step). The base refused this
    island: its rows read the solve's round-off common mode (sec_gnd 4.8e7 V near t = 0, up to
    7.8e10 V, some draws aborted). Corrected, x_g was shifted only after stage 2 read it: its
    winding current, off by dt/(2L)·(1 - w)·alpha, drove the winding-only node (sec_gnd 3836 V
    on a 4.4e-13 s retry) and 12 of 801 ulp draws grew without bound from Dout's first turn-off
    at 10.39 us (1.9e37 V; draw_a / draw_b: L_s, Cout, R_L, tie scaled by 1 + k·2.2e-16).
    Now 0 of 801. Properties: no island note; |v| within the circuit's bound (dsed's peak
    28.7 V; bound 40 V); v(sec_pos) at round-off (measured 3.6e-15 V; bound 1e-9 V); rows more
    than 1 ns from an event within 1e-3 V of dsed (measured 1.3e-5 to 1.6e-5 V)."""
    ties = {"sec_pos": 1e6}
    with mock.patch.object(p.CircuitBuilder, "add_transformer", _ls_scaled(kl)):
        view, msgs = _run_ties(ties, "trbdf2", ks=ks, t_end=2e-4)
        ex, _ = _run_ties(ties, "dsed", dt=1e-9, ks=ks, t_end=2e-4)
    assert not [m for m in msgs if "floating capacitor island" in m]
    assert max(np.abs(np.asarray(view.v(n))).max() for n in ("sec_gnd", "sec_pos", "vout")) <= 40.0
    assert np.abs(np.asarray(view.v("sec_pos"))).max() <= 1e-9
    err = _far_from_events_err(view, ex, min_far=500)
    assert max(err.values()) <= 1e-3, err


def test_flyback_trbdf2_dcm_tied_from_sec_pos_and_vout_keeps_its_bound():
    """DCM (R_L 2 kOhm, D 0.2), 1 MOhm ties from sec_pos and vout: an island with a core tie,
    so x_g is corrected after stage 2. Corrected right after stage 1 (as the sec_pos-only
    island is), the shift moved sec_pos by w·alpha but not the winding's current, and stage 2
    read that broken trapezoidal law: 28 rows within 3.3e-11 s after the Dout event at
    0.3004 ms read 786 V across the secondary (24 of 61 ulp draws; this one: L_s, Cout, R_L and
    both ties scaled by 1 + k·2.2e-16, k = 5, -7, -5, -4, -5). dsed's peak is 15.7 V; this
    layout's rows within 1.2e-11 s of an event reached 101 V on 3 of 120 such draws (see the
    next test), now none above 15.72 V. Bound: _DCM_RANGE (dsed's peak, 5 % over). t_end 2 ms:
    the initial step (t_end·1e-5) decides the step sequence that meets the event."""
    with mock.patch.object(p.CircuitBuilder, "add_transformer", _ls_scaled(5)):
        view, msgs = _run_ties({"sec_pos": 1e6, "vout": 1e6}, "trbdf2", ks=[-7, -5, -4, -5],
                               r_load=2000.0, duty=0.2)
    assert not [m for m in msgs if "floating capacitor island" in m]
    assert max(np.abs(np.asarray(view.v(n))).max() for n in ("sec_gnd", "sec_pos", "vout")) \
        <= _DCM_RANGE["two"]


# The circuit's range in the DCM layouts below: dsed's peak over sec_gnd, sec_pos and vout
# (15.7135 V tied from sec_pos and vout, 31.4273 V from sec_pos alone), 5 % over. The 5 % is
# the integration error of an ordinary step at a gate edge: on 120 draws of each layout the
# worst row reads 15.72 V and 32.28 V (2.7 % over, at a Q1 turn-on, the base's the same).
_DCM_RANGE = {"two": 15.7135 * 1.05, "one": 31.4273 * 1.05}


@pytest.mark.parametrize(("layout", "kl", "ks"), [
    ("two", -1, [-2, 7, -5, 7]), ("one", 0, [-2, -5, 5]), ("one", 7, [-4, 5, 1])],
    ids=["two-ties-late-landing", "sec-pos-tie-late-landing", "sec-pos-tie-early-flip"])
def test_flyback_trbdf2_dcm_turn_off_next_to_its_zero_stays_in_range(layout, kl, ks):
    """Dout's turn-off on the DCM flyback (R_L 2 kOhm, D 0.2), ulp draws (L_s, Cout, R_L, the
    ties scaled by 1 + k·2.2e-16). Its zero fell inside the location's floor (1e-4 h) after the
    step's start: (a) bracketed only by an end 2.65e-9 s past it, the secant fell below the
    floor and the step landed on that end, Dout turned off carrying -1.0e-4 A, which the ties
    read as 101 V (two ties) and g_off as 9.85e4 V (one tie); (b) the zero 1.3e-10 s ahead,
    Dout was flipped at the step's start still carrying 5.4e-6 A, a 5374 V row. Every row
    stays within the circuit's range (_DCM_RANGE)."""
    ties = {"two": {"sec_pos": 1e6, "vout": 1e6}, "one": {"sec_pos": 1e6}}[layout]
    with mock.patch.object(p.CircuitBuilder, "add_transformer", _ls_scaled(kl)):
        view, _ = _run_ties(ties, "trbdf2", ks=ks, r_load=2000.0, duty=0.2)
    assert max(np.abs(np.asarray(view.v(n))).max() for n in ("sec_gnd", "sec_pos", "vout")) \
        <= _DCM_RANGE[layout]


def _ls_scaled(kl):
    """add_transformer with L_s scaled by 1 + kl·2.2e-16 (the draws' first perturbation)."""
    orig = p.CircuitBuilder.add_transformer

    def add(self, *a, **kw):
        kw["L_s"] = kw["L_s"] * (1.0 + kl * 2.2e-16)
        return orig(self, *a, **kw)
    return add


def test_a_push_pull_collapse_the_jump_does_not_resolve_is_not_published_as_a_value():
    """Review 2026-12-10: four windings (k = 0.97, 500 uH), MOSFETs without body diodes. The
    collapse's recorded jump does not carry this set's flux to its post-collapse state: the
    row after it read da / db = 20.08 / 35.88 V (then 36.19 / 19.98) where dsed and the next
    stored sample read 24 / 24, stage 1 of the step 12 V from the row. That row is withheld
    (it lands 0.34 of the row's scale from stage 1; a resolved collapse within 4.6e-3 of it on
    13 flyback and buck variants, bound 3e-2): the edge keeps the model's own instant after
    the turn-off, i*R_off (~3e9 V on the cut primary, docs/known-limitations.md), as on the
    other edges and in 3.0.1"""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    k, L = 0.97, 500e-6
    kk = [[1, k, k, k], [k, 1, k, k], [k, k, 1, k], [k, k, k, 1]]
    b.add_multi_winding_transformer("T1", [("vin", "da", L), ("db", "vin", L), ("sa", "gnd", L),
                                           ("gnd", "sb", L)], kk)
    b.add_mosfet("Qa", "da", "gnd", body_diode=False)
    b.add_mosfet("Qb", "db", "gnd", body_diode=False)
    b.add_diode("Da", "sa", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_diode("Db", "sb", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Co", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 10.0)
    n = b.graph.num_switches
    fn = p.make_combined_switch_fn(n, [p.make_pwm_switch_fn(50e3, 0.2, b.switch_index_of("Qa"), n),
                                       p.make_pwm_switch_fn(50e3, 0.2, b.switch_index_of("Qb"), n, 1e-5)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end=4e-5, dt=1e-7, engine="pwl", switch_fn=fn)
    v = p.with_event_limits(r)
    t = np.asarray(v.times)
    rl = np.asarray(_right_limit_rows(v), dtype=int)
    for te in np.arange(4) * 1e-5 + 4e-6:
        for kk_ in rl[np.abs(t[rl] - te) < 1e-9]:
            x = [float(np.asarray(v.v(node))[kk_]) for node in ("da", "db")]
            # a row with no i*R_off reading is the resolved collapse: dsed's 24 / 24 V (to the
            # 7.7e-5 V a resolved flyback collapse holds); the model's own instant reads ~3e9 V
            # on the cut primary (and 35 V on the other: that row is no value, as in 3.0.1)
            if max(abs(y) for y in x) < 1e6:
                assert max(abs(y - 24.0) for y in x) <= 1e-3, (te, x)


def test_a_source_edge_without_its_right_limit_is_named_in_the_warning():
    """Review 2026-12-18: n_right_limit_fallbacks 1 with no warning when the failed row is a
    pulse source's edge beside floating capacitor islands (the warning only looked at switch
    changes; this circuit has none). Such an edge is an inner event, and a failed right limit
    leaves its row NaN in res.inner_events: the warning now names it. The values below are
    draw 160 of seed 1 of the drawn loop above (1 of 300 draws drops the 2 us row on macOS,
    2026-12-18; pyline_work3/r6.py, r6v.py); another platform's round-off may keep the row,
    and then nothing is said."""
    vals = dict(Cia=0.0020000000000000005, Rqr=999.9999999999982, Rq=1000000.0000000009,
                Rr=1000000.0, Cib=0.002000000000000002, Rpb=1000000.0000000005,
                Rnb=999999.9999999993, Rgb=1000000.0000000015, Ru=10.000000000000002,
                Cw=1e-07)
    b = p.CircuitBuilder()
    b.add_capacitor("Cia", "pa", "na", vals["Cia"], 100.0)
    b.add_inductor("L1", "pa", "qa", 1.0)
    b.add_inductor("L2", "na", "ra", 1.0)
    for n, a, c in (("Rqr", "qa", "ra"), ("Rq", "qa", "gnd"), ("Rr", "ra", "gnd")):
        b.add_resistor(n, a, c, vals[n])
    b.add_capacitor("Cib", "pb", "nb", vals["Cib"], 100.0)
    for n, a in (("Rpb", "pb"), ("Rnb", "nb")):
        b.add_resistor(n, a, "gnd", vals[n])
    b.add_inductor("Lb", "pb", "qb", 1.0)
    b.add_resistor("Rgb", "qb", "gnd", vals["Rgb"])
    b.add_pulse_voltage_source("Vp", "u", "gnd", 0.0, 10.0, t_start=2e-6 - 3e-12, pulse_width=1.0)
    b.add_resistor("Ru", "u", "w", vals["Ru"])
    b.add_capacitor("Cw", "w", "gnd", vals["Cw"])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end=4e-6, dt=1e-7)
    said = [str(w.message) for w in rec if "event right limit(s) could not" in str(w.message)]
    ie = r.inner_events
    nan = [t for t, row in zip(ie["times"], ie["right_states"]) if np.isnan(row).any()] if ie else []
    assert bool(said) == bool(r.n_right_limit_fallbacks)
    if r.n_right_limit_fallbacks:
        assert nan and abs(nan[0] - 2e-6) < 1e-11, nan
        assert "inner event(s) (a source edge" in said[0] and "t = 2e-06" in said[0], said


def test_the_right_limit_warning_names_an_inner_event_left_nan():
    """The same check on a stand-in result (deterministic on every platform): no switch, one
    inner event whose right states are NaN, the counter at 1."""
    from types import SimpleNamespace
    res = SimpleNamespace(
        n_right_limit_fallbacks=1, store_every=1, times=[0.0, 1e-7, 2e-7],
        switch_states=np.zeros((3, 0), dtype=bool), right_limit_index=None,
        inner_events={"times": [1.5e-7], "right_states": [[np.nan, np.nan]]})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        p._warn_right_limit_fallbacks(res)
    (m,) = [str(w.message) for w in rec]
    assert "Where to look: 1 inner event(s) (a source edge" in m and "1.5e-07" in m
    res.inner_events = {"times": [1.5e-7], "right_states": [[1.0, 2.0]]}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        p._warn_right_limit_fallbacks(res)
    assert not rec   # every change has its row: silent, as before
