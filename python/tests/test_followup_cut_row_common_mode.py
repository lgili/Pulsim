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


def _run(t_end, dt=1e-7, tie=None):
    """Tutorial 03's flyback (docs/tutorials/03-flyback-isolated.md)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw_pri", "sec_gnd", "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", "sec_gnd", 47e-6)
    b.add_resistor("R_L", "vout", "sec_gnd", 10.0)
    if tie is not None:
        b.add_resistor("R_iso", "sec_gnd", "gnd", tie)
    pwm = p.make_pwm_switch_fn(100e3, 0.40, b.switch_index_of("Q1"), b.graph.num_switches)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=t_end, dt=dt, switch_fn=pwm)
    return res, [str(x.message) for x in w]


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
