"""Pins the common-mode voltage of tutorial 03's flyback secondary in the cut rows.

The secondary (``sec_gnd``, ``sec_pos``, ``vout``) floats, tied to ground only by the
automatic 1 GOhm tie (or a user's weak tie). The solve of a restart-rule cut's right-limit
row returns round-off noise in that common mode: the event rows of ``with_event_limits``
carry ``sec_gnd`` at about 5.4e12 V, and a voltage-sanity warning names ``sec_gnd``. The
differential output is right. The diagnosis is in
``openspec/changes/update-3.0-follow-ups/design.md`` ("Flyback: the common-mode voltage in
the cut rows"). The marked tests state the acceptance of the cure and are expected failures
today; removing the marks is the acceptance of update-3.0-follow-ups task 7.3. The unmarked
output test passes today and guards the cure.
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


@pytest.mark.xfail(strict=False, raises=AssertionError, reason=(
    "the solve of a cut's right-limit row returns round-off noise in the floating "
    "secondary's common mode: sec_gnd, sec_pos and vout read about 5.4e12 V on the event "
    "rows (1.8e13 V at dt = 5e-8, also with a 1 MOhm tie); update-3.0-follow-ups task 7.3"))
@pytest.mark.parametrize("dt, tie", [(1e-7, None), (1e-7, 1e6), (5e-8, None)],
                         ids=["tutorial", "tie_1MOhm", "dt_5e-8"])
def test_flyback_cut_rows_keep_the_common_mode(dt, tie):
    res, _ = _run(2e-3, dt=dt, tie=tie)
    view = p.with_event_limits(res)
    assert np.abs(np.asarray(view.v("sec_gnd"))).max() <= 1.0
    for node in ("sec_pos", "vout"):
        assert np.abs(np.asarray(view.v(node))).max() <= 12.0, node


@pytest.mark.xfail(strict=False, raises=AssertionError, reason=(
    "a cut's right-limit row stores sec_gnd at about 5.4e12 V and the voltage-sanity check "
    "warns that sec_gnd reached 5.413e+12 V; update-3.0-follow-ups task 7.3"))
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
