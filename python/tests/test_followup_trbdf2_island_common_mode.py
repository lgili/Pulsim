"""Pins the common-mode voltage of tutorial 03's flyback secondary on ``engine='trbdf2'``.

The secondary (``sec_gnd``, ``sec_pos``, ``vout``) floats, held to ground only by the automatic
1 GOhm tie (or a user's weak tie), and the output diode ``Dout`` lies inside it. Each solve sets
the island's voltage to ground only to round-off of ``C/(h*g_tie)``, so the stored rows read
``sec_gnd`` at 1.2e5 V (no ``dt``), 3.0e7 V (``dt`` = 1e-7) and 1.3e9 V (1 MOhm tie) while the
output (``vout - sec_gnd``) was right, and nothing warned. The engine's island correction
(``step/island_cm.hpp``) refused an island a diode touches; it now counts a diode or switch with
both ends in the island as inside it. Model value: the island's summed KCL is
G_tie * v(sec_gnd) = 0, so its common mode is zero (the fixed engine's rows read at most
0.0451 V). update-3.0-follow-ups task 7.4, design.md "Flyback: the common-mode voltage in the
cut rows" ("Cure on trbdf2").
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p


def _run(t_end, dt=None, tie=None, probe=False):
    """Tutorial 03's flyback (docs/tutorials/03-flyback-isolated.md) on the variable-step engine.
    probe: a 0 A current source across the secondary, which makes the island ineligible for the
    correction (the uncorrected run, same circuit)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw_pri", "sec_gnd", "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", "sec_gnd", 47e-6)
    b.add_resistor("R_L", "vout", "sec_gnd", 10.0)
    if tie is not None:
        b.add_resistor("R_iso", "sec_gnd", "gnd", tie)
    if probe:
        b.add_current_source("I0", "vout", "sec_gnd", 0.0)
    pwm = p.make_pwm_switch_fn(100e3, 0.40, b.switch_index_of("Q1"), b.graph.num_switches)
    kw = {} if dt is None else {"dt": dt}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=t_end, engine="trbdf2", switch_fn=pwm, **kw)
    return res, [str(x.message) for x in w]


CONFIGS = [(None, None), (1e-7, None), (None, 1e6)]
IDS = ["tutorial", "dt_1e-7", "tie_1MOhm"]


@pytest.mark.parametrize("dt, tie", CONFIGS, ids=IDS)
def test_trbdf2_flyback_rows_keep_the_common_mode(dt, tie):
    """Every stored row, grid and event (``with_event_limits``): |sec_gnd| <= 1 V, zero plus
    margin over the round-off the fixed engine reads (0.0451 V); the defect read 1.2e5..1.3e9 V."""
    res, msgs = _run(2e-3, dt=dt, tie=tie)
    for view in (res, p.with_event_limits(res)):
        sg = np.asarray(view.v("sec_gnd"))
        assert np.abs(sg[1:]).max() <= 1.0   # (row 0: the start as given)
    assert not [m for m in msgs if "sec_gnd" in m and "reached" in m]


def _v_out(res):
    """The output across its load, time-weighted over 1..2 ms (adaptive grid: trapezoid)."""
    t = np.asarray(res.times)
    d = np.asarray(res.v("vout")) - np.asarray(res.v("sec_gnd"))
    m = t >= 1e-3
    return np.trapezoid(d[m], t[m]) / (t[m][-1] - t[m][0])


@pytest.mark.parametrize("dt, tie", CONFIGS, ids=IDS)
def test_trbdf2_flyback_correction_moves_only_the_common_mode(dt, tie):
    """Against the uncorrected run (the same circuit with a 0 A probe that makes the island
    ineligible, and now names it in a warning): the output is the same within the engine's own
    round-off spread on this circuit. The step sequence itself is decided at round-off with
    `dt` (a diode's crossing read on a 3e7 V common mode before): Cout perturbed by rel
    1e-12..1e-9 moves V_o by up to 0.8 % on either build, so the bound is 2 %; a shift that
    leaked into the differential would move it by volts. Where the step times coincide (they do
    on macOS without `dt`), the secondary's internal voltages agree row by row within the
    rounding of the uncorrected common mode."""
    (r, _), (r0, msgs0) = _run(2e-3, dt=dt, tie=tie), _run(2e-3, dt=dt, tie=tie, probe=True)
    notes = [m for m in msgs0 if "floating capacitor island" in m]
    assert notes and all("'I0'" in m and "'Dout'" not in m for m in notes), notes   # Dout is inside
    assert _v_out(r) == pytest.approx(_v_out(r0), rel=2e-2)
    assert 10.0 <= _v_out(r) <= 10.8   # 10.4097 V (tutorial 03: 10.41 V)
    if not np.array_equal(np.asarray(r.times), np.asarray(r0.times)):
        return
    cm0 = np.abs(np.asarray(r0.v("sec_gnd")))
    for a, b in (("vout", "sec_gnd"), ("sec_pos", "sec_gnd")):
        d = np.asarray(r.v(a)) - np.asarray(r.v(b))
        d0 = np.asarray(r0.v(a)) - np.asarray(r0.v(b))
        # a difference of two nodes each rounded at the uncorrected common mode's scale
        assert np.all(np.abs(d - d0) <= 1e-9 * np.maximum(1.0, cm0) + 1e-9 * np.abs(d0))


def test_trbdf2_island_with_a_transistor_inside_stays_unnamed():
    """Review: the inner rule counts only a switch or diode as inside an island. A floating RC
    island with a level-1 MOSFET across it is not modelled by the correction and stays unnamed,
    as before (the transistor case is not this note's); with a diode instead it is corrected,
    silently."""
    def notes(kind):
        b = p.CircuitBuilder()
        b.add_voltage_source("V1", "g", "gnd", 10.0)
        b.add_capacitor("C1", "a", "b", 1e-6)
        b.add_resistor("Rl", "a", "b", 10.0)
        b.add_resistor("Rt", "b", "gnd", 1e6)
        if kind == "mos":
            b.add_mosfet_level1("M1", "a", "b", "g", 1.0, 2.0)
        else:
            b.add_diode("D1", "a", "b", 1e3, 1e-9)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            p.simulate(b, t_end=1e-5, engine="trbdf2")
        return [str(x.message) for x in w if "floating capacitor island" in str(x.message)]
    assert notes("mos") == []
    assert notes("diode") == []
