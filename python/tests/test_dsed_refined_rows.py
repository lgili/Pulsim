"""`engine='dsed'`: the stored rows of a mode whose reduction was refined are rounded
once from the mode's double-double recovery map (`refine_full_into`).

`psfb_full_bridge_zvs`: while one rectifier diode alone carries the output inductor,
L_o sits in series with the leakage inductor through that ON diode and the rest of the
cut-set is held by g_off = 1e-9 S. The recovery map of such a mode has entries of
1/g_off (1e9 V/A); the plain sums cancel 2e10 V down to 36 V and left about 2e-6 V on
the two nodes of the diode, i.e. 2e-3 A at g_on = 1 kS: the diode current read from
the rows missed KCL at the rectifier node by 2.1e-3 A, and its peak was the largest of
those noisy rows (19.89554 A for 19.89652 A).
"""
from __future__ import annotations

import functools
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import pulsim as p

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
PSFB = BENCH / "circuits" / "switching" / "isolated" / "psfb_full_bridge_zvs.yaml"


@functools.lru_cache(maxsize=None)
def _psfb():
    sys.path.insert(0, str(BENCH / "tools"))
    import v1_reader
    case = v1_reader.load(PSFB)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, sfn, _ = case.build()
        res = p.simulate(b, case.t_end, engine="dsed", t_start=case.t_start, switch_fn=sfn)
    return b, res


def _alone(res, names, a, o):
    """Rows where the diode at node `a` alone feeds node r, and KCL's miss there."""
    st = np.asarray(res.states)
    va, vo, vr, ilo = (st[:, names.index(nm)] for nm in (f"V({a})", f"V({o})", "V(r)", "I(Lo)"))
    on = (va - vr > 1e-3) & (vo - vr < -1e-2)
    return on, (ilo - 1e-9 * (vo - vr) - 1e3 * (va - vr))[on]


@pytest.mark.parametrize("a,o", [("s1", "s2"), ("s2", "s1")])
def test_psfb_rectifier_rows_obey_kcl(a, o):
    """I(Lo) = i(D_on) + i(D_off) on every stored row where one diode conducts alone.
    Seen 3e-11 A (trbdf2 at rtol 1e-9: 3e-11 A); 2.1e-3 A before, 3.3e-3 A in 3.1.0."""
    b, res = _psfb()
    on, r = _alone(res, list(b.state_var_names()), a, o)
    assert on.sum() > 500
    assert np.abs(r).max() < 1e-7


def test_psfb_diode_peaks_are_the_inductor_current():
    """Peak, average and RMS of D5 / D6 against trbdf2 at rtol 1e-9 (equal at 1e-12 within
    1e-7): the peaks within 1e-4 A (a real miss measured 1e-3 A; the stored rows sample
    the peak 2e-5 A low), and no diode peaks above the inductor that feeds it."""
    b, res = _psfb()
    s = {e["name"]: e for e in p.device_loss_summary(b, res)}
    assert s["D5"]["i_peak"] == pytest.approx(19.89652, abs=1e-4)
    assert s["D6"]["i_peak"] == pytest.approx(20.33177, abs=1e-4)
    assert s["D5"]["i_avg"] == pytest.approx(8.170633, rel=5e-6)
    assert s["D6"]["i_avg"] == pytest.approx(8.091131, rel=5e-6)
    assert s["D5"]["i_rms"] == pytest.approx(11.545895, rel=5e-6)
    assert s["D6"]["i_rms"] == pytest.approx(11.463464, rel=5e-6)
    ilo_max = float(res.minmax("i(Lo)")[1])
    assert max(s["D5"]["i_peak"], s["D6"]["i_peak"]) <= ilo_max + 1e-6


# ---- round 71c: every mode whose map sum can lose digits, not only the refined ones ----
# The low parts used to reach only the modes whose operators the refinement moved by more
# than 1e-12. A mode with the same cut-set whose operators did not move (the switch OFF
# below: D3 freewheels L_lk, D1 carries L_lk and L_o in series, the cut-set held by g_off)
# kept the plain rows: +2.0 mA of bias on D1, and with the Q-on modes cured that bias no
# longer cancelled (D1 i_avg moved away from trbdf2: 4.5e-4 -> 9.7e-4 A).
def _buck_llk(goff=1e-9):
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "vin", "gnd", 200.0)
    b.add_switch("Q", "vin", "x", 1e3, goff)
    b.add_diode("D3", "gnd", "x", 1e3, goff)
    b.add_inductor("Llk", "x", "a", 2e-6)
    b.add_diode("D1", "a", "r", 1e3, goff)
    b.add_diode("D2", "gnd", "r", 1e3, goff)
    b.add_inductor("Lo", "r", "o", 50e-6)
    b.add_capacitor("C", "o", "gnd", 20e-6)
    b.add_resistor("R", "o", "gnd", 5.0)
    return b, p.make_pwm_switch_fn(50e3, 0.45, b.switch_index_of("Q"), b.graph.num_switches)


def _lld():
    """Square wave -> L_lk -> D1 -> L_o -> RC, D2 freewheels L_o."""
    b = p.CircuitBuilder()
    b.add_pulse_voltage_source("V", "s", "gnd", -100.0, 100.0, 0.0, 5e-6, 10e-6)
    b.add_resistor("Rs", "s", "x", 0.05)
    b.add_inductor("Llk", "x", "a", 1e-6)
    b.add_diode("D1", "a", "r", 1e3, 1e-9)
    b.add_diode("D2", "gnd", "r", 1e3, 1e-9)
    b.add_inductor("Lo", "r", "o", 20e-6)
    b.add_capacitor("C", "o", "gnd", 10e-6)
    b.add_resistor("R", "o", "gnd", 2.0)
    return b


def _d1_alone_miss(b, res, extra=None):
    names = list(b.state_var_names())
    st = np.asarray(res.states)
    va, vr, ilo = (st[:, names.index(k)] for k in ("V(a)", "V(r)", "I(Lo)"))
    on = (va - vr > 1e-3) & (vr > 1e-2)          # D1 alone (D2 reverse biased)
    if extra is not None:
        on &= extra(st, names)
    return on, (ilo - 1e3 * (va - vr) + 1e-9 * vr)[on]


@pytest.mark.parametrize("q_on", [True, False])
def test_buck_llk_rows_obey_kcl_in_every_d1_mode(q_on):
    """KCL at node r on the stored rows where D1 conducts alone, with the switch ON and OFF.
    Seen 2.8e-11 / 8.3e-13 A; before: 3e-11 / 1.1e-2 A (Q-off rows plain), 3.1.0 ~1e-2."""
    b, fn = _buck_llk()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, 300e-6, engine="dsed", switch_fn=fn)
    on, r = _d1_alone_miss(b, res, lambda st, nm: (st[:, nm.index("V(x)")] > 100) == q_on)
    assert on.sum() > 400
    assert np.abs(r).max() < 1e-7


def test_buck_llk_d1_readings_against_trbdf2():
    """D1 of the review's circuit against trbdf2 (rtol 1e-11: i_avg 24.6223816, i_rms
    30.6128357 A; rtol 1e-9 2.2e-6 A apart). Seen errors 6.3e-7 / 1.1e-6 A; a real miss
    measured 4.5e-4 / 5.6e-4 A (both biases plain) and 9.7e-4 / 1.2e-3 A (one cured)."""
    b, fn = _buck_llk()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, 300e-6, engine="dsed", switch_fn=fn)
    s = {e["name"]: e for e in p.device_loss_summary(b, res)}
    assert s["D1"]["i_avg"] == pytest.approx(24.6223816, abs=5e-5)
    assert s["D1"]["i_rms"] == pytest.approx(30.6128357, abs=5e-5)


def test_lld_rows_obey_kcl_while_d1_conducts_alone():
    """Seen 1.5e-11 A (trbdf2 4e-11); 9.4e-3 A before (the mode was never refined)."""
    b = _lld()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, 200e-6, engine="dsed")
    on, r = _d1_alone_miss(b, res)
    assert on.sum() > 2000
    assert np.abs(r).max() < 1e-7


def test_control_ticks_read_the_rows_as_stored():
    """A control tick is handed the full vector rounded as the stored rows are: D1's current
    minus I(Lo) at the ticks where D1 conducts. Seen 2.0e-7 A, the OFF diode's g_off share
    (trbdf2 reads the same 2.0e-7 A); 1.0e-2 A when the ticks read the plain sums."""
    b, fn = _buck_llk()
    nm = list(b.state_var_names())
    ia, ir, il = nm.index("V(a)"), nm.index("V(r)"), nm.index("I(Lo)")
    seen = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.simulate(b, 300e-6, engine="dsed", switch_fn=fn, controller_period=1e-6,
                   step_observer=lambda t, x: seen.append((x[ia] - x[ir], x[il])))
    s = np.asarray(seen)
    on = s[:, 0] > 1e-3
    assert on.sum() > 100
    assert np.abs(1e3 * s[on, 0] - s[on, 1]).max() < 1e-5


def test_loss_port_conduction_energy_reads_the_low_parts():
    """The loss port's conduction integral takes the map's low parts too (g_off = 1e-8: the
    port refuses this circuit at 1e-9 on another ground). D1's E_cond against trbdf2 at
    rtol 1e-11 (2.81143758e-4 J; rtol 1e-9 reads 3.3e-10 J away): seen 1.6e-11 J off;
    1.12e-9 J (4e-6 relative) with the plain observable rows."""
    b, fn = _buck_llk(1e-8)
    tab = p.LossTable(v_axis=[0.0, 400.0, 800.0], i_axis=[0.0, 30.0, 60.0], tj_axis=[25.0, 150.0],
                      energy=np.broadcast_to((1e-5 * np.array([0.0, 30.0, 60.0]))[None, :, None],
                                             (3, 3, 2)).copy())
    for d in ("D1", "D2", "D3"):
        b.set_device_losses(d, Tj=125.0, E_off=tab)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, 300e-6, engine="dsed", switch_fn=fn)
    assert res.device_energy("D1")["E_cond_electrical"] == pytest.approx(2.81143758e-4, rel=1e-6)
