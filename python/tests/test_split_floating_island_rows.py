"""The split's stored rows on a floating island (fixed engine, restart rule + split).

A bridge with a floating DC side: the island {p, n} is bounded by OFF diodes only, so
its common mode is set by their 1e-9 S leakage against the capacitor's C/h stamp,
i.e. by the solve's round-off (median 30 mV at dt = 1 us, scaling with 1/dt). Two
split paths stored a raw pre-event solve there: the crossing kept at the step end
(the pair D1 + D3 read 1.383 V < 2 V_th, but D1 alone 0.7135 V: stored OFF 13.5 mV
above V_th) and a cut's first piece (the event's left-limit row). Both now take the
island's OFF-diode KCL, as a lone turn-on's cut already did.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

RULE_SPLIT = dict(discontinuity_restart=True, enable_substep_state_correction=True,
                  control_tick="state", device_path="interface")


def _floating_dc_bridge():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "gnd", v_dc=0.0, v_amplitude=325.0,
                              frequency=50.0, phase=0.0)
    b.add_resistor("Rs", "s", "a", 1e-3)
    p.topology.add_bridge_rectifier(b, "BR", ac_a="a", ac_b="gnd", dc_pos="p",
                                    dc_neg="n", V_th=0.7)
    b.add_capacitor("C", "p", "n", 470e-6)
    b.add_resistor("RL", "p", "n", 1000.0)
    return b


@pytest.mark.parametrize("dt", [1e-6, 5e-7])
@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_no_diode_of_a_floating_dc_bridge_is_stored_off_above_threshold(mode, dt):
    """The post-run check's own band (1 mV) judges every stored row. Before: one to
    three rows OFF 1.8-13.5 mV above V_th at each of these resolutions and selections."""
    b = _floating_dc_bridge()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.06, engine="pwl", dt=dt, mode_selection=mode, **RULE_SPLIT)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        p.device_loss_summary(b, r)
    held = [str(x.message) for x in w if "held the diode" in str(x.message)]
    assert held == []


def _dc_referenced_bridge():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vac", "s", "b", v_dc=0.0, v_amplitude=325.0,
                              frequency=50.0, phase=0.0)
    b.add_resistor("Rs", "s", "a", 1e-3)
    p.topology.add_bridge_rectifier(b, "BR", ac_a="a", ac_b="b", dc_pos="p",
                                    dc_neg="gnd", V_th=0.7)
    b.add_capacitor("C", "p", "gnd", 470e-6)
    b.add_resistor("RL", "p", "gnd", 1000.0)
    return b


@pytest.mark.parametrize("dt", [1e-6, 1e-7])
def test_floating_dc_bridge_peak_current_is_the_located_turn_on(dt):
    """Each turn-on located at the pair's crossing (sum 2 V_th = 1.4 V) jumps to
    2 V_th / (Rs + 2 / g_on) = 1.4 / 3 mOhm = 466.667 A, which every diode's i_peak reads.
    The settle once decided the floating bridge's pair on one diode's own voltage, which
    carried the island's common-mode round-off: D2 / D4 read 464.515 A at dt = 1 us
    (cut 0.35 us early, pair sum 1.3935 V) and 465.934 A at 0.1 us (one turn-on at a pair
    sum of 1.120 V). Measured now: 466.667-466.677 A on both bridges at both steps (the
    start's own turn-on reads +2.1e-5); bound 1e-4, 16x below the 0.1 us miss."""
    peaks = {}
    for name, build in (("floating", _floating_dc_bridge), ("referenced", _dc_referenced_bridge)):
        b = build()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 0.06, engine="pwl", dt=dt, **RULE_SPLIT)
            s = p.device_loss_summary(b, r)
        peaks[name] = {e["name"]: e["i_peak"] for e in s if e["name"].startswith("BR__")}
        if name == "floating":
            # every all-OFF row: the island's OFF-diode KCL (equal g_off) puts its
            # common mode at v_a / 2, i.e. v_p + v_n = v_a (before: mV of round-off)
            va, vp, vn = (np.asarray(r.v(n)) for n in ("a", "p", "n"))
            off = (np.abs(vp - vn) > np.abs(va))   # the bus above the line: no pair conducts
            assert off.sum() > 1000
            cm_err = np.max(np.abs((vp + vn - va)[off]))
    for name, pk in peaks.items():
        assert len(pk) == 4
        for d, v in pk.items():
            assert v == pytest.approx(1.4 / 3e-3, rel=1e-4), (name, d, v)
    assert cm_err <= 1e-6


def _three_phase_bridge(floating=True):
    """325 V / 50 Hz star source, 1 mOhm per phase, six PWL diodes (V_th = 0.7, no ON drop),
    470 uF || 1 kOhm; DC side floating, or tied to ground through 1 MOhm."""
    b = p.CircuitBuilder()
    for ph, ang in (("a", 0.0), ("b", -2 * np.pi / 3), ("c", 2 * np.pi / 3)):
        b.add_sine_voltage_source("V" + ph, "s" + ph, "gnd", 0.0, 325.0, 50.0, ang)
        b.add_resistor("R" + ph, "s" + ph, ph, 1e-3)
        b.add_diode("Dt" + ph, ph, "p", 1e3, 1e-9, V_th=0.7)
        b.add_diode("Db" + ph, "n", ph, 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("C", "p", "n", 470e-6)
    b.add_resistor("RL", "p", "n", 1000.0)
    if not floating:
        b.add_resistor("Rg", "n", "gnd", 1e6)
    return b


@pytest.mark.parametrize("floating", [True, False])
def test_three_phase_bridge_peak_is_the_second_diode_turn_on(floating):
    """Three-phase bridge, DC side floating or 1 MOhm-tied. In steady state one diode of the
    charging pair turns on first (alone it carries only leakage, or the tie's 0.3 mA), the second at its own V_th:
    the right limit is V_th / (2 Rs + 2 / g_on) = 0.7 / 4 mOhm = 175 A (the exact engine's
    i_peak: 175.000 A; Dtc / Dbb carry the 140.7 kA start-up inrush, not checked). Measured
    with rule + split: 175.000-175.002 A at 1 us and 0.1 us on both circuits; bound rel 1e-4.
    The stored rows' maxima are NOT the peak: the current decays with 2 Rs + 2 / g_on against
    470 uF (tau 1.9 us), so at 1 us res.i maxima read 131.0 / 154.8 A, which is the 0.1 us
    run's waveform at those instants within 0.76 A (bound 2 A; with rule and split off (2.x) the first-order
    turn-on reads up to 30 A off there)."""
    b = _three_phase_bridge(floating)
    runs = {}
    for dt in (1e-6, 1e-7):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = p.simulate(b, 0.06, engine="pwl", dt=dt, **RULE_SPLIT)
            s = {e["name"]: e["i_peak"] for e in p.device_loss_summary(b, r)}
        runs[dt] = r
        for d in ("Dta", "Dtb", "Dba", "Dbc"):
            assert s[d] == pytest.approx(0.7 / 4e-3, rel=1e-4), (dt, d, s[d])
    c, f = runs[1e-6], runs[1e-7]
    tc, tf = np.asarray(c.times), np.asarray(f.times)
    m = tc > 0.01
    for d in ("Dta", "Dtb", "Dtc", "Dba", "Dbb", "Dbc"):
        ic = np.asarray(c.i(d))[m]
        assert np.max(np.abs(ic - np.interp(tc[m], tf, np.asarray(f.i(d))))) <= 2.0, d
