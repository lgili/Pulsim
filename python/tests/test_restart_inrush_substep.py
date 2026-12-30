"""pwl (round 64a-8; on by default since 64a-10, PULSIM_INRUSH_SUBSTEP=0 turns it off): an inrush inside one restart step
(dt >~ the charging time constant) is sub-stepped, so the products read after the run and in
the loop match the exact engine.

Oracle: engine='dsed' at dt 1e-9 (review_2026-12-27k, measured again 2026-12-28 on 33a06896e).
On 33a06896e the step was read on one line: half-wave p(D) 7.704 W (+50 %), bridge p(D1)
30.52 W (+45 %), three-phase p(Dah) 0.0794 W (-97 %: the inrush ended before stage 1 and the
whole step was read in the end's mode), a 100 uF bank closed at 1 us p(S) +26 %. Bounds: 1 %
(the defect is 26-97 %). The judge must not fire on a diode turn-off: three-phase with 50 uH
line inductors keeps v(p) rms at the exact value (a 1.4 ps sub-stepping read 160.86 V).
"""
import math
import warnings

import pytest

import pulsim as p


@pytest.fixture(autouse=True)
def _judge_on(monkeypatch):
    monkeypatch.setenv("PULSIM_INRUSH_SUBSTEP", "1")


def _hw():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 24.0, 100.0, 1.0)
    b.add_diode("D", "a", "out", 200.0, 1e-6)
    b.add_capacitor("C", "out", "gnd", 1e-3, 0.0)
    b.add_resistor("R", "out", "gnd", 100.0)
    return b, 0.04, 10e-6, "p(D)", 5.126313   # dsed


def _bridge():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "b", 0.0, 325.0, 50.0, 0.3)
    b.add_diode("D1", "a", "p", 100.0, 1e-7, V_f=0.8)
    b.add_diode("D2", "b", "p", 100.0, 1e-7, V_f=0.8)
    b.add_diode("D3", "gnd", "a", 100.0, 1e-7, V_f=0.8)
    b.add_diode("D4", "gnd", "b", 100.0, 1e-7, V_f=0.8)
    b.add_capacitor("C", "p", "gnd", 470e-6, 0.0)
    b.add_resistor("R", "p", "gnd", 200.0)
    return b, 0.06, 20e-6, "p(D1)", 21.031576   # dsed


def _three():
    b = p.CircuitBuilder()
    for k, ph in enumerate("abc"):
        b.add_sine_voltage_source("V" + ph, "s" + ph, "gnd", 0.0, 100.0, 50.0, 0.2 - 2 * math.pi * k / 3)
        b.add_diode("D%sh" % ph, "s" + ph, "p", 200.0, 1e-7)
        b.add_diode("D%sl" % ph, "n", "s" + ph, 200.0, 1e-7)
    b.add_capacitor("C", "p", "n", 1e-3, 0.0)
    b.add_resistor("R", "p", "n", 50.0)
    return b, 0.04, 20e-6, "p(Dah)", 2.424629   # dsed


def _bank():
    b = p.CircuitBuilder()
    b.add_voltage_source("V", "in", "gnd", 100.0)
    b.add_resistor("Rc", "in", "a", 1.0)
    b.add_capacitor("C1", "a", "gnd", 100e-6, 100.0)
    b.add_switch("S", "a", "b", 1e2, 1e-9)
    b.add_diode("D", "b", "c", 1e3, 1e-9)
    b.add_capacitor("C2", "c", "gnd", 100e-6, 0.0)
    b.add_resistor("R2", "c", "gnd", 50.0)
    sw = p.make_pwm_switch_fn(500.0, 0.6, b.switch_index_of("S"), b.graph.num_switches, 10.3e-6)
    return b, 1e-3, 1e-6, "p(S)", 228.664, sw   # dsed (review_2026-12-28a/work/c_dsed.json)


@pytest.mark.parametrize("make", [_hw, _bridge, _three, _bank],
                         ids=["half_wave", "bridge", "three_phase", "bank_1us"])
def test_an_inrush_at_a_coarse_step_reads_the_exact_loss(make):
    b, t_end, dt, probe, exact, *sw = make()
    kw = dict(switch_fn=sw[0]) if sw else {}
    rec = p.Recorder("r", [probe], keep="none", windows=[(0.0, t_end)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, t_end, engine="pwl", dt=dt, recorders=[rec], **kw)
    assert r.counters["restart_substeps"] > 0
    assert abs(r.avg(probe) - exact) < 1e-2 * exact
    assert abs(r.recorded["r"].windows[probe]["avg"][0] - exact) < 1e-2 * exact


def test_a_diode_turn_off_behind_line_inductors_is_not_sub_stepped():
    b = p.CircuitBuilder()
    for k, ph in enumerate("abc"):
        b.add_sine_voltage_source("V" + ph, "s" + ph, "gnd", 0.0, 100.0, 50.0, 0.2 - 2 * math.pi * k / 3)
        b.add_inductor("L" + ph, "s" + ph, ph, 50e-6, 0.0)
        b.add_diode("D%sh" % ph, ph, "p", 200.0, 1e-7)
        b.add_diode("D%sl" % ph, "n", ph, 200.0, 1e-7)
    b.add_capacitor("C", "p", "n", 1e-3, 0.0)
    b.add_resistor("R", "p", "n", 50.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 0.04, engine="pwl", dt=20e-6)
    # dsed 110.846 V; the judge firing on the L*g_off turn-off mode read 160.86 V
    assert abs(r.rms("v(p)", 0.0, 0.04) - 110.846) < 1e-2 * 110.846
