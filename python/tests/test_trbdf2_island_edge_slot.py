"""trbdf2: a gate edge's capacitor slot in a floating island is read above the probe's round-off.

Flyback (24 V, 200 uH / 200 uH, k 0.95, 100 kHz, D 0.4) whose secondary is tied to ground by one
1 MOhm resistor. The 2 fs edge probe holds that island at the solve's round-off common mode
(sec_gnd 1.07e5 V at the 790 us turn-on), so Cout's voltage is a difference of two 1e5 V values
and its slot 2C/h·dv read 1.138 A for the true 0.376 A: the next 153 ns step moved vout 0.88 mV
against dsed (8.4x rtol·|v|), on 9 of 61 ulp draws. Such a slot is now read from a longer probe.
Oracle: dsed at dt = 1e-9.
"""

import warnings

import numpy as np
import pytest

import pulsim as p

# the ulp draw that showed it (fuzz seed 1 on top of 1 + k·2.2e-16, k = 4, -3, -5)
C_OUT, R_L, R_TIE = 4.700000000000011e-05, 9.99999999999998, 999999.9999999991


def _run(engine, **kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw_pri", "sec_gnd", "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", "sec_gnd", C_OUT)
    b.add_resistor("R_L", "vout", "sec_gnd", R_L)
    b.add_resistor("R_tie0", "sec_gnd", "gnd", R_TIE)
    pwm = p.make_pwm_switch_fn(100e3, 0.40, b.switch_index_of("Q1"), b.graph.num_switches)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(b, t_end=2e-3, engine=engine, switch_fn=pwm, **kw)


def test_island_edge_slot_keeps_each_step_on_dsed():
    res, ex = _run("trbdf2"), _run("dsed", dt=1e-9)
    t, te = np.asarray(res.times), np.asarray(ex.times)
    d = np.asarray(res.v("vout")) - np.interp(t, te, np.asarray(ex.v("vout")))
    steps = np.diff(t) > 1e-9   # the steps, not the zero-width edge rows
    # what one step adds to vout's error: measured 1.5e-6 V at most over seeds 0..60; the poisoned
    # slot added 8.8e-4 V (Cout's 0.76 A slot error over 153 ns, 0.76*153e-9/(2*47e-6) = 1.2e-3)
    assert np.abs(np.diff(d))[steps].max() <= 2e-4
