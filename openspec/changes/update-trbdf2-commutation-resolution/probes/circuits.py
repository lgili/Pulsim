"""The circuits of update-trbdf2-commutation-resolution's probes (shared)."""
import numpy as np

import pulsim as p


def gate_ramp():
    """24 V, 10 ohm, Level-1 IGBT, 0 -> 15 V gate, 1 us ramps (on at 0, off at 51 us), 200 us."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dc", "gnd", 24.0)
    b.add_resistor("RQ", "dc", "c", 10.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 0.0, 15.0, 0.0, 5e-5, 0.0, 1e-6, 1e-6)
    b.add_igbt_level1("Q", "c", "gnd", "g", V_T=5.0, kappa=4.0, v_knee=0.01)
    return b


def mos_l1():
    """update-linear-time-assembly/probes/golden_baseline.py `mos_l1` (100 ns ramps, 10 us period)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdd", "vdd", "gnd", 24.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 0.0, 10.0, 0.0, 5e-6, 10e-6, 1e-7, 1e-7)
    b.add_mosfet_level1("M1", "sw", "gnd", "g", 5.0, 3.0)
    b.add_inductor("L", "vdd", "sw", 100e-6)
    b.add_resistor("Rs", "sw", "out", 1.0)
    b.add_capacitor("C", "out", "gnd", 1e-6)
    b.add_resistor("RL", "out", "gnd", 20.0)
    return b


T_LEG, TD_LEG, TR_LEG = 50e-6, 300e-9, 100e-9


def igbt_leg():
    """Level-1 IGBT half-bridge leg, PWL antiparallel diodes, 5 A into 1 mH to a 200 V
    midpoint, 20 kHz, 100 ns gate ramps, 300 ns dead time; Q1 turns on at 150.3 us and
    off at 175.0 us in the fourth period."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dc", "gnd", 400.0)
    b.add_voltage_source("Vmid", "mid", "gnd", 200.0)
    T, td, tr = T_LEG, TD_LEG, TR_LEG
    w = T / 2 - td - 2 * tr
    b.add_pulse_voltage_source("Vgh", "gh", "sw", 0.0, 15.0, td, w, T, tr, tr)
    b.add_pulse_voltage_source("Vgl", "gl", "gnd", 0.0, 15.0, T / 2 + td, w, T, tr, tr)
    b.add_igbt_level1("Q1", "dc", "sw", "gh", V_T=5.0, kappa=4.0, v_knee=0.01)
    b.add_igbt_level1("Q2", "sw", "gnd", "gl", V_T=5.0, kappa=4.0, v_knee=0.01)
    b.add_diode("D1", "sw", "dc", 1e3, 1e-9)
    b.add_diode("D2", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "mid", 1e-3, 5.0)
    return b


def buck_l1(caps=False):
    """48 V buck, Level-1 MOSFET high side with a gate RC (5 ohm, 1 nF), Shockley freewheel
    diode, 47 uH (i0 8 A), 20 uF || 2.5 ohm, 100 kHz, 20 ns gate ramps. No capacitance at
    the switch node unless `caps` (Cgd 100 pF, Cds 200 pF). From the third-lot review
    (`work/loss_ref.py`)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet_level1("Q", "vin", "sw", "g", 1.43, 3.0, 0.0, 15.0, False)
    b.add_pulse_voltage_source("Vg", "drv", "sw", 0.0, 12.0, 0.0, 4e-6, 1e-5, 20e-9, 20e-9)
    b.add_resistor("Rg", "drv", "g", 5.0)
    b.add_capacitor("Cgs", "g", "sw", 1e-9)
    b.add_shockley_diode("D", "gnd", "sw")
    b.add_inductor("L", "sw", "out", 47e-6, i0=8.0)
    b.add_capacitor("C", "out", "gnd", 20e-6)
    b.add_resistor("RL", "out", "gnd", 2.5)
    if caps:
        b.add_capacitor("Cgd", "g", "vin", 100e-12)
        b.add_capacitor("Cds", "vin", "sw", 200e-12)
    return b


# (builder factory, t_end, device, {window: (a, c)}, gate ramps [(start, length)] in the run)
CASES = {
    "gate_ramp": (gate_ramp, 2e-4, "Q", {"on": (0.0, 3e-6), "off": (4.9e-5, 5.4e-5), "all": (0.0, 2e-4)},
                  [(0.0, 1e-6), (51e-6, 1e-6)]),
    "mos_l1": (mos_l1, 2e-4, "M1", {"on": (190e-6, 191e-6), "off": (195e-6, 196e-6), "all": (0.0, 2e-4)},
               [(k * 10e-6, 1e-7) for k in range(20)] + [(k * 10e-6 + 5.1e-6, 1e-7) for k in range(20)]),
    "igbt_leg": (igbt_leg, 2e-4, "Q1", {"on": (150.2e-6, 151.5e-6), "off": (174.8e-6, 176.5e-6),
                                        "all": (0.0, 2e-4)},
                 [(k * T_LEG + off, TR_LEG) for k in range(4)
                  for off in (TD_LEG, T_LEG / 2 - TR_LEG, T_LEG / 2 + TD_LEG, T_LEG - TR_LEG)]),
    "buck_l1": (buck_l1, 1e-4, "Q", {"on90": (89.9e-6, 91e-6), "off94": (93.9e-6, 95e-6),
                                     "off74": (73.9e-6, 75e-6), "last5": (50e-6, 1e-4)},
                [(k * 1e-5 + off, 2e-8) for k in range(10) for off in (0.0, 4.02e-6)]),
}


def energy_summary(b, r, name, a, c):
    return [d for d in p.device_loss_summary(b, r, t_from=a, t_to=c) if d["name"] == name][0]["E_total"]


def energy_trap(r, name, a, c):
    t = np.asarray(r.times)
    pw = np.asarray(r[f"p({name})"])
    tt = np.union1d(t[(t > a) & (t < c)], [a, c])
    return float(np.trapezoid(np.interp(tt, t, pw), tt))


def add_ramp_breakpoints(b, ramps, n, period=0.0):
    """Emulate a step bound of ramp/n inside each ramp: dummy pulse sources (on their own
    node, 1 kohm to ground) whose corners fall every ramp/n inside it. A pulse with
    pulse_width 0 adds no width cap; period 0 adds no period cap."""
    k = 0
    for (t0, L) in ramps:
        d = L / n
        for j in range(0, n, 2):   # corners at t0 + j d, + (j+1) d, + (j+2) d
            node = f"bp{k}"
            b.add_pulse_voltage_source(f"Vbp{k}", node, "gnd", 0.0, 1.0, t0 + j * d, 0.0, period, d, d)
            b.add_resistor(f"Rbp{k}", node, "gnd", 1e3)
            k += 1
    return b
