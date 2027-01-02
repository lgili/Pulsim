"""13.25: a 48 V Level-1 MOSFET buck whose gate source (drv -> sw, floating on the switch
node) has ideal edges aborts at t = 0 on engine='trbdf2' for periods up to 100 us (K <= 10; a 20 ns ramp runs)
("Newton failed at t = 0.000000 with h already at h_min", worst at the current through
Vg); interp_tol=0 the same; 300 us and longer periods run; pwl at dt 1 ns runs.
    PYTHONPATH=build/python python3 trbdf2_ideal_gate_edge_t0_abort.py"""
import warnings

import pulsim as p

warnings.simplefilter("ignore")
print(p.__file__)


def mk(K, ramp=0.0):
    tp = 1e-5 * K
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_mosfet_level1("Q", "vin", "sw", "g", 1.43, 3.0, 0.0, 15.0, False)
    b.add_pulse_voltage_source("Vg", "drv", "sw", 0.0, 12.0, 0.0, 0.4 * tp, tp, ramp, ramp)
    b.add_resistor("Rg", "drv", "g", 5.0)
    b.add_capacitor("Cgs", "g", "sw", 1e-9)
    b.add_shockley_diode("D", "gnd", "sw")
    b.add_inductor("L", "sw", "out", 47e-6 * K, i0=8.0)
    b.add_capacitor("C", "out", "gnd", 20e-6 * K, c0=19.2)
    b.add_resistor("RL", "out", "gnd", 2.5)
    return b, 3 * tp


for K in (1, 3, 10, 30, 100):
    for ramp in (0.0, 20e-9):
        b, t_end = mk(K, ramp)
        try:
            r = p.simulate(b, t_end, engine="trbdf2")
            print(f"K={K:<4} ramp={ramp:g}: ran, {len(r.times)} rows")
        except Exception as e:  # noqa: BLE001 - the probe reports the abort
            print(f"K={K:<4} ramp={ramp:g}: {type(e).__name__}: {str(e)[:110]}")
