"""Task 13.15: trbdf2 has no error signal on a circuit with no reactive state.

24 V, 10 Ohm, a Level-1 IGBT driven by a 0 -> 15 V gate pulse with 1 us
ramps (on at 0, off at 50 us), 200 us. No capacitor, no inductor: the
local error estimate is zero, the step grows to its cap whatever rtol
is, and the IGBT's switching energy is read off ~0.25 us samples of a
1 us ramp. Prints sample count, peak p(Q), sample-trapezoid energies and
device_loss_summary energies per window, against dt = 1 ns references.
Run: PYTHONPATH=build/python python3 <this file>
"""
import numpy as np

import pulsim as p

print(p.__file__)


def mk():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dc", "gnd", 24.0)
    b.add_resistor("RQ", "dc", "c", 10.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 0.0, 15.0, 0.0, 5e-5, 0.0, 1e-6, 1e-6)
    b.add_igbt_level1("Q", "c", "gnd", "g", V_T=5.0, kappa=4.0, v_knee=0.01)
    return b


W = {"on": (0.0, 3e-6), "off": (4.9e-5, 5.4e-5), "all": (0.0, 2e-4)}
for eng, kw in [("pwl", dict(dt=1e-9)), ("trbdf2", dict(dt=1e-9)), ("trbdf2", {}),
                ("trbdf2", dict(rtol=1e-9, atol=1e-12))]:
    b = mk()
    r = p.simulate(b, 2e-4, engine=eng, **kw)
    t, pq = np.asarray(r.times), np.asarray(r["p(Q)"])
    trap, summ = {}, {}
    for w, (a, c) in W.items():
        tt = np.union1d(t[(t > a) & (t < c)], [a, c])   # the window's own ends
        trap[w] = np.trapezoid(np.interp(tt, t, pq), tt)
        summ[w] = [d for d in p.device_loss_summary(b, r, t_from=a, t_to=c)
                   if d["name"] == "Q"][0]["E_total"]
    print(f"{eng:6s} {str(kw):32s} n={len(t):6d} peak {pq.max():7.3f} W | trapezoid "
          + " ".join(f"{w} {v * 1e6:8.4f}" for w, v in trap.items()) + " | summary "
          + " ".join(f"{w} {v * 1e6:8.4f}" for w, v in summ.items()) + " uJ")
try:
    p.simulate(mk(), 2e-4, engine="trbdf2", output_rtol=1e-8)
except Exception as e:  # the exact engine's output rule
    print("output_rtol on trbdf2:", type(e).__name__)
