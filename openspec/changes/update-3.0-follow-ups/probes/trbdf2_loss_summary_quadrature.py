"""Task 13.15 diagnosis: device_loss_summary's quadrature on the trbdf2 gate-ramp run.

Circuit of probes/trbdf2_stateless_gate_ramp.py. For each step across the
turn-on and turn-off ramps: the sample trapezoid of p(Q) = v*i, the summary's
rule (pl_integral_product: the exact integral of the product of the per-step
lines of v and of i), and the reference (pwl dt 1 ns, p interpolated at the
step ends). Then the windowed totals at defaults and with the step capped.
Run: PYTHONPATH=build/python python3 <this file>
"""
import numpy as np

import pulsim as p
from pulsim import _pulsim as K

print(p.__file__)


def mk():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dc", "gnd", 24.0)
    b.add_resistor("RQ", "dc", "c", 10.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 0.0, 15.0, 0.0, 5e-5, 0.0, 1e-6, 1e-6)
    b.add_igbt_level1("Q", "c", "gnd", "g", V_T=5.0, kappa=4.0, v_knee=0.01)
    return b


rf = p.simulate(mk(), 2e-4, engine="pwl", dt=1e-9)
tf, pf = np.asarray(rf.times), np.asarray(rf["p(Q)"])


def ref(a, c):
    tt = np.union1d(tf[(tf > a) & (tf < c)], [a, c])
    return np.trapezoid(np.interp(tt, tf, pf), tt)


b = mk()
r = p.simulate(b, 2e-4, engine="trbdf2")
t, v, pq = np.asarray(r.times), np.asarray(r.v("c")), np.asarray(r["p(Q)"])
i = np.asarray(K.static_device_readings(b.graph, b.pool, np.asarray(r.states),
                                        int(b.branch_id_of("Q")))[0])
for label, (a, c) in (("turn-on", (0.0, 0.7e-6)), ("turn-off", (51.2e-6, 52.2e-6))):
    print(f"{label}:  t0 [us]  t1 [us]    v0     v1     i0     i1  | trap  line*line  ref [uJ]")
    for j in np.flatnonzero((t >= a) & (t < c)):
        h = t[j + 1] - t[j]
        tr = h * (pq[j] + pq[j + 1]) / 2
        ll = h * (2 * v[j] * i[j] + v[j] * i[j + 1] + v[j + 1] * i[j] + 2 * v[j + 1] * i[j + 1]) / 6
        print(f"         {t[j]*1e6:8.4f} {t[j+1]*1e6:8.4f} {v[j]:6.2f} {v[j+1]:6.2f} {i[j]:6.3f} {i[j+1]:6.3f}"
              f" | {tr*1e6:6.4f} {ll*1e6:6.4f} {ref(t[j], t[j+1])*1e6:6.4f}")

W = {"on": (0.0, 3e-6), "off": (4.9e-5, 5.4e-5), "all": (0.0, 2e-4)}
for kw in [{}, dict(dt=5e-8), dict(dt=1e-8)]:
    b2 = mk()
    r2 = p.simulate(b2, 2e-4, engine="trbdf2", **kw)
    t2, p2 = np.asarray(r2.times), np.asarray(r2["p(Q)"])
    out = []
    for w, (a, c) in W.items():
        tt = np.union1d(t2[(t2 > a) & (t2 < c)], [a, c])
        tr = np.trapezoid(np.interp(tt, t2, p2), tt)
        s = [d for d in p.device_loss_summary(b2, r2, t_from=a, t_to=c) if d["name"] == "Q"][0]["E_total"]
        R = ref(a, c)
        out.append(f"{w}: ref {R*1e6:.4f} summary {s/R-1:+.2%} trapezoid {tr/R-1:+.2%}")
    print(f"trbdf2 {str(kw):14s} n={len(t2):6d} | " + " | ".join(out))
