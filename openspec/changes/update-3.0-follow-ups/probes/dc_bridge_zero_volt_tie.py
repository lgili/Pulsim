"""Task 13.14: the DC operating point of a PWL diode bridge at 0 V never settles.

A single-phase bridge (ideal PWL diodes, V_th = 0) on a sine source that
is exactly 0 V at t_eval = 0, its DC side grounded through 1 kOhm (the
same fails with the DC side floating). The kernel's round rule
(SwitchedDiode::decide): an OFF diode turns ON when v >= V_th; an ON one
stays ON while i > 0. Part 2 replays that loop in Python, a diode as its
g_on / g_off conductance, from the all-off start, and prints each round.
Run: PYTHONPATH=build/python python3 <this file>
"""
import numpy as np

import pulsim as p

print(p.__file__)
G_ON, G_OFF = 1e3, 1e-9


def bridge(diode_as=None, v_th=0.0, amp=5.0, ground=True):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "p", "n", 0.0, amp, 50.0, 0.0)   # 0 V at t = 0
    b.add_resistor("Rn", "n", "gnd", 1.0)
    names = [("D1", "p", "k"), ("D2", "n", "k"), ("D3", "m", "p"), ("D4", "m", "n")]
    for k, (name, an, ca) in enumerate(names):
        if diode_as is None:
            b.add_diode(name, an, ca, G_ON, G_OFF, V_th=v_th)
        else:
            b.add_resistor(name, an, ca, 1.0 / (G_ON if diode_as[k] else G_OFF))
    b.add_resistor("RL", "k", "m", 100.0)
    if ground:
        b.add_resistor("Rg", "m", "gnd", 1e3)
    return b, names


print("== part 1: compute_dc_op on the bridge")
for label, kw in [("V_th 0, grounded", {}), ("V_th 0, floating DC side", dict(ground=False)),
                  ("V_th 1e-3", dict(v_th=1e-3)), ("V_th 0, t_eval 1 ms (2.9 V)", {})]:
    b, _ = bridge(**kw)
    try:
        x = p.compute_dc_op(b, **({"t_eval": 1e-3} if "t_eval" in label else {}))
        print(f"  {label:30s} solves, max |x| {np.abs(x).max():.3g}")
    except Exception as e:
        print(f"  {label:30s} {type(e).__name__}: {str(e)[:90]}")

print("== part 2: the round loop replayed (diode = conductance of its state)")
mask = [False] * 4
for rnd in range(6):
    b, names = bridge(diode_as=mask)
    x = p.compute_dc_op(b)
    nid = {n: (b.node_id_of(n) if n != "gnd" else None) for n in ("p", "n", "k", "m")}
    v = lambda n: 0.0 if nid[n] is None else float(x[nid[n]])
    nxt = []
    for k, (name, an, ca) in enumerate(names):
        vd = v(an) - v(ca)
        i = vd * (G_ON if mask[k] else G_OFF)
        nxt.append((i > 0) if mask[k] else (vd >= 0.0))
        print(f"  round {rnd} {name} {'ON ' if mask[k] else 'OFF'} v {vd:+.3e} V  i {i:+.3e} A"
              f" -> {'ON' if nxt[-1] else 'OFF'}")
    if nxt == mask:
        print("  settled"); break
    mask = nxt
