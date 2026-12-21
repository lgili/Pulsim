"""Q2: candidate designs emulated post hoc on the three circuits.

Usage: designs.py CASE [DESIGN,...]. Rows: today (the default run, its own summary / trapezoid, and the
emulation of it from the reference on the same grid), then per design and tolerance the
number of default steps that fail the test, the predicted accepted-step count, and the
energies (summary rule / trapezoid) against the reference, per window."""
import sys
import time
import warnings

import numpy as np

import pulsim as p

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from circuits import CASES, energy_summary, energy_trap  # noqa: E402
from posthoc import Truth, grid_energies, make_test, predicted_grid  # noqa: E402

print(p.__file__)
warnings.simplefilter("ignore")
case = sys.argv[1]
mk, t_end, dev, W, ramps = CASES[case]
DEV_NODES = {"gate_ramp": ("c", "gnd"), "mos_l1": ("sw", "gnd"), "igbt_leg": ("dc", "sw"), "buck_l1": ("vin", "sw")}[case]
REF_DT = {"gate_ramp": 1e-9, "mos_l1": 1e-9, "igbt_leg": 2e-10, "buck_l1": 1e-10}[case]

b0 = mk()
r0 = p.simulate(b0, t_end=t_end, engine="trbdf2")
bR = mk()
rR = p.simulate(bR, t_end=t_end, engine="trbdf2", dt=REF_DT)
E_ref = {w: energy_summary(bR, rR, dev, a, c) for w, (a, c) in W.items()}
T = Truth(rR, bR, dev, DEV_NODES)
t0 = np.asarray(r0.times)
n0 = int(np.sum(np.diff(t0) > 0))


def fmt(E):
    return " | ".join(f"{w} {E[w][0] / E_ref[w] - 1:+7.2%} / {E[w][1] / E_ref[w] - 1:+7.2%}" for w in W)


print(f"== {case}: reference trbdf2 dt {REF_DT:g}: " + ", ".join(f"{w} {e*1e6:.4f} uJ" for w, e in E_ref.items()))
E_today = {w: (energy_summary(b0, r0, dev, a, c), energy_trap(r0, dev, a, c)) for w, (a, c) in W.items()}
print(f"{'today (run)':26s} steps {n0:7d}           | {fmt(E_today)}")
print(f"{'today (emulated)':26s} steps {n0:7d}           | {fmt(grid_energies(T, t0, W))}")
for N in (20, 100):
    pts = np.concatenate([t0] + [s + L * np.arange(1, N) / N for (s, L) in ramps])
    g = np.unique(pts)
    print(f"{'(c) ramp/' + str(N):26s} steps {len(g)-1:7d}           | {fmt(grid_energies(T, g, W))}")
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
for design, taus in (("a_lte", (None,)), ("b_states", (1e-2, 1e-3)), ("b_states_run", (1e-3,)), ("b_states_kind", (1e-3, 1e-4)), ("b_nodes", (1e-2, 1e-3, 1e-4)), ("b_nodes_i", (1e-2, 1e-3)),
                     ("d_power", (1e-2, 1e-3))):
    if ONLY and design not in ONLY:
        continue
    for tau in taus:
        t1 = time.time()
        g, nf = predicted_grid(t0, make_test(T, design, tau))
        lab = f"({design[0]}) {design}" + ("" if tau is None else f" tau {tau:g}")
        print(f"{lab:26s} steps {len(g)-1:7d} fail {nf:5d} | {fmt(grid_energies(T, g, W))}  [{time.time()-t1:.0f} s]",
              flush=True)
