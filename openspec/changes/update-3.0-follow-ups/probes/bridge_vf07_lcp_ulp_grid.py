"""13.21 / 13.22: the V_f = 0.7 single-phase bridge (bridge1_vf07) on engine='trbdf2' over a
17 x 17 grid of ulp draws of R and C. Prints, per mode, the draws where 'lcp' gives up its
chatter guard (mask_cycles), the default settle's chatter breaks, and the draws whose 'lcp'
mask sequence differs from the default's (test_lcp_bridges_on_trbdf2_commutate_as_the_default).
    PYTHONPATH=build/python python3 bridge_vf07_lcp_ulp_grid.py"""
import sys
import warnings
from pathlib import Path

import pulsim as p

sys.path.append(str(Path(__file__).resolve().parents[4] / "python"))
from tests.test_mode_trbdf2 import _masks, _without_pins  # noqa: E402

warnings.simplefilter("ignore")
GON, GOFF = 1e3, 1e-9


def build(kR, kC):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 100.0, 50.0, 0.0)
    for n, a, c in (("D1", "a", "p"), ("D3", "gnd", "p"), ("D2", "n", "a"), ("D4", "n", "gnd")):
        b.add_diode(n, a, c, GON, GOFF, 0.0, 0.7, form="conductance")
    b.add_capacitor("C", "p", "n", 1e-3 * (1 + kC * 2.2e-16))
    b.add_resistor("R", "p", "n", 100.0 * (1 + kR * 2.2e-16))
    return b


cycles, breaks, seq = [], [], []
for kR in (-5, 0, 4):
    for kC in range(-8, 9):
        r0 = p.simulate(build(kR, kC), t_end=0.2, engine="trbdf2")
        r1 = p.simulate(build(kR, kC), t_end=0.2, engine="trbdf2", mode_selection="lcp")
        if r1.diagnostics["mode_selection"]["mask_cycles"]:
            cycles.append((kR, kC))
        breaks.append(r0.stats.n_chatter_breaks)
        if _masks(r1) != _without_pins(_masks(r0)):
            seq.append((kR, kC))
print("lcp mask cycles:", cycles)
print("default chatter breaks per run: min", min(breaks), "max", max(breaks))
print("lcp vs default mask sequence differs on:", seq)
