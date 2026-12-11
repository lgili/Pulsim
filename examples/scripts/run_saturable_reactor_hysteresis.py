#!/usr/bin/env python3
"""Mains transformer core with Jiles-Atherton hysteresis: B-H loop family and inrush.

The no-load primary of a 50 Hz, 230 V transformer is its magnetising
branch: a winding on the core in series with the winding resistance.
The core is the in-loop Jiles-Atherton device
(``add_hysteretic_inductor``), so the B-H loop is the one the solver
used, read back with ``bh_loop(res)``.

Part 1, the loop family. The primary is driven at 25 %, 50 %, 75 %,
100 % and 110 % of rated voltage, energised at the voltage peak (no DC
flux offset), and the last of three cycles is read: peak B, peak H,
loop area (hysteresis energy per cycle) and the magnetising current.
Above rated the core enters saturation and the magnetising current
grows much faster than the voltage.

Part 2, residual-flux inrush. Rated voltage at the zero crossing (the
worst phase), with the core demagnetised (M0 = 0) and with a remanence
left by the previous shutdown (M0 = +0.8 M_s, the same polarity as the
first half-cycle's flux). The remanence adds to the flux swing and
drives the first cycle deep into saturation.

The winding resistance is 0.5 ohm, so V_pk/R = 650 A lies well above
both inrush peaks: the saturated core (its air-core reactance, about
0.32 ohm), not the resistor, sets them. (At 5 ohm the cap was 65 A and
the remanence case sat at 99.6 % of it.) The core is the shipped
``si_steel_m19`` Jiles-Atherton set, which gives mu_r of about 217 at
rated flux (1.48 T at 5426 A/m). That is an illustrative set, not a
datasheet M19 (real M19 is in the thousands), so the magnetising
currents below are larger than a real 230 V transformer's.

What you should see (measured)
------------------------------
Part 1 (last cycle; the loop areas move 0.13 % at dt = 5 us, the rest
less than 0.01 %):

      V/V_rated   B_pk [T]   H_pk [A/m]   loop [J/m^3]   I_pk [A]
        0.25       0.37       1054.3        451.7        0.904
        0.50       0.74       1883.0        980.2        1.614
        0.75       1.11       3060.7       1515.7        2.623
        1.00       1.48       5425.5       2051.8        4.650
        1.15       1.71       9295.6       2365.9        7.968

From rated to 115 % the voltage rises 15 % and the magnetising current
71 %: the knee of the core.

Part 2: first-cycle peak current 296.80 A from a demagnetised core
(the zero-crossing doubling of the flux alone saturates it), 533.04 A
from the 0.8 M_s remanence: the remanence makes the inrush 1.8 times
larger (both unchanged to the printed digit at dt = 10 and 5 us).
"""

from __future__ import annotations

import math

import numpy as np

import pulsim as p

V_RATED = 230.0 * math.sqrt(2.0)   # 230 V RMS
F_LINE = 50.0
R_WINDING = 0.5                    # winding + source resistance [ohm]
N_TURNS = 350
L_PATH = 0.30                      # mean magnetic path [m]
A_CORE = 20e-4                     # 20 cm^2
MATERIAL = "si_steel_m19"
DT = 20e-6                         # 1000 samples per cycle
LEVELS = (0.25, 0.5, 0.75, 1.0, 1.15)


def run(v_amp, phase, M0, cycles):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vmains", "a", "gnd", 0.0, v_amp, F_LINE, phase)
    b.add_resistor("Rw", "a", "n1", R_WINDING)
    core = p.add_hysteretic_inductor(
        b, name="L_core", from_node="n1", to_node="gnd",
        params=p.reference_material(MATERIAL), N_turns=N_TURNS,
        l_m=L_PATH, A_core=A_CORE, M0=M0)
    res = p.simulate(b, t_end=cycles / F_LINE, dt=DT)
    return core, res


def main():
    params = p.reference_material(MATERIAL)
    print(f"  {MATERIAL}: Ms = {params.Ms:.3e} A/m, a = {params.a:.1f}, "
          f"k = {params.k:.1f}, c = {params.c:.2f}, alpha = {params.alpha:.2e}")
    print("\n  Part 1: B-H loop family (last of 3 cycles, energised at the voltage peak)")
    print("      V/V_rated   B_pk [T]   H_pk [A/m]   loop [J/m^3]   I_pk [A]")
    for level in LEVELS:
        core, res = run(level * V_RATED, math.pi / 2, 0.0, 3)
        loop = core.bh_loop(res, period=1.0 / F_LINE)
        t = np.asarray(res.times)
        last = t >= t[-1] - 1.0 / F_LINE
        i_pk = float(np.max(np.abs(np.asarray(res.i("L_core"))[last])))
        print(f"        {level:4.2f}     {np.max(np.abs(loop.B[last])):5.2f}    "
              f"{np.max(np.abs(loop.H[last])):9.1f}    {loop.energy_per_cycle_per_m3:9.1f}"
              f"     {i_pk:6.3f}")

    print("\n  Part 2: inrush at the voltage zero crossing, rated voltage")
    for label, M0 in (("demagnetised (M0 = 0)", 0.0),
                      ("remanence (M0 = +0.8 Ms)", 0.8 * params.Ms)):
        _, res = run(V_RATED, 0.0, M0, 1)
        print(f"    {label:26s} first-cycle peak = "
              f"{float(np.max(np.abs(np.asarray(res.i('L_core'))))):6.2f} A")


if __name__ == "__main__":
    main()
