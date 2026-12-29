"""A weakly held island stalls the fixed engine's Newton even with nominals declared
(add-variable-nominal-and-units 5.2 leftover; the cure is structural: set the island's common
mode from its summed KCL, step/weak_group_cm.hpp, built on another line for trbdf2).

The circuit is example 22's input stage cut to the stall: a floating 311 V / 60 Hz source into
a PWL diode bridge (1e-9 S off), 0.1 Ohm + 5 mH, a Shockley boost diode and a level-1 MOSFET
at 20 kHz / 10 %, onto 470 uF || 2 kOhm at 400 V. In DCM every bridge diode, the boost diode
and the MOSFET are off: {rp, x, sw} is held only by off devices (~1e-9 S) and its common
mode is resolved to the rows' round-off over that hold. Measured 2026-12-29 (macOS arm64),
20 ms at dt 0.5 us, 400 declared on every node of the island and the bus:
2433 of 72306 Newton solves (3.4 %) end at the 50-iteration budget (2851 / 3.97 % undeclared),
184 accepted at round-off, in 0.55 s. Controls: a PWL boost diode (10 at budget), no bridge
(0), or 1 MOhm from sw to ground (0 at budget, 0 round-off accepts) remove it: the island's
hold, not the nominal, decides.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p


def _stage(tie=None):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V1", "n1", "n2", 0.0, 311.0, 60.0, 0.0)
    for name, a, k in (("Da", "n1", "rp"), ("Db", "n2", "rp"), ("Dc", "gnd", "n1"),
                       ("Dd", "gnd", "n2")):
        b.add_diode(name, a, k, 1e3, 1e-9, 0.7, form="conductance")
    b.add_resistor("Rl0", "rp", "x", 0.1)
    b.add_inductor("L", "x", "sw", 5e-3)
    b.add_shockley_diode("Db0", "sw", "bus", 1e-14, 1.0, 0.025852, 1e-9)
    b.add_pwm_voltage_source("Vg", "g", "gnd", 12.0, 0.0, 20e3, 0.1)
    b.add_mosfet_level1("Q", "sw", "gnd", "g", 0.1, 2.0, 0.0, 15.0, False)
    b.add_capacitor("C", "bus", "gnd", 470e-6, 400.0)
    b.add_resistor("R", "bus", "gnd", 2000.0)
    if tie is not None:
        b.add_resistor("Rtie", "sw", "gnd", tie)
    for n in ("rp", "x", "sw", "n1", "n2", "bus"):
        b.set_nominal(n, 400.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 20e-3, engine="pwl", dt=5e-7)
    ips = np.asarray(r.newton.iterations_per_solve)
    return float(np.mean(ips >= 50)), r


def test_a_tied_island_does_not_stall():
    """The control: 1 MOhm from the island to ground (the known-limitations workaround)."""
    frac, r = _stage(tie=1e6)
    assert frac <= 1e-3          # measured 0 of 57642
    assert r.newton_roundoff_accepts <= 5   # measured 0


@pytest.mark.xfail(strict=False, raises=AssertionError,
                   reason="weak island common mode: needs the summed-KCL common-mode step "
                   "(step/weak_group_cm.hpp), not in this tree")
def test_a_weakly_held_island_does_not_stall_newton():
    frac, r = _stage()
    assert frac <= 1e-3          # measured 0.034 (2433 of 72306 solves at the budget)
    assert r.newton_roundoff_accepts <= 5   # measured 184
