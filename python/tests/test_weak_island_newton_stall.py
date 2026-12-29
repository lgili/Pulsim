"""A weakly held island no longer stalls the fixed engine's Newton when nominals are declared
(add-variable-nominal-and-units 5.2 / 4.2: pwl::newton_nominal_island_dx_ok).

The circuit is example 22's input stage cut to the stall: a floating 311 V / 60 Hz source into
a PWL diode bridge (1e-9 S off), 0.1 Ohm + 5 mH, a Shockley boost diode and a level-1 MOSFET
at 20 kHz / 10 %, onto 470 uF || 2 kOhm at 400 V. In DCM every bridge diode, the boost diode
and the MOSFET are off: {rp, x, sw} is held only by off devices (~3e-9 S).

Mechanism (measured 2026-12-29, macOS arm64; .scratch/n7/svd.py is the Jacobian's replica):
that Jacobian has two singular values at 5e-10 and 2.5e-9 S beside 2e4 (condition 3.7e13),
whose vectors are the common modes of {n1, n2} and {rp, x, sw}. The island's rows sum
10 S x 24 V terms that cancel to the hold's current, so a right side at the rows' round-off
moves the island by eps * 960 A / 3e-9 S = 7e-5 V, uniformly (6e-10 V apart inside it; 4e-14 V
on the bus): the engine's failing solves report ||dx|| 1.4e-6 .. 2.5e-4 V at rp / x, residual
at the bus row's round-off. Declared 400 V makes the step test 4e-7 V: still below that, so
2433 of 72306 solves (3.4 %) spent the 50-iteration budget (2851 undeclared), 184 accepted at
round-off. The 1 MOhm tie resolves the common mode to 6e-8 V: 0 at the budget.

The cure: with nominals declared, a step that fails only on node voltages passes when those
nodes form an island (couplings above 1e-6 * rho / nu inside, at or below it to the rest),
they moved together within the per-unknown test, and the hold's response to their common
step is within 16 eps of what the island's rows sum.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import pulsim as p

ISLAND = ("rp", "x", "sw", "n1", "n2")


def _stage(tie=None, nominal=400.0):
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
    if nominal is not None:
        for n in (*ISLAND, "bus"):
            b.set_nominal(n, nominal)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 20e-3, engine="pwl", dt=5e-7)
    ips = np.asarray(r.newton.iterations_per_solve)
    return float(np.mean(ips >= 50)), r


@pytest.fixture(scope="module")
def tied():
    return _stage(tie=1e6)


def test_a_tied_island_does_not_stall(tied):
    """The control: 1 MOhm from the island to ground (the known-limitations workaround)."""
    frac, r = tied
    assert frac <= 1e-3          # measured 0 of 57642
    assert r.newton_roundoff_accepts <= 5   # measured 0


def test_a_weakly_held_island_does_not_stall_newton(tied):
    frac, r = _stage()
    assert frac <= 1e-3          # measured 0.034 before the island test (2433 of 72306 solves)
    assert r.newton_roundoff_accepts <= 5   # measured 184 before
    assert r.newton.nominal_island_accepts > 0
    # The bus is not on the island. Referee 1: the same circuit undeclared, whose solves run
    # to the budget or to a round-off accept on the same equations.
    _, r0 = _stage(nominal=None)
    assert np.max(np.abs(r.v("bus") - r0.v("bus"))) <= 1e-6 * 400.0
    # Referee 2: the tied control, a different circuit: the tie carries up to 400 V / 1 MOhm
    # while the boost diode conducts, which moves the bus by 1.7e-6 of itself (measured
    # 6.8e-4 V); ten times that is the bound. A common mode accepted a volt off would read
    # the tie's whole current, 1e-4 of the load's, on the bus.
    _, rt = tied
    assert np.max(np.abs(r.v("bus") - rt.v("bus"))) <= 1e-5 * 400.0


def test_nothing_declared_takes_no_island_step():
    """The rule is the declared path's: undeclared, the count stays 0 (and the run is the
    one it was, bit for bit: the readings gate)."""
    _, r = _stage(nominal=None)
    assert r.newton.nominal_island_accepts == 0
