"""Shockley-diode flybacks on engine='trbdf2' at tight tolerances (round-off at h_min).

A coupled-inductor flyback (k = 0.98, 48 V, 250 kHz, 40 % duty) with an Is = 1e-12 A,
n = 1.2 output diode, with and without an RCD clamp. The values are written as the
YAML reader parses them (100u -> 100 * 1e-6 = 9.999999999999999e-05): these runs are
decided at round-off, so 1e-4 is a different circuit.
"""
import warnings

import numpy as np
import pulsim as p
import pytest

T_END, PER, ON = 40e-6, 4e-6, 1.6e-6


def build(clamp):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_transformer("T1", "vin", "drain", "sec", "gnd", 100 * 1e-6, 100 * 1e-6, 0.98)
    b.add_switch("S1", "drain", "gnd", 50.0, 1e-7)
    b.add_shockley_diode("Do", "sec2", "out", I_S=1e-12, n=1.2)
    b.add_resistor("Rs", "sec", "sec2", 1e-3)
    b.add_capacitor("Co", "out", "gnd", 10 * 1e-6)
    b.add_resistor("Ro", "out", "gnd", 10.0)
    b.add_pwm_voltage_source("Vg", "ctrl", "gnd", 12.0, 0.0, 250e3, 0.4, 0.0)
    if clamp:
        b.add_shockley_diode("Dc", "drain", "cl", I_S=1e-12, n=1.2)
        b.add_capacitor("Cc", "cl", "vin", 100 * 1e-9)
        b.add_resistor("Rc", "cl", "vin", 1e4)
    return b


def run(clamp, engine, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return p.simulate(build(clamp), T_END, engine=engine,
                          switch_fn=p.make_pwm_switch_fn(250e3, ON / PER, 0, 1), **kw)


def errors(r, ref, signals):
    """max |trbdf2 - pwl| / range at the smooth instants (> 20 ns from a gate edge)"""
    tr = np.asarray(ref.times)
    ph = np.mod(tr, PER)
    m = (np.minimum(ph, PER - ph) > 2e-8) & (np.abs(ph - ON) > 2e-8) & (tr > 0)
    out = {}
    for kind, name in signals:
        y, yr = (np.asarray(getattr(x, kind)(name)) for x in (r, ref))
        out[name] = np.max(np.abs(np.interp(tr[m], np.asarray(r.times), y) - yr[m])) / np.ptp(yr)
    return out


# The clamped flyback at rtol 1e-8 / atol 1e-12 aborted at 17.86 us (3.1.0 too): the
# output diode's turn-off drives h to h_min, where the clamp capacitor's 2C/h term
# makes vin's KCL unresolvable, so every solve is a round-off accept; one ended in a
# round-off cycle of ||dx|| (1.0e-6 A with 2.9e-5 A spikes at iterations 17 and 48)
# that the final window read as growing, and the solve was declined. Newton now
# keeps the last iterate that passed the acceptance test in the loop. Measured
# 2026-12-10 against pwl at dt = 0.5 ns (macOS arm64): v(out) 6.6e-6, v(cl) 2.5e-6,
# i(T1.p) 4.0e-6, i(T1.s) 5.0e-5 of range (the last at the 37.85 us turn-off). The
# bounds are ~4x. v(drain) is not compared: in the idle interval it floats behind
# 1e7 Ohm and two pwl runs (dt 1 ns, 0.5 ns) disagree there by 0.8 of its range.
# Still open: on 19 of 100 value draws (every R and C moved by -8..+8 steps of 2.2e-16)
# the same turn-off takes more than 130 round-off accepts in a row and the run stops
# with NewtonRoundoffBudgetExceeded; whether the nominal values do is a round-off draw.
@pytest.mark.xfail(strict=False, raises=p.NewtonRoundoffBudgetExceeded,
                   reason="round-off budget at the output diode's turn-off on ~1 in 5 draws (open)")
def test_clamped_flyback_tight_tolerance_runs_and_agrees_with_pwl():
    r = run(True, "trbdf2", rtol=1e-8, atol=1e-12)
    ref = run(True, "pwl", dt=5e-10)
    e = errors(r, ref, [("v", "out"), ("v", "cl"), ("i", "T1.p"), ("i", "T1.s")])
    bound = {"out": 3e-5, "cl": 1e-5, "T1.p": 2e-5, "T1.s": 2e-4}
    assert all(e[k] < bound[k] for k in bound), e
