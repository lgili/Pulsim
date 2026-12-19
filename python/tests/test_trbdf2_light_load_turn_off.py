"""trbdf2: a leaky diode into a light load turns off at its current zero.

An ON conductance-form diode counts as riding its boundary while its reverse current is
within a noise band (events::held_tolerance). That band carried an absolute g_off x 1 V, so a
load whose reverse current never got there (g_off x R >= 1) kept the diode ON for the whole
reverse half: g_off 1e-6 S into 1 MOhm read 0 V where the closed form is 0.159 V. The band is
now capped at 1e-3 of the diode's own peak forward signal
(since its turn-on or the last mode change: test_trbdf2_heavy_then_light_turn_off.py). Failing cells before the cap
(a4509c93, both integrators): g_off 1e-3 at every R (rel 1.5e-2 at 250 Ohm, 1.0 elsewhere),
1e-4 at 1 k (2.0e-3), 100 k and 1 M (1.0), 1e-6 at 100 k (2.0e-3) and 1 M (1.0); after: worst
rel 1.3e-5 (trbdf2), 5.4e-11 (esdirk43).
"""

import warnings

import numpy as np
import pytest

import pulsim as p

G_ON = 1e3


def _closed_form(g_off, r):
    # sine amplitude 1 V, V_th 0: the ON half is a divider g_on || R, the OFF half g_off || R
    k_on = G_ON / (G_ON + 1.0 / r)
    k_off = g_off / (g_off + 1.0 / r)
    return (k_on - k_off) / np.pi


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
@pytest.mark.parametrize("r", [250.0, 1e3, 1e5, 1e6])
@pytest.mark.parametrize("g_off", [1e-3, 1e-4, 1e-6, 1e-9])
def test_half_wave_average_matches_closed_form(g_off, r, integrator):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 1.0, 1e3)
    b.add_diode("D1", "a", "o", G_ON, g_off)
    b.add_resistor("R", "o", "gnd", r)
    kw = {"integrator": "esdirk43"} if integrator == "esdirk43" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end=2e-3, engine="trbdf2", **kw)
    cf = _closed_form(g_off, r)
    assert res.avg("v(o)", 0.0, 2e-3) == pytest.approx(cf, rel=1e-3)
    # the first turn-off at the current zero, 0.5 ms (measured at most 7.3e-11 s late, g_off
    # 1e-3 into 1 MOhm); the old band put it at 0.514 ms (g_off R 0.1) or never
    offs = [e.t_estimated for e in res.commutation_events if not e.new_state]
    assert offs and offs[0] == pytest.approx(0.5e-3, abs=1e-6)
