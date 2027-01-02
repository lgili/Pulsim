"""trbdf2: a PWM switch not connected to a light-load diode does not delay its turn-off.

The turn-off band of an ON diode (events::held_tolerance) is capped at 1e-3 of its forward
peak; the peak restarts at every committed mode change. That restart used to drop the band back
to the wide leakage band (g_off x 1 V) at every edge of ANY switch, so an edge just before the
current zero kept the diode on until the next edge: at 100.3 kHz up to 3.49 us late, average
-8.9e-5 (trbdf2) / -4.6e-5 (esdirk43) against -5.3e-5 / 1e-9 without the switch. Oracle: the
closed form (current zeros at (j + 1/2) ms, the average of the g_on / g_off divider).
"""

import warnings

import numpy as np
import pytest

import pulsim as p

G_ON, G_OFF, R = 1e3, 1e-6, 1e6
CF = (G_ON / (G_ON + 1 / R) - G_OFF / (G_OFF + 1 / R)) / np.pi


def _run(f_pwm, integrator):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 1.0, 1e3)
    b.add_diode("D1", "a", "o", G_ON, G_OFF)
    b.add_resistor("R", "o", "gnd", R)
    b.add_voltage_source("Vx", "x", "gnd", 1.0)   # the unrelated switch's own loop
    b.add_switch("S", "x", "y", 1e3, 1e-12)
    b.add_resistor("Ry", "y", "gnd", 1e3)
    fn = p.make_pwm_switch_fn(f_pwm, 0.5, b.switch_index_of("S"), b.graph.num_switches)
    kw = {"integrator": "esdirk43"} if integrator == "esdirk43" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = p.simulate(b, t_end=4e-3, engine="trbdf2", switch_fn=fn, **kw)
    return res, b.state_var_names().index("V(o)")


@pytest.mark.parametrize("f_pwm", [100.3e3, 99.7e3, 20.3e3, 7.7e3])
@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_unrelated_pwm_switch_keeps_turn_off_at_current_zero(integrator, f_pwm):
    res, iv = _run(f_pwm, integrator)
    t = np.asarray(res.times)
    vo = np.asarray(res.states)[:, iv]
    va = np.sin(2 * np.pi * 1e3 * t)
    on_v, off_v = G_ON / (G_ON + 1 / R), G_OFF / (G_OFF + 1 / R)
    for j in range(4):
        z = j * 1e-3 + 5e-4   # the current zero
        m = (t >= z) & (t < z + 5e-4)
        # first row off the ON divider by more than a tenth of the ON/OFF gap
        off = np.abs(vo[m] - va[m] * on_v) >= 0.1 * np.abs(va[m]) * (on_v - off_v) + 1e-12
        late = t[m][np.argmax(off)] - z
        # a delayed turn-off read 2.5-3.5 us here (35x the bound); 4e-10 s without the switch
        assert off.any() and late <= 1e-7, (j, late)
    # trbdf2's own bias without the switch is -5.3e-5 (its 5.5e-5 band); esdirk43's 1e-9
    band = 1e-5 if integrator == "esdirk43" else 5.5e-5
    assert res.avg("v(o)", 0.0, 4e-3) == pytest.approx(CF, rel=band, abs=0)
