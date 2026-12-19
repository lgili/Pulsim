"""esdirk43: a diode crossing seen only at the c = 1/2 stage of a fast decay is no crossing.

Light-load bridge (10 V, 50 Hz, V_th = 0.7, 1 uF || 100 kOhm, the source floating on 1 MOhm). At
each recharge the pair's turn-on charges C through 2 mOhm (tau 2 ns). ESDIRK43's c = 1/2 stage is
a trapezoid of h/2, R(z) = (1 + z/4)/(1 - z/4) < 0 for h > 8 tau: a 14 ns step read the pair's
current below zero at that stage while both step ends carried +0.9 mA. Located there, the pair
turned off 26 ns into its recharge, v_C stopped at 9.66 V instead of 10 V and the next recharges
were missed: the 40-60 ms average read 8.901 V against dsed's 9.137 V (-2.6 %). Such a crossing is
now re-stepped to the stage's instant and the step retaken at half length when the re-step does
not cross. Oracle: engine='dsed'. Measured: esdirk43 within 1.7e-7 V, trbdf2 within 1.3e-5 V.
"""

import warnings

import pytest

import pulsim as p


def _bridge():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "c", 0.0, 10.0, 50.0)
    b.add_resistor("Rg", "c", "gnd", 1e6)
    b.add_diode("D1", "a", "p", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D2", "c", "p", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D3", "n", "a", 1e3, 1e-9, V_th=0.7)
    b.add_diode("D4", "n", "c", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("C", "p", "n", 1e-6)
    b.add_resistor("RL", "p", "n", 1e5)
    return b


def _avg(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(_bridge(), t_end=60e-3, **kw)
    return r.avg("v(p)-v(n)", 40e-3, 60e-3)


@pytest.mark.parametrize("integrator", ["trbdf2", "esdirk43"])
def test_light_bridge_takes_every_recharge(integrator):
    ref = _avg(engine="dsed")
    kw = {"integrator": "esdirk43"} if integrator == "esdirk43" else {}
    # 1e-4 V: ~600x the esdirk43 gap, 8x trbdf2's; one missed recharge is 0.24 V
    assert abs(_avg(engine="trbdf2", **kw) - ref) <= 1e-4
