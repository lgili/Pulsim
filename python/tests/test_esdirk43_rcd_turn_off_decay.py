"""esdirk43 on an RCD-clamped flyback: the clamp diode's located turn-off leaves 3.4e-5 A in
Lp, which flows into g_off (336 V right limit, a ps-scale mode). esdirk43 took one 0.35 us
step across it and its chord put 7.36 V on avg v(d) (53.59 V). Oracle: the volt-second
balance avg v(d) = 48 - (Lp i_p + M i_s)(T)/T (trbdf2 46.336, dsed 46.337); 0.2 V allows the
long-step chord rest of esdirk43's other rows (46.237 after the fix)."""
import warnings

import numpy as np
import pytest

import pulsim as p


def _flyback_rcd():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_inductor("Lp", "vin", "d", 200e-6)
    b.add_inductor("Ls", "s", "gnd", 200e-6)
    b.add_inductor_coupling("Lp", "Ls", 0.98)
    b.add_switch("S", "d", "gnd", 1e2, 1e-7)
    b.add_diode("Dc", "d", "cl", 1e2, 1e-7, 0.0)
    b.add_capacitor("Ccl", "vin", "cl", 100e-9)
    b.add_resistor("Rcl", "vin", "cl", 2e3)
    b.add_diode("Dr", "gnd", "s", 1e2, 1e-7, 0.0)
    b.add_capacitor("Co", "s2", "gnd", 47e-6)
    b.add_resistor("Rx", "s", "s2", 1e-3)
    b.add_resistor("Rl", "s2", "gnd", 20.0)
    fn = p.make_pwm_switch_fn(frequency=100e3, duty=0.4, switch_idx=0,
                              num_switches=b.graph.num_switches)
    return b, fn


@pytest.mark.parametrize("idle", [False, True], ids=["alone", "idle_inductor"])
def test_esdirk43_rcd_flyback_volt_seconds(idle):
    # an idle 1 mH inductor elsewhere (0 A throughout) switched the short steps off when the
    # trigger took the smallest current of every inductor: +10.14 V
    b, fn = _flyback_rcd()
    if idle:
        b.add_inductor("Lidle", "x", "gnd", 1e-3)
        b.add_resistor("Rx2", "x", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, engine="trbdf2", integrator="esdirk43", switch_fn=fn)
    x = np.asarray(r.states)[-1]
    n = list(b.state_var_names())
    lam = 200e-6 * x[n.index("I(Lp)")] + 0.98 * 200e-6 * x[n.index("I(Ls)")]
    assert float(r.avg("v(d)")) == pytest.approx(48.0 - lam / 1e-3, abs=0.2)
