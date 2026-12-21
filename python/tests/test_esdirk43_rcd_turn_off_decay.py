"""esdirk43 on an RCD-clamped flyback: the clamp diode's located turn-off leaves 3.4e-5 A in
Lp, which flows into g_off (336 V right limit, a ps-scale mode). esdirk43 took one 0.35 us
step across it and its chord put 7.36 V on avg v(d) (53.59 V). Oracle: the volt-second
balance avg v(d) = 48 - (Lp i_p + M i_s)(T)/T (trbdf2 46.336, dsed 46.337); 0.2 V allows the
long-step chord rest of esdirk43's other rows (46.237 after the fix)."""
import warnings

import numpy as np
import pytest

import pulsim as p


def _flyback_rcd(Lp=200e-6):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 48.0)
    b.add_inductor("Lp", "vin", "d", Lp)
    b.add_inductor("Ls", "s", "gnd", Lp)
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


@pytest.mark.parametrize("Lp", [20e-6, 200e-6, 2e-3])
@pytest.mark.parametrize("idle", [False, True], ids=["alone", "idle_inductor"])
def test_esdirk43_rcd_flyback_volt_seconds(idle, Lp):
    # an idle 1 mH inductor elsewhere (0 A throughout) switched the short steps off when the
    # trigger took the smallest current of every inductor: +10.14 V. At Lp = 20 uH the leftover
    # is 2.9e-7 of Lp's peak, under the next trigger's 1e-6 ratio: +11.92 V. The trigger now
    # asks whether the turn-off is a commutation (the BE pair's fitted slow current above the
    # solver's tolerance), not how large the leftover is
    b, fn = _flyback_rcd(Lp)
    if idle:
        b.add_inductor("Lidle", "x", "gnd", 1e-3)
        b.add_resistor("Rx2", "x", "gnd", 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = p.simulate(b, 1e-3, engine="trbdf2", integrator="esdirk43", switch_fn=fn)
    x = np.asarray(r.states)[-1]
    n = list(b.state_var_names())
    lam = Lp * x[n.index("I(Lp)")] + 0.98 * Lp * x[n.index("I(Ls)")]
    assert float(r.avg("v(d)")) == pytest.approx(48.0 - lam / 1e-3, abs=0.2)


@pytest.mark.parametrize("case", ["cl_buck_pi", "cl_buck_aggressive_pi"])
def test_esdirk43_closed_loop_buck_flux_balance(case):
    """The inductor's own balance over the run: int v_L dt = L*(i(T) - i(0)) (i(0) = 0), so
    avg v(n_l) - avg v(n_esr) = L*i(T)/T, whatever the duty sequence the loop chose. A DCM
    turn-off left 1e-5 A in g_off (cl_buck_pi): its right limit holds v(sw) = 0 V, and a
    0.5 us chord from there to the decayed v(sw) = 5 V read avg v_L -2.74e-3 V for -8.7e-14 V
    when the commutation test replaced the leftover ratio instead of joining it."""
    pytest.importorskip("yaml")
    import sys
    from pathlib import Path
    bench = Path(__file__).resolve().parents[2] / "benchmarks"
    sys.path[:0] = [str(bench / "tools"), str(bench)]
    import v1_reader  # noqa: PLC0415

    c = v1_reader.load(bench / f"circuits/closed_loop/{case}.yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b, sfn, obs = c.build()
        r = p.simulate(b, c.t_end, engine="trbdf2", integrator="esdirk43", switch_fn=sfn,
                       step_observer=obs, t_start=c.t_start)
    n = list(b.state_var_names())
    L = 10e-6   # L1 in both files, ic 0
    i_end = float(np.asarray(r.states)[-1][n.index("I(L1)")])
    vl = float(r.avg("v(n_l)")) - float(r.avg("v(n_esr)"))
    # 1e-4 V: 1/27 of the chord's error; the run with the short steps closes it to 7.3e-6 V
    assert vl == pytest.approx(L * i_end / (c.t_end - c.t_start), abs=1e-4)
