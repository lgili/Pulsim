"""Task 10.2: why trbdf2's central difference of dv_C(40 T)/dL is 5.9e-2 off at a 1e-6 step.

DCM buck of docs/tutorials/08-design-optimisation.md section 4 (24 V, 47 uF, 50 ohm,
D = 0.3, 100 kHz, conductance-form switch and diode), engine trbdf2 at defaults.
Prints the end value's change under 1..8 ulp changes of L (a smooth end value
moves 2.4e-17 V per ulp) at 20 T (before the DCM diode turn-offs) and 40 T, then
the same at 40 T on pwl (dt 1e-7) and on trbdf2 at rtol 1e-8: pwl's is the
round-off level; trbdf2's does not shrink with rtol (review of 2026-12-11).
"""
import numpy as np, pulsim as p, warnings
warnings.simplefilter("ignore"); print(p.__file__)
Vin, C, gon, goff, T = 24.0, 47e-6, 1e3, 1e-9, 1e-5
def run(L, n, **kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", Vin); b.add_switch("S", "vin", "sw", gon, goff); b.add_diode("D1", "gnd", "sw", gon, goff, 1e-6)
    b.add_inductor("L", "sw", "vout", L); b.add_capacitor("C", "vout", "gnd", C); b.add_resistor("RL", "vout", "gnd", 50.0)
    fn = p.make_pwm_switch_fn(1/T, 0.3, b.switch_index_of("S"), b.graph.num_switches)
    r = p.simulate(b, t_end=n*T, switch_fn=fn, **(kw or dict(engine="trbdf2")))
    return float(np.asarray(r.v("vout"))[-1])
L0=100e-6
for n in (20, 40):
    d = [run(L0*(1+r), n) - run(L0*(1-r), n) for r in (1e-6, 1e-5, 1e-4, 1e-3)]
    # if smooth: d is linear in r; the deviation from the slope fitted on the larger steps is the floor
    s = d[3] / (2e-3)
    print(n, "T: dv", ["%+.4e" % x for x in d], " dv - (fitted slope)·2r:", ["%+.2e" % (x - s*2*r) for x, r in zip(d, (1e-6, 1e-5, 1e-4, 1e-3))])
for n in (20, 40):
    base = run(L0, n)
    devs = [run(L0 + k * np.spacing(L0), n) - base for k in range(1, 9)]
    print(n, "T: v(L0 + k ulp) - v(L0), k = 1..8:", " ".join("%+.1e" % x for x in devs), " (smooth would be %.1e per ulp)" % (1758.1254 * np.spacing(L0)))
for lab, kw in (("pwl dt 1e-7", dict(engine="pwl", dt=1e-7)),
                ("trbdf2 rtol 1e-8", dict(engine="trbdf2", rtol=1e-8))):
    base = run(L0, 40, **kw)
    devs = [run(L0 + k * np.spacing(L0), 40, **kw) - base for k in range(1, 9)]
    print(lab, "40 T: v(L0 + k ulp) - v(L0), k = 1..8:", " ".join("%+.1e" % x for x in devs))
