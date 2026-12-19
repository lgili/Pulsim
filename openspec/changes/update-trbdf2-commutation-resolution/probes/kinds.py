"""Q5: device_loss_summary at trbdf2 defaults against refined runs (pwl and trbdf2 at a fine
step) for the device kinds not covered by the three circuits: a Shockley-diode rectifier
and a PWL switch + PWL diode buck (the most common user circuit)."""
import warnings

import numpy as np

import pulsim as p

print(p.__file__)
warnings.simplefilter("ignore")


def rectifier():
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("Vs", "a", "gnd", 0.0, 10.0, 50.0, 0.0)
    b.add_resistor("Rs", "a", "x", 0.5)
    b.add_shockley_diode("D", "x", "k", I_S=1e-12, n=1.0, V_T=0.025852, G_min=1e-12, BV=100.0)
    b.add_capacitor("C", "k", "gnd", 1e-3)
    b.add_resistor("RL", "k", "gnd", 20.0)
    return b, None


def buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_switch("S", "vin", "sw", 1e3, 1e-9)
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 5.0)
    return b, p.make_pwm_switch_fn(1e5, 0.5, b.switch_index_of("S"), b.graph.num_switches)


for title, mk, t_end, W, fine, devs in (
        ("Shockley rectifier (10 V, 50 Hz, 1 mF || 20 ohm)", rectifier, 0.1,
         {"cycle": (0.08, 0.1), "all": (0.0, 0.1)}, 1e-6, ("D",)),
        ("PWL buck (24 V, 100 kHz, D 0.5, 5 ohm)", buck, 1e-3,
         {"period": (0.99e-3, 1e-3), "all": (0.0, 1e-3)}, 1e-9, ("S", "D1"))):
    E = {}
    for lab, kw in (("trbdf2 defaults", dict(engine="trbdf2")),
                    (f"pwl dt {fine:g}", dict(engine="pwl", dt=fine)),
                    (f"trbdf2 dt {fine:g}", dict(engine="trbdf2", dt=fine))):
        b, sf = mk()
        r = p.simulate(b, t_end=t_end, switch_fn=sf, **kw) if sf else p.simulate(b, t_end=t_end, **kw)
        E[lab] = (len(r.times), {(d["name"], w): d["E_total"] for w, (a, c) in W.items()
                                 for d in p.device_loss_summary(b, r, t_from=a, t_to=c)
                                 if d["name"] in devs and "E_total" in d})
    print("==", title, " rows:", {k: v[0] for k, v in E.items()})
    base = E["trbdf2 defaults"][1]
    for key in sorted(base):
        refs = [v[1][key] for k, v in E.items() if k != "trbdf2 defaults"]
        print(f"  {key[0]:3s} {key[1]:6s} defaults {base[key]*1e6:12.4f} uJ  refined {refs[0]*1e6:12.4f} / "
              f"{refs[1]*1e6:12.4f} uJ  defaults vs refined {base[key] / np.mean(refs) - 1:+.3%}")
