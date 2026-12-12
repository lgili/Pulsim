"""Task 13.16: device_loss_summary at trbdf2 defaults on circuits with reactive state.

(a) double_pulse_test's circuit (power MOSFET of test_power_mosfet.py with a
Lauritzen body diode, 400 V, 10 A, 500 uH); (b) the Level-1 MOSFET boost-like
chopper `mos_l1` of update-linear-time-assembly/probes/golden_baseline.py;
(c) an IGBT half-bridge leg (Level-1 IGBTs, PWL antiparallel diodes, 1 mH
load to a 200 V midpoint, 20 kHz, 100 ns gate ramps, 300 ns dead time).
Energies per device for turn-on / turn-off / whole-run windows, at
trbdf2 defaults against refined runs on both engines (pwl at a tenth of
its usual dt, trbdf2 with the step capped at the same value).
Run: PYTHONPATH=build/python python3 <this file>
"""
import warnings

import numpy as np

import pulsim as p

print(p.__file__)
warnings.simplefilter("ignore")


def energies(b, r, wins, names):
    out = {}
    for w, (a, c) in wins.items():
        for d in p.device_loss_summary(b, r, t_from=a, t_to=c):
            if d["name"] in names and "E_total" in d:
                out[(d["name"], w)] = d["E_total"]
    return out


def trap(r, name, a, c):
    """The sample trapezoid of p(name) over [a, c] (ends interpolated)."""
    t = np.asarray(r.times)
    pw = np.asarray(r[f"p({name})"])
    tt = np.union1d(t[(t > a) & (t < c)], [a, c])
    return np.trapezoid(np.interp(tt, t, pw), tt)


def report(title, runs, wins, names):
    print(f"== {title}")
    base = runs["trbdf2 defaults"]
    for (n, w) in sorted(base):
        cells = "  ".join(f"{lab} {e[(n, w)]*1e6:10.4f}" for lab, e in runs.items())
        refs = [e[(n, w)] for lab, e in runs.items() if lab != "trbdf2 defaults"]
        spread = max(refs) - min(refs)
        dev = base[(n, w)] / np.mean(refs) - 1 if np.mean(refs) else float("nan")
        print(f"  {n:6s} {w:4s} uJ: {cells} | defaults vs refined {dev:+.2%} (refined spread {spread*1e6:.2e} uJ)")


# (a) double pulse ---------------------------------------------------------
DEV = dict(K=1.43, V_T=3.0, lambda_=0.0, kappa=15.0, C_gs=1e-9, C_gd=100e-12, C_ds=0.0,
           body_diode={"model": "lauritzen", "tau": 50e-9, "T_M": 10e-9})
cap = {}
sim0 = p.simulate


def grab(extra):
    def s(*a, **k):
        k.update(extra(k))
        k["record_currents"] = ["DUT"]   # the composite's C_gd current
        r = sim0(*a, **k)
        cap["b"], cap["r"] = (a[0] if a else k["builder"]), r
        return r
    return s


runs = {}
for lab, eng, extra in (("trbdf2 defaults", "trbdf2", lambda k: {}),
                        ("pwl dt 2e-11", "pwl", lambda k: {"dt": 2e-11}),
                        ("trbdf2 dt 2e-11", "trbdf2", lambda k: {"dt": 2e-11})):
    p.simulate = grab(extra)
    p.double_pulse_test(DEV, V_dd=400.0, I_load=10.0, R_g_ext=10.0, V_drive=12.0,
                        L_load=500e-6, engine=eng)
    p.simulate = sim0
    names = {d["name"] for d in p.device_loss_summary(cap["b"], cap["r"])}
    runs[lab] = energies(cap["b"], cap["r"], {"on": (100e-9, 400e-9), "off": (805e-9, 1505e-9),
                                              "all": (0.0, 1505e-9)}, names)
report("(a) double pulse, Lauritzen body diode", runs, None, None)


# (b) mos_l1 -----------------------------------------------------------------
def mos_l1():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdd", "vdd", "gnd", 24.0)
    b.add_pulse_voltage_source("Vg", "g", "gnd", 0.0, 10.0, 0.0, 5e-6, 10e-6, 1e-7, 1e-7)
    b.add_mosfet_level1("M1", "sw", "gnd", "g", 5.0, 3.0)
    b.add_inductor("L", "vdd", "sw", 100e-6)
    b.add_resistor("Rs", "sw", "out", 1.0)
    b.add_capacitor("C", "out", "gnd", 1e-6)
    b.add_resistor("RL", "out", "gnd", 20.0)
    return b


W = {"on": (190e-6, 191e-6), "off": (195e-6, 196e-6), "all": (0.0, 2e-4)}
runs = {}
for lab, kw in (("trbdf2 defaults", dict(engine="trbdf2")), ("pwl dt 1e-8", dict(engine="pwl", dt=1e-8)),
                ("pwl dt 1e-9", dict(engine="pwl", dt=1e-9)), ("trbdf2 dt 1e-9", dict(engine="trbdf2", dt=1e-9))):
    b = mos_l1()
    r = p.simulate(b, t_end=2e-4, **kw)
    runs[lab] = energies(b, r, W, {"M1"})
    if lab == "trbdf2 defaults":
        print("  (b) defaults: rows", len(r.times), " sample trapezoid of p(M1):",
              {w: round(trap(r, "M1", a, c) * 1e6, 4) for w, (a, c) in W.items()}, "uJ")
report("(b) mos_l1, period 10 us, edges at 190 / 195 us", runs, None, None)


# (c) IGBT half-bridge leg ----------------------------------------------------
def leg():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vdc", "dc", "gnd", 400.0)
    b.add_voltage_source("Vmid", "mid", "gnd", 200.0)
    T, td, tr = 50e-6, 300e-9, 100e-9
    w = T / 2 - td - 2 * tr
    b.add_pulse_voltage_source("Vgh", "gh", "sw", 0.0, 15.0, td, w, T, tr, tr)
    b.add_pulse_voltage_source("Vgl", "gl", "gnd", 0.0, 15.0, T / 2 + td, w, T, tr, tr)
    b.add_igbt_level1("Q1", "dc", "sw", "gh", V_T=5.0, kappa=4.0, v_knee=0.01)
    b.add_igbt_level1("Q2", "sw", "gnd", "gl", V_T=5.0, kappa=4.0, v_knee=0.01)
    b.add_diode("D1", "sw", "dc", 1e3, 1e-9)
    b.add_diode("D2", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "mid", 1e-3, 5.0)
    return b



W = {"on": (150.2e-6, 151.5e-6), "off": (174.8e-6, 176.5e-6), "all": (0.0, 2e-4)}
runs = {}
for lab, kw in (("trbdf2 defaults", dict(engine="trbdf2")), ("pwl dt 1e-9", dict(engine="pwl", dt=1e-9)),
                ("trbdf2 dt 1e-9", dict(engine="trbdf2", dt=1e-9))):
    b = leg()
    r = p.simulate(b, t_end=2e-4, **kw)
    runs[lab] = energies(b, r, W, {"Q1", "Q2", "D1", "D2"})
    if lab == "trbdf2 defaults":
        print("  (c) defaults: rows", len(r.times), " sample trapezoid of p(Q1):",
              {w: round(trap(r, "Q1", a, c) * 1e6, 4) for w, (a, c) in W.items()}, "uJ")
for cap_dt in (5e-9,):   # ramp / 20
    b = leg()
    r = p.simulate(b, t_end=2e-4, engine="trbdf2", dt=cap_dt)
    e = energies(b, r, W, {"Q1"})
    print(f"  (c) trbdf2 dt {cap_dt:g} (ramp/20): summary Q1", {w: round(e[("Q1", w)] * 1e6, 4) for w in W},
          " trapezoid", {w: round(trap(r, "Q1", a, c) * 1e6, 4) for w, (a, c) in W.items()}, "uJ")
report("(c) IGBT half-bridge leg, 5 A into 1 mH, Q1 edges at 150.3 / 175 us", runs, None, None)
