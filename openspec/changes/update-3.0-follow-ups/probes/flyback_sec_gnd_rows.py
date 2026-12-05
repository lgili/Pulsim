"""Follow-up task 7.1: tutorial 03's flyback (10 ms, dt 1e-7): sec_gnd on the grid rows and on
the event rows of with_event_limits, and the voltage-sanity warning. No arguments; run from any
folder."""
import warnings, numpy as np, pulsim as p
import sys
print(p.__file__, p.__version__, flush=True)
def run(**kw):
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_transformer("T1", "vin", "sw_pri", "sec_gnd", "sec_pos", L_p=200e-6, L_s=200e-6, k=0.95)
    b.add_mosfet("Q1", "sw_pri", "gnd")
    b.add_diode("Dout", "sec_pos", "vout", 1e3, 1e-9, V_th=0.7)
    b.add_capacitor("Cout", "vout", "sec_gnd", 47e-6)
    b.add_resistor("R_L", "vout", "sec_gnd", 10.0)
    extra = kw.pop("extra", None)
    if extra: extra(b)
    pwm = p.make_pwm_switch_fn(100e3, 0.40, b.switch_index_of("Q1"), b.graph.num_switches)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = p.simulate(b, t_end=kw.pop("t_end", 2e-3), dt=1e-7, switch_fn=pwm, **kw)
    return b, res, w
b, res, w = run(t_end=10e-3)
t = np.asarray(res.times); v = np.asarray(res.v("sec_gnd"))
print("10 ms grid rows", len(t), "max|sec_gnd|", np.abs(v).max(), "max|sw_pri|", np.abs(np.asarray(res.v("sw_pri"))).max())
view = p.with_event_limits(res); tv = np.asarray(view.times); vv = np.asarray(view.v("sec_gnd"))
big = np.flatnonzero(np.abs(vv) > 1e3)
d = np.asarray(view.v("vout")) - vv
print("view rows", len(tv), "big rows", len(big), "max", np.abs(vv).max(), "; distinct big magnitudes (3 sig):",
      sorted({float(f"{abs(x):.3g}") for x in vv[big]})[-6:])
print("vout-sec_gnd on big rows: min %.4f max %.4f" % (d[big].min(), d[big].max()))
# are the big rows exactly at cut instants (period 10 us, D=0.4 -> k*10us+4us)?
ph = (tv[big] / 1e-5) % 1.0; print("phase of big rows in the period: min %.6f max %.6f" % (ph.min(), ph.max()))
sw = np.asarray(view.v("sw_pri")); print("sw_pri on big rows: median %.4g" % np.median(np.abs(sw[big])))
for m in sorted({str(x.message)[:420] for x in w if "sec_gnd reached" in str(x.message)}): print("W:", m)
