"""Follow-up task 10.3: the 3.2 buck's ripple over the 8-10 ms and 28-30 ms windows and inside
single periods, on pwl (dt 1e-7 and 2.5e-8) and trbdf2. No arguments; run from any folder."""
import warnings, numpy as np, pulsim as p
print(p.__file__, p.__version__, flush=True)
warnings.simplefilter("ignore")
def buck():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "vin", "gnd", 24.0)
    b.add_mosfet("Q1", "vin", "sw")
    b.add_diode("D1", "gnd", "sw", 1e3, 1e-9)
    b.add_inductor("L", "sw", "vout", 100e-6)
    b.add_capacitor("C", "vout", "gnd", 47e-6)
    b.add_resistor("RL", "vout", "gnd", 10.0)
    return b, p.make_pwm_switch_fn(100e3, 0.5, b.switch_index_of("Q1"), b.graph.num_switches)
def pp_per_period(res, t0, t1, T=1e-5):
    # ripple inside each PWM period, on a uniform 200-point interpolation of the stored rows
    t = np.asarray(res.times); v = np.asarray(res.v("vout")); out = []
    for k in range(int(round(t0 / T)), int(round(t1 / T))):
        g = np.linspace(k * T, (k + 1) * T, 201); out.append(np.ptp(np.interp(g, t, v)))
    return np.array(out)
for lab, t_end, t_from, kw in (("pwl dt=1e-7", 10e-3, 8e-3, dict(dt=1e-7)),
                               ("pwl dt=1e-7", 30e-3, 28e-3, dict(dt=1e-7)),
                               ("pwl dt=2.5e-8", 10e-3, 8e-3, dict(dt=2.5e-8)),
                               ("trbdf2", 10e-3, 8e-3, {}),
                               ("trbdf2", 30e-3, 28e-3, {}),
                               ("trbdf2 rtol1e-6", 30e-3, 28e-3, dict(rtol=1e-6))):
    b, pwm = buck()
    try:
        r = p.simulate(b, t_end=t_end, switch_fn=pwm, **kw)
    except Exception as e:
        print(lab, type(e).__name__, str(e)[:120]); continue
    s = p.steady_state_stats(r, "vout", t_from=t_from)
    q = pp_per_period(r, t_from, t_end)
    t = np.asarray(r.times); n = int(((t >= t_from)).sum() / ((t_end - t_from) / 1e-5))
    print(f"{lab:16s} t_end {t_end*1e3:.0f} ms from {t_from*1e3:.0f}: window pp {s.ripple_pp*1e3:.3f} mV; "
          f"per-period pp mean {q.mean()*1e3:.3f} min {q.min()*1e3:.3f} max {q.max()*1e3:.3f} mV; rows/period {n}", flush=True)
