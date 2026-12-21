"""13.30 (GUI observation): a Gain(1) copy of V(out) of an RC, recorded by the chain, against res's V(out) at the same instants.
Measured 2026-12-11: pwl with no Rate records y(t_k) = v(t_{k-1}) to 1e-16 (31 rows over 30 steps);
Rate(dt) on pwl and trbdf2 records y(t_k) = v(t_k) to 1e-16.
    PYTHONPATH=build/python python3 unrated_chain_reads_previous_step.py"""
import warnings
import numpy as np
import pulsim as p
warnings.simplefilter("ignore"); print(p.__file__)
DT = 1e-6
for engine, rate in (("pwl", None), ("pwl", p.Rate(DT)), ("trbdf2", p.Rate(DT))):
    b = p.CircuitBuilder(); b.add_voltage_source("V", "in", "gnd", 1.0)
    b.add_resistor("R", "in", "out", 1e3); b.add_capacitor("C", "out", "gnd", 1e-8)
    ch = p.MixedDomainBlockChain(rate=rate) if rate else p.MixedDomainBlockChain()
    ch.add("g", p.Gain(k=1.0), inputs=dict(x="out"), output="y"); ch.record_channel("y")
    obs = ch.make_step_observer(b, **({"dt": DT} if engine == "pwl" else {}))
    res = p.simulate(b, 30e-6, engine=engine, step_observer=obs, **({"dt": DT} if engine == "pwl" else {}))
    tc, y = np.asarray(ch.get_recording_times()), np.asarray(ch.get_channel_history("y"))
    tr = np.asarray(res.times); v = np.asarray(res.v("out"))
    vt = np.interp(tc, tr, v); vprev = np.interp(tc - DT, tr, v); vnext = np.interp(tc + DT, tr, v)
    k = tc > 2 * DT
    print(f"{engine:6s} rate={'none' if rate is None else 'dt':4s} n={len(tc)} t0={tc[:3]} "
          f"|y-v(t)|={np.abs(y-vt)[k].max():.2e} |y-v(t-dt)|={np.abs(y-vprev)[k].max():.2e} |y-v(t+dt)|={np.abs(y-vnext)[k].max():.2e}")
