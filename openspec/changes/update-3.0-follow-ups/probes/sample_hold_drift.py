"""13.29 (GUI observation): SampleHold(sample_period=P) fed its own time: the held value is the instant it sampled.
After N periods the k-th sample should be at k*P (the docs: Rate counts ticks with an integer).
Measured 2026-12-11 (DT 1e-6, P 1e-5, N 1e5): 94149 samples on pwl (no Rate, Rate(dt)) and trbdf2,
the last 58514 steps late.
    PYTHONPATH=build/python python3 sample_hold_drift.py 100000"""
import sys
import time
import warnings
import numpy as np
import pulsim as p
warnings.simplefilter("ignore"); print(p.__file__)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
DT, P = 1e-6, 1e-5
def run(engine, rate):
    b = p.CircuitBuilder(); b.add_voltage_source("V", "a", "gnd", 1.0); b.add_resistor("R", "a", "gnd", 1.0)
    ch = p.MixedDomainBlockChain(rate=rate) if rate else p.MixedDomainBlockChain()
    ch.add("sh", p.SampleHold(sample_period=P), inputs=dict(input_value="time", t="time"), output="sh")
    ch.record_channel("sh", N * 12)
    T = N * P
    kw = dict(dt=DT) if engine == "pwl" else {}
    t0 = time.perf_counter()
    p.simulate(b, T, engine=engine, step_observer=ch.make_step_observer(b, **({"dt": DT} if engine == "pwl" else {})), **kw)
    y = np.asarray(ch.get_channel_history("sh"))
    s = np.unique(y)                      # the sample instants, in order
    k = np.arange(len(s))
    lag = s - k * P
    print(f"{engine:6s} rate={rate!r:28s} samples {len(s):7d} (ideal {N}) last sample at {s[-1]:.9f} "
          f"(ideal {(len(s)-1)*P:.9f}); lag max {lag.max():.3e} s = {lag.max()/DT:.1f} steps; {time.perf_counter()-t0:.1f} s", flush=True)
run("pwl", None)
run("pwl", p.Rate(DT))
run("trbdf2", p.Rate(DT))
