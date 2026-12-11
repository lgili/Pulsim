"""Audit rows 1 and 20 (core review 2026-11 raw/perf.md): ns/step and stored bytes per
sample of the perf buck on pwl, dt 1e-7, store_every 1 and 100. Task 7.7 baseline.

Run once per build: PYTHONPATH=<build>/python python3 audit_rows_1_20.py
"""
import sys
import time

import numpy as np
sys.path.append("/Users/lgili/pulsim_wt/core_review_2026-11/perf")
import pulsim as p
from common import buck
print(p.__file__, p.__version__)
T, DT = 10e-3, 1e-7
for se in (1, 100):
    ts = []
    for _ in range(7):
        b, pwm = buck()
        t0 = time.perf_counter()
        r = p.simulate(b, t_end=T, dt=DT, switch_fn=pwm, store_every=se)
        ts.append(time.perf_counter() - t0)
    n = len(r.times); st = np.asarray(r.states)
    print(f"store_every={se}: rows={n} ns/step median={np.median(ts)/(T/DT)*1e9:.0f} min={min(ts)/(T/DT)*1e9:.0f} "
          f"state bytes/row={st.nbytes/n:.0f} (+8 time) shape={st.shape}")
