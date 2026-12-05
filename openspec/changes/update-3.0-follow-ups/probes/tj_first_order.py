"""Follow-up task 12.1: tutorial 11's closed-loop junction temperature against dt,
restart rule on and off. Runs the tutorial's own setup blocks; the XML its first block writes
goes to a temporary folder. No arguments; run from any folder."""
import os
import re
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pulsim as p

print(p.__file__, p.__version__, flush=True)
ROOT = Path(__file__).resolve().parents[4]
src = (ROOT / "docs/tutorials/11-electrothermal-plecs-buck.md").read_text()
blocks = re.findall(r"```python\n(.*?)```", src, re.S)
warnings.simplefilter("ignore")
T_END = 0.02
for rule in (True, False):
    for dt in (1e-6, 5e-7, 2e-7, 1e-7):
        ns = {}
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                exec(compile(blocks[0], "b0", "exec"), ns)
            finally:
                os.chdir(cwd)
        exec(compile(blocks[1], "b1", "exec"), ns)
        res = p.simulate(ns["b_closed"], T_END, dt=dt, switch_fn=ns["sw_fn"], discontinuity_restart=rule)
        t = np.asarray(res.times)
        tj = np.asarray(res.v(ns["junction"]))
        e = res.device_energy("Q1")
        print(f"restart={rule} dt={dt:g}: Tj mean(last 1 ms) {p.time_average(t, tj, t_from=T_END - 1e-3, t_to=T_END):.4f} C"
              f"  heat {(e['E_on'] + e['E_off'] + e['E_cond_table']) / T_END:.5f} W"
              f"  E_on {e['E_on']:.6g} E_off {e['E_off']:.6g} E_cond {e['E_cond_table']:.6g}", flush=True)
