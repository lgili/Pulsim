"""Task 13.13: the edge split's right-limit row jumps the inductor currents.

The shipped PSFB (examples/phase_shift_full_bridge.yaml, its script's
driver) to t = 391 us on the fixed engine. At 390.4805 us the body
diodes D_HS_A and D_LS_B turn off at zero current while HS_A and LS_B
stay on (mask idx 4 and 7 only). The stored samples are continuous; the
inner event's right-limit row is not: i(L_leak) goes -2.0e-7 A (left)
-> +6.25e-2 A (right) and v(pri_pos) reads 2.4e12 V. Run:
    PYTHONPATH=build/python python3 <this file> ["dict(dt=1e-8)"]
"""
import sys
import warnings

import numpy as np

import pulsim as p

print(p.__file__)
ld = p.load_yaml_file("examples/phase_shift_full_bridge.yaml")
b = ld.builder
ps = p.make_phase_shift_full_bridge_fn(switching_frequency=100e3, phase_shift=1.0, leg_a_hs_idx=0, leg_a_ls_idx=1,
                                       leg_b_hs_idx=2, leg_b_ls_idx=3, num_switches=b.graph.num_switches,
                                       dead_time=100e-9)
warnings.simplefilter("ignore")
kw = dict(t_end=0.391e-3, dt=2e-8, switch_fn=ps)
kw.update(eval(sys.argv[1]) if len(sys.argv) > 1 else {})
r = p.simulate(b, **kw)
ie = r.inner_events
print("stored max |v(pri_pos)|", np.abs(np.asarray(r.v("pri_pos"))).max())
big = np.nanmax(np.abs(ie["right_states"][:, :9]), axis=1)
for q in np.where(big > 1e3)[0]:
    L, R = ie["left_states"][q], ie["right_states"][q]
    print(f"t {ie['times'][q] * 1e6:.4f} us  mask change idx",
          np.where(ie["left_switch_states"][q] != ie["right_switch_states"][q])[0].tolist(),
          f" i(L_leak) {L[9]:.3g} -> {R[9]:.3g} A   max |v| right limit {big[q]:.3g} V")
