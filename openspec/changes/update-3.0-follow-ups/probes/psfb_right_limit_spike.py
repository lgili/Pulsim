"""Task 13.13: the edge split stores a right-limit row with a voltage spike.

The PSFB of examples/phase_shift_full_bridge.yaml with its script's driver,
to t = 401 us on the fixed engine, in two cases:

- bare (the YAML alone): at 390.4805 us the body diodes D_HS_A and D_LS_B
  turn off at zero current while HS_A and LS_B stay on (mask idx 4 and 7
  only); the right-limit row moves i(L_leak) from -2.0e-7 A to +6.25e-2 A
  and reads v(pri_pos) = 2.4e12 V;
- snubbed (the shipped script: 100 ohm / 1 nF across the secondary): at
  400.4843 us the right-limit row keeps every inductor current
  (i(L_leak) -2.07242e-6 -> -2.07229e-6 A) and only v(pri_pos) jumps,
  97 V -> 3.1e10 V.

Prints each right-limit row above 1 kV: its mask change, the i(L_leak)
left -> right and the largest |state|. Run:
    PYTHONPATH=build/python python3 <this file> ["dict(dt=1e-8)"]
"""
import sys
import warnings

import numpy as np

import pulsim as p

print(p.__file__)
warnings.simplefilter("ignore")
for snub in (False, True):
    ld = p.load_yaml_file("examples/phase_shift_full_bridge.yaml")
    b = ld.builder
    if snub:
        p.add_rc_snubber(b, R=100.0, C=1e-9, from_node="sec_pos", to_node="sec_neg", name_prefix="SN_rect")
    ps = p.make_phase_shift_full_bridge_fn(switching_frequency=100e3, phase_shift=1.0, leg_a_hs_idx=0,
                                           leg_a_ls_idx=1, leg_b_hs_idx=2, leg_b_ls_idx=3,
                                           num_switches=b.graph.num_switches, dead_time=100e-9)
    kw = dict(t_end=0.401e-3, dt=2e-8, switch_fn=ps)
    kw.update(eval(sys.argv[1]) if len(sys.argv) > 1 else {})
    r = p.simulate(b, **kw)
    names = b.state_var_names()
    il = names.index("I(L_leak)")
    nodes = [k for k, n in enumerate(names) if n.startswith("V(")]
    ie = r.inner_events
    print("== snubbed" if snub else "== bare", " stored max |v(pri_pos)|",
          np.abs(np.asarray(r.v("pri_pos"))).max())
    big = np.nanmax(np.abs(ie["right_states"][:, nodes]), axis=1)
    for q in np.where(big > 1e3)[0]:
        L, R = ie["left_states"][q], ie["right_states"][q]
        print(f"t {ie['times'][q] * 1e6:.4f} us  mask change idx",
              np.where(ie["left_switch_states"][q] != ie["right_switch_states"][q])[0].tolist(),
              f" i(L_leak) {L[il]:.6g} -> {R[il]:.6g} A   max |v| right limit {big[q]:.3g} V")
