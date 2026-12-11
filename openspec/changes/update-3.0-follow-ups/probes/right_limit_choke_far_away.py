"""13.13 follow-up (review 2026-12-11i, its work/b_run2.py, copied): a real inductor-set inconsistency (1 mA vs 0 at an inductor-only node after a switch opens)
beside a large choke. Prints the right-limit row and the trajectory near the event."""
import warnings
import hashlib
import numpy as np
import pulsim as p
print(p.__file__)
warnings.simplefilter("ignore")

T_OFF = 5.05e-5


def build(i_big, mism_r=1e3, gsw=1e-9):
    b = p.CircuitBuilder()
    if i_big:
        b.add_voltage_source("Vb", "vb", "gnd", 100.0)
        b.add_resistor("Rb", "vb", "lb", 100.0 / i_big)
        b.add_inductor("Lb", "lb", "gnd", 1e-3, i0=i_big)
    b.add_voltage_source("V2", "v2", "gnd", 1.0)
    b.add_resistor("R2", "v2", "a", mism_r)
    b.add_inductor("L1", "a", "n", 1e-3, i0=1.0 / mism_r)
    b.add_switch("S", "n", "gnd", 1e3, gsw)
    b.add_inductor("L2", "n", "m", 1e-3, i0=0.0)
    b.add_resistor("R3", "m", "gnd", 1e3)
    fn = p.make_edge_list_fn([(0.0, 0, True), (T_OFF, 0, False)], b.graph.num_switches)
    return b, fn


for i_big, mr, gs in [(0.0, 2e4, 1e-6), (2000.0, 2e4, 1e-6), (0.0, 2e4, 1e-4), (2000.0, 2e4, 1e-4)]:
    if True:
        b, fn = build(i_big, mr, gs)
        r = p.simulate(b, 1e-4, engine="pwl", dt=1e-7, switch_fn=fn, discontinuity_restart=True)
        names = b.state_var_names()
        ix = {n: k for k, n in enumerate(names)}
        ie = r.inner_events
        t = np.asarray(r.times)
        x = np.asarray(r.states)
        k = np.searchsorted(t, T_OFF + 2e-7)
        i1, i2, vn = x[k, ix["I(L1)"]], x[k, ix["I(L2)"]], x[k, ix["V(n)"]]
        msg = f"g={gs:.0e} i_big={i_big:6g} i1_0={1/mr:.0e} | traj t+2dt: i1={i1:.6e} i2={i2:.6e} v(n)={vn:.4e}"
        msg += f" | reinit={len(r.reinit_records)} dW={sum(q.dW for q in r.reinit_records):.3e}"
        if len(ie["times"]):
            j = int(np.argmin(np.abs(np.asarray(ie["times"]) - T_OFF)))
            rs = np.asarray(ie["right_states"])[j]
            msg += f" | RL row t={ie['times'][j]:.6e}: i1={rs[ix['I(L1)']]:.6e} i2={rs[ix['I(L2)']]:.6e} v(n)={rs[ix['V(n)']]:.4e}"
        else:
            ri = np.asarray(r.right_limit_index); rls = np.asarray(r.right_limit_states)
            sel = [q for q in range(len(ri)) if abs(t[ri[q]] - T_OFF) < 1e-9]
            if sel:
                rs = rls[sel[0]]
                msg += f" | RLS row: i1={rs[ix['I(L1)']]:.6e} i2={rs[ix['I(L2)']]:.6e} v(n)={rs[ix['V(n)']]:.4e}"
            else:
                msg += f" | no RL row ({len(ri)} rows)"
        msg += f" | hash={hashlib.md5(x.tobytes()).hexdigest()[:8]} rows={len(t)}"
        print(msg, flush=True)
