"""Follow-up group 6: commutation events, switch bits and node values per row of the forward
converter on trbdf2 (run_transient_trbdf2, rtol 1e-3), inside a time window. Needs
projects/converters/forward of this repository. Run from any folder.

Usage: forward_chatter_window.py <t_end> <h_max> <t0> <t1>
Example (design.md's 0.2 ms rows): 2e-4 2e-7 14.1666666e-6 14.16667e-6
"""
# What flips at the second turn-off: commutation events, switch bits and node values per row.
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "projects/converters/forward"))
import pulsim as p
print(p.__file__, p.__version__, flush=True)
from forward_model import ForwardParams
from forward_pulsim_validation import _build_builder
bp = ForwardParams(); D = float(bp.D)
t_end = float(sys.argv[1]); hmax = float(sys.argv[2]); t0 = float(sys.argv[3]); t1 = float(sys.argv[4])
b = _build_builder(bp)
fn = p.make_pwm_switch_fn(frequency=float(bp.f_sw), duty=D, switch_idx=0, num_switches=b.graph.num_switches)
cache = p.PwlStateSpaceCache(b.graph, b.pool); cache.build_lazy(hmax)
res, st = p.run_transient_trbdf2(cache, b.graph, b.pool, t_start=0.0, t_end=t_end, rtol=1e-3, atol=1e-8, h_init=0.0,
                                 h_max=hmax, switch_fn=fn, max_event_iterations=8, trace_forced=True)
g = b.graph; res._builder = b
def tryf(f, n):
    try: return f(n)
    except Exception: return None
cands = ("Q1", "Q1_body", "Q1.body", "Q1_bd", "Q1.D", "Q1_D", "D_rec", "D_fw", "L_f", "T1", "T1.p", "T1.s", "Vin", "Rload")
print("branch ids:", {n: tryf(b.branch_id_of, n) for n in cands})
print("switch idx:", {n: tryf(b.switch_index_of, n) for n in cands})
print("graph attrs:", [a for a in dir(g) if "branch" in a.lower() or "name" in a.lower()])
ce = res.commutation_events
print("event attrs:", [a for a in dir(ce[0]) if not a.startswith("_")] if len(ce) else None)
for e in ce:
    if t0 <= e.t_estimated <= t1: print("  event t=%.10e %s -> %s" % (e.t_estimated, g.branch_name(e.branch_id), e.new_state))
ft = [r for r in st.get("forced_trace", []) if t0 <= r[0] <= t1]
print("forced in window:", len(ft))
t = np.asarray(res.times); ss = np.asarray(res.switch_states)
v = lambda n: np.asarray(res.v(n)); i = lambda n: np.asarray(res.i(n))
vsw = v("sw"); ip = i("T1.p"); idr = i("D_rec"); vd = v("sec_anode") - v("l_in"); vf = v("sec_neg") - v("l_in"); il = i("L_f")
for k in np.flatnonzero((t >= t0) & (t <= t1))[:40]:
    hk = t[k] - t[k-1]
    print(f"t={t[k]*1e6:.9f}us h={hk:.3g} bits={ss[k].astype(int).tolist()} v_sw={vsw[k]:.4g} i_p={ip[k]:.4g} i_Drec={idr[k]:.4g} v_Drec={vd[k]:.4g} v_Dfw={vf[k]:.4g} i_L={il[k]:.4g}")
