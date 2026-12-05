"""Follow-up task 6.2: the forward converter on trbdf2 without dt (rtol 1e-3): the rows around the
first sample the probe's rule calls forbidden (D_rec ON with reverse current, or OFF above
V_th = 0.7 V). Needs projects/converters/forward of this repository. Run from any folder.

Usage: forward_first_wrong_step.py <t_end> [kwargs]   e.g. 10e-3, or 10e-3 "dt=1e-7"
"""
import sys, warnings, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "projects/converters/forward"))
import pulsim as p
from forward_model import ForwardParams
from forward_pulsim_validation import _build_builder
print(p.__file__, p.__version__, flush=True)
bp = ForwardParams(); D = float(bp.D)
b = _build_builder(bp)
fn = p.make_pwm_switch_fn(frequency=float(bp.f_sw), duty=D, switch_idx=0, num_switches=b.graph.num_switches)
T_END = float(sys.argv[1]); kw = eval("dict(" + (sys.argv[2] if len(sys.argv) > 2 else "") + ")")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = p.simulate(b, t_end=T_END, switch_fn=fn, max_event_iterations=8, engine="trbdf2", rtol=1e-3, **kw)
for x in w:
    if "forbids" in str(x.message): print("W:", str(x.message)[:900])
t = np.asarray(r.times)
ss = np.asarray(r.switch_states); print("switch_states shape", ss.shape, "rows", len(t))
vd = np.asarray(r.v("sec_anode")) - np.asarray(r.v("l_in")); vf = np.asarray(r.v("sec_neg")) - np.asarray(r.v("l_in"))
vsw = np.asarray(r.v("sw")); ip = np.asarray(r.i("T1.p")); idr = np.asarray(r.i("D_rec")); il = np.asarray(r.i("L_f"))
iD = b.switch_index_of("D_rec"); on = ss[:, iD].astype(bool) if ss.ndim == 2 else None
if on is not None:
    bad = np.flatnonzero((on & (idr < -1e-6)) | (~on & (vd > 0.7 + 1e-3)))
    print("forbidden rows:", len(bad), "first t=%.9g" % t[bad[0]] if len(bad) else "", "ON-with-reverse-current:", int((on & (idr < -1e-6)).sum()), "OFF-with-forward-voltage:", int((~on & (vd > 0.701)).sum()))
    if len(bad):
        k = bad[0]
        for j in range(max(k - 10, 1), k + 8):
            print(f"row {j} t={t[j]*1e6:.7f}us h={(t[j]-t[j-1])*1e9:.4g}ns states={ss[j].astype(int).tolist()} v_sw={vsw[j]:.5g} v(D_rec)={vd[j]:.5g} i(D_rec)={idr[j]:.5g} v(D_fw)={vf[j]:.5g} i(T1.p)={ip[j]:.5g} i(L)={il[j]:.5g}")
h = np.diff(t); print("largest step %.4g s; steps above 1 us: %d" % (h.max(), int((h > 1e-6).sum())))
