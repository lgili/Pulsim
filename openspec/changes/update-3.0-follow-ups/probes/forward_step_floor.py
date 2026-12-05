"""Follow-up task 6.1: the forward converter on trbdf2 without dt at several run lengths and rtol,
and with dt 1e-6 / 1e-7: V_o, the held-diode warning, the minimum primary current and the steps
after the second turn-off. Needs projects/converters/forward of this repository. No arguments;
run from any folder."""
import sys, warnings, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "projects/converters/forward"))
import pulsim as p
from forward_model import ForwardParams
from forward_pulsim_validation import _build_builder
print(p.__file__, p.__version__, flush=True)
bp = ForwardParams(); D = float(bp.D)
def run(t_end, **kw):
    b = _build_builder(bp)
    fn = p.make_pwm_switch_fn(frequency=float(bp.f_sw), duty=D, switch_idx=0, num_switches=b.graph.num_switches)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end=t_end, switch_fn=fn, max_event_iterations=8, engine="trbdf2", **kw)
    t = np.asarray(r.times); ip = np.asarray(r.i("T1.p")); h = np.diff(t)
    v = np.asarray(r.v("vout")) - np.asarray(r.v("sec_neg")); m = t >= 0.8 * t_end
    vo = np.trapezoid(v[m], t[m]) / (t[m][-1] - t[m][0])
    held = any("forbids" in str(x.message) for x in w)
    # the step taken right after the first tiny post-edge step of the second turn-off
    te = (1 + D) * 1e-5; j = int(np.searchsorted(t, te + 1e-13)); 
    print(f"t_end {t_end:g} {kw}: V_o(last 20%) {vo:.4f}  held-diode warning {held}  min i(T1.p) {ip.min():.4g} A  "
          f"steps after 2nd turn-off (ns): {[float(f'{x*1e9:.3g}') for x in h[j-1:j+4]]}  rows {len(t)}", flush=True)
for te in (2e-4, 1e-3, 3e-3, 10e-3):
    run(te, rtol=1e-3)
for dt in (1e-6, 1e-7):
    run(10e-3, rtol=1e-3, dt=dt)
run(10e-3, rtol=1e-5); run(10e-3, rtol=1e-7)
