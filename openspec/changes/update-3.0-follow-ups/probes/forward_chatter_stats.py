"""Follow-up group 6 (design.md, "Forward converter: the chatter floor"): counters of the forward
converter on trbdf2. Needs projects/converters/forward of this repository. Run from any folder.

Usage:
  forward_chatter_stats.py sim <t_end> [kwargs]   simulate(); kwargs as "rtol=1e-3,dt=1e-7"
  forward_chatter_stats.py direct <t_end> <h_max> [rtol]   run_transient_trbdf2 with trace_forced
Examples: sim 10e-3 rtol=1e-3   |   direct 40e-6 1e-5   |   direct 40e-6 1e-5 1e-5
"""
# Stats of simulate() runs + a direct binding run with trace_forced (no build).
import sys, warnings, numpy as np
from pathlib import Path
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "projects/converters/forward"))
import pulsim as p
print(p.__file__, p.__version__, flush=True)
from forward_model import ForwardParams
from forward_pulsim_validation import _build_builder
bp = ForwardParams(); D = float(bp.D)
KEYS = ("n_accept","n_reject","n_forced_accepts","n_chatter_breaks","n_diode_events",
        "n_held_diode_redecided","n_filtered_estimates","n_roundoff_floor_accepts","h_max_basis")
mode = sys.argv[1]
def mk():
    b = _build_builder(bp)
    fn = p.make_pwm_switch_fn(frequency=float(bp.f_sw), duty=D, switch_idx=0, num_switches=b.graph.num_switches)
    return b, fn
if mode == "sim":
    t_end = float(sys.argv[2]); kw = eval("dict(" + (sys.argv[3] if len(sys.argv) > 3 else "") + ")")
    b, fn = mk()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = p.simulate(b, t_end=t_end, switch_fn=fn, max_event_iterations=8, engine="trbdf2", **kw)
    st = r._trbdf2_stats
    print(t_end, kw, {k: st.get(k) for k in KEYS})
    print("warnings:", sorted({str(x.message)[:70] for x in w}))
    t = np.asarray(r.times); h = np.diff(t)
    te = (1 + D) * 1e-5; j = int(np.searchsorted(t, te - 1e-12))
    print("rows around 2nd turn-off:", [(f"{t[k]*1e6:.9f}", f"{h[k]:.3g}") for k in range(j - 2, j + 8)])
else:  # direct binding, trace_forced, short span with explicit h_max
    t_end = float(sys.argv[2]); hmax = float(sys.argv[3]); rtol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3
    b, fn = mk()
    cache = p.PwlStateSpaceCache(b.graph, b.pool); cache.build_lazy(hmax)
    res, st = p.run_transient_trbdf2(cache, b.graph, b.pool, t_start=0.0, t_end=t_end, rtol=rtol, atol=1e-8, h_init=0.0,
                                     h_max=hmax, switch_fn=fn, max_event_iterations=8, trace_forced=True)
    print({k: st.get(k) for k in KEYS})
    ft = st.get("forced_trace", [])
    print("forced accepts traced:", len(ft))
    for row in ft[:25]:
        print("  t=%.10e h=%.4g err=%.4g who=%g w=%.4g" % tuple(row))
    t = np.asarray(res.times); h = np.diff(t)
    te = (1 + D) * 1e-5; j = int(np.searchsorted(t, te - 1e-12))
    print("rows around 2nd turn-off:", [(f"{t[k]*1e6:.9f}", f"{h[k]:.3g}") for k in range(j - 2, min(j + 10, len(h)))])
    ev = [(e[0] if isinstance(e, tuple) else getattr(e, 't', e)) for e in getattr(res, "commutation_events", [])]
    print("n commutation events", len(ev))
    res._builder = b
    v = np.asarray(res.v("vout")) - np.asarray(res.v("sec_neg")); m = t >= 0.8 * t_end
    print("V_o(last 20%%) %.5f  min i(T1.p) %.4g" % (np.trapezoid(v[m], t[m]) / (t[m][-1] - t[m][0]), np.asarray(res.i("T1.p")).min()))
