"""13.27 / 13.28: a node held only by two 1e-9 S off-state leaks follows a 311 V, 60 Hz
sine at half its value; a Shockley diode makes the solves Newton's. Prints the node's
worst lag behind v(a)/2 with LM off, LM requested, and LM requested with
tol_newton_res = 1e-5, on pwl and trbdf2 (before 13.27: 0, 0.5 V, 13.8 / 25.4 V).
    PYTHONPATH=build/python python3 lm_island_residual_exit.py"""
import warnings, numpy as np, pulsim as p
warnings.simplefilter("ignore"); print(p.__file__)
def mk(g_off=1e-9):
    b = p.CircuitBuilder()
    b.add_sine_voltage_source("V", "a", "gnd", 0.0, 311.0, 60.0)
    b.add_switch("S1", "a", "n", 100.0, g_off)      # both off: n sits at 5 V by its leaks
    b.add_switch("S2", "n", "gnd", 100.0, g_off)
    b.add_shockley_diode("D", "a", "k")              # a Newton device: the solve is Newton's
    b.add_resistor("R", "k", "gnd", 100.0)
    return b
for kw in ({}, {"enable_newton_lm": True}, {"enable_newton_lm": True, "tol_newton_res": 1e-5}):
    for eng in ("pwl", "trbdf2"):
        try:
            r = p.simulate(mk(), 2e-3, **({"dt": 5e-7} if eng == "pwl" else {}), engine=eng, switch_fn=lambda t: p.SwitchStateMask(2), **kw)
            v = np.asarray(r.v("n")); va = np.asarray(r.v("a")); print(eng, kw, f"max |v(n) - v(a)/2| {np.abs(v - va/2).max():.3e}  v(n) end {v[-1]:.4f} a/2 {va[-1]/2:.4f}")
        except Exception as e: print(eng, kw, type(e).__name__, str(e)[:100])
