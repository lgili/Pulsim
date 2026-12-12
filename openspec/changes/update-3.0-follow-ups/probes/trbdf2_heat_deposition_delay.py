"""13.23: trbdf2 at rtol 1e-8 on test_device_losses_variable_step's RL chopper with a thermal
RC: final Tj over ulp draws of the load R is bimodal (32.20789 / 32.20840 K). Prints, per
pair of draws, the Tj difference and the first-order prediction from the commutation
energies' delivering steps (half the difference of their ends, E_k / C_th, tau = R_th C_th).
After 13.23 (an edge's energy is an impulse at the edge) the pairs differ by <= 1.0e-6 K and
the prediction no longer applies.
    PYTHONPATH=build/python python3 trbdf2_heat_deposition_delay.py"""
import sys, warnings, numpy as np, pulsim as p
sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[4] / "python"))
import tests.test_device_losses_variable_step as T
warnings.simplefilter("ignore")
orig = p.CircuitBuilder.add_resistor
K = {}
def wrap(self, name, a, b, v, *r, **k):
    return orig(self, name, a, b, v * (1 + K.get(name, 0) * 2.2e-16), *r, **k)
p.CircuitBuilder.add_resistor = wrap
kw = dict(engine="trbdf2", rtol=1e-8, atol=1e-11)
RTH, CTH = 5.0, 1e-4; TAU = RTH * CTH
def delays(r, dT):
    t = np.asarray(r.times); tj = np.asarray(r.v("tj")); out = []
    for k in range(2 * T.NPER):
        te = (k // 2 + (k % 2) * T.DUTY) / T.FSW
        i = np.searchsorted(t, te - 1e-15)
        j = i
        while j + 1 < len(t) and tj[j + 1] - tj[j] < 0.5 * dT[k]: j += 1
        out.append(t[j + 1] - te if j + 1 < len(t) else 0.0)   # end of the delivering step
    return np.array(out)
def bound(ra, rb):
    e = ra.device_energy("S1"); n = ra.device_energy("S1")
    dT = np.array([(e["E_on"] / e["n_on"] if k % 2 == 0 else e["E_off"] / e["n_off"]) / CTH for k in range(2 * T.NPER)])
    te = np.array([(k // 2 + (k % 2) * T.DUTY) / T.FSW for k in range(2 * T.NPER)])
    w = np.exp(-(T.T_END - te) / TAU)
    return float(np.sum(dT * np.abs(delays(ra, dT) - delays(rb, dT)) / 2 / TAU * w))
runs = {}
for kr in (0, -8, 7, 2):
    K["R"] = kr; b, fn = T._rl_chopper(thermal=(RTH, CTH))
    runs[kr] = p.simulate(b, T.T_END, switch_fn=fn, **kw)
for a, c in ((0, -8), (0, 7), (0, 2), (-8, 7)):
    d = np.asarray(runs[a].v("tj"))[-1] - np.asarray(runs[c].v("tj"))[-1]
    print(a, c, f"diff {d:.3e} bound {bound(runs[a], runs[c]):.3e}")
