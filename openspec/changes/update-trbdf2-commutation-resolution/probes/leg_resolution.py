"""Q3: why the IGBT leg is still +8.6 % / +16 % with the step capped at ramp/20, and what
resolution reaches 2 % and 0.5 %. Prints Q1's energies against a dt 0.2 ns reference for
global caps, and the reference's p(Q1), v(sw), i(Q1) and the diode currents across the
turn-on and turn-off windows."""
import sys
import warnings

import numpy as np

import pulsim as p

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from circuits import CASES, energy_summary, energy_trap  # noqa: E402

print(p.__file__)
warnings.simplefilter("ignore")
mk, t_end, dev, W, _ = CASES["igbt_leg"]
b = mk()
ref = p.simulate(b, t_end=t_end, engine="trbdf2", dt=2e-10)
E_ref = {w: energy_summary(b, ref, dev, a, c) for w, (a, c) in W.items()}
print("reference (trbdf2 dt 0.2 ns):", {w: round(e * 1e6, 4) for w, e in E_ref.items()}, "uJ")
for cap in (5e-9, 2e-9, 1e-9, 5e-10):
    b2 = mk()
    r = p.simulate(b2, t_end=t_end, engine="trbdf2", dt=cap)
    row = [f"{w} summary {energy_summary(b2, r, dev, a, c) / E_ref[w] - 1:+.2%} "
           f"trap {energy_trap(r, dev, a, c) / E_ref[w] - 1:+.2%}" for w, (a, c) in W.items()]
    print(f"cap {cap:.0e} rows {len(r.times):7d} | " + " | ".join(row))
t = np.asarray(ref.times)
for w in ("on", "off"):
    a, c = W[w]
    m = (t >= a) & (t <= c)
    pw = np.asarray(ref[f"p({dev})"])[m]
    tt = t[m]
    E = np.concatenate(([0.0], np.cumsum(np.diff(tt) * 0.5 * (pw[1:] + pw[:-1]))))
    k10, k90 = np.searchsorted(E, 0.1 * E[-1]), np.searchsorted(E, 0.9 * E[-1])
    print(f"{w}: 80 % of the energy between {tt[k10]*1e9:.2f} and {tt[k90]*1e9:.2f} ns "
          f"({(tt[k90]-tt[k10])*1e9:.2f} ns), peak p {pw.max():.1f} W")
    vs = np.asarray(ref.v("sw"))[m]
    iq = np.asarray(ref.i(dev))[m]
    id2 = np.asarray(ref.i("D2"))[m]
    for q in np.linspace(tt[k10] - 20e-9, tt[k90] + 20e-9, 9):
        j = np.searchsorted(tt, q)
        print(f"   t {tt[j]*1e9:10.2f} ns  v(sw) {vs[j]:8.2f}  i(Q1) {iq[j]:7.3f}  i(D2) {id2[j]:7.3f}  p {pw[j]:8.1f}")

# The commutation proper: where i(Q1) moves between 2 % and 98 % of the load current
# while v across Q1 is clamped near the rail by the freewheel diode.
vq = np.asarray(ref.v("dc")) - np.asarray(ref.v("sw"))
iq = np.asarray(ref.i(dev))
pq = np.asarray(ref[f"p({dev})"])
for w, (a, c) in (("on", (150.29e-6, 150.45e-6)), ("off", (174.9e-6, 175.01e-6))):
    m = (t >= a) & (t <= c) & (vq > 0.9 * 400.0)
    i_load = np.asarray(ref.i("L"))[(t >= a) & (t <= c)].mean()
    sel = m & (iq > 0.02 * i_load) & (iq < 0.98 * i_load)
    t1, t2 = t[sel].min(), t[sel].max()
    E_sw = float(np.trapezoid(pq[(t >= t1) & (t <= t2)], t[(t >= t1) & (t <= t2)]))
    print(f"{w}: load current {i_load:.3f} A; i(Q1) 2..98 % with v clamped from {t1*1e9:.2f} to {t2*1e9:.2f} ns "
          f"= {(t2-t1)*1e9:.2f} ns ({(t2-t1)/100e-9:.0%} of the 100 ns ramp); energy in it {E_sw*1e6:.4f} uJ "
          f"of the window's {E_ref[w]*1e6:.4f}")
