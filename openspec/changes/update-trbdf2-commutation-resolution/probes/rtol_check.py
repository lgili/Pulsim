"""A tighter rtol as a workaround (known-limitations row): Q's energies on the IGBT leg and the
stateless gate ramp at trbdf2 rtol 1e-6 / 1e-7 / 1e-8, against the fine references of
designs.py (on window, off window, whole run)."""
import sys
import warnings

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pulsim as p  # noqa: E402
from circuits import CASES, energy_summary  # noqa: E402

print(p.__file__)
warnings.simplefilter("ignore")
REF = {"igbt_leg": (14.9878, 15.5831, 1385.6145), "gate_ramp": (10.7768, 10.7769, 187.5431)}
for case in ("igbt_leg", "gate_ramp"):
    mk, te, dev, W, _ = CASES[case]
    for rt in (1e-6, 1e-7, 1e-8):
        b = mk()
        r = p.simulate(b, te, engine="trbdf2", rtol=rt)
        e = [energy_summary(b, r, dev, a, c) * 1e6 for (a, c) in W.values()]
        print(case, rt, len(r.times), " ".join(f"{x / y - 1:+.2%}" for x, y in zip(e, REF[case])), flush=True)
