"""The 48 V buck (circuits.buck_l1) against pwl at 0.1 ns, with Cgd/Cds added, and at
tighter rtol, by device_loss_summary per edge window (design.md)."""
import sys
import warnings
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pulsim as p  # noqa: E402
from circuits import CASES, buck_l1, energy_summary  # noqa: E402
print(p.__file__)
warnings.simplefilter("ignore")
W = CASES["buck_l1"][3]
for lab, caps, kw in (("pwl 0.1 ns", False, dict(engine="pwl", dt=1e-10)),
                      ("trbdf2 dt 0.1 ns", False, dict(engine="trbdf2", dt=1e-10)),
                      ("trbdf2 defaults", False, dict(engine="trbdf2")),
                      ("trbdf2 defaults, caps", True, dict(engine="trbdf2")),
                      ("trbdf2 dt 0.1 ns, caps", True, dict(engine="trbdf2", dt=1e-10)),
                      ("trbdf2 rtol 1e-6", False, dict(engine="trbdf2", rtol=1e-6)),
                      ("trbdf2 rtol 1e-7", False, dict(engine="trbdf2", rtol=1e-7))):
    b = buck_l1(caps)
    r = p.simulate(b, 1e-4, **kw)
    print(f"{lab:24s} rows {len(r.times):7d} " + " ".join(f"{w} {energy_summary(b, r, 'Q', a, c)*1e6:9.4f}" for w, (a, c) in W.items()), flush=True)
