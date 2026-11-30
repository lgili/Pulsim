"""Task 1.5: conditioning census of the masks the analytic reference set visits on the exact
engine. Per mask: kappa2(V) of the eigenbasis in energy coordinates (`kappa`), ||A*h||_1 at the
run's step cap (`norm_Ah`), and the D2 tier the kernel gave it.
Run: PYTHONPATH=python:benchmarks python3 <this file>"""
import collections
import warnings

import numpy as np

import analytic as A

tiers = collections.Counter()
rows = []
for c in A.CASES:
    if "dsed" not in c.engines and c.engines is not A.ALL:
        continue
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = c.run("exact")
    except Exception as e:  # a refused case (non-PWL device, ...) visits no mask
        rows.append((c.id, "refused", type(e).__name__, getattr(e, "feature", "")))
        continue
    for m in (r.exact or {}).get("masks", []):
        tiers[int(m["tier"])] += 1
        rows.append((c.id, int(m["tier"]), float(m["kappa"]), float(m["norm_Ah"])))
for row in rows:
    print(*row, sep="\t")
ok = [r for r in rows if r[1] != "refused"]
print("masks", len(ok), "tiers", dict(sorted(tiers.items())),
      "kappa max %.3g" % max(r[2] for r in ok), "norm_Ah max %.3g" % max(r[3] for r in ok),
      "median kappa %.3g" % float(np.median([r[2] for r in ok])))
