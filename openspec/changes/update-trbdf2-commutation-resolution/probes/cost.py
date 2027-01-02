"""Q4: step-count cost of the candidate tests on circuits that are fine today: the nine
trbdf2 golden cases (update-linear-time-assembly/probes/golden_baseline.py) and ll08, ll12,
ll14. Truth = trbdf2 capped at a quarter of the default run's median step (below that
the truth is linear, so finer default steps pass: the count is a lower bound there).

Usage: cost.py NAME [NAME...]   (names: the golden case names, ll08, ll12, ll14)"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import pulsim as p

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT / "openspec/changes/update-linear-time-assembly/probes"),
                str(ROOT / "benchmarks/tools")]
from posthoc import Truth, make_test, predicted_grid  # noqa: E402

print(p.__file__)
warnings.simplefilter("ignore")
LL = {"ll08": "circuits/switching/buck/ll08_buck_mosfet.yaml",
      "ll12": "circuits/switching/boost/ll12_pfc_boost_continuous.yaml",
      "ll14": "circuits/closed_loop/ll14_buck_closed_loop.yaml"}


def runner(name):
    if name in LL:
        import v1_reader  # noqa: PLC0415
        case = v1_reader.load(ROOT / "benchmarks" / LL[name])
        return case.build()[0], lambda **kw: case.run("trbdf2", **kw)
    import golden_baseline as g  # noqa: PLC0415
    factory, kw0 = g.CASES[name]

    def run(**kw):
        b, sw = factory()
        return p.simulate(b, switch_fn=sw, **dict(kw0, **kw))
    return factory()[0], run


for name in sys.argv[1:]:
    t1 = time.time()
    b, run = runner(name)
    r0 = run()
    t0 = np.asarray(r0.times)
    n0 = int(np.sum(np.diff(t0) > 0))
    h_med = float(np.median(np.diff(t0)[np.diff(t0) > 0]))
    T = Truth(run(dt=h_med / 4), b)
    out = []
    for design, tau in (("a_lte", None), ("b_states", 1e-2), ("b_states", 1e-3), ("b_states_run", 1e-3), ("b_states_kind", 1e-3), ("b_states_kind", 1e-4)):
        g, nf = predicted_grid(t0, make_test(T, design, tau))
        out.append(f"{design}{'' if tau is None else f' {tau:g}'}: {len(g) - 1} ({(len(g) - 1) / n0:.2f}x, "
                   f"{nf} fail)")
    print(f"{name:20s} unknowns {T.X.shape[1]:5d} steps {n0:6d} | " + " | ".join(out)
          + f"  [{time.time() - t1:.0f} s]", flush=True)
