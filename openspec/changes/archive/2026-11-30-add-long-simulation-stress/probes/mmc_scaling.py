"""Task 4.3: per-step cost of the cascaded H-bridge chain against its device count.

Runs the chain of python/tests/test_long_simulation_stress.py::_mmc with
N = 2, 4, 8, 16, 32 cells (4 N switches) on each engine, takes the median
wall time of the whole simulate() call of REPS
runs divided by its accepted steps (the one-off setup is spread over them), and fits the log-log slope
between consecutive N. Sub-quadratic: every slope below 2.

    PYTHONPATH=python:benchmarks python3 \
        openspec/changes/archive/2026-11-30-add-long-simulation-stress/probes/mmc_scaling.py
"""
from __future__ import annotations

import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "python" / "tests"))
import test_long_simulation_stress as t  # noqa: E402

CELLS = (2, 4, 8, 16, 32)
REPS = 5
T_END = 1e-3                       # 10 PWM periods; 10^4 steps at dt = 1e-7


def per_step(eng: str, n: int) -> float:
    t.N_CELLS = n
    walls, steps = [], 0
    for _ in range(REPS):
        b, fn = t._mmc()
        t0 = time.perf_counter()
        res = t._sim(b, T_END, switch_fn=fn, **t._engines(1e-7)[eng])
        walls.append(time.perf_counter() - t0)
        steps = res.num_steps()
    return statistics.median(walls) / steps, steps


def main() -> None:
    for eng in ("pwl", "trbdf2"):
        rows = [(n, *per_step(eng, n)) for n in CELLS]
        print(f"{eng}:")
        for i, (n, us, steps) in enumerate(rows):
            slope = "" if i == 0 else \
                f"  slope {math.log(us / rows[i-1][1]) / math.log(n / rows[i-1][0]):.2f}"
            print(f"  N = {n:2d} ({4*n:3d} switches): {us*1e6:8.2f} us/step over {steps} steps{slope}")
        print(f"  overall slope 2 -> 32 cells: "
              f"{math.log(rows[-1][1] / rows[0][1]) / math.log(CELLS[-1] / CELLS[0]):.2f}")


if __name__ == "__main__":
    main()
