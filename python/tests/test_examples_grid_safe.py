"""No example takes a sample mean of a variable-step result.

``trbdf2`` (and ``engine='auto'`` without ``dt``) stores samples clustered
at switching edges: a plain ``.mean()`` / ``np.mean`` / ``np.std`` over them
weights samples, not seconds (an L-D-RC rectifier read 3.04 V for 6.33 V).
The time-weighted readers are ``res.avg`` / ``res.rms`` / ``res.integral``,
``Signal.avg()`` / ``.rms()`` and ``p.time_average``.

The scan (AST, scripts and notebook code cells): a file that calls a sample
statistic AND runs a simulation that is not a fixed-step one (a
``simulate(...)`` call with no ``dt=``, or an ``engine=`` other than
``'pwl'``) fails unless it is in ``ALLOW`` with its reason. A fixed ``dt``
gives a uniform grid (checked at run time on every example, 2026-12-11:
all 75 scripts and 49 notebooks that take a mean ran on ``pwl`` with a
uniform grid), where the sample mean is the rectangle rule and differs
from the trapezoid only by the end-sample half weights.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
needs_tree = pytest.mark.skipif(not (EXAMPLES / "scripts").is_dir(),
                                reason="examples/ is not shipped with a pip install")

STATS = {"mean", "std", "var", "nanmean", "nanstd", "average"}

# file (relative to the repo root) -> reason it may take a sample statistic
# beside a variable-step run
ALLOW: dict[str, str] = {}


def _sources():
    for f in sorted((EXAMPLES / "scripts").glob("*.py")):
        yield f, f.read_text()
    nbs = sorted(EXAMPLES.rglob("*.ipynb")) + sorted((ROOT / "projects").rglob("*.ipynb"))
    for f in nbs:
        cells = json.loads(f.read_text())["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        # IPython magics / shell lines are not Python
        yield f, "\n".join("\n".join(ln for ln in s.splitlines()
                                     if not ln.lstrip().startswith(("%", "!")))
                           for s in code)


def _name(func):
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def _scan(src: str):
    """(sample-statistic calls, variable-step simulate calls) as line lists."""
    stats, var = [], []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        name = _name(node.func)
        kw = {k.arg: k.value for k in node.keywords}
        if name in STATS and not (name == "average" and "weights" in kw):
            stats.append(node.lineno)
        elif name == "simulate":
            eng = kw.get("engine")
            fixed = "dt" in kw and (eng is None or (isinstance(eng, ast.Constant)
                                                    and eng.value == "pwl"))
            if not fixed and None not in kw:     # **kwargs: cannot tell, not flagged
                var.append(node.lineno)
    return stats, var


@needs_tree
def test_no_sample_statistic_beside_a_variable_step_run():
    bad = []
    for f, src in _sources():
        rel = str(f.relative_to(ROOT))
        stats, var = _scan(src)
        if stats and var and rel not in ALLOW:
            bad.append(f"{rel}: sample statistic at line(s) {stats[:5]}, "
                       f"variable-step simulate at {var[:5]}")
    assert not bad, ("sample mean / std on a file that runs a variable-step "
                     "simulation; use res.avg / res.rms / Signal.avg() / "
                     "p.time_average, or add the file to ALLOW with a reason:\n"
                     + "\n".join(bad))


def test_the_scan_sees_the_idioms():
    stats, var = _scan("import numpy as np\nres = p.simulate(b, t_end=1e-3)\n"
                       "v = res.v('o')\nprint(v.mean(), np.std(v), np.average(v, weights=w))\n"
                       "r2 = p.simulate(b, t_end=1e-3, dt=1e-6)\n"
                       "r3 = p.simulate(b, t_end=1e-3, dt=1e-6, engine='trbdf2')\n")
    assert stats == [4, 4] and var == [2, 6]
