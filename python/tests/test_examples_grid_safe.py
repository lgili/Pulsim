"""No example takes a sample mean of a variable-step result.

``trbdf2`` (and ``engine='auto'`` without ``dt``) stores samples clustered
at switching edges: a plain ``.mean()`` / ``np.mean`` / ``np.std`` over them
weights samples, not seconds (an L-D-RC rectifier read 3.04 V for 6.33 V).
The time-weighted readers are ``res.avg`` / ``res.rms`` / ``res.integral``,
``Signal.avg()`` / ``.rms()`` and ``p.time_average``.

The scan (AST): ``examples/scripts/*.py``, ``examples/**/*.ipynb`` and
``projects/**/*.ipynb`` (code cells), ``projects/**/*.py`` (the helper
modules ``*_model.py`` and validation scripts; not the ``_build_*``
generators, whose text is the notebooks). A file that takes a sample
statistic (``STATS``, or ``sum(x) / len(x)`` / ``/ x.size``) AND calls
``simulate`` without a provably numeric ``dt`` or with an engine other
than ``pwl`` / ``auto`` (see ``_scan``) fails unless it is in ``ALLOW``
with its reason. A fixed ``dt`` gives a uniform grid, where the sample
mean is the rectangle rule and differs from the trapezoid only by the
end-sample half weights.

Counts (2026-12-11, this scan): 188 files (63 scripts, 91 notebooks, 34
project modules); 83 take a sample statistic (11 / 57 / 15), 38 of them
also call ``simulate`` (8 / 26 / 4), 17 of those are in ``ALLOW``. At run
time (2026-12-11, a hook on ``simulate`` and numpy's mean / std; every
script and the 49 notebooks that take a mean / std) every result they
average ran on ``pwl`` with a uniform grid.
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

STATS = {"mean", "std", "var", "nanmean", "nanstd", "average", "median", "nanmedian"}

# file (relative to the repo root) -> reason it may take a sample statistic
# beside a variable-step run
ALLOW: dict[str, str] = {
    'projects/inverters/cmc_3phase/cmc_3phase_model.py':
        "dt= is a positive number the scan does not follow (a parameter, params.T_s / 20), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'projects/inverters/m3c_3phase/m3c_3phase_model.py':
        "dt= is a positive number the scan does not follow (a parameter, max(1e-6, params.T_s / 20)), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'examples/notebooks/04_parameter_sweeps.ipynb':
        "dt= is a positive number the scan does not follow (tau / 50 with tau = R * C over a sweep; 1 / (100 f_0)), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'examples/notebooks/06_rlc_circuits.ipynb':
        "dt= is a positive number the scan does not follow (tau / 100 with tau = R * C), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'examples/notebooks/08_validation.ipynb':
        "dt= is a positive number the scan does not follow (tau / 100 with tau from a test-case dict), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'examples/notebooks/18_buck_mosfet_pwm_block.ipynb':
        "dt= is a positive number the scan does not follow (Tsw / 100, also a parameter), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'examples/notebooks/boost_converter_design.ipynb':
        "dt= is a positive number the scan does not follow (Tsw / dt_factor, a parameter), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'examples/notebooks/flyback_converter_design.ipynb':
        "dt= is a positive number the scan does not follow (Tsw / dt_factor, a parameter), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'examples/notebooks/forward_converter_design.ipynb':
        "dt= is a positive number the scan does not follow (Tsw / dt_factor, a parameter), no engine is given, so engine='auto' runs pwl on a uniform grid (run-time check 2026-12-11)",
    'examples/notebooks/20_buck_avg_fixed_vs_variable_stress.ipynb':
        'the trbdf2 runs are timed against pwl: the statistic is statistics.median over wall times and step / rejection counts of the runs, not over a waveform',
    'examples/notebooks/21_boost_avg_fixed_vs_variable_stress.ipynb':
        'the trbdf2 runs are timed against pwl: the statistic is statistics.median over wall times and step / rejection counts of the runs, not over a waveform',
    'examples/notebooks/22_buckboost_avg_fixed_vs_variable_stress.ipynb':
        'the trbdf2 runs are timed against pwl: the statistic is statistics.median over wall times and step / rejection counts of the runs, not over a waveform',
    'examples/notebooks/23_flyback_avg_fixed_vs_variable_stress.ipynb':
        'the trbdf2 runs are timed against pwl: the statistic is statistics.median over wall times and step / rejection counts of the runs, not over a waveform',
    'examples/notebooks/24_buck_mosfet_diode_pwm_fixed_vs_variable.ipynb':
        'the trbdf2 runs are timed against pwl: the statistic is statistics.median over wall times and step / rejection counts of the runs, not over a waveform',
    'examples/notebooks/25_boost_mosfet_diode_pwm_fixed_vs_variable.ipynb':
        'the trbdf2 runs are timed against pwl: the statistic is statistics.median over wall times and step / rejection counts of the runs, not over a waveform',
    'examples/notebooks/26_flyback_mosfet_diode_pwm_fixed_vs_variable.ipynb':
        'the trbdf2 runs are timed against pwl: the statistic is statistics.median over wall times and step / rejection counts of the runs, not over a waveform',
    'examples/notebooks/27_forward_mosfet_diode_pwm_fixed_vs_variable.ipynb':
        'the trbdf2 runs are timed against pwl: the statistic is statistics.median over wall times and step / rejection counts of the runs, not over a waveform',
}


def _sources():
    for f in sorted((EXAMPLES / "scripts").glob("*.py")):
        yield f, f.read_text(encoding="utf-8")
    # the projects' helper modules (*_model.py) and validation scripts; the
    # _build_*.py generators only hold notebook text, scanned as the notebooks
    for f in sorted((ROOT / "projects").rglob("*.py")):
        if not f.name.startswith("_build_"):
            yield f, f.read_text(encoding="utf-8")
    nbs = sorted(EXAMPLES.rglob("*.ipynb")) + sorted((ROOT / "projects").rglob("*.ipynb"))
    for f in nbs:
        cells = json.loads(f.read_text(encoding="utf-8"))["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        # IPython magics / shell lines are not Python
        yield f, "\n".join("\n".join(ln for ln in s.splitlines()
                                     if not ln.lstrip().startswith(("%", "!")))
                           for s in code)


def _name(func):
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def _numeric_names(tree) -> set[str]:
    """Names every assignment of which (in the whole file) is a number: a
    constant, or arithmetic over constants and such names."""
    assigned: dict[str, list] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigned.setdefault(t.id, []).append(node.value)
                else:   # tuple unpacking, attributes: a value we do not follow
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            assigned.setdefault(n.id, []).append(None)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            assigned.setdefault(node.target.id, []).append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            pos = a.posonlyargs + a.args
            defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
            for arg, d in [*zip(pos, defaults), *zip(a.kwonlyargs, a.kw_defaults)]:
                # a parameter is its default (shortcut: a caller may pass
                # anything, None included; the run-time check covers that)
                assigned.setdefault(arg.arg, []).append(d)
            for arg in (a.vararg, a.kwarg):
                if arg:
                    assigned.setdefault(arg.arg, []).append(None)
        elif isinstance(node, (ast.For, ast.comprehension, ast.With)):
            for n in ast.walk(getattr(node, "target", None) or ast.Pass()):
                if isinstance(n, ast.Name):
                    assigned.setdefault(n.id, []).append(None)
    num: set[str] = set()

    grew = True
    while grew:          # names defined from other numeric names
        grew = False
        for k, vals in assigned.items():
            if k not in num and all(v is not None and _numeric(v, num) for v in vals):
                num.add(k)
                grew = True
    return num


def _is_sum_over_count(node) -> bool:
    """``sum(x) / len(x)``, ``np.sum(x) / x.size`` and the like."""
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
            and isinstance(node.left, ast.Call) and _name(node.left.func) == "sum"):
        return False
    r = node.right
    return ((isinstance(r, ast.Call) and _name(r.func) == "len")
            or (isinstance(r, ast.Attribute) and r.attr == "size"))


def _scan(src: str):
    """(sample-statistic calls, variable-step simulate calls) as line lists.

    A ``simulate`` call is fixed-step when its ``dt`` (keyword or the third
    positional argument) is a number, or a name every assignment of which in
    the file is a number, and its engine is not given, ``'pwl'`` or ``'auto'``
    (``auto`` routes to ``pwl`` when ``dt`` is given). ``dt=None``, a
    parameter, an attribute or any other expression counts as variable-step.
    Not seen: an aliased call (``run = p.simulate; run(...)``), a call through
    ``**kwargs`` (not flagged), a statistic computed in another module.
    """
    tree = ast.parse(src)
    num = _numeric_names(tree)
    stats, var = [], []
    for node in ast.walk(tree):
        if _is_sum_over_count(node):
            stats.append(node.lineno)
        if not isinstance(node, ast.Call):
            continue
        name = _name(node.func)
        kw = {k.arg: k.value for k in node.keywords}
        if name in STATS and not (name == "average" and "weights" in kw):
            stats.append(node.lineno)
        elif name == "simulate":
            eng = kw.get("engine")
            dt = kw.get("dt", node.args[2] if len(node.args) > 2 else None)
            dt_num = dt is not None and _numeric(dt, num)
            fixed = dt_num and (eng is None or (isinstance(eng, ast.Constant)
                                                and eng.value in ("pwl", "auto")))
            if not fixed and None not in kw:     # **kwargs: cannot tell, not flagged
                var.append(node.lineno)
    return sorted(stats), var


# calls that keep a number a number
_NUMERIC_CALLS = {"float", "int", "abs", "min", "max", "round", "sqrt"}


def _numeric(e, num) -> bool:
    """``e`` is a number: a constant, a name in ``num``, or arithmetic,
    a conditional or ``float`` / ``min`` / ``sqrt`` ... over those."""
    if isinstance(e, ast.Constant):
        return isinstance(e.value, (int, float)) and not isinstance(e.value, bool)
    if isinstance(e, ast.UnaryOp):
        return _numeric(e.operand, num)
    if isinstance(e, ast.BinOp):
        return _numeric(e.left, num) and _numeric(e.right, num)
    if isinstance(e, ast.IfExp):
        return _numeric(e.body, num) and _numeric(e.orelse, num)
    if isinstance(e, ast.Call):
        return (_name(e.func) in _NUMERIC_CALLS and bool(e.args) and not e.keywords
                and all(_numeric(a, num) for a in e.args))
    return isinstance(e, ast.Name) and e.id in num


@needs_tree
def test_no_sample_statistic_beside_a_variable_step_run():
    bad = []
    for f, src in _sources():
        rel = f.relative_to(ROOT).as_posix()   # ALLOW keys use "/" (Windows: "\\")
        stats, var = _scan(src)
        if stats and var and rel not in ALLOW:
            bad.append(f"{rel}: sample statistic at line(s) {stats[:5]}, "
                       f"variable-step simulate at {var[:5]}")
    assert not bad, ("sample mean / std on a file that runs a variable-step "
                     "simulation; use res.avg / res.rms / Signal.avg() / "
                     "p.time_average, or add the file to ALLOW with a reason:\n"
                     + "\n".join(bad))


_RUN_VAR = "res = p.simulate(b, t_end=1e-3)\n"
_RUN_FIXED = "res = p.simulate(b, t_end=1e-3, dt=1e-6)\n"


@pytest.mark.parametrize("src,caught", [
    pytest.param(_RUN_VAR + "res.v('o').mean()", True, id="method-mean-no-dt"),
    pytest.param(_RUN_VAR + "np.std(v)", True, id="np-std"),
    pytest.param(_RUN_VAR + "np.median(v)", True, id="median"),
    pytest.param(_RUN_VAR + "statistics.median(v)", True, id="statistics-median"),
    pytest.param(_RUN_VAR + "a = sum(v) / len(v)", True, id="sum-over-len"),
    pytest.param(_RUN_VAR + "a = np.sum(v) / v.size", True, id="sum-over-size"),
    pytest.param(_RUN_VAR + "np.average(v, weights=w)", False, id="weighted-average"),
    pytest.param(_RUN_VAR + "res.avg('v(o)')", False, id="time-weighted-reader"),
    pytest.param(_RUN_FIXED + "np.mean(v)", False, id="literal-dt"),
    pytest.param("res = p.simulate(b, 1e-3, 1e-6)\nnp.mean(v)", False, id="positional-dt"),
    pytest.param("dt = 1e-6\nres = p.simulate(b, t_end=1e-3, dt=dt)\nnp.mean(v)", False,
                 id="dt-name-numeric"),
    pytest.param("T = 1 / 100e3\ndt = T / 100\nres = p.simulate(b, t_end=1e-3, dt=dt)\nnp.mean(v)",
                 False, id="dt-name-arithmetic"),
    pytest.param("dt = float(1e-6) if x else 2e-6\nres = p.simulate(b, t_end=1e-3, dt=dt)\n"
                 "np.mean(v)", False, id="dt-name-conditional"),
    pytest.param("def run(dt=1e-7):\n    return p.simulate(b, t_end=1e-3, dt=dt)\nnp.mean(v)",
                 False, id="dt-parameter-numeric-default"),
    pytest.param("res = p.simulate(b, t_end=1e-3, dt=None)\nnp.mean(v)", True, id="dt-None"),
    pytest.param("dt = args.dt\nres = p.simulate(b, t_end=1e-3, dt=dt)\nnp.mean(v)", True,
                 id="dt-name-not-numeric"),
    pytest.param("def run(dt):\n    return p.simulate(b, t_end=1e-3, dt=dt)\nnp.mean(v)", True,
                 id="dt-parameter-no-default"),
    pytest.param("dt = 1e-6\ndt = None\nres = p.simulate(b, t_end=1e-3, dt=dt)\nnp.mean(v)",
                 True, id="dt-name-reassigned"),
    pytest.param("res = p.simulate(b, t_end=1e-3, dt=cfg.dt)\nnp.mean(v)", True, id="dt-attribute"),
    pytest.param("res = p.simulate(b, t_end=1e-3, dt=1e-6, engine='trbdf2')\nnp.mean(v)", True,
                 id="trbdf2-with-dt"),
    pytest.param("res = p.simulate(b, t_end=1e-3, dt=1e-6, engine='auto')\nnp.mean(v)", False,
                 id="auto-with-dt"),
    pytest.param("res = p.simulate(b, t_end=1e-3, engine='pwl')\nnp.mean(v)", True,
                 id="pwl-without-dt"),
    pytest.param("res = p.simulate(b, t_end=1e-3, **kw)\nnp.mean(v)", False,
                 id="kwargs-not-flagged"),
    # known gap, documented in _scan: an aliased simulate is not seen
    pytest.param("run = p.simulate\nres = run(b, t_end=1e-3)\nnp.mean(v)", False,
                 id="alias-not-seen"),
])
def test_the_scan(src, caught):
    stats, var = _scan(src)
    assert bool(stats and var) is caught, (stats, var)
