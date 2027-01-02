"""Run a module's variable-step event tests on both TR-BDF2 integrators.

``add-high-order-stiff-integrator`` 4.3: "the TR-BDF2 event tests pass on
this integrator". A module opts in with::

    from tests._esdirk43_param import generate, trbdf2_integrator  # noqa: F401
    pytestmark = pytest.mark.usefixtures("trbdf2_integrator")

    def pytest_generate_tests(metafunc):
        generate(metafunc)

Every test whose source (or a module-level helper or container it names,
transitively; see ``_uses_trbdf2``) names ``trbdf2`` runs twice: ``default`` exactly as written, and ``esdirk43``,
where each ``simulate(..., engine="trbdf2")`` that names no integrator gets
``integrator="esdirk43"``. Assertions are not touched: a band that is
integrator-specific is selected inside the test by the fixture's value
(``trbdf2_integrator == "esdirk43"``); a parametrisation that misbehaves is
listed in ``generate(metafunc, xfail={test_name: reason or xfail kwargs})``. Not covered:
``engine='auto'`` routing, ``Simulation`` objects and direct ``run_transient``.
"""
from __future__ import annotations

import inspect
import re

import pytest

import pulsim


def _uses_trbdf2(fn, module, seen=None) -> bool:
    """The source of ``fn``, of every module-level function it names (followed
    transitively) or a module-level dict / list / tuple it names, contains
    ``trbdf2``. A heuristic: an engine chosen any other way (an import from
    another module, a string built at run time) is not seen."""
    seen = set() if seen is None else seen
    if fn in seen:
        return False
    seen.add(fn)
    src = inspect.getsource(fn)
    if "trbdf2" in src:
        return True
    for name in set(re.findall(r"\b(\w+)\b", src)):
        obj = getattr(module, name, None)
        if inspect.isfunction(obj) and obj.__module__ == module.__name__:
            if _uses_trbdf2(obj, module, seen):
                return True
        elif isinstance(obj, (dict, list, tuple)) and "trbdf2" in repr(obj):
            return True
    return False


def generate(metafunc, xfail: dict[str, str] | None = None) -> None:
    if "trbdf2_integrator" not in metafunc.fixturenames \
            or not _uses_trbdf2(metafunc.function, metafunc.module):
        return
    why = (xfail or {}).get(metafunc.function.__name__)   # a reason, or xfail kwargs
    kw = {"reason": why} if isinstance(why, str) else (why or {})
    metafunc.parametrize("trbdf2_integrator", [
        pytest.param("default", id="default"),
        pytest.param("esdirk43", id="esdirk43",
                     marks=[pytest.mark.xfail(strict=False, **kw)] if why else []),
    ], indirect=True)


@pytest.fixture
def trbdf2_integrator(request, monkeypatch):
    which = getattr(request, "param", "default")
    if which == "esdirk43":
        orig = pulsim.simulate
        n = request.node.user_properties

        def simulate(*a, **k):
            if k.get("engine") == "trbdf2" and "integrator" not in k:
                k["integrator"] = "esdirk43"
                n.append(("esdirk43_runs", 1))
            return orig(*a, **k)
        monkeypatch.setattr(pulsim, "simulate", simulate)
        if getattr(request.module, "simulate", None) is orig:
            monkeypatch.setattr(request.module, "simulate", simulate)
    return which


def per_integrator(make):
    """A module-scoped run, cached once per integrator: ``ccm =
    per_integrator(lambda: _buck(...))`` replaces a ``scope='module'``
    fixture (that one would run before the integrator is chosen)."""
    cache: dict = {}

    def fixture(trbdf2_integrator):
        if trbdf2_integrator not in cache:
            cache[trbdf2_integrator] = make()
        return cache[trbdf2_integrator]
    return fixture
