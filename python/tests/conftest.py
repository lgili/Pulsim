"""Ensure the locally built pulsim extension is used for all tests."""

import glob
import hashlib
import importlib
import os
import sys
import warnings

import pytest

# pytest.approx(x, rel=...) keeps a default abs=1e-12, which swallows the comparison on a
# small quantity (a 1e-9 band on 3 uV became 3e-7; a 5 % miss on 6e-15 J passed). In this
# suite a relative band without abs= means abs=0. Give abs= explicitly where one is meant.
_approx_default = pytest.approx


def _approx_rel_means_rel(expected, rel=None, abs=None, nan_ok=False):  # noqa: A002
    if rel is not None and abs is None:
        abs = 0.0  # noqa: A001
    return _approx_default(expected, rel=rel, abs=abs, nan_ok=nan_ok)


pytest.approx = _approx_rel_means_rel


def _normalize_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _is_within(path: str, root: str) -> bool:
    path_norm = _normalize_path(path)
    root_norm = _normalize_path(root)
    return path_norm == root_norm or path_norm.startswith(root_norm + os.sep)


def _build_tree_has_extension(build_path: str) -> bool:
    package_dir = os.path.join(build_path, "pulsim")
    if not os.path.isdir(package_dir):
        return False
    for pattern in ("_pulsim*.so", "_pulsim*.pyd", "_pulsim*.dylib"):
        if glob.glob(os.path.join(package_dir, pattern)):
            return True
    return False


def _clear_cached_pulsim_modules() -> None:
    for name in list(sys.modules):
        if name == "pulsim" or name.startswith("pulsim."):
            del sys.modules[name]


def _remove_path(path: str) -> None:
    target = _normalize_path(path)
    sys.path = [p for p in sys.path if _normalize_path(p) != target]


def _ensure_pulsim_path() -> tuple[bool, str, str]:
    build_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "build", "python")
    )
    source_python_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
    # Prefer local build tree only when native extension is actually present.
    if _build_tree_has_extension(build_path):
        _remove_path(build_path)
        _demote_path(source_python_path)
        sys.path.insert(0, build_path)
        return True, build_path, source_python_path
    _remove_path(build_path)
    _demote_path(source_python_path)
    return False, build_path, source_python_path


def _demote_path(path: str) -> None:
    """Keep <repo>/python importable (the ``tests`` package) but after the
    installed pulsim: a spawned worker inherits sys.path and would import
    the extension-less source pulsim first and die."""
    _remove_path(path)
    sys.path.append(path)


def _ensure_benchmarks_path() -> None:
    benchmarks_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks")
    )
    if os.path.exists(benchmarks_path):
        _remove_path(benchmarks_path)
        sys.path.insert(0, benchmarks_path)


def _reload_pulsim_if_needed(
    prefer_build_tree: bool,
    build_path: str,
    source_python_path: str,
) -> None:
    if "pulsim" in sys.modules:
        mod = sys.modules["pulsim"]
        # realpath: build/python/pulsim is a symlink to python/pulsim, and a
        # pulsim imported early (by a -W or ini filterwarnings naming a pulsim
        # class) through python/ must not be re-imported: two copies of the
        # package wrap CircuitBuilder methods twice (DECISIONS 31)
        mod_file = os.path.realpath(getattr(mod, "__file__", ""))
        source_pkg_path = os.path.realpath(os.path.join(source_python_path, "pulsim"))
        build_pkg_path = os.path.realpath(os.path.join(build_path, "pulsim"))
        is_build_mod = _is_within(mod_file, build_pkg_path)
        is_source_mod = _is_within(mod_file, source_pkg_path)
        if (prefer_build_tree and not is_build_mod) or (
            not prefer_build_tree and (is_build_mod or is_source_mod)
        ):
            _clear_cached_pulsim_modules()
    importlib.invalidate_caches()
    try:
        importlib.import_module("pulsim")
    except ModuleNotFoundError as exc:
        # If local source/build trees are stale, fall back to installed package.
        if exc.name == "pulsim._pulsim":
            _remove_path(build_path)
            _demote_path(source_python_path)
            _clear_cached_pulsim_modules()
            importlib.invalidate_caches()
            importlib.import_module("pulsim")
        else:
            raise


_prefer_build_tree, _build_path, _source_python_path = _ensure_pulsim_path()
_ensure_benchmarks_path()
_reload_pulsim_if_needed(_prefer_build_tree, _build_path, _source_python_path)


# The pulsim under test must be this checkout: its source tree, or an
# installed build of it (CI installs a wheel into site-packages). A stale
# install (the developer Mac has pulsim 1.8.0 in site-packages) is refused.
_CHECKOUT_PKG = os.path.join(_source_python_path, "pulsim")
# Files a wheel copies verbatim; __init__.py carries __version__.
_FINGERPRINT = ("__init__.py", "design.py", "_pulsim.pyi")


def _digest(pkg: str) -> dict:
    out = {}
    for f in _FINGERPRINT:
        path = os.path.join(pkg, f)
        out[f] = (hashlib.sha256(open(path, "rb").read()).hexdigest()
                  if os.path.isfile(path) else None)
    return out


def pulsim_checkout_mismatch(mod) -> str:
    """'' when ``mod`` is this checkout's pulsim, else why it is not."""
    pkg = os.path.dirname(os.path.realpath(mod.__file__))
    if _is_within(pkg, os.path.realpath(_CHECKOUT_PKG)):
        return ""
    stale = [f for f, h in _digest(pkg).items() if h != _digest(_CHECKOUT_PKG)[f]]
    if not stale:
        return ""
    return (f"the imported pulsim is not this checkout: {mod.__file__} "
            f"(version {getattr(mod, '__version__', '?')}) differs from "
            f"{_CHECKOUT_PKG} in {stale}; build this tree or put "
            f"{_source_python_path} on PYTHONPATH")


@pytest.fixture(scope="session", autouse=True)
def _pulsim_is_this_checkout():
    msg = pulsim_checkout_mismatch(sys.modules["pulsim"])
    if msg:
        pytest.fail(msg, pytrace=False)


@pytest.fixture(autouse=True)
def _source_tree_after_installed_pulsim():
    # pytest prepends <repo>/python again whenever it imports a test module
    # or package; a process-backend worker must not see it first
    if not _is_within(sys.modules["pulsim"].__file__, _source_python_path):
        _demote_path(_source_python_path)


@pytest.fixture(autouse=True)
def _grid_warning_is_an_error():
    # add-probes-and-recorders 9.2: a plain .mean() / .std() of a non-uniform
    # Signal fails the test (time average: .avg() / .rms(); a deliberate sample
    # statistic: np.asarray(sig)). A fixture, not ini filterwarnings: an ini
    # category is imported before this conftest sets the path (a stale or
    # absent pulsim then stops pytest), and filterwarnings marks such as
    # ignore::UserWarning would outrank it; this runs after the marks.
    warnings.filterwarnings("error", category=sys.modules["pulsim"].GridWarning)
    # remove-2x-legacy-paths 1.2: the C++ removal warnings must never come
    # from pulsim's own code; attributed to a pulsim module they fail the test
    # (from a test file they are the test's own use, marked or checked there).
    warnings.filterwarnings(
        "error", category=DeprecationWarning, module=r"pulsim(\.|$)",
        message=r"(run_transient_bdf1|dopri5_solve|radau_iia3_solve|"
                r"run_transient_trbdf2\(observer_period|SolverSnapshot\.\w+ is"
                r"|Loading a Pulsim 2\.0 SolverSnapshot).*removed in 4\.0")


# remove-2x-legacy-paths 1.2: the six 2.0 SolverSnapshot views are a
# deprecated surface. A read or write of one fails any test that is not
# marked ``deprecated_surface``, so pulsim's own code cannot start reading
# them again unnoticed (the one internal reader, the 2.0 ``start_from``
# branch of steady_state.py, runs only in marked tests).
_SNAPSHOT_VIEWS = ("history", "saturable_history", "coss_history",
                   "lauritzen_history", "igbt_tail_history", "pmsm_history")
_views_allowed = [True]


def _trap_snapshot_views(cls) -> None:
    def trapped(name, orig):
        def check(op):
            if not _views_allowed[0]:
                raise AssertionError(
                    f"SolverSnapshot.{name} ({op}) is a deprecated 2.0 view: only "
                    "@pytest.mark.deprecated_surface tests may reach it")

        def passthrough(call):
            # the view's own DeprecationWarning (C++, stacklevel 1) would name
            # this frame: re-issue it at the caller's line, as without the trap
            with warnings.catch_warnings(record=True) as got:
                warnings.simplefilter("always")
                out = call()
            f = sys._getframe(2)
            for w in got:
                warnings.warn_explicit(w.message, w.category, f.f_code.co_filename,
                                       f.f_lineno, module=f.f_globals.get("__name__"))
            return out

        def fget(self):
            check("read")
            return passthrough(lambda: orig.__get__(self, type(self)))

        def fset(self, value):
            check("write")
            passthrough(lambda: orig.__set__(self, value))
        return property(fget, fset, doc=orig.__doc__)
    for name in _SNAPSHOT_VIEWS:
        setattr(cls, name, trapped(name, cls.__dict__[name]))


_trap_snapshot_views(sys.modules["pulsim"]._pulsim.SolverSnapshot)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # before any fixture, module-scoped ones included
    _views_allowed[0] = item.get_closest_marker("deprecated_surface") is not None


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    _views_allowed[0] = True
