"""Pulsim — parameter sweep + Monte Carlo helpers (Phase E.3).

Turns ``simulate()`` into a design-exploration tool. The user supplies:
  * A `builder_factory(**params) -> CircuitBuilder` that constructs a
    populated builder from named parameter values,
  * A parameter grid (`dict[str, sequence]`) OR Monte Carlo
    distributions (`dict[str, callable]`),
  * A KPI extractor `(SimulationResult, params) -> dict[str, float]`
    that pulls the metrics the user cares about (output ripple,
    efficiency, settling time, peak current, …),
  * Standard `simulate()` kwargs (t_end, dt, switch_fn, etc.).

Returns a `SweepResult` containing:
  * `params`: dict of parameter arrays (parallel to KPIs),
  * `kpis`: dict of KPI arrays,
  * `n_simulations`, `wall_time_s`.

Optional parallel execution with `parallel=True`: on threads when the
step loop is native (the kernel releases the GIL), on processes when
it calls Python — see `backend` on :func:`sweep`.

Typical usage — design buck output ripple vs (L, C):

    import pulsim as p
    import numpy as np

    def build(L, C):
        b = p.CircuitBuilder()
        b.add_voltage_source("Vin", "vin", "gnd", 24.0)
        b.add_switch("Q1", "vin", "sw", g_on=1e3, g_off=1e-9)
        b.add_diode("D", "gnd", "sw", g_on=1e3, g_off=1e-9, V_th=0.7)
        b.add_inductor("L", "sw", "vout", L)
        b.add_capacitor("C", "vout", "gnd", C)
        b.add_resistor("R", "vout", "gnd", 5.0)
        return b

    def ripple_kpi(res, params):
        # Output-voltage peak-to-peak ripple in the last 0.5 ms.
        import numpy as np
        t = np.asarray(res.times)
        v = np.asarray(res.states)[:, 3]  # vout index
        tail = v[t >= t[-1] - 0.5e-3]
        return {"v_ripple_pp": tail.max() - tail.min(),
                "v_mean": tail.mean()}

    out = p.sweep(
        build,
        params={"L": np.geomspace(50e-6, 500e-6, 5),
                "C":  np.geomspace(10e-6, 200e-6, 5)},
        kpi_fn=ripple_kpi,
        t_end=2e-3, dt=2e-7,
        switch_fn=p.make_pwm_switch_fn(100e3, 0.5, 0, 3),
    )

For Monte Carlo (random distributions instead of a regular grid),
pass `distributions={"L": lambda rng: rng.uniform(50e-6, 500e-6)}`
and `n_samples=500`.
"""

from __future__ import annotations

import functools
import itertools
import pickle
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from ._builder_ergonomics import RetiredDeviceError
from ._control_state import point_kwargs as _point_kwargs
from ._control_state import sweep_points as _sweep_points
from ._refusal import UnsupportedError
from .errors import NetlistError

# Configuration refusals hold for every point: they propagate out of
# sweep() / monte_carlo() on every backend. Anything else a job raises
# is a per-job failure, recorded in `failed` on every backend.
_REFUSALS = (UnsupportedError, RetiredDeviceError, NetlistError)


__all__ = [
    "SweepResult",
    "sweep",
    "monte_carlo",
    # v1.4.0 — path-aware variants exploiting cache.refactor_parametric
    "sweep_path_aware",
    "monte_carlo_path_aware",
]


@dataclass
class SweepResult:
    """Result of a parameter sweep or Monte Carlo run.

    `params` and `kpis` are dicts of equal-length arrays. Each index
    corresponds to one simulation: ``params[name][i]`` is the value
    of parameter ``name`` for run ``i``, and ``kpis[name][i]`` is the
    extracted KPI value.

    `shape` is the original grid shape (for `sweep` only — empty tuple
    for Monte Carlo). Reshape any 1-D array via
    ``kpis[name].reshape(shape)`` to get a meshgrid-style 2-D array.
    """
    params: Dict[str, np.ndarray]
    kpis: Dict[str, np.ndarray]
    shape: tuple = ()
    n_simulations: int = 0
    wall_time_s: float = 0.0
    failed: list = field(default_factory=list)  # (index, message) that raised
    backend: str = "serial"  # "serial", "thread", "process" or "kernel"
    # sweep(circuit, ...): kernel_points, symbolic_analyses, preflights
    counters: dict = field(default_factory=dict)

    def to_dataframe(self):
        """Convert to a pandas DataFrame (one row per simulation)."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "to_dataframe() requires pandas — "
                "pip install pandas") from exc
        all_cols = {**self.params, **self.kpis}
        return pd.DataFrame(all_cols)


def _run_one_simulation(args):
    """Worker — runs one simulation. Top-level so multiprocessing can
    pickle it. Returns ``(kpis, step_loop_python_callbacks)``."""
    (builder_factory, kpi_fn, params,
      simulate_kwargs) = args
    # Lazy import inside the worker to support multiprocessing.
    import pulsim as _v2
    builder = builder_factory(**params)
    res = _v2.simulate(builder, **simulate_kwargs)
    return (kpi_fn(res, params),
            tuple(getattr(res, "step_loop_python_callbacks", ("unknown",))))


def _run_one_captured(args, job=None):
    """Process-pool worker: ``("ok", result)`` or ``("failed", message)``;
    a configuration refusal is raised (and re-raised in the parent)."""
    try:
        return "ok", (job or _run_one_simulation)(args)
    except _REFUSALS:
        raise
    except Exception as exc:  # noqa: BLE001 — recorded, as on threads
        return "failed", str(exc)


def _run_one_reraise(args, job):
    """Process-pool worker that lets every exception propagate."""
    return "ok", job(args)


def _run_one_pickled(blob, job, reraise):
    """Process-pool worker: loads its job here, so a job that does not
    load in the child (its module is not importable there) raises in the
    parent by name instead of killing the worker."""
    try:
        args = pickle.loads(blob)
    except Exception as exc:  # noqa: BLE001 — re-raised with the cause
        raise RuntimeError(
            f"backend='process': a worker could not load its job ({exc!r}); "
            "every function in a job must be importable by module name in "
            "a fresh interpreter, with the same pulsim") from None
    return (_run_one_reraise if reraise else _run_one_captured)(args, job)


_BACKENDS = ("auto", "thread", "process")


def _run_jobs(args_iter, *, parallel, backend, n_workers, verbose,
              job=_run_one_simulation, reraise=False):
    """Run every job; returns ``(kpi_list, failed, backend_used)``.

    ``job(args) -> (value, step_loop_python_callbacks)``; default one
    ``simulate`` + ``kpi_fn``. Results are in job order on every
    backend. Every backend records a raising job in ``failed`` and goes
    on, except a configuration refusal (``UnsupportedError``,
    ``RetiredDeviceError``), which holds for every point and
    propagates; with ``reraise`` every exception propagates (a job
    that turns design outcomes into values, ``pulsim.design``).
    """
    if backend not in _BACKENDS:
        raise ValueError(
            f"backend must be one of {_BACKENDS}, got {backend!r}")
    n_runs = len(args_iter)
    kpi_list: list = [{} for _ in range(n_runs)]
    failed: list = []

    def run_captured(i):
        try:
            kpis, cbs = job(args_iter[i])
        except _REFUSALS:
            raise   # a refusal holds for every point
        except Exception as exc:
            if reraise:
                raise
            failed.append((i, str(exc)))
            return None
        kpi_list[i] = kpis
        return cbs

    def progress(done):
        if verbose and done % max(1, n_runs // 10) == 0:
            print(f"    {done}/{n_runs} done")

    if not parallel:
        for i in range(n_runs):
            run_captured(i)
            progress(i + 1)
        return kpi_list, failed, "serial"

    import os
    nw = n_workers if n_workers is not None else \
          max(1, (os.cpu_count() or 2) - 1)
    first = 0
    if backend == "auto":
        # The first job tells whether the step loop calls Python: if
        # it does, threads would serialise on the GIL.
        cbs = run_captured(0) if n_runs else ()
        progress(1)
        backend = "thread" if cbs == () else "process"
        first = min(1, n_runs)
    if verbose:
        print(f"    parallel: {nw} {backend} workers")
    rest = range(first, n_runs)
    if backend == "thread":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(nw) as ex:
            for k, _ in enumerate(ex.map(run_captured, rest), first + 1):
                progress(k)
    else:
        # A multiprocessing.Pool waits forever for a worker that died
        # (spawn: a job whose module the child cannot import); this
        # executor raises BrokenProcessPool instead.
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        blobs = []
        for i in rest:   # refused before any worker starts
            try:
                blobs.append(pickle.dumps(args_iter[i]))
            except Exception as exc:
                raise TypeError(
                    f"backend='process': job {i} does not pickle ({exc}); "
                    "use backend='thread' or top-level functions") from exc
        worker = functools.partial(_run_one_pickled, job=job, reraise=reraise)
        if os.name == "nt":
            nw = min(nw, 61)   # ProcessPoolExecutor's limit on Windows
        with ProcessPoolExecutor(nw) as ex:
            try:
                for k, (i, (status, out)) in enumerate(
                        zip(rest, ex.map(worker, blobs)), first + 1):
                    if status == "ok":
                        kpi_list[i] = out[0]
                    else:
                        failed.append((i, out))
                    progress(k)
            except BrokenProcessPool as exc:
                raise RuntimeError(
                    "backend='process': a worker process died before "
                    f"returning, or its result did not unpickle ({exc}); a "
                    "spawned worker must import the same pulsim and every "
                    "function of the job") from exc
            except BaseException:
                # wait=True: with wait=False the `with` exit no longer joins
                # the manager thread, so workers outlive the call; on 3.10 a
                # GC of the abandoned executor on that thread then deadlocks
                # it and the interpreter hangs at exit.
                ex.shutdown(wait=True, cancel_futures=True)
                raise
    failed.sort()
    return kpi_list, failed, backend


class _CircuitPoints:
    """``sweep(circuit, ...)`` / ``monte_carlo(circuit, ...)``: point
    ``p`` is ``circuit.with_params`` of its parameter names, then
    ``with_value`` of its ``"device.field"`` names. Every point shares
    the circuit's structure, so its symbolic analysis is done once."""

    def __init__(self, circuit):
        self.circuit = circuit

    def __call__(self, **p):
        c = self.circuit.with_params(
            {k: v for k, v in p.items() if "." not in k})
        for k, v in p.items():
            if "." in k:
                c = c.with_value(k, v)
        return c


# simulate() kwargs that put Python in the step loop or act per run: such
# a sweep keeps the Python path.
_PER_RUN_KWARGS = ("step_observer", "closed_loops", "b_extra_fn",
                   "should_continue", "live_stream", "mmc_arms", "on_cache",
                   "resume_from", "sensitivities")


def _run_circuit_points(points, grid, kpi_fn, *, parallel, backend,
                        n_workers, verbose, simulate_kwargs,
                        point_kwargs=None):
    """``sweep(circuit, ...)`` / ``monte_carlo(circuit, ...)`` (task 5.2).

    Point 0 runs through ``simulate`` and records what it handed the pwl
    kernel; every other point is derived, regularised and run by
    ``_run_pwl_points`` on native threads without the GIL, then finished
    by ``simulate`` (its warnings and result attributes, no second run).
    Anything the kernel path cannot replay — another engine, a Python
    hook in the step loop, ``backend="process"`` — runs as before.
    Returns ``(kpi_list, failed, backend_used, stats)``."""
    from . import _circuit_ir as cir
    from . import _pulsim
    from . import simulate

    kw = simulate_kwargs
    n = len(grid)
    stats = {"kernel_points": 0, "symbolic_analyses": 0, "preflights": 0}
    kws = point_kwargs or [kw] * n       # the controllers copied per point
    args_iter = [(points, kpi_fn, p, k) for p, k in zip(grid, kws)]
    if (n < 2 or (parallel and backend == "process")
            or any(kw.get(k) is not None for k in _PER_RUN_KWARGS)
            or kw.get("progress") or kw.get("enable_nonlinear_refresh") is False
            # point 0's recipe replay runs the raw kernel, which does not carry
            # declared nominals (the fixed engine's Newton step test reads them)
            or points.circuit.nominal_tables()[0]):
        return (*_run_jobs(args_iter, parallel=parallel, backend=backend,
                           n_workers=n_workers, verbose=verbose), stats)

    kpi_list: list = [{} for _ in range(n)]
    failed: list = []

    def run_point(i, run=None, recipe=None):
        """Point i through simulate (finishing ``run`` when given; filling
        ``recipe``). Only this call sees the context variables — never a
        simulate() the kpi_fn makes."""
        tokens = [cir.KERNEL_RUN.set(run), cir.PWL_RECIPE.set(recipe)]
        try:
            return simulate(points(**grid[i]) if run is None else run.circuit,
                            **kws[i])
        finally:
            cir.PWL_RECIPE.reset(tokens[1])
            cir.KERNEL_RUN.reset(tokens[0])

    def finish(i, run=None, recipe=None):
        try:
            res = run_point(i, run, recipe)
        except _REFUSALS:
            raise
        except Exception as exc:  # noqa: BLE001 — recorded, as on threads
            failed.append((i, str(exc)))
            return None
        try:
            kpi_list[i] = kpi_fn(res, grid[i])
        except _REFUSALS:
            raise
        except Exception as exc:  # noqa: BLE001
            failed.append((i, str(exc)))
        return res

    recipe: dict = {}
    res0 = finish(0, recipe=recipe)
    rk = recipe.get("kwargs", {})
    native = (res0 is not None and recipe and not recipe["mmc"]
              and not recipe["on_cache"]
              and getattr(res0, "engine_used", None) == "pwl"
              and tuple(getattr(res0, "step_loop_python_callbacks", ("?",))) == ()
              and all(rk.get(k) is None for k in (
                  "b_extra_fn", "step_observer", "should_continue",
                  "live_ring", "resume_from", "tick_fns")))
    if not native:
        rest, rest_failed, used = _run_jobs(
            args_iter[1:], parallel=parallel, backend=backend,
            n_workers=n_workers, verbose=verbose)
        kpi_list[1:] = rest
        failed += [(i + 1, m) for i, m in rest_failed]
        return kpi_list, sorted(failed), used, stats

    import os
    nw = (n_workers if n_workers is not None
          else max(1, (os.cpu_count() or 2) - 1)) if parallel else 1
    names = list(grid[0])
    table = np.array([[float(p[k]) for k in names] for p in grid[1:]],
                     dtype=float).reshape(n - 1, len(names))
    x0 = None if recipe["ic_from_builder"] else rk.get("initial_state")
    runs, st = _pulsim._run_pwl_points(
        points.circuit, names, table, recipe["opts"], float(recipe["dt"]),
        rk["switch_fn"], bool(rk.get("start_from_dc_op", False)),
        rk.get("enable_nonlinear_refresh"),
        None if x0 is None else np.asarray(x0, dtype=float),
        recipe["auto_regularize"], int(nw))
    report, ties = st["report"], tuple(st["ties"])
    stats.update(kernel_points=sum(r is not None for r in runs),
                 symbolic_analyses=int(st["symbolic_analyses"]),
                 preflights=int(st["preflights"]))
    for i, r in enumerate(runs, 1):
        if r is None:
            finish(i)  # raises or records exactly as the Python path
            continue
        result, circuit, builder, own = r
        rep, tz = (report, list(ties)) if own is None else (own[0], list(own[1]))
        finish(i, cir.KernelRun(result, circuit, builder, rep, tz))
    used = "kernel" if stats["kernel_points"] else "serial"
    return kpi_list, sorted(failed), used, stats


def _run_points(args_iter, grid, kpi_fn, parallel, backend, n_workers,
                verbose, simulate_kwargs):
    """``_run_jobs`` for a factory; the kernel path for a circuit."""
    if isinstance(args_iter[0][0] if args_iter else None, _CircuitPoints):
        return _run_circuit_points(
            args_iter[0][0], grid, kpi_fn, parallel=parallel,
            backend=backend, n_workers=n_workers, verbose=verbose,
            simulate_kwargs=simulate_kwargs,
            point_kwargs=[a[3] for a in args_iter])
    return (*_run_jobs(args_iter, parallel=parallel, backend=backend,
                       n_workers=n_workers, verbose=verbose), {})


def _circuit_form(builder_factory, parallel, backend, simulate_kwargs):
    """``(factory, backend)`` for a ``pulsim.Circuit`` first argument:
    its points run on threads, which share the circuit (it is immutable),
    or with ``backend="process"`` in workers that receive it through its
    YAML pickle."""
    from . import Circuit
    if not isinstance(builder_factory, Circuit):
        return builder_factory, backend
    from ._circuit_ir import c_blocks_of
    if parallel and c_blocks_of(builder_factory):
        # Every derived circuit shares the C blocks' handles; each run
        # restarts them (G22), so serial points are independent, but
        # threads would step one block state at once.
        from ._refusal import unsupported
        names = ", ".join(str(h.name) for h in c_blocks_of(builder_factory))
        raise unsupported(
            "sweep", "c_blocks",
            f"sweep(circuit, parallel=True) / monte_carlo: the circuit "
            f"carries C blocks ({names}), one state shared by every point, "
            "so threads would step it at once. Run parallel=False, or pass "
            "a builder factory that adds the blocks per point.")
    # controllers in the keyword arguments: _control_state.point_kwargs
    return _CircuitPoints(builder_factory), (
        "process" if parallel and backend == "process" else "thread")


def sweep(builder_factory: Callable[..., Any],
            *,
            params: Dict[str, Sequence[float]],
            kpi_fn: Callable[..., Dict[str, float]],
            parallel: bool = False,
            n_workers: Optional[int] = None,
            backend: str = "auto",
            verbose: bool = True,
            **simulate_kwargs,
            ) -> SweepResult:
    """Iterate `simulate()` over a parameter grid.

    Parameters
    ----------
    builder_factory
        Function `(**params) -> CircuitBuilder` that constructs a
        populated builder, or a :class:`pulsim.Circuit`: each point is
        then ``circuit.with_params`` of its parameter names (and
        ``with_value`` of its ``"device.field"`` names). Its points
        share one symbolic analysis and run on threads when
        ``parallel`` (``backend="process"`` ships the circuit to each
        worker as YAML; the points there do not share the analysis).
    params
        Dict mapping parameter names to value sequences. The sweep
        runs over the Cartesian product (every combination).
    kpi_fn
        `(SimulationResult, params_dict) -> dict[str, float]`. Called
        once per simulation to extract scalar metrics from the result.
    parallel
        If True, run the jobs on a pool chosen by `backend`. Default
        False (serial).
    n_workers
        Pool size when parallel. Defaults to `os.cpu_count() − 1`.
    backend
        ``"auto"`` (default), ``"thread"`` or ``"process"``; used only
        when ``parallel=True``. ``"auto"`` runs the first job in the
        calling thread and reads its
        ``res.step_loop_python_callbacks``: empty (the step loop is
        native, e.g. a ``make_pwm_switch_fn`` schedule) → the other
        jobs run on threads, which share the GIL-free kernel; any
        Python callable → a process pool. On threads,
        `builder_factory` and `kpi_fn` run concurrently in this
        interpreter, so they must not share mutable state;
        ``"process"`` restores the separate-process model (arguments
        must then pickle, which the native schedules from
        ``make_pwm_switch_fn`` and friends do not). Under ``"auto"``
        the arguments are pickled after the first job ran, so a
        callable that caches an unpicklable object on its first call
        (a ``SwitchStateMask``) must drop it in ``__getstate__``.
        Results are in job order and equal the serial ones on every
        backend; every backend records a raising job in ``failed``,
        and a configuration refusal (``UnsupportedError``,
        ``RetiredDeviceError``) propagates.
    **simulate_kwargs
        Forwarded to `simulate(...)` for each run (t_end, dt,
        switch_fn, etc.).

    Returns
    -------
    SweepResult
        Parallel arrays of parameters and KPIs.
    """
    builder_factory, backend = _circuit_form(builder_factory, parallel, backend,
                                              simulate_kwargs)
    keys = list(params.keys())
    vals = [list(params[k]) for k in keys]
    shape = tuple(len(v) for v in vals)
    grid_iter = list(itertools.product(*vals))
    n_runs = len(grid_iter)

    if verbose:
        print(f"  sweep: {n_runs} simulations "
               f"(grid shape {shape})  "
               f"params: {keys}")

    kws = _point_kwargs(simulate_kwargs, n_runs, parallel)
    args_iter = []
    grid_params = []
    for combo, kw in zip(grid_iter, kws):
        p_dict = dict(zip(keys, combo))
        grid_params.append(p_dict)
        args_iter.append((builder_factory, kpi_fn, p_dict, kw))

    t0 = time.perf_counter()
    with _sweep_points():        # the caller's graphs restart per point
        kpi_list, failed, backend_used, counters = _run_points(
            args_iter, grid_params, kpi_fn, parallel, backend, n_workers,
            verbose, simulate_kwargs)

    wall = time.perf_counter() - t0
    if verbose:
        print(f"  sweep finished in {wall:.2f} s "
               f"({wall*1000/n_runs:.1f} ms / sim, "
               f"{len(failed)} failed)")

    # Stack into parallel arrays.
    params_arr = {k: np.array([p[k] for p in grid_params])
                    for k in keys}
    all_kpi_names = set()
    for d in kpi_list:
        all_kpi_names.update(d.keys())
    kpis_arr = {}
    for name in sorted(all_kpi_names):
        kpis_arr[name] = np.array(
            [d.get(name, np.nan) for d in kpi_list], dtype=float)

    return SweepResult(
        params=params_arr, kpis=kpis_arr, shape=shape,
        n_simulations=n_runs, wall_time_s=wall, failed=failed,
        backend=backend_used, counters=counters,
    )


def monte_carlo(builder_factory: Callable[..., Any],
                  *,
                  distributions: Dict[str, Callable[..., float]],
                  kpi_fn: Callable[..., Dict[str, float]],
                  n_samples: int = 100,
                  seed: Optional[int] = None,
                  parallel: bool = False,
                  n_workers: Optional[int] = None,
                  backend: str = "auto",
                  verbose: bool = True,
                  **simulate_kwargs,
                  ) -> SweepResult:
    """Run a Monte Carlo simulation over random parameter draws.

    Parameters
    ----------
    builder_factory
        `(**params) -> CircuitBuilder`, or a :class:`pulsim.Circuit`
        (as in :func:`sweep`).
    distributions
        Dict mapping parameter names to draw functions. Each draw
        function is called as ``rng_draw(np_default_rng)`` and must
        return a single float. Example:
        ``{"R": lambda r: r.normal(10.0, 1.0)}``
    kpi_fn
        `(res, params) -> dict[str, float]`.
    n_samples
        Number of random draws.
    seed
        RNG seed (default: non-reproducible).

    Other parameters
    ----------------
    Same as :func:`sweep`.
    """
    builder_factory, backend = _circuit_form(builder_factory, parallel, backend,
                                              simulate_kwargs)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_samples):
        s = {name: float(draw(rng))
              for name, draw in distributions.items()}
        samples.append(s)
    if verbose:
        print(f"  monte_carlo: {n_samples} random draws  "
               f"params: {list(distributions)}")

    kws = _point_kwargs(simulate_kwargs, n_samples, parallel)
    args_iter = [(builder_factory, kpi_fn, s, kw)
                 for s, kw in zip(samples, kws)]

    t0 = time.perf_counter()
    with _sweep_points():        # the caller's graphs restart per point
        kpi_list, failed, backend_used, counters = _run_points(
            args_iter, samples, kpi_fn, parallel, backend, n_workers,
            verbose, simulate_kwargs)

    wall = time.perf_counter() - t0
    if verbose:
        print(f"  monte_carlo finished in {wall:.2f} s "
               f"({wall*1000/n_samples:.1f} ms / sim, "
               f"{len(failed)} failed)")

    keys = list(distributions.keys())
    params_arr = {k: np.array([s[k] for s in samples]) for k in keys}
    all_kpi_names = set()
    for d in kpi_list:
        all_kpi_names.update(d.keys())
    kpis_arr = {}
    for name in sorted(all_kpi_names):
        kpis_arr[name] = np.array(
            [d.get(name, np.nan) for d in kpi_list], dtype=float)

    return SweepResult(
        params=params_arr, kpis=kpis_arr, shape=(),
        n_simulations=n_samples, wall_time_s=wall, failed=failed,
        backend=backend_used, counters=counters,
    )


# =============================================================================
# v1.4.0 — path-aware variants exploiting cache.refactor_parametric
# =============================================================================
#
# `sweep_path_aware` / `monte_carlo_path_aware` are drop-in
# replacements for `sweep` / `monte_carlo` that exploit the v1.4.0
# `PwlStateSpaceCache::refactor_parametric` API to avoid rebuilding
# the cache from scratch at every sweep point. Captured speedup on
# the synthetic buck fixture: 3.0–3.7× (see
# `artigos/02_tpel_methods/benchmarks/PARAMETRIC_RESULTS.md`).
#
# Key API differences from the legacy variants:
#   * Takes a SINGLE pre-populated `builder` instead of a
#     `builder_factory(**params)` callable. The cache + pool are
#     built once upfront; the sweep mutates the pool in place via
#     `cache.refactor_parametric`.
#   * `params_dict` keys are **component names** (the first argument
#     of every `add_*` call, e.g. `"R_load"`, `"L_out"`). The
#     device kind is auto-detected via `builder.pool.kind_of(...)`.
#   * Auto-fallback: if any parameter name is unknown or maps to an
#     unsupported device kind (CurrentSource, Diode, MOSFET, …), the
#     helper falls back to the legacy `sweep` / `monte_carlo` path
#     transparently. No user-facing breakage; the user sees a
#     warning and the same `SweepResult` shape.
#   * `parallel=True` is NOT supported — the path-aware variant
#     reuses one cache across all sweep points, which is incompatible
#     with multiprocessing's separate-process model. Use
#     `parallel=True` on the legacy `sweep` for embarrassingly
#     parallel grids; use `sweep_path_aware` for serial sweeps where
#     the per-point speedup matters.
#
# Both helpers return the same `SweepResult` as their legacy
# counterparts so downstream code (DataFrame conversion, plotting,
# etc.) is unchanged.


# The kinds `refactor_parametric` supports, and the value field
# `builder.set_value("<name>.<field>", v)` updates in place for each.
# Lookup happens inside the helper via duck-typing on
# `pool.kind_of()`'s return (its `.name`).
_KIND_TO_FIELD = {
    "Resistor":      "R",
    "Inductor":      "L",
    "Capacitor":     "C",
    "VoltageSource": "V",
}


def _resolve_param_kind(builder, name: str) -> Optional[str]:
    """Look up the device kind for a builder-time component name.

    Returns one of the strings in `_KIND_TO_FIELD`, or None
    if the name is unknown / the kind isn't parametric-refactor-supported.
    """
    try:
        b_id = builder.branch_id_of(name)
    except Exception:
        return None
    try:
        kind = builder.pool.kind_of(b_id)
    except Exception:
        return None
    # kind comes back as the `StoredKind` enum; its `.name` attribute
    # is the canonical string ("Resistor", "Inductor", etc.).
    kind_str = getattr(kind, "name", str(kind))
    if kind_str in _KIND_TO_FIELD:
        return kind_str
    return None


def _check_path_aware_eligible(builder,
                                  param_names: Sequence[str]
                                  ) -> tuple[bool, list[str]]:
    """Pre-flight every param name. Returns (eligible, unknown_names).

    If `eligible` is False, the caller should fall back to the legacy
    sweep path. `unknown_names` is the list of names that failed
    resolution (for the warning message).
    """
    unknown = [n for n in param_names if _resolve_param_kind(builder, n) is None]
    return (len(unknown) == 0, unknown)


def _declares_nominals(builder) -> bool:
    """`builder` declares nominal values (set_nominal). A builder that does not
    lower (simulate() would refuse it too) reads False: the raw entry then warns."""
    try:
        return bool(builder.build().nominal_tables()[0])
    except (ValueError, RuntimeError):
        return False


def sweep_path_aware(
    builder,
    *,
    params: Dict[str, Sequence[float]],
    kpi_fn: Callable[..., Dict[str, float]],
    t_end: float,
    dt: float,
    verbose: bool = True,
    **simulate_kwargs,
) -> SweepResult:
    """Path-aware grid sweep over named component parameters (v1.4.0).

    Drop-in replacement for ``sweep`` that exploits the in-house
    `PwlStateSpaceCache::refactor_parametric` API. Builds the cache
    ONCE upfront, then mutates the pool's parameter values and
    re-uses the cached symbolic + most of the L+U factor for every
    sweep point.

    Captured wall-clock speedup: 3.0–3.7× vs legacy ``sweep`` on the
    synthetic buck fixture (see
    `artigos/02_tpel_methods/benchmarks/PARAMETRIC_RESULTS.md`).

    Parameters
    ----------
    builder
        A pre-populated :class:`CircuitBuilder`. NOT a factory —
        the path-aware variant mutates this builder's pool in place.
    params
        Dict mapping **component names** (the first arg of
        `add_*` calls, e.g. ``"R_load"``, ``"L_out"``) to value
        sequences. The sweep runs over the Cartesian product.
    kpi_fn
        ``(SimulationResult, params_dict) -> dict[str, float]``.
        Called once per sweep point to extract scalar KPIs.
    t_end, dt
        Time window and fixed step. Same semantics as ``simulate``.
    verbose
        Print per-row progress + final timing summary.
    **simulate_kwargs
        Forwarded to ``simulate(...)`` for each run (``switch_fn``,
        ``b_extra_fn``, ``start_from_dc_op``, etc.).

    Returns
    -------
    SweepResult
        Same shape as :func:`sweep`. Downstream code is unchanged.

    Notes
    -----
    * **Auto-fallback**: if any param name is unknown to the builder
      or maps to an unsupported device kind (CurrentSource, Diode,
      MOSFET, etc.), the helper logs a warning and silently routes
      to the legacy ``sweep`` path. The user sees the same
      ``SweepResult`` and the same KPI numbers — just no speedup.
    * **Multi-bit refactor**: when the grid covers ≥ 2 changed
      parameters per row, the cache uses
      ``refactor_parametric_batch`` to apply them in one batch.
    * **No parallel mode**: the cache is shared across all sweep
      points. Use legacy ``sweep(parallel=True)`` for that.
    """
    import pulsim as _v2

    keys = list(params.keys())
    vals = [list(params[k]) for k in keys]
    shape = tuple(len(v) for v in vals)
    grid_iter = list(itertools.product(*vals))
    n_runs = len(grid_iter)

    # Pre-flight: are all param names path-aware-eligible?
    eligible, unknown = _check_path_aware_eligible(builder, keys)
    if not eligible:
        import warnings
        warnings.warn(
            f"sweep_path_aware: parameter name(s) {unknown!r} "
            "are not registered as Resistor / Inductor / Capacitor / "
            "VoltageSource components in the builder; falling back "
            "to the legacy sweep() path. To get the v1.4.0 speedup, "
            "rename the affected components or use a path-aware-"
            "compatible device kind.",
            RuntimeWarning, stacklevel=2)
    # declared nominals: the raw kernel replay below does not carry them, so each point
    # takes simulate() (the same fallback), which does
    if not eligible or _declares_nominals(builder):
        # Legacy path needs a builder_factory; wrap the single
        # builder + apply updates via update_* before each sim.
        def _legacy_factory(**p):
            # Mutate the builder's pool, then return it. The legacy
            # sweep() copies the result implicitly via the
            # builder_factory contract — but our single-builder
            # design needs to be careful: legacy sweep runs serially
            # by default, so in-place mutation per call is safe.
            for n, v in p.items():
                kind = _resolve_param_kind(builder, n)
                # kind is None for unsupported names — skip silently
                # so unknown params can be consumed by the user's
                # builder_factory pattern (e.g. a derived value
                # injected into KPIs but not a real pool entry).
                if kind is None:
                    continue
                builder.set_value(f"{n}.{_KIND_TO_FIELD[kind]}", v)
            return builder
        return sweep(_legacy_factory, params=params,
                     kpi_fn=kpi_fn, parallel=False,
                     verbose=verbose, t_end=t_end, dt=dt,
                     **simulate_kwargs)

    # Resolve every param name → (branch_id, field) once.
    resolved = []
    for n in keys:
        kind = _resolve_param_kind(builder, n)
        assert kind is not None, "pre-flight guarantees kind"
        resolved.append((n, builder.branch_id_of(n),
                         _KIND_TO_FIELD[kind]))

    # Build the cache ONCE at the initial values.
    cache = _v2.PwlStateSpaceCache(builder.graph, builder.pool)
    cache.build(dt)

    # Default switch_fn: all switches closed.
    user_switch_fn = simulate_kwargs.pop("switch_fn", None)
    if user_switch_fn is None:
        n_sw = builder.graph.num_switches
        from pulsim import SwitchStateMask
        all_closed = SwitchStateMask(n_sw)
        for i in range(n_sw):
            all_closed.set(i, True)
        user_switch_fn = lambda _t: all_closed  # noqa: E731

    # Sweep
    if verbose:
        print(f"  sweep_path_aware: {n_runs} simulations "
               f"(grid shape {shape})  params: {keys}")

    t0 = time.perf_counter()
    failed: list = []
    kpi_list: list = []
    grid_params: list = []
    total_refactor_us = 0.0

    for i, combo in enumerate(grid_iter):
        p_dict = dict(zip(keys, combo))
        grid_params.append(p_dict)

        # 1. Push pool updates through builder convenience setters.
        for n, b_id, fld in resolved:
            builder.set_value(f"{n}.{fld}", p_dict[n])

        # 2. Refactor every active mask's cached factor via the
        #    path-based update. Batch overload pushes all updates
        #    in one call → single mask-traversal per sweep point.
        if len(resolved) == 1:
            res = cache.refactor_parametric(
                resolved[0][1], p_dict[resolved[0][0]])
        else:
            updates = [(b_id, p_dict[n]) for n, b_id, _ in resolved]
            res = cache.refactor_parametric_batch(updates)
        total_refactor_us += res.wall_time_us

        # 3. Run the transient on the refactored cache.
        try:
            sim = _v2.run_transient(
                cache, builder.graph, builder.pool,
                _make_options(t_end, dt, **simulate_kwargs),
                switch_fn=user_switch_fn,
                **{k: v for k, v in simulate_kwargs.items()
                    if k in {"b_extra_fn", "start_from_dc_op",
                              "step_observer", "initial_state",
                              "should_continue"}})
            _warn_if_breached(sim, f"sweep point {i} {p_dict}")
            kpi_list.append(kpi_fn(sim, p_dict))
        except _REFUSALS:
            raise   # a refusal holds for every point; never a "failed" sample
        except Exception as exc:
            failed.append((i, str(exc)))
            kpi_list.append({})

        if verbose and (i + 1) % max(1, n_runs // 10) == 0:
            print(f"    {i+1}/{n_runs} done")

    wall = time.perf_counter() - t0
    if verbose:
        print(f"  sweep_path_aware finished in {wall:.2f} s "
               f"({wall*1000/n_runs:.1f} ms / sim, "
               f"refactor share: {total_refactor_us/1000/wall*100:.1f}%, "
               f"{len(failed)} failed)")

    params_arr = {k: np.array([p[k] for p in grid_params])
                    for k in keys}
    all_kpi_names: set = set()
    for d in kpi_list:
        all_kpi_names.update(d.keys())
    kpis_arr = {}
    for name in sorted(all_kpi_names):
        kpis_arr[name] = np.array(
            [d.get(name, np.nan) for d in kpi_list], dtype=float)

    return SweepResult(
        params=params_arr, kpis=kpis_arr, shape=shape,
        n_simulations=n_runs, wall_time_s=wall, failed=failed,
    )


def monte_carlo_path_aware(
    builder,
    *,
    distributions: Dict[str, Callable[..., float]],
    kpi_fn: Callable[..., Dict[str, float]],
    n_samples: int,
    t_end: float,
    dt: float,
    seed: Optional[int] = None,
    verbose: bool = True,
    **simulate_kwargs,
) -> SweepResult:
    """Path-aware Monte Carlo (v1.4.0).

    Drop-in replacement for ``monte_carlo`` that exploits
    ``cache.refactor_parametric`` to avoid rebuilding the cache per
    sample. Same auto-fallback semantics as :func:`sweep_path_aware`.

    Parameters
    ----------
    builder
        Pre-populated :class:`CircuitBuilder`.
    distributions
        Dict mapping component names to callables
        ``rng -> float``. Each sample draws ``distributions[name](rng)``.
    kpi_fn
        ``(SimulationResult, params_dict) -> dict[str, float]``.
    n_samples
        Number of Monte Carlo draws.
    t_end, dt
        Time window + fixed step.
    seed
        RNG seed for reproducibility (passed to ``np.random.default_rng``).
    verbose, **simulate_kwargs
        Same as :func:`sweep_path_aware`.
    """
    import pulsim as _v2

    keys = list(distributions.keys())
    eligible, unknown = _check_path_aware_eligible(builder, keys)
    if not eligible:
        import warnings
        warnings.warn(
            f"monte_carlo_path_aware: parameter name(s) {unknown!r} "
            "are not parametric-refactor-supported; falling back to "
            "the legacy monte_carlo() path.",
            RuntimeWarning, stacklevel=2)
    # declared nominals: the raw kernel replay below does not carry them, so each point
    # takes simulate() (the same fallback), which does
    if not eligible or _declares_nominals(builder):
        def _legacy_factory(**p):
            for n, v in p.items():
                kind = _resolve_param_kind(builder, n)
                if kind is not None:
                    builder.set_value(f"{n}.{_KIND_TO_FIELD[kind]}", v)
            return builder
        return monte_carlo(
            _legacy_factory, distributions=distributions,
            kpi_fn=kpi_fn, n_samples=n_samples, seed=seed,
            parallel=False, verbose=verbose,
            t_end=t_end, dt=dt, **simulate_kwargs)

    resolved = []
    for n in keys:
        kind = _resolve_param_kind(builder, n)
        assert kind is not None, "pre-flight guarantees kind"
        resolved.append((n, builder.branch_id_of(n),
                         _KIND_TO_FIELD[kind]))

    cache = _v2.PwlStateSpaceCache(builder.graph, builder.pool)
    cache.build(dt)

    user_switch_fn = simulate_kwargs.pop("switch_fn", None)
    if user_switch_fn is None:
        n_sw = builder.graph.num_switches
        from pulsim import SwitchStateMask
        all_closed = SwitchStateMask(n_sw)
        for i in range(n_sw):
            all_closed.set(i, True)
        user_switch_fn = lambda _t: all_closed  # noqa: E731

    rng = np.random.default_rng(seed)
    samples: list = []
    for _ in range(n_samples):
        sample = {n: float(distributions[n](rng)) for n in keys}
        samples.append(sample)

    if verbose:
        print(f"  monte_carlo_path_aware: {n_samples} samples  "
               f"params: {keys}  seed: {seed}")

    t0 = time.perf_counter()
    failed: list = []
    kpi_list: list = []
    total_refactor_us = 0.0

    for i, sample in enumerate(samples):
        for n, b_id, fld in resolved:
            builder.set_value(f"{n}.{fld}", sample[n])
        if len(resolved) == 1:
            res = cache.refactor_parametric(
                resolved[0][1], sample[resolved[0][0]])
        else:
            updates = [(b_id, sample[n]) for n, b_id, _ in resolved]
            res = cache.refactor_parametric_batch(updates)
        total_refactor_us += res.wall_time_us

        try:
            sim = _v2.run_transient(
                cache, builder.graph, builder.pool,
                _make_options(t_end, dt, **simulate_kwargs),
                switch_fn=user_switch_fn,
                **{k: v for k, v in simulate_kwargs.items()
                    if k in {"b_extra_fn", "start_from_dc_op",
                              "step_observer", "initial_state",
                              "should_continue"}})
            _warn_if_breached(sim, f"MC sample {i}")
            kpi_list.append(kpi_fn(sim, sample))
        except _REFUSALS:
            raise   # a refusal holds for every point; never a "failed" sample
        except Exception as exc:
            failed.append((i, str(exc)))
            kpi_list.append({})

        if verbose and (i + 1) % max(1, n_samples // 10) == 0:
            print(f"    {i+1}/{n_samples} done")

    wall = time.perf_counter() - t0
    if verbose:
        print(f"  monte_carlo_path_aware finished in {wall:.2f} s "
               f"({wall*1000/n_samples:.1f} ms / sim, "
               f"refactor share: "
               f"{total_refactor_us/1000/wall*100:.1f}%, "
               f"{len(failed)} failed)")

    params_arr = {k: np.array([s[k] for s in samples]) for k in keys}
    all_kpi_names: set = set()
    for d in kpi_list:
        all_kpi_names.update(d.keys())
    kpis_arr = {}
    for name in sorted(all_kpi_names):
        kpis_arr[name] = np.array(
            [d.get(name, np.nan) for d in kpi_list], dtype=float)

    return SweepResult(
        params=params_arr, kpis=kpis_arr, shape=(),
        n_simulations=n_samples, wall_time_s=wall, failed=failed,
    )


def _make_options(t_end: float, dt: float, **simulate_kwargs):
    """Build a SimulationOptions struct from the simulate-style kwargs
    we accept. Anything not consumed here gets forwarded to
    run_transient via the caller's filter on the kwargs dict."""
    import pulsim as _v2
    opts = _v2.SimulationOptions()
    opts.t_start = float(simulate_kwargs.get("t_start", 0.0))
    opts.t_end   = float(t_end)
    opts.dt      = float(dt)
    # Pass-through Newton / event knobs if present.
    for k in ("max_newton_iterations", "max_event_iterations"):
        if simulate_kwargs.get(k) is not None:  # None = the kernel default
            setattr(opts, k, int(simulate_kwargs[k]))
    for k in ("tol_newton_dx", "tol_newton_res", "split_snap"):
        if k in simulate_kwargs and simulate_kwargs[k] is not None:
            setattr(opts, k, float(simulate_kwargs[k]))
    for k in ("enable_newton_line_search", "enable_newton_lm",
                "enable_substep_state_correction", "discontinuity_restart"):
        if k in simulate_kwargs and simulate_kwargs[k] is not None:
            setattr(opts, k, bool(simulate_kwargs[k]))
    # review finding PY-1: without this, sweeps could neither opt back
    # into the strict throw nor see it — breaches were fully silent.
    if simulate_kwargs.get("strict_event_iterations"):
        opts.strict_event_iterations = True
    return opts


def _warn_if_breached(sim, combo_desc: str) -> None:
    """review finding PY-1: run_transient no longer throws on diode
    event-iteration breaches, and sweep bypasses simulate()'s loud
    warning — so surface breaches here or sweep KPIs from breached
    runs would be silently plausible-but-degraded."""
    breaches = getattr(sim, "event_iteration_breaches", None)
    if breaches:
        import warnings
        warnings.warn(
            f"sweep: diode event iteration failed to settle on "
            f"{len(breaches)} step(s) for {combo_desc} (first at "
            f"t={breaches[0].t:.6g}). KPIs for this point carry a "
            "one-flip diode-state error near those instants; pass "
            "strict_event_iterations=True to fail such points "
            "instead.",
            stacklevel=4)
