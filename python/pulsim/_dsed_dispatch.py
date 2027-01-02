"""DSED engine dispatch — validation, option resolution, and bridge stub.

This module is internal (note the leading underscore). The PUBLIC
entry point is :func:`pulsim.simulate` with ``engine='dsed'``; the
machinery here is what runs when that flag is selected.

The dispatch has three responsibilities:

1. **Validation** (:func:`_validate_engine_kwargs`) — catch user
   mistakes BEFORE any heavy work happens. Each error message
   tells the user EXACTLY what's wrong and how to fix it.
2. **Option resolution** (:func:`_resolve_dsed_options`) — apply
   sensible defaults + user overrides, producing a fully-resolved
   :class:`DSEDOptions` struct that the scheduler can consume.
3. **Bridge stub** (:func:`run_dsed_from_builder`) — the entry
   point that would adapt a :class:`pulsim.CircuitBuilder` to the
   PED scheduler. Currently raises :class:`NotImplementedError` with
   an honest path-forward message; the PED kernel itself (Gates 1-5)
   is fully validated and accessible via :mod:`pulsim.dsed` directly.

User-facing knobs:

* ``rtol`` / ``atol`` — RK45 tolerances (default 1e-6 / 1e-9)
* ``dt`` — interpreted as ``dt_max`` (step cap) for the dsed engine
* ``integrator`` — ``'auto'`` (default), ``'rk45'``, or ``'bdf2'``.
  ``'auto'`` takes, in order: the exact (closed-form) stepper when the
  mode has one; otherwise the stiffness detector's choice of DOPRI5 or
  BDF2. ``'rk45'`` also takes the exact stepper when it exists.
* ``stiffness_threshold`` — when ``|λ_max|·h > threshold``, dispatcher
  picks BDF2 (default 10.0) for a mode with no exact stepper
* ``h_bdf2`` — fixed step for BDF2 segments (default 1e-6)

See ``notes/GATE5_PROGRESS.md`` for captured performance across 13
reference scenarios.
"""

from __future__ import annotations

import bisect as _bisect
import functools
import re
import sys

import numpy as _np
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, cast

from ._pulsim import (  # type: ignore[import-not-found]
    NativeMultiMaskPwm,
    NativePwm2Switch,
    SwitchSchedule,
    UnsupportedError,
)
from ._pulsim import run_option_defaults as _run_option_defaults  # type: ignore[import-not-found]
from ._refusal import _UnsupportedNotImplemented, unsupported
from ._plan import emit as _emit
from .errors import OptionsError
from .errors import options_error as _options_error
from . import _exact_route as _exact_route_mod
from . import _pulsim as _kern_mod  # type: ignore[attr-defined]

# The pulsim package, read by attribute at call time (as `from . import X`
# in a function reads it, monkeypatches included) without the relative
# import's per-call cost (importlib's _handle_fromlist / ModuleSpec.parent,
# ~30 bytecodes each: simulate() pays them on every exact run).
_pkg = sys.modules[__package__]


# =============================================================================
# Type aliases (public for downstream type-hints)
# =============================================================================

# Auto = exact stepper when the mode has one, else the stiffness
# detector's DOPRI5/BDF2 choice; rk45/bdf2 = force one integrator for
# ALL modes (rk45 still takes the exact stepper where it exists).
IntegratorChoice = Literal["auto", "rk45", "bdf2", "fixed"]

_DEFAULTS = _run_option_defaults()


# =============================================================================
# Resolved options struct (internal — user doesn't construct directly)
# =============================================================================


@dataclass
class DSEDOptions:
    """Fully-resolved DSED options after validation + defaults.

    User-supplied kwargs to :func:`pulsim.simulate` are funneled
    through :func:`_resolve_dsed_options` which produces one of these.
    The scheduler downstream reads ONLY this struct.
    """
    # Defaults: sim::Defaults (the one table, add-kernel-simulation-object).
    rtol: float = _DEFAULTS["rtol_exact"]
    atol: float = _DEFAULTS["atol_exact"]
    dt_max: float = _DEFAULTS["dt_max_exact"]
    dt_init: float = _DEFAULTS["dt_init_exact"]
    integrator: IntegratorChoice = "auto"
    stiffness_threshold: float = _DEFAULTS["stiffness_threshold"]
    h_bdf2: float = _DEFAULTS["h_bdf2"]
    store_every: int = 1
    t_start: float = 0.0
    switch_fn: Optional[Callable[[float], Any]] = None
    initial_state: Optional[Any] = None
    progress: Any = False


# =============================================================================
# Validation
# =============================================================================


# 'exact' is the canonical name of the event-driven exact engine, 'dsed' its
# legacy alias (add-exact-propagator-strategy D11; simulate() maps one to the other).
_VALID_ENGINES = ("auto", "pwl", "exact", "dsed", "trbdf2")
_VALID_INTEGRATORS = ("auto", "rk45", "bdf2", "fixed")

# (The dsed-only kwargs that get the leak-warning if user passes
# them while engine='pwl' are enumerated inline in
# _validate_engine_kwargs below — keeping the list local to its
# usage site so it doesn't drift out of sync.)


class _InconsistentInitialState(OptionsError):
    """A full-MNA initial_state that no reduced state reproduces (an
    OptionsError, so still a ValueError)."""
    option = "initial_state"


def _validate_engine_kwargs(
    *,
    engine: str,
    dt: Optional[float],
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    dt_init: Optional[float] = None,
    integrator: Optional[str] = None,
    stiffness_threshold: Optional[float] = None,
    h_bdf2: Optional[float] = None,
) -> None:
    """Defensive validation of engine + related kwargs.

    Raises :class:`ValueError` on the common mistakes; emits a
    :class:`UserWarning` (rather than erroring) on dsed-only kwargs
    leaked into ``engine='pwl'`` so existing scripts that copy-paste
    kwargs don't suddenly break.
    """
    # --- engine name itself ---
    if engine not in _VALID_ENGINES:
        raise _options_error(
            "engine",
            f"simulate(): unknown engine={engine!r}; "
            f"expected one of {_VALID_ENGINES}"
        )

    # --- engine='pwl' branch ---
    if engine == "pwl":
        if dt is None or dt <= 0:
            raise _options_error(
                "dt",
                "simulate(engine='pwl'): a positive `dt` is required. "
                "Either pass `dt=...` for fixed-step trapezoidal, or "
                "switch to `engine='dsed'` for variable-step (no dt "
                "needed)."
            )
        # Options this engine does not honour (rtol, atol, dt_init,
        # integrator, ...) are refused by simulate() from the option x
        # engine table once the run's engine is known; they used to be a
        # warning here, and then ignored.
        return

    # --- engine='auto' / 'trbdf2' branch. 'auto' ROUTES (to the
    #     variable-step engine when the circuit qualifies, to the
    #     fixed-step one otherwise); 'trbdf2' names the
    #     variable-step engine explicitly and refuses instead of
    #     routing. dt is optional in both and acts as the step
    #     ceiling h_max. ---
    if engine in ("auto", "trbdf2"):
        if dt is not None and dt <= 0:
            raise _options_error(
                "dt",
                f"simulate(engine={engine!r}): dt (used as the step "
                f"ceiling h_max here) must be positive, got {dt!r}")
        if rtol is not None and rtol <= 0:
            raise _options_error(
                "rtol",
                f"simulate(engine={engine!r}): rtol must be "
                f"positive, "
                f"got {rtol!r}")
        if atol is not None and atol <= 0:
            raise _options_error(
                "atol",
                f"simulate(engine={engine!r}): atol must be "
                f"positive, "
                f"got {atol!r}")
        if dt_init is not None and dt_init <= 0:
            raise _options_error(
                "dt_init",
                f"simulate(engine={engine!r}): dt_init must be "
                f"positive, "
                f"got {dt_init!r}")
        return

    # --- engine='dsed' branch ---
    if rtol is not None and rtol <= 0:
        raise _options_error(
            "rtol",
            f"simulate(engine='dsed'): rtol must be positive, got {rtol!r}"
        )
    if atol is not None and atol <= 0:
        raise _options_error(
            "atol",
            f"simulate(engine='dsed'): atol must be positive, got {atol!r}"
        )
    if dt_init is not None and dt_init <= 0:
        raise _options_error(
            "dt_init",
            f"simulate(engine='dsed'): dt_init must be positive, "
            f"got {dt_init!r}"
        )
    if integrator is not None:
        if integrator not in _VALID_INTEGRATORS:
            raise _options_error(
                "integrator",
                f"simulate(engine='dsed'): unknown integrator={integrator!r}; "
                f"expected one of {_VALID_INTEGRATORS}"
            )
        if integrator in ("rk45", "bdf2"):
            # add-exact-propagator-strategy 12.1 (decided 2026-11-29)
            _emit("deprecated_option",
                  f"simulate(engine={engine!r}, integrator={integrator!r}) is "
                  "deprecated and removed in 4.0; leave `integrator` unset "
                  "(integrator='auto'). Until then 'rk45' remains the way to "
                  "select the event-driven integrator on a diode-free circuit "
                  "(a Monitor there needs it).", DeprecationWarning, stacklevel=4)
    if stiffness_threshold is not None and stiffness_threshold <= 0:
        raise _options_error(
            "stiffness_threshold",
            f"simulate(engine='dsed'): stiffness_threshold must be "
            f"positive, got {stiffness_threshold!r}"
        )
    if h_bdf2 is not None and h_bdf2 <= 0:
        raise _options_error(
            "h_bdf2",
            f"simulate(engine='dsed'): h_bdf2 must be positive, "
            f"got {h_bdf2!r}"
        )
    if dt is not None and dt <= 0:
        raise _options_error(
            "dt",
            f"simulate(engine='dsed'): dt (used as dt_max here) must "
            f"be positive, got {dt!r}"
        )


# =============================================================================
# Option resolution (apply defaults + heuristics + user overrides)
# =============================================================================


def _resolve_dsed_options(
    *,
    dt: Optional[float] = None,
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    dt_init: Optional[float] = None,
    integrator: Optional[str] = None,
    stiffness_threshold: Optional[float] = None,
    h_bdf2: Optional[float] = None,
    store_every: int = 1,
    t_start: float = 0.0,
    switch_fn: Optional[Callable[[float], Any]] = None,
    initial_state: Optional[Any] = None,
    progress: Any = False,
) -> DSEDOptions:
    """Apply defaults + heuristics to produce a :class:`DSEDOptions`.

    Heuristics (none of which the user has to know about):

    * **dt_max**: if user passed ``dt``, use it. Otherwise default to
      10 µs (covers typical PWM up to ~10 kHz; the PI controller
      adapts down naturally for higher f_sw). A plain callable without
      ``next_edge_after`` is sampled in windows of ``dt_max / 10`` = 1 µs
      (4 samples each until its pulse widths are learned), so such a run
      steps at most 1 µs; so is one whose ``next_edge_after`` answers
      +inf (a user's +inf is never "no edge"). The default constant mask
      (no ``switch_fn``) has no edge: polled every ``dt / 10`` when ``dt``
      is given (those samples are kept), never without it on the native
      builder path (F-X-4: a 2 s DC resistor stored 2,000,002 samples on
      that poll). Still polled without ``dt``: ``integrator='bdf2'`` (its
      h/10 poll is its step), recorders fed from the stored rows
      (``_trust_no_edge``), a circuit with a diode (its turn-off after a
      tie was dropped on the longer steps) and the sensitivity run.
    * **h_bdf2**: default 1 µs (reasonable for stiff segments at
      typical power-electronics scales).
    * **dt_init**: default 1 ns (PI controller grows from here).

    Validation must be called FIRST — this function assumes its
    inputs are sane.
    """
    dt_max = dt if (dt is not None and dt > 0) else _DEFAULTS["dt_max_exact"]

    # integrator was already validated to be in _VALID_INTEGRATORS;
    # cast for the type checker.
    resolved_integrator = cast(
        IntegratorChoice,
        integrator if integrator is not None else "auto",
    )

    return DSEDOptions(
        rtol=rtol if rtol is not None else _DEFAULTS["rtol_exact"],
        atol=atol if atol is not None else _DEFAULTS["atol_exact"],
        dt_max=dt_max,
        dt_init=dt_init if dt_init is not None else _DEFAULTS["dt_init_exact"],
        integrator=resolved_integrator,
        stiffness_threshold=(
            stiffness_threshold if stiffness_threshold is not None
            else _DEFAULTS["stiffness_threshold"]
        ),
        h_bdf2=h_bdf2 if h_bdf2 is not None else _DEFAULTS["h_bdf2"],
        store_every=store_every,
        t_start=t_start,
        switch_fn=switch_fn,
        initial_state=initial_state,
        progress=progress,
    )


# =============================================================================
# Bridge — CircuitBuilder → PED scheduler
# =============================================================================


# Surfaced only when the C++ extractor throws: the underlying reason, the
# engines that take the circuit, and the options this call resolved. (It
# used to list long-fixed causes -- floating capacitors, nonlinear devices --
# and point to a design note that ships with no wheel.)
_BRIDGE_FALLBACK_MESSAGE = (
    "pulsim.simulate(engine='dsed', builder=...): the C++ extractor "
    "rejected this topology: {underlying}\n"
    "Run it with engine='pwl' (with dt) or engine='trbdf2'; "
    "pulsim.exact_route(...) reports which segments of a run the exact "
    "engine can take.\n"
    "\n"
    "Resolved DSED options for this call:\n"
    "  rtol = {rtol}, atol = {atol}\n"
    "  dt_max = {dt_max}, integrator = {integrator!r}\n"
    "  stiffness_threshold = {stiffness_threshold}"
)


def _exact_result(
    times,
    states,
    *,
    states_full=None,
    switch_states=None,
    right_limit_index=None,
    right_limit_states=None,
    right_limit_switch_states=None,
    reinit_records=(),
    n_accept: int = 0,
    n_reject: int = 0,
    n_events: int = 0,
    n_rk45_steps: int = 0,
    n_bdf2_steps: int = 0,
    n_exact_steps: int = 0,
    cpu_time_seconds: float = 0.0,
    gate_stats=None,
):
    """The exact engine's run as a :class:`pulsim.SimulationResult`
    (add-probes-and-recorders D3: one result type on every engine).

    ``times``, ``states``, ``switch_states`` and ``reinit_records`` are
    the kernel result's own fields. A ``reinit_records`` entry is written
    for each eigen-direction of a projection whose residual exceeds 1e-9 of
    the circuit's scale along it (each state counted at least at the
    circuit's vscale for a capacitor or iscale for an inductor): a located
    zero of an ideal diode's current writes none, and neither does a real
    cut-set jump below that bound (1e-7 A cut in a circuit carrying 1e4 A is
    projected silently, dW ~ 5e-18 J). ``states`` is the reconstructed
    full-MNA trajectory (node voltages, then source and inductor branch
    currents: the pwl engine's row layout) when the kernel returned one,
    else the reduced integrator state. The exact-engine extras are
    attributes of the instance:

    * ``states_reduced`` / ``has_full_states`` -- the reduced integrator
      state, and whether ``states`` is the full MNA vector;
    * ``n_accept`` / ``n_reject`` / ``n_events`` / ``n_rk45_steps`` /
      ``n_bdf2_steps`` / ``n_exact_steps`` / ``cpu_time_seconds`` --
      read-only properties over ``res.stats`` (exact-engine results
      only);
    * ``switch_states`` -- the per-sample mode mask, ``(n, n_switches)``
      bool, the same record the pwl / trbdf2 engines carry. Each full
      MNA sample is reconstructed THROUGH that sample's mask, so a
      switched branch's current is exactly ``g(bit) · v`` there.
      ``None`` when the kernel returned only reduced states (no node
      voltages to apply it to) or no typed mask (the Python-adapter
      path, which never carries PWL diodes).
    * ``right_limit_index`` / ``right_limit_states`` /
      ``right_limit_switch_states`` -- at every sample where an event
      fired, the RIGHT limit: the full MNA state and the mask the next
      step starts from (the post-event state rebuilt through the
      post-event mask). The sample itself is the LEFT limit, the state
      the step that ended there produced, under ``switch_states[k]``.
      A switched branch's current jumps between the two, so a time
      integral must start each step from the right limit of its first
      sample (``pulsim._result_views.step_start_states``); a trapezoid
      from the left limit read a DCM boost diode's average current at
      0.0234 A against 0.0535 A. Empty when no event fired, ``None``
      when ``switch_states`` is ``None``.
    """
    GridKind = _kern_mod.GridKind; SimulationResult = _kern_mod.SimulationResult
    t_arr = _np.asarray(times, dtype=float).reshape(-1)
    arr = _np.asarray(states, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(len(t_arr), -1) if len(t_arr) else arr.reshape(0, 0)
    arr.setflags(write=False)
    full = None
    if states_full is not None:
        full = _np.asarray(states_full, dtype=float)
        if full.size == 0 or full.ndim != 2 or full.shape[0] != len(t_arr):
            full = None
        else:
            full.setflags(write=False)
    sw = None
    if switch_states is not None and full is not None:
        sw = _np.asarray(switch_states, dtype=bool)
        if sw.ndim != 2 or sw.shape[0] != len(t_arr):
            sw = None
    res = SimulationResult()
    res._adapter_fill(t_arr, full if full is not None else arr, sw,
                      list(reinit_records))
    res._set_run_info("dsed", GridKind.Accepted, {
        "n_steps": int(n_accept), "n_accept": int(n_accept),
        "n_reject": int(n_reject), "n_mode_events": int(n_events),
        "n_rk45_steps": int(n_rk45_steps), "n_bdf2_steps": int(n_bdf2_steps),
        "n_exact_steps": int(n_exact_steps),
        "cpu_time_seconds": float(cpu_time_seconds), **(gate_stats or {})})
    res.states_reduced = arr
    res.has_full_states = full is not None
    # add-exact-propagator-strategy D10: per visited mask the
    # propagator tier (1 eig, 2 Pade, 3 none), kappa2 and the reason
    # for any tier but 1, plus n_eig / n_pade / n_phi_cache_hits /
    # n_predicate_evals. Event instants and predicate types as
    # arrays. Set by the native builder path; None elsewhere.
    res.exact = None
    res.initial_condition_adjustment = None
    res.event_times = None
    res.event_types = None
    rl_idx = rl_states = rl_sw = None
    if sw is not None and right_limit_index is not None:
        rl_idx = _np.asarray(right_limit_index, dtype=_np.int64)
        rl_states = _np.asarray(right_limit_states, dtype=float)
        rl_sw = _np.asarray(right_limit_switch_states, dtype=bool)
        if rl_idx.size == 0:
            rl_states = _np.zeros((0, full.shape[1]))
            rl_sw = _np.zeros((0, sw.shape[1]), dtype=bool)
        ok = (rl_idx.ndim == 1
              and rl_states.shape == (rl_idx.size, full.shape[1])
              and rl_sw.shape == (rl_idx.size, sw.shape[1])
              and (rl_idx.size == 0
                   or (rl_idx.min() >= 0
                       and rl_idx.max() < len(t_arr)
                       # strictly increasing (np.all(np.diff(..) > 0), as ufuncs)
                       and _np.logical_and.reduce(rl_idx[1:] > rl_idx[:-1]))))
        if ok:
            for a in (rl_idx, rl_states, rl_sw):
                a.setflags(write=False)
        else:
            rl_idx = rl_states = rl_sw = None
    res.right_limit_index = rl_idx
    res.right_limit_states = rl_states
    res.right_limit_switch_states = rl_sw
    return res


class _EventProjections(Mapping):
    """``diagnostics['event_projections']``: every projection of the parasitic cluster
    at an event, rule on or off (never silent; F-SB-3 / F-R-3). Keys: ``n_projections``;
    ``capped`` (more projections than the 1000 records kept); ``projection_max_by_column``
    (per stored column the largest amplitude it moved; zeros rule off, where the default
    path recovers nothing); ``projections`` (instant ``t``, largest ``amplitude`` -- rule
    off max |Δx| over the state --, its stored ``column`` or None, the cluster's slowest
    ``tau``). Built on first read: a run that never reads it pays nothing."""

    def __init__(self, native_res, t_start: float, ncol: int):
        # the raw keys are read on first use: construction is on every simulate() (overhead ratchet)
        self._raw = (native_res, t_start, ncol)
        self._d: Optional[dict] = None

    def _built(self) -> dict:
        if self._d is None:
            nr, t0, ncol = self._raw
            recs, pm = nr.get("projection_records"), nr.get("projection_max_row")
            n, t0 = int(nr.get("n_projections", 0)), float(t0)
            recs = _np.asarray(recs if recs is not None else _np.zeros((0, 4)), dtype=float).reshape(-1, 4)
            pm = _np.asarray(pm if pm is not None else [], dtype=float)
            off = pm.size - ncol   # the stored columns are the tail of the recovered vector
            self._d = dict(
                n_projections=n, capped=n > len(recs),
                projection_max_by_column=(pm[-ncol:] if pm.size >= ncol > 0 else _np.zeros(ncol)),
                projections=[
                    {"t": float(t) + t0, "amplitude": float(a), "tau": float(tau),
                     # a row that is not a stored column (or none, rule off): None
                     "column": int(r) - off if 0 < ncol <= pm.size and r >= off else None}
                    for t, a, r, tau in recs])
        return self._d

    def __getitem__(self, key):
        return self._built()[key]

    def __iter__(self):
        return iter(self._built())

    def __len__(self) -> int:
        return len(self._built())

    def __repr__(self) -> str:
        return repr(self._built())


def _gate_stats(native_res) -> dict:
    """``res.stats`` gate counts (add-unified-event-queue 3.4 / 5.3): the gate
    edges the run landed (``GateEdge`` events; every declared edge is its own
    event unless another lies within the engine's time margin, >= 1e-15 s), and
    for a switch_fn sampled without ``next_edge_after`` the pulses seen narrower
    than the spacing their bit was sampled at."""
    ety = native_res.get("event_types")
    d = {"n_gate_events": 0 if ety is None else int((_np.asarray(ety) == 0).sum())}
    if "n_gate_undersampled" in native_res:
        d["n_gate_undersampled"] = int(native_res["n_gate_undersampled"])
        d["gate_pulse_min"] = float(native_res["gate_pulse_min"])
        d["gate_sample_spacing_max"] = float(native_res["gate_sample_spacing_max"])
        warn_gate_undersampled(native_res, "simulate(engine='dsed')",
                               "res.stats.n_gate_undersampled",
                               "Pass a smaller dt (samples are at most dt/10 apart) or ",
                               stacklevel=6)
    return d


def warn_gate_undersampled(native_res, who: str, where: str, remedy: str,
                           stacklevel: int) -> None:
    """The narrow-pulse warning (add-unified-event-queue 3.4) when a native
    dict counts a pulse narrower than its sample spacing; ``remedy`` is the
    sentence's start before "give the callable a next_edge_after(t) method"."""
    if not native_res.get("n_gate_undersampled", 0):
        return
    _emit("unlocated_edges",
        f"{who}: the switch_fn (no next_edge_after) produced a "
        f"gate pulse of {float(native_res['gate_pulse_min']):.3g} s, narrower than the spacing at "
        f"which the engine had been sampling that gate (at most "
        f"{float(native_res['gate_sample_spacing_max']):.3g} s), so pulses that narrow may have been "
        f"missed ({where}). {remedy}give the callable a next_edge_after(t) method.",
        UserWarning, stacklevel=stacklevel + 1)


def _fill_interval_means(compute, t_start: float, res) -> None:
    """res.interval_means' first read (wave 28): the closed-form means the
    binding's ``compute`` returns, relabelled by ``t_start``."""
    im = compute()
    if im is not None:
        res._set_interval_means(im["t0"] + t_start, im["t1"] + t_start, im["states"])


def _interval_sq(compute, t_start: float, forms, prods, cut=()):
    """(t0, t1, (m, len(prods)) exact interval means of f_a(y) * f_b(y)) of the native
    ``interval_sq``: ``forms`` lists linear forms [(full column, coefficient), ...],
    ``prods`` tuples of form indices multiplied (column -1: the constant 1); or None.
    ``cut``: (row, length) pairs, rows increasing: only those intervals, each over its
    first ``length`` (t1 = t0 + length)."""
    im = compute([[(int(c), float(w)) for c, w in f] for f in forms],
                 [[int(j) for j in pq] for pq in prods],
                 [(int(k), float(h)) for k, h in cut])
    return None if im is None else (im["t0"] + t_start, im["t1"] + t_start, im["states"])


# ---- res.avg / res.rms / res.integral on a grid run (_recorders._mean_pass) ----
# wave 59: the stored-row pass of _recorders takes these for engine='dsed' results
# that carry ``_interval_sq_fn`` (dt, dt_out, output_rtol=0) and nothing else.


def _atom_forms(builder, res, atom: str, affine: bool):
    """``(kind, V, L)`` of an atom on a dsed grid run: ``kind`` 'a' (affine reading
    ``s * L(y) + o``) or 'p' (``V(y) * (s * L(y) + o)``), the forms as tuples of
    (full column, coefficient); None where neither applies."""
    from . import _recorders as _rec
    def form(cols, coef, div=1.0):
        return tuple((int(c), float(w) / float(div)) for c, w in zip(cols, coef))
    sr = _rec._state_reading(builder, res, atom)
    if sr is None:
        return None
    dev = len(sr) == 5 and isinstance(sr[0], str) and sr[0] == "dev"
    if atom[0] == "p":
        v_lin, i_lin = (sr[4], sr[4]) if dev else (sr if len(sr) == 2 else (None, None))
        if v_lin is None or len(v_lin) != 3 or len(i_lin) != 3:
            return None
        return "p", form(*v_lin), form(*i_lin)
    lf = sr[4] if dev else sr
    if not affine or len(lf) != 3:
        return None
    return "a", form(*lf), form(*lf)


def _products(af, sq=True):
    """The form products an atom's exact moments need: ``L*L`` (affine); ``V*L``,
    ``V*V*L*L``, ``V*V*L``, ``V*V`` (``p()``: its mean and mean square; ``sq`` False:
    its mean only)."""
    kind, fv, fl = af
    if kind == "a":
        return [(fl, fl)]
    return [(fv, fl), (fv, fv, fl, fl), (fv, fv, fl), (fv, fv)] if sq else [(fv, fl)]


# the reading cache's bound: products beyond the newest four are dropped once the cache
# holds more than this many bytes (32 MiB: 10 products of 400 000 intervals); the first
# pass also takes every standard reading's product (each node's and each device's square,
# each device's power) while they fit in it: one native pass for every further probe
_QUAD_CACHE_BYTES = 32 << 20   # wave 61c: 96 MiB held a 2e6-row run above the release's peak


def _standard_products(res, sq=False):
    """Each node's square, each device's current squared and its power (V*L) on this
    circuit (wave 61: one native pass for them; a pass per new probe cost 4.5 s for 12
    probes where the release took 0.11 s)."""
    from . import _recorders as _rec
    builder = res._builder
    std = [f"v({builder.graph.node_name(k)})" for k in range(builder.graph.num_nodes)]
    for c in builder.components():
        if c.get("kind") in _rec._MEAN_KINDS:
            std += [f"i({c['name']})", f"p({c['name']})"]
    out = []
    for a in std:
        af = _atom_forms(builder, res, a, True)   # None for a reading it has not
        if af is not None:
            out += _products(af, False) if not sq else (
                _products(af, True)[1:] if af[0] == "p" else [])
    return out


def _quad_cache(res, t, prods):
    """Per stored row the exact interval mean of each product of forms in ``prods``
    (native ``interval_sq``), or None. wave 60: only the products asked for are
    computed (wave 59 computed every standard reading of the circuit on the first
    call: 75 products, 240 MB on a 400 000-row run); the answers stay on the result,
    bounded by ``_QUAD_CACHE_BYTES`` beyond the newest four products. The cache holds
    plain arrays of the answer, never a view of the result."""
    base = res
    from ._result_views import _ResultView
    while isinstance(base, _ResultView):
        base = object.__getattribute__(base, "_result")
    cache = getattr(base, "_dsed_quad_cache", None)
    if cache is None:
        cache = {}
    todo = [pq for pq in dict.fromkeys(prods) if pq not in cache]
    keep = cache.get("\0keep", frozenset())
    if todo and "\0std" not in cache:
        cache["\0std"] = None   # once per result
        # wave 65: the standard products are kept (never evicted) up to 8x the cache's
        # bound: at 599k rows the 32 MiB bound held 7 of llc's 27, and 7 of 12 probes
        # paid a full native pass each (~6 s; 49 s for 12 probes)
        room = 8 * _QUAD_CACHE_BYTES // (8 * max(int(t.size), 1)) - len(todo)
        keep = frozenset([pq for pq in dict.fromkeys(_standard_products(res))
                          if pq not in cache and pq not in todo][:max(room, 0)])
        todo += [pq for pq in dict.fromkeys(_standard_products(res)) if pq in keep]
    if todo and "\0stdsq" not in cache and any(len(pq) > 2 for pq in todo):
        # wave 61b: the first rms of a p() takes every device's p() squares in the same
        # pass (one pass per rms p() was 14 passes on llc)
        cache["\0stdsq"] = None
        room = _QUAD_CACHE_BYTES // (8 * max(int(t.size), 1)) - len(todo) - (len(cache) - 1)
        todo += [pq for pq in dict.fromkeys(_standard_products(res, True))
                 if pq not in cache and pq not in todo][:max(room, 0)]
    if todo:
        forms = list(dict.fromkeys(f for pq in todo for f in pq))
        got = res._interval_sq_fn([list(f) for f in forms],
                                  [[forms.index(f) for f in pq] for pq in todo])
        if got is None:
            return None
        t0, t1 = cache.get("\0t", (None, None))
        if t0 is None or t0.shape != got[0].shape:
            t0, t1 = _np.array(got[0], dtype=float), _np.array(got[1], dtype=float)
            # another interval set: the old answers go (the markers of this pass stay)
            cache = {k: None for k in ("\0std", "\0stdsq") if k in cache} | {"\0t": (t0, t1)}
            keep = keep & frozenset(todo)
        if keep:
            cache["\0keep"] = keep
        vals = _np.asarray(got[2], dtype=float)
        for j, pq in enumerate(todo):   # kept ones: views of one block (no second copy)
            cache[pq] = vals[:, j] if pq in keep else vals[:, j].copy()
        del vals, got
        keys = [k for k in cache if k not in ("\0t", "\0std", "\0stdsq", "\0map", "\0keep")
                and k not in keep]
        size = sum(cache[k].nbytes for k in keys)
        for k in keys[:-4]:
            if size <= _QUAD_CACHE_BYTES:
                break
            if k not in prods:
                size -= cache.pop(k).nbytes
        try:
            base._dsed_quad_cache = cache
        except AttributeError:
            pass
    t0, t1 = cache["\0t"]
    key = (int(t.size), float(t[0]), float(t[-1]))
    if cache.get("\0map", (None,))[0] != key:   # the row of each interval, kept per grid
        cache["\0map"] = (key, *_row_map(t, t0, t1))
    rows, sel = cache["\0map"][1:]
    out = _np.full((t.size, len(prods)), _np.nan)
    out[rows] = _np.column_stack([cache[pq][sel] for pq in prods])
    return out


def exact_moments(res, atoms, affine, t, r, st, exact_affine=True, sq=True):
    """engine='dsed' on a grid (dt, dt_out, output_rtol=0; ``res._interval_sq_fn``):
    per interval ``r`` and atom the exact mean ``m`` and mean square ``S`` of the
    reading from the flow (NaN where none). Within an interval the mode is fixed, so
    an affine reading is ``s * L(y) + o`` (``L`` the linear form of ``_state_reading``,
    ``s`` / ``o`` per interval read off the reading of an all-zero and a unit state)
    and ``p()`` is ``V(y) * (s * L(y) + o)``: ``m`` and ``S`` take the exact interval
    means of ``L``, ``V`` (``interval_means``) and of ``L*L``, ``V*L`` (native
    ``interval_sq``). The row reading of a transient faster than the rows was a
    parabola or a line: p(Vin) of a synchronous buck at dt_out 1e-7 read 20x.
    ``exact_affine`` False: affine readings keep their row pass (only ``p()`` is read
    here). An interval the native pass cannot read exactly (NaN) keeps the row reading,
    with a RuntimeWarning naming the reading. ``sq`` False: ``S`` of ``p()`` stays NaN
    (no rms asked: its products of three and four forms are not computed)."""
    builder = getattr(res, "_builder", None)
    if getattr(res, "_interval_sq_fn", None) is None or builder is None:
        return None
    import warnings
    k = r.size

    def law(atom, lf):
        return _law(res, st.shape, atom, lf, r)

    plan = {}
    for a_i, a in enumerate(atoms):
        af = _atom_forms(builder, res, a, bool(affine[a_i]))
        if af is None or (af[0] == "a" and not exact_affine):
            continue
        so = law(f"i({a[2:-1]})" if af[0] == "p" else a, af[2])
        if so is not None:
            plan[a_i] = (af, so)
    if not plan:
        return None
    want = list(dict.fromkeys(pq for af, _ in plan.values() for pq in _products(af, sq)))
    quad = _quad_cache(res, t, want)
    if quad is None:
        return None
    quad = quad[r]
    bad = [a for a_i, a in enumerate(atoms) if a_i in plan and _np.isnan(
        quad[:, [want.index(pq) for pq in _products(plan[a_i][0], sq)]]).any()]
    if bad:
        warnings.warn(
            f"engine='dsed': {', '.join(bad)}: some row intervals hold an oscillation too fast "
            "for the exact interval reading of a mode without an eigenbasis (or a power's "
            "square); those intervals keep the reading between the stored rows, which can be "
            "far off there. Pass dt with more rows per period, or use trbdf2.",
            RuntimeWarning, stacklevel=6)
    cols = sorted({c for af, _ in plan.values() for f in af[1:] for c, _ in f})
    if cols:
        im = res.interval_means
        lin_c = _rows_of(t, im["t0"], im["t1"], _np.asarray(im["states"])[:, cols])[r]

    def E(*pq):
        return quad[:, want.index(pq)]
    m = _np.full((k, len(atoms)), _np.nan)
    S = _np.full((k, len(atoms)), _np.nan)

    def mean(f):
        return lin_c[:, [cols.index(c) for c, _ in f]] @ _np.array([w for _, w in f]) if f else _np.zeros(k)
    for a_i, ((kind, fv, fl), (sl, o)) in plan.items():
        if kind == "p":   # p = V (s L + o)
            m[:, a_i] = sl * E(fv, fl) + o * mean(fv)
            if sq:
                S[:, a_i] = sl * sl * E(fv, fv, fl, fl) + 2.0 * sl * o * E(fv, fv, fl) + o * o * E(fv, fv)
        else:
            m[:, a_i] = sl * mean(fl) + o
            S[:, a_i] = sl * sl * E(fl, fl) + 2.0 * sl * o * mean(fl) + o * o
    return m, S


def _law(res, n, atom, lf, r):
    """(s, o) per row ``r`` of an affine reading ``s * L + o`` on the form ``lf`` (read off
    the reading of an all-zero and a unit state; ``n`` the states' shape), or None."""
    import warnings
    from . import _recorders as _rec
    from ._result_views import _ResultView
    if not lf:
        return None
    zero, unit = _ResultView(res), _ResultView(res)
    # every row is the same: zero-stride views (three full copies were 430 MB on 2e6 rows)
    zero.states = _np.broadcast_to(_np.zeros(n[1:]), n)
    e1 = _np.zeros(n[1:])
    e1[lf[0][0]] = 1.0 / lf[0][1]
    e = _np.broadcast_to(e1, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = _rec._reading(zero, atom)[r]
        unit.states = e
        s1 = _rec._reading(unit, atom)[r]
        unit.states = _np.broadcast_to(2.0 * e1, n)
        s2 = _rec._reading(unit, atom)[r]
    if not _np.all(_np.abs(s2 - 2.0 * s1 + o) <= 1e-12 * (_np.abs(s1) + _np.abs(o) + 1e-300)):
        return None   # not affine in that form: keep the row reading
    return s1 - o, o


def _cut_moments(res, af, law, k, t, hs, sq):
    """(m, S): the exact mean and mean square of an atom (``af`` its forms, ``law`` its
    (s, o) at row ``k``) over [t[k-1], t[k-1] + hs] from the flow, or None."""
    kind, fv, fl = af
    prods = _products(af, sq) + [(fl,)] + ([(fv,)] if kind == "p" else [])
    forms = list(dict.fromkeys(f for pq in prods for f in pq))
    got = res._interval_sq_fn([list(f) for f in forms],
                              [[forms.index(f) for f in pq] for pq in prods], [(k, hs)])
    if got is None or len(got[0]) != 1 or not _np.isclose(got[0][0], t[k - 1], rtol=0.0,
                                                           atol=1e-12 * abs(t[k - 1]) + 1e-300):
        return None
    v = _np.asarray(got[2], dtype=float)[0]

    def E(*pq):
        return v[prods.index(pq)]
    s, o = float(law[0][0]), float(law[1][0])
    if kind == "p":
        m = s * E(fv, fl) + o * E(fv)
        S = s * s * E(fv, fv, fl, fl) + 2.0 * s * o * E(fv, fv, fl) + o * o * E(fv, fv) if sq else 0.0
    else:
        m = s * E(fl) + o
        S = s * s * E(fl, fl) + 2.0 * s * o * E(fl) + o * o
    return (m, S) if _np.isfinite(m) and _np.isfinite(S) else None


def exact_window(res, probe: str, field: str, a: float, b: float):
    """engine='dsed': ``integral`` / ``avg`` / ``rms`` of a one-reading probe over [a, b]
    where a bound falls inside a stored row interval, from the exact flow (wave 61: the
    row pieces' shape read a Q = 500 ring's window inside one row 11.9 V for 10 V); the
    stored rows between the bounds keep the record pass. None where it does not apply
    (no bound inside a row, a reading without the flow's forms, a row the flow does not
    reach): the caller keeps its reading."""
    from . import _pulsim
    from . import _recorders as _rec
    from ._result_views import states_as_array
    builder = getattr(res, "_builder", None)
    if getattr(res, "_interval_sq_fn", None) is None or builder is None or not (b > a):
        return None
    if field not in ("integral", "avg", "rms"):
        return None   # min / max: the flow's moments are not an extremum (read 4.196 V for 5 V)
    atoms = list(_pulsim._probe_atoms(probe))
    if len(atoms) != 1 or atoms[0] != probe.replace(" ", "") or "," in atoms[0]:
        # a sum of readings (v(a,r) = v(a) - v(r)): the sum of its terms' windows, so res.avg
        # stays linear in its probes (the rows' cut pieces read v(a,r) 4.669 for 5.240 on an
        # LLC at output_rtol=0); rms is not linear: it keeps the record pass.
        # shortcut: rms of a sum keeps the rows' cut pieces; exact needs the combined form
        lt = None if field == "rms" else _rec.linear_terms(probe)
        if lt is None:
            return None
        parts = [exact_window(res, q, "integral", a, b) for q in lt[1]]
        if any(x is None for x in parts):
            return None
        s = lt[0] * (b - a) + sum(c * x for c, x in zip(lt[1].values(), parts))
        return s if field == "integral" else s / (b - a)
    atom = atoms[0]
    t = _np.asarray(res.times, dtype=float)
    if not (t[0] <= a and b <= t[-1]):
        return None
    ka, kb = int(_np.searchsorted(t, a, "right")), int(_np.searchsorted(t, b, "left"))
    in_a, in_b = t[ka - 1] != a if ka > 0 else False, t[kb] != b
    if not (in_a or in_b):
        return None
    affine = atom[0] == "v" or (atom[0] == "i" and (
        _rec._descriptor(builder, atom[2:-1]) or {}).get("kind") in _rec._MEAN_KINDS)
    af = _atom_forms(builder, res, atom, affine)
    if af is None:
        return None
    sq = field == "rms"
    st_shape = states_as_array(res).shape
    lin = {}

    def part(k, hs):   # ∫ and ∫y² over [t[k-1], t[k-1] + hs]
        if k not in lin:
            lw = _law(res, st_shape, f"i({atom[2:-1]})" if af[0] == "p" else atom, af[2],
                      _np.array([k]))
            lin[k] = lw
        if lin[k] is None:
            return None
        ms = _cut_moments(res, af, lin[k], k, t, hs, sq)
        return None if ms is None else (ms[0] * hs, ms[1] * hs)
    acc = [0.0, 0.0]

    def add(x, sign=1.0):
        if x is None:
            return False
        acc[0] += sign * x[0]
        acc[1] += sign * x[1]
        return True
    if in_a and in_b and ka == kb:   # both bounds inside one row interval
        if not (add(part(ka, b - t[ka - 1])) and add(part(ka, a - t[ka - 1]), -1.0)):
            return None
    else:
        lo, hi = (t[ka] if in_a else a), (t[kb - 1] if in_b else b)
        if in_a and not (add(part(ka, t[ka] - t[ka - 1])) and add(part(ka, a - t[ka - 1]), -1.0)):
            return None
        if in_b and not add(part(kb, b - t[kb - 1])):
            return None
        if hi > lo:
            rec = _rec.Recorder("_measure", [probe], keep="none", windows=[(lo, hi)])
            w = _rec.record_result(res, [rec], flips=True, sq="rms" if sq else False)[
                "_measure"].windows[probe]
            acc[0] += float(w["integral"][0])
            acc[1] += float(w["rms"][0]) ** 2 * (hi - lo) if sq else 0.0
    if field == "integral":
        return acc[0]
    if field == "avg":
        return acc[0] / (b - a)
    return float(_np.sqrt(max(acc[1], 0.0) / (b - a)))


def exact_product_window(res, probe: str, field: str, a: float, b: float):
    """engine='dsed' on a grid (dt, dt_out, output_rtol=0): ``integral`` / ``avg`` over
    [a, b] of a product of two different affine readings, ``X*Y`` (``v(k)*i(L)``), from the
    exact flow. Inside a row interval the mode is fixed and both factors are affine in the
    state, so the mean of the product is ``sx sy E[Lx Ly] + sx oy E[Lx] + ox sy E[Ly] + ox oy``
    with the forms' exact interval means (native ``interval_sq``, one pass over the rows
    the window touches, cut at its bounds). The row pieces match each reading's own mean
    and mean square, not their product: a series RLC (5 MHz, Q 10) read 5.80x its
    capacitor's energy over 1.3 us at output_rtol=0 (two rows), silently. None where it
    does not apply (another expression, a reading without the flow's forms, a row the
    flow does not reach); a run without a grid option keeps its row pass (the output rule
    places its rows)."""
    from . import _pulsim
    from . import _recorders as _rec
    from ._result_views import states_as_array
    builder = getattr(res, "_builder", None)
    if (getattr(res, "_interval_sq_fn", None) is None or builder is None or not (b > a)
            or field not in ("integral", "avg") or getattr(res, "_sq_nogrid", False)):
        return None
    atoms = list(_pulsim._probe_atoms(probe))
    e = probe.replace(" ", "")
    sign = -1.0 if e[:1] == "-" else 1.0   # one leading sign: -v(k)*i(L)
    body = e[1:] if e[:1] in ("+", "-") else e
    if len(atoms) != 2 or sorted(body.split("*")) != sorted(atoms) or any("," in x for x in atoms):
        return None
    t = _np.asarray(res.times, dtype=float)
    if not (t[0] <= a and b <= t[-1]):
        return None
    forms = []
    for x in atoms:
        aff = x[0] == "v" or (x[0] == "i" and (
            _rec._descriptor(builder, x[2:-1]) or {}).get("kind") in _rec._MEAN_KINDS)
        af = _atom_forms(builder, res, x, aff)
        if af is None or af[0] != "a":
            return None
        forms.append(af[2])
    ka, kb = int(_np.searchsorted(t, a, "right")), int(_np.searchsorted(t, b, "left"))
    k = _np.arange(max(ka, 1), kb + 1)
    hs = _np.minimum(t[k], b) - t[k - 1]
    k, hs = k[hs > 0], hs[hs > 0]
    if not k.size:
        return None
    fl = list(dict.fromkeys(forms))
    prods = [[fl.index(forms[0]), fl.index(forms[1])], [fl.index(forms[0])], [fl.index(forms[1])]]
    shape = states_as_array(res).shape

    def area(k, hs):   # the product's integral over the first hs of each interval k
        laws = [_law(res, shape, x, f, k) for x, f in zip(atoms, forms)]
        got = res._interval_sq_fn([list(f) for f in fl], prods,
                                  [(int(i), float(h)) for i, h in zip(k, hs)])
        if any(lw is None for lw in laws) or got is None or len(got[0]) != k.size:
            return None
        E = _np.asarray(got[2], dtype=float)
        (sx, ox), (sy, oy) = laws
        v = float(_np.sum(hs * (sx * sy * E[:, 0] + sx * oy * E[:, 1] + ox * sy * E[:, 2] + ox * oy)))
        return v if _np.isfinite(v) else None
    v = area(k, hs)
    if v is not None and a > t[k[0] - 1]:   # less the part of the first interval before a
        head = area(k[:1], _np.array([a - t[k[0] - 1]]))
        v = None if head is None else v - head
    if v is None:
        return None
    return sign * (v if field == "integral" else v / (b - a))


def _row_map(t, t0, t1):
    """(rows, sel): interval ``sel[j]`` of (t0, t1) is ``(t[rows[j]-1], t[rows[j]]]`` (a row
    stored twice keeps its first)."""
    t0, t1 = _np.asarray(t0, dtype=float), _np.asarray(t1, dtype=float)
    r = _np.searchsorted(t, t1)
    sel = _np.flatnonzero((r > 0) & (r < t.size))
    r = r[sel]
    ok = (t[r] == t1[sel]) & (t[r - 1] == t0[sel])
    r, sel = r[ok], sel[ok]
    r, first = _np.unique(r, return_index=True)
    return r, sel[first]


def _rows_of(t, t0, t1, vals):
    """Per stored row ``k`` the row of ``vals`` whose interval is ``(t[k-1], t[k]]``
    (NaN where none; a row stored twice keeps its first)."""
    t0, t1 = _np.asarray(t0, dtype=float), _np.asarray(t1, dtype=float)
    out = _np.full((t.size, vals.shape[1]), _np.nan)
    r = _np.searchsorted(t, t1)
    ok = (r > 0) & (r < t.size)
    r, t0, t1, vals = r[ok], t0[ok], t1[ok], vals[ok]
    ok = (t[r] == t1) & (t[r - 1] == t0)
    r, vals = r[ok], vals[ok]
    r, first = _np.unique(r, return_index=True)
    out[r] = vals[first]
    return out


def exact_pieces(ex, q, line, affine, y0, y1):
    """The three Gauss-Legendre piece values of every interval with exact moments
    (:func:`exact_moments`): each reading keeps the shape of its row reading (an
    affine one its quadratic, ``p()`` its line at the three points), shifted to the
    exact mean and scaled to the exact mean square, so avg, integral and rms are exact
    over a whole interval (the rms of ``p()`` too: its mean square is the exact mean of
    ``V² (s L + o)²``)."""
    from . import _recorders as _rec
    m, S = ex
    w = _np.array([5.0, 8.0, 5.0])[:, None, None] / 18.0
    has = _np.isfinite(m)   # S NaN (warned): the row shape shifted to the exact mean
    Lg = _np.stack([y0 + (y1 - y0) * s for s in _rec._GL_S])
    Q = _np.where(affine, _np.stack(q), Lg)
    with _np.errstate(invalid="ignore", divide="ignore"):
        d = Q - (w * Q).sum(axis=0)
        vq = (w * d * d).sum(axis=0)
        vt = _np.maximum(S - m * m, 0.0)
        alt = _np.array([1.0, 0.0, -1.0])[:, None, None] * _np.sqrt(1.8 * vt)
        Y = _np.where(vq > 1e-24 * (m * m + vt), m + _np.sqrt(vt / vq) * d, m + alt)
        Y = _np.where(_np.isfinite(S), Y, m + d)
    out = [_np.where(has, Y[i], q[i]) for i in range(3)]
    return out, line, affine | has


def _result_from_native(native_res, t_start: float, grid_rows: bool = False,
                        called_as: str = "simulate(engine='exact', output_rtol=...)"):
    """The result of a Bridge.11 run (``run_*_native_builder``). ``t_start``:
    the engine ran on its own clock from 0; every time it reports is
    relabelled here (the loss events in the binding, ``t_offset``)."""
    import numpy as np
    if t_start:
        for rd in native_res.get("reinit_records", ()):
            rd["t"] += t_start
        for key in ("mode_shadow", "mode_selection", "mode_guard"):
            g = native_res.get(key)
            if g is not None:
                for s in (g, g.get("lcp", {})):
                    for e in s.get("disagreements", ()):
                        e["t"] += t_start
                if "repair_times" in g:
                    g["repair_times"] = [t + t_start for t in g["repair_times"]]
    # One array conversion, not one per sample.
    times = (np.asarray(native_res["times"], dtype=float)
             + float(t_start))
    res = _exact_result(
        times=times,
        states=native_res["states"],
        states_full=native_res.get("states_full"),
        switch_states=native_res.get("switch_states"),
        right_limit_index=native_res.get("right_limit_index"),
        right_limit_states=native_res.get("right_limit_states"),
        right_limit_switch_states=native_res.get(
            "right_limit_switch_states"),
        reinit_records=native_res.get("reinit_records", []),
        n_accept=native_res.get("n_accept", 0),
        n_reject=native_res.get("n_reject", 0),
        n_events=native_res.get("n_events", 0),
        n_rk45_steps=native_res.get("n_rk45_steps", 0),
        n_bdf2_steps=native_res.get("n_bdf2_steps", 0),
        n_exact_steps=native_res.get("n_exact_steps", 0),
        cpu_time_seconds=native_res.get("cpu_time_seconds", 0.0),
        gate_stats=_gate_stats(native_res),
    )
    ex = native_res.get("exact")
    # add-exact-propagator-strategy D11: the route record (report only), built on first read
    res.exact = None if ex is None else _exact_route_mod.exact_record(
        ex, native_res.get("switch_states"))
    et = native_res.get("event_times")
    res.event_times = (None if et is None
                       else np.asarray(et) + float(t_start))
    res.event_types = native_res.get("event_types")
    # the intervals' exact means, computed on the first read of res.interval_means
    # (res.avg / res.integral); popped, since diagnostics['event_projections'] keeps
    # native_res alive
    lz = native_res.pop("interval_means", None)
    if lz is not None:
        res._interval_means_lazy = functools.partial(_fill_interval_means, lz, float(t_start))
    # wave 58: the exact mean of a branch voltage's square per interval, for the loss
    # summary and res.avg / res.rms (wave 60: runs without a grid option too)
    sq = native_res.pop("interval_sq", None)
    if sq is not None and grid_rows:
        res._interval_sq_fn = functools.partial(_interval_sq, sq, float(t_start))
    res.diagnostics = {}
    for key in ("mode_shadow", "mode_selection", "mode_guard", "gauge_nodes"):
        if key in native_res:
            res.diagnostics[key] = native_res[key]
    # a diode predicate that kept the mode: a sample break, not an event (res.event_times);
    # res.n_events counts both: len(event_times) + len(event_breaks)
    if "event_breaks" in native_res:
        res.diagnostics["event_breaks"] = np.asarray(native_res["event_breaks"]) + float(t_start)
    ncol = res.states.shape[1] if getattr(res, "has_full_states", False) else 0
    if "projection_records" in native_res:
        res.diagnostics["event_projections"] = _EventProjections(native_res, t_start, ncol)
    if "n_output_capped" in native_res:   # the output-grid rule (output_rtol)
        # The rule's counters, floors (rows certified "constant up to rounding"
        # at their rounding floor) and every projection of the parasitic
        # cluster at an event (the keys of _EventProjections), never silent:
        # built in C++ (_output_grid_dict documents the keys; one call instead
        # of ~160 bytecodes per simulate(), test_simulate_overhead).
        og = res.diagnostics["output_grid"] = _kern_mod._output_grid_dict(
            native_res, ncol, float(t_start))
        if og["output_budget_t"] is not None:
            _emit("output_budget",
                f"simulate(engine='dsed' without dt / dt_out): the run's stored-row budget "
                f"({OUTPUT_BUDGET:,} rows) ran out at t = {og['output_budget_t']:.6g} s; from there "
                "the rows are the default grid and linear interpolation between them is NOT "
                "within output_rtol (diagnostics['output_grid']['output_budget_t']). Pass dt_out "
                "for a fixed output step (same trajectory), or raise output_rtol, or shorten the run.",
                RuntimeWarning, stacklevel=4)
        if og["n_output_inconsistent"]:
            _emit("output_inconsistent",
                f"{called_as}: {og['n_output_inconsistent']} output "
                "rule call(s) met a fast mode whose content did not decay as its own closed form "
                "says (the eigenbasis's or the propagator's error, not a transient); the step was "
                "bounded without that part, and the bound with it is those rows' floor there "
                "(diagnostics['output_grid']['output_floor_by_column']): linear interpolation is "
                "within max(output_rtol, that floor).",
                RuntimeWarning, stacklevel=4)
        if og["n_output_capped"] or og["n_output_unbounded"]:
            _emit("output_cap",
                f"{called_as}: the output grid's sample cap "
                f"bit in {og['n_output_capped']} interval(s) and {og['n_output_unbounded']} "
                "step(s) had no diagonalising basis to bound: linear interpolation between "
                "those samples is NOT within output_rtol (diagnostics['output_grid']), and "
                "integrals taken from the stored record there (with_event_limits, rms, the "
                "loss summary) are chords over those gaps (res.avg / res.integral of affine "
                "readings take the exact interval means); in-loop recorders integrate the "
                "exact trajectory. Pass dt for a fixed output step.",
                RuntimeWarning, stacklevel=4)
    # dependent states: the impulsive re-initialisations at mode entry
    # are the result's own `reinit_records` (filled by _exact_result)
    return res


# The snapshot's controller block of the exact engine (step::ControllerState
# kind Exact): the reduced state, the schedule position and the step memory.
_EXACT_SNAPSHOT_KIND = 3


def _mark_no_snapshot(res, integrator: str, t_start) -> None:
    """A run that keeps no snapshot says why: its final_snapshot stays invalid
    with the cause and the workaround, which resume_from refuses by name."""
    from . import _pulsim as _k
    if integrator == "bdf2":
        why = ("engine='dsed' ran this circuit on integrator='bdf2' (fixed-step "
               "BDF2), which keeps no snapshot; the event-driven and the 'auto' "
               "integrators write one. Run the first segment without "
               "integrator='bdf2'")
    elif t_start:
        why = (f"engine='dsed' ran a fresh run with t_start={t_start!r} on its "
               "own clock from 0, so it writes no snapshot (its time would be "
               "wrong). Run the first segment without t_start")
    else:
        return
    s = _k.SolverSnapshot()
    s.invalid_reason = why
    res._set_final_snapshot(s)


_AUTO_SNAPSHOT_TAG = 101.0   # dsed/scheduler_auto.hpp AutoResumeState::kTag


def _auto_snapshot(snap) -> bool:
    """Whether an exact-engine snapshot was written by integrator='auto'."""
    cs = snap.controller_state
    return (cs is not None and cs[0] == _EXACT_SNAPSHOT_KIND and len(cs[1]) > 0
            and float(cs[1][0]) == _AUTO_SNAPSHOT_TAG)


def _check_resume_snapshot(snap, integrator, t_start) -> None:
    """Refuse by name a snapshot the exact engine cannot continue exactly
    (session 24): another integrator, a shifted clock, or another engine's
    device histories it has no state for. A recorder's state (field 18) is
    continued by the in-loop feed (session 26), or refused by
    simulate(recorders=...) when this run cannot feed it."""
    if integrator == "bdf2":
        raise unsupported(
            "dsed", "resume_from", message=
            "simulate(engine='dsed', integrator='bdf2', resume_from=...): the "
            "snapshot is written and read by the event-driven integrator only. "
            "Drop integrator='bdf2'.")
    if t_start and float(t_start) != float(snap.t):
        raise unsupported(
            "dsed", "resume_from", message=
            f"simulate(engine='dsed', resume_from=..., t_start={t_start!r}): the "
            f"exact engine resumes on its own clock at the snapshot's instant "
            f"({snap.t!r} s); a different t_start would relabel time. Drop t_start.")
    cs = snap.controller_state
    if cs is not None and cs[0] == _EXACT_SNAPSHOT_KIND:
        return
    if not len(snap.stamped_mask):
        raise unsupported(
            "dsed", "resume_from", message=
            "simulate(engine='dsed', resume_from=...): the snapshot does not say "
            "which mask its state was solved under (no stamped_mask: a hand-built "
            "or pre-v3 snapshot), so its state cannot be read as one mode's.")
    layout = list(getattr(snap, "dev_layout", []) or [])
    if any(int(n) for n in layout[1:]):
        raise unsupported(
            "dsed", "resume_from", message=
            "simulate(engine='dsed', resume_from=...): the snapshot carries "
            "stateful-device histories (saturable inductor, Coss, IGBT tail, ...) "
            "the exact engine has no state for. Resume on the engine that wrote it.")


def _resume_state(snap, native_adapter, mask, builder, n_state):
    """The reduced state the resumed run starts from: its own (C++ reads the
    snapshot's payload; zeros of the right size here), or another engine's
    full state reduced under its stamped mask — refused by name when that is
    not one state of the mode (a full state off the mode's constraints)."""
    import numpy as np
    cs = snap.controller_state
    if cs is not None and cs[0] == _EXACT_SNAPSHOT_KIND:
        return np.zeros(n_state, dtype=float)
    x_full = np.asarray(snap.x, dtype=float)
    n_mna = builder.pool.state_size(builder.graph)
    if x_full.shape != (n_mna,):
        raise unsupported(
            "dsed", "resume_from", message=
            f"simulate(engine='dsed', resume_from=...): the snapshot's state has "
            f"{x_full.shape[0]} entries, this circuit's full state {n_mna}: it "
            "belongs to a different circuit.")
    native_adapter.set_mask(mask)
    x0, adj = native_adapter.reduced_state_from_full(x_full)
    nn = builder.graph.num_nodes
    scale = max(1.0, float(np.abs(x_full[:nn]).max(initial=0.0)))
    if adj > 1e-9 * scale:
        raise unsupported(
            "dsed", "resume_from", message=
            f"simulate(engine='dsed', resume_from=...): the snapshot's state is "
            f"not one state of its mode on this engine (a capacitor voltage moves "
            f"by {adj:.3g} V when read as the mode's reduced state). Resume on "
            "the engine that wrote it.")
    return np.asarray(x0, dtype=float)


def _has_edge_oracle(sf) -> bool:
    """Whether the DSED scheduler can ask ``sf`` for its next gate edge."""
    if isinstance(sf, (NativePwm2Switch, NativeMultiMaskPwm)):
        return True
    if isinstance(sf, SwitchSchedule):
        return bool(sf.has_edges)
    return hasattr(sf, "next_edge_after")


# The circuit's own time-varying sources: the native adapter evaluates them at
# the engine's clock (C++), which no Python wrapper can move.
_TIMED_SOURCE_KINDS = frozenset((
    "sine_voltage_source", "sine_current_source", "pulse_voltage_source",
    "pulse_current_source", "pwm_voltage_source", "pwl_current_source"))


class _OnAbsoluteClock:
    """A gate / ``b_extra_fn`` read at the absolute time ``tau + t0`` while
    the exact engine's clock ``tau`` runs from 0."""

    __slots__ = ("fn", "t0")

    def __init__(self, fn, t0: float):
        self.fn, self.t0 = fn, t0

    def __call__(self, tau):
        return self.fn(tau + self.t0)


class _OnAbsoluteClockEdges:
    """A gate with an edge oracle on the absolute clock. Each edge ``e`` is
    handed to the engine as ``te = e - t0``; a read at ``tau`` keeps its order
    with every handed-out edge (``te`` reads ``e``, a later ``tau`` reads after
    ``e``, an earlier one before it): ``tau + t0`` alone rounds onto or across
    ``e`` once ulp(t0) exceeds the engine's own margin past an edge (a gate
    switching strictly after its edges ran inverted at t0 = 20 s)."""

    __slots__ = ("fn", "t0", "_te", "_e")

    def __init__(self, fn, t0: float):
        self.fn, self.t0, self._te, self._e = fn, t0, [], []

    def _abs(self, tau: float) -> float:
        a = tau + self.t0
        k = _bisect.bisect_right(self._te, tau)
        if k:                                   # the last edge at or before tau
            if self._te[k - 1] == tau:
                return self._e[k - 1]
            a = max(a, _np.nextafter(self._e[k - 1], _np.inf))
        if k < len(self._te):                   # the first edge after tau
            a = min(a, _np.nextafter(self._e[k], -_np.inf))
        return a

    def __call__(self, tau):
        return self.fn(self._abs(tau))

    def next_edge_after(self, tau):
        e = float(self.fn.next_edge_after(self._abs(tau)))
        if not (e < float("inf")):
            return e
        te = max(e - self.t0, _np.nextafter(tau, _np.inf))   # still after tau
        k = _bisect.bisect_left(self._te, te)
        if k == len(self._te) or self._te[k] != te:
            if len(self._te) >= 4096 and k:      # keep the recent edges, in order
                del self._te[:k // 2], self._e[:k // 2]
                k -= k // 2
            self._te.insert(k, te)
            self._e.insert(k, e)
        return te


def relabel_failure(e: BaseException, t0: float) -> None:
    """A typed give-up of a fresh ``t_start`` run (``ConvergenceError``,
    ``DiodeModeInconsistentError``): its ``t_failed`` is on the engine's
    clock; relabel it as the result's times are (the message text is the
    kernel's and keeps the engine's clock)."""
    t = getattr(e, "t_failed", None)
    if isinstance(t, float):
        e.t_failed = t + t0


def on_absolute_clock(builder, t0: float, switch_fn, b_extra_fn):
    """``simulate(t_start=t0)`` on the exact engine, a fresh run: the engine
    runs on its own clock from 0 and its outputs are relabelled by ``t0``
    (``_result_from_native``, the loss events in the binding), so every input
    it reads a time from is shifted here, the one place (``_run_dsed``): the
    gate and its edge oracle, ``b_extra_fn``. The circuit's own time-varying
    sources are evaluated by the native adapter and cannot be shifted from
    Python: refused by name. Control ticks with t_start are refused by
    ``_compose_for``."""
    for c in builder.components():
        if c["kind"] in _TIMED_SOURCE_KINDS:
            raise unsupported(
                "dsed", "t_start", device=c["name"], message=
                f"simulate(engine='dsed', t_start={t0!r}): the exact engine runs a "
                f"fresh run on its own clock from 0, and the time-varying source "
                f"{c['name']!r} ({c['kind']}) is evaluated on that clock (it would "
                f"run {t0!r} s early). Start at t_start=0 (resume_from a snapshot "
                "continues on the absolute clock), or use engine='pwl' / 'trbdf2'.")
    if switch_fn is not None:
        from .periodic_steady_state import _closed_loop_source
        src = _closed_loop_source(switch_fn)
        if src:   # its controller would run on the engine's clock (and the wrapper
            # would hide it from the sensitivity path's own refusal)
            raise unsupported(
                "dsed", "t_start", message=
                f"simulate(engine='dsed', t_start={t0!r}): switch_fn comes from "
                f"{src}: the exact engine runs a fresh run on its own clock from 0, "
                "and a gate that follows a controller is not shifted onto it. Start "
                "at t_start=0, or use engine='pwl' / 'trbdf2'.")
        if _has_edge_oracle(switch_fn):
            w = _OnAbsoluteClockEdges(switch_fn, t0)
            # t0 ON an edge: the start reads the mask after it, as the
            # uninterrupted run reads it after its edge at t0 (a gate that
            # switches strictly after its edges kept the old mask a period)
            if float(switch_fn.next_edge_after(_np.nextafter(t0, -_np.inf))) == t0:
                w._te, w._e = [0.0], [_np.nextafter(t0, _np.inf)]
            switch_fn = w
        else:
            switch_fn = _OnAbsoluteClock(switch_fn, t0)
    if b_extra_fn is not None:
        b_extra_fn = _OnAbsoluteClock(b_extra_fn, t0)
    return switch_fn, b_extra_fn


# add-complementarity-mode-selection D5: the event step of the shadow LCP.
# h_e = H_E_REL * T_ref (measured band 1e-9..1e-6, probes/h_e_band.out), T_ref the shortest declared period (sine / PWM
# source) or the run length (see DECISIONS.md for the measured band).
H_E_REL = 1e-7
# Slice 2, task 4: the default-mode guard (judge each settled mode, re-decide a
# violating one with the LCP). Module switch for A/B measurements only. Off, the
# settle still decides but is judged: a mode the guard would repair raises
# UnsupportedError('dsed', 'consistent_mode') instead (DECISIONS #26).
MODE_GUARD = True
# Test hook: the settle's round cap (the engine's default, 64). A test lowers it
# to reach the give-up deterministically: the cap is otherwise met only by the
# rounding of a diode pair fighting at rest (macOS yes, Linux / Windows no).
SETTLE_ROUND_CAP = 64
# Relative threshold of the kernel's diode-law check (0 turns it off: tests that
# isolate another refusal).
DIODE_LAW_REL = 1e-3
# The chatter guard's no-advance floor in seconds, a finite time > 0 and at most the run's
# length (None: two locator resolutions): a test knob; other values are refused (OptionsError,
# option 'chatter_floor').
CHATTER_FLOOR = None


def _chatter_floor(t_run: float):
    """CHATTER_FLOOR checked: a real number (not a bool, which Python reads as 1 s; not a
    string, which the binding answered with a raw TypeError), finite, > 0, and at most the
    run's length -- a floor above it refuses every ring of the run as chatter, the harm
    infinity is refused for."""
    import math
    f = CHATTER_FLOOR
    if f is None:
        return None
    ok = isinstance(f, (int, float)) and not isinstance(f, bool) and math.isfinite(f) and f > 0
    if not ok or f > t_run:
        raise _options_error(
            "chatter_floor",
            f"chatter_floor must be a finite time > 0 in seconds (or None: two locator "
            f"resolutions); got {f!r}"
            + (f", which is longer than the run ({t_run:g} s): every ring of it would be "
               f"refused as chatter" if ok else ""))
    return float(f)
# The output rule's sample budget per run (cut steps; output_rtol): past it the rule stops
# cutting, with diagnostics['output_grid']['output_budget_t'] and one RuntimeWarning.
OUTPUT_BUDGET = 2_000_000


def _shadow_h_e(builder: Any, switch_fn: Any, t_window: float) -> float:
    import math
    _kern = _kern_mod
    periods = [float(t_window),
               float(_kern._min_source_period(builder.graph, builder.pool))]
    nxt = getattr(switch_fn, "next_edge_after", None)
    if nxt is not None:                 # a periodic gate: two edges per period
        e1 = float(nxt(0.0))
        e3 = float(nxt(float(nxt(e1))))
        if math.isfinite(e3) and e3 > e1:
            periods.append(e3 - e1)
    return H_E_REL * min(periods)


def _trust_no_edge(dt, rec, feed_slot, n_diodes) -> bool:
    """No dt: a constant gate is not polled (F-X-4), unless recorders read the
    stored rows (no in-loop feed: their chords would span the longer steps) or
    the circuit has a diode: there the 1 us landings are part of the trajectory.
    Without them a bridge behind an ideal transformer kept D1 ON in reverse from
    6.18 ms to 30 ms (its 5.987 ms turn-off after a tie was dropped), as any
    run with dt >= 1e-4 already does; until the locator finds that crossing in a
    long step, a diode circuit keeps the poll. A Monitor changes no run (it
    ends no step), so it does not keep the poll: it reads the first step end
    at or after its instant, up to dt_max late without dt (was dt_max / 10)."""
    return (dt is None and n_diodes == 0
            and (rec._LOOP_PLAN.get() is None or feed_slot.feed is not None))


def _check_dt_out(dt_out, output_rtol, store_every, fixed_step, resume_from) -> None:
    """17.1: dt_out's value, and the options that choose the rows themselves."""
    if isinstance(dt_out, bool) or not 0.0 < float(dt_out) < float("inf"):
        raise _options_error("dt_out", f"simulate(dt_out={dt_out!r}): must be > 0 and finite")
    why = ("output_rtol", "both choose the stored rows") if output_rtol else \
        ("store_every", "both choose the stored rows") if (store_every or 1) != 1 else \
        ("integrator", "integrator='fixed' stores its own grid k*dt") if fixed_step else \
        ("resume_from", "a snapshot does not carry the grid") if resume_from is not None else None
    if why:
        raise unsupported(
            "dsed", "dt_out", message=
            f"simulate(engine='exact', dt_out=..., {why[0]}=...): {why[1]}. Drop one of them.")


def run_dsed_from_builder(
    *,
    builder: Any,                          # pulsim.CircuitBuilder
    t_end: float,
    dt: Optional[float] = None,
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    dt_init: Optional[float] = None,
    integrator: Optional[str] = None,
    stiffness_threshold: Optional[float] = None,
    h_bdf2: Optional[float] = None,
    store_every: int = 1,
    t_start: float = 0.0,
    switch_fn: Optional[Callable[[float], Any]] = None,
    b_extra_fn: Optional[Callable[[float], Any]] = None,
    initial_state: Optional[Any] = None,
    progress: Any = False,
    builder_initial_state: Optional[Any] = None,
    mode_selection: Optional[str] = None,
    allow_implicit_segments: bool = True,
    ticks: Optional[Any] = None,
    output_rtol: Optional[float] = None,
    resume_from: Optional[Any] = None,
    tick_origins: Optional[Any] = None,
    tick_next_k: Optional[Any] = None,
    undriven: Optional[str] = None,
    mode_auto: Optional[dict] = None,
    output_rtol_explicit: bool = True,
    dt_out: Optional[float] = None,
    cont_chain: Optional[Any] = None,
):
    """Run a PED simulation from a :class:`pulsim.CircuitBuilder`.

    ``dt_out`` (add-exact-propagator-strategy 17.1, D15): the stored rows are
    the run's start, every ``t_start + k*dt_out`` (each the exact flow from
    the start of the step that holds it), every event instant (left limit,
    the right limit in ``right_limit_states``) and ``t_end``; a step end
    within rounding of a grid instant is that row. Output only: the steps, the
    events, the ticks and the state are those of the run without it. The
    event-driven integrator's exact steps only; refused by name with
    ``output_rtol``, ``store_every``, ``integrator='fixed'``, a route other
    than the event-driven integrator, ``resume_from`` and a numeric segment.

    ``resume_from`` (a ``SolverSnapshot``): continue at its committed
    instant on the run's own clock (``t_end`` absolute). A snapshot of this
    engine (controller kind 3) carries the reduced state, the mode and the
    schedule position; another engine's is reduced from its full state under
    its stamped mask, refused by name where that is not one state of the
    mode, and its modes are decided at t as at a start.

    ``mode_auto``: the record of ``mode_selection='auto'`` as simulate()'s
    plan resolved it (`_resolve_mode_auto`, the one place); ``mode_selection``
    then arrives as 'lcp' or None (a caller that passes 'auto' itself gets
    the same rule applied here).

    ``undriven`` ('open' / 'closed', from ``simulate(undriven=...)``): the
    mask of the controlled switches when ``switch_fn`` is None, without the
    all-closed warning (the plan holds the one diagnostic).

    ``ticks`` (``[(fn, period, offset), ...]``): control ticks scheduled
    by the event-driven integrator's event queue, ``fn(t, x_full)`` at
    every ``offset + k*period`` before ``t_end`` (add-unified-event-queue
    group 3). They need the native adapter and the event-driven
    integrator; anything else refuses them by name.

    ``builder_initial_state`` (not None) says the builder declared
    ``c0=`` / ``i0=`` / ``set_initial`` values; they are mapped per
    device onto the reduced state (add-exact-propagator-strategy D5)
    and the largest capacitor-voltage adjustment is
    ``result.initial_condition_adjustment``.

    Production path: the native C++ adapter (Bridge.11) only. An error
    of its run propagates unchanged; nothing is re-run through the
    Python adapter (Bridge.10), which re-ran refused input silently.

    The implementation path forward (~3-5 days of focused work):

    1. **Extend the pybind11 binding for ``PwlStateSpaceCache``** to
       expose ``state_space_for_mask(mask) -> tuple[ndarray, ndarray]``
       (dense `n_state × n_state` A + `n_state` b vector) and
       ``n_state`` read-only.
    2. **Implement ``CircuitBuilderAdapter``** in
       ``pulsim/dsed/_builder_bridge.py`` that wraps a
       ``CircuitBuilder`` + ``PwlStateSpaceCache`` to satisfy the
       ``HasLTIPerMode`` C++ contract.
    3. **Wire ``PEDSimulator`` / ``PEDSimulatorAuto``** to consume
       the adapter, switched on ``opts.integrator``.
    4. **Convert ``PEDResult`` → ``SimulationResult``** so callers
       get back the same return type as ``engine='pwl'``.

    Once those land, this function will route to the right scheduler
    (RK45-only, BDF2-only, or auto-dispatch) based on
    ``opts.integrator``, and the NotImplementedError disappears.
    """
    import numpy as np
    if mode_selection == "auto":   # not through simulate(): the plan's rule, here
        mode_selection, mode_auto = _pkg._resolve_mode_auto(builder, "dsed", None)

    # ------------------------------------------------------------------
    # v2.0 Phase 3 — structural refusal, BEFORE any work happens.
    #
    # The LTI extraction has no representation for either device
    # class below, and neither failure is loud:
    #
    #   * A PWL switched diode's bit is frozen at whatever switch_fn
    #     returns — measured: a reverse-biased series diode CONDUCTS
    #     BACKWARDS (vout = -10.909 V where the pwl engine correctly
    #     blocks at -1e-06 V). A rectifier run under dsed simulates a
    #     circuit with no rectification and reports it as fact.
    #   * A Nonlinear device (smooth diode / MOSFET / IGBT /
    #     saturable inductor) is skipped by the assembler entirely —
    #     measured: a 5 V source through 1 kΩ into a nonlinear diode
    #     just charges the cap toward 5 V as if the diode were absent.
    #
    # The C++ extractor does not reject nonlinear devices — extraction SUCCEEDS on
    # the wrong circuit, which is why this check must be structural
    # rather than an exception handler. Same stance as
    # run_transient_bdf1's PWL-diode refusal (v2.0 Phase 2).
    # ------------------------------------------------------------------
    # add-exact-propagator-strategy 10 (D8): integrator='fixed' is the
    # event-driven integrator on the grid k*dt, a full cell x <- Phi x + Gamma
    fixed_step = integrator == "fixed"
    if fixed_step:
        if dt is None:
            raise _options_error(
                "integrator",
                "simulate(engine='exact', integrator='fixed'): the fixed-step form "
                "steps the grid k*dt; pass dt.")
        integrator = "rk45"
    _kern = _kern_mod
    _n_sw, _n_diodes, _controlled = _kern._switch_census(
        builder.graph, builder.pool)
    if _n_diodes > 0:
        # v2.0 Phase 3 — PWL diodes are commutated by auto-derived
        # event predicates, which live on the RK45 scheduler
        # (PEDSimulator). The BDF2 and auto schedulers have no
        # predicate scan, so a diode circuit routed there would
        # freeze the diode bits — the silent wrong answer this
        # dispatch used to refuse outright. Route accordingly:
        # 'auto' quietly becomes 'rk45'; an EXPLICIT 'bdf2' request
        # is refused rather than silently downgraded.
        if integrator == "bdf2":
            raise unsupported(
                "dsed", "integrator", kind="Diode", message=
                f"simulate(engine='dsed', integrator='bdf2'): this "
                f"circuit has {_n_diodes} PWL diode(s), and diode "
                f"commutation is only implemented on the RK45 "
                f"scheduler — under bdf2 the diode bits would be "
                f"frozen at whatever switch_fn returns and a "
                f"rectifier would run with no rectification. Drop "
                f"integrator='bdf2' (the default routes correctly) "
                f"or use engine='pwl'.")
        integrator = "rk45"
    # add-in-kernel-event-losses 3.2: a loss port runs on the event-driven
    # integrator only (its step hooks feed solver::LossTracker); 'auto'
    # becomes 'rk45' as for diodes, an explicit 'bdf2' is refused by name.
    _loss_names = list(getattr(builder, "_device_loss_names", lambda: [])())
    if _loss_names:
        if integrator == "bdf2":
            raise unsupported(
                "dsed", "device_losses", device=_loss_names[0], message=
                f"simulate(engine='dsed', integrator='bdf2'): the loss port of "
                f"{_loss_names[0]!r} (set_device_losses) is read on the "
                "event-driven integrator only. Drop integrator='bdf2'.")
        # a fresh t_start run runs on the engine's clock from 0 (simulate()
        # shifts the drive onto it): its loss events are relabelled by t_start
        integrator = "rk45"
    # update-number-changing-release: the output-grid rule cuts the
    # event-driven integrator's exact steps; 'auto' becomes 'rk45' as for
    # diodes (the exact segments are the same propagator), 'bdf2' refuses.
    if output_rtol and integrator == "bdf2" and not output_rtol_explicit:
        output_rtol = None   # the release default: the old samples where it cannot act
    if output_rtol:
        if integrator == "bdf2":
            raise unsupported(
                "dsed", "output_rtol", message=
                "simulate(engine='dsed', integrator='bdf2', output_rtol=...): the "
                "output-grid rule cuts the event-driven integrator's exact steps. "
                "Drop integrator='bdf2', or drop output_rtol.")
        integrator = "rk45"
    if cont_chain is not None:
        if not cont_chain.continuous_all_pwa:
            blk_name, blk_kind = cont_chain.continuous_non_pwa_info
            raise unsupported(
                "dsed", "continuous_control", device=blk_name, kind=blk_kind,
                message=
                f"simulate(engine='dsed'): continuous block '{blk_name}' "
                f"({blk_kind}) is not piecewise-affine; use engine='auto' or "
                "engine='trbdf2'.")
        if integrator == "bdf2":
            raise unsupported(
                "dsed", "integrator", message=
                "simulate(engine='dsed', integrator='bdf2'): continuous "
                "control graphs run on the event-driven RK45 integrator. "
                "Drop integrator='bdf2'.")
        integrator = "rk45"
    if dt_out is not None:
        _check_dt_out(dt_out, output_rtol, store_every, fixed_step, resume_from)
    if resume_from is not None:
        if initial_state is not None:
            raise unsupported(
                "dsed", "resume_from", message=
                "simulate(engine='dsed', resume_from=..., initial_state=...): the "
                "snapshot is the state; pass one of them.")
        _check_resume_snapshot(resume_from, integrator, t_start)
        if _auto_snapshot(resume_from):
            # task 20.2: written by PEDSimulatorAuto, continued by it only
            if integrator not in (None, "auto") or ticks:
                raise unsupported(
                    "dsed", "resume_from", message=
                    "simulate(engine='dsed', resume_from=...): the snapshot was "
                    "written by integrator='auto' (the per-mode RK45/BDF2 "
                    "integrator), and this run would take the event-driven one "
                    f"(integrator={integrator!r}"
                    f"{' from output_rtol' if output_rtol else ''}"
                    f"{', control ticks' if ticks else ''}"
                    "), which cannot continue its step history. Resume with the "
                    "first segment's options.")
            integrator = "auto"
        elif integrator == "auto" and not ticks:
            # diodes and loss ports made it 'rk45' above, ticks do below:
            # anything else is 'auto' choosing PEDSimulatorAuto, which
            # cannot continue an event-driven snapshot
            raise unsupported(
                "dsed", "resume_from", message=
                "simulate(engine='dsed', integrator='auto', resume_from=...): on "
                "this circuit 'auto' chooses the per-mode RK45/BDF2 integrator, "
                "which cannot continue the event-driven integrator's snapshot. "
                "Pass integrator='rk45' or leave integrator unset (a resume then "
                "runs on the integrator that wrote the snapshot).")
        else:   # unset: the integrator that wrote the snapshot (the event-driven one)
            integrator = "rk45"
    # Device kinds: the kernel's capability table, before any adapter
    # is built (the Python adapter below would extract the LTI system
    # with every Newton device silently ABSENT). The native adapter
    # repeats the check for C++ callers.
    try:
        _kern._require_supported(builder.graph, builder.pool, "dsed",
                                 loss_port=bool(_loss_names))
    except UnsupportedError as e:
        # D11 rule 1 names its refusal 'device' (the kernel leaves feature empty)
        if not e.feature:
            e.feature = "device"
        raise
    ticks = list(ticks or [])
    if ticks:
        if integrator not in (None, "auto", "rk45"):
            raise unsupported(
                "dsed", "step_observer", message=
                f"simulate(engine='dsed', integrator={integrator!r}): control "
                "ticks run on the event-driven integrator only. Drop integrator.")
        monitors_only = all(getattr(f, "_pulsim_monitor", False) for f, _p, _o in ticks)
        if monitors_only and _n_diodes == 0 and integrator != "rk45":
            # routing to rk45 would change the run the Monitor promises not to touch
            raise unsupported(
                "dsed", "step_observer", message=
                "simulate(engine='dsed') with a Monitor: monitors run on the "
                "event-driven integrator, and this circuit would otherwise run "
                "on the 'auto' one, so the Monitor would change the run. Pass "
                "integrator='rk45' (then the run is the same with or without it).")
        integrator = "rk45"

    opts = _resolve_dsed_options(
        dt=dt,
        rtol=rtol, atol=atol, dt_init=dt_init,
        integrator=integrator,
        stiffness_threshold=stiffness_threshold,
        h_bdf2=h_bdf2, store_every=store_every,
        t_start=t_start, switch_fn=switch_fn,
        initial_state=initial_state, progress=progress,
    )
    if dt_out is not None and opts.integrator != "rk45":
        raise unsupported(
            "dsed", "dt_out", message=
            f"simulate(engine='exact', dt_out=...): this circuit runs on the "
            f"integrator={opts.integrator!r} route, and the output grid reads the "
            "event-driven integrator's exact flow (re-routing would change the run "
            "the grid samples). Pass integrator='rk45', or drop dt_out.")

    # ---- Stage 1: build the cache + adapter ---------------------------
    try:
        _PwlCache = _pkg.PwlStateSpaceCache
        SwitchStateMask = _pkg.SwitchStateMask  # (an install check)
        from .dsed._builder_bridge import CircuitBuilderAdapter
    except (ImportError, AttributeError) as e:
        raise RuntimeError(
            f"pulsim.simulate(engine='dsed'): required Pulsim bindings "
            f"not available ({e}). Either the install is broken or "
            f"the Pulsim Python package was built without the dsed "
            f"sub-package. See docs/getting-started.md (Install) for a "
            f"wheel, docs/build-system.md (Editable Python install) for a "
            f"source build."
        ) from e

    cache = _PwlCache(builder.graph, builder.pool)
    cache.enable_gauge_islands()   # D10: a gauge mode is pinned, not refused (DECISIONS F14)
    # Lazy build (review finding PY-3): the DSED adapter derives its
    # per-mask LTI entries via compute_lti_state_space and never reads
    # the pre-built trap segments, so the eager 2^N enumeration was
    # pure waste — and made many-switch circuits hang before t=0.
    cache.build_lazy(opts.dt_max)

    # Default switch_fn — all switches closed (matches the engine='pwl'
    # default behaviour, INCLUDING its driverless-controlled-switch
    # warning — review finding PY-3).
    sf = opts.switch_fn
    if sf is None:
        _undriven = _pkg._undriven
        sf = (_undriven("dsed", builder, stacklevel=5) if undriven is None
              else _undriven("dsed", builder, 5, undriven))

    # A switch_fn that cannot name its next edge is sampled in windows
    # of at most dt_max/10 (the "poll") by TR-BDF2's SampledGate
    # (add-unified-event-queue 3.3, dsed_bindings.cpp::GateSampler): 4
    # samples per window plus a walking one, half the gate's recent
    # narrowest pulse apart once it is known, and each change found is
    # bisected to the edge. Before the bisection every edge moved onto
    # the poll grid (a synchronous buck's 100 ns dead time vanished, D =
    # 0.25 ran as 0.30: 14.28 V against 11.49 V); before 3.3 only the
    # window end was read, so a pulse inside one window was missed. A
    # pulse no sample hits is still missed, so say so. The built-in
    # helpers return a SwitchSchedule, whose edges the scheduler lands on
    # directly. The default all-closed mask (no switch_fn given) is
    # constant: nothing to warn about.
    if opts.switch_fn is not None and not _has_edge_oracle(sf):
        poll = opts.dt_max / 10
        _emit("unlocated_edges",
            "simulate(engine='dsed'): this switch_fn has no "
            "next_edge_after(t), so the scheduler samples it (windows of "
            f"at most {poll:.3g} s = dt_max/10, 4 samples each until its "
            "pulse widths are learned) and bisects each change it finds "
            "to the edge. A pulse no sample hits is missed (one narrower "
            f"than {poll / 4:.3g} s can be); a seen pulse narrower than "
            "the spacing is counted in res.stats.n_gate_undersampled. The "
            "built-in helpers (make_pwm_switch_fn, "
            "make_dead_time_pwm_pair_fn, make_spwm_pair_fn, "
            "make_phase_shift_full_bridge_fn, make_three_phase_spwm_fn) "
            "return a SwitchSchedule whose edges the scheduler lands "
            "on exactly; otherwise pass a smaller dt or give the "
            "callable a next_edge_after(t) method.",
            UserWarning,
            stacklevel=4,  # (run_dsed_from_builder <- _run_dsed <- simulate)
        )

    adapter = CircuitBuilderAdapter(
        builder=builder, cache=cache, switch_fn=sf,
        b_extra_fn=b_extra_fn)

    # Eagerly resolve the initial mask so any extractor failure
    # (floating cap, nonlinear device, etc.) surfaces NOW rather than
    # mid-simulation.
    # shortcut: called from Python, so a graph get() inside is a monitoring read here (the
    # engine's own calls are gate reads); route it through the kernel if a t = 0 value matters
    initial_mask = sf(0.0)   # the engine's clock (simulate() shifts the gate)
    if resume_from is not None:
        initial_mask = SwitchStateMask(builder.graph.num_switches)
        for _i, _b in enumerate(resume_from.stamped_mask):
            initial_mask.set(_i, bool(_b))
    adapter.set_mask(initial_mask)
    try:
        for _k in range(builder.graph.num_switches + 1):
            try:
                _ = adapter.A_matrix()
                break
            except ValueError as e:
                # the start mask's diode bits are not a decision: an ideal diode ON
                # in a loop of sources there starts OFF; the scheduler decides it
                # (or refuses the loop by name) at t_start
                feature = getattr(e, "feature", None)
                if _k == builder.graph.num_switches:
                    raise
                if feature == "ideal_voltage_loop" and getattr(e, "kind", None) == "Diode":
                    initial_mask.set(builder.switch_index_of(e.device), False)
                elif feature == "source_capacitor_loop" and _k == 0:
                    # it names the source, not the diode: every diode starts OFF
                    from ._pulsim import StoredKind  # type: ignore[import-not-found]
                    g = builder.graph
                    for b in range(g.num_branches):
                        if builder.pool.kind_of(b) == StoredKind.Diode:
                            initial_mask.set(builder.switch_index_of(g.branch_name(b)), False)
                else:
                    raise
                adapter.set_mask(initial_mask)
    except NotImplementedError as e:
        # a reduction numerically singular on a node group: the floating-island
        # refusal of the native run (DECISIONS #27), named here at the start
        m = re.search(r"numerically singular at node (\S+):", str(e))
        if m:
            raise unsupported(
                "dsed", "floating_island", device=m.group(1), kind="Node",
                message=f"dsed: the mode's reduction is numerically singular on the "
                f"floating island at node {m.group(1)}: its tie to ground is too weak "
                f"for the cancellation on the island's pivot to stay under rounding "
                f"(add-complementarity-mode-selection DECISIONS #27). Tie the island to "
                f"ground with a smaller resistance, or use engine='pwl' or 'trbdf2'. "
                f"Reduction: {str(e).splitlines()[0]}") from e
        raise unsupported(
            "dsed", "extraction", cls=_UnsupportedNotImplemented,
            message=_BRIDGE_FALLBACK_MESSAGE.format(
            rtol=opts.rtol,
            atol=opts.atol,
            dt_max=opts.dt_max,
            integrator=opts.integrator,
            stiffness_threshold=opts.stiffness_threshold,
            underlying=str(e).split('\n')[0],
        )) from e

    # ---- Stage 3: initial state -------------------------------------
    n_circ_state = adapter.n_state
    n_cont = int(cont_chain.continuous_n_states) if cont_chain is not None else 0
    n_state = n_circ_state + n_cont
    full_x0 = None
    ambiguous = False
    if opts.initial_state is not None:
        x0 = np.asarray(opts.initial_state, dtype=float)
        n_mna = builder.pool.state_size(builder.graph)
        if x0.shape == (n_mna,):
            # a full-MNA vector (a DC operating point): projected onto the
            # reduced state by the native adapter below, checked consistent.
            # When the two sizes coincide the reading is ambiguous: it is
            # accepted only where both readings give the same state.
            full_x0, x0 = x0, np.zeros(n_state, dtype=float)
            ambiguous = n_mna == n_state
        elif cont_chain is not None and n_cont > 0 and x0.shape == (n_circ_state,):
            x0 = np.concatenate([
                x0, np.asarray(cont_chain.continuous_initial_state(), dtype=float)])
        elif x0.shape != (n_state,):
            raise _options_error(
                "initial_state",
                f"simulate(engine='dsed'): initial_state has shape "
                f"{x0.shape}, expected ({n_state},)."
            )
    else:
        if cont_chain is not None and n_cont > 0:
            x0 = np.concatenate([
                np.zeros(n_circ_state, dtype=float),
                np.asarray(cont_chain.continuous_initial_state(), dtype=float)])
        else:
            x0 = np.zeros(n_state, dtype=float)

    t_window = float(t_end) - float(opts.t_start)
    if resume_from is not None:   # the run's own clock: t_end is absolute
        t_window = float(t_end) - float(resume_from.t)
    if t_window <= 0:
        raise _options_error(
            "t_end",
            f"simulate(engine='dsed'): t_end ({t_end}) must be > "
            f"t_start ({opts.t_start})."
        )

    # ---- Stage 4: Bridge.11 (full-native adapter + scheduler).
    _native = _kern_mod   # (imported with this module: no ImportError here)

    NativeAdapterCls = (getattr(_native, "_NativeCircuitBuilderAdapter", None)
                        if _native is not None else None)
    run_ped_b11 = (getattr(_native, "run_ped_native_builder", None)
                   if _native is not None else None)
    run_bdf2_b11 = (getattr(_native, "run_bdf2_native_builder", None)
                    if _native is not None else None)
    run_auto_b11 = (getattr(_native, "run_auto_native_builder", None)
                    if _native is not None else None)
    bridge11_ok = (NativeAdapterCls is not None
                   and run_ped_b11 is not None
                   and run_bdf2_b11 is not None
                   and run_auto_b11 is not None)

    if not bridge11_ok:
        raise unsupported(
            "dsed", "extraction", cls=_UnsupportedNotImplemented, message=
            "pulsim.simulate(engine='dsed'): this build of the extension has no "
            "native builder adapter (Bridge.11: _NativeCircuitBuilderAdapter and "
            "run_*_native_builder); rebuild it, or use engine='pwl' / 'trbdf2'.")
    # An error of the native run (a refused mask, a switch_fn that raised, a
    # kernel failure) propagates as it is, same type and message: the
    # Python-adapter re-run that caught RuntimeError / ValueError here re-ran
    # refused input silently and returned reduced states only (exact-queue-3).
    native_adapter = NativeAdapterCls(
        builder, cache,
        b_extra_fn if b_extra_fn is not None else None,
        loss_port=bool(_loss_names))
    if cont_chain is not None:
        native_adapter.set_continuous_chain(cont_chain)
    # 13.2: engine='exact' refuses a segment with no exact step
    native_adapter.set_refuse_implicit(not allow_implicit_segments)
    ic_adjustment = None
    if full_x0 is not None:
        native_adapter.set_mask(initial_mask)
        x0, adj = native_adapter.reduced_state_from_full(full_x0)
        x0 = np.asarray(x0, dtype=float)
        nn = builder.graph.num_nodes
        scale = max(1.0, float(np.abs(full_x0[:nn]).max(initial=0.0)))
        if ambiguous and not np.allclose(x0[:n_circ_state], full_x0[:n_circ_state], rtol=0.0, atol=1e-12 * scale):
            raise _InconsistentInitialState(
                f"simulate(engine='dsed'): initial_state has {n_state} entries, "
                "both the reduced state size and the full-MNA size of this "
                "circuit, and the two readings differ; pass the reduced states "
                "through the builder's c0= / i0= / set_initial instead.")
        if adj > 1e-9 * scale:
            raise _InconsistentInitialState(
                f"simulate(engine='dsed'): initial_state is a full-MNA vector "
                f"whose capacitor voltages are not consistent with one reduced "
                f"state of the starting mode (largest adjustment {adj:.3g} V); "
                f"pass a consistent vector or the {n_state} reduced states.")
    if builder_initial_state is not None:
        native_adapter.set_mask(initial_mask)
        x0, ic_adjustment = native_adapter.reduced_initial_state(
            builder)
    resume_kw = {}
    if resume_from is not None:
        if cont_chain is not None:
            native_adapter.restore_continuous_snapshot(resume_from)
        x0 = _resume_state(resume_from, native_adapter, initial_mask,
                           builder, n_state)
        resume_kw = {"resume": resume_from,
                     "tick_origins": list(tick_origins or []),
                     "tick_next_k": list(tick_next_k or [])}
    shadow_kw = {}
    if mode_selection in ("shadow", "lcp") and (
            opts.integrator != "rk45" or _n_diodes == 0):
        raise unsupported(
            "dsed", "mode_selection", message=
            f"simulate(engine='dsed', mode_selection="
            f"{mode_selection!r}): the complementarity selection "
            f"is wired into the event-driven integrator "
            f"only; integrator={opts.integrator!r} has no hook. "
            "Drop mode_selection, or run a circuit with diodes.")
    if opts.integrator == "rk45" and _n_diodes > 0:
        h_e = _shadow_h_e(builder, sf, t_window)
        if mode_selection == "lcp":
            shadow_kw["mode_lcp_h_e"] = h_e
            if mode_auto is not None and mode_auto.get("chosen") == "lcp":
                # 'auto' (owner, 2026-12-01): a gauge-island decision is the settle's
                shadow_kw["mode_lcp_gauge_settle"] = True
        else:    # default and shadow: the settle, guarded (or judged, refusing)
            shadow_kw["mode_guard_h_e"] = h_e
            shadow_kw["mode_guard_refuse"] = not MODE_GUARD
        if mode_selection == "shadow":
            shadow_kw["mode_shadow_h_e"] = h_e
    if opts.integrator == "rk45":
        # add-probes-and-recorders R5: the recorders in the loop
        _rec = _pkg._recorders
        feed_slot = _rec.ExactFeedSlot(builder)
        _rec.attach_loop_feed(feed_slot, "dsed")
        native_res = run_ped_b11(
            native_adapter, sf, x0,
            float(t_end) if resume_from is not None else t_window,
            **resume_kw,
            rtol=opts.rtol, atol=opts.atol,
            dt_init=opts.dt_init, dt_max=opts.dt_max,
            store_every=opts.store_every, event_log=False,
            trust_no_edge=_trust_no_edge(dt, _rec, feed_slot, _n_diodes),
            settle_round_cap=SETTLE_ROUND_CAP, diode_law_rel=DIODE_LAW_REL,
            chatter_floor=_chatter_floor(t_window),
            loop_feed=feed_slot.feed,
            t_offset=float(opts.t_start or 0.0) if resume_from is None else 0.0,
            **({"fixed_step": True} if fixed_step else {}),
            **({"dt_out": float(dt_out)} if dt_out is not None else {}),
            **shadow_kw,
            **({"output_rtol": float(output_rtol), "output_budget": int(OUTPUT_BUDGET)}
               if output_rtol else {}),
            **({"tick_fns": [f for f, _p, _o in ticks],
                "tick_periods": [float(p) for _f, p, _o in ticks],
                "tick_offsets": [float(o) for _f, _p, o in ticks],
                "tick_monitors": [bool(getattr(f, "_pulsim_monitor", False))
                                  for f, _p, _o in ticks]}
               if ticks else {}))
        if "loop_feed_refused" in native_res:
            _rec.exact_feed_refused(native_res["loop_feed_refused"])
        if "recorder_closed_form" in native_res:
            _rec.exact_closed_form(native_res["recorder_closed_form"])
    elif opts.integrator == "bdf2":
        native_res = run_bdf2_b11(
            native_adapter, sf, x0, t_window,
            h_fixed=opts.h_bdf2,
            store_every=opts.store_every, event_log=False)
    else:  # 'auto': the same in-loop feed (its hooks only observe)
        from . import _recorders as _rec
        feed_slot = _rec.ExactFeedSlot(builder)
        _rec.attach_loop_feed(feed_slot, "dsed")
        native_res = run_auto_b11(
            native_adapter, sf, x0,
            float(t_end) if resume_from is not None else t_window,
            rtol=opts.rtol, atol=opts.atol,
            dt_init=opts.dt_init, dt_max=opts.dt_max,
            h_bdf2=opts.h_bdf2,
            stiffness_threshold=opts.stiffness_threshold,
            store_every=opts.store_every, event_log=False,
            loop_feed=feed_slot.feed, trust_no_edge=_trust_no_edge(dt, _rec, feed_slot, _n_diodes),
            **({"resume": resume_from} if resume_from is not None else {}))
        if "recorder_closed_form" in native_res:
            _rec.exact_closed_form(native_res["recorder_closed_form"])
    res = _result_from_native(
        native_res, 0.0 if resume_from is not None else opts.t_start,
        grid_rows=opts.integrator != "bdf2",
        # name what the user passed: the default rule runs without either option
        called_as=("simulate(engine='dsed', output_rtol=...)" if output_rtol_explicit
                   else "simulate(engine='dsed' without dt / dt_out)"))
    if output_rtol and getattr(res, "_interval_sq_fn", None) is not None:
        res._sq_nogrid = True   # wave 60: averages of i() / v() keep their pass (record_result)
    if "final_snapshot" in native_res and (
            resume_from is not None or not opts.t_start):
        # a fresh run with t_start runs on the engine's own clock from
        # 0, not simulate()'s: its snapshot would carry the wrong time
        res._set_final_snapshot(native_res["final_snapshot"])
    elif resume_from is None:
        _mark_no_snapshot(res, opts.integrator, opts.t_start)
    if "device_losses" in native_res:
        res._set_device_losses(native_res["device_losses"],
                               native_res["heat_injected"],
                               native_res["heat_pending"])
    res.initial_condition_adjustment = ic_adjustment
    res.control_tick_counts = [int(n) for n in native_res.get(
        "control_tick_counts", ())]
    if mode_auto is not None:
        res.diagnostics["mode_selection_auto"] = mode_auto
    return res


__all__ = [
    "IntegratorChoice",
    "DSEDOptions",
    "_validate_engine_kwargs",
    "_resolve_dsed_options",
    "run_dsed_from_builder",
]


# A stored sample whose diode mode breaks its own law: the kernel's end-of-run
# check (PEDSimulator::check_diode_law_, every caller gets it), typed with
# `.device` and `.t_failed`. Containment for the zero-band settle of slice 1
# (a boost with V_th = 0 kept its diode ON through -1.07 A; a half-wave RL
# rectifier conducted -0.85 A for half a period, silently).
from ._pulsim import DiodeModeInconsistentError  # noqa: E402, F401  # type: ignore[import-not-found]

