"""One composition of controllers for every engine (fix-control-tick-semantics).

`simulate()` used to compose closed loops, observers and gate functions
twice, once per engine, and the copies diverged (a `|` on two masks that
has no operator on the variable-step path; `controller_period` read on
one engine only). `compose_control` runs once, above the engine
dispatch, and both engines consume its plan.

Tick rule: source j with period T_j fires at t_start + k*T_j for every
integer k >= 0 with that instant < t_end, i.e. ceil(span / T_j) times,
sources in registration order (closed loops in list order, then the
user observer) when several are due at one instant; on pwl the
closed loops that are graphs (kernel helpers) run before the Python
tick sources.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, List, Optional, Tuple

# Module level, not in compose_control: simulate() pays every import on
# every call (task 7.2 of add-kernel-simulation-object).
from ._pulsim import make_combined_switch_fn as _native_combined  # type: ignore[import-not-found]
from ._control_state import start_run
from .c_block import _c_graph_observer, static_state_hold
from ._plan import emit as _emit
from .errors import options_error

TickFn = Callable[[float, object], None]

# make_combined_switch_fn's known bits: a native schedule takes no attribute
_COMBINED: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _owned_bits(fn) -> tuple:
    """``((bit, owner), ...)`` for a gate whose switches are known: a
    closed-loop helper's ``_drives`` mark (owner: the helper's gate), seen
    through ``functools.partial`` and ``make_combined_switch_fn``; () for a
    function pulsim cannot see into (a hand-written wrapper is opaque)."""
    while isinstance(fn, partial):
        fn = fn.func
    d = getattr(fn, "_drives", None)
    if d is not None:
        return tuple((b, fn) for b in d)
    try:
        return _COMBINED.get(fn, ((),))[0]
    except TypeError:                  # not hashable / weak-referenceable
        return ()


def drives_of(fn) -> tuple:
    """The switch bits a gate is known to drive (see `_owned_bits`)."""
    return tuple(b for b, _owner in _owned_bits(fn))


def driver_name(fn) -> str:
    """What made a gate with known bits, for a refusal."""
    while isinstance(fn, partial):
        fn = fn.func
    src = getattr(fn, "_closed_loop", None)
    if isinstance(src, str):
        return src
    try:
        return _COMBINED.get(fn, ((), "a control graph"))[1]
    except TypeError:
        return "a control graph"


def make_combined_switch_fn(num_switches, fns):
    fns = list(fns)
    # two controllers on one switch would be OR-ed: refused here, before
    # any run (plain schedules have no known switches and still combine)
    _refuse_shared(None, [(f"fns[{k}]", f) for k, f in enumerate(fns)],
                   "make_combined_switch_fn()", "fns")
    out = _native_combined(num_switches, fns)
    pairs = tuple(p for f in fns for p in _owned_bits(f))
    if pairs:
        names = sorted({driver_name(f) for f in fns if _owned_bits(f)})
        _COMBINED[out] = (pairs, "make_combined_switch_fn of "
                          + " / ".join(names))
    return out


make_combined_switch_fn.__doc__ = _native_combined.__doc__


def _switch_name(builder, bit):
    """The device at switch bit ``bit`` (only on a refusal: a scan)."""
    for c in builder.components():
        try:
            if int(builder.switch_index_of(c["name"])) == bit:
                return c["name"]
        except (IndexError, KeyError, TypeError, ValueError):
            continue
    return bit


def _refuse_shared(builder, drivers, who, option) -> None:
    """Two known drivers (``[(label, gate)]``) on one switch: the engines
    OR their masks, so one controller would be lost without a word. The
    same controller reached twice (a loop in closed_loops= and, in a
    partial or a combination, in switch_fn=) is one driver."""
    seen: dict = {}
    for label, g in drivers:
        for bit, owner in _owned_bits(g):
            if bit in seen and seen[bit][1] is not owner:
                sw = (f"bit {bit}" if builder is None else
                      f"{_switch_name(builder, bit)!r} (bit {bit})")
                raise options_error(option, (
                    f"{who}: switch {sw} is driven by "
                    f"{seen[bit][0]} and by {label} ({driver_name(g)}); the "
                    "engines would OR the two gates and one controller "
                    "would be lost. Give each switch one driver."))
            seen[bit] = (f"{label} ({driver_name(g)})", owner)


def refuse_shared_bits(builder, drivers) -> None:
    _refuse_shared(builder, drivers, "simulate()", "closed_loops")


@dataclass
class ControlPlan:
    """What the engines need: the merged gate function, the tick sources
    (callback, period) and the observers that run every step."""

    switch_fn: Optional[Callable] = None
    ticks: List[Tuple[TickFn, float]] = field(default_factory=list)
    # Per entry of `ticks` on a variable-step engine: the tick offset
    # (empty = all 0).
    tick_offsets: List[float] = field(default_factory=list)
    every_step: List[TickFn] = field(default_factory=list)
    # Every observer, for the post-run walk that looks for motor bundles.
    inner_observers: List[TickFn] = field(default_factory=list)
    # A control graph with rates (add-compiled-control-graph): its tick
    # callbacks for the variable-step engine, and its driven sources.
    rate_ticks: List[Tuple[TickFn, float]] = field(default_factory=list)
    rate_observer: Optional[TickFn] = None
    rate_offsets: List[float] = field(default_factory=list)
    rate_delays: List[int] = field(default_factory=list)
    b_extra_fn: Optional[Callable] = None
    # Closed loops that are control graphs (label time): their observers
    # (which tick themselves) in loop order, and per entry of `ticks`
    # the graph observer it belongs to (None: a Python tick source).
    loop_graphs: List[TickFn] = field(default_factory=list)
    tick_graph: List[Optional[TickFn]] = field(default_factory=list)
    # The builder's C-block graph (add_c_block), last in every order.
    c_graph: Optional[TickFn] = None
    # The fixed engine's Python tick sources (callback, period), which
    # the kernel's event queue schedules (run_transient tick_fns=).
    _kernel_ticks: List[Tuple[TickFn, float]] = field(default_factory=list)
    # With kernel ticks: what runs before them at each step (the loop
    # graphs, then simulate() adds its MMC / on_cache drivers in front).
    tick_before: Optional[TickFn] = None
    # The run's control graphs, put in their starting state (G26).
    graphs: List[TickFn] = field(default_factory=list)
    # The static-state C libraries this run holds (G27; released with
    # the plan).
    static_hold: Any = None
    # The fixed engine (design D11 of add-unified-event-queue): every graph's
    # rate groups are kernel queue sources (chain, group) after the Python
    # ones, each on the graph's own grid (one lone user chain under 'label'
    # excepted: the chain entry point, which ticks itself).
    control_tick: str = "label"
    _queue_groups: List[Tuple[Any, int]] = field(default_factory=list)
    continuous_chain: Any = None
    continuous_observer: Any = None

    def merge_b_extra(self, user_fn):
        """The b_extra the engines see: the caller's ``b_extra_fn``, then
        the graph's driven sources, then the C blocks' outputs (summed in
        that order, as before)."""
        named = [(n, f) for n, f in (
                     ("b_extra_fn", user_fn),
                     ("the control graph's driven sources", self.b_extra_fn),
                     ("the C blocks' outputs", getattr(self.c_graph, "_b_extra_fn", None)))
                 if f is not None]
        parts = [f for _n, f in named]
        if len(parts) <= 1:
            return parts[0] if parts else None
        import numpy as np
        from .errors import options_error

        def total(t):
            # each part checked: a scalar, None or short vector would broadcast
            # over the sum (and an empty one crashed 3.1.0)
            acc = None
            for name, f in named:
                r = f(t)
                try:
                    v = np.asarray(r, dtype=float)
                except (TypeError, ValueError):
                    v = None
                if v is None or v.ndim != 1:
                    raise options_error("b_extra_fn", (
                        f"{name} returned {type(r).__name__} at t = {t:.9g} s; every "
                        "b_extra part must be a 1-D sequence of numbers, one per state "
                        "variable"))
                if acc is not None and v.shape != acc.shape:
                    raise options_error("b_extra_fn", (
                        f"{named[0][0]} returned {acc.size} values and {name} "
                        f"{v.size} at t = {t:.9g} s; every b_extra part needs one per "
                        "state variable"))
                acc = v if acc is None else acc + v
            return acc
        from . import _carry_jumps
        return _carry_jumps(total, parts)

    def for_fixed_step(self, t_start: float, t_end: float, dt: float):
        """The fixed engine's observer: the closed-loop graphs (label
        time), the Python tick sources, the every-step observers, then the
        C-block graph — in that order. The Python tick sources are
        scheduled by the kernel's event queue (add-unified-event-queue
        group 5): with any, the graphs go to `fixed_tick_kwargs()`'s
        `tick_before` (run before the ticks) and the observer returned
        here holds the rest (run after them). All graphs: one C++ observer
        (no Python call per step)."""
        _check_fixed_periods(
            [p for (_f, p), g in zip(self.ticks, self.tick_graph)
             if g is not None], float(dt))
        graphs = list(self.loop_graphs)
        if self.c_graph is not None:
            graphs.append(self.c_graph)
        for obs in graphs + list(self.every_step):
            cxx = getattr(obs, "_cxx_chain", None)
            if cxx is not None and _helper(obs):
                cxx.set_solver_dt(float(dt))
                cxx.set_horizon(float(t_end))
        self._kernel_ticks = [(f, p) for (f, p), g
                              in zip(self.ticks, self.tick_graph) if g is None]
        _check_fixed_periods([p for _f, p in self._kernel_ticks], float(dt))
        post = list(self.every_step) \
            + ([self.c_graph] if self.c_graph is not None else [])
        state = self.control_tick == "state"
        parts = list(self.loop_graphs) + post
        self._queue_groups = []
        if not state and not self._kernel_ticks and len(parts) == 1 \
                and getattr(parts[0], "_cxx_chain", None) is not None \
                and not parts[0]._cxx_chain.label_time:
            self.tick_before = None
            return parts[0]          # one user chain: the chain fast path
        # Every graph's rate groups are kernel queue sources (design D11):
        # the queue decides each tick, the group's source only marks it, and
        # the graph runs its marked groups in one pass where it ran before
        # (tick_before or the observer); the kernel run owns the flag.
        for obs in self.graphs:
            cxx = obs._cxx_chain
            groups = [gi for gi in range(1, len(cxx.tick_counts()))
                      if not cxx.group_is_continuous(gi)]
            _check_graph_periods(cxx, groups, float(dt))
            self._queue_groups += [(cxx, gi) for gi in groups]
        if state and self._queue_groups:
            # the graphs run after the queue's ticks, in one pass each
            self.tick_before = None
            return self._compose(parts)
        if self._kernel_ticks:
            self.tick_before = self._compose(list(self.loop_graphs))
            return self._compose(post)
        self.tick_before = None
        return self._compose(parts)

    def _compose(self, parts):
        """One observer running `parts` in order (None when empty)."""
        if not parts:
            return None
        if all(getattr(o, "_cxx_chain", None) is not None for o in parts):
            from ._pulsim import compose_chain_observers  # type: ignore[import-not-found]
            tick = compose_chain_observers(
                [(o._cxx_chain, o._chain_dt) for o in parts])
            tick._n_python_blocks = sum(  # type: ignore[attr-defined]
                getattr(o, "_n_python_blocks", 0) for o in parts)
            return tick
        if len(parts) == 1:
            return parts[0]

        def _composed_observer(t: float, x, _obs=tuple(parts)) -> None:
            for obs in _obs:
                obs(t, x)

        # T2.2: the post-run _auto_attach_motor_traces walks these.
        _composed_observer._inner_observers = self.inner_observers  # type: ignore[attr-defined]
        return _composed_observer

    def fixed_tick_kwargs(self, dt: float = 0.0, t_start: float = 0.0,
                          resume_from=None) -> dict:
        """run_transient's tick sources: empty without Python ticks or
        graph rate groups. A resume keeps the Python sources' grids (the
        snapshot's origins); a graph group ticks on the graph's own grid.
        A label-time group (closed-loop helpers, C blocks under 'label') is
        taken at the first call whose label t_n >= tau, as a Python source;
        any other group one step late: the pwl observer call labelled t_n
        carries x(t_{n-1}), so the group's tick at tau is taken at the call
        whose t_{n-1} >= tau (state time). The graph groups only mark
        themselves; they are taken before `tick_before` (tick_marks_from),
        which may hold the graphs."""
        if not self._kernel_ticks and not self._queue_groups:
            return {}
        n_py = len(self._kernel_ticks)
        kw = {"tick_periods": [float(p) for _f, p in self._kernel_ticks],
              "tick_fns": [f for f, _p in self._kernel_ticks]}
        if self.tick_before is not None:
            kw["tick_before"] = self.tick_before
        state = self.control_tick == "state"
        # the snapshot carries the Python sources, and the groups of a
        # 'state' run, in the plan's canonical order (for_variable_step's)
        slots = self._snapshot_slots(n_py) if self._queue_groups else None
        n = n_py + (len(self._queue_groups) if state else 0)
        from . import _resume_tick_next_k, _resume_tick_origins
        origins = _resume_tick_origins(resume_from, n)
        ks = _resume_tick_next_k(resume_from, len(origins))
        if not self._queue_groups:
            if origins:   # a resume keeps the run's tick grid
                kw["tick_origins"], kw["tick_next_ks"] = origins, ks
            return kw
        nan, unknown = float("nan"), 2 ** 64 - 1
        kw["tick_origins"] = [origins[slots[j]] for j in range(n_py)] \
            if origins else [nan] * n_py
        kw["tick_next_ks"] = [ks[slots[j]] for j in range(n_py)] \
            if ks else [unknown] * n_py
        # A state-time group's instant tau is queued at tau + dt, so the
        # last one the run can serve (tau = t_end - dt, at the call labelled
        # t_end) sits AT t_end: the queue's run end is closed for them
        # (release finding F-4-7: the half-open end dropped it, n steps ->
        # n - 1 fires). A label-time group keeps the half-open end.
        kw["tick_closed_ends"] = [False] * n_py + [
            not cxx.label_time for cxx, _gi in self._queue_groups]
        kw["tick_marks_from"] = n_py
        kw["tick_catch_ups"] = [False] * n_py
        kw["tick_slots"] = slots
        for cxx, gi in self._queue_groups:
            # the graph continues its grid unless time goes back (it then
            # rearms at t_start: rearm_if_restarted); a continued grid
            # catches up its overdue instants one per call under 'label', as
            # the graph did when it ticked itself (design D11 4.); a 'state'
            # group was a queue source before, which drops them
            cont = bool(cxx.n_calls) and float(t_start) >= float(cxx.last_call_t)
            t0 = float(cxx.grid_t0) if cont else float(t_start)
            lag = 0.0 if cxx.label_time else float(dt)
            tick = cxx.make_queue_tick(gi)
            tick._graph_group = (cxx, gi)
            kw["tick_periods"].append(float(cxx.group_period(gi)))
            kw["tick_fns"].append(tick)
            kw["tick_origins"].append(t0 + float(cxx.group_offset(gi)) + lag)
            kw["tick_next_ks"].append(int(cxx.group_next_k(gi)) if cont else 0)
            kw["tick_catch_ups"].append(cont and not state)
        return kw

    def _snapshot_slots(self, n_py: int) -> list:
        """Per kernel source (the Python ones, then the graph groups): its
        snapshot entry, -1 for none. 'label': the Python sources only, in
        their order. 'state': every source, in the order the variable-step
        engine registers them (the plan's ticks with each closed-loop graph
        at its place, the user graph's groups, the C graph's), so a pwl ->
        trbdf2 resume reads each entry as its own source (design D11 5.)."""
        if self.control_tick != "state":
            return list(range(n_py)) + [-1] * len(self._queue_groups)
        keys, j = [], 0
        for _ft, g in zip(self.ticks, self.tick_graph):
            if g is None:
                keys.append(("py", j))
                j += 1
            else:
                keys.append((id(g._cxx_chain), 1))
        for obs in (self.rate_observer, self.c_graph):
            cxx = getattr(obs, "_cxx_chain", None)
            if cxx is not None:
                keys += [(id(cxx), gi) for gi in range(1, len(cxx.tick_counts()))]
        mine = [("py", j) for j in range(n_py)] \
            + [(id(cxx), gi) for cxx, gi in self._queue_groups]
        have = set(mine)
        order = [k for k in dict.fromkeys(keys) if k in have]
        order += [k for k in mine if k not in set(order)]
        pos = {k: i for i, k in enumerate(order)}
        return [pos[k] for k in mine]

    def fixed_tick_counts(self, res):
        """Per tick source in registration order, counted by the kernel's
        queue (a graph: the sum over its rate groups), and the largest
        lateness, after a fixed-step run."""
        counts, jitter = [], 0.0
        kcounts = list(getattr(res, "kernel_tick_counts", ()))
        n_py = len(self._kernel_ticks)
        per_graph: dict = {}
        for i, (cxx, _gi) in enumerate(self._queue_groups):
            per_graph[id(cxx)] = per_graph.get(id(cxx), 0) + int(kcounts[n_py + i])
        j = 0
        for g in self.tick_graph:
            if g is None:
                counts.append(int(kcounts[j]))
                j += 1
            else:
                cxx = g._cxx_chain
                counts.append(per_graph.get(id(cxx), 0))
                jitter = max(jitter, float(cxx.tick_jitter_max))
        for obs in self.every_step:      # a helper graph passed as step_observer
            cxx = getattr(obs, "_cxx_chain", None)
            if cxx is not None and _helper(obs):
                counts.append(per_graph.get(id(cxx), 0))
                jitter = max(jitter, float(cxx.tick_jitter_max))
        if self._kernel_ticks:
            jitter = max(jitter, float(res.kernel_tick_jitter_max))
        return counts, jitter

    def for_variable_step(self, engine: str = "trbdf2") -> "ControlPlan":
        """The plan for an engine that lands steps on tick instants: the
        graph runs on its group ticks instead of every step, each group
        at t_start + offset + k*period (the kernel's event queue).
        Refused: a compute_delay time (the kernel lands no second event
        per tick yet)."""
        if not self.rate_ticks and self.c_graph is None:
            return self
        from ._refusal import unsupported
        if any(d == 1 for d in self.rate_delays):
            raise unsupported(
                engine, "compute_delay",
                f"simulate(engine={engine!r}): a compute_delay time needs a "
                "second event per tick, which this engine does not schedule "
                "yet; use engine='pwl', 0 or 'one_sample'.")
        c_ticks = list(getattr(self.c_graph, "_rate_ticks", []) or [])
        c_offsets = list(getattr(self.c_graph, "_rate_offsets", []) or [])
        rate_offsets = list(self.rate_offsets) or [0.0] * len(self.rate_ticks)
        offsets = ([0.0] * len(self.ticks) + rate_offsets
                   + (c_offsets or [0.0] * len(c_ticks)))
        ticks = list(self.ticks) + list(self.rate_ticks) + c_ticks
        assert len(offsets) == len(ticks), (len(offsets), len(ticks))
        return ControlPlan(
            switch_fn=self.switch_fn,
            ticks=ticks,
            tick_offsets=[float(o) for o in offsets],
            every_step=[o for o in self.every_step
                        if o is not self.rate_observer],
            inner_observers=self.inner_observers,
            b_extra_fn=self.b_extra_fn,
            graphs=self.graphs,
            static_hold=self.static_hold,
            continuous_chain=self.continuous_chain,
            continuous_observer=self.continuous_observer)

    def _variable_step_groups(self) -> list:
        """Per tick source of the variable-step engine (the plan's ticks,
        then, before for_variable_step, the user graph's and the C graph's
        rate ticks): its graph rate group (chain, group), None for a Python
        source. A graph's tick callback is shared by its groups, which
        follow in group order (as _snapshot_slots reads them)."""
        owner = {}
        for obs in (*self.graphs, self.rate_observer, self.c_graph):
            for f, _p in getattr(obs, "_rate_ticks", None) or ():
                owner[id(f)] = obs._cxx_chain
        seen: dict = {}
        out = []
        for f, _p in (*self.ticks, *self.rate_ticks,
                      *(getattr(self.c_graph, "_rate_ticks", None) or ())):
            cxx = owner.get(id(f))
            if cxx is not None:
                seen[id(cxx)] = seen.get(id(cxx), 0) + 1
            out.append(None if cxx is None else (cxx, seen[id(cxx)]))
        return out

    def restore_resume(self, sim, resume_from) -> None:
        """sim.restore(resume_from, False) for a variable-step run: the
        kernel object re-derives the tick grid from the snapshot's
        tick_origin, so it reads them as resume_tick_origins does (the
        caller's snapshot is left as it was)."""
        old = list(resume_from.tick_origin)
        origins = self.resume_tick_origins(resume_from)
        if not origins or origins == old:
            sim.restore(resume_from, False)
            return
        resume_from.tick_origin = origins
        try:
            sim.restore(resume_from, False)
        finally:
            resume_from.tick_origin = old

    def resume_tick_origins(self, resume_from, n: Optional[int] = None) -> list:
        """A variable-step resume's tick origins (_resume_tick_origins over
        the n = len(ticks) sources). A fixed-step snapshot (grid_dt > 0)
        holds each control-graph group's QUEUE origin there, t0 + offset +
        dt under 'state' (the call labelled tau + dt serves tau), where the
        variable-step engines read the grid's t0 and add the offset: read
        the group's t0 as the fixed engine does, from the graph (its own
        grid_t0), or undo the shift when the graph never ran."""
        if resume_from is None:
            return []
        from . import _resume_tick_origins
        origins = _resume_tick_origins(
            resume_from, len(self.ticks) if n is None else n)
        dt = float(getattr(resume_from, "grid_dt", 0.0)) if origins else 0.0
        if not dt > 0.0:   # a variable-step snapshot (NaN), or none
            return origins
        groups = self._variable_step_groups()
        for j, grp in enumerate(groups if len(groups) == len(origins) else ()):
            if grp is not None:
                cxx, gi = grp
                origins[j] = float(cxx.grid_t0) if cxx.n_calls else \
                    origins[j] - dt - float(cxx.group_offset(gi))
        return origins


def compose_control(builder, closed_loops, step_observer, controller_period,
                    switch_fn, resume: bool = False,
                    snapshot=None, control_tick: str = "label") -> ControlPlan:
    loops = list(closed_loops or [])
    plan = ControlPlan(switch_fn=switch_fn)
    gates = [loop.switch_fn for loop in loops if loop.switch_fn is not None]
    if gates:
        refuse_shared_bits(builder, [
            *((f"closed_loops[{i}]", lp.switch_fn) for i, lp in enumerate(loops)),
            *(() if any(switch_fn is g for g in gates)
              else (("switch_fn", switch_fn),))])
        if switch_fn is not None and not any(switch_fn is g for g in gates):
            gates.append(switch_fn)
        plan.switch_fn = (gates[0] if len(gates) == 1 else
                          _native_combined(
                              builder.graph.num_switches, gates))
    for loop in loops:
        obs = loop.step_observer
        period = float(getattr(loop, "period", 0.0) or 0.0)
        if getattr(obs, "_rate_ticks", None):
            # A control-graph loop (bind_pi_to_switch): it ticks itself
            # on pwl; trbdf2 calls its C++ tick at every period.
            plan.loop_graphs.append(obs)
            plan.ticks.append((obs._rate_ticks[0][0], period))
            plan.tick_graph.append(obs)
        elif period > 0.0:
            # `.tick` is the loop's unthrottled update; the schedule,
            # not the loop's own elapsed-time throttle, decides.
            plan.ticks.append((getattr(obs, "tick", obs), period))
            plan.tick_graph.append(None)
        elif getattr(obs, "_has_continuous", False):
            _one_continuous_chain(plan, obs)
            plan.continuous_chain = obs._cxx_chain
            plan.continuous_observer = obs
        else:
            plan.every_step.append(obs)
        if getattr(obs, "_has_continuous", False) \
                and plan.continuous_observer is not obs:
            # the branches above ticked it and never bound its continuous part
            from ._pulsim import ControlGraphBuildError  # type: ignore[import-not-found]
            raise ControlGraphBuildError(
                "simulate(): a closed loop's chain has Continuous blocks and "
                "also ticks at a period; its continuous part would not run. "
                "Pass that chain as step_observer= instead.")
        plan.inner_observers.append(obs)
    if step_observer is not None and controller_period is not None and \
            getattr(step_observer, "_rate_ticks", None):
        raise ValueError(
            "simulate(controller_period=...) with a chain that has "
            "Rate groups: the groups already set when the graph ticks. "
            "Drop controller_period.")
    if step_observer is not None:
        period = controller_period
        if period is None:
            period = getattr(step_observer, "period", None)
        if period is not None and getattr(step_observer, "_has_continuous", False):
            from .errors import options_error
            raise options_error("controller_period", (
                "simulate(controller_period=...) with a chain that has Continuous "
                "blocks: the period would tick the chain and its continuous part "
                "would not run (the chain's output stays at its initial value). "
                "Drop controller_period; give discrete blocks their own "
                "rate=p.Rate(T) instead."))
        if period is not None:
            # a Monitor stays itself: its flag tells the engines it reads only
            plan.ticks.append(
                (step_observer if _monitor(step_observer)
                 else getattr(step_observer, "tick", step_observer),
                 float(period)))
            plan.tick_graph.append(None)
        elif getattr(step_observer, "_has_continuous", False):
            _one_continuous_chain(plan, step_observer)
            plan.continuous_chain = step_observer._cxx_chain
            plan.continuous_observer = step_observer
            if getattr(step_observer, "_rate_ticks", None):
                plan.every_step.append(step_observer)
        else:
            plan.every_step.append(step_observer)
        plan.inner_observers.append(step_observer)
    elif controller_period is not None:
        raise ValueError(
            "simulate(controller_period=...) was given without a "
            "step_observer: there is nothing to call at that period. "
            "Pass step_observer=, or drop controller_period.")
    if step_observer is not None:
        plan.rate_ticks = list(getattr(step_observer, "_rate_ticks", []))
        if plan.rate_ticks:
            plan.rate_observer = step_observer
            plan.rate_offsets = list(step_observer._rate_offsets)
            plan.rate_delays = list(step_observer._rate_delays)
        plan.b_extra_fn = getattr(step_observer, "_b_extra_fn", None)
    plan.static_hold = static_state_hold(           # G27: one run at a time
        builder, plan.inner_observers)
    # plan.c_graph, and the blocks' gates into plan.switch_fn (inside the
    # call: a circuit without C blocks pays nothing for them)
    _c_graph_observer(plan, builder, not resume, loops, switch_fn)
    # every graph from its declared initial state, or the snapshot's
    plan.graphs = start_run(plan, snapshot if resume else None)
    plan.control_tick = control_tick
    # control_tick='state' (G30): the label-time graphs (closed-loop
    # helpers, C blocks) tick at the state time for this run
    for obs in plan.graphs:
        g = getattr(obs, "_graph", None)
        if g is not None and g.label_time:
            obs._cxx_chain.set_label_time(control_tick == "label")
    for _fn, period in plan.ticks:
        if not (period > 0.0 and math.isfinite(period)):
            raise ValueError(
                f"simulate(): controller period {period!r} must be a "
                "positive finite number of seconds")
    return plan


def _one_continuous_chain(plan, obs) -> None:
    """Only one chain with Continuous blocks is bound per run."""
    if plan.continuous_chain is not None \
            and plan.continuous_chain is not obs._cxx_chain:
        from ._pulsim import ControlGraphBuildError  # type: ignore[import-not-found]
        raise ControlGraphBuildError(
            "simulate(): multiple independent Continuous control "
            "chains in one run are not supported; merge them into "
            "one MixedDomainBlockChain")


def _monitor(obs) -> bool:
    """A declared read-only tick (pulsim.control.Monitor)."""
    return bool(getattr(obs, "_pulsim_monitor", False))


def monitor_flags(ticks) -> list:
    """Per tick source: True for a Monitor (engines neither land on it nor
    re-sample the gate after it)."""
    return [_monitor(f) for f, _p in ticks]


def _helper(obs) -> bool:
    """A label-time graph (helpers, C blocks), whatever mode this run's
    control_tick put its chain in."""
    return bool(getattr(getattr(obs, "_graph", None), "label_time", False))


def _check_graph_periods(cxx, groups, dt: float) -> None:
    """The graph's own check (BlockChain::check_periods), before the run: a
    queue-driven graph meets it only at its first in-run call, where the
    kernel re-wraps the ControlGraphBuildError as SimulationAborted (release
    finding F-3-5); the chain path checks in set_solver_dt, before the run."""
    for gi in groups:
        period = float(cxx.group_period(gi))
        if period < dt * (1.0 - 1e-9):
            from ._pulsim import ControlGraphBuildError  # type: ignore[import-not-found]
            raise ControlGraphBuildError(
                f"control graph: a Rate period ({period:.6g} s) is shorter than "
                f"the fixed solver step ({dt:.6g} s); a group ticks at most once "
                "per step. Use a period >= dt, or a smaller dt.")


def _check_fixed_periods(periods, dt: float, stacklevel: int = 6) -> None:
    """A period below dt is refused (two ticks in one step); a period
    that is not a multiple of dt warns (ticks late by less than dt)."""
    for period in periods:
        if period < dt * (1.0 - 1e-9):
            raise options_error(
                "dt",
                f"simulate(): controller period {period:.6g} s is "
                f"shorter than dt = {dt:.6g} s, so two ticks "
                "would fall in one step. Pass dt <= the period.")
    off = [p for p in periods
           if abs(p / dt - round(p / dt)) > 1e-9 * (p / dt)]
    if off:
        _emit("controller_period",
            f"simulate(): controller period(s) {off} are not a "
            f"multiple of dt = {dt:.6g} s; each tick is "
            "delivered at the first step at or after its instant, "
            f"late by less than dt (result.control_tick_jitter_max "
            "records the largest lateness). Pick dt = T/n to remove it.",
            stacklevel=stacklevel)
