"""Shared helpers for walking a `SimulationResult` post-hoc.

These small utilities exist because both :mod:`pulsim.losses` and
:mod:`pulsim.thermal` need to reconstruct per-device traces (node
voltages, switch-mask history) from the kernel's
:class:`SimulationResult` and the user's :class:`CircuitBuilder`.
Keeping the implementations here lets both modules share one
source of truth instead of drifting in parallel.

The helpers are intentionally minimal and dependency-light — no
pulsim internals, just NumPy on the result trace + the builder's
public Python surface.

These are package-private (single leading underscore on the module
name); third-party callers should use :func:`device_loss_summary`
or :func:`device_thermal_summary` instead.

Switch state, post-hoc vs. recorded
-----------------------------------
A *controlled* switch's on/off state is set by the user's ``switch_fn``
at simulate-time. Re-evaluating ``switch_fn(t)`` afterwards is only
faithful when ``switch_fn`` is **stateless** (open-loop PWM): a
closed-loop controller (PI / PFC / FOC) carries internal state that
evolved across the run, so calling it now returns the mask it *would*
emit today (converged duty), not the mask in effect at time ``t``.
Pairing that stale mask with the saved (historical) terminal voltage
produces an unphysical ``v² · g_on`` conduction spike during the
controller's settling window. :func:`resolve_switch_closed_trace`
handles this: it prefers an exact mask recorded at simulate-time
(:class:`SwitchMaskRecorder`) and otherwise re-evaluates ``switch_fn``
with a voltage-consistency guard that drops samples claiming ON while
the device is clearly blocking.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np


def states_as_array(result) -> np.ndarray:
    """Coerce ``SimulationResult.states`` (numpy array OR a list of
    state vectors) to a contiguous ``(N, state_size)`` float array.

    .. note::
       For a kernel ``SimulationResult`` this returns the READ-ONLY
       zero-copy view itself (v2.0) — deliberately, so walking a
       long run costs nothing. Callers that need to modify the data
       must ``.copy()`` first; the public per-signal accessors
       (``res.v`` / ``res.i``) already hand back owned copies."""
    s = result.states
    if hasattr(s, "shape"):
        return np.asarray(s, dtype=float)
    return np.asarray([list(v) for v in s], dtype=float)


def times_as_array(result) -> np.ndarray:
    """Coerce ``SimulationResult.times`` to a float ndarray."""
    return np.asarray(result.times, dtype=float)


def node_voltage_trace(states: np.ndarray, node_id: int) -> np.ndarray:
    """Return the voltage trace for ``node_id``. Ground (``node_id <
    0``) is treated as the reference and reported as a zero trace."""
    if node_id < 0:
        return np.zeros(states.shape[0], dtype=float)
    return states[:, node_id]


# ---------------------------------------------------------------
# The kernel's per-sample record of the STAMPED mask
# ---------------------------------------------------------------

def recorded_switch_states(result, builder=None):
    """``(states, reason)``: the ``(n_samples, n_switches)`` bool array
    of the switch / diode mask the solver stamped for each stored
    sample (``SimulationResult.switch_states``), or ``(None, reason)``
    when the result carries no usable record — ``reason`` says why,
    for the fallback's warning.

    The record is validated against the result (one row per sample)
    and, when ``builder`` is given, against the circuit (one column per
    switch-kind branch). An unsolved row (``switch_states_unsolved``:
    a sample 0 seeded from ``initial_state``) is returned as recorded,
    the bits the solver carried in; they say nothing about the solve
    that produced its state, so the consumers drop it
    (:func:`solved_part`)."""
    try:
        rec = getattr(result, "switch_states", None)
    except Exception as exc:  # noqa: BLE001 — a broken property
        return None, f"reading result.switch_states failed ({exc!r})"
    if rec is None:
        if hasattr(result, "states_reduced"):
            return None, ("result.switch_states is absent — this "
                          "engine='dsed' run went through the DSED "
                          "adapter path that records no mask (a "
                          "Python-mask switch_fn, or no full MNA "
                          "reconstruction)")
        return None, ("result.switch_states is absent — a result not "
                      "produced by a kernel engine, or one whose "
                      "engine path does not record it")
    arr = np.asarray(rec, dtype=bool)
    n = int(np.asarray(result.times).shape[0])
    if arr.ndim != 2 or arr.shape[0] != n:
        return None, (f"result.switch_states has shape {arr.shape}, "
                      f"not ({n}, n_switches)")
    if builder is not None:
        try:
            n_sw = int(builder.graph.num_switches)
        except Exception:  # noqa: BLE001 — a duck-typed builder
            n_sw = arr.shape[1]
        if arr.shape[1] != n_sw:
            return None, (f"result.switch_states has {arr.shape[1]} "
                          f"columns but the circuit has {n_sw} "
                          f"switch-kind branches")
    return arr, ""


def _reinit_samples(result, n: int) -> "set[int]":
    """The samples ``k`` whose stored step (t[k-1], t[k]] is a re-initialisation
    record's pulse step (pwl / trbdf2 records; dsed's dicts come with the run's
    own right limits): that step starts from the post-jump state."""
    recs = getattr(result, "reinit_records", None) or []
    if not recs or isinstance(recs[0], dict):
        return set()
    t = np.asarray(result.times, dtype=float)
    if t.shape[0] != n:
        return set()
    ks = set()
    for rec in recs:
        # only when the stored interval (t[k-1], t[k]] is the pulse step itself:
        # under store_every > 1 it spans several steps (the earlier ones
        # conducted from the pre-jump state), and sample < 0 is no row at all
        k = int(getattr(rec, "sample", -1))
        if k >= 0:   # a _SolvedPart's samples start at its k0
            k -= int(getattr(result, "_k0", 0))
        if 0 < k < n and abs(t[k - 1] - float(rec.t)) <= 1e-6 * (t[k] - t[k - 1]):
            ks.add(k)
    return ks


def _reinit_step_starts(result, states: np.ndarray, masks, into=None):
    """Rows ``k - 1`` of the pulse steps replaced by their end rows ``k``
    (see :func:`step_start_states`); the inputs unchanged (no copy) when
    the result has no re-initialisation record. ``into``: the
    ``(states, masks)`` to write into instead of copies of the inputs."""
    keep = (states, masks) if into is None else into
    # no record: return before the call (simulate()'s bytecode ratchet)
    if states.ndim != 2 or not getattr(result, "reinit_records", None):
        return keep
    ks = _reinit_samples(result, states.shape[0])
    if not ks:
        return keep
    if into is None:
        st = np.array(states, dtype=float, copy=True)
        mk = None if masks is None else np.array(masks, copy=True)
    else:
        st, mk = into
        if mk is not None and mk is masks:
            mk = np.array(masks, copy=True)
    for k in sorted(ks):
        st[k - 1] = states[k]
        if mk is not None and mk.shape[0] == st.shape[0]:
            mk[k - 1] = masks[k]
    return st, mk


def step_start_limits(result, idx: np.ndarray) -> "np.ndarray | None":
    """Which right limits (``result.right_limit_index`` entries ``idx``) a
    step STARTS from: all of them, except trbdf2's diode-event right limits
    (a row whose time is a ``commutation_events`` time). Those show the
    event in the trace (:func:`with_right_limits`), but the step after a
    diode's own event keeps its stored row as its start: there the
    trapezoid of the end values stays the reading (rectifier conduction
    ``diode_bridge_rectifier`` D1 P_avg 2.2e-5 of the exact engine's, 7.6e-5
    from the right limit; pinned by test_trbdf2_diode_turn_off_time). None:
    keep all."""
    if getattr(result, "engine_used", None) != "trbdf2":
        return None
    ev = getattr(result, "commutation_events", None)
    if not ev:
        return None
    t = np.asarray(result.times, dtype=float)
    if idx.size == 0 or idx.max() >= t.size:
        return None
    # shortcut: a gate-edge right limit at a diode event's exact time would be
    # dropped too (none on the dev:coss / twophase / gated_coss runs, 0 of
    # 157); tag the right limits' origin in the result if one appears.
    te = np.sort(np.fromiter((e.t_estimated for e in ev), float, len(ev)))
    tr = t[idx]
    return te[np.minimum(np.searchsorted(te, tr), te.size - 1)] != tr


def diode_event_limits(result, times: np.ndarray):
    """``(times, states, masks)`` of the right limits :func:`step_start_limits`
    leaves out (trbdf2's diode events), or None; ``times``: the result's.
    No step starts there, but each is an attained value
    (:func:`with_right_limits` shows it), so a peak reads them; ``masks``
    None when the result stores none."""
    idx = getattr(result, "right_limit_index", None)
    rl = getattr(result, "right_limit_states", None)
    if idx is None or rl is None or len(idx) == 0:
        return None
    if getattr(result, "engine_used", None) != "trbdf2":
        return None
    idx = np.asarray(idx, dtype=np.int64)
    if getattr(result, "gate_edge_right_limits", -1) == 0:
        drop = slice(None)   # diode events' right limits only (no event list rebuilt)
    else:
        use = step_start_limits(result, idx)
        if use is None or use.all():
            return None
        drop = ~use
    sw = getattr(result, "right_limit_switch_states", None)
    return (times[idx[drop]], np.asarray(rl, dtype=float)[drop],
            None if sw is None else np.asarray(sw, dtype=bool)[drop])


def step_start_states(result, states: np.ndarray,
                      masks: "np.ndarray | None" = None):
    """``(states_start, masks_start)``: per sample ``k``, the state and
    mask the step AFTER sample ``k`` starts from.

    A stored sample is the LEFT limit of time ``t[k]``: the state the
    step that ended there produced, under the recorded mask
    ``switch_states[k]``. Where an event fired at ``t[k]`` (a DSED
    gate edge or diode commutation) the next step starts from a
    different state, the RIGHT limit, under the post-event mask, and a
    switched branch's current jumps between the two. ``engine='dsed'``
    stores those right limits (``result.right_limit_index`` /
    ``right_limit_states`` / ``right_limit_switch_states``); the rows
    there are replaced. Everywhere else, and on every result without
    that record (the pwl and trbdf2 engines integrate each step under
    one mask and store its end), the start of step ``k + 1`` is sample
    ``k`` itself and the inputs are returned unchanged (no copy).

    A time integral over step ``(t[k-1], t[k]]`` runs from
    ``states_start[k-1]`` to ``states[k]``; see :func:`pl_integral`.

    A re-initialisation (``result.reinit_records``, pwl / trbdf2) jumps the
    state at the START of the step that carries it: the record's ``dW`` is
    the energy of that jump, and the step runs under the new mode from the
    projected state. That step starts from its own end sample (the stored
    pulse step holds the post-jump state: the conduction over it is the
    end power times h), so the jump and the conduction integral partition
    the step instead of a line from the pre-jump sample counting part of
    ``dW`` twice (add-branch-form-ideal-switch DECISIONS #42).

    The record wins over a right-limit row at the same sample: the row is
    x(t_e+), continuous where a fast mode the step does not resolve
    collapses just after it (the record reports that collapse), so a line
    from the row would integrate the collapse again (restart line, item 0)."""
    if (getattr(result, "gate_edge_right_limits", -1) == 0
            and getattr(result, "engine_used", None) == "trbdf2"):
        return _reinit_step_starts(result, states, masks)   # diode events' right limits only
    idx = getattr(result, "right_limit_index", None)
    rl_st = getattr(result, "right_limit_states", None)
    if idx is None or rl_st is None:
        return _reinit_step_starts(result, states, masks)
    idx = np.asarray(idx, dtype=np.int64)
    rl_st = np.asarray(rl_st, dtype=float)
    n = states.shape[0]
    if (idx.size == 0 or idx.ndim != 1 or rl_st.ndim != 2
            or rl_st.shape != (idx.size, states.shape[1])
            or idx.min() < 0 or idx.max() >= n):
        return _reinit_step_starts(result, states, masks)
    rl_sw = getattr(result, "right_limit_switch_states", None)
    use = step_start_limits(result, idx)
    if use is not None:
        if not use.any():
            return _reinit_step_starts(result, states, masks)
        if rl_sw is not None and np.shape(rl_sw)[0] == idx.size:
            rl_sw = np.asarray(rl_sw)[use]
        idx, rl_st = idx[use], rl_st[use]
    st = np.array(states, dtype=float, copy=True)
    st[idx] = rl_st
    mk = masks
    if masks is not None and rl_sw is not None:
        rl_sw = np.asarray(rl_sw, dtype=bool)
        if rl_sw.shape == (idx.size, masks.shape[1]):
            mk = np.array(masks, dtype=bool, copy=True)
            mk[idx] = rl_sw
    return _reinit_step_starts(result, states, masks, into=(st, mk))


def mean_step_right_limits(result, st: np.ndarray, mk: "np.ndarray | None",
                           means: "np.ndarray | None"):
    """``(st, mk, changed)``: the time-integral step starts ``st`` / ``mk``
    with a trbdf2 run's stored right limit put back at each row whose next
    step has an interval mean (``means``, :func:`losses._row_means`;
    esdirk43). Such a step was solved from the right limit and its mean's
    quadratic starts there, as ``_mean_pass`` reads it; started from the
    stored row instead, the step after a turn-on read as a flip step and its
    mean was dropped (a light-load bridge's windowed diode loss -66 %).
    Steps without a mean keep the stored row (:func:`step_start_states`)."""
    idx = getattr(result, "right_limit_index", None)
    rl = getattr(result, "right_limit_states", None)
    if (means is None or idx is None or rl is None or st.ndim != 2
            or getattr(result, "engine_used", None) != "trbdf2"):
        return st, mk, False
    idx = np.asarray(idx, dtype=np.int64)
    n = st.shape[0]
    if idx.size == 0 or means.shape[0] != n or idx.max() + 1 >= n + 1:
        return st, mk, False
    rl = np.asarray(rl, dtype=float).reshape(idx.size, -1)
    if rl.shape[1] != st.shape[1]:
        return st, mk, False
    keep = (idx + 1 < n) & np.isfinite(means[np.minimum(idx + 1, n - 1), 0])
    if not keep.any():
        return st, mk, False
    st = np.array(st, dtype=float, copy=True)
    st[idx[keep]] = rl[keep]
    sw = getattr(result, "right_limit_switch_states", None)
    if mk is not None and sw is not None:
        sw = np.asarray(sw, dtype=bool).reshape(idx.size, -1)
        if sw.shape[1] == mk.shape[1]:
            mk = np.array(mk, dtype=bool, copy=True)
            mk[idx[keep]] = sw[keep]
    return st, mk, True


def _quadrature_rows(result, n: int, stage: bool = False):
    """``(rows, states, masks)``: the rows of ``result`` (``n`` of them; a
    :func:`with_inner_events` view's inner rows matched by time, a
    :func:`solved_part`'s offset applied) whose step the restart rule
    integrated from a quadrature start (``result.quadrature_starts``), and
    those starts. None: no such row."""
    qs = getattr(result, "quadrature_starts", None)
    if qs is None or len(qs["after"]) == 0:
        return None
    k0 = int(getattr(result, "_k0", 0))   # a _SolvedPart's rows start there
    keep = getattr(result, "_inner_keep", None)
    orig = np.arange(n + k0) if keep is None else np.flatnonzero(np.asarray(keep))
    t = np.asarray(result.times, dtype=float)
    after = np.asarray(qs["after"], dtype=np.int64)
    tq = np.asarray(qs["times"], dtype=float)
    held = np.asarray(qs["held"], dtype=bool)
    # shortcut: a line that ends at a held-pieces row (a mixed-mode step:
    # stage 1 held, then stage 2) is no line between stored rows; it and the
    # line after it keep the default start. Upgrade: per-reading weights.
    to_held = np.zeros_like(held)
    to_held[:-1] = held[1:] & (after[1:] == after[:-1])
    rows, sel = [], []
    for j in np.flatnonzero(~held & ~to_held):
        a = int(after[j])
        if not 0 <= a < orig.size - 1 or orig[a] - k0 < 0:
            continue
        lo, hi = int(orig[a]) - k0, min(int(orig[a + 1]) - k0, n)
        r = lo + int(np.searchsorted(t[lo:hi], tq[j]))
        if r < hi and t[r] == tq[j]:
            rows.append(r)
            sel.append(j)
    if not rows:
        return None
    out = (np.asarray(rows, dtype=np.int64), np.asarray(qs["states"], dtype=float)[sel],
           np.asarray(qs["switch_states"], dtype=bool)[sel])
    if stage:   # (c, X1) of each start that is a stage combination (NaN c: a solved start)
        if "stage_c" not in qs:
            return None
        out += (np.asarray(qs["stage_c"], dtype=float)[sel],
                np.asarray(qs["stage1"], dtype=float)[sel])
    return out


def newton_stage_starts(result, n: int, builder, bid: int):
    """``(rows, i, p)`` at the line starts of ``result`` (``n`` rows) that are the restart
    rule's stage combination ``q = c·X1 + (1 − c)·X2`` (``quadrature_starts['stage_c']``):
    a static Newton device's current and power there as the step integrates them,
    ``c·r(X1) + (1 − c)·r(X2)``, not the law AT ``q`` (a reading of no state the circuit
    was in: ll13's freewheel diode turning off inside a step read 1.7e8 A there). ``p`` is
    ``v(nodes[0], nodes[1])·i`` at each stage. None: no such start, or not such a device."""
    qr = _quadrature_rows(result, n, stage=True)
    if qr is None or builder is None:
        return None
    rows, q, _, c, x1 = qr
    ok = np.isfinite(c) & (c != 1.0)
    if not ok.any():
        return None
    rows, q, c, x1 = rows[ok], q[ok], c[ok], x1[ok]
    from . import _pulsim
    desc = next((d for d in builder.components() if d.get("branch_id") == bid), None)
    nodes = (desc or {}).get("nodes") or ()
    if len(nodes) < 2 or None in nodes[:2]:
        return None
    x2 = (q - c[:, None] * x1) / (1.0 - c[:, None])
    r = []
    for x in (x1, x2):
        got = _pulsim.static_device_readings(builder.graph, builder.pool,
                                             np.ascontiguousarray(x), int(bid))
        if got is None:
            return None
        i = np.asarray(got[0], dtype=float)
        v = node_voltage_trace(x, int(nodes[0])) - node_voltage_trace(x, int(nodes[1]))
        r.append((i, v * i))
    return (rows, c * r[0][0] + (1.0 - c) * r[1][0], c * r[0][1] + (1.0 - c) * r[1][1])


def quadrature_limits_view(result, n: int):
    """A view of ``result`` (``n`` rows) whose right limits are the restart
    rule's quadrature starts where it stores one (:func:`_quadrature_rows`;
    an added right limit where the row had none), for TIME INTEGRALS over
    :func:`with_right_limits`. None when it stores none."""
    qr = _quadrature_rows(result, n)
    if qr is None:
        return None
    rows, q_st, q_sw = qr
    w = q_st.shape[1]
    idx = getattr(result, "right_limit_index", None)
    idx = np.zeros(0, dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
    rl_s = getattr(result, "right_limit_states", None)
    rl_m = getattr(result, "right_limit_switch_states", None)
    old = ~np.isin(idx, rows)
    st = np.concatenate([np.asarray(rl_s, dtype=float).reshape(-1, w)[old], q_st]) \
        if rl_s is not None and idx.size else q_st
    mk = np.concatenate([np.asarray(rl_m, dtype=bool)[old], q_sw]) \
        if rl_m is not None and idx.size else q_sw
    qi = np.concatenate([idx[old], rows]) if idx.size else rows
    o = np.argsort(qi, kind="stable")
    qv = _ResultView(result)
    qv.right_limit_index = qi[o]
    qv.right_limit_states = st[o]
    qv.right_limit_switch_states = mk[o] if mk.shape[0] == qi.size else None
    return qv


def quadrature_overlay(result, st: np.ndarray, mk: "np.ndarray | None"):
    """``(st, mk)``, the output of :func:`step_start_states`, for TIME
    INTEGRALS: where the fixed engine's restart rule integrated a (sub)step
    from a quadrature start (the SDIRK stage combination
    ``result.quadrature_starts`` stores, what an in-loop recorder's
    integrals take), the step starts there instead (copies), so a line per
    step is the method's own quadrature and ``∫i_C dt = C·Δv`` holds on the
    stored rows. The inputs themselves when the result stores none.
    Sample-type readings (peaks, edges) keep the inputs: these rows are not
    states of the trajectory."""
    qr = None if st.ndim != 2 else _quadrature_rows(result, st.shape[0])
    if qr is None or qr[1].shape[1] != st.shape[1]:
        return st, mk
    rows, q_st, q_sw = qr
    st = np.array(st, dtype=float, copy=True)
    st[rows] = q_st
    if mk is not None and q_sw.shape[1] == mk.shape[1]:
        mk = np.array(mk, dtype=bool, copy=True)
        mk[rows] = q_sw
    return st, mk


class _ResultView:
    """``result`` with some attributes replaced on the view: everything
    else is read from ``result``, and the result type's Python methods
    (``v``, ``i``, ...) run against the view, so they see the replaced
    per-sample arrays. (A kernel result's arrays are read-only
    properties: it cannot be copied and patched.)"""

    def __init__(self, result):
        object.__setattr__(self, "_result", result)

    def __getattr__(self, name):
        import types
        base = self._result
        while isinstance(base, _ResultView):   # a view of a view
            base = object.__getattribute__(base, "_result")
        attr = getattr(type(base), name, None)
        if isinstance(attr, types.FunctionType):
            return attr.__get__(self)
        return getattr(self._result, name)

    def num_steps(self) -> int:
        return len(self.times)

    def empty(self) -> bool:
        return len(self.times) == 0


def _collapse_rows(result, st: np.ndarray, t: np.ndarray, ks, idx) -> np.ndarray:
    """The post-collapse rows x(t_e+) of the record steps (t[k-1], t[k]]: the
    end row k carried back to t[k-1] along the line through rows k and k + 1.
    After the collapse every unknown is on the mode's slow motion, which the
    engine's rows k and k + 1 meet to second order, so the line misses
    x(t_e+) by O(h^2 x''). The end row k itself (h·x' off: the PSFB's S3 at
    8 us read -3.63e-4 V for the truth's -5.60e-4 V) where that line is not
    the same motion: no row k + 1, an event at t[k] (a right limit) or a
    record on step k + 1, another mode on it, an event inside step k or k + 1
    (``result.inner_events`` not yet rows), or a step k + 1 under half of
    step k (the line's error grows by their ratio)."""
    rows = np.array(st[ks], dtype=float, copy=True)
    sw = getattr(result, "switch_states", None)
    sw = None if sw is None else np.asarray(sw)
    ie = getattr(result, "inner_events", None)
    inner = set() if ie is None else set(np.asarray(ie["after"]).tolist())
    ev, rec = set(np.asarray(idx).tolist()), set(ks)
    for j, k in enumerate(ks):
        if (k + 1 >= t.shape[0] or k in ev or k + 1 in rec or k in inner or k - 1 in inner
                or not t[k + 1] - t[k] >= 0.5 * (t[k] - t[k - 1])
                or (sw is not None and sw.shape[0] == t.shape[0] and np.any(sw[k + 1] != sw[k]))):
            continue
        rows[j] = st[k] - (t[k] - t[k - 1]) / (t[k + 1] - t[k]) * (st[k + 1] - st[k])
    return rows


def with_right_limits(result, collapse: bool = False):
    """A shallow copy of ``result`` whose trace shows each jump on both
    sides: after every sample in ``result.right_limit_index`` a sample
    at the next representable time, ``nextafter(t[k], +inf)``, holding
    the right limit (state and switch row). The original result is
    returned unchanged when it carries no right limits (pwl without the
    restart rule; trbdf2 with neither a diode event nor a gate-edge
    restart of a stateful device).

    Why: a stored sample at an event is the LEFT limit, so linear
    interpolation spread every jump as a ramp over the following step.
    The added sample is not a made-up time: it is the exact trajectory
    one ulp after the event, where the next step starts. Times stay
    strictly increasing, so consumers that difference them keep
    working. This is how the reference harness compares a jump side
    for side (a variable-step reference stores the left limit at t and
    the right limit one tiny step later).

    ``collapse``: also a row one ulp after that, at each re-initialisation
    record's step, holding the post-collapse state x(t_e+): the record's
    fast collapse taken at t_e+ as the engine took it, not spread over the
    step as a ramp from the pre-collapse row, and the step's slow motion
    after it (the end row carried back along the next step's line, see
    :func:`_collapse_rows`; the end row itself where that line is another
    motion). Only on a result that has right
    limits (the restart rule's rows; dsed's own records are dicts)."""
    idx = getattr(result, "right_limit_index", None)
    rl = getattr(result, "right_limit_states", None)
    if idx is None or rl is None or len(idx) == 0:
        return result
    idx = np.asarray(idx, dtype=np.int64)
    t = np.asarray(result.times, dtype=float)
    pos = idx + 1
    out = _ResultView(result)
    out.times = np.insert(t, pos, np.nextafter(t[idx], np.inf))
    out.states = np.insert(np.asarray(result.states), pos,
                           np.asarray(rl, dtype=float), axis=0)
    pr = getattr(result, "probe_rows", None)
    if pr is not None:   # the inserted right limits are states, no probe
        out.probe_rows = np.insert(np.asarray(pr, dtype=bool), pos, False)
    sw = getattr(result, "switch_states", None)
    rl_sw = getattr(result, "right_limit_switch_states", None)
    if sw is not None and rl_sw is not None:
        out.switch_states = np.insert(np.asarray(sw), pos,
                                      np.asarray(rl_sw), axis=0)
        unsolved = getattr(result, "switch_states_unsolved", None)
        if unsolved is not None:
            out.switch_states_unsolved = np.insert(
                np.asarray(unsolved), pos, False)
    ks = sorted(_reinit_samples(result, t.shape[0])) if collapse else []
    if ks:
        st = np.asarray(result.states)
        at = np.asarray(ks) + np.searchsorted(idx, ks)   # row k's index in the view
        tc = np.nextafter(out.times[at - 1], np.inf)
        out.times = np.insert(out.times, at, tc)
        out.states = np.insert(out.states, at, _collapse_rows(result, st, t, ks, idx), axis=0)
        if pr is not None:
            out.probe_rows = np.insert(out.probe_rows, at, False)
        if sw is not None and rl_sw is not None:
            out.switch_states = np.insert(out.switch_states, at, np.asarray(sw)[ks], axis=0)
            if getattr(out, "switch_states_unsolved", None) is not None:
                out.switch_states_unsolved = np.insert(out.switch_states_unsolved, at, False)
    out.quadrature_starts = None   # keyed to the result's rows, not the view's
    out.right_limit_index = np.zeros(0, dtype=np.int64)
    out.right_limit_states = np.zeros((0, out.states.shape[1]))
    out.right_limit_switch_states = None if rl_sw is None else np.zeros(
        (0, np.asarray(rl_sw).shape[1]), dtype=bool)
    return out


def with_inner_events(result):
    """``result`` with the events INSIDE its stored steps as rows (the
    fixed engine's event split under the restart rule,
    ``result.inner_events``): at each, a row at the event's time holding
    its left limit (the sub-step that ended there, under its mask), and
    its right limit added to the view's ``right_limit_*``. Every index
    the view carries (right limits, ``reinit_records[].sample``) is
    renumbered; ``view._inner_keep`` marks the original samples. The
    result itself when it has none."""
    ev = getattr(result, "inner_events", None)
    if ev is None or len(ev["times"]) == 0:
        return result
    import types
    t = np.asarray(result.times, dtype=float)
    n = t.size
    after = np.asarray(ev["after"], dtype=np.int64)
    pos = after + 1
    m = after.size
    new_of = np.arange(n) + np.searchsorted(after, np.arange(n), side="left")
    new_inner = pos + np.arange(m)
    out = _ResultView(result)
    out.times = np.insert(t, pos, np.asarray(ev["times"], dtype=float))
    out.states = np.insert(states_as_array(result), pos,
                           np.asarray(ev["left_states"], dtype=float), axis=0)
    keep = np.ones(n + m, dtype=bool)
    keep[new_inner] = False
    out._inner_keep = keep
    out.inner_events = None   # inserted as rows; a view would hand its base's on again
    sw = getattr(result, "switch_states", None)
    if sw is not None:
        out.switch_states = np.insert(np.asarray(sw, dtype=bool), pos,
                                      np.asarray(ev["left_switch_states"]), axis=0)
    uns = getattr(result, "switch_states_unsolved", None)
    if uns is not None:
        out.switch_states_unsolved = np.insert(np.asarray(uns, dtype=bool), pos, False)
    pr = getattr(result, "probe_rows", None)
    if pr is not None:
        out.probe_rows = np.insert(np.asarray(pr, dtype=bool), pos, False)
    gs = getattr(result, "gate_states", None)
    if gs is not None:
        gs = np.asarray(gs, dtype=bool)
        out.gate_states = np.insert(gs, pos, gs[after], axis=0)   # the gate before the edge
    # right limits: the samples' (renumbered) and the inner events'
    rl_i = getattr(result, "right_limit_index", None)
    rl_s = getattr(result, "right_limit_states", None)
    rl_m = getattr(result, "right_limit_switch_states", None)
    w = out.states.shape[1]
    idx = [] if rl_i is None else [new_of[np.asarray(rl_i, dtype=np.int64)]]
    st = [] if rl_s is None else [np.asarray(rl_s, dtype=float).reshape(-1, w)]
    mk = [] if rl_m is None else [np.asarray(rl_m, dtype=bool)]
    right = np.asarray(ev["right_states"], dtype=float)
    ok = np.all(np.isfinite(right), axis=1)
    idx.append(new_inner[ok])
    st.append(right[ok])
    mk.append(np.asarray(ev["right_switch_states"], dtype=bool)[ok])
    idx = np.concatenate(idx)
    order = np.argsort(idx, kind="stable")
    out.right_limit_index = idx[order]
    out.right_limit_states = np.concatenate(st)[order]
    out.right_limit_switch_states = (np.concatenate(mk)[order]
                                     if len(mk) == len(st) else None)
    recs = getattr(result, "reinit_records", None) or []
    if recs and not isinstance(recs[0], dict):
        moved = []
        for r in recs:
            k = int(getattr(r, "sample", -1))
            d = {a: getattr(r, a) for a in dir(r) if not a.startswith("_")
                 and not callable(getattr(r, a))}
            d["sample"] = int(new_of[k]) if 0 <= k < n else k
            moved.append(types.SimpleNamespace(**d))
        out.reinit_records = moved
    return out


def with_event_limits(result, collapse: bool = False):
    """The result's trace with BOTH limits of every event (public
    accessor, ``pulsim.with_event_limits``).

    Storage convention (every engine): ``result.times`` holds one row
    per stored sample, and a sample at an event instant is the LEFT
    limit there (the state the step that ended at it produced). Where a
    quantity jumps at an event (a diode's turn-on through V_th, a switch
    current at a gate edge) its RIGHT limit, where the next step starts,
    is kept beside the samples (``result.right_limit_index`` /
    ``right_limit_states`` / ``right_limit_switch_states``). ``res.v()``
    / ``res.i()`` and ``np.interp`` over ``result.times`` therefore see
    the left limits only, and a trapezoid over them spreads each jump
    as a ramp over the following step.

    The view returned here inserts each right limit as its own row one
    ulp after the event (``nextafter(t, +inf)``), so ``view.times`` is
    strictly increasing and ``view.v()`` / ``view.i()`` show every jump
    as a jump. An event INSIDE a stored step (the fixed engine's event
    split) is inserted as its own rows, left limit at its time and right
    limit one ulp later. A fixed-engine step the restart rule sub-stepped
    is shown as its pieces, one row each (so ``view.at`` and a peak read
    the solved pieces, not a line over the step). At a re-initialisation
    record's step the right limit is the state BEFORE the record's collapse
    (a cut current through the OFF device: 3.24e9 V through 1 GOhm on a
    push-pull); ``collapse=True`` adds one more row, one ulp later, holding
    the state after it (``with_right_limits(collapse=True)``: 24.00002377 V
    there, where ``engine='dsed'`` stores 24.0000238 V). ``collapse=True`` is a
    ``pwl``-only row: on a ``trbdf2`` or ``dsed`` result it adds nothing (the same
    rows and states as without it). A result without event
    limits is returned as it is. On ``trbdf2`` every gate edge, restart corner and located diode
    commutation has its right limit; the probe rows that engine stores just
    after some events are no step's end (``result.probe_rows``, carried by
    the view with False on the rows it inserts).

    A pwl result stored with ``store_every > 1`` is refused (``UnsupportedError``,
    as ``res.avg``): its rows alias with the switching.

    Use the view for plots, peaks and the value just after an event, NOT
    for an average, a charge or an RMS: use ``result.avg`` / ``result.rms``
    / ``result.integral``, ``pulsim.time_average(result, "i(D1)")`` or
    :func:`pulsim.device_loss_summary`, which integrate every step as the
    engine took it. A trapezoid over the view draws a line from each right
    limit to the next row; with the restart rule (``pwl`` default) that
    line is not the engine's step. It is far off where a quantity
    collapses inside the step after an event: snubbed boost (``dt`` = T/400,
    a 100 nF or 1 nF capacitor across the diode) diode charge +10.5 % /
    +15.4 % (the 700 A right limit at turn-on decays in 0.1 ns / 1 ps),
    ``res.avg`` −8.1e-8 / −2.2e-7 against KCL (it adds the turn-on's
    ``capacitor_loop`` charge from ``reinit_records``; −8.0e-4 / −1.0e-5
    before it did). Also +3.25e-4 on a 325 V / 1 mΩ bridge's
    diode charge at ``dt`` = 1 µs (``res.avg``: −3e-12). Without the
    restart rule the two agree (snubbed boost: both +6.8e-12). On
    ``trbdf2`` ``res.avg`` itself starts each step at a diode event's
    right limit, as this view does, and the loss summary at the stored
    row; there the summary is the closer (that bridge: +1.3e-4 against
    +2.2e-4; ``docs/known-limitations.md``).

    Under the exact engine's output rule (``output_rtol``) the solution
    2 ps after an event that changed the mode or a source's piece is a
    stored row as well, and where the rule held (``diagnostics['output_grid']``:
    nothing capped or unbounded, the budget not spent) every stored
    column's line between two rows is within ``max(output_rtol * range, atol, floor)`` (``range`` at least 1e-3
    of the column's peak) of the flow except
    across those 2 ps; this view and plain interpolation of
    ``result.times`` then differ only there. A combination ``Σ c_j y_j``
    of stored columns (a DC bus ``v(p) - v(n)``) is within
    ``Σ |c_j| · bound_j``, its terms' bounds (``docs/solvers.md``)."""
    from ._recorders import refuse_decimated
    refuse_decimated(result, "pulsim.with_event_limits")
    return with_right_limits(with_inner_events(result), collapse=collapse)


def pl_integral(times: np.ndarray, y: np.ndarray,
                y_start: "np.ndarray | None" = None) -> float:
    """``∫ y dt`` over the run, each step ``(t[k-1], t[k]]`` integrated
    as the line from ``y_start[k-1]`` (its start, the right limit of
    sample ``k - 1``) to ``y[k]`` (its end). Equal to the trapezoid
    when ``y_start`` is ``y``."""
    t = np.asarray(times, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size < 2:
        return 0.0
    a = y[:-1] if y_start is None else np.asarray(y_start, float)[:-1]
    return float(np.dot(np.diff(t), 0.5 * (a + y[1:])))


def pl_integral_product(times: np.ndarray, y: np.ndarray, z: np.ndarray,
                        y_start: "np.ndarray | None" = None,
                        z_start: "np.ndarray | None" = None) -> float:
    """``∫ y·z dt`` of the same per-step lines (:func:`pl_integral`),
    integrated EXACTLY: ``h·(2·a_y·a_z + a_y·c_z + c_y·a_z +
    2·c_y·c_z) / 6`` per step, i.e. ``h·(a² + a·c + c²) / 3`` for a
    square.

    The trapezoid of the squared samples, ``h·(a² + c²) / 2``, is the
    integral of a different curve: on a current ramp to zero it reads
    3/2 of the square's integral. The variable-step engines put one or
    two long steps across a DCM diode's down-ramp, and the trapezoid
    read that diode's RMS current +7.8 % and its conduction loss +16 %
    high on ``engine='auto'``; a fixed grid fine enough to bend the
    ramp hides it. The mean (:func:`pl_integral`) and the RMS now
    integrate the same piecewise-linear waveform."""
    t = np.asarray(times, dtype=float)
    if t.size < 2:
        return 0.0
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    ay = y[:-1] if y_start is None else np.asarray(y_start, float)[:-1]
    az = z[:-1] if z_start is None else np.asarray(z_start, float)[:-1]
    cy, cz = y[1:], z[1:]
    return float(np.dot(np.diff(t), (2.0 * ay * az + ay * cz + cy * az
                                     + 2.0 * cy * cz) / 6.0))


def pl_integral_abs(times: np.ndarray, y: np.ndarray,
                    y_start: "np.ndarray | None" = None) -> float:
    """``∫ |y| dt`` of the per-step lines (:func:`pl_integral`), exact
    where a step's line crosses zero."""
    t = np.asarray(times, dtype=float)
    if t.size < 2:
        return 0.0
    y = np.asarray(y, dtype=float)
    a = y[:-1] if y_start is None else np.asarray(y_start, float)[:-1]
    c = y[1:]
    h = np.diff(t)
    same = (a * c) >= 0.0
    den = np.abs(a) + np.abs(c)
    cross = np.divide(a * a + c * c, 2.0 * den,
                      out=np.zeros_like(den), where=den > 0)
    return float(np.dot(h, np.where(same, 0.5 * (np.abs(a) + np.abs(c)),
                                    cross)))


def first_solved_index(result) -> int:
    """Index of the first sample produced by a solve under its recorded
    mask: the number of leading UNSOLVED rows
    (``switch_states_unsolved``; today only a sample 0 seeded from
    ``initial_state``, or resumed from a snapshot without
    ``stamped_mask``). 0 when there are none, or when no row is
    solved."""
    n = int(np.asarray(result.times).shape[0])
    u = recorded_unsolved(result, n)
    if not u.any():
        return 0
    solved = np.nonzero(~u)[0]
    return int(solved[0]) if solved.size else 0


class _SolvedPart:
    """``result`` from its first solved sample on: the per-sample
    arrays sliced, everything else read from ``result``."""

    def __init__(self, result, k0: int):
        self._result = result
        self._k0 = k0
        n = int(np.asarray(result.times).shape[0])
        self.times = np.asarray(result.times, dtype=float)[k0:]
        self.states = states_as_array(result)[k0:]
        sw = getattr(result, "switch_states", None)
        self.switch_states = (None if sw is None
                              else np.asarray(sw, dtype=bool)[k0:])
        self.switch_states_unsolved = recorded_unsolved(result, n)[k0:]
        pr = getattr(result, "probe_rows", None)
        if pr is not None:
            self.probe_rows = np.asarray(pr, dtype=bool)[k0:]
        masks = getattr(result, "_switch_masks", None)
        if masks is not None:
            arr = np.asarray(masks)
            self._switch_masks = (arr[k0:] if arr.ndim == 2
                                  and arr.shape[0] == n else arr)
        idx = getattr(result, "right_limit_index", None)
        if idx is not None:
            idx = np.asarray(idx, dtype=np.int64)
            keep = idx >= k0
            self.right_limit_index = idx[keep] - k0
            for name in ("right_limit_states",
                         "right_limit_switch_states"):
                arr = getattr(result, name, None)
                if arr is not None:
                    arr = np.asarray(arr)
                    setattr(self, name, arr[keep] if arr.shape[:1]
                            == keep.shape else arr)

    def __getattr__(self, name):
        return getattr(self._result, name)


def solved_part(result):
    """``result`` without its leading UNSOLVED rows
    (:func:`first_solved_index`), or ``result`` itself when it has
    none.

    An unsolved row has no defined branch current: its state came out
    of a solve this run did not record (a previous run, a hand-made
    vector), and the recorded bits are only the ones the solver
    carried in. Neither the carried bits nor the first solve's are
    safe to read it with: at a gate edge the seeded state is the
    pre-edge solve while every later mask is post-edge, and a buck
    seeded there read M1 at g_on · 48 V = 48 kA (i_peak 48023.6 A,
    P_avg 36× high on trbdf2, 3500× on pwl, no warning) with the
    first solve's mask. So :func:`pulsim.device_loss_summary` and
    :func:`pulsim.device_thermal_summary` start at the first solved
    sample: peaks, RMS, averages, duty and every time integral cover
    ``[t[k0], t_end]`` (on a fixed grid, one step less than the run),
    and ``result.i()`` returns the first solved sample's value for a
    switch or diode there."""
    k0 = first_solved_index(result)
    return result if k0 == 0 else _SolvedPart(result, k0)


def record_advice(result) -> str:
    """How to get a result that carries the stamped-mask record."""
    if hasattr(result, "states_reduced"):
        return ("run engine='pwl' or engine='auto' (both record the "
                "stamped mask for every sample), or the native DSED "
                "path, which records it when the circuit is built with "
                "CircuitBuilder and switch_fn returns SwitchStateMask.")
    return ("use a result returned by pulsim.simulate() with "
            "engine='pwl', 'auto' or 'trbdf2', which record the stamped "
            "mask for every sample.")


def recorded_unsolved(result, n: int) -> np.ndarray:
    """Per-sample bool: the sample was not produced by a solve under
    its recorded mask (``SimulationResult.switch_states_unsolved``)."""
    u = getattr(result, "switch_states_unsolved", None)
    if u is None:
        return np.zeros(n, dtype=bool)
    u = np.asarray(u, dtype=bool)
    return u if u.shape == (n,) else np.zeros(n, dtype=bool)


def switch_bits_by_branch(builder) -> "dict[int, int]":
    """``{branch_id: SwitchStateMask bit}`` for every switch-kind
    branch (controlled switches, PWL diodes, MOSFET body diodes — they
    interleave in builder order). ``switch_index_of(name)`` is the
    authority; an unnamed branch falls back to its position among the
    switch / diode components."""
    out: "dict[int, int]" = {}
    pos = 0
    for c in sorted(builder.components(),
                    key=lambda d: int(d.get("branch_id", -1))):
        if c.get("kind") not in ("switch", "diode"):
            continue
        bid = int(c["branch_id"])
        bit = pos
        name = c.get("name")
        if name:
            try:
                bit = int(builder.switch_index_of(name))
            except Exception:  # noqa: BLE001 — alias / unnamed
                bit = pos
        out[bid] = bit
        pos += 1
    return out


def evaluate_switch_mask_trace(
    switch_fn: Callable[[float], Any],
    times: np.ndarray,
    switch_idx: int,
) -> np.ndarray:
    """Sample ``switch_fn(t).get(switch_idx)`` at every result time
    and return a boolean ndarray of length ``len(times)``.

    .. warning::
       This re-evaluates ``switch_fn`` *post-hoc*. It is faithful only
       for **stateless** switch_fns (open-loop / fixed PWM). A
       closed-loop controller's state has converged by the time this
       runs, so the returned mask is its *final* state, not its state
       at ``t``. Prefer :func:`resolve_switch_closed_trace`, which
       handles the desync."""
    out = np.zeros(times.size, dtype=bool)
    for k, t in enumerate(times):
        mask = switch_fn(float(t))
        out[k] = bool(mask.get(int(switch_idx)))
    return out


class SwitchMaskRecorder:
    """Wrap a ``switch_fn`` to record the *actual* mask it returns at
    every simulate-time call, so post-hoc loss / thermal summaries can
    use the true historical switch state instead of re-evaluating a
    (possibly stateful, closed-loop) ``switch_fn`` whose controller has
    since converged.

    Pass the *same* recorder instance to both :func:`simulate` and the
    summary::

        sf  = pulsim.SwitchMaskRecorder(my_switch_fn)
        res = pulsim.simulate(b, ..., switch_fn=sf, step_observer=obs)
        summ = pulsim.device_thermal_summary(b, res, switch_fn=sf, ...)

    It is a drop-in callable: ``sf(t)`` delegates to the wrapped
    ``switch_fn`` and records ``(t, mask)``. The summaries detect the
    recorder via :meth:`recorded_mask_trace` and use the recorded
    history verbatim (no voltage-consistency guard needed).
    """

    def __init__(self, switch_fn: Callable[[float], Any]) -> None:
        self._fn = switch_fn
        self._times: list[float] = []
        self._masks: list[Any] = []

    def __call__(self, t: float) -> Any:
        mask = self._fn(float(t))
        self._times.append(float(t))
        self._masks.append(mask)
        return mask

    @property
    def n_records(self) -> int:
        return len(self._times)

    def recorded_mask_trace(self, times: np.ndarray,
                            switch_idx: int) -> np.ndarray:
        """Map each query time to the last mask recorded at-or-before it.

        Falls back to a live re-evaluation if nothing was recorded
        (e.g. the recorder was never passed to ``simulate``)."""
        if not self._times:
            return evaluate_switch_mask_trace(self._fn, times, switch_idx)
        rt = np.asarray(self._times, dtype=float)
        order = np.argsort(rt, kind="stable")
        rt_sorted = rt[order]
        q = np.asarray(times, dtype=float)
        # last recorded sample at-or-before each query time
        idx = np.searchsorted(rt_sorted, q, side="right") - 1
        idx = np.clip(idx, 0, rt_sorted.size - 1)
        out = np.zeros(q.size, dtype=bool)
        for k in range(q.size):
            out[k] = bool(self._masks[order[idx[k]]].get(int(switch_idx)))
        return out


def _voltage_consistency_guard(closed: np.ndarray, v_branch: np.ndarray,
                               *, name: Any = None,
                               frac: float = 0.05) -> np.ndarray:
    """Drop ``closed`` samples that claim a switch is ON while its saved
    terminal voltage sits in the blocking regime.

    A conducting switch drops only ``i / g_on`` — orders of magnitude
    below the voltage it blocks when off. So a sample tagged ON whose
    ``|v|`` exceeds ``frac`` of the device's own typical blocking level
    is physically impossible; it is the closed-loop post-hoc mask
    desync (stale ON mask paired with the historical off-state
    voltage). Those samples are forced OFF so ``P = v²·g`` no longer
    explodes. A no-op when the mask already agrees with the voltages
    (stateless / open-loop ``switch_fn``), so correct results are
    untouched."""
    closed = np.asarray(closed, dtype=bool)
    av = np.abs(np.asarray(v_branch, dtype=float))
    off = ~closed
    if not closed.any() or not off.any():
        return closed
    v_block = float(np.percentile(av[off], 95.0))
    if not np.isfinite(v_block) or v_block <= 0.0:
        return closed
    thresh = frac * v_block
    bad = closed & (av > thresh)
    n_bad = int(bad.sum())
    if n_bad:
        closed = closed.copy()
        closed[bad] = False
        warnings.warn(
            f"switch {name!r}: {n_bad} sample(s) reported ON by switch_fn "
            f"while the saved terminal voltage was in the blocking regime "
            f"(|v| > {thresh:.3g} V ≈ {frac:.0%} of the {v_block:.3g} V "
            f"blocking level). This is the closed-loop post-hoc switch-mask "
            f"desync — switch_fn was re-evaluated with its converged "
            f"controller state, not its state at time t. Those samples were "
            f"treated as OFF to avoid an unphysical conduction spike. For "
            f"exact masks, wrap switch_fn in pulsim.SwitchMaskRecorder and "
            f"pass it to both simulate() and this summary.",
            stacklevel=3,
        )
    return closed


def resolve_switch_closed_trace(result: Any,
                                switch_fn: Callable[[float], Any],
                                times: np.ndarray,
                                switch_idx: int,
                                v_branch: np.ndarray,
                                *, name: Any = None) -> np.ndarray:
    """Best available ON/OFF trace for a controlled switch.

    Preference order:

    1. The kernel's own record of the mask it STAMPED for each sample
       (``result.switch_states``) — exact on every engine, for
       stateless and closed-loop switch_fns alike, with no switch_fn
       call at all.
    2. A :class:`SwitchMaskRecorder` passed as ``switch_fn`` (exact
       simulate-time history) — or a ``result._switch_masks`` 2-D bool
       array attached by the caller.
    3. Re-evaluate ``switch_fn(t)`` (faithful for stateless switch_fns)
       then apply :func:`_voltage_consistency_guard`.
    """
    kernel, _ = recorded_switch_states(result)
    if kernel is not None and 0 <= switch_idx < kernel.shape[1]:
        return np.asarray(kernel[:, switch_idx], dtype=bool)
    if switch_fn is None:
        raise ValueError(
            f"switch {name!r}: the result carries no record of the "
            f"stamped switch mask and no switch_fn was given to "
            f"re-evaluate.")
    rec = getattr(switch_fn, "recorded_mask_trace", None)
    q = mask_sample_times(result, times)
    if callable(rec):
        return np.asarray(rec(q, switch_idx), dtype=bool)
    masks = getattr(result, "_switch_masks", None)
    if masks is not None:
        arr = np.asarray(masks)
        if (arr.ndim == 2 and arr.shape[0] == np.asarray(times).size
                and 0 <= switch_idx < arr.shape[1]):
            return arr[:, switch_idx].astype(bool)
    warnings.warn(
        f"switch {name!r}: the result carries no record of the stamped "
        f"switch mask ({recorded_switch_states(result)[1]}), so "
        f"switch_fn was re-evaluated after the run. That is exact only "
        f"for a stateless switch_fn; {record_advice(result)}",
        RuntimeWarning, stacklevel=3)
    closed = evaluate_switch_mask_trace(switch_fn, q, switch_idx)
    return _voltage_consistency_guard(closed, v_branch, name=name)


def mask_sample_times(result: Any, times: np.ndarray) -> np.ndarray:
    """The time at which the engine evaluated ``switch_fn`` for the
    step that PRODUCED each stored sample.

    * Fixed-step engine (``engine='pwl'``): the step's end, i.e. the
      sample time itself (``run_event_iteration(t, ...)`` calls
      ``switch_fn(t)``).
    * ``engine='trbdf2'`` / ``'auto'``: the step MIDPOINT
      (``trbdf2_transient.hpp``: ``mask_step = switch_fn(t + h/2)``).
      A step that lands on a gate edge is therefore stored with the
      PRE-edge mask; re-evaluating ``switch_fn`` at the sample time
      returned the post-edge state, which made a 50 kHz buck's switch
      read 0.455 duty instead of 0.500 and set off the closed-loop
      desync warning on a stateless PWM.
    """
    t = np.asarray(times, dtype=float)
    if getattr(result, "engine_used", None) != "trbdf2" or t.size < 2:
        return t
    q = t.copy()
    q[1:] = 0.5 * (t[:-1] + t[1:])
    return q


# ---------------------------------------------------------------
# v2.0 Phase 3 — irregular time grids
#
# `engine='auto'` (variable-step TR-BDF2) returns samples on the
# ACCEPTED grid: dense clusters at every gate edge and diode
# commutation, long strides through smooth stretches. Pointwise
# accessors (v(), i(), plot) consume `times` as data and are
# already correct there. Two families of analysis are NOT:
#
#   * anything that infers a sample rate — an FFT's `d=dt`, a
#     window index computed as t/dt. Feeding a clustered grid to
#     rfftfreq stretches the frequency axis by the ratio of the
#     first spacing to the mean (measured 6.6e6x on a buck, whose
#     first accepted step is an event landing) and smears every
#     harmonic. The fix is to RESAMPLE onto a uniform grid first —
#     which is exactly what a real scope's ADC does, and a no-op
#     on an already-uniform grid.
#   * anything that averages SAMPLES rather than integrating over
#     TIME — an unweighted mean over-weights the clusters, which
#     sit at commutation instants where ripple peaks. Measured
#     +4.6% on a buck diode's RMS at rtol=1e-6, growing tighter
#     with tolerance (denser clusters) rather than converging.
# ---------------------------------------------------------------

def grid_is_uniform(times: np.ndarray, rtol: float = 1e-6) -> bool:
    """True when `times` is a uniform grid to within `rtol`."""
    t = np.asarray(times, dtype=float)
    if t.size < 3:
        return True
    d = np.diff(t)
    if not np.all(np.isfinite(d)) or np.any(d <= 0):
        return False
    return bool(np.max(np.abs(d - d.mean())) <= rtol * d.mean())


def resample_uniform(times: np.ndarray, y: np.ndarray,
                     n_out: "int | None" = None):
    """Linear-interpolate `(times, y)` onto a uniform grid.

    Returns `(t_u, y_u, dt)`. The default sample count preserves
    the input's finest resolution without exploding: the span
    divided by the MEDIAN spacing (the median ignores both the
    event clusters and the long smooth strides), clamped to
    [len(times), 4 * len(times)].
    """
    t = np.asarray(times, dtype=float)
    y = np.asarray(y, dtype=float)
    if n_out is None:
        d = np.diff(t)
        med = float(np.median(d)) if d.size else 0.0
        span = float(t[-1] - t[0])
        est = int(span / med) + 1 if med > 0 else t.size
        n_out = int(np.clip(est, t.size, 4 * t.size))
    t_u = np.linspace(t[0], t[-1], n_out)
    return t_u, np.interp(t_u, t, y), float(t_u[1] - t_u[0])


def time_weighted_rms(y: np.ndarray, times: np.ndarray,
                      y_start: "np.ndarray | None" = None) -> float:
    """RMS over TIME, not over samples: sqrt(∫y² dt / T), with ``y``
    the piecewise-linear waveform of :func:`pl_integral_product`
    (each step from ``y_start[k-1]``, default ``y[k-1]``, to ``y[k]``).

    Equal to the sample RMS on a uniform grid to discretisation error,
    and the only correct form on an irregular one.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(times, dtype=float)
    if y.size == 0:
        return 0.0
    if t.size != y.size or t.size < 2:
        return float(np.sqrt(np.mean(y ** 2)))
    span = float(t[-1] - t[0])
    if not (span > 0):
        return float(np.sqrt(np.mean(y ** 2)))
    sq = pl_integral_product(t, y, y, y_start, y_start)
    return float(np.sqrt(max(sq, 0.0) / span))


def end_band(result) -> float:
    """How far past its last row a window end on ``result`` is still read (to that row,
    with a warning): less than one ``dt`` of a fixed-step (``pwl``) run, whose off-grid
    ``t_end`` stops at the last grid point. The run's own ``dt`` (the final snapshot's
    grid), never the spacing of the last two stored rows (``store_every`` and event rows
    change it: a dsed run's last stored step was 0.986 ms of 1 ms). 0 for ``trbdf2`` /
    ``dsed``, which end at ``t_end``, and where the result does not say."""
    if getattr(result, "engine_used", None) != "pwl":
        return 0.0
    try:
        dt = float(result.final_snapshot.grid_dt)
    except (AttributeError, TypeError, ValueError):
        return 0.0
    # (1 - 1e-9): an end computed as last + dt lands an ulp either side of it; it is refused
    return dt * (1.0 - 1e-9) if np.isfinite(dt) and dt > 0.0 else 0.0


class TimeWindow:
    """The part ``[t_from, t_to]`` of a run, applied to per-sample
    arrays (``device_loss_summary`` / ``device_thermal_summary``).

    Bounds follow :func:`pulsim.stats.time_window`: ``None`` is the
    first / last sample, the window must have positive width and lie
    inside ``span`` (default ``[t[0], t[-1]]``; a bound within 1e-9 of
    the span past its end is that end, so ``t_to=t_end`` works when the
    stored last time is an ulp short of it). A ``t_from`` before
    ``t[0]`` but inside ``span`` (the unsolved row 0 that
    :func:`solved_part` dropped) starts at ``t[0]``.

    Each step ``(t[k-1], t[k]]`` is the line from ``x_start[k-1]`` to
    ``x[k]`` (:func:`pl_integral`). A bound that falls inside a step
    cuts that line, so :meth:`cont` inserts the interpolated value at
    the bound and every integral, average and peak of the windowed
    arrays covers the window and nothing else. Taking the first
    sample at or after ``t_from`` instead shifts the window by up to a
    whole step, and a variable-step engine takes long ones.

    A bound that falls on a sample uses that sample: at ``t_from`` its
    right limit starts the window, at ``t_to`` its left limit ends it
    (where ``engine='dsed'`` stores both at an event).

    Interpolate only what the whole-run integral treats as a line. On a
    switched branch that is the CURRENT and, on the step that flips the
    stamp (pwl / trbdf2 store no right limit, so its start was solved
    under the other stamp), the POWER, never a voltage paired with one
    end's conductance: the flip step's interpolated voltage is no
    on-state voltage, and times ``g_on`` it read a buck diode at 11.8 kA
    (``pulsim.losses._window_conductance`` does this split).

    An instantaneous event of step ``k`` (a gate edge, a diode
    turn-off) belongs to the window when ``t_from <= t[k-1] < t_to``
    (:meth:`starts_inside`), so consecutive windows count every event
    once."""

    def __init__(self, times, t_from=None, t_to=None, *,
                 span: "tuple[float, float] | None" = None,
                 what: str = "device_loss_summary", band: float = 0.0):
        t = np.asarray(times, dtype=float)
        self.times_full = t
        n = int(t.size)
        if n < 2:
            if t_from is not None or t_to is not None:
                raise ValueError(
                    f"{what}: t_from / t_to need a result with at least "
                    f"two samples, got {n}")
            self.whole = True
            self.a = float(t[0]) if n else 0.0
            self.b = float(t[-1]) if n else 0.0
            self.times = t
            return
        lo_span, hi_span = ((float(t[0]), float(t[-1])) if span is None
                            else (float(span[0]), float(span[1])))
        a = float(t[0]) if t_from is None else float(t_from)
        b = float(t[-1]) if t_to is None else float(t_to)
        if not (np.isfinite(a) and np.isfinite(b)):
            raise ValueError(
                f"{what}: window bounds must be finite, got "
                f"t_from={t_from!r}, t_to={t_to!r}")
        # The stored end time can miss t_end by an ulp
        # (0.09999999999999999 for t_end=0.1): a bound within 1e-9 of
        # the span of its end is that end.
        tol = 1e-9 * max(hi_span - lo_span, 0.0)
        if lo_span - tol <= a < lo_span:
            a = lo_span
        if hi_span < b <= hi_span + tol:
            b = hi_span
        elif a < hi_span == float(t[-1]) and hi_span < b < hi_span + band:
            # pwl's off-grid tail (t_end 0.1 at dt 3e-6 stops at 0.099999; ``band``:
            # end_band, one dt of that run, 0 on the other engines): the last row, told
            # once; a dt or more past it, or a window that starts past it, is refused below
            warnings.warn(
                f"{what}: window end {b!r} is past the last row {hi_span!r}; read to "
                f"{hi_span!r}", UserWarning, stacklevel=3)
            b = hi_span
        if a < lo_span or b > hi_span:
            raise ValueError(
                f"{what}: window [{a!r}, {b!r}] s reaches outside the "
                f"simulated span [{lo_span!r}, {hi_span!r}] s")
        a = max(a, float(t[0]))
        if not b > a:
            raise ValueError(
                f"{what}: empty time window, t_from={a!r} s must be < "
                f"t_to={b!r} s (the first solved sample is at "
                f"{float(t[0])!r} s)")
        self.a, self.b = a, b
        self.whole = (a == float(t[0]) and b == float(t[-1]))
        # t[i-1] <= a < t[i] and t[j-1] < b <= t[j].
        i = int(np.searchsorted(t, a, side="right"))
        j = int(np.searchsorted(t, b, side="left"))
        self._i, self._j = i, j
        self._a_on = bool(t[i - 1] == a)
        self._b_on = bool(t[j] == b)
        self._alpha = 0.0 if self._a_on else (a - t[i - 1]) / (t[i] - t[i - 1])
        self._beta = 0.0 if self._b_on else (b - t[j - 1]) / (t[j] - t[j - 1])
        self._lo = i - 1 if self._a_on else i
        self._hi = j if self._b_on else j - 1
        # A copy: `t` may be the result's read-only `times` view.
        self.times = np.array(self.cont(t)[0], dtype=float)
        self.times[0], self.times[-1] = a, b

    @property
    def span(self) -> float:
        """Window length ``t_to - t_from`` [s]."""
        return float(self.b - self.a)

    def cont(self, x, x_start=None):
        """``(x_w, x_start_w)``: a continuous per-sample quantity (1-D,
        or 2-D with samples on axis 0) and its step-start values
        restricted to the window, the bounds interpolated."""
        x = np.asarray(x)
        xs = x if x_start is None else np.asarray(x_start)
        if self.whole:
            return x, xs
        i, j = self._i, self._j
        px, ps = [], []
        if not self._a_on:
            v = xs[i - 1] + self._alpha * (x[i] - xs[i - 1])
            px.append(np.asarray(v)[None])
            ps.append(np.asarray(v)[None])
        px.append(x[self._lo:self._hi + 1])
        ps.append(xs[self._lo:self._hi + 1])
        if not self._b_on:
            v = xs[j - 1] + self._beta * (x[j] - xs[j - 1])
            px.append(np.asarray(v)[None])
            ps.append(np.asarray(v)[None])
        return (np.concatenate(px).astype(float, copy=False),
                np.concatenate(ps).astype(float, copy=False))

    def step(self, f):
        """Per windowed sample, the value of the per-STEP quantity ``f``
        (element ``k`` for step ``(t[k-1], t[k]]``) of the step that
        ends there: a bound inside a step takes that step's value
        (element 0 is the step before the window; unused)."""
        f = np.asarray(f)
        if self.whole:
            return f
        i, j = self._i, self._j
        parts = []
        if not self._a_on:
            parts.append(f[i:i + 1])
        parts.append(f[self._lo:self._hi + 1])
        if not self._b_on:
            parts.append(f[j:j + 1])
        return np.concatenate(parts)

    def overlap(self) -> np.ndarray:
        """Per sample ``k``, the length of step ``(t[k-1], t[k]]``
        inside the window (element 0: 0)."""
        t = self.times_full
        out = np.zeros(t.size)
        if t.size > 1:
            out[1:] = np.clip(np.minimum(t[1:], self.b)
                              - np.maximum(t[:-1], self.a), 0.0, None)
        return out

    def fraction(self, mask) -> float:
        """Time fraction of the window during which the per-STEP flag
        ``mask`` (element ``k`` for step ``(t[k-1], t[k]]``) is True,
        right-hold as ``pulsim.losses._time_fraction``."""
        m = np.asarray(mask, dtype=float)
        if self.times_full.size < 2 or not self.span > 0:
            return float(m.mean()) if m.size else 0.0
        return float(np.dot(self.overlap()[1:], m[1:]) / self.span)

    def starts_inside(self, k) -> np.ndarray:
        """Whether step ``k`` (an index array, ``k >= 1``) STARTS inside
        the window: ``t_from <= t[k-1] < t_to``."""
        k = np.asarray(k, dtype=np.int64)
        ts = self.times_full[np.clip(k - 1, 0, None)]
        return (ts >= self.a) & (ts < self.b)
