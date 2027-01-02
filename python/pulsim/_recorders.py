"""Kernel probes and recorders on ``simulate(..., recorders=[...])``.

add-probes-and-recorders. A :class:`Recorder` names probes (expressions over
``v(node)``, ``v(a,b)``, ``i(device)`` with the operators and functions of
the circuit IR's parameter expressions) and what to keep: every accepted
sample, every n-th, or none; per declared window and/or per period the
time-weighted integral, average, RMS, minimum and maximum with their
times; and both limits of every probe at each event where the engine
stored a right limit.

FEEDING MODES (``Recording.feeding``, ``result.recorder_feed``):

* ``'in-loop'`` — pwl and trbdf2 through the kernel Simulation object,
  and the exact engine's event-driven integrator (``dsed/
  loop_feed_adapter.hpp``: full MNA states, events at their exact
  instants): the recorders are fed from the engine's step hooks while it
  runs (``core/include/pulsim/record/loop_feed.hpp``), so they see every
  accepted step whatever ``store_every`` keeps. Readings must be functions
  of the state vector alone: ``v()``, ``i()`` of a state column or a
  resistor, ``p()`` of those.
* ``'stored-arrays'`` — a kernel-side pass over the stored result
  (``pulsim._pulsim._record_pass``): the exact engine's route without step
  hooks (``integrator='bdf2'``), its junction temperature loop, a fresh
  exact run with ``t_start`` (both warn when a recorder has windows or
  periods), routes that bypass the object, other readings. With ``store_every > 1`` such a run is refused (the arrays
  would alias).

The arithmetic is the kernel recorder's (``record/recorder.hpp``): windows
clipped exactly, each step the straight line from its start (the right
limit where the engine has one) to its end, exact integrals of the line
and of its square — EXCEPT in the exact engine's loop, where each step's
integral and integral of the square are the closed form of its mode
(``dsed/segment_integrals.hpp``: exact for the trajectory, independent of
the output grid; ``result.recorder_feed['closed_form']`` counts the pieces
that had none, which are the line and warn). On the stored-arrays pass the
line is between STORED samples: exact for the fixed engine's rule, O(h²)
for the others (the exact engine's default samples are 10 us apart).
min / max are the values at the samples and window edges. Event rows carry
both limits and a resolution:
``'exact'`` (exact engine), ``'settled'`` (trbdf2's settled post-event
state at the instant), ``'within_dt'`` (a bracket: left at ``event_t``,
right at ``event_t_right``, the end of the first step under the new mode).
"""
from __future__ import annotations

import ast
import math
import numbers
import re
import warnings
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import _pulsim  # type: ignore[attr-defined]
from ._refusal import UnsupportedError, unsupported
from .errors import options_error

__all__ = ["Decimate", "EventRows", "Probes", "RecordOptions", "Recorder", "Recording"]

_FIELDS = ("t0", "t1", "integral", "avg", "rms", "min", "t_min", "max",
           "t_max")


@dataclass(frozen=True)
class Recorder:
    """What one recorder evaluates and keeps.

    Parameters
    ----------
    name
        Key of the recording in ``result.recorded``.
    probes
        Probe expressions, e.g. ``"v(dp) - v(dn)"``, ``"v(out)*i(L1)"``.
    keep
        ``'every'`` (each accepted sample), ``'decimate'`` (samples
        0, n, 2n, ... with ``every=n``; statistics still use every
        sample), ``'none'`` (statistics and events only) or ``'times'``
        (one row at each of ``times``, the t_eval policy: linear on the
        step that holds it, the right limit at an event instant;
        ``Recording.interpolated`` flags the rows that are not samples).
    windows
        ``[(t0, t1), ...]``: statistics over each window, clipped exactly
        (each step's line, or the exact engine's closed form in its loop;
        see the module notes).
    period, offset
        Statistics per period ``[offset + kT, offset + (k+1)T]``; only
        complete periods are reported.
    stream
        A :class:`pulsim.NativeLiveStream` (task 8.3, the RingSink): every
        kept row is pushed into its ring as ``(t, one value per probe)``
        (attached with ``state_size = len(probes)``, the probe texts as
        channel names; the stream's own ``decimate`` applies). In the loop
        (pwl, trbdf2) the rows arrive while the engine runs; on the
        stored-array pass (the exact engine, the routes without the
        Simulation object) after it. ``keep='none'`` pushes nothing. Its
        stop / pause act on the run only through ``should_continue``. Each
        run re-attaches it (a new ring); a run whose loop feed had to fall
        back to the stored pass keeps the rows the loop pushed.
    event_rows
        Also fill ``result.events`` (:class:`EventRows`): the whole state
        vector and switch mask on both sides of every event the run
        reports (task 3.1). ``probes`` may then be empty (the recorder
        gives ``result.events`` only and no ``result.recorded`` entry).
        pwl / trbdf2: fed in the loop (refused by name on a route that is
        not); the exact engine: its stored right limits.
    land
        With ``keep='times'`` (task 8.2): ``True`` makes trbdf2 end a step
        on each requested time (no restart, no gate re-sample), so those
        rows are solved states (``interpolated`` False) and the run's own
        grid gains those steps. The fixed grid keeps its steps (a time on a
        grid point is a sample, any other is interpolated and flagged); the
        exact engine reads its stored rows. Default ``False``: the rows are
        interpolated on the step that holds them and the run is unchanged.
    """

    name: str
    probes: Sequence[str]
    keep: str = "every"
    every: int = 1
    windows: Sequence[tuple] = ()
    period: Optional[float] = None
    offset: float = 0.0
    times: Sequence[float] = ()
    stream: Any = None
    event_rows: bool = False
    land: bool = False


@dataclass(frozen=True)
class Probes:
    """``RecordOptions.what``: keep only these probe columns (probe names, as
    ``result[...]`` takes them); empty: the probes the circuit declares
    (``builder.add_probe`` / YAML ``probes:``)."""

    names: Sequence[str] = ()


@dataclass(frozen=True)
class RecordOptions:
    """What the run's result table holds (add-probes-and-recorders 7.5),
    passed in ``simulate(..., recorders=[...])``. ``what="all"`` (the
    default): the state rows, as every run without it. ``what=Probes([...])``:
    the result keeps one column per selected probe (``result[name]``) and
    releases the state rows; ``result.states``, every reading of an
    unselected probe and every accessor that reads the rows (``res.v``,
    ``res.i``, ``res.avg``, ``res.at``) raise :class:`UnsupportedError`
    naming ``what``: read the kept columns with ``result[name]``. Event
    rows (``right_limit_states``, ``inner_events``) and the switch mode
    record are kept. ``when=Decimate(n)``: the sampling policy (task 8.1),
    the same as ``store_every=n``."""

    what: Any = "all"
    when: Any = None


@dataclass(frozen=True)
class Decimate:
    """``RecordOptions.when``: keep every n-th row (task 8.1); the same as
    ``simulate(store_every=n)``. Fixed grid: samples 0, n, 2n, ... (uniform).
    trbdf2's accepted grid: rows 0, n, 2n, ... of the full record, its last
    row, both rows on either side of every change of the recorded switch /
    gate mask and every row a record points at, each bit-equal to the full
    run's row (the trajectory is the same; only the quadrature between kept
    rows changes); ``result.events`` is not decimated. trbdf2 decimates after
    its run: peak memory is a full run's, the returned result the kept rows."""

    n: int


@dataclass(frozen=True)
class Period:
    """``Recorder(keep='times', times=Period(T, offset))``: one row every
    ``T`` (add-probes-and-recorders 8.2), at ``offset + k*T`` for every
    integer k with the instant inside the run's ``[t_start, t_end]``. The
    same recorder as ``times=[offset + k*T ...]`` written out (bit for bit;
    ``land=True`` lands them on trbdf2, otherwise each row is interpolated
    and flagged as ``keep='times'`` does). Needs the run's ``t_end``."""

    T: float
    offset: float = 0.0

    def instants(self, t_start: float, t_end: float) -> tuple:
        T, off = float(self.T), float(self.offset)
        if not (T > 0.0 and math.isfinite(T) and math.isfinite(off)):
            raise options_error("times", f"Period: T must be positive and finite, got {self.T!r}")
        k0 = math.ceil((t_start - off) / T) - 1   # one either side: round-off
        k1 = math.floor((t_end - off) / T) + 1
        return tuple(t for t in (off + k * T for k in range(k0, k1 + 1))
                     if t_start <= t <= t_end)


def _resolve_periods(recs: "list[Recorder]", t_start: float, t_end) -> "list[Recorder]":
    """Each ``times=Period(...)`` written out for this run's window."""
    out = []
    for r in recs:
        if isinstance(r.times, Period):
            if t_end is None:
                raise options_error("times",
                    f"recorder {r.name!r}: times=Period(...) needs the run's "
                    "t_end; pass t_end to simulate()")
            r = replace(r, times=r.times.instants(t_start, float(t_end)))
        out.append(r)
    return out


def _ring_of(r: "Recorder"):
    """Attach r.stream for r's probes and return its native ring (or None)."""
    if r.stream is None:
        return None
    r.stream.attach(len(r.probes), names=list(r.probes))
    return r.stream.native_ring


_RESOLUTION = ("exact", "settled", "within_dt")


class Recording:
    """One recorder's output: named arrays.

    ``rec["v(out)"]`` / ``rec.values[...]``: kept samples at ``rec.times``.
    ``rec.event_t`` with ``rec.event_left[p]`` / ``rec.event_right[p]``:
    both limits at each event, ``rec.event_resolution`` ('exact' /
    'settled' / 'within_dt') and ``rec.event_t_right`` say how the right
    value was obtained. ``rec.windows[p]`` and
    ``rec.periods[p]``: dicts of arrays ``t0 t1 integral avg rms min t_min
    max t_max``, one entry per window / complete period.
    ``rec.feeding`` names the feeding mode: ``'in-loop'`` (fed from the
    engine's step hooks while it ran: pwl and trbdf2 through the kernel
    Simulation object) or ``'stored-arrays'`` (a pass over the stored
    result: the exact engine, routes without the object, readings that
    are not functions of the state alone).
    """

    def __init__(self, spec: Recorder, out: dict,
                 feeding: str = "stored-arrays"):
        names = list(spec.probes)
        self.spec = spec
        self.feeding = feeding
        self.probes = names
        self.n_samples = int(out["n_samples"])
        self.times = np.asarray(out["times"])
        self.interpolated = np.asarray(out["interpolated"], dtype=bool)
        self.values = {p: out["values"][:, j] for j, p in enumerate(names)}
        self.event_t = np.asarray(out["event_t"])
        # where / how each event row's right value was taken: the exact
        # engine's right limit ('exact'), trbdf2's settled post-event state
        # at the instant ('settled'), or pwl's bracket ('within_dt': the
        # right value is the end of the first step under the new mode, at
        # event_t_right, up to one dt after event_t)
        self.event_t_right = np.asarray(out.get("event_t_right",
                                                out["event_t"]))
        # one take, not a Python loop over the event rows
        self.event_resolution = np.asarray(_RESOLUTION, dtype=object)[
            np.asarray(out.get("event_resolution",
                               np.zeros(self.event_t.size, np.uint8)), dtype=np.intp)]
        self.event_left = {p: out["event_left"][:, j]
                           for j, p in enumerate(names)}
        self.event_right = {p: out["event_right"][:, j]
                            for j, p in enumerate(names)}
        w, pr = out["windows"], out["periods"]
        self.windows = {p: {f: w[f][:, j] for f in _FIELDS}
                        for j, p in enumerate(names)}
        ok = pr["complete"][:, 0] > 0 if pr["complete"].size else \
            np.zeros(0, dtype=bool)
        self.periods = {p: {f: pr[f][ok, j] for f in _FIELDS}
                        for j, p in enumerate(names)}

    def __getitem__(self, probe: str) -> np.ndarray:
        # 9.1: a Signal when the kept times are not uniform (the answer is
        # cached, a bool: the recording holds its own times, not a view)
        v = self.values[probe]
        uni = self.__dict__.get("_uniform")
        if uni is None:
            from ._result_views import grid_is_uniform
            uni = self._uniform = self.times.size < 3 or bool(
                grid_is_uniform(np.asarray(self.times, dtype=float)))
        if uni or v.shape != self.times.shape:
            return v
        from ._signal import Signal
        return Signal(v, self.times)

    def __repr__(self) -> str:
        return (f"Recording({self.spec.name!r}, probes={self.probes}, "
                f"kept={self.times.size}, events={self.event_t.size}, "
                f"windows={len(self.spec.windows)}, feeding={self.feeding!r})")


class EventRows:
    """Both limits of the whole state at every event a run reported
    (``result.events``, task 3.1; request it with
    ``Recorder(..., event_rows=True)``).

    Row ``k``: ``t[k]`` the instant; ``left_states[k]`` / ``left_masks[k]``
    the state and switch mask the step that ended there produced (the
    stored sample, the LEFT limit); ``right_states[k]`` / ``right_masks[k]``
    the state the next step starts from and the mask it runs under, taken
    at ``t_right[k]``; ``resolution[k]`` how:

    * ``'exact'`` — the exact engine's right limit at ``t`` (``t_right == t``);
    * ``'settled'`` — trbdf2's settled post-event state at ``t``, or a step
      that restarted from another state than it committed (a restart-rule
      line on pwl), or pwl's right limit at the grid point ``t`` where the
      mask or a built-in source changed (the state there re-solved under the
      new mask and the post-jump sources, capacitor voltages and inductor
      currents held): the right limit at ``t``;
    * ``'within_dt'`` — a bracket: the end of the first step solved under
      the new mask, at ``t_right`` (one step after ``t``; one stored
      interval for the rows added from the stored masks). pwl's rows where
      its right-limit solve does not apply (a nonlinear mode, a
      ``b_extra_fn``, devices with switching losses, or a solve that did
      not hold the mode) are brackets: where the change happened and the
      first state that obeys the new mode, not the right limit at ``t``.

    ``sample_index[k]``: the stored sample at ``t[k]`` (-1 when none, e.g.
    ``store_every > 1``). The masks have ``graph.num_switches`` columns, the
    states the result's state columns. Rows are in time order; an instant
    can carry two rows (a jump row and the commutation reported there).
    Under ``store_every > 1`` a mask that changes and changes back between
    two stored samples with no report has no row.
    """

    _NAMES = ("t", "t_right", "resolution", "left_states", "right_states",
              "left_masks", "right_masks", "sample_index")

    def __init__(self, t, t_right, resolution, left_states, right_states,
                 left_masks, right_masks, times):
        self.t = np.asarray(t, dtype=float)
        self.t_right = np.asarray(t_right, dtype=float)
        self.resolution = np.asarray(resolution, dtype=object)
        self.left_states = np.asarray(left_states, dtype=float)
        self.right_states = np.asarray(right_states, dtype=float)
        self.left_masks = np.asarray(left_masks, dtype=bool)
        self.right_masks = np.asarray(right_masks, dtype=bool)
        tt = np.asarray(times, dtype=float)
        self.sample_index = np.full(self.t.size, -1, dtype=np.int64)
        if tt.size:
            k = np.minimum(np.searchsorted(tt, self.t), tt.size - 1)
            self.sample_index = np.where(tt[k] == self.t, k, -1).astype(np.int64)

    def __len__(self) -> int:
        return int(self.t.size)

    def __repr__(self) -> str:
        kinds = {r: int(np.sum(self.resolution == r)) for r in _RESOLUTION}
        return f"EventRows(n={len(self)}, {kinds})"

    @classmethod
    def from_feed(cls, d: dict, w: int, nb: int, result, rl=None) -> "EventRows":
        """The internal recorder's event rows, plus a bracket over each
        stored step whose mask differs from the previous sample's where the
        feed placed no row in it (a restart-rule line through a continuity
        point: the state does not jump, so the feed sees no event).
        ``rl``: the fixed engine's right limits at grid points (rows t,
        left state + mask, right state + mask): each replaces the bracket at
        its t, or is a row of its own (a source jump with no mask change)."""
        left = np.asarray(d["event_left"], dtype=float).reshape(-1, w + nb)
        right = np.asarray(d["event_right"], dtype=float).reshape(-1, w + nb)
        t_ev = np.asarray(d["event_t"], dtype=float)
        t_r = np.asarray(d["event_t_right"], dtype=float)
        kind = np.asarray(d["event_resolution"], dtype=np.intp)
        rl = None if rl is None else np.asarray(rl, dtype=float)
        if rl is not None and rl.shape[0]:
            t_rl = rl[:, 0]
            keep = ~((kind == 2) & np.isin(t_ev, t_rl))
            n = w + nb
            left = np.vstack([left[keep], rl[:, 1:1 + n]])
            right = np.vstack([right[keep], rl[:, 1 + n:1 + 2 * n]])
            t_ev = np.concatenate([t_ev[keep], t_rl])
            t_r = np.concatenate([t_r[keep], t_rl])
            kind = np.concatenate([kind[keep], np.full(t_rl.size, 1, np.intp)])
            o = np.argsort(t_ev, kind="stable")
            left, right, t_ev, t_r, kind = left[o], right[o], t_ev[o], t_r[o], kind[o]
        times = np.asarray(result.times, dtype=float)
        sw = getattr(result, "switch_states", None)
        st = np.asarray(result.states, dtype=float)
        sw = None if sw is None else np.asarray(sw, dtype=bool)
        if (nb and sw is not None and sw.shape == (times.size, nb)
                and st.shape == (times.size, w) and times.size > 1):
            ks = np.nonzero(np.any(sw[1:] != sw[:-1], axis=1))[0] + 1
            # a feed row inside [t[k-1], t[k]] whose right mask is the step's
            # mask already places that change
            lo = np.searchsorted(t_ev, times[ks - 1], side="left")
            hi = np.searchsorted(t_ev, times[ks], side="right")
            rmask = right[:, w:] > 0.5
            ks = np.array([k for k, a, b in zip(ks, lo, hi)
                           if not any(np.array_equal(rmask[j], sw[k]) for j in range(a, b))],
                          dtype=np.int64)
            if ks.size:
                left = np.vstack([left, np.hstack([st[ks - 1], sw[ks - 1]])])
                right = np.vstack([right, np.hstack([st[ks], sw[ks]])])
                t_ev = np.concatenate([t_ev, times[ks - 1]])
                t_r = np.concatenate([t_r, times[ks]])
                kind = np.concatenate([kind, np.full(ks.size, 2, np.intp)])
                o = np.argsort(t_ev, kind="stable")
                left, right, t_ev, t_r, kind = left[o], right[o], t_ev[o], t_r[o], kind[o]
        # the variable-step engines' in-loop event row carries a probe value;
        # where the run stored the right limit at that instant under the same
        # mask, that limit is the row's right state (pwl's rows already equal it)
        rli = getattr(result, "right_limit_index", None)
        if rli is not None and len(rli) and st.ndim == 2 and t_ev.size:
            rli = np.asarray(rli, dtype=np.int64)
            t_rl = times[rli]
            rs = np.asarray(result.right_limit_states, dtype=float).reshape(rli.size, w)
            rm = np.asarray(result.right_limit_switch_states, dtype=bool).reshape(rli.size, -1)
            j = np.minimum(np.searchsorted(t_rl, t_ev), rli.size - 1)
            hit = (t_rl[j] == t_ev) & (t_r == t_ev) & (rm.shape[1] == nb)
            if nb and hit.any():
                hit &= np.all(rm[j] == (right[:, w:] > 0.5), axis=1)
            if hit.any():
                right = right.copy()   # never write into the feed's buffer
                right[hit, :w] = rs[j[hit]]
        res = np.asarray(_RESOLUTION, dtype=object)[kind]
        return cls(t_ev, t_r, res, left[:, :w], right[:, :w],
                   left[:, w:] > 0.5, right[:, w:] > 0.5, times)

    @classmethod
    def from_result(cls, res, why: str) -> "EventRows":
        """The exact engine's stored right limits; any other engine's run
        that was not fed in the loop is refused (no partial table)."""
        eng = getattr(res, "engine_used", None)
        if eng != "dsed":
            raise unsupported(
                eng or "any", "event_rows",
                "Recorder(event_rows=True): the run could not be fed in the "
                f"loop ({why}), so its event rows are not known")
        t = np.asarray(res.times, dtype=float)
        st = np.asarray(res.states, dtype=float)
        idx = np.asarray(getattr(res, "right_limit_index", None)
                         if getattr(res, "right_limit_index", None) is not None
                         else [], dtype=np.int64)
        w = st.shape[1] if st.ndim == 2 else 0
        right = np.asarray(res.right_limit_states, dtype=float).reshape(-1, w) \
            if idx.size else np.zeros((0, w))
        sw = getattr(res, "switch_states", None)
        rsw = getattr(res, "right_limit_switch_states", None)
        nb = np.asarray(sw).shape[1] if sw is not None and np.asarray(sw).ndim == 2 else 0
        lm = np.asarray(sw, dtype=bool)[idx] if nb else np.zeros((idx.size, 0), bool)
        rm = (np.asarray(rsw, dtype=bool).reshape(-1, nb) if rsw is not None and nb
              else np.zeros((idx.size, nb), bool))
        return cls(t[idx], t[idx], np.full(idx.size, "exact", dtype=object),
                   st[idx], right, lm, rm, t)


def _normalise(recorders) -> "list[Recorder]":
    if isinstance(recorders, (Recorder, dict)):
        recorders = [recorders]
    out = []
    for r in recorders:
        if isinstance(r, dict):
            r = Recorder(**r)
        if not isinstance(r, Recorder):
            raise TypeError(
                f"recorders: expected pulsim.Recorder or dict, got "
                f"{type(r).__name__}")
        out.append(r)
    names = [r.name for r in out]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"recorders: duplicate names {sorted(dup)}")
    return out


# Kinds whose i() is exact on a stored sample (a state column, or the
# device law under the stored switch state), and whose current runs from
# the add_* call's first terminal to its second THROUGH the device, so
# p() = v(from, to) * i() is the power it absorbs. Verified by
# test_recorders.py (a source's p() is minus its loads').
_P_KINDS = frozenset({
    "resistor", "inductor", "diode", "switch", "shockley_diode",
    "voltage_source", "pwm_voltage_source", "sine_voltage_source",
    "pulse_voltage_source", "transmission_line"})
# Readings of these kinds exist only IN THE LOOP (item 1, DECISIONS 20):
# the committed companion current of a capacitor (KCL-consistent), a Newton
# law at the committed state, a VCVS's current column. A stored result has
# no such reading (a capacitor's would be the derivative of its voltage),
# so the stored-array pass refuses them by name.
_LOOP_ONLY = frozenset({
    "capacitor", "nonlinear_capacitor", "mosfet_level1", "igbt_level1",
    "nonlinear_diode", "lauritzen_diode", "vcvs", "saturable_inductor",
    "excess_loss"})
_LOOP_ONLY_WHY = (
    "is read at the committed step only when the recorders are fed in the "
    "loop (pwl / trbdf2 through the Simulation object); a stored result has "
    "no such reading")


def _descriptor(builder, name: str):
    """The components() entry of device ``name``, or None."""
    try:
        alias = builder._resolve_alias(name) if hasattr(
            builder, "_resolve_alias") else None
        if alias is not None and alias[0] == "branch":
            name = alias[1]
        b_id = int(builder.branch_index_of(name))
        for d in builder.components():
            if int(d.get("branch_id", -1)) == b_id:
                return d
    except Exception:  # noqa: BLE001 - unknown name: res.i names it
        return None
    return None


def _check_device_atoms(builder, r: "Recorder", p: str, atoms,
                        engine=None) -> None:
    if builder is None or not hasattr(builder, "components"):
        return
    for a in atoms:
        if a[0] not in "ip":
            continue
        d = _descriptor(builder, a[2:-1])
        if d is None:
            continue
        kind = d.get("kind", "?")
        if kind in _LOOP_ONLY and engine in ("exact", "dsed"):
            raise unsupported(
                str(engine), "recorders",
                f"recorder {r.name!r}, probe {p!r}: {a} of a {kind} "
                f"{_LOOP_ONLY_WHY}; engine={engine!r} is fed from its "
                "stored arrays", device=a[2:-1], kind=kind)
        if a[0] == "p" and kind not in _P_KINDS and kind not in _LOOP_ONLY:
            raise ValueError(
                f"recorder {r.name!r}, probe {p!r}: {a} of a {kind} is not "
                "a two-terminal power this pass knows the sign of; write "
                "it as v(a,b)*i(device)")


def _refuse(kw: dict, recs: "list[Recorder]", t_start: float,
            t_end: float, tail: "float | None" = None) -> None:
    """``tail``: a reading of a stored result (res.avg ...): a window must also end
    by ``t_end`` (``_window`` has already read an end less than ``tail`` past it, a
    pwl run's one dt, as ``t_end``); a run's recorder window may end after it
    (reported open)."""
    from . import _pulsim
    for r in recs:
        if r.keep not in ("every", "decimate", "none", "times"):
            raise ValueError(
                f"recorder {r.name!r}: keep must be 'every', 'decimate', "
                f"'none' or 'times', got {r.keep!r}")
        ts = np.asarray(r.times, dtype=float).reshape(-1)
        if (r.keep == "times") != (ts.size > 0) or (r.land and r.keep != "times"):
            raise ValueError(
                f"recorder {r.name!r}: keep='times' and a non-empty times= "
                "go together (land=True lands those times)")
        if ts.size and not (np.all(np.isfinite(ts)) and np.all(np.diff(ts) > 0)
                            and t_start <= ts[0] and ts[-1] <= t_end):
            raise ValueError(
                f"recorder {r.name!r}: times must be finite, strictly "
                f"increasing and inside [{t_start!r}, {t_end!r}]")
        if int(r.every) < 1:
            raise ValueError(f"recorder {r.name!r}: every must be >= 1")
        if not r.probes and not r.event_rows:
            raise ValueError(f"recorder {r.name!r}: no probes")
        for p in r.probes:
            try:
                atoms = _pulsim._probe_atoms(p)
            except ValueError as e:
                raise ValueError(f"recorder {r.name!r}: {e}") from None
            _check_device_atoms(
                getattr(kw.get("builder"), "builder", kw.get("builder")),
                r, p, atoms, kw.get("engine"))
        for k, (a, b) in enumerate(r.windows):
            # a window may end after t_end: it is reported open (NaN) and a
            # run resumed from final_snapshot continues it (task 0b.7)
            if not (t_start <= a < b and a < t_end and (tail is None or b <= t_end)):
                raise ValueError(
                    f"recorder {r.name!r}: windows[{k}] = ({a!r}, {b!r}) "
                    f"must satisfy t_start <= t0 < t1 and t0 < t_end "
                    + ("" if tail is None else "and t1 <= t_end " if not tail else
                       f"and t1 < t_end + one step ({tail!r} s) ")
                    + f"([{t_start!r}, {t_end!r}])")
        if r.period is not None and not (np.isfinite(r.period)
                                         and r.period > 0):
            raise ValueError(
                f"recorder {r.name!r}: period must be > 0, got {r.period!r}")
        if not np.isfinite(r.offset):
            raise ValueError(
                f"recorder {r.name!r}: offset must be finite, got "
                f"{r.offset!r}")


def _reading(res, atom: str) -> np.ndarray:
    kind, arg = atom[0], atom[2:-1]
    if kind == "v":
        parts = arg.split(",")
        if len(parts) == 1:
            return np.asarray(res.v(parts[0]), dtype=float)
        if len(parts) == 2:
            return (np.asarray(res.v(parts[0]), dtype=float)
                    - np.asarray(res.v(parts[1]), dtype=float))
        raise ValueError(f"reading {atom!r}: v() takes one or two nodes")
    builder = getattr(res, "_builder", None)
    d = None if builder is None or kind not in "ip" else _descriptor(builder, arg)
    if d is not None and d.get("kind") in _LOOP_ONLY:
        raise unsupported("stored-arrays", "recorders",
                          f"reading {atom!r} of a {d.get('kind')} {_LOOP_ONLY_WHY}",
                          device=arg, kind=str(d.get("kind")))
    if kind == "i":
        return np.asarray(res.i(arg), dtype=float)
    if kind == "u":   # the voltage across a device: p()'s other factor (_product_pass)
        from ._result_views import node_voltage_trace, states_as_array
        st = states_as_array(res)
        f, to = (int(n) for n in _descriptor(builder, arg)["nodes"][:2])
        return node_voltage_trace(st, f) - node_voltage_trace(st, to)
    if kind == "p":
        if d is None or d.get("kind") not in _P_KINDS:
            raise ValueError(
                f"reading {atom!r}: power of a "
                f"{None if d is None else d.get('kind')!r} is not available; "
                "write it as v(a,b)*i(device)")
        from ._result_views import node_voltage_trace, states_as_array
        st = states_as_array(res)
        f, to = (int(n) for n in d["nodes"][:2])
        v = node_voltage_trace(st, f) - node_voltage_trace(st, to)
        return v * np.asarray(res.i(arg), dtype=float)
    raise ValueError(f"reading {atom!r} is not supported")


def record_result(res, recs: "list[Recorder]", stream: bool = True,
                  flips: bool = False, dumps: bool = True, sq: bool = True) -> dict:
    """Run the kernel recorders over a finished result. ``flips``: a
    ``pwl`` step that flips a mask without the restart rule is integrated
    as its midpoint jump (:func:`_flip_pass`; ``res.avg`` / ``res.rms`` /
    ``res.integral``). Off for the stored-array recorder pass, which
    matches the in-loop feed (it integrates the line there). ``dumps``
    False keeps a held diode's pre-dump right limit (``flips`` only). ``sq`` False:
    the caller reads no ``rms`` (engine='dsed' skips the exact mean square of p());
    ``"rms"``: the caller reads only ``rms``."""
    from . import _pulsim
    from ._result_views import with_inner_events, with_right_limits

    # the events inside a stored step (the fixed engine's split under the
    # restart rule) as rows, as the in-loop feed takes them
    res = with_inner_events(res)
    atoms: list[str] = []
    for r in recs:
        for p in r.probes:
            for a in _pulsim._probe_atoms(p):
                if a not in atoms:
                    atoms.append(a)
    # a product of two readings (p(X) = u(X) * i(X), or a probe that is not one bare reading)
    # over windows: its factors' lines, integrated exactly (_product_pass)
    n_real, pf = len(atoms), []
    if (flips and getattr(res, "interval_means", None) is None
            and all(r.windows and not r.period and r.keep == "none" for r in recs)
            and any(_BARE_ATOM.match(p) is None for r in recs for p in r.probes)):
        for j, a in enumerate(atoms[:n_real]):
            if a[0] == "p":
                for h in ("u" + a[1:], "i" + a[1:]):
                    if h not in atoms:
                        atoms.append(h)
                pf.append((j, atoms.index("u" + a[1:]), atoms.index("i" + a[1:])))
        pf = pf or True
    t = np.asarray(res.times, dtype=float)
    idx = getattr(res, "right_limit_index", None)
    idx = np.zeros(0, dtype=np.int64) if idx is None else \
        np.asarray(idx, dtype=np.int64)
    if idx.size:
        # the exact engine's right limits: evaluate every reading on the
        # trace with the right-limit rows inserted, then split the rows
        if np.any(np.diff(idx) <= 0):
            raise ValueError("result.right_limit_index is not increasing")
        if getattr(res, "right_limit_states", None) is None:
            raise ValueError("result has right_limit_index but no "
                             "right_limit_states: the right limits are "
                             "missing")
        wr = with_right_limits(res)
        pos = idx + 1 + np.arange(idx.size)
        keep = np.ones(t.size + idx.size, dtype=bool)
        keep[pos] = False
        cols = [_reading(wr, a) for a in atoms]
        full = np.column_stack(cols) if cols else np.zeros((keep.size, 0))
        left, right = full[keep], full[pos]
    else:
        cols = [_reading(res, a) for a in atoms]
        left = np.column_stack(cols) if cols else np.zeros((t.size, 0))
        right = np.zeros((0, len(atoms)))
    q = qm = None
    if any(r.windows or r.period for r in recs):
        q = _quadrature_pass(res, atoms, t)
        stage_rows = None
        if q is not None:
            stage_rows = q[3]
            q = (t, *q[:3])
        elif flips and not idx.size:
            q = _flip_pass(res, t, left)
        if flips and dumps and idx.size:
            from ._diode_state import dump_right_limits
            kr = dump_right_limits(res, idx)
            if kr is not None:   # integrals skip a held diode's pre-dump limit; peaks keep it
                if q is None:
                    q = (t, left, [int(k) for k in idx], right)
                ev = np.asarray(q[2], dtype=np.int64)
                ok = ~np.isin(ev, idx[~kr])
                q = (q[0], np.ascontiguousarray(q[1]), [int(k) for k in ev[ok]],
                     np.ascontiguousarray(q[3][ok]))
        # the engine's interval means (esdirk43, exact), over the lines above:
        # integral, avg and rms (_mean_pass's quadratic)
        if flips:
            qa = q if q is not None else (t, left, idx, right)
            nogrid = getattr(res, "_sq_nogrid", False)
            # wave 65: windows alone (res.avg / rms / integral): only the row intervals
            # they overlap are read (each interval's pieces are its own)
            span = (min(a for r in recs for a, _ in r.windows),
                    max(b for r in recs for _, b in r.windows)) if all(
                r.windows and not r.period and r.keep == "none" for r in recs) else None
            # dsed without a grid option (wave 60): rms from the exact flow, integral / avg
            # from the pass that reads i() / v() as before (bit for bit); only one of them
            # asked (sq False / "rms"): that pass only
            qm = None if nogrid and not sq else _mean_pass(res, atoms, *qa, sq=bool(sq), span=span)
            if nogrid and sq != "rms":
                q0 = _mean_pass(res, atoms, *qa, exact_affine=False, sq=bool(sq), span=span)
                qm = q0 if not sq else (qm, q0) if qm is not None else None
            if pf and qm is None:
                mode = None   # an interval whose two rows are in different modes, no right limit
                if qa[0].size == t.size:
                    from ._result_views import recorded_switch_states
                    sw = recorded_switch_states(res)[0]
                    if sw is not None and sw.shape[0] == t.size and sw.shape[1]:
                        mode = np.append(np.any(sw[:-1] != sw[1:], axis=1), False)
                        mode[np.asarray(qa[2], dtype=np.int64)] = False
                if stage_rows is not None and qa[0].size == t.size:
                    # a step from a Newton device's stage-combination start: p() its line
                    mode = np.zeros(t.size, dtype=bool) if mode is None else mode
                    mode[stage_rows] = True
                q = _product_pass(*qa, [] if pf is True else pf,
                                  sorted({x for r in recs for w in r.windows for x in w}), mode)
    out = {}
    for r in recs:
        head = (list(r.probes), r.keep, int(r.every),
                [(float(a), float(b)) for a, b in r.windows],
                float(r.period or 0.0), float(r.offset), atoms)
        args = (*head, t)
        times = [float(x) for x in np.asarray(r.times, dtype=float).reshape(-1)]
        d = _pulsim._record_pass(
            *args, np.ascontiguousarray(left), [int(k) for k in idx],
            np.ascontiguousarray(right), times, _ring_of(r) if stream else None)
        if q is not None:
            # integral-type fields from the restart rule's quadrature starts
            # (the in-loop Integrals feed) or the flip steps' midpoint jumps;
            # samples stay the states'
            dq = _feed_q(head, q, times)
            for kind in ("windows", "periods"):
                for f in ("integral", "avg", "rms"):
                    d[kind][f] = dq[kind][f]
        if qm is not None:
            two = isinstance(qm[0], tuple)
            dm = _pulsim._record_pass(*head, *(qm[0] if two else qm), times, None)
            dm0 = (_pulsim._record_pass(*head, *qm[1], times, None) if two and qm[1] is not None
                   else None)
            for kind in ("windows", "periods"):
                for f in ("integral", "avg", "rms"):
                    d[kind][f] = (dm0 if dm0 is not None and f != "rms" else dm)[kind][f]
        out[r.name] = _checked(r, d, t[0], t[-1], "stored-arrays")
    return out


_BARE_ATOM = re.compile(r"^\s*[vi]\(\s*[^()]+?\s*\)\s*$")


def _product_pass(t, left, idx, right, pf, bounds, mode=None):
    """``(times, left, event_rows, right)`` that integrate a PRODUCT of readings exactly.
    Between two stored rows every reading is a line (from the right limit where one is
    stored), so a product of two is a parabola; the line through the product's samples is
    off by ``-h/6 * dv * di`` per step (``p(Q1)`` of a pulsed buck at dt 1e-7: +2.35e-5).
    Each interval (cut at the window bounds ``bounds``) is held at its 3-point
    Gauss-Legendre values over pieces of 5/18, 8/18, 5/18: exact for ``integral`` / ``avg``
    / ``rms`` of any polynomial of the lines up to degree 5 (a product of two and its
    square). ``pf``: ``(p column, u column, i column)`` per ``p(X)`` reading, which is the
    product of its two factors' lines (Simpson's rule on the ends and the midpoint the lines
    imply). ``mode``: per row, True when the interval that starts there ends in another
    switch / diode mode with no right limit stored (trbdf2's 1 ps gate-edge interval: the two
    factors' lines cross a mode change there, and their product booked 1/6 * dV * dI * 1 ps
    per edge, +1.5e-5 on a buck): ``p(X)`` keeps the line of its samples on it. Rows outside
    the windows are left out.
    shortcut: the in-loop Recorder feed keeps the product's line; upgrade it in
    record/loop_feed.hpp when an in-loop p() window must match res.avg to better than O(h^2)."""
    idx = np.asarray(idx, dtype=np.int64)
    k = np.flatnonzero(np.diff(t) > 0)
    k = k[(t[k + 1] > bounds[0]) & (t[k] < bounds[-1])]
    if not k.size:
        return (t, left, idx, right)
    ta, tb = t[k], t[k + 1]
    seg, s0, s1 = np.arange(k.size), np.zeros(k.size), np.ones(k.size)
    for c in bounds:   # a window bound inside an interval cuts it: each part is exact
        j = int(np.searchsorted(tb, c, side="left"))
        if j < k.size and ta[j] < c < tb[j]:
            sc = (c - ta[j]) / (tb[j] - ta[j])
            m = int(np.flatnonzero((seg == j) & (s0 < sc) & (sc < s1))[0]) if np.any(
                (seg == j) & (s0 < sc) & (sc < s1)) else -1
            if m >= 0:
                seg, s0, s1 = np.append(seg, j), np.append(s0, sc), np.append(s1, s1[m])
                s1[m] = sc
    o = np.lexsort((s0, seg))
    seg, s0, s1 = seg[o], s0[o], s1[o]
    del o
    # the segments' rows are built a chunk at a time and fed as they come (_feed_q): a
    # 400k-row buck took 457 MB for 155 MB with the whole expansion held (wave 64a-9)
    ridx = np.full(t.size, -1, dtype=np.int64)
    ridx[idx] = np.arange(idx.size)
    n = seg.size
    t_last = tb[seg[-1]] if s1[-1] == 1.0 else ta[seg[-1]] + s1[-1] * (tb - ta)[seg[-1]]

    def chunks():
        carry = None   # the previous chunk's last piece end, seen from the left
        for c0 in range(0, n, _CHUNK):
            sg = seg[c0:c0 + _CHUNK]
            ks = k[sg]
            y0 = left[ks]
            m = ridx[ks]
            if idx.size and np.any(m >= 0):
                y0[m >= 0] = right[m[m >= 0]]
            dy = left[ks + 1] - y0
            sa, sb = s0[c0:c0 + _CHUNK], s1[c0:c0 + _CHUNK]
            h = tb[sg] - ta[sg]
            w = (sb - sa)[:, None]
            line = np.zeros(sg.size, dtype=bool) if mode is None else mode[ks]
            # the two lines' product must keep the sign the device's power has at both
            # ends: where it takes the other one in between, the device changed mode inside
            # the interval (a Shockley diode that turns off in the step: 0.83 V, 0.38 A ->
            # -12.8 V, -1e-12 A booked -3.5e-8 J for +5.4e-9 J), and p(X) keeps its
            # samples' line there
            y1 = y0 + dy
            pfs = []
            for jp, ju, ji in pf:
                u0, i0, du, di = y0[:, ju], y0[:, ji], dy[:, ju], dy[:, ji]
                with np.errstate(divide="ignore", invalid="ignore"):
                    sv = -0.5 * (u0 / du + i0 / di)        # the product parabola's vertex
                    qv = (u0 + du * sv) * (i0 + di * sv)
                p0, p1 = u0 * i0, y1[:, ju] * y1[:, ji]
                flip = (np.isfinite(sv) & (sv > 0) & (sv < 1) & (qv * p0 <= 0) & (qv * p1 <= 0)
                        & (np.abs(qv) > 1e-9 * np.maximum(np.abs(p0), np.abs(p1))))
                pfs.append((jp, ju, ji, ~flip))

            def at(g, held=True):   # every reading at fraction g of its segment
                y = y0 + dy * (sa[:, None] + g * w)
                if held:
                    for jp, ju, ji, ok in pfs:
                        y[ok, jp] = y[ok, ju] * y[ok, ji]
                return y

            g = [at(x) for x in _GL_S]            # held pieces: the value at the piece's Gauss node
            e = list(g)                           # each piece's value at its end, seen from the left
            if line.any():                        # a mode-change interval: the samples' line
                b0, b1 = at(0.0, False)[line], at(1.0, False)[line]
                for j in range(3):
                    g[j][line], e[j][line] = b0, b0 if j < 2 else b1
            nc = sg.size
            tt = np.empty(3 * nc)
            t0 = ta[sg] + sa * h
            tt[0::3], tt[1::3], tt[2::3] = t0, t0 + _GL_B[0] * w[:, 0] * h, t0 + _GL_B[1] * w[:, 0] * h
            rr = np.empty((3 * nc, left.shape[1]))
            ll = np.empty_like(rr)
            rr[0::3], rr[1::3], rr[2::3] = g[0], g[1], g[2]
            ll[0] = g[0][0] if carry is None else carry
            ll[1::3], ll[2::3], ll[3::3] = e[0], e[1], e[2][:-1]
            carry = e[2][-1].copy()
            del g, e
            if line.any():                        # ... as ONE piece: its two inner rows are left out
                keep = np.ones(3 * nc, dtype=bool)
                keep[1::3], keep[2::3] = ~line, ~line
                tt, ll, rr = tt[keep], ll[keep], rr[keep]
            yield tt, ll, np.arange(tt.size), rr
        yield (np.array([t_last]), carry[None, :], np.zeros(1, dtype=np.int64), carry[None, :])

    return _Chunks(chunks, 3 * n + 1, float(t_last))


_CHUNK = 1 << 15   # segments per chunk of a product pass (3 rows each)


class _Chunks:
    """A product pass's rows, made a chunk at a time (``make()`` yields ``(times, left,
    event_rows, right)`` per chunk); ``_feed_q`` feeds them to one recorder in order."""
    __slots__ = ("make", "n", "t_last")

    def __init__(self, make, n, t_last):
        self.make, self.n, self.t_last = make, n, t_last


def _feed_q(head, q, times):
    """``_record_pass`` over ``q``: a ``(times, left, event_rows, right)`` tuple, or the
    chunks of a product pass (one ``_TablePass``: the fields of one pass, bit for bit)."""
    from . import _pulsim
    if isinstance(q, _Chunks):
        tp = _pulsim._TablePass(*head, q.n, q.t_last)
        for tt, ll, er, rr in q.make():
            tp.feed(np.ascontiguousarray(tt), np.ascontiguousarray(ll), er,
                    np.ascontiguousarray(rr))
        return tp.finish()
    return _pulsim._record_pass(*head, *q, times, None)


def _flip_pass(res, t, left):
    """``(times, left, event_rows, right)`` for the integral-type fields of
    a fixed-step (``pwl``) result without the restart rule (no right limit,
    no quadrature start): each step whose end row carries another switch /
    diode mask than its start row is integrated as its trapezoidal rule
    takes it, half under each mask, i.e. a jump from the start value to the
    end value at the step's midpoint. The mean is the line's; ``∫y² dt`` is
    ``h(a² + c²)/2`` where the line read a switch's pulsed RMS current low
    by ``I²h/3`` per pulse (as ``device_loss_summary``'s flip steps). A
    window bound inside a flip step cuts that jump; the summary interpolates
    ``i²`` there instead (neither is the exact edge, which the rule stores).
    None when there is no such step."""
    from ._result_views import recorded_switch_states, recorded_unsolved
    if getattr(res, "engine_used", None) != "pwl":
        return None
    sw, _ = recorded_switch_states(res)
    if sw is None or sw.shape[1] == 0:
        return None
    flip = np.any(sw[:-1] != sw[1:], axis=1) & ~recorded_unsolved(res, t.size)[:-1]
    k = np.flatnonzero(flip) + 1   # end row of each flip step
    if not k.size:
        return None
    t2 = np.insert(t, k, 0.5 * (t[k - 1] + t[k]))
    left2 = np.insert(left, k, left[k - 1], axis=0)
    return (t2, np.ascontiguousarray(left2), [int(j) for j in k + np.arange(k.size)],
            np.ascontiguousarray(left[k]))


# readings that are affine in the state row under the row's mask (a mean
# row reads their mean); others (p(), a nonlinear device) keep the line
_MEAN_KINDS = frozenset({
    "resistor", "inductor", "diode", "switch", "voltage_source",
    "pwm_voltage_source", "sine_voltage_source", "pulse_voltage_source"})


# 3-point Gauss-Legendre on [0, 1]: nodes, and the piece boundaries their weights make
_GL_S = (0.5 - 0.15 ** 0.5, 0.5, 0.5 + 0.15 ** 0.5)
_GL_B = (5.0 / 18.0, 13.0 / 18.0)


def _mean_pass(res, atoms, t, left, idx, right, exact_affine=True, sq=True, span=None):
    """``(times, left, event_rows, right)`` for the integral-type fields of
    a result that stores interval means (``res.interval_means``: esdirk43's
    stage quadrature, the exact engine's closed form): on each interval
    ``[t0, t1]`` between two adjacent stored rows that has one, a reading
    affine in the state is the quadratic ``q`` through its start value
    ``y0`` (the right limit where one is stored), its end value ``y1`` and
    the mean row's reading ``ybar`` (q(s) = y0 + b s + c s^2, b = 6 ybar -
    4 y0 - 2 y1, c = 3 y0 + 3 y1 - 6 ybar), held at its 3-point
    Gauss-Legendre values over pieces of 5/18, 8/18, 5/18 of the interval.
    The pieces integrate ``q`` and ``q * q'`` exactly (degree <= 5), so
    ``integral`` / ``avg`` read ``ybar`` and ``rms`` (a probe's square or a
    product of two readings) reads the quadratic: its interpolation error
    is O(h^3) with zero mean, so a square's mean is off by O(h^4) (that of
    ``ybar``) where the line's is O(h^2). A reading that is not affine in
    the state (``p()``, a nonlinear device) keeps its line; a window bound
    inside such an interval cuts its pieces. None (or False) when nothing
    applies."""
    import warnings
    from ._result_views import _ResultView, states_as_array
    im = getattr(res, "interval_means", None)
    if im is None or not atoms or t.size < 2:
        return None
    idx = np.asarray(idx, dtype=np.int64)
    t0 = np.asarray(im["t0"], dtype=float)
    t1 = np.asarray(im["t1"], dtype=float)
    ms = np.asarray(im["states"], dtype=float)
    st = states_as_array(res)
    if ms.ndim != 2 or st.ndim != 2 or ms.shape[1] != st.shape[1]:
        return None
    # wave 65: rows of ms picked by one index chain, copied once and only for an affine
    # reading (four copies of a 55 MB mean-state array per reading at 599k rows)
    r = np.searchsorted(t, t1)
    sel = np.flatnonzero((r > 0) & (r < t.size))
    r = r[sel]
    ok = (t[r] == t1[sel]) & (t[r - 1] == t0[sel])
    r, sel = r[ok], sel[ok]
    if r.size:   # one mean per interval (a row stored twice keeps its first)
        r, first = np.unique(r, return_index=True)
        sel = sel[first]
    if span is not None:   # ``span`` (a, b): only the intervals that touch it (an interval
        # ending on a sets that row's left value: leaving it out moved a near-zero
        # one-interval window 1.9e-9 relative, 1e-15 of the signal's scale)
        ok = (t[r] >= span[0]) & (t[r - 1] <= span[1])
        r, sel = r[ok], sel[ok]
    ta, tb, h = t[r - 1], t[r], t[r] - t[r - 1]
    tp = (ta + _GL_B[0] * h, ta + _GL_B[1] * h)
    ok = (tp[0] > ta) & (tp[1] > tp[0]) & (tb > tp[1])
    r, sel, h = r[ok], sel[ok], h[ok]
    tp = (tp[0][ok], tp[1][ok])
    builder = getattr(res, "_builder", None)
    affine = np.array([a[0] == "v" or (a[0] == "i" and builder is not None and (
        _descriptor(builder, a[2:-1]) or {}).get("kind") in _MEAN_KINDS) for a in atoms])
    from ._dsed_dispatch import exact_moments, exact_pieces   # dsed grid runs only
    ex = exact_moments(res, atoms, affine, t, r, st, exact_affine, sq) if r.size else None
    if not r.size or not (affine.any() or (ex is not None and np.isfinite(ex[0]).any())):
        return None
    ybar = np.zeros((r.size, len(atoms)))
    if affine.any():   # p() alone needs no mean rows (a full states copy)
        mst = np.array(st, dtype=float, copy=True)
        mst[r] = ms[sel]
        mv = _ResultView(res)
        mv.states = mst
        with warnings.catch_warnings():   # not states: the sample pass checked those
            warnings.simplefilter("ignore")
            for j, (a, f) in enumerate(zip(atoms, affine)):
                if f:
                    ybar[:, j] = _reading(mv, a)[r]
        del mst, mv
    del ms
    # every row's right value: its stored right limit, else its left
    rv = left.copy()
    if idx.size:
        rv[idx] = right
    y0, y1 = rv[r - 1], left[r]
    bq, cq = 6.0 * ybar - 4.0 * y0 - 2.0 * y1, 3.0 * y0 + 3.0 * y1 - 6.0 * ybar
    q = [np.where(affine, y0 + bq * s + cq * s * s, 0.0) for s in _GL_S]
    line = [y0 + (y1 - y0) * s for s in _GL_B]   # p(), nonlinear devices: no jump
    if ex is not None:
        q, line, affine = exact_pieces(ex, q, line, affine, y0, y1)
    newl, newr = left.copy(), rv.copy()
    newl[r] = np.where(affine, q[2], y1)
    newr[r - 1] = np.where(affine, q[0], y0)
    n, k = t.size, r.size
    # the two piece boundaries of interval r go in before row r
    pos = np.concatenate([r, r]) + np.concatenate([np.arange(k), np.arange(k)]) * 2 \
        + np.repeat([0, 1], k)
    rows = np.arange(n) + 2 * np.searchsorted(r, np.arange(n), side="right")
    tt = np.empty(n + 2 * k)
    tt[rows], tt[pos] = t, np.concatenate(tp)
    ll = np.empty((n + 2 * k, left.shape[1]))
    rr = np.empty_like(ll)
    ll[rows], rr[rows] = newl, newr
    ll[pos] = np.concatenate([np.where(affine, q[0], line[0]), np.where(affine, q[1], line[1])])
    rr[pos] = np.concatenate([np.where(affine, q[1], line[0]), np.where(affine, q[2], line[1])])
    ev = np.zeros(n + 2 * k, dtype=bool)
    ev[pos] = True
    ev[rows[idx]] = True
    ev[rows[r - 1]] = True
    ev[rows[r]] = True
    er = np.flatnonzero(ev)   # an int64 array: a list of 2.4M Python ints was 86 MB
    return (tt, np.ascontiguousarray(ll), er, np.ascontiguousarray(rr[er]))


def _quadrature_pass(res, atoms, t):
    """``(left, event_rows, right)`` for a pass whose steps start from the
    restart rule's quadrature starts where the result stores one
    (``_result_views.quadrature_overlay``), else as the sample pass;
    None when it stores none."""
    import warnings
    from ._result_views import quadrature_limits_view, with_right_limits
    qv = quadrature_limits_view(res, t.size)
    if qv is None:
        return None
    qi = qv.right_limit_index
    wr = with_right_limits(qv)
    pos = qv.right_limit_index + 1 + np.arange(qi.size)
    keep = np.ones(t.size + qi.size, dtype=bool)
    keep[pos] = False
    with warnings.catch_warnings():   # not states: the sample pass checked those
        warnings.simplefilter("ignore")
        cols = [_reading(wr, a) for a in atoms]
    full = np.column_stack(cols) if cols else np.zeros((keep.size, 0))
    left, right = np.ascontiguousarray(full[keep]), np.ascontiguousarray(full[pos])
    qi = np.asarray(qi, dtype=np.int64)
    stage = _newton_stage_values(res, atoms, t.size, qi, right)
    # a stage-valued start is the step's own quadrature: never bounded (an inrush shorter
    # than the step reads ~0 at both ends, and the bound lost the whole step: -100 %)
    free = qi if stage is None else qi[~np.isin(qi, stage)]
    sub = np.searchsorted(qi, free)
    rb = right[sub]
    _bound_newton_starts(res, atoms, left, free, rb)
    right[sub] = rb
    return left, [int(k) for k in qv.right_limit_index], right, stage


def _newton_stage_values(res, atoms, n, qi, right):
    """At each line start that is a stage combination, a static Newton device's ``i(X)`` /
    ``p(X)`` from its stage values (``_result_views.newton_stage_starts``), in place in
    ``right`` (rows ``qi``). Returns those start rows (the product pass keeps ``p``'s line
    on their steps: the lines of its factors would multiply a combined current by the
    voltage AT the combination), or None."""
    from ._result_views import newton_stage_starts
    builder = getattr(res, "_builder", None)
    if builder is None or not qi.size:
        return None
    done = []
    for d in {a[2:-1].strip() for a in atoms if a[0] in "ip"}:
        desc = _descriptor(builder, d) or {}
        if desc.get("kind") not in _NEWTON_KINDS or "branch_id" not in desc:
            continue
        got = newton_stage_starts(res, n, builder, int(desc["branch_id"]))
        if got is None:
            continue
        rows, i_s, p_s = got
        k = np.searchsorted(qi, rows)
        ok = (k < qi.size) & (qi[np.minimum(k, qi.size - 1)] == rows)
        for c, a in enumerate(atoms):
            if a[0] in "ip" and a[2:-1].strip() == d:
                right[k[ok], c] = (i_s if a[0] == "i" else p_s)[ok]
        done.append(rows[ok])
    return np.unique(np.concatenate(done)) if done else None


_NEWTON_KINDS = frozenset({"shockley_diode", "lauritzen_diode", "mosfet_level1", "igbt_level1"})


def _bound_newton_starts(res, atoms, left, rows, right, factor: float = 4.0) -> None:
    """A step's quadrature start is the state that makes a LINE integrate the step exactly:
    right for a reading that is affine in the states. A Newton law (a Shockley diode's
    exponential) evaluated AT it is a reading of no state the circuit was in when the mode
    changed inside the step: ll13's freewheel diode turning off inside a restart step read
    v_D = 1.42 V -> 1.7e8 A (avg p 4.5e6 W; oracle 0.0137 W). Such a start reading of
    ``i(X)`` / ``p(X)``, more than ``factor`` times the larger of the step's two end
    readings, is bounded by them (in place), and with it the device's other readings on
    that row (its voltage, the other factor of p). A start within that band is a right
    limit the law reads well and is kept: bounding every start read the same case 11 % low.
    A start that is a stage combination reads the stage values instead (_newton_stage_values,
    as the in-loop feed does) and is not passed here."""
    builder = getattr(res, "_builder", None)
    if builder is None or not rows.size:
        return
    k1 = np.minimum(rows + 1, left.shape[0] - 1)
    lo, hi = np.minimum(left[rows], left[k1]), np.maximum(left[rows], left[k1])
    dev = [a[2:-1].strip() if a[0] in "ipu" else None for a in atoms]
    newton = {d: (_descriptor(builder, d) or {}).get("kind") in _NEWTON_KINDS for d in set(dev) if d}
    bad = {}
    for c, a in enumerate(atoms):
        if a[0] in "ip" and newton.get(dev[c]):
            b = np.abs(right[:, c]) > factor * np.maximum(np.abs(lo[:, c]), np.abs(hi[:, c]))
            bad[dev[c]] = bad.get(dev[c], False) | b
    for d, b in bad.items():
        if np.any(b):
            # the bound is a repair of a reading the law cannot give, not the step's truth: say so
            # (a Shockley diode charging 1 uF through 1 Ohm, pwl against dt = 1e-8: charge and
            # energy -100 % at dt/tau 5 and 10, -55 % at 2; unbounded +1e9 % and +41 %)
            warnings.warn(
                f"reading {d!r}: {int(np.count_nonzero(b))} step(s) start in a state its Newton law "
                f"cannot be read at (the reading there was more than {factor:g}x both ends of the "
                f"step and is bounded by them). The current / power of {d!r} over such a step is "
                f"not resolved: right to a few % where {d!r} turns off inside the step, up to "
                f"100 % low where it carries an inrush shorter than the step. Use a smaller dt, "
                f"or engine='trbdf2'.", RuntimeWarning, stacklevel=2)
    for c in range(len(atoms)):
        b = bad.get(dev[c])
        if b is not None and np.any(b):
            right[b, c] = np.clip(right[b, c], lo[b, c], hi[b, c])


def _checked(r: "Recorder", d: dict, t0, t1, feeding: str) -> "Recording":
    if int(d["n_times_unreached"]):
        raise ValueError(
            f"recorder {r.name!r}: {int(d['n_times_unreached'])} of times "
            f"lie outside the record [{t0!r}, {t1!r}]")
    done = d["windows"]["complete"]
    bad = [k for k, (_, b) in enumerate(r.windows)
           if not done[k, 0] and b <= t1]
    for k, (_, b) in enumerate(r.windows):
        if not done[k, 0] and b > t1:
            # open: it ends after this record (continued by a resume); its
            # statistics so far are not a window's statistics
            for f in _FIELDS[2:]:
                d["windows"][f][k, :] = np.nan
    if bad:
        raise ValueError(
            f"recorder {r.name!r}: windows {bad} are not covered by the "
            f"record [{t0!r}, {t1!r}]")
    return Recording(r, d, feeding)


def _run_at_user_frame(simulate: Callable[..., Any], kw: dict) -> Any:
    """``simulate(**kw)`` with the engine's warnings attributed to the
    caller of ``simulate(..., recorders=...)``: the two extra frames of
    this route would otherwise move every ``stacklevel`` into pulsim.
    Warnings raised from user code (a switch_fn) keep their location."""
    import os
    import sys
    import warnings

    user = sys._getframe(3)   # this, simulate_with_recorders, simulate, user
    pkg = os.path.dirname(os.path.abspath(__file__))
    caught: list = []

    def emit():
        for w in caught:
            if os.path.abspath(w.filename).startswith(pkg + os.sep):
                warnings.warn_explicit(
                    w.message, w.category, user.f_code.co_filename,
                    user.f_lineno, module=user.f_globals.get("__name__"),
                    registry=user.f_globals.setdefault("__warningregistry__", {}))
            else:
                warnings.warn_explicit(w.message, w.category, w.filename,
                                       w.lineno)

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = simulate(**kw)
    except BaseException:
        # the run's own error wins over a warning the filters turn into one
        try:
            emit()
        except Exception:  # noqa: BLE001
            pass
        raise
    emit()
    return res


# ---- in-loop feeding (task 0b.6) ----------------------------------------

# Set by simulate_with_recorders for the inner simulate() call; the pwl and
# trbdf2 routes through the kernel Simulation object attach the feed.
_LOOP_PLAN: "ContextVar[Optional[_LoopPlan]]" = ContextVar(
    "pulsim_recorder_loop_plan", default=None)


class _LoopPlan:
    def __init__(self, recs, caller, kw):
        self.recs, self.caller, self.feed = recs, caller, None
        self.t_start = float(kw.get("t_start") or 0.0)
        self.t_end = kw.get("t_end")
        self.dt = kw.get("dt")
        self.why_not = "this run's route does not go through the kernel " \
                       "Simulation object"
        self.resume = kw.get("resume_from")
        self.sim = None       # the Simulation the feed is attached to
        self.closed_form = None   # the exact engine's closed-form counts
        self.n_steps0 = 0     # the feed's steps before this run (a resume)
        self.event_rows = False   # task 3.1: res.events requested
        self.rows_shape = None    # (state width, switch bits) of the event rows
        self.resumed = None   # what a resume did with the recorder state


def _atoms_of(recs) -> "list[str]":
    from . import _pulsim
    atoms: list[str] = []
    for r in recs:
        for p in r.probes:
            for a in _pulsim._probe_atoms(p):
                if a not in atoms:
                    atoms.append(a)
    return atoms


def _node_terms(builder, caller, name: str):
    alias = getattr(caller, "_resolve_alias", None)
    alias = alias(name) if alias is not None else None
    if alias is not None and alias[0] == "node":
        name = alias[1]
    idx = int(builder.node_id_of(name))
    return ([], []) if idx < 0 else ([idx], [1.0])


def _branch(builder, caller, name: str):
    alias = getattr(caller, "_resolve_alias", None)
    alias = alias(name) if alias is not None else None
    if alias is not None and alias[0] == "branch":
        name = alias[1]
    return int(builder.branch_index_of(name))


def _column(fn, b_id: int, graph):
    """``fn(b_id, graph)`` or None when the branch is another kind."""
    if fn is None:
        return None
    try:
        return int(fn(b_id, graph))
    except Exception:  # noqa: BLE001 - another kind
        return None


def _state_reading(builder, caller, atom: str):
    """``(cols, coef, div)`` or a product ``((..), (..))`` of the reading
    as a function of the state vector alone, or None. The same column /
    law as ``res.v`` / ``res.i`` read from a stored sample."""
    kind, arg = atom[0], atom[2:-1]
    try:
        if kind == "v":
            parts = arg.split(",")
            if len(parts) == 1:
                c, w = _node_terms(builder, caller, parts[0])
                return (c, w, 1.0)
            ca, wa = _node_terms(builder, caller, parts[0])
            cb, wb = _node_terms(builder, caller, parts[1])
            return (ca + cb, wa + [-x for x in wb], 1.0)
        b_id = _branch(builder, caller, arg)
        d = None
        for x in builder.components():
            if int(x.get("branch_id", -1)) == b_id:
                d = x
                break
        if d is None:
            return None
        i_lin = None
        # res.i's fast path, in its order: a state column of the branch
        for acc in ("branch_var_id_for_inductor", "branch_var_id_for_source",
                    "branch_var_id_for_switch"):
            k = _column(getattr(builder.pool, acc, None), b_id, builder.graph)
            if k is not None and k >= 0:
                i_lin = ([k], [1.0], 1.0)
                break
        f, to = (int(n) for n in d["nodes"][:2])
        v_lin = ([n for n in (f, to) if n >= 0],
                 [w for n, w in ((f, 1.0), (to, -1.0)) if n >= 0], 1.0)
        if i_lin is None and d.get("kind") == "resistor":
            i_lin = (v_lin[0], v_lin[1], float(d["params"]["R_ohms"]))
        if i_lin is None:
            if kind == "p" and d.get("kind") not in _P_KINDS | _LOOP_ONLY:
                return None
            # a device law under the committed mode (the kernel resolves it
            # from the pool's kind and refuses a kind it has no law for)
            val = float(d.get("params", {}).get("I", 0.0)) \
                if d.get("kind") == "current_source" else 0.0
            return ("dev", b_id, kind == "p", val, v_lin)
        if kind == "i":
            return i_lin
        if kind == "p" and d.get("kind") in _P_KINDS | _LOOP_ONLY:
            return (v_lin, i_lin)
    except Exception:  # noqa: BLE001 - unknown name: the stored pass names it
        return None
    return None


def _spec_signature(recs, event_rows: bool = False) -> str:
    """What a snapshot's recorder state must have been written by (the
    event-rows recorder is one more recorder in the feed)."""
    return ("event_rows " if event_rows else "") + repr([(r.name, list(r.probes), r.keep, int(r.every),
                  [(float(a), float(b)) for a, b in r.windows],
                  float(r.period or 0.0), float(r.offset),
                  [float(x) for x in np.asarray(r.times, dtype=float).reshape(-1)])
                 for r in recs])


def _resume_state(plan):
    """The snapshot's recorder state for these recorders, or None (and why)."""
    snap = plan.resume
    if snap is None:
        return None
    st = list(getattr(snap, "recorder_state", None) or [])
    if not st:
        plan.resumed = ("started at the resume instant t = "
                        f"{float(snap.t)!r}: the snapshot carries no recorder "
                        "state (an older pickle, or a run without in-loop "
                        "recorders); a window or period before it is not in "
                        "this record")
        return None
    if snap.recorder_spec.split(_CARRY)[0] != _spec_signature(plan.recs, plan.event_rows):
        raise unsupported(
            "any", "resume_from",
            "simulate(recorders=..., resume_from=...): the snapshot's recorder "
            f"state was written by other recorders ({snap.recorder_spec}); "
            "declare the same recorders to continue them")
    return st


class ExactFeedSlot:
    """``attach_loop_feed``'s ``sim`` on the exact engine: it holds the feed
    the exact engine's integrators drive (``run_ped_native_builder`` /
    ``run_auto_native_builder(loop_feed=)`` bind the circuit and attach it to
    the scheduler's hooks)."""

    def __init__(self, builder):
        self.builder = builder
        self.feed = None

    def set_loop_feed(self, feed) -> None:
        self.feed = feed

    def clear_loop_feed(self) -> None:
        self.feed = None


def exact_feed_refused(why: str) -> None:
    """The exact engine did not attach the feed (it says why): the stored
    pass, or the refusal when the record must continue a snapshot's."""
    plan = _LOOP_PLAN.get()
    if plan is not None and isinstance(plan.sim, ExactFeedSlot):
        plan.feed = None
        plan.why_not = f"engine 'dsed' did not feed the recorders in its loop: {why}"


def exact_closed_form(report: dict) -> None:
    """The exact engine's count of recorder pieces integrated in closed
    form and as the line (dsed/segment_integrals.hpp), for this run."""
    plan = _LOOP_PLAN.get()
    if plan is not None and isinstance(plan.sim, ExactFeedSlot):
        plan.closed_form = {"n_closed": int(report["n_closed"]),
                            "n_line": int(report["n_line"]),
                            "why": str(report["why"])}
        # window min / max inside a step (F-Y-3, the output rule's runs only): pieces with
        # the closed form's interior extremes / with the step ends only (counted)
        for k in ("n_extrema_closed", "n_extrema_ends"):
            if k in report:
                plan.closed_form[k] = int(report[k])


def attach_loop_feed(sim, engine: str) -> None:
    """Called by simulate()'s Simulation routes (pwl, trbdf2) and the exact
    engine's event-driven integrator (``engine='dsed'``) before the run: when
    recorders are declared and every reading is a function of the state,
    feed them from the run's step hooks."""
    plan = _LOOP_PLAN.get()
    if plan is None:
        return
    if engine == "dsed" and plan.t_start and plan.resume is None:
        # a fresh exact run with t_start runs on the engine's clock from 0
        plan.why_not = ("a fresh exact-engine run with t_start runs on its own "
                        "clock from 0")
        return
    from . import _pulsim
    builder = sim.builder
    if engine == "trbdf2":      # 8.2: the run ends a step on each landed time
        land = [np.asarray(r.times, dtype=float).reshape(-1)
                for r in plan.recs if r.land]
        sim.set_output_land_times(
            [float(x) for x in np.unique(np.concatenate(land))] if land else [])
    atoms = _atoms_of(plan.recs)
    specs = []
    for a in atoms:
        r = _state_reading(builder, plan.caller, a)
        if r is None:
            plan.why_not = (f"reading {a} is not a function of the state "
                            "vector alone (a switched or Newton device's law)")
            return
        if r[0] == "dev":
            _, b_id, power, val, (cv, wv, dv) = r
            specs.append((cv, wv, dv, False, [], [], 1.0, b_id, power, val, -1))
        elif len(r) == 2:
            (ca, wa, da), (cb, wb, db) = r
            specs.append((ca, wa, da, True, cb, wb, db, -1, False, 0.0, -1))
        else:
            specs.append((r[0], r[1], r[2], False, [], [], 1.0, -1, False, 0.0, -1))
    rec_specs = [
        (list(r.probes), r.keep, int(r.every),
         [(float(a), float(b)) for a, b in r.windows],
         float(r.period or 0.0), float(r.offset),
         [float(x) for x in np.asarray(r.times, dtype=float).reshape(-1)])
        for r in plan.recs]
    if plan.event_rows and engine != "dsed":   # dsed: its stored right limits
        # task 3.1: one more recorder, events only, whose readings are every
        # state column and every switch bit: its event rows are the result's
        # EventRows (the placement is the recorders' own, DECISIONS 19)
        w = int(builder.pool.state_size(builder.graph))
        nb = int(builder.graph.num_switches)
        plan.rows_shape = (w, nb)
        ev = [f"v(__x{i})" for i in range(w)] + [f"v(__m{b})" for b in range(nb)]
        atoms = list(atoms) + ev
        specs += [([i], [1.0], 1.0, False, [], [], 1.0, -1, False, 0.0, -1)
                  for i in range(w)]
        specs += [([], [], 1.0, False, [], [], 1.0, -1, False, 0.0, b)
                  for b in range(nb)]
        rec_specs.append((ev, "none", 1, [], 0.0, 0.0, []))
    feed = _pulsim._LoopFeed(atoms, specs, rec_specs)
    st = _resume_state(plan)
    if st is not None:
        feed.restore(st)        # before reserve(): restore resizes the windows
        plan.resumed = ("continued from the snapshot's recorder state at t = "
                        f"{float(plan.resume.t)!r}")
    plan.n_steps0 = int(feed.n_steps)
    if plan.t_end is not None:
        n = 0
        if engine == "pwl" and plan.dt:
            n = int(round((float(plan.t_end) - plan.t_start) / float(plan.dt))) + 1
        feed.reserve(n, float(plan.t_end))
    try:
        sim.set_loop_feed(feed)   # binds the circuit: a kind with no law raises
    except ValueError as e:
        plan.why_not = str(e)
        return
    plan.sim = sim
    for k, r in enumerate(plan.recs):
        ring = _ring_of(r)
        if ring is not None:
            feed.stream_to(k, ring)
    if plan.event_rows and engine == "pwl":
        # task 3.1: the right limit at each event's grid point (the engine
        # computes it only for this listener); 256 rows reserved, geometric
        # growth past them, once per event
        feed.take_right_limits(256)
    feed.arm(engine == "pwl")
    plan.feed = feed


def _exact_rows(d: dict, exact: bool) -> dict:
    """The exact engine's event rows are its exact limits at the instant
    (the feed writes them as 'settled'; dsed/loop_feed_adapter.hpp gives it
    every event row the stored arrays have, both limits read as they read
    them: resolution 'exact', as the stored pass says)."""
    if exact:
        r = np.asarray(d["event_resolution"]).copy()
        r[r == _RESOLUTION.index("settled")] = _RESOLUTION.index("exact")
        d["event_resolution"] = r
    return d


def simulate_with_recorders(simulate: Callable[..., Any], kw: dict,
                            recorders) -> Any:
    many = recorders if isinstance(recorders, (list, tuple)) else [recorders]
    sel = [r for r in many if isinstance(r, RecordOptions)]
    if sel:
        return _simulate_selected(simulate, kw, sel,
                                  [r for r in many if not isinstance(r, RecordOptions)])
    t_end = kw.get("t_end")
    t_start = float(kw.get("t_start") or 0.0)
    recs = _resolve_periods(_normalise(recorders), t_start, t_end)
    if t_end is not None:
        _refuse(kw, recs, t_start, float(t_end))
    want_rows = any(r.event_rows for r in recs)
    recs = [r for r in recs if r.probes]   # an events-only recorder: res.events
    caller = getattr(kw.get("builder"), "builder", kw.get("builder"))
    plan = _LoopPlan(recs, caller, kw)
    plan.event_rows = want_rows
    token = _LOOP_PLAN.set(plan)
    try:
        res = _run_at_user_frame(simulate, kw)
    finally:
        _LOOP_PLAN.reset(token)
        if plan.sim is not None:
            # a later run on that object (after a throw too) feeds nothing
            plan.sim.clear_loop_feed()
    t = np.asarray(res.times, dtype=float)
    if t_end is None:  # a LoadedCircuit supplied the run window
        _refuse(kw, recs, float(t[0]), float(t[-1]))
    feed = plan.feed
    if feed is not None and feed.n_dropped > 0:
        # an event report the feed could not place: never a silent in-loop
        # record with a missing limit (the stored pass, or the refusal)
        plan.why_not = (f"{int(feed.n_dropped)} event report(s) of the engine "
                        "could not be placed in the record")
        feed = None
    exact = isinstance(plan.sim, ExactFeedSlot)
    n_ends = (plan.closed_form or {}).get("n_extrema_ends", 0) if exact else 0
    if feed is not None and n_ends and any(r.windows or r.period for r in recs):
        # a window's min / max inside a step with no closed form: never the step ends
        # (an LLC's i(Lr) read 0.914 A for a 5.885 A peak); the stored pass, or the refusal
        plan.why_not = (f"{int(n_ends)} window piece(s) of the exact engine had no closed-form "
                        "extremum inside the step")
        feed = None
    if feed is not None and feed.n_steps > plan.n_steps0:   # fed by THIS run
        snap = getattr(res, "final_snapshot", None)
        if snap is not None:
            # task 0b.7: the record continues across simulate(resume_from=)
            try:
                # before finish(): no flush
                feed.save_to(snap, _spec_signature(recs, plan.event_rows))
                snap.recorder_spec += _open_impulses(res, recs, float(t[-1]), plan.resume)
            except RuntimeError as e:   # an event report pending at the end
                plan.resumed = f"final_snapshot without recorder state: {e}"
        feed.finish()
        if plan.event_rows:
            res.events = (EventRows.from_result(res, "") if exact else
                          EventRows.from_feed(feed.result(len(recs)),
                                              *plan.rows_shape, res,
                                              feed.right_limits()))
        res.recorder_feed = {
            "mode": "in-loop", "n_steps": int(feed.n_steps),
            "n_events": int(feed.n_events), "n_jumps": int(feed.n_jumps),
            "n_dropped": int(feed.n_dropped)}
        if plan.resumed is not None:
            res.recorder_feed["resume"] = plan.resumed
        cf = plan.closed_form if exact else None
        if cf is not None:
            res.recorder_feed["closed_form"] = cf
            if cf["n_line"]:
                import warnings
                stats = ", ".join(repr(r.name) for r in recs
                                  if r.windows or r.period)
                warnings.warn(
                    f"simulate(engine='exact', recorders=[{stats}]): "
                    f"{cf['n_line']} of {cf['n_line'] + cf['n_closed']} window "
                    "pieces had no closed form and are the straight line between "
                    f"the step's samples, O(h^2) ({cf['why']}; "
                    "res.recorder_feed['closed_form']). Pass dt for a finer line.",
                    RuntimeWarning, stacklevel=3)
        res.recorded = {r.name: _checked(r, _exact_rows(feed.result(k), exact),
                                         t[0], t[-1], "in-loop")
                        for k, r in enumerate(recs)}
        if not exact:
            _loop_interval_means(res, recs)
        _add_impulses(res, recs, plan.resume if plan.resumed and
                      plan.resumed.startswith("continued") else None)
        return res
    if plan.resume is not None and list(
            getattr(plan.resume, "recorder_state", None) or []):
        raise unsupported(
            "any", "resume_from",
            "simulate(recorders=..., resume_from=...): the snapshot carries "
            "recorder state, but this run could not be fed in the loop "
            f"({plan.why_not}), so the record cannot be continued")
    se = kw.get("store_every")
    if se is not None and int(se) > 1:
        who = ", ".join(repr(r.name) for r in recs)
        why = plan.why_not if feed is None else \
            "the engine's step hook did not fire (the static or legacy path)"
        raise ValueError(
            f"simulate(recorders=[{who}], store_every={se}): the recorders "
            f"could not be fed in the loop ({why}), and the stored arrays "
            "of a decimated run would alias; record with store_every=1 and "
            f"Recorder(keep='decimate', every={se}) to keep fewer rows")
    why = plan.why_not if feed is None else "the step hook did not fire"
    if plan.event_rows:
        res.events = EventRows.from_result(res, why)
    # rows the loop already pushed stay the stream's (no restart, no repeat)
    pushed = plan.feed is not None and plan.feed.n_steps > plan.n_steps0
    try:
        res.recorded = record_result(res, recs, stream=not pushed)
    except UnsupportedError as e:
        if _LOOP_ONLY_WHY not in str(e):
            raise
        raise unsupported(e.engine, e.feature, f"{e}; this run was not fed in "
                          f"the loop: {why}", device=e.device, kind=e.kind) from None
    res.recorder_feed = {"mode": "stored-arrays", "why": why}
    stats = [r.name for r in recs if r.windows or r.period]
    if getattr(res, "engine_used", None) == "dsed" and stats:
        # the exact engine's statistics are closed forms in the loop; here integral /
        # avg / rms are res.avg's (interval means) where stored, min / max the stored
        # samples': never silently
        import warnings
        left = _exact_stored_means(res, recs)
        what = ("the trapezoid of the stored samples, O(h^2)" if left is None else
                "res.avg's interval means, their min / max the stored samples'" + (
                    f" ({left} keep the means' quadratic on a row interval a window cuts)"
                    if left else ""))
        warnings.warn(
            f"simulate(engine='exact', recorders={stats!r}): the recorders were not "
            f"fed in the loop ({why}), so their window and period statistics are "
            f"{what} (res.recorder_feed['mode'] == 'stored-arrays'). Pass dt for a finer line.",
            RuntimeWarning, stacklevel=3)
    _add_impulses(res, recs)
    if plan.resume is not None:
        res.recorder_feed["resume"] = (
            f"started at the resume instant t = {float(plan.resume.t)!r}: the "
            "snapshot carries no recorder state")
    return res


def _exact_stored_means(res, recs) -> "list[str] | None":
    """engine='dsed', the stored-arrays pass: window / period integral, avg and rms from
    what ``res.avg`` reads (the interval means, record_result(flips=True); a bound inside a
    row interval from the exact flow, exact_window), not the trapezoid of the rows
    (output_rtol=0: 0.014202 for res.avg's 0.142679 on an LLC). Returns the
    'recorder:probe' whose cut windows kept the means' quadratic; None: no means stored."""
    if getattr(res, "interval_means", None) is None:
        return None
    from ._dsed_dispatch import exact_window
    stats = [r for r in recs if r.windows or r.period]
    m = record_result(res, stats, stream=False, flips=True) if stats else {}
    t = np.asarray(res.times, dtype=float)
    left = []
    for r in stats:
        for kind in ("windows", "periods"):
            for pr in r.probes:
                g, y = getattr(res.recorded[r.name], kind)[pr], getattr(m[r.name], kind)[pr]
                for f in ("integral", "avg", "rms"):
                    g[f] = np.array(y[f], dtype=float)
                for k, (a, b) in enumerate(zip(np.ravel(g["t0"]), np.ravel(g["t1"]))):
                    if not (np.isfinite(g["avg"].flat[k]) and b > a) or (
                            np.isin(a, t) and np.isin(b, t)):
                        continue   # an open window, or both bounds on rows: the means are exact
                    for f in ("integral", "avg", "rms"):
                        v = exact_window(res, pr, f, float(a), float(b))
                        if v is None:
                            left.append(f"{r.name}:{pr}")
                        else:
                            g[f].flat[k] = v
    return sorted(set(left))


_CARRY = " impulses="   # recorder_spec's suffix: the open windows' volt-seconds so far


def _carried(resume) -> list:
    """The (recorder, probe, kind, t0, volt-seconds) a resumed snapshot carries."""
    carry = resume.recorder_spec.split(_CARRY) if resume is not None else []
    return ast.literal_eval(carry[1]) if len(carry) > 1 else []


def _open_impulses(res, recs, t_split: float, resume=None) -> str:
    """The volt-seconds the records put into each window / period that starts before
    the split, for the resumed run's _add_impulses: its restored state re-emits them, and
    the snapshot carries no records. A run that was itself resumed passes on what it got
    (a second resume read 5.7251 V for 0.4604 V)."""
    ts = np.array([float(x.t) for x in getattr(res, "reinit_records", None) or ()])
    out = list(_carried(resume))
    for k, r in enumerate(recs):
        spans = [("windows", a, b) for a, b in r.windows if a < t_split]
        if r.period:   # only the periods that hold a record
            x = (ts[ts < t_split] - r.offset) / r.period   # + 1e-6: an instant a round-off
            for n in np.unique(np.floor(np.r_[x, x + 1e-6])):   # before its period's start
                a = r.offset + n * r.period
                spans.append(("periods", float(a), float(a + r.period)))
        for pr in r.probes:
            for kind, a, b in spans:
                q = _impulse_term(res, pr, a, min(b, t_split), charges=False)
                if q:
                    out.append((k, pr, kind, float(a), float(q)))   # numpy floats do not literal_eval
    return _CARRY + repr(out) if out else ""


def _add_impulses(res, recs, resume=None) -> None:
    """Window / period integral and avg of v() take an inductor cut's volt-seconds
    (``ReinitRecord.areas``), as res.avg / res.integral do: the spike no step or row
    carries. An LLC's switch node read 50.5999 V for res.avg's 50.1293 V (trbdf2 at rtol
    1e-9: 50.1275), in-loop and in the stored pass. A loop's charge in i() stays out (the
    regular part, test_window_impulse_convention): res.integral books it to the switch and
    source but not to a capacitor, so a window's KCL would break. rms, min and max keep the
    regular part, as res.rms / res.minmax; a probe not affine in the v() too, warned (as res.avg)."""
    for k, pr, kind, a, q in _carried(resume):
        g = getattr(res.recorded[recs[k].name], kind)[pr]
        for i in np.flatnonzero(np.abs(g["t0"] - a) <= 1e-12 * abs(a)):
            g["integral"][i] += q
            g["avg"][i] += q / (g["t1"][i] - g["t0"][i])
    rr = getattr(res, "reinit_records", None)
    if not rr:
        return
    ts = np.sort(np.array([float(r.t) for r in rr]))
    for r in recs:
        if not (r.windows or r.period):
            continue
        got = res.recorded[r.name]
        for pr in r.probes:
            for kind in ("windows", "periods"):
                g = getattr(got, kind)[pr]
                for k, (a, b) in enumerate(zip(g["t0"], g["t1"])):
                    tol = 1e-12 * max(abs(a), abs(b))   # _in_window's band
                    if not (b > a and np.isfinite(g["avg"][k])) or np.searchsorted(
                            ts, b - tol) == np.searchsorted(ts, a - tol):
                        continue   # an open window, or no record instant in [a, b)
                    q = _impulse_term(res, pr, float(a), float(b), charges=False)
                    g["integral"][k] += q
                    g["avg"][k] += q / (b - a)


def _loop_interval_means(res, recs) -> None:
    """The in-loop feed integrates the line between steps; where the run
    stores interval means (esdirk43; plain trbdf2 when decimated) add to each window / period what
    ``res.avg`` adds over the stored rows (the means' quadrature minus the
    line): integral and avg by the difference, rms by the difference of the
    mean squares. Only where the feed's line is the stored rows' line (rel
    1e-9 of the rms; a decimated run's is not) and for probes the stored
    pass reads (a capacitor's i() / p() is loop-only). A11 (review
    2026-12-17n): the window read 23.825 V where res.avg reads 23.9994 V."""
    import dataclasses
    from ._diode_state import dump_right_limits
    idx = getattr(res, "right_limit_index", None)
    held = idx is not None and dump_right_limits(res, np.asarray(idx, dtype=np.int64)) is not None
    means = getattr(res, "interval_means", None) is not None
    if not means and not held:
        return
    left = []   # (recorder, probe) still on the line: warned by name, never silent
    for r in recs:
        if not (r.windows or r.period):
            continue
        got = res.recorded[r.name]
        for pr in r.probes:
            one = [dataclasses.replace(r, probes=[pr])]
            try:
                a = record_result(res, one, stream=False)[r.name]
                m = record_result(res, one, stream=False, flips=True, dumps=False)[r.name]
                md = record_result(res, one, stream=False, flips=True)[r.name] if held else m
            except (UnsupportedError, ValueError):
                left.append(f"{r.name}:{pr}")
                continue
            for kind in ("windows", "periods"):
                g, x, y0, y = (getattr(o, kind)[pr] for o in (got, a, m, md))
                if g["avg"].shape != x["avg"].shape:
                    left.append(f"{r.name}:{pr}")
                    continue
                # a decimated run's line is not the stored rows': there the window takes
                # the stored pass with the means outright, what res.avg reads (store_every
                # 2: 23.8250 -> 23.9994 V)
                ok = np.abs(g["avg"] - x["avg"]) <= 1e-9 * np.abs(x["rms"])
                if held:
                    # a held diode's dump step (dump_right_limits): the loop's line plus the
                    # stored rows' local difference, also on a decimated run where the means
                    # leave the probe on the line (p(): the stored line runs from a sample
                    # inside the dump over the merged interval, 8.4x at store_every 50)
                    ok |= (y0["avg"] == x["avg"]) & (y0["rms"] == x["rms"])
                for f in ("integral", "avg"):
                    g[f] = np.where(ok, g[f] + (y[f] - x[f]), y[f])
                g["rms"] = np.where(ok, np.sqrt(np.maximum(
                    g["rms"] ** 2 + y["rms"] ** 2 - x["rms"] ** 2, 0.0)), y["rms"])
    if left and means:   # held only: those probes keep the loop's line, as before
        import warnings
        warnings.warn(
            "in-loop recorders (interval means: esdirk43 or decimated trbdf2): the window / period statistics of "
            f"{sorted(set(left))} read the straight line between steps (the stored pass "
            "cannot read these probes, e.g. a capacitor's i() / p()), not the interval "
            "means res.avg uses; read them from res instead",
            RuntimeWarning, stacklevel=4)


def _simulate_selected(simulate, kw: dict, sel, rest) -> Any:
    """``RecordOptions(what=Probes(...))``: run, take the selected columns,
    release the state rows (7.5). A selected capacitor current is recorded
    in the loop as ``record_currents=`` records it."""
    from ._probes import compile_probes, declared_capacitors
    from .errors import options_error
    if len(sel) > 1:
        raise options_error("recorders", "recorders: at most one RecordOptions per run")
    what, when = sel[0].what, sel[0].when
    if when is not None:
        if not isinstance(when, Decimate) or isinstance(when.n, bool) \
                or not isinstance(when.n, numbers.Integral) or when.n < 1:
            raise TypeError(f"RecordOptions(when={when!r}): None or pulsim.Decimate(n), n >= 1")
        if kw.get("store_every") not in (None, when.n):
            raise options_error("store_every", f"RecordOptions(when=Decimate({when.n})) "
                                f"and store_every={kw['store_every']!r} disagree")
        kw["store_every"] = int(when.n)
    if isinstance(what, str) and what == "all":
        return simulate_with_recorders(simulate, kw, rest) if rest \
            else _run_at_user_frame(simulate, kw)
    if not isinstance(what, Probes):
        raise TypeError(f"RecordOptions(what={what!r}): 'all' or pulsim.Probes([...])")
    caller = getattr(kw.get("builder"), "builder", kw.get("builder"))
    if not isinstance(caller, _pulsim.CircuitBuilder) and hasattr(caller, "to_builder"):
        caller = caller.to_builder()   # a built Circuit: resolve on its own builder
    names = [what.names] if isinstance(what.names, str) else [str(n) for n in what.names]
    names = names or list(caller.probes())
    if not names:
        raise options_error("recorders", "RecordOptions(what=Probes()): no probe names given "
                            "and the circuit declares none (builder.add_probe)")
    keys = [e["name"] for e in compile_probes(caller, names).entries]   # refused here
    caps = declared_capacitors(caller, names)
    if caps:
        prev = kw.get("record_currents") or []
        prev = [prev] if isinstance(prev, str) else list(prev)
        kw["record_currents"] = list(dict.fromkeys(prev + caps))
    res = simulate_with_recorders(simulate, kw, rest) if rest else _run_at_user_frame(simulate, kw)
    table = {k: np.array(res[n], dtype=float) for k, n in zip(keys, names)}
    res._probe_table = table
    res._xdev_trace = None   # its rows were read into the table
    res._withhold_states(f"what=Probes({keys!r})")
    return res


# ---- measures on the result (add-probes-and-recorders D3, section 4) ----

def _window(res, t0, t1, what=None):
    t = np.asarray(res.times, dtype=float)
    if t.size < 2:
        raise ValueError("result: fewer than two samples, nothing to measure")
    last = float(t[-1])
    a = float(t[0]) if t0 is None else float(t0)
    b = last if t1 is None else float(t1)
    # a t1 past the last row read NaN with no error. On a pwl result (end_band: its own dt,
    # not the last stored spacing) within 1e-6*dt it is that row (the grid band: a t_end
    # summed from dt lands 2.5e-9*dt past it) and within one dt (the off-grid tail: t_end
    # 0.1 at dt 3e-6 stops at 0.099999) it is read to that row with a warning, once per
    # result, call site and reading (the readers' own catch_warnings blocks reset Python's
    # once-per-line registry: three calls warned three times). trbdf2 / dsed end at t_end:
    # round-off only (1e-9 of the span). Anything else, and a window that starts past the
    # last row, is left for _refuse(tail=): the error shows the numbers as given.
    if a < last < b:
        from ._result_views import end_band
        band = end_band(res)
        if b - last <= max(1e-6 * band, 1e-9 * (last - float(t[0]))):
            b = last
        elif b - last < band:
            import sys
            f = sys._getframe(3)   # the line that called res.avg / rms / integral
            key = (f.f_code.co_filename, f.f_lineno, what, b)
            seen = res.__dict__.setdefault("_window_warned", set())
            if key not in seen:
                seen.add(key)
                warnings.warn(
                    f"window end {b!r} is past the last row {last!r}; read to {last!r}",
                    UserWarning, stacklevel=4)
            b = last
    return (a, b)


def _at_or_after(t: float, edge: float, a: float, b: float) -> bool:
    """t >= edge, with an instant within 1e-12 of max(|a|, |b|) of the window edge counted
    as AT it: the engines accumulate an instant over up to ~1e4 steps of round-off eps*t/2
    each (pwl stores a 5 us cut at 4.9999999999999996e-6, dsed at 5.000000000000001e-6),
    and no two events of a run are that close. So an impulse at a window boundary belongs
    to the window that STARTS there (the half-open [t0, t1) rule) on every engine, and
    adjacent windows sum to the whole."""
    return t >= edge - 1e-12 * max(abs(a), abs(b))


def _in_window(t: float, a: float, b: float) -> bool:
    return _at_or_after(t, a, a, b) and not _at_or_after(t, b, a, b)


def impulse_charge(res, name: str, a: float, b: float) -> float:
    """The impulse charge [C] the result's re-initialisation records put
    through device ``name`` (``ReinitRecord.charges``, from -> to) at
    instants ``a <= t < b``: a capacitor loop dumped through it inside one
    step, which no stored row carries. A NaN entry (KCL does not decide the
    split: a cycle of elements that can carry an impulse) is left out with a
    RuntimeWarning naming the device and the instant: the result then lacks
    that impulse, and the warning says so rather than reading it as 0."""
    q = 0.0
    for r in getattr(res, "reinit_records", None) or ():
        ch = list(getattr(r, "charges", None) or ())
        if not ch or not _in_window(float(r.t), a, b):
            continue
        for dev, c in zip(r.devices, ch):
            if dev != name:
                continue
            if np.isfinite(c):
                q += float(c)
            else:
                warnings.warn(
                    f"i({name}): the impulse charge of the {r.kind} re-initialisation at "
                    f"t = {float(r.t):.9g} s is not decided by KCL (a cycle of elements that "
                    f"can carry an impulse; ReinitRecord.charges is NaN): it is left out of "
                    f"this measure, which misses that charge", RuntimeWarning, stacklevel=3)
    return q


_CURRENT_PROBE = re.compile(r"^\s*i\(\s*([^()]+?)\s*\)\s*$")
_POWER_PROBE = re.compile(r"^\s*p\(\s*([^(),]+?)\s*\)\s*$")
_VOLTAGE_PROBE = re.compile(r"^\s*[vV]\(\s*([^(),]+?)\s*(?:,\s*([^(),]+?)\s*)?\)\s*$")


def impulse_area(res, node: str, a: float, b: float) -> float:
    """The impulse volt-seconds [V*s] the result's inductor-cut records put on
    node ``node`` (``ReinitRecord.areas``) at instants ``a <= t < b``: the
    spike of a cut current, which no stored row carries. A NaN entry (the
    instant's network does not decide the node's area) is left out with a
    RuntimeWarning, as for an undecided charge."""
    v = 0.0
    for r in getattr(res, "reinit_records", None) or ():
        ar = list(getattr(r, "areas", None) or ())
        if not ar or not _in_window(float(r.t), a, b):
            continue
        for n, x in zip(r.area_nodes, ar):
            if n != node:
                continue
            if np.isfinite(x):
                v += float(x)
            else:
                warnings.warn(
                    f"v({node}): the impulse volt-seconds of the {r.kind} re-initialisation at "
                    f"t = {float(r.t):.9g} s are not decided by the instant's network "
                    f"(ReinitRecord.areas is NaN): they are left out of this measure",
                    RuntimeWarning, stacklevel=3)
    return v


# sources whose value law is continuous at every instant: a pulse / PWM source's own edge jumps
# its node inside the record (the energy of a zero-rise edge is not v_right * q)
_V_SOURCE_KINDS = frozenset({"voltage_source", "sine_voltage_source", "pulse_voltage_source",
                             "pwm_voltage_source"})


def _sine_drift(builder, srcs, t0: float, t1: float) -> dict:
    """node -> v(node, root)(t0) - v(node, root)(t1) that the sine sources in ``srcs``
    ((pos, neg, state row or None for DC)) add along the held chains: what the row read
    at t1 misses of the value at t0. Each held component is walked from ground if it
    holds it, else from an arbitrary root; v() across one component is a difference."""
    if all(r is None for _, _, r in srcs):
        return {}
    b0 = np.asarray(builder.compute_time_varying_b_extra(t0), dtype=float)
    b1 = np.asarray(builder.compute_time_varying_b_extra(t1), dtype=float)
    adj = {}
    for pos, neg, r in srcs:   # v(pos) - v(neg) = -b_extra[row]
        d = 0.0 if r is None else float(b1[r] - b0[r])
        adj.setdefault(pos, []).append((neg, d))
        adj.setdefault(neg, []).append((pos, -d))
    dp = {}
    for root in ["0", "gnd"] + list(adj):
        if root in dp:
            continue
        dp[root], todo = 0.0, [root]
        while todo:
            n = todo.pop()
            for m, d in adj.get(n, ()):
                if m not in dp:
                    dp[m] = dp[n] - d
                    todo.append(m)
    return dp


def _held_factor_term(res, probe: str, atoms, k: int, name: str, a: float, b: float):
    """``sum c_r * q_r`` over the records charging ``i(name)`` in the window, where the
    probe is linear in ``i(name)`` once every other atom is fixed at its value at the
    record's instant (``v(a)*i(V)`` with v(a) held by a source), c_r its slope there.
    An atom holds its value only when it is v() of nodes each grounded or held by a
    chain of DC, sine, pulse or PWM voltage sources to ground, or v(a, c) across such a floating
    source, read from the first stored row after the instant plus what the sine sources
    on its chain moved between the instant and that row (their value AT the instant).
    None when any record's instant does not hold every other atom (impulse 3.1)."""
    from . import _pulsim
    builder = getattr(res, "_builder", None)
    held_nodes, held_pairs, srcs = {"0", "gnd"}, set(), []
    if builder is not None:
        nm = {d["id"]: d["name"] for d in builder.graph.nodes}
        srcs = [(*(nm.get(n, "0") for n in c["nodes"][:2]),
                 builder.pool.branch_var_id_for_source(c["branch_id"], builder.graph)
                 if c["kind"] != "voltage_source" else None)
                for c in builder.components() if c["kind"] in _V_SOURCE_KINDS]
        held_pairs = {(pos, neg) for pos, neg, _ in srcs}
        grew = True   # a node a chain of sources holds to ground (V2 on top of V1)
        while grew:
            grew = False
            for pr in held_pairs:
                if (pr[0] in held_nodes) != (pr[1] in held_nodes):
                    held_nodes.update(pr)
                    grew = True
    # the stored rows, not the event view: a floating source's start right limit in the view
    # read v(p) -7.8e18 V on fuzzed half bridges (its common mode is held by 1 MOhm only)
    t = np.asarray(res.times, dtype=float)
    cols, total = {}, 0.0
    for r in getattr(res, "reinit_records", None) or ():
        if not _in_window(float(r.t), a, b) or name not in list(r.devices):
            continue
        q = float(dict(zip(r.devices, r.charges)).get(name, 0.0) or 0.0)
        if not q or not np.isfinite(q):
            continue
        js = np.flatnonzero(np.abs(t - float(r.t)) <= 1e-12 * max(abs(a), abs(b), 1e-300) + 1e-300)
        # an instant off the stored grid (a switch closing at 10.3 us, dt 1 us): the first row
        # after it, as at a stored instant (the held atoms' value there, drift added below)
        j1 = int(js[-1]) + 1 if js.size else int(np.searchsorted(t, float(r.t), side="right"))
        row = np.zeros(len(atoms))
        dp = None
        for i, at in enumerate(atoms):
            if i == k:
                continue
            if at not in cols:
                cols[at] = _reading(res, at)
            v = cols[at][j1:j1 + 1]   # the rows at the instant may be a start's
            if v.size == 0:                        # given state (0 V) or a bad event limit
                return None
            mv = _VOLTAGE_PROBE.match(at)
            # only a node a source holds: the event view's two rows at a record's instant
            # both read the pre-impulse state (a snubber dump into C1 showed v(out) and v(sw)
            # equal on both rows while v(sw) - v(out) fell 0.7 V), so equal rows prove nothing
            if not (mv and (all(n is None or n in held_nodes for n in mv.groups())
                            or mv.groups() in held_pairs or mv.groups()[::-1] in held_pairs)):
                return None
            if dp is None:
                # a pulse / PWM source that steps AT the instant has no one value there
                tr, eps = float(r.t), 1e-9 * max(abs(a), abs(b), 1e-300)
                if any(abs(d) > 1e-6 * (1.0 + abs(d)) for d in
                       _sine_drift(builder, srcs, tr - eps, tr + eps).values()):
                    return None
                dp = _sine_drift(builder, srcs, tr, float(t[j1]))
            n1, n2 = mv.groups()
            row[i] = v[0] + dp.get(n1, 0.0) - (dp.get(n2, 0.0) if n2 is not None else 0.0)
        pts = np.vstack([row, row, row])
        pts[:, k] = (-1.0, 1.0, 3.0)   # both signs: abs(i) is not linear
        e = np.asarray(_pulsim._record_pass([probe], "every", 1, [], 0.0, 0.0, atoms,
                                            np.arange(3.0), np.ascontiguousarray(pts), [],
                                            np.zeros((0, len(atoms))), [], None)["values"],
                       dtype=float)[:, 0]
        c = 0.5 * (e[1] - e[0])
        if not (np.all(np.isfinite(e)) and abs(e[2] - e[1] - 2.0 * c) <= 1e-9 * max(1.0, float(np.max(np.abs(e))))):
            return None
        total += c * q
    return total


def _impulse_term(res, probe: str, a: float, b: float, charges: bool = True) -> float:
    """What the records' impulse charges add to the integral of ``probe``
    over ``a <= t < b``: ``sum c_X * q_X`` over the device currents ``i(X)``
    the probe is linear in with a constant coefficient ``c_X`` (``-i(D1)``,
    ``2*i(D1) - i(Q1) + v(a)``). A probe not of that form in a current
    that carries a charge (``v(a)*i(D1)``, ``abs(i(D1))``) has no defined
    value for the impulse: refused rather than read without it. A probe not affine in a
    v() that carries a cut's volt-seconds (``v(a)*v(r)``, ``abs(v(a))``, ``v(a)*i(Lr)``)
    has none either (the finite-cut referee grows without bound or depends on each
    spike's sign): its regular part is read and a RuntimeWarning names it once per
    result. ``charges`` False: the volt-seconds only (the recorders' windows)."""
    from . import _pulsim
    atoms = _pulsim._probe_atoms(probe)

    def in_call(k):   # atom k inside a function's argument: min(v(a),1e9) is linear at the
        e = probe.replace(" ", "")   # integer test points below, and caps a positive spike
        for j, at in sorted(enumerate(atoms), key=lambda x: -len(x[1])):
            e = e.replace(at, "A" if j == k else "B")
        for m in re.finditer(r"[A-Za-z_]\w*\(", e):
            depth, i = 1, m.end()
            while depth and i < len(e):
                depth += {"(": 1, ")": -1}.get(e[i], 0)
                i += 1
            if "A" in e[m.end():i]:
                return True
        return False

    qs = {}
    for k, at in enumerate(atoms):
        m = _CURRENT_PROBE.match(at)
        mv = None if m else _VOLTAGE_PROBE.match(at)
        if m:
            name, q = m.group(1), impulse_charge(res, m.group(1), a, b) if charges else 0.0
        elif mv:   # an inductor cut's spike: the node's (or the pair's) volt-seconds
            name = mv.group(1) if mv.group(2) is None else f"{mv.group(1)}, {mv.group(2)}"
            q = impulse_area(res, mv.group(1), a, b) - (
                impulse_area(res, mv.group(2), a, b) if mv.group(2) is not None else 0.0)
        else:
            q = 0.0
        if q:
            qs[k] = (name, q)
    if not qs:
        return 0.0
    # the probe at six integer points of both signs (fixed draws, every atom
    # its own column: a cyclic pattern gave atoms 0 and 2 equal values and
    # passed v(a) + i(D1)*(v(b) - v(a) + 1)) and with each charged current
    # moved by 1 and 2: linear with a constant coefficient iff every slope
    # agrees (integers: a slope of 1 reads 1.0 exactly, as i(X) alone)
    n, nr = len(atoms), 6
    g = np.random.default_rng(20261209)   # nonzero points: no atom read at 0
    pts = (g.integers(1, 10, size=(nr, n)) * g.choice([-1, 1], size=(nr, n))).astype(float)
    rows = [pts]
    for k in qs:
        for s in (1.0, 2.0):
            moved = pts.copy()
            moved[:, k] += s
            rows.append(moved)
    rd = np.ascontiguousarray(np.vstack(rows))
    t = np.arange(float(rd.shape[0]))
    e = np.asarray(_pulsim._record_pass([probe], "every", 1, [], 0.0, 0.0, atoms, t, rd, [],
                                        np.zeros((0, n)), [], None)["values"], dtype=float)[:, 0]
    e0, add = e[:nr], 0.0
    for j, (k, (name, q)) in enumerate(qs.items()):
        d1 = e[nr * (1 + 2 * j):nr * (2 + 2 * j)] - e0
        d2 = e[nr * (2 + 2 * j):nr * (3 + 2 * j)] - e0
        c = float(d1[0])
        # relative to the slopes, plus the rounding of e: an absolute floor of 1 let
        # 1e-12*v(a)*v(r) pass as linear (3.3e-12 of a random point's slope), and a bar of
        # 1e-9 |e| let v(sw)*v(out)+1e12 pass (review)
        tol = 1e-9 * float(np.max(np.abs(d1))) + 64 * np.finfo(float).eps * float(np.max(np.abs(e)))
        if not (np.all(np.isfinite(e)) and np.all(np.abs(d1 - c) <= tol)
                and np.all(np.abs(d2 - 2.0 * c) <= 2.0 * tol)) or (
                    not _CURRENT_PROBE.match(atoms[k]) and in_call(k)):
            if not _CURRENT_PROBE.match(atoms[k]):
                warned = res.__dict__.setdefault("_impulse_warned", set())
                if ("nonaffine", probe) not in warned:
                    warned.add(("nonaffine", probe))
                    warnings.warn(
                        f"{probe!r} is not affine in v({name}), which carries an inductor "
                        f"cut's impulse of {q:.6g} V*s between t = {a:.9g} and {b:.9g} s "
                        f"(ReinitRecord.areas): an impulse has no value inside a nonlinear "
                        f"expression, so its integral / avg read the regular part only. Read "
                        f"v({name}) on its own, or an expression affine in it (it takes the "
                        f"volt-seconds)", RuntimeWarning, stacklevel=3)
                continue
            held = _held_factor_term(res, probe, atoms, k, name, a, b)
            if held is not None:
                add += held
                continue
            raise unsupported(
                "result-measure", "expression-impulse",
                f"result measure of {probe!r}: the probe is not linear in i({name}), "
                f"through which re-initialisation records put an impulse charge of "
                f"{q:.6g} C in the window (ReinitRecord.charges); an impulse has no "
                f"value inside a nonlinear expression. Measure i({name}) on its own "
                f"(it takes the charge) or the regular part with an in-loop Recorder",
                device=name)
        add += c * q
    return add


def linear_terms(probe: str):
    """(constant, {single-node or device atom: coefficient}) when ``probe`` is affine in
    its readings with constant coefficients, ``v(a,b)`` split into ``v(a) - v(b)`` (a
    ground node left out); None otherwise."""
    from . import _pulsim
    atoms = list(_pulsim._probe_atoms(probe))
    e = probe.replace(" ", "")
    for a in sorted(atoms, key=len, reverse=True):
        e = e.replace(a, "A")
    # arithmetic only: min(v(sw),20) is linear at the integer test points (read 21.84 for 10.06)
    if not re.fullmatch(r"[A0-9.eE+\-*/()]*", e):
        return None
    n = len(atoms)
    g = np.random.default_rng(20270101)
    # non-integer points over 1e-3..1e6: integer points let a crafted polynomial vanish on
    # all of them, and one scale let 1e-12*v(in)*v(out) pass as the constant 0
    rnd = 10.0 ** g.uniform(-3, 6, size=(8, n)) * g.choice([-1, 1], size=(8, n))
    pts = np.vstack([np.zeros(n), np.eye(n), rnd]).astype(float)
    e = np.asarray(_pulsim._record_pass([probe], "every", 1, [], 0.0, 0.0, atoms,
                                        np.arange(float(len(pts))), np.ascontiguousarray(pts), [],
                                        np.zeros((0, n)), [], None)["values"], dtype=float)[:, 0]
    c0, cs = float(e[0]), e[1:n + 1] - e[0]
    if not np.all(np.isfinite(e)):
        return None
    # relative to the affine terms' own size at each point (rounding of an affine program is
    # a few ulps of them; a dropped nonlinear term is not)
    scale = abs(c0) + np.abs(pts[n + 1:]) @ np.abs(cs) + np.abs(e[n + 1:])
    if not np.all(np.abs(c0 + pts[n + 1:] @ cs - e[n + 1:]) <= 1e-10 * scale):
        return None
    terms: dict = {}
    for at, c in zip(atoms, cs):
        mv = _VOLTAGE_PROBE.match(at)
        for node, sgn in ((mv.group(1), 1.0), (mv.group(2), -1.0)) if mv else ((None, 1.0),):
            if node in ("0", "gnd", "GND") or (mv and node is None):
                continue
            q = f"v({node})" if mv else at
            terms[q] = terms.get(q, 0.0) + sgn * float(c)
    return c0, {q: c for q, c in terms.items() if c}


def refuse_decimated(res, what: str) -> None:
    """A stored-row integral of a decimated pwl run aliases with the switching (a
    1 us buck at store_every=10 read v(sw) -0.020 V for 11.977 V): refused by name.
    trbdf2 keeps both rows of every mode change when it decimates (a merged
    interval is one mode) and stores each kept interval's mean over the full
    run's steps (``res.interval_means``), so res.avg / res.integral read the
    undecimated run; not refused."""
    n = getattr(res, "store_every", 1)
    if n > 1:
        from ._refusal import unsupported
        raise unsupported(
            "pwl", "store_every", message=
            f"{what}: this pwl run stored every {n}th step, and an integral of the "
            f"stored rows aliases with the switching. Run with store_every=1, or "
            f"measure in the loop with simulate(recorders=[Recorder(..., windows=...)]).")


_NUM = r"[\d.]+(?:[eE][-+]?\d+)?"
_TERM = rf"(?:{_NUM}\*)?A(?:[*/]{_NUM})?"   # a reading times / over a constant
_LINEAR_EXPR = re.compile(rf"[-+]?{_TERM}(?:[-+]{_TERM})*")


def _warn_unresolved_expression(res, rec, probe: str, field: str, v: float) -> None:
    """engine='dsed' on a grid (dt, dt_out, output_rtol=0): the row pieces carry each
    reading's exact mean and mean square, so a sum of readings (and one reading's rms)
    is exact, but any other expression of several readings is read from three points
    per stored-row interval. Where that differs from the plain line between the rows
    by more than 1e-3, the rows do not resolve the waveform and neither reading can be
    trusted: a RuntimeWarning names the probe (a product of two readings is exact
    before this: ``exact_product_window``)."""
    if getattr(res, "_interval_sq_fn", None) is None or getattr(res, "_sq_nogrid", False):
        return
    from . import _pulsim
    atoms = sorted(_pulsim._probe_atoms(probe), key=len, reverse=True)
    e = probe.replace(" ", "")
    for a in atoms:
        e = e.replace(a, "A")
    if e.startswith("(") and e.endswith(")") and "(" not in e[1:-1]:
        e = e[1:-1]
    # one reading, a sum of readings, one reading's square (the pieces carry its mean square)
    if e == "A" or (field != "rms" and _LINEAR_EXPR.fullmatch(e)) or (
            len(atoms) == 1 and field in ("integral", "avg") and e.lstrip("+-") == "A*A"):
        return
    line = float(record_result(res, [rec], flips=False, sq="rms" if field == "rms" else False)["_measure"]
                 .windows[probe][field][0])
    if abs(v - line) > 1e-3 * max(abs(v), abs(line)):
        warnings.warn(
            f"res.{field}({probe!r}) on engine='dsed': the stored rows do not resolve this "
            f"expression (it reads {v:.6g} from the rows' pieces and {line:.6g} from "
            f"the line between them): only one reading, a sum of readings and a product of "
            f"two are exact between rows. Read the factors separately, pass a dt that "
            f"resolves the waveform, or leave the grid option out.",
            RuntimeWarning, stacklevel=4)


def _stat(res, probe: str, field: str, t0, t1):
    refuse_decimated(res, f"res.{field}({probe!r})")
    a, b = _window(res, t0, t1, (field, probe))
    rec = Recorder("_measure", [probe], keep="none", windows=[(a, b)])
    from ._result_views import end_band
    _refuse({}, [rec], *_window(res, None, None), tail=end_band(res))
    got, w = [], None
    for f in ("min", "max") if field == "minmax" else (field,):   # minmax: one window, one pass
        v = None
        if getattr(res, "_interval_sq_fn", None) is not None:   # engine='dsed': exact inside a row
            from ._dsed_dispatch import exact_product_window, exact_window
            v = exact_window(res, probe, f, a, b)
            if v is None:   # a product of two readings on a grid run
                v = exact_product_window(res, probe, f, a, b)
        if v is None:
            if w is None:
                w = record_result(res, [rec], flips=True,
                                  sq="rms" if f == "rms" else False)["_measure"].windows[probe]
            v = float(w[f][0])
            _warn_unresolved_expression(res, rec, probe, f, v)
        got.append(v)
    if field == "minmax":
        return (got[0], got[1])
    v = got[0]
    if field in ("integral", "avg"):   # impulses too (an impulse has no finite RMS: left out)
        q = _impulse_term(res, probe, a, b)
        src = 0.0 if q else _source_power_impulse(res, probe, a, b)
        q += src
        if q:
            v += q if field == "integral" else q / (b - a)
        if getattr(res, "reinit_records", None) and not src:
            _warn_excluded_impulse(res, probe, field, v * (b - a) if field == "avg" else v, a, b)
    return v


def _source_power_impulse(res, probe: str, a: float, b: float) -> float:
    """``p(V)`` of a voltage source: the charge a re-initialisation puts through it in
    zero time, at the source's (held) voltage. ``i(V)`` and ``v(a)*i(V)`` read it;
    ``p(V)`` left it out (10 V onto 1 uF: -1.0e-4 J read for -2.0e-4 J)."""
    m = _POWER_PROBE.match(probe)
    builder = getattr(res, "_builder", None)
    if m is None or builder is None or not getattr(res, "reinit_records", None):
        return 0.0
    name = m.group(1)
    d = _descriptor(builder, name) or {}
    if d.get("kind") not in _V_SOURCE_KINDS:   # a sine source read -1.29e-5 J for -1.566e-4 J
        return 0.0
    n1, n2 = next(x.terminals for x in builder.devices() if x.name == name)
    g1, g2 = (k < 0 for k in d["nodes"][:2])
    if d.get("kind") != "voltage_source":
        # a time-varying source (sine, pulse, PWM), grounded or not: each instant's charge at
        # the source's own value just AFTER the instant, the convention of a DC source that
        # is at its value from t = 0 on (a source stepping 0 -> 10 V onto C delivers C*dV at
        # 10 V). The stored row at a step holds the value before it: read there, a floating
        # pulse stepping inside the window lost the charge (-1.5e-5 J for -1.15e-4 J), and
        # a grounded one was refused, even with its edge at t = 0. (A charge KCL does not
        # decide, NaN, is left out: i(V) warns of it by name.)
        row = builder.pool.branch_var_id_for_source(d["branch_id"], builder.graph)
        e = 0.0
        for r in res.reinit_records:
            tr = float(r.t)
            if not _in_window(tr, a, b):
                continue
            q = sum(float(c) for dev, c in zip(r.devices, list(getattr(r, "charges", None) or ()))
                    if dev == name and np.isfinite(c))
            if q:   # v(n1) - v(n2) = -b_extra[row], one ulp-scale step past the instant
                after = tr + 1e-9 * max(abs(tr), abs(b - a), 1e-30)
                e += -float(builder.compute_time_varying_b_extra(after)[row]) * q
        return e
    if g1 or g2:
        v = f"(0-v({n2}))" if g1 else f"v({n1})"
        return _impulse_term(res, f"{v}*i({name})", a, b)
    # off ground both nodes jump with the charge; the voltage across a DC source does not
    dv = np.asarray(res.v(n1)) - np.asarray(res.v(n2))
    if np.ptp(dv) <= 1e-9 * np.max(np.abs(dv)):
        return float(dv[0]) * _impulse_term(res, f"i({name})", a, b)
    # a source the control graph drives (drive_source, a C block's 'v' wire) is a
    # 'voltage_source' whose value steps at a tick: the same convention, its value after the
    # instant, here the first stored row past it (-1.5e-5 J read for -1.15e-4 J).
    # shortcut: with store_every > 1, or a source moved again before that row, the row's value
    t = np.asarray(res.times, dtype=float)
    return float(sum(dv[min(int(np.searchsorted(t, float(r.t), side="right")), len(t) - 1)] * float(c)
                     for r in res.reinit_records if _in_window(float(r.t), a, b)
                     for dev, c in zip(r.devices, list(getattr(r, "charges", None) or ()))
                     if dev == name and np.isfinite(c)))


def _warn_excluded_impulse(res, probe: str, field: str, e_read: float, a: float, b: float) -> None:
    """res.avg / res.integral of ``p(X)`` keep the regular part (``E_total``'s
    convention); once per result and device, a RuntimeWarning names the
    impulsive re-initialisation energy booked to ``X`` in the window
    (:func:`pulsim.losses.impulse_losses`, a series loop split by
    ``ReinitRecord.energies``) when it is more than 1 % of the reading."""
    m = _POWER_PROBE.match(probe)
    builder = getattr(res, "_builder", None)
    if m is None or builder is None:
        return
    name = m.group(1)
    warned = res.__dict__.setdefault("_impulse_warned", set())
    if name in warned:
        return
    from .losses import impulse_losses
    E = float(impulse_losses(builder, res, t_from=a, t_to=b).get(name, {}).get("E_impulse_total", 0.0))
    if not abs(E) > 1e-2 * abs(e_read):
        return
    warned.add(name)
    warnings.warn(
        f"res.{field}({probe!r}): {E:.6g} J of impulsive re-initialisation energy booked to "
        f"{name!r} in [{a:.9g}, {b:.9g}) s is not in this reading ({e_read:.6g} J of regular "
        f"conduction): a capacitor loop or inductor cut collapsed inside a step. Read it from "
        f"device_loss_summary(...)['E_impulse_total'] (beside E_total) or "
        f"pulsim.losses.impulse_losses; ReinitRecord.energies holds each device's share.",
        RuntimeWarning, stacklevel=4)


def result_avg(self, probe: str, t0=None, t1=None) -> float:
    """Time average of ``probe`` over [t0, t1] (default: the whole run):
    the trapezoid of the STORED samples (linear between them, from the
    right limit where one is stored) divided by ``t1 - t0``, windows
    clipped exactly. Time-weighted on any grid, unlike ``.mean()``; exact
    for the fixed engine's rule. Where the result stores interval means
    (``res.interval_means``) a reading affine in the state (``v()``, ``i()``
    of R, L, a PWL switch / diode, a voltage source) takes them instead of
    the line: ``engine='exact'`` its closed-form mean of every interval,
    ``integrator='esdirk43'`` its stage quadrature (O(h^4) per step), a
    decimated ``trbdf2`` run the full run's. An in-loop
    ``Recorder(windows=...)`` integrates the exact trajectory on
    ``engine='exact'``; on ``esdirk43`` (store_every 1) it adds these means'
    correction to its line after the run (23.825 -> 23.9994 V on a switched
    node stepped long), on plain ``trbdf2`` it is the line between steps,
    as this is there, except that this skips the right limit at the
    turn-on of a diode trbdf2 held across a capacitor loop (the state before
    the capacitor's dump: :func:`_diode_state.dump_right_limits`), which the
    in-loop window keeps (``p(D1)`` of a flyback with 10 pF across its
    secondary: 6 % apart). A PRODUCT of readings (``p(X)`` = v * i, or a probe
    such as ``v(a)*i(L)``) on ``pwl`` / ``trbdf2`` is the product of its
    factors' lines, integrated exactly per step and per window part
    (:func:`_product_pass`; it was the line through the product's samples,
    off by ``-h/6 * dv * di`` per step: ``p(Q1)`` of a pulsed buck at ``dt`` =
    1e-7 read +2.35e-5), so ``res.integral("p(R)")`` is ``R`` times the exact
    mean square of ``i(R)``. An interval whose two rows are in different
    modes with no right limit between them (trbdf2's 1 ps gate edge, a
    Newton device that turns off inside the step) keeps the samples' line.
    An in-loop ``Recorder`` window keeps the samples' line everywhere. On
    ``engine='dsed'`` and ``esdirk43`` ``p()`` keeps its own form (the exact
    flow, the interval means). A window bound inside an interval that has a mean
    (a decimated run's merged interval, an exact-engine interval) cuts
    that interval's pieces: interpolated, not its exact part (store_every
    = 100 read up to 6e-2 off at such a bound; dsed 7e-6 to 2.3e-4). A device
    current ``i(X)`` also takes the impulse charge the re-initialisation
    records put through ``X`` (``ReinitRecord.charges``, instants
    ``t0 <= t < t1``): a capacitor loop dumped through it inside a step. A
    ``Recorder`` window keeps the regular part only (the records report the
    impulse), so it reads less by that charge. A node voltage ``v(n)``
    likewise takes an inductor cut's volt-seconds (``ReinitRecord.areas``),
    and so does a probe affine in such nodes with constant coefficients
    (``2*v(a) - v(r)``); any other probe of them (``v(a)*v(r)``, ``abs(v(a))``,
    ``min(v(a), 1e9)``) reads its regular part and a RuntimeWarning names it
    once per result (an impulse has no value inside it; a Recorder alike).
    ``p(X)`` keeps the regular part: the impulsive energy booked to ``X``
    (``device_loss_summary``'s ``E_impulse_total``) is not added; a
    RuntimeWarning names it, once per result and device, when it is more
    than 1 % of the reading. An impulse whose instant is within round-off (1e-12 relative) of a
    window boundary belongs to the window that starts there, on every
    engine: adjacent windows add up to the whole."""
    return _stat(self, probe, "avg", t0, t1)


def result_rms(self, probe: str, t0=None, t1=None) -> float:
    """RMS of ``probe`` over [t0, t1]: exact for the line between stored
    samples (``h(a^2 + ab + b^2)/3`` per step; see :meth:`avg`); where
    the result stores an interval's mean, an affine reading is the
    quadratic through its two ends and that mean (O(h^4)); except a
    ``pwl`` step that flips a switch / diode mask without the restart
    rule: the trapezoidal rule's jump at its midpoint, ``h(a^2 + c^2)/2``.
    A record's impulse charge (see :meth:`avg`) is not in it: the RMS of an
    impulse is not finite; its energy is the record's ``dW``."""
    return _stat(self, probe, "rms", t0, t1)


def result_integral(self, probe: str, t0=None, t1=None) -> float:
    """Integral of ``probe`` over [t0, t1] (see :meth:`avg`, impulse
    charges included for a device current)."""
    return _stat(self, probe, "integral", t0, t1)


def result_minmax(self, probe: str, t0=None, t1=None) -> "tuple[float, float]":
    """(min, max) of ``probe`` over [t0, t1], both limits of an event
    inside the window included."""
    return _stat(self, probe, "minmax", t0, t1)   # (two calls warned twice of one window end)


def result_at(self, probe: str, t):
    """``probe`` at time(s) ``t``: linear on the step that holds it, the
    right limit at an event instant where the engine stored one. A scalar
    for a scalar ``t``; an array for an increasing 1-D ``t``."""
    ts = np.asarray(t, dtype=float)
    # a time past the last row, as a window end (_window): within the grid band it is that
    # row; within one step (a pwl run whose t_end is off the dt grid) it is read there with a
    # warning; further out it is refused below with the numbers as given
    flat, last = ts.reshape(-1).copy(), float(self.times[-1])
    over = flat > last
    if over.any():
        from ._result_views import end_band
        band = end_band(self)
        near = over & (flat - last <= max(1e-6 * band, 1e-9 * (last - float(self.times[0]))))
        tail = over & ~near & (flat - last < band)
        if tail.any():
            warnings.warn(f"res.at: time {float(flat[tail].max())!r} is past the last row "
                          f"{last!r}; read at {last!r}", UserWarning, stacklevel=2)
        flat[near | tail] = last
    rec = Recorder("_at", [probe], keep="times", times=tuple(flat))
    _refuse({}, [rec], *_window(self, None, None))
    v = record_result(self, [rec])["_at"].values[probe]
    return float(v[0]) if ts.ndim == 0 else v


# ---- external devices' readings (add-external-device-abi 3.4) -------------

def capacitor_names(caller, names) -> "list[str]":
    """``record_currents=names`` (or declared ``i(C)`` probes' devices) as
    the trace takes them: aliases resolved, a power_mosfet composite's name
    expanded to its linear C_gd / C_ds (its fq_device form has none: the
    name stays, refused as before)."""
    names = list(names)
    if hasattr(caller, "_resolve_alias"):
        for j, n in enumerate(names):
            a = caller._resolve_alias(n)
            if a is not None and a[0] == "branch":
                names[j] = a[1]
    if hasattr(caller, "components"):
        comps = {d.get("name"): d for d in caller.components()}
        names = list(dict.fromkeys(m for n in names for m in (
            [f"{n}{s}" for s in (".cgd", ".cds")
             if comps.get(f"{n}{s}", {}).get("kind") == "capacitor"]
            if comps.get(n, {}).get("kind") == "power_mosfet"
            and not comps[n].get("params", {}).get("fq_device") else [n])))
    return names


def simulate_recording_currents(simulate: Callable[..., Any], kw: dict, names) -> Any:
    """simulate(record_currents=names): the names are the run's on this
    thread until its trace takes them (the kernel's `_XdevTrace.wanted`
    reads them: no cost without); a route that attaches no trace refuses."""
    from ._refusal import unsupported
    names = [names] if isinstance(names, str) else [str(n) for n in names]
    names = capacitor_names(getattr(kw.get("builder"), "builder", kw.get("builder")), names)
    if not names:   # asks for nothing (or a composite without linear capacitors)
        kw["record_currents"] = None
        return _run_at_user_frame(simulate, kw)
    prev = _pulsim._XdevTrace._swap_record_currents(names)
    try:
        res = _run_at_user_frame(simulate, kw)
    finally:
        left = _pulsim._XdevTrace._swap_record_currents(prev)
    if left:
        raise unsupported(
            str(getattr(res, "engine_used", "") or ""), "record_currents",
            f"simulate(record_currents={names!r}): this run's route (a C++ block "
            "chain or a raw-driver control graph) records no capacitor current; "
            "run it without them, or read res.derived.i_smooth")
    return res


def attach_xdev_trace(sim):
    """Called by simulate()'s Simulation routes after the recorders: trace
    the external devices added with ``record=True``, the stored-charge
    kernel kinds and the capacitors ``record_currents=`` names. Returns the
    trace or None (none of them: nothing is attached). A capacitor a declared
    probe reads (``builder.add_probe("i(C)")``) is recorded exactly as
    ``record_currents=["C"]`` records it."""
    if not _pulsim._XdevTrace.wanted(sim.builder):   # no Python work on a run without
        return None
    b = sim.builder
    caps = list(_pulsim._XdevTrace._swap_record_currents([]))   # this run's: a nested run's are its own
    if b.probes():
        # probes 7.4: a declared i(C) is record_currents=["C"] (one table, one law)
        from ._probes import declared_capacitors
        caps += [n for n in declared_capacitors(b, b.probes()) if n not in caps]
        if not caps and not _pulsim._XdevTrace.wanted(b, declared=False):
            return None   # every declared probe is a function of the stored row
    tr = _pulsim._XdevTrace()
    if caps:
        tr.record_capacitors(b, caps)
    sim.set_xdev_trace(tr)
    return tr


def result_device_output(self, name: str, key: str):
    """``key`` of the external device ``name`` at every stored sample:
    ``'i(<pin>)'`` (the current INTO the device at that pin, its law's
    ``f`` plus the committed ``dq/dt``), ``'power'`` (the sum of pin voltage
    times pin current) or one of the model's named outputs (evaluated with
    the state committed at that step). The device must be added with
    ``record=True`` and the run must go through pwl or trbdf2."""
    from ._refusal import unsupported
    tr = getattr(self, "_xdev_trace", None)
    b = getattr(self, "_builder", None)
    if (tr is None or name not in tr.names()) and b is not None and any(
            d.get("name") == name and d.get("kind") in ("pmsm_mna", "induction_machine_mna")
            for d in b.components()):
        # 9.1: a machine phase's reading is a function of the state (its solved
        # current): the kernel evaluates it on demand, nothing is recorded
        cols = ["i(from)", "i(to)", "power"]
        if key not in cols:
            raise KeyError(f"device_output({name!r}, {key!r}): no such reading; "
                           f"the device has {cols}")
        i, pw = _pulsim.static_device_readings(
            b.graph, b.pool, np.asarray(self.states, dtype=float), b.branch_index_of(name))
        return np.asarray({"i(from)": i, "i(to)": -np.asarray(i), "power": pw}[key], dtype=float)
    if tr is None:
        raise unsupported(
            "", "device_output",
            f"device_output({name!r}, {key!r}): this result carries no "
            "external-device trace (add the device with record=True and run "
            "it on engine='pwl' or 'trbdf2')", device=name, kind="external_device")
    cols = list(tr.columns(name))
    if key not in cols:
        raise KeyError(f"device_output({name!r}, {key!r}): no such reading; "
                       f"the device has {cols}")
    c = cols.index(key)
    t = np.asarray(self.times, dtype=float)
    tt = np.asarray(tr.times, dtype=float)
    vals = np.asarray(tr.values(name))[:, c] if tt.size else np.empty(0)
    idx = np.searchsorted(tt, t)
    hit = np.zeros(t.size, dtype=bool)
    inside = idx < tt.size
    hit[inside] = tt[idx[inside]] == t[inside]
    out = np.empty(t.size)
    out[hit] = vals[idx[hit]]
    miss = np.flatnonzero(~hit)
    if miss.size and miss[0] == 0:   # the run's start: no step ends there
        x0 = np.asarray(self.states, dtype=float)[0]
        out[0] = tr.start_row(name, x0, float(t[0]))[c]
        miss = miss[1:]
    if miss.size:
        raise unsupported(
            "", "device_output",
            f"device_output({name!r}, {key!r}): {miss.size} stored sample(s) "
            f"(first at t = {t[miss[0]]!r}) are not accepted steps of the run",
            device=name, kind="external_device")
    return out
