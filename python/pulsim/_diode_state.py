"""Per-sample conduction state of every PWL switched diode in a result.

One source of truth for :meth:`SimulationResult.i`,
:func:`pulsim.device_loss_summary` and :func:`pulsim.device_thermal_summary`.

Why the voltage cannot say
--------------------------
``SwitchedDiode`` (``core/include/pulsim/models/switched_diode.hpp``) is,
PSIM-style, ``g_on`` in series with its forward drop ``V_f`` while ON
(``i = g_on·(v_D − V_f)``, so ``v_D = V_f + i/g_on``) and a plain ``g_off``
while OFF (no offset). ``V_th`` only enters the decision (OFF -> ON iff
``v_D >= V_on = max(V_th, V_f)``, ``V_th`` itself when ``V_f = 0``; ON stays
iff ``g_on·(v_D − V_f) > 0``). With ``V_th > V_f`` a diode carrying 48 A at
``g_on = 1e3`` sits at ``V_f + 48 mV``, inside ``V_f < v_D < V_on``, where
BOTH states are self-consistent. The old rule ``closed = v_D > V_th``
reported such a diode idle (0 A, 0 W).

What this module reads instead
------------------------------
The kernel records, with every stored sample, the switch / diode mask it
STAMPED for the solve that produced that sample
(``SimulationResult.switch_states``, ``core/include/pulsim/solver/
result.hpp``). The branch current is then exact by construction::

    i_D[k] = (g_on * (v_D[k] - V_f) if switch_states[k, bit]
              else g_off * v_D[k])

on every engine that writes the record: ``engine='pwl'`` (including the
event-iterated, sub-step-corrected and dt-retried steps — the record is the
LAST solve of the step), ``engine='auto'`` / ``'trbdf2'`` (an event landing
is a real trap solve under the PRE-commutation mask, and is recorded as
such — no phantom ``g_on·(v_D − V_f)`` from the post-flip bits) and
``engine='dsed'`` (each full MNA sample is reconstructed through its own
mode mask). Nothing is inferred, so a snubber across the diode, an ideal
transformer, a VCVS probe or any other device on the diode's nodes changes
nothing.

``result.switch_states_unsolved[k]`` flags the rare sample whose state was
not a solve under its recorded mask (a sample 0 seeded from
``initial_state``); the recorded mask there is the bits the solver carried
in, which say nothing about the solve that produced the state, so the row
has no defined current: ``result.i()`` returns the first solved sample's
value there and the loss and thermal summaries start at that sample
(``_result_views.solved_part``). The trace below keeps the carried bits.

When a result carries no record (a hand-built result, a stitched
``AdaptiveResult`` whose segments lacked it, the DSED Python-adapter path),
the state is replayed from the kernel's commutation rule on the stored
samples (OFF -> ON at ``v_D >= V_on``, ON -> OFF at ``v_D <= V_f``) and a
``RuntimeWarning`` names the reason. That replay is the legacy fallback,
not a second source of truth: it misses a turn-on the event iteration
resolved inside one step, which is exactly why the record exists.
"""
from __future__ import annotations

import math
import warnings
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import _result_views as _views
from . import _scale
from ._probes import law_current


@dataclass
class DiodeStateTrace:
    """Per-sample conduction state of one switched diode.

    ``closed[k]`` is True when the ON stamp (``g_on``) produced sample
    ``k``; ``current = g_on·(v − V_f) if closed else g_off·v`` is then
    the branch current the solver actually carried. ``recorded`` is False
    when ``closed`` had to be replayed (no kernel record).

    ``v_start`` / ``closed_start`` are the same at the START of the step
    after each sample (``_result_views.step_start_states``): equal to
    ``v`` / ``closed`` except where ``engine='dsed'`` fired an event at
    the sample, whose stored row is the left limit. Time integrals run
    each step from ``current_start[k-1]`` to ``current[k]``."""

    branch_id: int
    name: str
    g_on: float
    g_off: float
    V_th: float
    v: np.ndarray
    closed: np.ndarray
    recorded: bool = True
    n_rule_violations: int = 0
    max_violation_V: float = 0.0
    violation_t_range: Tuple[float, float] = (float("nan"), float("nan"))
    v_start: Optional[np.ndarray] = field(default=None, repr=False)
    closed_start: Optional[np.ndarray] = field(default=None, repr=False)
    V_f: float = 0.0
    # An ideal branch-form diode (R_on = 0) solves its current as an
    # unknown: that column, and its step-start values, replace the law.
    i_branch: Optional[np.ndarray] = field(default=None, repr=False)
    i_branch_start: Optional[np.ndarray] = field(default=None, repr=False)
    # The kernel's reading of the conductance-form law under ``closed`` /
    # ``closed_start`` (``_probes.law_current``, probes 10.2), set by _build;
    # plain class attributes, not fields: simulate()'s bytecode ratchet
    # counts the dataclass __init__.
    i_law = None
    i_law_start = None
    # (builder, name, branch_id, result ref, closed, states_s, closed_s): both
    # laws are read on first use (simulate()'s trbdf2 rule check needs a few
    # rows only). The result is held weakly: the kernel's states / times are
    # views whose base is the result, and the result caches this trace, a
    # cycle through numpy arrays the collector cannot see.
    _law = None
    # (memo, from node, to node, mask bit, branch column or None): the step starts
    # (v_start, closed_start, i_branch_start and _law's start part), computed on
    # first use (_load_starts); simulate()'s bytecode ratchet reads none of them.
    _starts = None
    # weak ref to the result, set by _build: conducting reads its times
    _ref = None
    _messages: List[str] = field(default_factory=list, repr=False)

    def __getattr__(self, name: str):
        # only while the start fields are pending (_build deleted them)
        st = self.__dict__.get("_starts")
        if st is None or name not in ("v_start", "closed_start", "i_branch_start"):
            raise AttributeError(name)
        self._load_starts()
        return self.__dict__[name]

    def __dir__(self):
        pend = ("v_start", "closed_start", "i_branch_start") if self.__dict__.get("_starts") else ()
        return sorted(set(super().__dir__()) | set(pend))

    def _load_starts(self) -> None:
        memo, f, to, bit, col = self.__dict__.pop("_starts")
        states_s, rec_s = memo()
        self.v_start, self.closed_start, self.i_branch_start = self.v, self.closed, None
        if states_s is None:
            return
        self.v_start = (_views.node_voltage_trace(states_s, f)
                        - _views.node_voltage_trace(states_s, to))
        self.closed_start = np.asarray(rec_s[:, bit], dtype=bool)
        if col is not None:
            self.i_branch_start = np.array(states_s[:, col], dtype=float)
        elif self._law is not None:
            # states_s only when it is its own (owned) array: else the view
            self._law = self._law[:5] + (states_s, self.closed_start)

    def __post_init__(self) -> None:
        if self.v_start is None:
            self.v_start = self.v
        if self.closed_start is None:
            self.closed_start = self.closed

    @property
    def v_off(self) -> np.ndarray:
        """Stamped series offset per sample (``V_f`` while ON, else 0)."""
        return np.where(self.closed, self.V_f, 0.0)

    @property
    def v_off_start(self) -> np.ndarray:
        return np.where(self.closed_start, self.V_f, 0.0)

    @property
    def current(self) -> np.ndarray:
        if self.i_branch is not None:
            return self.i_branch
        if isinstance(self.g_on, np.ndarray) or isinstance(self.V_f, np.ndarray):
            if not isinstance(self.V_f, np.ndarray) and not self.V_f:
                return np.where(self.closed, self.g_on, self.g_off) * self.v
            return np.where(self.closed, self.g_on * (self.v - self.V_f),
                            self.g_off * self.v)
        if self.i_law is None and self._law is not None:
            self.i_law = self._read_law(False)
        return self.i_law

    @property
    def current_start(self) -> np.ndarray:
        """Branch current at the start of the step after each sample."""
        if self.i_branch is not None:
            return (self.i_branch_start if self.i_branch_start is not None
                    else self.i_branch)
        if isinstance(self.g_on, np.ndarray) or isinstance(self.V_f, np.ndarray):
            if self.closed_start is None:
                return self.current
            if not isinstance(self.V_f, np.ndarray) and not self.V_f:
                return np.where(self.closed_start, self.g_on, self.g_off) * self.v_start
            return np.where(self.closed_start,
                            self.g_on * (self.v_start - self.V_f),
                            self.g_off * self.v_start)
        if self.__dict__.get("_starts") is not None:
            self._load_starts()
        if self.i_law_start is None and self._law is not None and self._law[6] is not None:
            self.i_law_start = self._read_law(True)
        return self.i_law_start if self.i_law_start is not None else self.current

    def _read_law(self, start: bool) -> np.ndarray:
        b, name, bid, ref, closed, states_s, c_s = self._law
        result = ref()
        if result is None:
            raise RuntimeError(f"diode {name!r}: its result was released before its "
                               "current was read")
        states = states_s if start else _views.states_as_array(result)
        return law_current(b, name, bid, states, _views.times_as_array(result),
                           c_s if start else closed, result=result)

    @property
    def conducting(self) -> np.ndarray:
        """Per-STEP conduction flag: element ``k`` describes the step
        ``(t[k-1], t[k]]`` that produced sample ``k`` (element 0 the
        initial point), for right-hold time weighting
        (``pulsim.losses._time_fraction``).

        A step conducts when its stamp is ON AND the diode carries a
        material forward current (``g_on·(v_D − V_f) > 1e-6 · i_peak``) at
        EITHER end of it:

        * either end, because the step that carries the current down
          to its zero ends at ``v_D ≈ 0`` (``engine='auto'`` lands the
          turn-off ON the current zero, at ``v_D ≈ -4e-9 V``); judging
          the step by that end alone dropped whole ON steps;
        * a material current, because a stamp left ON at the boundary
          is not conduction a duty cycle should count:
          ``engine='auto'`` rides a V_th = 0 diode ON at
          ``v_D ≈ -3e-10 V``, and the fixed engine chatters a V_th = 0
          diode ON/OFF at ``v_D ≈ 1e-10 V`` (≈ 1e-7 A).

        A step that ENDS where the ON and OFF stamps would carry the
        same, immaterial current (``g_on·|v_D|`` below the threshold)
        keeps the state of the step before it: on the fixed engine the
        step in which a current crosses zero is stored with the OFF
        stamp its event iteration settled on, although it conducted
        until the zero.

        A step counted by its START alone (material forward current
        ``i0`` at the start, none at the end) is time-weighted: the
        current is taken to keep falling at the rate of the step that led
        into that start, so it lasts ``i0 / fall`` into the step, and the
        step counts only when that reaches its midpoint. The step's
        boolean then errs by at most half a step per turn-off. The step
        counts whole without a falling incoming step, without the
        result's times, or when its end row is the diode's own turn-off
        landing (stamp ON there and OFF on the next row: the engine
        located the zero at that end, ``voltage_doubler`` on pwl). The case this decides: the fixed engine's
        right-limit row after a commutation holds the residual a located
        current zero leaves (``boost_pfc_open_loop``: 5e-5 A of a 25 A
        peak, falling at 6e4 A/s, gone in ~1 ns) and the either-end rule
        counted the whole 2 us step after it as conduction. The stamped
        mask cannot decide instead: it stays ON over those steps (and
        across the chatter above)."""
        closed = np.asarray(self.closed, dtype=bool)
        if closed.size == 0:
            return closed.copy()
        i_pk = float(np.max(np.abs(self.current)))
        thr = max(1e-12, 1e-6 * i_pk)
        if self.i_branch is not None:
            # ideal (R_on = 0) branch form: g_on = inf, v = V_f when ON
            # (inf·0 = NaN); the solved current is the forward current.
            i_fwd = np.asarray(self.current, dtype=float)
            i_start = np.asarray(self.current_start, dtype=float)
        else:
            i_fwd = self.g_on * (np.asarray(self.v, dtype=float) - self.V_f)
            # A step's start is the right limit of the sample before it
            # (v_start; the sample itself except at a DSED event).
            i_start = self.g_on * (np.asarray(self.v_start, dtype=float) - self.V_f)
        fwd = i_fwd > thr
        fwd_start = i_start > thr
        either = fwd.copy()
        either[1:] |= fwd_start[:-1]
        res = self._ref() if self._ref is not None else None
        t = _views.times_as_array(res) if res is not None else None
        if t is not None and t.size == closed.size:
            # start rows j (j >= 1) of steps j+1 counted by their start alone
            j = np.flatnonzero(fwd_start[1:-1] & ~fwd[2:]) + 1
            j = j[fwd_start[j - 1]]   # the incoming step started conducting
            h_in = t[j] - t[j - 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                fall = (i_start[j - 1] - i_fwd[j]) / h_in
                short = (h_in > 0) & (fall > 0) & (i_start[j] / fall < 0.5 * (t[j + 1] - t[j]))
            # ... unless the end row is this diode's own turn-off landing (ON
            # there, OFF after): the engine located the current zero AT that end
            k = np.minimum(j + 2, closed.size - 1)
            short &= ~(closed[j + 1] & ~closed[k] & (j + 2 < closed.size))
            either[j[short] + 1] = False
        stamp = closed.copy()
        stamp[1:] |= closed[:-1] & (np.abs(i_fwd[1:]) <= thr)
        return stamp & either

    def warn(self, stacklevel: int = 3) -> None:
        """Emit one ``RuntimeWarning`` per problem found."""
        for msg in self._messages:
            warnings.warn(msg, RuntimeWarning, stacklevel=stacklevel + 1)


# no class-level defaults: a start field _build left pending loads in __getattr__
# (__init__ keeps its own defaults)
for _f in ("v_start", "closed_start", "i_branch_start"):
    delattr(DiodeStateTrace, _f)
del _f


def turn_on_voltage(V_th: float, V_f: float) -> float:
    """``SwitchedDiode::turn_on_voltage``: ``V_th`` at ``V_f = 0``, else
    ``max(V_th, V_f)``."""
    return V_th if V_f == 0.0 else max(V_th, V_f)


def _replay_kernel_rule(v: np.ndarray, V_th: float,
                        V_f: float = 0.0) -> np.ndarray:
    """Legacy fallback: the kernel's commutation rule replayed on the
    stored samples — ON where ``v >= V_on`` (and ``v > V_f``), OFF where
    ``v <= V_f``, the previous state inside the band (initially OFF)."""
    n = v.size
    st = np.full(n, -1, dtype=np.int8)
    st[(v > V_f) & (v >= turn_on_voltage(V_th, V_f))] = 1
    st[v <= V_f] = 0
    idx = np.where(st >= 0, np.arange(n), -1)
    np.maximum.accumulate(idx, out=idx)
    return np.where(idx >= 0, st[np.clip(idx, 0, None)], 0).astype(bool)


def _cache_key(result, times) -> tuple:
    return (int(times.size),
            float(times[0]) if times.size else 0.0,
            float(times[-1]) if times.size else 0.0)


def diode_state_traces(builder, result, *,
                       switch_fn: Optional[Callable[[float], Any]] = None,
                       ) -> Dict[int, DiodeStateTrace]:
    """Conduction state of every switched diode, from the kernel's
    stamped-mask record (``switch_fn`` is accepted for signature
    compatibility and not used: a diode's state is solver-owned).

    Returns ``{branch_id: DiodeStateTrace}``. Cached on ``result``."""
    del switch_fn
    states = _views.states_as_array(result)
    times = _views.times_as_array(result)
    key = _cache_key(result, times)
    cached = getattr(result, "_diode_state_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    traces = _build(builder, result, states, times)
    try:
        result._diode_state_cache = (key, traces)
    except AttributeError:  # pragma: no cover — slotted result type
        pass
    return traces


def diode_state_trace(builder, result, branch_id: int, *,
                      switch_fn: Optional[Callable[[float], Any]] = None,
                      warn: bool = True,
                      stacklevel: int = 3) -> DiodeStateTrace:
    """The :class:`DiodeStateTrace` of one diode; warns if asked, ONCE
    per result and diode.

    Python's default filter shows a warning once per call site, so a
    script that read ``res.i("D1")`` on four lines printed the same
    missed-commutation warning four times, and a fifth time from
    ``device_loss_summary``. The diodes already warned about are kept
    on the result (on the full result, not on the
    :func:`_result_views.solved_part` view of it); a result that
    accepts no attributes warns on every call."""
    tr = diode_state_traces(builder, result, switch_fn=switch_fn)[
        int(branch_id)]
    if warn and tr._messages:
        owner = (result._result if isinstance(result, _views._SolvedPart)
                 else result)
        seen = getattr(owner, "_diode_warnings_emitted", None)
        if seen is None:
            seen = set()
            try:
                owner._diode_warnings_emitted = seen
            except AttributeError:  # pragma: no cover — slotted result
                seen = None
        if seen is None or int(branch_id) not in seen:
            if seen is not None:
                seen.add(int(branch_id))
            for msg in tr._messages:
                warnings.warn(msg, RuntimeWarning, stacklevel=stacklevel)
    return tr


def dump_right_limits(result, idx: np.ndarray) -> "np.ndarray | None":
    """Which right limits (``result.right_limit_index`` entries ``idx``) a
    time integral keeps, or None: all. A trbdf2 right limit where a diode
    the run held against its rule turns ON with its voltage unchanged is
    dropped: a capacitor loop pins that voltage (10 pF across a flyback's
    secondary), so the limit is the state BEFORE the capacitor's dump
    through ``g_on`` (V_th·g_on = 700 A, tau 10 fs), and a line from it
    over the next step (0.7 ps) read 1.6e-10 J of diode loss per turn-on
    where the dump holds 2.45e-12 J, which ``engine='dsed'`` books in its
    ``capacitor_loop`` record, not in ``p()``. A turn-on that does not
    pin its voltage drops it to ``i / g_on`` (far below 1e-3 of it)."""
    if getattr(result, "engine_used", None) != "trbdf2" or idx.size == 0:
        return None
    builder = getattr(result, "_builder", None)
    rl = getattr(result, "right_limit_states", None)
    rm = getattr(result, "right_limit_switch_states", None)
    if builder is None or rl is None or rm is None:
        return None
    try:   # a diagnostic reader: a result it cannot read keeps every limit
        held = [tr for tr in diode_state_traces(builder, result).values()
                if tr.n_rule_violations]
        if not held:
            return None
        st = _views.states_as_array(result)
        rec = _views.recorded_switch_states(result, builder)[0]
        rl = np.asarray(rl, dtype=float).reshape(idx.size, -1)
        rm = np.asarray(rm, dtype=bool).reshape(idx.size, -1)
        if rec is None or rl.shape[1] != st.shape[1] or rm.shape[1] != rec.shape[1]:
            return None
        bits = _views.switch_bits_by_branch(builder)
        nv = _views.node_voltage_trace
        drop = np.zeros(idx.size, dtype=bool)
        for tr in held:
            bit = bits.get(tr.branch_id, -1)
            if bit < 0:
                continue
            br = builder.graph.branches[tr.branch_id]
            vl = nv(st[idx], br["from_"]) - nv(st[idx], br["to"])
            vr = nv(rl, br["from_"]) - nv(rl, br["to"])
            drop |= (~rec[idx, bit] & rm[:, bit]
                     & (np.abs(vr - vl) <= 1e-3 * np.abs(vl)))
    except (AttributeError, TypeError, ValueError, IndexError, KeyError):
        return None
    return ~drop if drop.any() else None


def _event_sample_mask(result, times: np.ndarray) -> np.ndarray:
    """Samples stored at a commutation record's time (trbdf2 event
    landings, committed under the PRE-flip mask just past the
    crossing) or at an event-iteration breach (the fixed engine kept
    the last solve without converging) — where the kernel's own rule
    legitimately does not hold for the stored stamp, within the
    envelope ``_build`` bounds it by."""
    n = times.size
    out = np.zeros(n, dtype=bool)
    if not n:
        return out
    ts: List[float] = []
    if getattr(result, "engine_used", None) == "trbdf2":
        ts += [float(ev.t_estimated)
               for ev in (getattr(result, "commutation_events", []) or [])]
    ts += [float(br.t)
           for br in (getattr(result, "event_iteration_breaches", []) or [])]
    if ts:
        q = np.asarray(ts, dtype=float)
        k = np.clip(np.searchsorted(times, q), 0, n - 1)
        hit = times[k] == q
        out[k[hit]] = True
        # A zero-time cascade can store several samples at one t.
        for kk in k[hit].tolist():
            j = kk + 1
            while j < n and times[j] == times[kk]:
                out[j] = True
                j += 1
    return out


def _gate_edge_limits(result, times):
    """trbdf2's gate-edge right limits ``(index, states)``, or None: the
    stored right limits minus those at a diode event (which show the event
    in the trace only, ``_views.step_start_limits``). Read once per run."""
    if (getattr(result, "gate_edge_right_limits", -1) == 0
            or getattr(result, "engine_used", None) != "trbdf2"):
        return None
    rl = getattr(result, "right_limit_index", None)
    rs = getattr(result, "right_limit_states", None)
    if rl is None or rs is None or times.size < 2:
        return None
    rl = np.asarray(rl, dtype=np.int64)
    rs = np.asarray(rs, dtype=float)
    if rl.size == 0 or rs.size % rl.size:
        return None
    rs = rs.reshape(rl.size, -1)
    use = _views.step_start_limits(result, rl)
    if use is not None:
        rl, rs = rl[use], rs[use]
    return (rl, rs) if rl.size else None


def _exempt_edge_layer(edge, times, v, closed, V_f, V_on, exempt, nodes) -> None:
    """trbdf2's gate-edge layer: a diode the edge's settle flipped
    (decided on the post-edge probe) whose own rule still forbids the new
    bit at the edge, for attoseconds (case A: Dl OFF at v_D = 0.71 V >
    V_f = 0.7 V for ~30 as after Sh turns on, while the voltage falls
    through V_f). The samples right after an edge row (right_limit_index)
    with the flipped bit, a violation that only shrinks from the one at
    the edge's right limit, and within 1e-9 of the run's span of the edge
    are that layer, not a missed commutation; the first sample that breaks the run ends it.
    Marks them in ``exempt``. ``edge``: ``_gate_edge_limits``."""
    if edge is None:
        return
    rl, rs = edge
    v_rl = _views.node_voltage_trace(rs, nodes[0]) - _views.node_voltage_trace(rs, nodes[1])
    n = times.size
    span_dt = 1e-9 * float(times[-1] - times[0])
    dv = np.where(closed, V_f - v, v - V_on)   # the violation of the stamped bit
    ok = (rl >= 0) & (rl < n - 1)
    k1 = np.where(ok, rl + 1, 0)
    # only an edge whose next sample flipped the bit and violates it can start a run
    cand = np.flatnonzero(ok & (closed[k1] != closed[np.where(ok, rl, 0)]) & (dv[k1] > 0))
    for r, k in zip(cand.tolist(), rl[cand].tolist()):
        left = bool(closed[k])
        v_on_k = V_on[k] if isinstance(V_on, np.ndarray) else V_on
        v_f_k = V_f[k] if isinstance(V_f, np.ndarray) else V_f
        last = (v_rl[r] - v_on_k) if left else (v_f_k - v_rl[r])   # the new bit's, at x(t_e+)
        j = k + 1
        while (j < n and bool(closed[j]) != left and 0 < dv[j] <= last
               and times[j] - times[k] <= span_dt):
            exempt[j] = True
            last = dv[j]
            j += 1


def _on_landings_in_envelope(tr, on_land, rest, states, times,
                             ohmic: bool = False) -> np.ndarray:
    """The ON landings (``on_land``) whose |current| is at most the largest
    on any other solved sample (``rest``). The kernel's law is read at those
    rows plus the ON sample of the largest v_D first, and at every row only
    when that one does not bound them (the law of a row depends on that row
    alone, so a subset reads the same values): the same verdicts as
    ``|i| <= max(|i[rest]|)`` (a NaN anywhere takes the full read).

    ``ohmic``: a branch-form diode with a finite ``R_on``, whose law reads its
    SOLVED branch current, not ``v_D``: a stored ``v_D`` that current does not
    explain (``g_on·|v_D − V_f|`` above it) would pass unseen, so ``|i|`` is
    the larger of the two on its ON rows."""
    rows = np.flatnonzero(on_land)
    if (rows.size and not ohmic and tr._law is not None and tr.i_law is None
            and not isinstance(tr.g_on, np.ndarray)
            and not isinstance(tr.V_f, np.ndarray)
            and math.isfinite(tr.g_on) and math.isfinite(tr.g_off)
            and np.isfinite(states).all()):
        k = int(np.where(rest & tr.closed, tr.v, -np.inf).argmax())
        if rest[k] and tr.closed[k]:
            b, name, bid, ref = tr._law[:4]
            rows = np.append(rows, k)
            i = np.abs(law_current(b, name, bid, states[rows], times[rows],
                                   tr.closed[rows], result=ref()))
            if i[-1] >= i[:-1].max():
                return on_land
    i_abs = np.abs(tr.current)
    if ohmic:
        # ON rows only: an OFF row's v_D is its blocking voltage, not a current
        i_abs = np.where(tr.closed, np.fmax(
            i_abs, tr.g_on * np.abs(np.asarray(tr.v, dtype=float) - tr.V_f)), i_abs)
    i_env = float(i_abs[rest].max()) if rest.any() else 0.0
    return on_land & (i_abs <= i_env)


def _build(builder, result, states, times) -> Dict[int, DiodeStateTrace]:
    comps = list(builder.components())
    diodes = [c for c in comps if c.get("kind") == "diode"]
    if not diodes:
        return {}
    n = int(times.size)
    node_v = _views.node_voltage_trace
    rec, why = _views.recorded_switch_states(result, builder)
    bits = _views.switch_bits_by_branch(builder) if rec is not None else {}
    # The commanded gate per sample (add-pwl-igbt-and-thyristor 2.2): the
    # missed-turn-on check of a gated device reads it.
    gates = getattr(result, "gate_states", None) if rec is not None else None
    if gates is not None:
        gates = np.asarray(gates, dtype=bool)
        if gates.shape != np.shape(rec):
            gates = None
    memo: list = []

    def starts():   # the step starts, once per run, on the first trace that reads them
        # (the result held weakly, and only owned arrays kept: see _law below)
        if not memo:
            res = ref()
            if res is None:
                raise RuntimeError("a diode trace's result was released before its step "
                                   "starts were read")
            st = _views.states_as_array(res)
            rc = _views.recorded_switch_states(res, builder)[0]
            st_s, rc_s = _views.step_start_states(res, st, rc)
            memo.extend((None, None) if st_s is st else (st_s, rc_s))
        return memo
    unsolved = _views.recorded_unsolved(result, n) if rec is not None \
        else np.zeros(n, dtype=bool)
    landing = _event_sample_mask(result, times) & ~unsolved
    rest = ~landing & ~unsolved
    # A landing is the PRE-flip stamp solved just past its crossing, so
    # the rule fails there only by what the crossing allows. One that
    # leaves the run's own envelope (below) is not a landing artefact
    # but a state the circuit never reaches otherwise — a gate edge
    # 1 ulp after a resume's t_start stored a buck's D1 ON across M1
    # turning on (24 kA, i_peak 25 A elsewhere) — and is checked.
    # Measured over the suite's diode circuits: legitimate landings sit
    # at |i|/i_env <= 1.0015 (that one inside a run already warned for
    # 25 held samples) and v/v_env <= 0.17 (a source stepping 2.9 V
    # across V_th); that shoot-through sits at |i|/i_env ~ 950.
    n_nodes = int(getattr(getattr(builder, "graph", None), "num_nodes", 0))
    # read only when the run has a landing (1.2 ms at 100k rows; pwl has none)
    v_env = float(np.abs(states[rest][:, :n_nodes]).max()) \
        if n_nodes and rest.any() and landing.any() else 0.0
    engine = getattr(result, "engine_used", "?")
    try:
        ref = weakref.ref(result)
    except TypeError:   # a duck-typed result without weakref support
        ref = lambda: result  # noqa: E731

    edge = False   # _gate_edge_limits, read only once a rule check needs it
    out: Dict[int, DiodeStateTrace] = {}
    for d in diodes:
        bid = int(d["branch_id"])
        prm = d.get("params", {}) or {}
        g_on = float(prm.get("g_on", float("nan")))
        g_off = float(prm.get("g_off", float("nan")))
        V_th = float(prm.get("V_th", 0.0))
        V_f = float(prm.get("V_f", 0.0))
        V_on = turn_on_voltage(V_th, V_f)
        f, to = d["nodes"]
        v = node_v(states, int(f)) - node_v(states, int(to))
        name = str(d.get("name", ""))
        from .loss_tables import feedback_params_series as _fb_params
        g_on_eff, V_f_eff = _fb_params(result, name, times, g_on, V_f)
        if isinstance(V_f_eff, np.ndarray):
            v_th_margin = max(0.0, V_th - V_f)
            V_th_eff = V_f_eff + v_th_margin
            V_on_eff = np.where(V_f_eff == 0.0, V_th_eff,
                                np.maximum(V_th_eff, V_f_eff))
        else:
            V_on_eff = V_on
        bit = bits.get(bid)
        if rec is not None and bit is not None:
            closed = np.asarray(rec[:, bit], dtype=bool)
            tr = DiodeStateTrace(branch_id=bid, name=name, g_on=g_on_eff,
                                 g_off=g_off, V_th=V_th, v=v,
                                 closed=closed, recorded=True, V_f=V_f_eff)
            col = None
            if isinstance(V_f_eff, np.ndarray):
                tr._v_th_margin = max(0.0, V_th - V_f) if V_f else max(V_th, 0.0)
            if prm.get("branch_form") and not np.isfinite(g_on):
                col = int(builder.pool.branch_var_id_for_switch(bid, builder.graph))
                # copies: a view's base is the result, and this trace is cached on it
                # (a cycle through an ndarray the collector cannot see: the result leaked)
                tr.i_branch = np.array(states[:, col], dtype=float)
            else:
                tr._law = (builder, name, bid, ref, closed, None, None)
            tr._ref = ref
            del tr.v_start, tr.closed_start, tr.i_branch_start
            tr._starts = (starts, int(f), int(to), bit, col)
        else:
            reason = why if rec is None else (
                "its mask bit could not be resolved from the builder")
            if "gate" in prm:
                # The replay knows no gate: a gated-off IGBT blocking
                # 400 V would read as conducting kiloamperes.
                raise ValueError(
                    f"{name!r} is a gated PWL device and the result carries "
                    f"no record of the stamped mask ({reason}); its "
                    "conduction state cannot be replayed from voltages. "
                    + _views.record_advice(result))
            closed = _replay_kernel_rule(v, V_th, V_f)
            tr = DiodeStateTrace(branch_id=bid, name=name, g_on=g_on,
                                 g_off=g_off, V_th=V_th, v=v,
                                 closed=closed, recorded=False, V_f=V_f)
            tr._law = (builder, name, bid, ref, closed, None, None)
            tr._ref = ref
            in_band = (v > V_f) & (v < V_on)
            tr._messages.append(
                f"diode {name!r}: the result carries no record of the "
                f"switch / diode mask the solver stamped ({reason}), so "
                f"its conduction state was replayed from the kernel's "
                f"commutation rule on the stored samples (ON at "
                f"v_D >= V_on = {V_on:g} V, OFF at v_D <= V_f = "
                f"{V_f:g} V). "
                f"{int(in_band.sum())} of {n} samples sit inside the "
                f"V_f < v_D < V_on band, where that replay cannot see a "
                f"turn-on the solver resolved within one step; the "
                f"reported current, duty and loss there may be wrong. "
                f"To get the record, {_views.record_advice(result)}")
        # The kernel's own rule, checked against what it stamped. Not a
        # reporting problem — the current above is what the solver
        # carried — but a held-across-the-threshold state means the
        # engine missed a commutation, which the user must hear about.
        if tr.recorded and n:
            # Envelope of a landing: an ON stamp carries no more current
            # than the diode carries on any other solved sample; an OFF
            # stamp holds no more forward voltage than any node reaches.
            # An ON landing's exemption decides a verdict only where it is
            # reverse-biased (on_rev below): the envelope is read there alone.
            exempt = unsolved | (landing & ~closed & (v <= v_env))
            need = landing & closed & (v - V_f_eff < -1e-3)
            # an ideal branch-form diode (R_on = 0) sits AT V_f when ON: a reverse-biased
            # ON row is no landing artefact, whatever its solved current reads
            if need.any() and not (prm.get("branch_form") and not math.isfinite(g_on)):
                exempt |= _on_landings_in_envelope(
                    tr, need, rest, states, times,
                    bool(prm.get("branch_form")) and math.isfinite(g_on))
            # A gated device (IGBT, GTO, thyristor) blocks forward
            # voltage while its gate is off: OFF under forward bias is
            # its law, not a missed turn-on. With its gate ON it is a
            # missed turn-on like a diode's; without a gate record, not
            # judged.
            off_fwd = ~exempt & ~closed & (v - V_on_eff > 1e-3) & (v > 1e-3)
            if "gate" in prm:
                if gates is not None and bit is not None:
                    off_fwd &= gates[:, bit]
                else:
                    off_fwd[:] = False
            on_rev = ~exempt & closed & (v - V_f_eff < -1e-3)
            viol = off_fwd | on_rev
            if viol.any():
                # trbdf2's gate-edge layer exempts samples only: read once a check fails
                if edge is False:
                    edge = _gate_edge_limits(result, times)
                if edge is not None:
                    _exempt_edge_layer(edge, times, v, closed, V_f_eff, V_on_eff, exempt,
                                       (int(f), int(to)))
                    off_fwd &= ~exempt
                    on_rev &= ~exempt
                    viol = off_fwd | on_rev
                if viol.any():
                    # declared nominals (7.1): the 1 mV bands are 1e-3 of the diode's nominal
                    # (a 10 MV rectifier's landing sat 1.7 mV past its 70 kV threshold)
                    nu = _scale.node_nominal(builder, int(f), int(to))
                    if nu > 1.0:
                        off_fwd &= (v - V_on_eff > 1e-3 * nu) & (v > 1e-3 * nu)
                        on_rev &= v - V_f_eff < -1e-3 * nu
                        viol = off_fwd | on_rev
            if viol.any():
                tr.n_rule_violations = int(viol.sum())
                dv = np.where(closed, V_f_eff - v, v - V_on_eff)
                tr.max_violation_V = float(dv[viol].max())
                tv = times[viol]
                tr.violation_t_range = (float(tv.min()), float(tv.max()))
                # Name what actually happened (a misleading example sent
                # a reader of the auto-engine bridge looking for a
                # missed turn-on when the diode was held ON reverse
                # biased).
                kinds = []
                if on_rev.any():
                    vf_tag = (
                        " (v_D < V_f)" if isinstance(V_f_eff, np.ndarray)
                        else (f" (v_D < V_f = {V_f:g} V)" if V_f else ""))
                    kinds.append(
                        f"ON while reverse-biased{vf_tag}"
                        f" on {int(on_rev.sum())} samples, by up to "
                        f"{float(((V_f_eff - v)[on_rev]).max()):.3g} V")
                if off_fwd.any():
                    von_tag = (
                        "V_on" if isinstance(V_f_eff, np.ndarray)
                        else f"{'V_on' if V_f else 'V_th'} = {V_on:g} V")
                    kinds.append(
                        f"OFF while forward-biased above {von_tag}"
                        f" on {int(off_fwd.sum())} samples, by "
                        f"up to {float(((v - V_on_eff)[off_fwd]).max()):.3g} V")
                n_land = int((viol & landing).sum())
                if n_land:
                    kinds.append(
                        f"{n_land} of them at a commutation landing whose "
                        f"pre-flip stamp carried more current, or held "
                        f"more forward voltage, than any other solved "
                        f"sample (the reported peaks and energies "
                        f"include it)")
                tr._messages.append(
                    f"diode {name!r}: on {tr.n_rule_violations} samples "
                    f"(t = {tv.min():.6g} .. {tv.max():.6g} s) the "
                    f"simulation held the diode in a state its "
                    f"commutation rule forbids: {'; '.join(kinds)}. The "
                    f"reported current is what the solver actually "
                    f"stamped, but the engine ({engine!r}) missed a "
                    f"commutation from t = {tv.min():.6g} s on, so from "
                    f"there the waveforms of the whole circuit (every "
                    f"switched branch, not only this diode) are suspect; "
                    f"cross-check with engine='pwl' and a fixed dt.")
        out[bid] = tr
    return out
