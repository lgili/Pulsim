"""Pulsim v2 — loss accumulator + efficiency calculator.

Tracks conduction loss + switching loss + total energy over a
simulation window, on a per-device or per-converter basis. Mirrors
the v1 ``pulsim::v1::LossAccumulator`` + ``EfficiencyCalculator``
API so users migrating from v1 see the same surface.

Two modes:

1. **Real-time** — feed power samples from a step_observer::

       loss = p.LossAccumulator()
       def observer(t, x):
           i_L = x[ind_idx]
           loss.add_sample(P_cond=R_on * i_L ** 2, dt=DT)
       res = p.simulate(b, ..., step_observer=observer)
       print(f"avg = {loss.average_power():.2f} W")

2. **Post-hoc** — analyse the full :class:`SimulationResult` after
   the run::

       res = p.simulate(b, t_end=..., dt=...)
       summary = p.device_loss_summary(b, res)
       print(summary)

   :func:`device_loss_summary` walks every resistor, inductor,
   ideal-switch and switched-diode branch and reports per-device
   conduction statistics. Switch and diode states come from the
   kernel's per-sample record of the mask it stamped
   (``result.switch_states``); ``switch_fn=`` is only needed for a
   result built without that record. Pass ``core_loss_specs=`` to add
   Steinmetz / iGSE core loss on selected inductors.

The reconstruction is post-hoc only — the kernel itself stays
fixed-dt and the result trace is processed in NumPy. No kernel
binding changes are required for v1.6 closure.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np


from .loss_tables import (
    as_loss_table as _as_loss_table,
    resolve_tj as _resolve_tj,
)
from . import _diode_state, _probes, _refusal
from ._units import add_loss_units as _add_loss_units
from . import _result_views as _views
from ._result_views import time_weighted_rms as _time_weighted_rms
from . import magnetic as _magnetic


__all__ = [
    "LossAccumulator",
    "EfficiencyCalculator",
    "device_loss_summary",
    "average_power_at_node",
]


# =============================================================================
# Real-time accumulator
# =============================================================================

class LossAccumulator:
    """Accumulates conduction + switching loss over a simulation run.

    Mirrors the v1 ``LossAccumulator`` API: feed
    ``add_sample(P_cond, dt)`` at every step and
    ``add_switching_event(E_sw)`` at every commutation. Queries:
    :meth:`total_energy`, :meth:`conduction_energy`,
    :meth:`switching_energy`, :meth:`average_power`, etc.

    Parameters
    ----------
    label
        Optional name for reporting / debugging. Default empty.
    """

    __slots__ = ("label",
                  "_total_energy", "_conduction_energy",
                  "_switching_energy", "_n_samples",
                  "_duration", "_n_switch_events")

    def __init__(self, label: str = ""):
        self.label = label
        self._total_energy = 0.0
        self._conduction_energy = 0.0
        self._switching_energy = 0.0
        self._n_samples = 0
        self._duration = 0.0
        self._n_switch_events = 0

    # ----- mutators --------------------------------------------------

    def reset(self) -> None:
        """Zero all counters."""
        self._total_energy = 0.0
        self._conduction_energy = 0.0
        self._switching_energy = 0.0
        self._n_samples = 0
        self._duration = 0.0
        self._n_switch_events = 0

    def add_sample(self, P_cond: float, dt: float) -> None:
        """Add an instantaneous conduction-power sample. Integrates
        ``P_cond · dt`` into the conduction energy.
        """
        dE = float(P_cond) * float(dt)
        self._conduction_energy += dE
        self._total_energy += dE
        self._n_samples += 1
        self._duration += float(dt)

    def add_switching_event(self, E_sw: float) -> None:
        """Add a single switching-loss event (Joules). Used at every
        turn-on / turn-off transition with E_sw computed from the
        device data sheet (V_DS · I_D · t_sw / 2 + ...)."""
        E = float(E_sw)
        self._switching_energy += E
        self._total_energy += E
        self._n_switch_events += 1

    # ----- queries ---------------------------------------------------

    @property
    def total_energy(self) -> float:
        """Total accumulated energy (J)."""
        return self._total_energy

    @property
    def conduction_energy(self) -> float:
        """Energy dissipated in conduction (J) = ∫ P_cond dt."""
        return self._conduction_energy

    @property
    def switching_energy(self) -> float:
        """Energy dissipated in switching events (J) = Σ E_sw."""
        return self._switching_energy

    @property
    def duration(self) -> float:
        """Window over which samples were taken (s)."""
        return self._duration

    @property
    def n_samples(self) -> int:
        return self._n_samples

    @property
    def n_switch_events(self) -> int:
        return self._n_switch_events

    def average_power(self) -> float:
        """Mean dissipated power over the window (W) — conduction
        + switching combined."""
        return self._total_energy / self._duration \
                  if self._duration > 0 else 0.0

    def average_conduction_power(self) -> float:
        return self._conduction_energy / self._duration \
                  if self._duration > 0 else 0.0

    def average_switching_power(self) -> float:
        return self._switching_energy / self._duration \
                  if self._duration > 0 else 0.0

    def __repr__(self) -> str:
        return (f"LossAccumulator(label={self.label!r}, "
                  f"P_avg={self.average_power():.3g} W, "
                  f"E={self._total_energy:.3g} J, "
                  f"n={self._n_samples})")


# =============================================================================
# Efficiency calculator
# =============================================================================

class EfficiencyCalculator:
    """Static helpers to express converter efficiency η in the three
    common ways. All return η as a fraction in ``[0, 1]`` (multiply
    by 100 for percent)."""

    @staticmethod
    def from_power(P_in: float, P_out: float) -> float:
        """η = P_out / P_in. Returns 0 when P_in ≤ 0."""
        return float(P_out) / float(P_in) if P_in > 0 else 0.0

    @staticmethod
    def from_losses(P_out: float, P_loss: float) -> float:
        """η = P_out / (P_out + P_loss). Robust when P_in isn't
        directly measured."""
        denom = float(P_out) + float(P_loss)
        return float(P_out) / denom if denom > 0 else 0.0

    @staticmethod
    def from_voltages_currents(V_in: float, I_in: float,
                                  V_out: float, I_out: float) -> float:
        """η = (V_out · I_out) / (V_in · I_in)."""
        P_in = float(V_in) * float(I_in)
        P_out = float(V_out) * float(I_out)
        return EfficiencyCalculator.from_power(P_in, P_out)


# =============================================================================
# Post-hoc helpers — work on a SimulationResult
# =============================================================================
#
# The result-walk primitives (``states_as_array``,
# ``node_voltage_trace``, ``evaluate_switch_mask_trace``) live in
# :mod:`pulsim._result_views` and are shared with :mod:`pulsim.thermal`.
# Module-local aliases keep the call sites short.

_states_as_array = _views.states_as_array
_times_as_array = _views.times_as_array
_node_voltage_trace = _views.node_voltage_trace


def average_power_at_node(builder,
                              result,
                              *,
                              node_name: str,
                              current_branch_id: int) -> float:
    """Compute average power flowing into / through a node, given
    the node voltage and the branch carrying the current. Useful for
    P_in / P_out of a converter::

        P_in  = average_power_at_node(b, res, node_name="vin",
                                        current_branch_id=src_branch)
        P_out = average_power_at_node(b, res, node_name="vout",
                                        current_branch_id=load_branch)
        eta = p.EfficiencyCalculator.from_power(P_in, P_out)

    Parameters
    ----------
    node_name
        Name of the node whose voltage to use.
    current_branch_id
        Branch ID of the source / load whose current to multiply
        with the node voltage. The branch must be an inductor or
        a voltage source (so it has a current state-vector entry).
    """
    node_idx = builder.node_id_of(node_name)
    states = _states_as_array(result)
    times = _times_as_array(result)
    # Ground (node id -1) is 0 V, not the last state column.
    v = states[:, node_idx] if node_idx >= 0 else np.zeros(len(times))
    try:
        i_idx = builder.pool.branch_var_id_for_inductor(
            current_branch_id, builder.graph)
    except Exception:
        i_idx = builder.pool.branch_var_id_for_source(
            current_branch_id, builder.graph)
    i = states[:, i_idx]
    P = v * i
    if times.size < 2:
        return 0.0
    return float(np.trapezoid(P, times) / (times[-1] - times[0]))


# ---------------------------------------------------------------
# Helpers for the diode / switch / magnetic paths.
# ---------------------------------------------------------------

def _conduction_stats(v: np.ndarray,
                      g: Union[float, np.ndarray],
                      times: np.ndarray,
                      v_start: "Optional[np.ndarray]" = None,
                      g_start: "Optional[Union[float, np.ndarray]]" = None,
                      *, branch: "Optional[tuple]" = None,
                      i: "Optional[np.ndarray]" = None,
                      i_start: "Optional[np.ndarray]" = None,
                      ) -> Dict[str, float]:
    """Compute (i_avg, i_rms, i_peak, P_avg, E_total) for a branch
    whose current trace is ``i = v · g`` and whose instantaneous
    power is ``P = v · i = v² · g``.

    ``g`` may be a scalar (constant conductance, e.g. a resistor or
    on-state switch) or an array matching ``v`` (state-dependent
    conductance, e.g. a switch toggling between ``g_on`` / ``g_off``).

    Each step ``(t[k-1], t[k]]`` is the line from its START,
    ``(v_start, g_start)[k-1]``, to its end ``(v, g)[k]``, integrated
    exactly (``_result_views.pl_integral`` / ``pl_integral_product``).
    The start defaults to the sample before the step; it differs only
    where ``engine='dsed'`` fired an event, whose stored sample is the
    left limit (``_result_views.step_start_states``).

    ``branch``, the ``(times, i, i_start, E, I2)`` of
    :func:`_window_conductance`, replaces the arrays above: the
    statistics then cover that window, and ``i_rms`` is ``sqrt(I2 / T)``
    (a flip step counted as the energy counts it).

    ``i`` / ``i_start``: the kernel's current at each row and step start
    (``_probes.law_current``); the energy keeps the per-step law of
    :func:`_branch_energy` (add-probes-and-recorders 10.2).
    """
    def _arr(x, like):
        if isinstance(x, np.ndarray):
            return x.astype(float, copy=False)
        return np.full_like(like, float(x))

    g_arr = _arr(g, v)
    vs = v if v_start is None else np.asarray(v_start, dtype=float)
    gs = g_arr if g_start is None else _arr(g_start, v)
    I2 = None
    Q = None
    if branch is not None:
        times, i, i_s, E, I2, *rest = branch
        Q = rest[0] if rest else None
    else:
        i_s = i if i_start is None else i_start
        E = _branch_energy(times, v, g_arr, vs, gs)
    T = (times[-1] - times[0]) if times.size > 1 else 1.0
    if T <= 0:
        T = 1.0
    if times.size > 1:
        if Q is None:
            Q = _views.pl_integral(times, i, i_s)
        i_avg, P_avg, E_total = Q / T, E / T, E
    else:
        p = v * i
        i_avg, P_avg, E_total = float(i.mean()), float(p.mean()), 0.0
    return {
        "i_avg": float(i_avg),
        # Time-weighted, not sample-averaged: on a variable-step
        # grid the samples cluster at commutations (where ripple
        # peaks), and an unweighted mean read +4.6% high on a buck
        # diode at rtol=1e-6 — a bias that GREW as the tolerance
        # tightened.
        "i_rms": (_time_weighted_rms(i, times, i_s) if I2 is None
                  or times.size < 2 or not times[-1] > times[0]
                  else float(np.sqrt(max(I2, 0.0) / (times[-1] - times[0])))),
        **_peak_at(times, i, i_s),
        "P_avg": float(P_avg),
        "E_total": float(E_total),
    }


def _peak_at(times: np.ndarray, i: np.ndarray,
             i_s: "Optional[np.ndarray]" = None,
             key: str = "i_peak") -> Dict[str, float]:
    """``{key: peak, "t_" + key: instant}``: the largest ``|i|`` over the
    stored rows ``i`` AND the step starts ``i_s`` (both aligned with
    ``times``; a step start differs from its row only at an event, where
    it is the right limit), and the time it is attained. A row at an event
    is the left limit, so the right limit can exceed every stored row: it
    is then the peak, the value ``with_event_limits`` holds at that
    instant. A tie keeps the stored row. An empty trace reads 0 at NaN."""
    if not i.size:
        return {key: 0.0, "t_" + key: float("nan")}
    a = np.abs(i)
    k = int(np.argmax(a))
    pk = a[k]
    if i_s is not None:
        b = np.abs(i_s)
        ks = int(np.argmax(b))
        if b[ks] > pk:
            pk, k = b[ks], ks
    return {key: float(pk), "t_" + key: float(times[k])}


def _event_limit_peaks(summary, builder, ev, win, switch_bits,
                       result=None) -> None:
    """Raise ``i_peak`` / ``t_i_peak`` of each resistor, diode and switch
    entry to the largest ``|i|`` at the right limits ``ev``
    (``_result_views.diode_event_limits``) inside the window, where larger.
    Integrals stay on the rows: these right limits start no step. A diode
    turning on into a capacitor peaks there (bridge D2, V_th = 0.7: 462.28 A
    from the rows, 466.665 A here, 466.664 A on the exact engine)."""
    if ev is None:
        return
    t, st, ms = ev
    if not win.whole:
        keep = (t >= win.a) & (t < win.b)   # at t_to the left limit ends the window
        if not keep.any():
            return
        t, st = t[keep], st[keep]
        ms = None if ms is None else ms[keep]
    for e in summary:
        kind = e.get("kind")
        if kind not in ("resistor", "diode", "switch") or "i_peak" not in e:
            continue
        closed = None
        if kind != "resistor":
            bit = switch_bits.get(int(e["branch_id"]), -1)
            if ms is None or not 0 <= bit < ms.shape[1]:
                continue
            closed = ms[:, bit]
        a = np.abs(_probes.law_current(builder, e["name"], e["branch_id"],
                                       st, t, closed, result=result))
        k = int(np.argmax(a))
        if a[k] > e["i_peak"]:   # a tie keeps the row (as _peak_at)
            e["i_peak"], e["t_i_peak"] = float(a[k]), float(t[k])


def _branch_energy(times: np.ndarray, v: np.ndarray, g: np.ndarray,
                   v_start: np.ndarray, g_start: np.ndarray,
                   v_off: "Optional[np.ndarray]" = None,
                   v_off_start: "Optional[np.ndarray]" = None,
                   same: "Optional[np.ndarray]" = None) -> float:
    """``∫ v·i dt`` of a conductance branch (``i = g·v``), per step.

    A step whose two ends carry the same conductance (one stamp over
    the whole step, the usual case and every ``engine='dsed'`` step
    started from its right limit) is the exact integral of the linear
    voltage squared, ``g·h·(a² + a·c + c²) / 3``. A step whose ends
    differ (the fixed and TR-BDF2 engines store no right limit, so the
    step that flips a switch starts from a sample solved under the
    OTHER stamp) has no line to integrate: the product of the two
    lines read a freewheel diode's loss NEGATIVE (−24 V at the g_off
    end times the g_on end's current), so that step keeps the
    trapezoid of the two end powers, as before.

    With a series offset ``v_off`` (a SwitchedDiode's ``V_f`` while ON,
    ``i = g·(v − v_off)``) a same-stamp step is ``p = o·i + i²/g`` of a
    linear current, integrated in current form (no ``g·v²`` cancellation):
    ``h·[o·(i_a + i_c)/2 + (i_a² + i_a·i_c + i_c²)/(3·g)]``.

    ``same`` (per step, without an offset): the one-stamp steps, when the
    caller knows them better than ``ga == gc`` (a resistor, see
    :func:`_window_conductance`'s ``flip``)."""
    t = np.asarray(times, dtype=float)
    if t.size < 2:
        return 0.0
    h = np.diff(t)
    a, c = v_start[:-1], v[1:]
    ga, gc = g_start[:-1], g[1:]
    if v_off is None:
        if same is None:
            same = ga == gc
        lin = gc * (a * a + a * c + c * c) / 3.0
        trap = 0.5 * (ga * a * a + gc * c * c)
        return float(np.dot(h, np.where(same, lin, trap)))
    os_ = v_off if v_off_start is None else v_off_start
    oa, oc = os_[:-1], v_off[1:]
    return float(np.dot(h, _offset_step_power(a, c, ga, gc, oa, oc)))


def _offset_step_power(a, c, ga, gc, oa, oc) -> np.ndarray:
    """Per-step mean power of a branch ``i = g·(v − o)`` whose step runs
    from ``(a, ga, oa)`` to ``(c, gc, oc)`` (see :func:`_branch_energy`)."""
    ia, ic = ga * (a - oa), gc * (c - oc)
    same = (ga == gc) & (oa == oc)
    with np.errstate(divide="ignore", invalid="ignore"):
        lin_i = oc * 0.5 * (ia + ic) + (ia * ia + ia * ic + ic * ic) / (
            3.0 * gc)
    lin_v = gc * (a * a + a * c + c * c) / 3.0
    lin = np.where(oc != 0.0, lin_i, lin_v)
    trap = 0.5 * (a * ia + c * ic)
    return np.where(same, lin, trap)


def _branch_i2(t, i_w, i_s_w, i2_w, i2_s_w, same_w) -> float:
    """``∫ i² dt`` of a branch by the energy's own rule: a same-stamp step
    is the exact integral of the linear current, a step whose ends carry
    different stamps (the pwl / trbdf2 step that flips a switch or diode)
    the trapezoid of its end ``i²`` (``i2_*``, cut at a window bound as
    ``i²``). The line through the flip step's two stamps read a switch's
    RMS current low by ``I²·h/3`` per pulse, first order in ``dt``
    (add-ai-usage-guide 12.5); the trapezoid is ``I²·h`` per on/off pair,
    as the conduction energy."""
    if t.size < 2:
        return 0.0
    a, c = i_s_w[:-1], i_w[1:]
    lin = (a * a + a * c + c * c) / 3.0
    trap = 0.5 * (i2_s_w[:-1] + i2_w[1:])
    return float(np.dot(np.diff(t), np.where(same_w, lin, trap)))


def _diode_integral_starts(builder, result, trace, bid: int, nodes, bit: int,
                           states_s, masks_s, times, mean_starts=False):
    """``(v_start, closed_start, current_start)`` a PWL diode's time
    integrals run each step from: the trace's (state values), or on a
    restart-rule run (``result.quadrature_starts``) the rows of
    ``states_s`` / ``masks_s`` (:func:`_result_views.quadrature_overlay`),
    the method's quadrature starts; ``mean_starts``: those rows also carry
    right limits ahead of interval means
    (:func:`_result_views.mean_step_right_limits`)."""
    qs = getattr(result, "quadrature_starts", None)
    if (((qs is None or len(qs["after"]) == 0) and not mean_starts)
            or masks_s is None or bit < 0
            or masks_s.shape[0] != states_s.shape[0]):
        return trace.v_start, trace.closed_start, trace.current_start
    v_s = (_views.node_voltage_trace(states_s, int(nodes[0]))
           - _views.node_voltage_trace(states_s, int(nodes[1])))
    c_s = np.asarray(masks_s[:, bit], dtype=bool)
    return v_s, c_s, _probes.law_current(builder, trace.name, bid, states_s, times, c_s, result=result)


def _quad_sq(a: np.ndarray, c: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Mean of q² over [0, 1] for the quadratic q with q(0) = a, q(1) = c
    and mean m: q = a + b s + d s², b = 6m - 4a - 2c, d = 3a + 3c - 6m."""
    b, d = 6.0 * m - 4.0 * a - 2.0 * c, 3.0 * a + 3.0 * c - 6.0 * m
    return a * a + a * b + (2.0 * a * d + b * b) / 3.0 + 0.5 * b * d + 0.2 * d * d


def _row_means(result, times: np.ndarray, w: int) -> "Optional[np.ndarray]":
    """Per sample ``k`` the mean state over the step ``(t[k-1], t[k]]``
    from ``result.interval_means`` (NaN rows where none), or None."""
    im = getattr(result, "interval_means", None)
    if im is None or times.size < 2:
        return None
    ms = np.asarray(im["states"], dtype=float)
    if ms.ndim != 2 or ms.shape[1] != w:
        return None
    return _rows_of_intervals(times, im["t0"], im["t1"], ms)


def _rows_of_intervals(times, t0, t1, ms):
    """Per sample ``k`` the row of ``ms`` whose interval is ``(t[k-1], t[k]]`` (NaN where none)."""
    t0, t1, w = np.asarray(t0, dtype=float), np.asarray(t1, dtype=float), ms.shape[1]
    r = np.searchsorted(times, t1)
    ok = (r > 0) & (r < times.size)
    r, t0, t1, ms = r[ok], t0[ok], t1[ok], ms[ok]
    ok = (times[r] == t1) & (times[r - 1] == t0)
    out = np.full((times.size, w), np.nan)
    out[r[ok][::-1]] = ms[ok][::-1]   # a row stored twice keeps its first mean
    return out


def _window_conductance(win: "_views.TimeWindow", v: np.ndarray,
                        g: np.ndarray, v_start: np.ndarray,
                        g_start: np.ndarray,
                        v_off: "Optional[np.ndarray]" = None,
                        v_off_start: "Optional[np.ndarray]" = None,
                        *, i: np.ndarray, i_start: np.ndarray,
                        flip: "Optional[np.ndarray]" = None,
                        at_end: "Optional[np.ndarray]" = None,
                        v_mean: "Optional[np.ndarray]" = None,
                        v_sq: "Optional[np.ndarray]" = None,
                        vo_sq: "Optional[Tuple[float, np.ndarray]]" = None):
    """``(times, i, i_start, E, I2)`` of a conductance branch (``i = g·v``,
    whole-run per-sample arrays) restricted to ``win``: the window's
    times, the branch current at each windowed sample and step start,
    ``∫ v·i dt`` and ``∫ i² dt`` (:func:`_branch_i2`) over the window.

    Every quantity is cut where the whole-run integral is linear, so
    the parts of adjacent windows add up to the whole
    (:func:`_branch_energy`):

    * the current: each step is the line from ``i_start[k-1]`` to
      ``i[k]`` (:func:`_result_views.pl_integral`), so a bound inside a
      step takes the interpolated CURRENT;
    * the energy of a step with one stamp at both ends is
      ``g·∫v² dt`` of the linear voltage, split at the interpolated
      voltage;
    * the energy of a step whose ends carry different stamps (the pwl
      / trbdf2 step that flips a switch or diode) is the trapezoid of
      its end powers, split at the interpolated POWER.

    Pairing the interpolated voltage of a flip step with either end's
    conductance is the defect this avoids: a pwl buck's diode turn-off
    step interpolated to -12 V and read at ``g_on = 1e3`` S gave the
    window ``t_from = 1.0095e-3`` an 11.8 kA peak and a 35.5 W
    diode loss, against 6.375 A and 0.0174 W with the bound on either
    end of that step.

    ``v_off`` / ``v_off_start``: a series offset (a SwitchedDiode's
    ``V_f`` while ON), ``i = g·(v − v_off)``. ``v`` and ``i`` are both
    affine inside a same-stamp step, so the current-form energy of
    :func:`_branch_energy` splits at the interpolated current and the
    window parts still add up to the whole; a flip step splits at the
    interpolated power ``v·i``.

    ``flip`` (per sample ``k``, for the step ``(t[k-1], t[k]]``): steps
    that flip a stamp ELSEWHERE in the circuit, read as flip steps of this
    branch too. A resistor in series with a switch carries the switch's
    current, which jumps there; its one stamp made the step a line from
    the pre-edge sample, a one-step ramp that read its ``P_avg`` low by
    about ``h / (3 t_on)`` (first order in ``dt``) while the switch's was
    exact.

    ``at_end`` (per sample ``k``, TR-BDF2): steps integrated wholly under
    their END gate mask from a start row solved under another one (the
    step after a gate edge starts AT it). Such a step starts
    from its own end values: the rectangle of the end power and ``i²``, an
    O(h²) error per edge where the trapezoid's half step of the other
    state is O(h) (a switch's ``i_rms`` +1.54e-3 / +7.0e-4 at dt = 5e-8 /
    2.5e-8 against the exact engine).

    ``v_mean`` (per sample ``k``, NaN where none): the mean of ``v`` over
    the step, from the result's interval means (:func:`_row_means`). On
    the whole run a one-stamp step that has one reads ``v`` and ``i`` as
    the quadratic through its two ends and that mean (as ``res.rms``:
    O(h^4) where the line is O(h^2)); the tuple then carries a sixth
    entry, ``∫ i dt``.

    ``v_sq`` (per sample, NaN where none): the exact mean of ``v²`` over the step
    (``result._interval_sq_fn``, grid runs): it replaces the quadratic's mean square,
    which reads a transient faster than the step as a parabola. ``vo_sq``:
    ``(V_f, per sample exact mean of (v − V_f)²)`` for an offset branch's on steps."""
    v = np.asarray(v, dtype=float)
    g = np.asarray(g, dtype=float)
    vs = np.asarray(v_start, dtype=float)
    gs = np.asarray(g_start, dtype=float)
    i, i_s = np.asarray(i, dtype=float), np.asarray(i_start, dtype=float)
    if at_end is not None and at_end.any():
        k = np.flatnonzero(at_end)
        vs, gs, i_s = vs.copy(), gs.copy(), i_s.copy()
        vs[k - 1], gs[k - 1], i_s[k - 1] = v[k], g[k], i[k]
        if v_off is not None:
            v_off_start = np.array(v_off if v_off_start is None else v_off_start,
                                   dtype=float)
            v_off_start[k - 1] = np.asarray(v_off, dtype=float)[k]
    if v_off is not None:
        return _window_offset_branch(win, v, g, vs, gs, v_off,
                                     v_off if v_off_start is None
                                     else v_off_start, i, i_s,
                                     v_mean=v_mean, at_end=at_end, v_sq=v_sq,
                                     vo_sq=vo_sq)
    same = np.ones(v.size, dtype=bool)
    same[1:] = gs[:-1] == g[1:]
    if flip is not None:
        same &= ~flip
    dE = dI2 = dQ = 0.0
    use = _mean_use(win, v_mean, same, at_end)
    if use is not None:
        h = _mean_overlap(win, use)
        gk = g[1:][use]
        a, c, m = vs[:-1][use], v[1:][use], v_mean[1:][use]
        ia, ic = i_s[:-1][use], i[1:][use]
        im = gk * m   # i = g·v on a one-stamp step
        msq, isq = _quad_sq(a, c, m), _quad_sq(ia, ic, im)
        l2, li2 = (a * a + a * c + c * c) / 3.0, (ia * ia + ia * ic + ic * ic) / 3.0
        if v_sq is not None:
            ok = np.isfinite(v_sq[1:][use])
            msq = np.where(ok, v_sq[1:][use], msq)
            isq = np.where(ok, gk * gk * msq, isq)
            # exact over a cut step's part in the window: less the line the rows hold there
            l2 = np.where(ok, _line_part(win, use, a, c)[1], l2)
            li2 = np.where(ok, _line_part(win, use, ia, ic)[1], li2)
        dE = float(np.dot(h * gk, msq - l2))
        dI2 = float(np.dot(h, isq - li2))
        dQ = float(np.dot(h, im - 0.5 * (ia + ic)))
    if win.whole:
        out = (win.times, i, i_s,
               _branch_energy(win.times, v, g, vs, gs, same=same[1:]),
               _branch_i2(win.times, i, i_s, i * i, i_s * i_s, same[1:]))
        if use is None:
            return out
        return (*out[:3], out[3] + dE, out[4] + dI2,
                _views.pl_integral(win.times, i, i_s) + dQ)
    t = win.times
    i_w, i_s_w = win.cont(i, i_s)
    if t.size < 2:
        return t, i_w, i_s_w, 0.0, 0.0
    v_w, v_s_w = win.cont(v, vs)
    p_w, p_s_w = win.cont(g * v * v, gs * vs * vs)
    same_w = win.step(same)[1:]
    g_w = win.step(g)[1:]
    a, c = v_s_w[:-1], v_w[1:]
    lin = g_w * (a * a + a * c + c * c) / 3.0
    trap = 0.5 * (p_s_w[:-1] + p_w[1:])
    E = float(np.dot(np.diff(t), np.where(same_w, lin, trap)))
    i2_w, i2_s_w = win.cont(i * i, i_s * i_s)
    # The charge takes the same interval-mean correction as E and I2, or i_avg
    # contradicts E_total (light-load bridge on esdirk43: charge 31 % low).
    return (t, i_w, i_s_w, E + dE, _branch_i2(t, i_w, i_s_w, i2_w, i2_s_w, same_w) + dI2,
            _views.pl_integral(t, i_w, i_s_w) + dQ)


def _mean_use(win, v_mean, same, at_end):
    """Per step (element ``k-1`` for ``(t[k-1], t[k]]``), whether its stored
    interval mean applies (one stamp, a mean, not an at-end step), or None."""
    if v_mean is None or win.times_full.size < 2:
        return None
    use = same[1:] & np.isfinite(v_mean[1:])
    if at_end is not None:
        use &= ~at_end[1:]
    return use


def _mean_overlap(win, use):
    """Each used step's length inside the window: a whole step counts in full;
    a step a bound cuts takes its mean correction pro rata.
    shortcut: pro rata is exact only for a whole step; the two cut steps of a window
    carry O(their share of the pulse) error, upgrade if a bound must sit mid-pulse."""
    return win.overlap()[1:][use]


def _line_part(win, use, a, c):
    """(mean, mean square) of each used step's line from ``a`` to ``c`` over its part inside
    the window: what the windowed rows integrate there (the whole step's line, subtracted
    pro rata, read -121 J on a cut step whose line started at a 2e8 V spike)."""
    t = win.times_full
    if win.whole:
        u0, u1 = 0.0, 1.0
    else:
        t0, t1 = t[:-1][use], t[1:][use]
        h = np.where(t1 > t0, t1 - t0, 1.0)
        u0 = np.clip((win.a - t0) / h, 0.0, 1.0)
        u1 = np.clip((win.b - t0) / h, 0.0, 1.0)
    y0, y1 = a + (c - a) * u0, a + (c - a) * u1
    return 0.5 * (y0 + y1), (y0 * y0 + y0 * y1 + y1 * y1) / 3.0


def _window_offset_branch(win, v, g, vs, gs, off, off_s, i, i_s,
                          v_mean=None, at_end=None, v_sq=None, vo_sq=None):
    """:func:`_window_conductance` for ``i = g·(v − off)``; ``v_mean`` as
    there: a one-stamp step with a mean reads ``i = g·(q − o)`` through
    the quadratic ``q`` of ``v`` (``p = o·i + i²/g``)."""
    off = np.asarray(off, dtype=float)
    off_s = np.asarray(off_s, dtype=float)
    same = np.ones(v.size, dtype=bool)
    same[1:] = (gs[:-1] == g[1:]) & (off_s[:-1] == off[1:])
    dE = dI2s = dQs = 0.0
    use = _mean_use(win, v_mean, same, at_end)
    if use is not None:
        use &= g[1:] != 0.0
        h = _mean_overlap(win, use)
        gk, o = g[1:][use], off[1:][use]
        ia, ic = i_s[:-1][use], i[1:][use]
        im = gk * (v_mean[1:][use] - o)
        isq = _quad_sq(ia, ic, im)
        ex = np.zeros(isq.shape, dtype=bool)
        if v_sq is not None:
            # v_sq: mean v² (an off step, o = 0); vo_sq: mean (v − V_f)² (an on step at the
            # device's V_f), each exact; any other offset keeps the quadratic
            ex = np.isfinite(v_sq[1:][use]) & (o == 0.0)
            isq = np.where(ex, gk * gk * v_sq[1:][use], isq)
        if vo_sq is not None and vo_sq[1] is not None:
            vo, ok = vo_sq[1][1:][use], o == vo_sq[0]
            ok = np.isfinite(vo) & ok & (o != 0.0)
            isq = np.where(ok, gk * gk * vo, isq)
            ex |= ok
        # an exact part of a cut step: less the line the rows hold there (as above)
        dI2 = isq - np.where(ex, _line_part(win, use, ia, ic)[1], (ia * ia + ia * ic + ic * ic) / 3.0)
        dQ = im - 0.5 * (ia + ic)
        dE = float(np.dot(h, o * dQ + dI2 / gk))
        dI2s, dQs = float(np.dot(h, dI2)), float(np.dot(h, dQ))
    if win.whole:
        out = (win.times, i, i_s,
               _branch_energy(win.times, v, g, vs, gs, off, off_s),
               _branch_i2(win.times, i, i_s, i * i, i_s * i_s, same[1:]))
        if use is None:
            return out
        return (*out[:3], out[3] + dE, out[4] + dI2s,
                _views.pl_integral(win.times, i, i_s) + dQs)
    t = win.times
    i_w, i_s_w = win.cont(i, i_s)
    if t.size < 2:
        return t, i_w, i_s_w, 0.0, 0.0
    p_w, p_s_w = win.cont(v * i, vs * i_s)
    same_w = win.step(same)[1:]
    g_w = win.step(g)[1:]
    o_w = win.step(off)[1:]
    ia, ic = i_s_w[:-1], i_w[1:]
    v_w, v_s_w = win.cont(v, vs)
    a, c = v_s_w[:-1], v_w[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        lin_i = o_w * 0.5 * (ia + ic) + (ia * ia + ia * ic + ic * ic) / (
            3.0 * g_w)
    lin = np.where(o_w != 0.0, lin_i, g_w * (a * a + a * c + c * c) / 3.0)
    trap = 0.5 * (p_s_w[:-1] + p_w[1:])
    E = float(np.dot(np.diff(t), np.where(same_w, lin, trap)))
    i2_w, i2_s_w = win.cont(i * i, i_s * i_s)
    return (t, i_w, i_s_w, E + dE, _branch_i2(t, i_w, i_s_w, i2_w, i2_s_w, same_w) + dI2s,
            _views.pl_integral(t, i_w, i_s_w) + dQs)


def _window_vi_branch(win: "_views.TimeWindow", v: np.ndarray,
                      v_start: np.ndarray, i: np.ndarray,
                      i_start: np.ndarray, closed: np.ndarray,
                      closed_start: np.ndarray,
                      flip: "Optional[np.ndarray]" = None,
                      at_end: "Optional[np.ndarray]" = None):
    """``(times, i, i_start, E, I2)`` from solved/law ``(v, i)`` when online
    electrical feedback varies ``(g_on, V_f)`` over time (or upgrades an
    initially ``g_on = inf`` branch-form device to finite ``R_on(t)``)."""
    v = np.asarray(v, dtype=float)
    vs = np.asarray(v_start, dtype=float)
    i_arr = np.asarray(i, dtype=float)
    is_arr = np.asarray(i_start, dtype=float)
    c = np.asarray(closed, dtype=bool)
    cs = np.asarray(closed_start, dtype=bool)
    if at_end is not None and at_end.any():
        k = np.flatnonzero(at_end)
        vs, is_arr, cs = vs.copy(), is_arr.copy(), cs.copy()
        vs[k - 1], is_arr[k - 1], cs[k - 1] = v[k], i_arr[k], c[k]
    same = np.ones(v.size, dtype=bool)
    same[1:] = cs[:-1] == c[1:]
    if flip is not None:
        same &= ~flip
    if win.whole:
        t = win.times
        if t.size < 2:
            return t, i_arr, is_arr, 0.0, 0.0
        h = np.diff(t)
        va, vc = vs[:-1], v[1:]
        ia, ic = is_arr[:-1], i_arr[1:]
        lin = (2.0 * va * ia + va * ic + vc * ia + 2.0 * vc * ic) / 6.0
        trap = 0.5 * (va * ia + vc * ic)
        E = float(np.dot(h, np.where(same[1:], lin, trap)))
        return t, i_arr, is_arr, E, _branch_i2(
            t, i_arr, is_arr, i_arr * i_arr, is_arr * is_arr, same[1:])
    t = win.times
    i_w, i_s_w = win.cont(i_arr, is_arr)
    if t.size < 2:
        return t, i_w, i_s_w, 0.0, 0.0
    v_w, v_s_w = win.cont(v, vs)
    p_w, p_ws = win.cont(v * i_arr, vs * is_arr)
    same_w = win.step(same)[1:]
    va, vc = v_s_w[:-1], v_w[1:]
    ia, ic = i_s_w[:-1], i_w[1:]
    lin = (2.0 * va * ia + va * ic + vc * ia + 2.0 * vc * ic) / 6.0
    trap = 0.5 * (p_ws[:-1] + p_w[1:])
    E = float(np.dot(np.diff(t), np.where(same_w, lin, trap)))
    i2_w, i2_s_w = win.cont(i_arr * i_arr, is_arr * is_arr)
    return t, i_w, i_s_w, E, _branch_i2(t, i_w, i_s_w, i2_w, i2_s_w, same_w)


def _conduction_model_coeffs(spec: Mapping[str, Any]) -> "tuple[float, float]":
    """Pull ``(V_f0, r_on)`` from a conduction-model spec.

    Accepts datasheet-friendly aliases so the same helper covers diodes
    (``V_f0`` / ``r_d``), MOSFETs (``r_on`` only — V_f0 = 0) and IGBTs
    (``V_ce0`` / ``r_ce``)::

        V_f0 ← V_f0 | V_F0 | V_ce0 | V_CE0 | V_F   (default 0)
        r_on ← r_on | R_on | r_d | r_ce | R_CE     (default 0)
    """
    def _first(d, keys, default=0.0):
        for k in keys:
            if k in d:
                return float(d[k])
        return float(default)
    V_f0 = _first(spec, ("V_f0", "V_F0", "V_ce0", "V_CE0", "V_F"))
    r_on = _first(spec, ("r_on", "R_on", "r_d", "R_d", "r_ce", "R_CE"))
    return V_f0, r_on


def _conduction_power_offset_slope(i_arr: np.ndarray,
                                   spec: Mapping[str, Any]) -> np.ndarray:
    """Per-step conduction power for a PWL device characteristic.

    ``P_cond(t) = V_f0 · |i(t)| + r_on · i(t)²``

    This is the standard offset-plus-slope conduction model
    (Erickson & Maksimović Ch. 3): a fixed forward-voltage drop ``V_f0``
    plus an ohmic ``r_on``. It is applied to the device's *actual*
    current trace from the simulation, so the loss tracks the real
    waveform — strictly more accurate than the pure-resistive ``v²·g``
    reconstruction for IGBTs and diodes, whose V_f0 offset dominates at
    low current.
    """
    V_f0, r_on = _conduction_model_coeffs(spec)
    i = np.asarray(i_arr, dtype=float)
    return V_f0 * np.abs(i) + r_on * i * i


def _conduction_model_energy(times: np.ndarray, i_arr: np.ndarray,
                             i_start: np.ndarray,
                             spec: Mapping[str, Any]) -> float:
    """``∫ (V_f0·|i| + r_on·i²) dt`` over the run, each step the line
    from ``i_start[k-1]`` to ``i_arr[k]`` integrated exactly (the same
    waveform ``_conduction_stats`` integrates)."""
    V_f0, r_on = _conduction_model_coeffs(spec)
    if np.asarray(times).size < 2:
        return 0.0
    return float(V_f0 * _views.pl_integral_abs(times, i_arr, i_start)
                 + r_on * _views.pl_integral_product(
                     times, i_arr, i_arr, i_start, i_start))


def conduction_power_avg(entry: Mapping[str, Any]) -> float:
    """A device's average conduction loss from its
    :func:`device_loss_summary` entry: the ``conduction_specs`` model where
    one was applied (``P_cond_model_avg``), else the solved ``P_avg`` (0 for
    an inductor). The ONE reading both summaries use, so they cannot
    disagree (release finding F-2-1)."""
    return float(entry.get("P_cond_model_avg", entry.get("P_avg", 0.0)))


def _interp_energy_curve(x_query, curve) -> np.ndarray:
    """Interpolate a datasheet switching-energy curve ``E(I)``.

    ``curve`` is a sequence of ``(I, E)`` points (current [A], energy
    [J], measured at a fixed reference bus voltage). Returns the
    piecewise-linearly interpolated energy at each ``x_query`` current,
    with **linear extrapolation** beyond the tabulated range — more
    honest than clamping when a higher-power operating point pushes the
    current past the datasheet curve. Output is clamped to ``>= 0``
    (switching energy is non-negative).
    """
    pts = sorted((float(i), float(e)) for i, e in curve)
    if not pts:
        raise ValueError("switching-energy curve needs >= 1 (I, E) point")
    xs = np.asarray([q[0] for q in pts], dtype=float)
    ys = np.asarray([q[1] for q in pts], dtype=float)
    xq = np.atleast_1d(np.asarray(x_query, dtype=float))
    if xs.size == 1:
        out = np.full_like(xq, ys[0])
    else:
        out = np.interp(xq, xs, ys)
        below = xq < xs[0]
        if below.any():
            s = (ys[1] - ys[0]) / (xs[1] - xs[0])
            out = np.where(below, ys[0] + s * (xq - xs[0]), out)
        above = xq > xs[-1]
        if above.any():
            s = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            out = np.where(above, ys[-1] + s * (xq - xs[-1]), out)
    return np.maximum(out, 0.0)


def _time_fraction(mask: np.ndarray, times: np.ndarray) -> float:
    """Fraction of the run's TIME during which ``mask`` is True.

    ``mask[k]`` is the state of the STEP that produced sample ``k``
    (the switch mask the engine solved ``(t[k-1], t[k]]`` with, or a
    diode's stamp — see ``_diode_state.DiodeStateTrace``), so each
    interval is weighted by the state at its RIGHT end:
    ``sum(mask[1:] · diff(t)) / (t[-1] − t[0])``.

    Time-weighted on purpose: a variable-step engine clusters samples
    at commutations, so a plain ``mask.mean()`` over-weights exactly
    the instants a device changes state. Right-hold, not trapezoid:
    the trapezoid credits a long ON step only half its length when
    the step's other end is an OFF sample — on ``engine='auto'`` an
    ON step of 1.4 µs followed by a femtosecond turn-off landing lost
    0.7 µs per cycle. On a uniform grid this differs from the sample
    mean by at most one sample."""
    m = np.asarray(mask, dtype=float)
    t = np.asarray(times, dtype=float)
    if m.size == 0:
        return 0.0
    if t.size != m.size or t.size < 2 or not (t[-1] > t[0]):
        return float(m.mean())
    return float(np.dot(m[1:], np.diff(t)) / (t[-1] - t[0]))


# A conduction stretch whose forward charge is below this fraction of
# the recovery charge the spec asks for is not a turn-off: its capped
# energy (Q_F · V_R) is below this fraction of one real event's.
_RR_MATERIAL_FRACTION = 1e-3
# Without a recovery charge scale (counts only, or an E_rr_curve), a
# stretch whose forward current never reaches this fraction of a
# reference current is dropped (see _diode_switching_loss).
_RR_MATERIAL_CURRENT_FRACTION = 1e-3

# A blocking gap is a possible chatter gap (_chatter_gaps) when at
# least two of the three runs around it (conduction before, the gap,
# conduction after) last at most this many steps. Measured on the
# fixed engine: every shallow gap of trapezoidal
# chatter sits between 1-step conducting stretches (100 kHz boost with
# Cs 1 nF / 100 nF at dt = T/400, a 100 / 1000 µF transformer
# rectifier at dt = 3·τ to 6·τ, a 100 / 470 µF bridge), while gap
# lengths range from 1 to 237 steps. Real turn-offs into a small
# reverse voltage sit between stretches of 5 steps or more (a 100 kHz
# pulsed charger at dt = 1 µs: 5; a 1 kHz LED pulse at dt = 1e-4: 5-7).
_CHATTER_BLIP_STEPS = 2


# Recovery time used to place the V_R reading when diode_specs gives no
# ``t_rr``: the order of a fast-recovery power diode's. Only WHERE V_R
# is read depends on it, never the recovered charge.
_DEFAULT_T_RR = 100e-9


# Two readings of v_D one recovery time after a turn-off that falls on a
# long step agree when they differ by less than this fraction (plus a
# floor of _RR_FLAT_FLOOR · max|v_D| of the run).
_RR_FLAT_RTOL = 0.05
_RR_FLAT_FLOOR = 1e-6
# A turn-off is FORCED (hard-commutated) when the diode still carries at
# least this fraction of its stretch's peak forward current on its last
# conducting sample.
_RR_FORCED_FRACTION = 0.1


def _reverse_voltage_at(t: np.ndarray, v: np.ndarray, k: int, end: int,
                        t_eval: float, flat_atol: float):
    """Signed ``v_D`` at ``t_eval`` read from the BLOCKING samples
    ``k .. end-1`` of one turn-off, and whether that reading depends on
    the grid.

    The samples are first paired into step midpoints,
    ``((t[j] + t[j+1]) / 2, (v[j] + v[j+1]) / 2)``. On a uniform grid
    that removes the fixed engine's trapezoidal alternation exactly
    (``V_s ± A`` on successive samples averages to ``V_s``) and leaves
    ramps and plateaus unchanged. ``t_eval`` past the first midpoint
    reads their linear interpolant. ``t_eval`` before it (the turn-off
    step itself is longer than ``t_rr``) is extrapolated back along
    the line through the first two midpoints: the post-turn-off
    trajectory continued to ``t_eval``, NOT a line from the last
    conducting sample. A left-limit sample (TR-BDF2 landing, DSED
    event) is the state before the voltage jump, and drawing a line
    from it inside a long step would read a fraction of a jump the
    circuit made at once. The extrapolation is clipped to the range
    between that left-limit value and the first midpoint, so the
    curvature of a slow rise (a line rectifier's ``v_D ∝ (t − t_0)²``
    after its current zero) cannot overshoot into a forward voltage.

    Returns ``(v_reading, flat)``. ``flat`` is ``None`` when no
    extrapolation was needed; otherwise whether the extrapolated
    reading agrees with the first-step plateau ``vm[0]``, i.e. the
    trajectory is flat across the long step, so where inside it the
    reading falls does not matter IF the voltage jumped at the
    turn-off (see the caller)."""
    tb = t[k:end]
    vb = v[k:end]
    if tb.size < 2:
        return float(vb[0]), None
    tm = 0.5 * (tb[:-1] + tb[1:])
    vm = 0.5 * (vb[:-1] + vb[1:])
    if t_eval >= tm[0]:
        return float(np.interp(t_eval, tm, vm)), None
    if tm.size < 2 or not (tm[1] > tm[0]):
        return float(vm[0]), False
    slope = (vm[1] - vm[0]) / (tm[1] - tm[0])
    e0 = float(vm[0])
    v_left = float(v[k - 1])
    e1 = float(np.clip(e0 + slope * (t_eval - tm[0]),
                       min(v_left, e0), max(v_left, e0)))
    flat = abs(e1 - e0) <= (_RR_FLAT_RTOL * max(abs(e1), abs(e0))
                            + flat_atol)
    return e1, bool(flat)


def _other_bits_flipped(masks: "Optional[np.ndarray]",
                        bit: int) -> "Optional[np.ndarray]":
    """Per sample, whether any switch-kind bit OTHER than ``bit``
    changed on the step ending there (row k vs row k-1 of the recorded
    stamped mask). ``None`` without a usable record."""
    if masks is None or masks.ndim != 2 or not (0 <= bit < masks.shape[1]):
        return None
    others = np.delete(masks, bit, axis=1)
    out = np.zeros(masks.shape[0], dtype=bool)
    if others.shape[1] and masks.shape[0] > 1:
        out[1:] = np.any(others[1:] != others[:-1], axis=1)
    return out


def _chatter_gaps(trace) -> "tuple[np.ndarray, int]":
    """Blocking gaps of one diode that look like numerical chatter: a
    DETECTOR, used only to warn (:func:`_warn_chatter_gaps`). Nothing
    is merged or re-labelled: the record is what the solver stamped,
    and every count, charge and energy is read from it as recorded.

    Returns ``(in_gap, n_gaps)``: per sample, whether its step lies in
    such a gap, and how many gaps there were. A gap is a maximal run of
    non-conducting steps (``trace.conducting``) between two conducting
    stretches. It counts when

    * at least two of the three runs (the conducting stretch before
      it, the gap, the stretch after it) last at most
      ``_CHATTER_BLIP_STEPS`` steps, and
    * the step-averaged ``v_D`` (the midpoint of each step's two ends,
      from the last conducting sample to the next one) never falls
      below ``−2·V_th``: the diode never blocked more than a
      reflection of its own commutation band (with a forward drop,
      ``v_D − V_f`` against ``−2·(V_on − V_f)``).

    The pattern it looks for: a V_th > 0 diode with a capacitor across
    it (a snubber, a junction capacitance) or in a tight loop with it
    (a rectifier's bulk capacitor). Its mode through the diode's
    on-conductance has τ = C·(1/g_on + R_loop); for ``dt > 2·τ`` the
    trapezoidal rule's amplification ``(1 − dt/2τ)/(1 + dt/2τ)`` is
    negative, so each ON step is reflected from ``v_D ≈ V_th`` to about
    ``−V_th`` and the stamp drops OFF after ONE step. The circuit then
    recharges the capacitor to V_th, within a step on a snubber and
    within tens to hundreds of steps on a rectifier's bulk capacitor,
    and the cycle repeats through the whole conduction: 4580 recorded
    turn-offs at dt = T/400 on a 100 kHz boost with 100 nF across D1
    (299 at V_th = 0); 400 instead of 5 on a 100 µF transformer
    rectifier (τ = 0.5 µs) at dt = 1.5 µs, gaps of 48 to 237 steps.
    Measured onset: on 1000 µF (τ = 5 µs) none at dt <= 12 µs, 82 gaps
    at 16 µs; on 100 µF none at dt = 1 µs, 395 at 1.5 µs. The lowest
    step average in such a gap measured −0.34 to −0.62 V at V_th = 0.7,
    hence the 2·V_th band.

    The second pattern is a ring's one-step re-conduction just after
    a real turn-off (a snubbed DCM boost with 10 nH in series with the
    diode at dt = T/50: real stretch, 1-step gap, 1-step conduction,
    then real blocking): there the gap and the re-conduction are the
    two blips.

    The gap length alone is deliberately not used: chatter gaps run
    from 1 to 237 steps, and real short blocking intervals are as
    short (a 100 kHz pulsed charger blocking 0.5 V: 5 steps at
    dt = 1 µs). What separates them is the conduction around the gap:
    real conduction lasts as long as its cause (5 steps or more on
    every real case measured), a reflected ON step lasts one. A single
    blip is not enough: a 60 Hz RL half-wave at dt = 2 µs records a
    1-step conduction 25 to 107 steps before each real one, a 1 kHz
    LED pulse one 1-step stretch at the end of the run. It remains a
    heuristic: a real conduction resolved by at most 2 steps next to
    a shallow gap of at most 2 steps is reported too. For
    ``V_th = 0`` any reverse step average blocks."""
    cond = np.asarray(trace.conducting, dtype=bool)
    n = cond.size
    in_gap = np.zeros(n, dtype=bool)
    if n < 3:
        return in_gap, 0
    # Shifted to the ON law's zero (v_D = V_f): the band is V_on − V_f,
    # identical to the pre-V_f rule at V_f = 0.
    V_f_raw = getattr(trace, "V_f", 0.0)
    V_th_raw = max(float(getattr(trace, "V_th", 0.0)), 0.0)
    margin = getattr(trace, "_v_th_margin", None)
    if margin is not None:
        V_f = np.asarray(V_f_raw, dtype=float)
        V_th = float(margin)
    elif isinstance(V_f_raw, np.ndarray):
        V_f = V_f_raw
        v_f0 = float(V_f_raw[0]) if V_f_raw.size else 0.0
        V_th = max(V_th_raw - v_f0, 0.0) if v_f0 else V_th_raw
    else:
        V_f = float(V_f_raw)
        V_th = max(V_th_raw - V_f, 0.0) if V_f else V_th_raw
    v = np.asarray(trace.v, dtype=float) - V_f
    v_s = np.asarray(getattr(trace, "v_start", trace.v), dtype=float) - V_f
    # Maximal runs of equal state: [starts[i], ends[i]).
    edges = np.flatnonzero(cond[1:] != cond[:-1]) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [n]))
    lens = ends - starts
    # Step averages: step j spans (t[j-1], t[j]], from v_s[j-1] to v[j].
    mid = np.empty(n)
    mid[0] = v[0]
    mid[1:] = 0.5 * (v_s[:-1] + v[1:])
    n_gaps = 0
    for i in range(1, starts.size - 1):
        k, end = int(starts[i]), int(ends[i])
        # Blocking steps k .. end-1 between two conducting runs.
        if cond[k]:
            continue
        n_blips = int(np.count_nonzero(
            lens[i - 1:i + 2] <= _CHATTER_BLIP_STEPS))
        if n_blips < 2:
            continue
        if float(mid[k:end + 1].min()) >= -2.0 * V_th:
            in_gap[k:end] = True
            n_gaps += 1
    return in_gap, n_gaps


def _rule_held(og) -> bool:
    """Whether the exact engine's output rule held on the whole grid (its chords are
    within output_rtol): no capped interval, no unbounded mode, the budget not spent."""
    return (og is not None and og["n_output_capped"] == 0 and og["n_output_unbounded"] == 0
            and og["output_budget_t"] is None)


def _diode_turn_offs(trace, times: np.ndarray,
                     t_rr: float = _DEFAULT_T_RR,
                     other_flip: "Optional[np.ndarray]" = None,
                     i_peak: "Optional[float]" = None,
                     controlled: bool = False,
                     interpolable: bool = False,
                     ) -> List[Dict[str, float]]:
    """Turn-off instants of one diode, read from its recorded
    conduction-state trace (``pulsim._diode_state``).

    One record per end of a conducting stretch (a maximal run of
    ``DiodeStateTrace.conducting`` steps): ``t`` is the first sample
    the diode blocks, ``t_off`` the end of its last conducting step
    (``t[k-1]``), ``I_F`` the forward current on the last conducting
    sample, ``I_F_peak`` the largest forward current of the stretch,
    ``Q_F`` the forward charge it conducted (``max(i_D, 0)`` over the
    stretch's steps, each from its start ``current_start`` to its end),
    ``material_current`` whether ``I_F_peak >= 1e-3 · i_peak`` of the
    whole run, or the ``i_peak`` given (the window's, see
    :func:`device_loss_summary`; the first cut of the count-only rule of
    :func:`_diode_switching_loss`),
    ``V_R`` the reverse
    voltage the diode recovers against, and ``unresolved`` whether the
    time grid can place that reading.

    ``V_R`` is the reverse voltage ``max(−v_D, 0)`` one recovery time
    after the turn-off, at ``t_off + t_rr`` (clipped to the blocking
    interval): a PHYSICAL
    instant, the same on every engine and step size. It is read from
    the blocking samples only (:func:`_reverse_voltage_at`), paired
    into step midpoints so the fixed engine's trapezoidal alternation
    cancels: where a turned-off diode leaves a node held only by
    ``g_off``, the stiff L·g_off mode (τ ≈ 0.2 ps) is not damped and
    the node alternates ``V_s ± A`` on successive samples.

    Why not a window counted in steps (the previous rule, two MEAN
    steps of the run after the first blocking sample): that window is
    a different physical interval on every grid. Where ``v_D`` rises
    slowly after a natural current zero (a line rectifier) it read
    1.66 mV on ``engine='pwl'`` at dt = 1 µs and 1.81 V on
    ``engine='auto'`` (200 µs steps there), E_rr 1087× apart; on a
    snubbed DCM boost the window reached into the L–Cs ring and E_rr
    grew 8× from dt = T/1000 to T/20. Nor the first blocking sample:
    ``engine='auto'`` lands the turn-off and then takes femtosecond
    steps through the g_off transient, where single samples read
    thousands of volts; those steps carry no time weight here.

    ``unresolved`` is set when the step that holds ``t_eval`` (the one
    that carries the turn-off unless a sample follows it within ``t_rr``)
    is longer than ``t_rr``: the solver then says
    nothing about how ``v_D`` rose inside that step, and V_R (hence
    E_rr) depends on the step size. The exception is a turn-off whose
    blocking voltage is flat after the step, when it is FORCED (another
    bit of the recorded mask flips on the same step, ``other_flip[k]``,
    and ``I_F >= 0.1 · I_F_peak``: the voltage jumped at the turn-off and
    any reading inside the step is the plateau) or ``controlled`` (an
    error-controlled trace, trbdf2: its step after the turn-off record
    would have shrunk on a ring; a fixed step can alias one). ``interpolable``
    (an exact-engine run under ``output_rtol``: exact samples whose chords
    are within the rule) reads ``v_D`` on the step line from the right limit
    and is never unresolved. :func:`device_loss_summary`
    counts and warns about the unresolved ones.

    ``Q_F`` exists for the stretches that are not a
    forward conduction worth a recovery: on an RL half-wave rectifier
    at ``V_th = 0.7`` the fixed engine's trapezoidal g_off/L stiff mode
    turns the reverse-biased diode ON for single steps at ~36 µA
    (5.6e-6 · i_peak, ~7e-11 C each). Charging each of those the full
    ``Q_rr · V_R`` inflated ``E_sw_total`` 4× (48 "turn-offs" instead
    of 4). See :func:`_diode_switching_loss`.

    Every recorded stretch counts, including the ones a capacitor's
    trapezoidal reflection chops a conduction into
    (:func:`_chatter_gaps` only detects and warns about those)."""
    # Transitions of the per-step CONDUCTING flag, not of the raw
    # stamp: a V_th = 0 diode the fixed engine chatters ON/OFF at
    # ~1e-7 A is not recovering from a forward current each time.
    closed = np.asarray(trace.conducting, dtype=bool)
    n = closed.size
    if n < 2:
        return []
    stamp = np.asarray(trace.closed, dtype=bool)
    t = np.asarray(times, dtype=float)
    ks = np.nonzero(closed[:-1] & ~closed[1:])[0] + 1
    v = np.asarray(trace.v, dtype=float)
    v_st = np.asarray(getattr(trace, "v_start", None) if getattr(trace, "v_start", None) is not None
                      else v, dtype=float)
    i = np.asarray(trace.current, dtype=float)
    i_fwd = np.maximum(i, 0.0)
    # Where each step starts (the right limit at an engine='dsed'
    # event; the sample itself elsewhere).
    i_s = np.asarray(getattr(trace, "current_start", i), dtype=float)
    i_fwd_s = np.maximum(i_s, 0.0)
    i_pk = (float(i_peak) if i_peak is not None
            else float(np.max(np.abs(i))) if i.size else 0.0)
    flat_atol = _RR_FLAT_FLOOR * (float(np.max(np.abs(v))) if v.size
                                  else 0.0)
    # Forward charge per step (t[j-1], t[j]], cumulated, so a stretch's
    # charge is a difference of two entries.
    dq = np.zeros(n)
    dq[1:] = 0.5 * (i_fwd_s[:-1] + i_fwd[1:]) * np.diff(t)
    q_cum = np.cumsum(dq)
    # Index of the next ON sample after each turn-off (n if none), and
    # the first conducting step of each stretch.
    on_idx = np.nonzero(closed)[0]
    ends = np.append(on_idx, n)[np.searchsorted(on_idx, ks)]
    starts_all = np.nonzero(closed & ~np.concatenate(([False],
                                                       closed[:-1])))[0]
    out: List[Dict[str, float]] = []
    for k, end in zip(ks.tolist(), ends.tolist()):
        k1 = int(starts_all[np.searchsorted(starts_all, k) - 1])
        # Conducting steps k1 .. k-1 (step j spans (t[j-1], t[j]]).
        Q_F = float(q_cum[k - 1] - (q_cum[k1 - 1] if k1 > 0 else 0.0))
        lo_s = max(k1 - 1, 0)
        I_F_peak = float(max(i_fwd[lo_s:k].max(), i_fwd_s[lo_s:k].max()))
        # The blocking interval runs from t_off to the last blocking
        # sample before the diode conducts again (or the run ends).
        t_off = float(t[k - 1])
        t_blk = float(t[end - 1])
        t_eval = min(t_off + t_rr, t_blk)
        if interpolable:
            # exact samples whose chords are within output_rtol (the exact
            # engine's output rule): v_D on the step line from the step's
            # start (the right limit at an event) to its end. The midpoint
            # pairing below is the fixed engine's; on these samples it read
            # the left limit at the turn-off and drew lines through the next
            # gate edge's jump (F-5-8: 11.45 V against 19.87 V).
            j = min(max(int(np.searchsorted(t, t_eval)), k), max(end - 1, k))
            v0, v1 = float(v_st[j - 1]), float(v[j])
            dt_j = float(t[j] - t[j - 1])
            v_read = (v0 if dt_j <= 0.0 else
                      v0 + (v1 - v0) * min(max((t_eval - float(t[j - 1])) / dt_j, 0.0), 1.0))
            flat = None
        else:
            # trbdf2: a row still under the ON stamp that no longer conducts (the diode
            # held on with reverse current to its located turn-off, now that the source
            # edge's right limit starts that step reversed) is no blocking sample: a
            # pulsed charger read V_R 0.35 V for 0.5 V
            kb = k
            while controlled and kb < end - 1 and stamp[kb]:
                kb += 1
            v_read, flat = _reverse_voltage_at(t, v, kb, end, t_eval,
                                               flat_atol)
        # Reverse bias only: a diode that stopped conducting inside its
        # 0 < v_D < V_th band blocks no voltage yet.
        V_R = max(-v_read, 0.0)
        I_F = float(abs(i[k - 1]))
        # A turn-off step longer than t_rr hides how v_D rose. That is
        # harmless only for a FORCED commutation (another switch cut
        # the diode off while it still carried current, so the reverse
        # voltage appears at once in the ideal-switch model) whose
        # post-turn-off plateau is flat. A natural one (current decayed
        # to its zero) rises with the circuit's own dynamics, which a
        # step longer than t_rr cannot show: a snubbed DCM boost at
        # dt = T/20 aliased its 2 µs L-Cs ring into a flat 54 V
        # "plateau" against 1.9 V resolved. Forced = another bit of the
        # recorded stamped mask flipped on the same step, with forward
        # current still flowing; without a record, the current alone.
        forced = I_F >= _RR_FORCED_FRACTION * I_F_peak
        if other_flip is not None:
            forced = forced and bool(other_flip[k])
        # (1e-9 relative slack: dt = T/100 must not miss t_rr = T/100
        # by a rounding error of the stored times.)
        # The step that holds t_eval: a short sample right after the
        # turn-off (trbdf2's post-event record) does not resolve a long
        # step that follows it, unless that step is flat (the sample before
        # it already holds the post-jump plateau). A fixed step can alias a
        # ring into equal ends (the "plateau" above): there only a forced
        # turn-off passes. On trbdf2 (`controlled`) the step passed a local
        # error test. shortcut: that test is weak exactly here (after a
        # turn-off record on a linear circuit the step is the L-stable SDIRK
        # step with a filtered estimate, which damps a ring much faster than
        # the step instead of reporting it); upgrade: compare the step with
        # the ring period of the post-turn-off mode.
        k_e = min(max(int(np.searchsorted(t, t_eval)), k), max(end - 1, k))
        flat_after = (controlled or forced) and k_e > k and abs(float(v[k_e] - v[k_e - 1])) <= (
            _RR_FLAT_RTOL * max(abs(float(v[k_e])), abs(float(v[k_e - 1])))
            + flat_atol)
        unresolved = (not interpolable
                      and float(t[k_e] - t[k_e - 1]) > t_rr * (1.0 + 1e-9)
                      and not flat_after
                      and not (forced and bool(flat)))
        out.append({"t": float(t[k]), "t_off": t_off, "V_R": float(V_R),
                    "I_F": I_F, "forced": bool(forced),
                    "I_F_peak": I_F_peak, "Q_F": Q_F,
                    "unresolved": bool(unresolved),
                    "material_current": bool(
                        I_F_peak >= _RR_MATERIAL_CURRENT_FRACTION * i_pk)})
    return out


def _recovery_time(spec: Mapping[str, Any], name: str) -> float:
    """``t_rr`` of a diode_specs entry (s), or the documented default."""
    raw = spec.get("t_rr")
    if raw is None:
        return _DEFAULT_T_RR
    t_rr = float(raw)
    if not (np.isfinite(t_rr) and t_rr > 0):
        raise ValueError(
            f"diode_specs[{name!r}]: t_rr must be a positive time in "
            f"seconds, got {raw!r}.")
    return t_rr


def _warn_recovery_quality(name: str, entry: Mapping[str, Any],
                           t_rr: float) -> None:
    """One RuntimeWarning per diode for each way its E_rr total is not
    a property of the circuit alone (see _diode_turn_offs and
    _diode_switching_loss)."""
    n = int(entry.get("n_turn_off_events", 0))
    n_unres = int(entry.get("n_turn_off_events_unresolved", 0))
    n_cap = int(entry.get("n_turn_off_events_capped", 0))
    n_drop = int(entry.get("n_turn_off_events_dropped", 0))
    E_drop = float(entry.get("E_sw_dropped", 0.0))
    E_tot = float(entry.get("E_sw_total", 0.0))
    if n_drop > 0 and E_drop > 0.01 * E_tot:
        warnings.warn(
            f"device_loss_summary: {n_drop} conduction stretches of "
            f"{name!r} conducted less than 1e-3 of the recovery charge "
            f"and were not counted as turn-offs, but together they "
            f"would add {E_drop:.3g} J (E_sw_total {E_tot:.3g} J). So "
            f"many tiny re-conductions usually mean a ringing or "
            f"chatter the time grid does not resolve; refine dt or use "
            f"engine='auto' to check.",
            RuntimeWarning, stacklevel=3)
    if n_unres > 0 and float(entry.get("E_sw_total", 0.0)) > 0:
        warnings.warn(
            f"device_loss_summary: {n_unres} of {n} reverse-recovery "
            f"turn-offs of {name!r} happen on a step longer than "
            f"t_rr = {t_rr:.3g} s. V_R is read at t_off + t_rr, inside "
            f"that step, where the solver has no information on how "
            f"v_D rose, so E_rr there depends on the step size. Use a "
            f"step no longer than t_rr around the turn-offs "
            f"(engine='pwl' with dt <= t_rr, or a smaller dt_max on "
            f"the adaptive engines), or give the diode's datasheet "
            f"t_rr in diode_specs if it is longer than {t_rr:.3g} s.",
            RuntimeWarning, stacklevel=3)
    if n_cap > 0:
        warnings.warn(
            f"device_loss_summary: {n_cap} of {n} turn-offs of {name!r} "
            f"conducted less forward charge than the recovery charge "
            f"and were capped at Q_F * V_R. Short re-conductions like "
            f"these usually come from a ringing the time grid does not "
            f"resolve (for example a snubber whose time constant is "
            f"shorter than dt); they are also counted in "
            f"n_turn_off_events and f_sw_estimate. Refine dt or use "
            f"engine='auto' to check.",
            RuntimeWarning, stacklevel=3)


def _warn_chatter_gaps(name: str, n_gaps: int, n_turn_offs: int,
                       t_gaps: float, t_cond: float, V_th: float,
                       g_on: float, engine: "Optional[str]") -> None:
    """RuntimeWarning when possible chatter gaps (:func:`_chatter_gaps`)
    make up most of a diode's recorded turn-offs and a material share
    of its conduction: at least 3 gaps, at least half of the turn-offs,
    at least 1 % of the conducting plus gap time. The snubbed
    fixed-engine chatter: 93 % of the turn-offs (100 kHz boost, 100 nF,
    dt = T/400); a 100 µF transformer rectifier at dt = 1.5 µs: 395 of
    400.

    Only on the fixed-step engine (``result.engine_used`` 'pwl', or a
    result that does not say): the mechanism is the trapezoidal rule's
    reflection at a fixed dt, which the L-stable TR-BDF2 steps of
    'trbdf2' / 'auto' and the event-driven 'dsed' do not have, and the
    warning's advice (compare with TR-BDF2) would be circular there.
    ``n_possible_chatter_gaps`` is still reported on every engine."""
    if engine in ("trbdf2", "dsed", "exact"):
        return
    if (n_gaps < 3 or 2 * n_gaps < n_turn_offs
            or not (t_gaps >= 0.01 * (t_cond + t_gaps))):
        return
    tau_uF = 1e-6 / g_on if g_on > 0 else float("nan")
    warnings.warn(
        f"device_loss_summary: {name!r} stopped conducting {n_gaps} "
        f"times between conducting stretches of at most "
        f"{_CHATTER_BLIP_STEPS} steps, without blocking more than "
        f"2·V_th = {2.0 * V_th:.3g} V "
        f"({100.0 * t_gaps / (t_cond + t_gaps):.3g} % of its conducting "
        f"time; {n_turn_offs} recorded turn-offs in all). This may be "
        f"numerical chatter of the fixed-step trapezoidal rule against "
        f"a capacitor across the diode (or in a tight loop with it): "
        f"for dt > 2·tau, tau = C·(1/g_on + R_loop), the rule reflects "
        f"each ON step from +V_th to about -V_th, the stamp drops OFF "
        f"after one step and the circuit recharges the capacitor to "
        f"V_th, over and over. It may also be real conduction that dt "
        f"resolves with only one or two steps. The numbers are "
        f"reported as recorded: if it is chatter, every gap is counted "
        f"as a turn-off, inflating n_turn_off_events, f_sw_estimate "
        f"and E_sw_total / P_sw_avg (one E_rr per gap), and the "
        f"current, duty and conduction loss follow the chattering "
        f"stamp. A smaller dt removes it only once dt is about 2·tau "
        f"or less (a rectifier capacitor with tau = 5 µs chattered at "
        f"dt = 16 µs, not at 12 µs and below); above that it does not, "
        f"and it can multiply the gaps (a snubbed boost: 4580 "
        f"turn-offs at dt = T/400, 15887 at T/2000). For a capacitor "
        f"directly across the diode, tau = C/g_on = {tau_uF:.3g} s per "
        f"µF at g_on = {g_on:.3g} S, out of reach for a snubber. To "
        f"check, compare with engine='trbdf2' (or engine='auto' "
        f"WITHOUT dt; with dt it runs this fixed-step engine), whose "
        f"TR-BDF2 steps do not reflect this mode, and treat a "
        f"disagreement as unresolved rather than taking either as the "
        f"reference: on a stiff snubbed circuit TR-BDF2 has errors of "
        f"its own. Modelling the capacitor's series resistance "
        f"lengthens tau.",
        RuntimeWarning, stacklevel=3)


def _diode_switching_loss(turn_offs: List[Dict[str, float]],
                          times: np.ndarray,
                          v_D: np.ndarray,
                          spec: Mapping[str, Any],
                          i_D: "Optional[np.ndarray]" = None,
                          ) -> Dict[str, float]:
    """Post-hoc reverse-recovery switching loss at each diode turn-off.

    Mirrors PSIM's diode-loss panel — two equivalent entry points:

    * **Raw ``Q_rr``** — loss per event ``E_rr = Q_rr · |V_R|`` (the
      simplest pattern; assumes ``Q_rr`` is roughly constant over
      the operating range, valid for hard-recovery diodes).
    * **Datasheet pair ``(E_rr_ref, V_R_ref)``** — loss per event
      ``E_rr = E_rr_ref · (|V_R| / V_R_ref)``. Use this when the
      datasheet quotes ``E_rr`` (energy per pulse) at a specific
      reference voltage, which is more common for fast/soft recovery
      diodes.

    Either form yields the same number when
    ``E_rr_ref = Q_rr · V_R_ref``. ``turn_offs`` comes from
    :func:`_diode_turn_offs`: ``V_R`` is the settled reverse voltage
    the diode blocks after the turn-off — the voltage it recovers
    against (full ``V_in`` for a hard-switched freewheel diode, near
    zero for a naturally commutated line rectifier).

    ``V_R`` is read one recovery time ``t_rr`` after the turn-off
    (``spec["t_rr"]``, default 100 ns); turn-offs whose own step is
    longer than ``t_rr`` cannot place that reading and are counted in
    ``n_turn_off_events_unresolved``.

    Two guards keep immaterial conduction out of the total, and both
    are reported:

    * a stretch whose forward charge ``Q_F`` is below ``1e-3`` of the
      recovery charge the spec asks for (``Q_rr``, ``E_rr_ref /
      V_R_ref``) is not a turn-off
      at all (``n_turn_off_events_dropped``; excluded from
      ``n_turn_off_events``, ``f_sw_estimate`` and the total). With
      the cap below, such a stretch could add at most 1e-3 of one
      real event's energy, so dropping it cannot change the total
      materially; ``E_sw_dropped`` reports what the dropped stretches
      would have added, and a RuntimeWarning fires if that exceeds
      1 % of the total. A spec with no recovery at all (counts only)
      judges the peak forward current ``I_F_peak`` instead, against
      ``1e-3`` of the median ``I_F_peak`` of the stretches that reach
      ``1e-3`` of the run's peak current. An ``E_rr_curve`` spec judges
      ``I_F_peak`` against ``1e-3`` of the curve's smallest tabulated
      positive current: the curve's own axis, on which E_rr itself is
      read (at ``I_F``, the current the diode carries when it is cut
      off). A curve's charge would scale with the stretch's own
      current, so a curve through the origin would ask nothing of a
      chatter blip and count every one.
      The materiality is judged against the event's own charge, not
      against the run's peak current: a boost with a 4 kA start-up
      inrush dropped all 237 of its 3-4 A light-load recoveries
      (each above Q_rr) that way, E_sw 4.9× and f_sw 5× low, silently;
    * no event recovers more energy than ``Q_F · V_R``, the stretch's
      own forward charge recovered against ``V_R``
      (``n_turn_off_events_capped``).

    The ideal ``SwitchedDiode`` kernel model has no physical
    recovery charge; this is a datasheet annotation, matching
    PSIM / LTspice "ideal-diode-with-Qrr" post-processing.
    """
    n_all = len(turn_offs)
    T = (times[-1] - times[0]) if times.size > 1 else 0.0
    Q_rr = float(spec.get("Q_rr", 0.0))
    E_rr_ref = float(spec.get("E_rr_ref", 0.0))
    V_R_ref = float(spec.get("V_R_ref", 0.0))
    E_rr_curve = spec.get("E_rr_curve")
    if E_rr_curve is not None and V_R_ref <= 0:
        raise ValueError(
            "diode_specs: E_rr_curve requires a positive V_R_ref.")
    if E_rr_curve is None and E_rr_ref > 0 and V_R_ref <= 0:
        raise ValueError(
            "diode_specs: E_rr_ref requires a positive V_R_ref "
            "(the reference reverse voltage from the datasheet).")
    has_rr = Q_rr > 0 or E_rr_ref > 0 or E_rr_curve is not None
    # The current axis of an E_rr_curve: its smallest tabulated
    # positive current (None for a curve with no positive current).
    I_tab = None
    if E_rr_curve is not None:
        I_pos = [float(i) for i, _ in E_rr_curve if float(i) > 0]
        I_tab = min(I_pos) if I_pos else None

    def _q_req(evs) -> np.ndarray:
        """Recovery charge the spec asks of each event (the energy it
        charges, before the Q_F cap, divided by V_R)."""
        if E_rr_curve is not None:
            I_F = np.asarray([ev["I_F"] for ev in evs], dtype=float)
            return _interp_energy_curve(I_F, E_rr_curve) / V_R_ref
        if E_rr_ref > 0:
            return np.full(len(evs), E_rr_ref / V_R_ref)
        return np.full(len(evs), Q_rr)

    def _peak(evs) -> np.ndarray:
        return np.asarray([ev.get("I_F_peak", np.inf) for ev in evs],
                          dtype=float)

    if not turn_offs:
        keep = np.zeros(0, dtype=bool)
    elif E_rr_curve is not None and I_tab is not None:
        # A curve is indexed by current, so materiality is judged on
        # that axis: the stretch's peak forward current against the
        # smallest current the datasheet tabulates. Not by charge: the
        # charge a curve asks for scales with the current, and a curve
        # through the origin (PLECS tables start at (0 A, 0 J)) asks a
        # 36 µA chatter blip for 1e-12 C, so all 44 blips of an RL
        # half-wave were counted (48 turn-offs, f_sw 720 Hz on 60 Hz).
        keep = _peak(turn_offs) >= _RR_MATERIAL_CURRENT_FRACTION * I_tab
    elif has_rr:
        Q_F_all = np.asarray([ev.get("Q_F", np.inf) for ev in turn_offs],
                             dtype=float)
        if E_rr_curve is not None:
            # A curve with no positive current: a constant charge.
            q_ref = np.full(len(turn_offs), max(
                float(e) for _, e in E_rr_curve) / V_R_ref)
        else:
            q_ref = _q_req(turn_offs)
        keep = Q_F_all >= _RR_MATERIAL_FRACTION * q_ref
    else:
        # Counts only: no charge or current scale from the spec. The
        # run's peak current is the first cut; the reference is then
        # the MEDIAN peak of the stretches that pass it (the typical
        # conduction), which is never above the run's peak, so this
        # drops no stretch the run-peak rule kept. A 4 kA start-up
        # inrush set the run-peak threshold at 4 A and dropped all 237
        # of a boost's 3-4 A light-load recoveries (f_sw 20 kHz on
        # 100 kHz).
        pk = _peak(turn_offs)
        first = np.asarray([ev.get("material_current",
                                   ev.get("material", True))
                            for ev in turn_offs], dtype=bool)
        if first.any() and np.all(np.isfinite(pk)):
            ref = float(np.median(pk[first]))
            keep = pk >= _RR_MATERIAL_CURRENT_FRACTION * ref
        else:
            keep = first
    dropped = [ev for ev, k in zip(turn_offs, keep) if not k]
    turn_offs = [ev for ev, k in zip(turn_offs, keep) if k]
    n_off = len(turn_offs)
    E_dropped = 0.0
    if has_rr and dropped:
        V_R_d = np.asarray([ev["V_R"] for ev in dropped], dtype=float)
        Q_F_d = np.asarray([ev.get("Q_F", 0.0) for ev in dropped],
                           dtype=float)
        E_dropped = float(np.sum(np.minimum(_q_req(dropped), Q_F_d)
                                 * V_R_d))

    bookkeeping = {
        "n_turn_off_events": int(n_off),
        "n_turn_off_events_dropped": int(n_all - n_off),
        "n_turn_off_events_capped": 0,
        "n_turn_off_events_unresolved": int(sum(
            1 for ev in turn_offs if ev.get("unresolved", False))),
        "f_sw_estimate": (float(n_off) / T) if T > 0 else 0.0,
        "E_sw_dropped": E_dropped,
    }
    if n_off == 0 or not has_rr:
        return {"E_sw_total": 0.0, "P_sw_avg": 0.0, **bookkeeping}

    V_R = np.asarray([ev["V_R"] for ev in turn_offs], dtype=float)

    if E_rr_curve is not None:
        # Nonlinear E_rr(I_F): interpolate the datasheet curve at the
        # forward current the diode was carrying just before recovery.
        I_F = np.asarray([ev["I_F"] for ev in turn_offs], dtype=float)
        E_per_event = _interp_energy_curve(I_F, E_rr_curve) * (V_R / V_R_ref)
    elif E_rr_ref > 0:
        E_per_event = E_rr_ref * (V_R / V_R_ref)
    else:
        E_per_event = Q_rr * V_R
    # A diode cannot recover more charge than it conducted: cap each
    # event at Q_F · V_R, the energy of recovering ALL of the stretch's
    # forward charge (the datasheet Q_rr assumes a forward current that
    # stored at least that much).
    Q_F = np.asarray([ev.get("Q_F", np.inf) for ev in turn_offs],
                     dtype=float)
    cap = Q_F * V_R
    capped = E_per_event > cap
    E_per_event = np.where(capped, cap, E_per_event)
    bookkeeping["n_turn_off_events_capped"] = int(capped.sum())
    E_total = float(np.sum(E_per_event))
    return {
        "E_sw_total": E_total,
        "P_sw_avg": (E_total / T) if T > 0 else 0.0,
        **bookkeeping,
    }


def _edge_law(kind: str, params: Mapping[str, Any]) -> tuple:
    """``(gated, g_on, g_off)`` of ``thermal::commutation_point`` for a
    component's kind and params (``builder.components()``): a switch is
    gated; a branch-form one has ``g_on = inf`` (its current is an
    unknown)."""
    return (kind == "switch", float(params.get("g_on", math.inf)),
            float(params.get("g_off", 0.0)))


def _switch_switching_loss(closed_trace: np.ndarray,
                            times: np.ndarray,
                            v_SW: np.ndarray,
                            i_SW: np.ndarray,
                            spec: Mapping[str, Any],
                            *,
                            closed_start: "Optional[np.ndarray]" = None,
                            v_start: "Optional[np.ndarray]" = None,
                            i_start: "Optional[np.ndarray]" = None,
                            window: "Optional[_views.TimeWindow]" = None,
                            law: "tuple" = (True, math.inf, 0.0),
                            impulse_t=(),
                            projected_limits: bool = True,
                            name: str = "",
                            ) -> Dict[str, float]:
    """Post-hoc turn-on / turn-off switching loss for an ideal-switch
    branch (MOSFET / IGBT equivalent).

    PSIM-style datasheet annotation: ``E_on`` and ``E_off`` are taken
    from the device datasheet at a reference operating point
    ``(V_ref, I_ref)`` and scaled linearly by both the blocking
    voltage and the conducting current at the transition::

        E_on_event  = E_on_ref  · (V_blocking / V_ref) · (I_load / I_ref)
        E_off_event = E_off_ref · (V_blocking / V_ref) · (I_load / I_ref)

    Transitions (turn-on False→True, turn-off True→False) are read
    from ``closed_trace``: the stamped mask the kernel recorded for
    every sample (``result.switch_states``) on a result from
    :func:`pulsim.simulate`, or, only for a result without that
    record, ``switch_fn`` re-evaluated after the run (with a
    RuntimeWarning).

    At each edge between samples k-1 and k the blocking voltage is
    the |v_SW| the switch holds while OPEN next to the edge (the
    sample before a turn-on, the sample after a turn-off) and the
    load current is the |i_SW| it carries while CLOSED next to it (the
    sample after a turn-on, the sample before a turn-off). Both are
    measured, so a soft edge -- where the antiparallel diode holds the
    switch near 0 V, e.g. after a dead time -- costs about 0 J. With
    no dead time the complementary switch takes the current at the
    same instant and the switch blocks the full bus on the soft edge
    too: the two readings then have OPPOSITE signs (a switch would
    deliver energy crossing from one to the other), so the edge is
    soft and costs 0 J -- the kernel's rule,
    ``thermal::commutation_point``; ``law`` is its ``(gated, g_on,
    g_off)`` (:func:`_edge_law`; gated False for a diode's recovery
    table). A reverse current within ``(g_off + eps g_on)|v|`` -- the
    open device's own leakage plus the rounding of the closed law -- has
    no resolved sign: that edge is hard. An edge whose step carried an
    impulse of this device (``impulse_t``: the records' step starts) is
    never soft and reads its post-jump side one sample later, at the
    first regular state; a stored right limit is that state only where
    the engine projects it (``projected_limits``: the exact engine; a
    pwl / trbdf2 right limit at the jump is not, as in the kernel). A non-finite reading at an edge is refused.

    ``closed_start`` / ``v_start`` / ``i_start`` are the state at the
    start of the step after each sample
    (``_result_views.step_start_states``). Where the edge fired AT
    sample ``k-1`` (``engine='dsed'`` stores that event sample as the
    left limit and the switch already sits in its new state in
    ``closed_start[k-1]``), the post-edge quantity is read there, at
    the edge itself, instead of one whole step later: with 1 µs DSED
    steps the next sample is well into the on-time, and a DCM boost
    switch's E_on read 4.7 % high.

    ``window`` (a ``_result_views.TimeWindow``) keeps the edges whose
    step starts inside it (``window.starts_inside``), read on the whole
    run's samples, and averages over its length.
    """
    E_on_ref  = float(spec.get("E_on_ref",  0.0))
    E_off_ref = float(spec.get("E_off_ref", 0.0))
    E_on_curve = spec.get("E_on_curve")
    E_off_curve = spec.get("E_off_curve")
    # PLECS-style 3-D tables E(v, i, Tj). They take precedence over
    # the curve and the single-point form, because they carry
    # strictly more information — see `pulsim.loss_tables` for the
    # 40 % that the temperature-free model was leaving out.
    E_on_table = spec.get("E_on_table")
    E_off_table = spec.get("E_off_table")
    tj_spec = spec.get("Tj")
    if (E_on_table is not None or E_off_table is not None) \
            and tj_spec is None:
        raise ValueError(
            "switch_specs: a 3-D loss table is indexed by junction "
            "temperature, so `Tj` must be given alongside it — a "
            "scalar for a fixed junction temperature, an array on "
            "the result's time grid, or a callable t -> Tj. Without "
            "it there is no defensible temperature to read the "
            "table at, and picking one silently would hide exactly "
            "the error the table exists to fix.")
    V_ref = float(spec.get("V_ref", 0.0))
    I_ref = float(spec.get("I_ref", 0.0))
    T = (times[-1] - times[0]) if times.size > 1 else 0.0
    if window is not None:
        T = window.span if times.size > 1 else 0.0

    # Detect edges. Diff of the boolean trace gives ±1 at transitions.
    diff = np.diff(closed_trace.astype(np.int8))
    turn_on_k  = np.flatnonzero(diff == +1) + 1   # index post-edge
    turn_off_k = np.flatnonzero(diff == -1) + 1
    if window is not None and not window.whole:
        turn_on_k = turn_on_k[window.starts_inside(turn_on_k)]
        turn_off_k = turn_off_k[window.starts_inside(turn_off_k)]
    n_on  = int(turn_on_k.size)
    n_off = int(turn_off_k.size)
    bookkeeping = {
        "n_turn_on_events": n_on,
        "n_turn_off_events": n_off,
        "f_sw_estimate": (float(n_on + n_off) / (2.0 * T)) if T > 0
                                else 0.0,
    }
    has_on = ((E_on_ref > 0) or (E_on_curve is not None)
              or (E_on_table is not None))
    has_off = ((E_off_ref > 0) or (E_off_curve is not None)
               or (E_off_table is not None))
    if (n_on == 0 and n_off == 0) or (not has_on and not has_off):
        return {
            "E_sw_on_total": 0.0,
            "E_sw_off_total": 0.0,
            "E_sw_total": 0.0,
            "P_sw_avg": 0.0,
            **bookkeeping,
        }
    # V_ref anchors the CURVE and single-point forms only. A 3-D
    # table carries voltage as one of its own axes, so demanding a
    # reference voltage there would be asking for a number that has
    # nowhere to go.
    needs_v_ref = ((has_on and E_on_table is None)
                   or (has_off and E_off_table is None))
    if needs_v_ref and V_ref <= 0:
        raise ValueError(
            "switch_specs: V_ref must be positive — it anchors the "
            "datasheet E_on/E_off reference bus voltage. (A 3-D "
            "E_on_table / E_off_table needs no V_ref: voltage is one "
            "of the table's axes.)")

    # Blocking voltage = the OFF-state v_SW (across the open switch).
    # That's the sample BEFORE a turn-on edge and the sample AFTER a
    # turn-off edge — in both cases the switch is "open / blocking".
    # Load current = the ON-state |i_SW| in the conducting interval
    # adjacent to the edge. For turn-on that's the sample at k (just
    # after closing); for turn-off it's the sample at k-1 (just before
    # opening).
    cl = np.asarray(closed_trace, dtype=bool)
    cl_s = cl if closed_start is None else np.asarray(closed_start, bool)
    v_s = v_SW if v_start is None else np.asarray(v_start, dtype=float)
    i_s = i_SW if i_start is None else np.asarray(i_start, dtype=float)

    def _post_edge(arr: np.ndarray, arr_s: np.ndarray,
                   idxs: np.ndarray) -> np.ndarray:
        """``arr`` just after the edge between ``idxs - 1`` and
        ``idxs``: at the start of the step if the switch is already in
        its new state there, else at the end sample ``idxs``."""
        pre = np.clip(idxs - 1, 0, arr.size - 1)
        at_edge = cl_s[pre] == cl[idxs]
        return np.where(at_edge, arr_s[pre], arr[idxs])

    def _edge_loss(idxs: np.ndarray, E_ref: float, curve,
                    *, blocking_at_post_edge: bool,
                    load_at_post_edge: bool,
                    table=None) -> float:
        if idxs.size == 0:
            return 0.0
        pre_k = np.clip(idxs - 1, 0, v_SW.size - 1)
        load_k = idxs if load_at_post_edge else pre_k
        V_blk = (_post_edge(v_SW, v_s, idxs)
                 if blocking_at_post_edge else v_SW[pre_k])
        I_load = (_post_edge(i_SW, i_s, idxs)
                  if load_at_post_edge else i_SW[pre_k])
        imp = np.isin(times[pre_k], np.asarray(impulse_t, dtype=float))
        # the jump's own step is not a regular state: read past it, unless
        # the post-edge side is an event's right limit (dsed, projected)
        late = imp & ((cl_s[pre_k] != cl[idxs]) | (not projected_limits))
        if late.any():
            # no sample after the jump's step: both sides before the edge
            # (LossTracker::settle_deferred_)
            nxt = np.where(idxs + 1 < v_SW.size, idxs + 1, pre_k)
            if blocking_at_post_edge:
                V_blk = np.where(late, v_SW[nxt], V_blk)
            if load_at_post_edge:
                I_load = np.where(late, i_SW[nxt], I_load)
        if not (np.all(np.isfinite(V_blk)) and np.all(np.isfinite(I_load))):
            raise RuntimeError(f"switch_specs[{name!r}]: a non-finite "
                             "commutation point")
        if E_ref <= 0 and curve is None and table is None:
            return 0.0
        gated, g_on, g_off = law
        if gated:
            # a soft edge costs nothing (thermal::commutation_point)
            rounding = np.finfo(float).eps * g_on if math.isfinite(g_on) else 0.0
            i_floor = (g_off + rounding) * np.abs(V_blk)
            hard = ~((V_blk * I_load < 0.0) & (np.abs(I_load) > i_floor)) | imp
            V_blk, I_load, load_k = V_blk[hard], I_load[hard], load_k[hard]
        V_blk, I_load = np.abs(V_blk), np.abs(I_load)
        if table is not None:
            # The 3-D table needs no V_ref scaling: the voltage IS
            # one of its axes.
            tab = _as_loss_table(table)
            tj_arr = _resolve_tj(tj_spec, times)
            return tab.total(V_blk, I_load, tj_arr[load_k])
        if curve is not None:
            # Nonlinear E(I) from the datasheet curve (at V_ref), scaled
            # linearly by the actual blocking voltage.
            E_base = _interp_energy_curve(I_load, curve)
            return float(np.sum(E_base * (V_blk / V_ref)))
        # Linear (single-point) datasheet scaling.
        if I_ref <= 0:
            raise ValueError(
                "switch_specs: I_ref must be positive when using the "
                "single-point E_on_ref/E_off_ref scaling.")
        return float(np.sum(E_ref * (V_blk / V_ref) * (I_load / I_ref)))

    # Turn-on:  V_blk = pre-edge (open), I_load = post-edge (just closed).
    # Turn-off: V_blk = post-edge (now open), I_load = pre-edge (was closed).
    E_on_total = _edge_loss(turn_on_k,  E_on_ref, E_on_curve,
                              blocking_at_post_edge=False,
                              load_at_post_edge=True,
                              table=E_on_table)
    E_off_total = _edge_loss(turn_off_k, E_off_ref, E_off_curve,
                              blocking_at_post_edge=True,
                              load_at_post_edge=False,
                              table=E_off_table)
    E_total = E_on_total + E_off_total
    return {
        "E_sw_on_total": E_on_total,
        "E_sw_off_total": E_off_total,
        "E_sw_total": E_total,
        "P_sw_avg": (E_total / T) if T > 0 else 0.0,
        **bookkeeping,
    }


def _kernel_loss_records(result) -> Dict[str, Any]:
    """Map device name -> ``DeviceLossRecord`` for devices tracked by an
    in-kernel loss port (``CircuitBuilder.set_device_losses``), or ``{}``
    when the result carries no usable kernel loss records."""
    recs = getattr(result, "_device_losses", None)
    if not recs or not callable(getattr(result, "loss_events", None)):
        return {}
    return {str(r.device): r for r in recs}


def _use_kernel_switching(k_rec: Any, user_spec: Any) -> bool:
    """Whether to source a device's switching losses from
    ``result.loss_events`` rather than re-estimating from sampled waveforms.

    Uses the kernel record when its port has an ``E_on`` or ``E_off`` table
    (a caller's post-hoc spec for that device is then ignored, with a
    warning). A conduction-only port leaves the device to the post-hoc path:
    without a spec it reports no switching numbers. ZVS / ZCS runs and zero-valued ``LossTable`` ports
    set ``has_e_on`` / ``has_e_off`` on ``DeviceLossRecord`` and therefore
    keep the kernel's ``0.0 J`` result instead of being overwritten.
    """
    if k_rec is None:
        return False
    has_on = getattr(k_rec, "has_e_on", None)
    has_off = getattr(k_rec, "has_e_off", None)
    if has_on is not None or has_off is not None:
        tables = bool(has_on) or bool(has_off)
    else:
        tables = (float(getattr(k_rec, "E_on", 0.0)) > 0.0
                  or float(getattr(k_rec, "E_off", 0.0)) > 0.0)
    if tables and user_spec is not None:
        warnings.warn(
            f"device_loss_summary: {getattr(k_rec, 'device', '?')!r} has an in-kernel "
            "loss port with switching tables (set_device_losses); its recorded events "
            "are used and the post-hoc switch_specs / diode_specs entry is ignored",
            UserWarning, stacklevel=3)
    return tables


def _kernel_switching_loss(
    events: np.ndarray,
    win: "_views.TimeWindow",
    *,
    kind: str = "switch",
) -> Dict[str, Any]:
    """Aggregate kernel-recorded commutation events (``result.loss_events``)
    over ``win``.

    Events belong to the window when ``win.a <= ev["t"] < win.b`` — the
    same half-open rule as ``TimeWindow.starts_inside`` and
    :func:`impulse_losses`, so adjacent windows partition the events
    without double-counting and a resumed run's inherited pre-split
    events are excluded automatically.
    """
    if events.size:
        t_ev = events["t"]
        ev = events[(t_ev >= win.a) & (t_ev < win.b)]
    else:
        ev = events
    is_on = ev["kind"] == "on"
    is_off = ev["kind"] == "off"
    n_on = int(np.count_nonzero(is_on))
    n_off = int(np.count_nonzero(is_off))
    E_on = float(math.fsum(ev["E"][is_on])) if n_on else 0.0
    E_off = float(math.fsum(ev["E"][is_off])) if n_off else 0.0
    E_total = E_on + E_off
    T = win.span if win.times_full.size > 1 else 0.0
    if kind == "diode":
        f_sw = (float(n_off) / T) if T > 0 else 0.0
    else:
        f_sw = (float(n_on + n_off) / (2.0 * T)) if T > 0 else 0.0
    return {
        "E_sw_on_total": E_on,
        "E_sw_off_total": E_off,
        "E_sw_total": E_total,
        "P_sw_avg": (E_total / T) if T > 0 else 0.0,
        "n_turn_on_events": n_on,
        "n_turn_off_events": n_off,
        "f_sw_estimate": f_sw,
    }


def _resolve_core_material(spec: Mapping[str, Any]) -> Any:
    """Pull a ``CoreMaterial`` out of a core_loss_specs entry. Accepts
    either ``{"material": "<catalog-name>"}`` or
    ``{"material": <CoreMaterial>}`` or
    ``{"K": ..., "alpha": ..., "beta": ...}`` (inline triplet)."""
    mat = spec.get("material")
    if mat is None:
        if "K" in spec and "alpha" in spec and "beta" in spec:
            return _magnetic.CoreMaterial(
                name=str(spec.get("name", "inline")),
                K=float(spec["K"]),
                alpha=float(spec["alpha"]),
                beta=float(spec["beta"]),
            )
        raise ValueError(
            "core_loss_specs entry must include either 'material' "
            "(name or CoreMaterial) or an inline {K, alpha, beta} "
            "triplet.")
    if isinstance(mat, str):
        return _magnetic.core_material(mat)
    return mat


def _inductor_core_loss(i_arr: np.ndarray,
                         times: np.ndarray,
                         L: float,
                         spec: Mapping[str, Any]) -> Dict[str, float]:
    """Compute Steinmetz / iGSE core loss for one inductor given the
    current trace + a per-device spec.

    Spec required keys:
      * ``N_turns``  — winding turn count.
      * ``A_core``   — magnetic cross-section (m²).
      * ``V_core``   — core volume (m³).
      * either ``material`` (str or CoreMaterial) or
        inline ``{K, alpha, beta}``.
    Spec optional keys:
      * ``use_igse`` (default True) — iGSE on the trace; falls back
        to classic Steinmetz at the dominant frequency when False.
      * ``f_op`` — frequency override for Steinmetz mode (Hz). If
        omitted, estimated from the trace via the largest non-DC FFT
        bin.
    """
    N = float(spec["N_turns"])
    A = float(spec["A_core"])
    V = float(spec["V_core"])
    if N <= 0 or A <= 0 or V <= 0:
        raise ValueError(
            f"core_loss_specs requires N_turns, A_core and V_core "
            f"all strictly positive; got N={N}, A={A}, V={V}.")
    material = _resolve_core_material(spec)

    # Reconstruct flux density B(t) = L · i(t) / (N · A).
    B = (float(L) * i_arr) / (N * A)
    pk = _peak_at(times, B, key="B_peak")
    B_peak = pk["B_peak"]

    use_igse = bool(spec.get("use_igse", True)) and times.size >= 4
    P_v: float = 0.0
    if use_igse:
        try:
            P_v = float(_magnetic.igse_loss_density(B, times, material))
        except ValueError:
            # iGSE rejects traces shorter than one period or with
            # non-positive ΔB (DC-only signal). Fall through to the
            # Steinmetz path, which handles those degenerate cases
            # gracefully.
            use_igse = False
    if not use_igse:
        # Steinmetz needs a frequency. Estimate from FFT if not given.
        f_op = spec.get("f_op")
        if f_op is None:
            f_op = _estimate_dominant_frequency(B, times)
        P_v = float(_magnetic.steinmetz_loss_density(
            B_peak, float(f_op), material))
    P_core = float(P_v * V)
    T = (times[-1] - times[0]) if times.size > 1 else 0.0
    return {
        "P_core_avg": P_core,
        "E_core_total": P_core * T,
        **pk,
    }


def _estimate_dominant_frequency(B: np.ndarray,
                                  times: np.ndarray) -> float:
    """Estimate the dominant frequency in B(t) via the FFT, ignoring
    the DC bin. Returns 0 if the trace is too short or flat."""
    if times.size < 4 or B.size < 4:
        return 0.0
    # A variable-step grid has no single sample rate; resample
    # before inferring one (no-op on a fixed grid).
    from ._result_views import grid_is_uniform, resample_uniform
    if not grid_is_uniform(times):
        times, B, dt = resample_uniform(times, B)
    else:
        dt = float(np.mean(np.diff(times)))
    if dt <= 0:
        return 0.0
    # Subtract mean to suppress DC.
    spec = np.abs(np.fft.rfft(B - B.mean()))
    freqs = np.fft.rfftfreq(B.size, d=dt)
    if spec.size <= 1:
        return 0.0
    # Find the dominant non-DC bin. argmax over spec[1:] then offset.
    idx = int(np.argmax(spec[1:])) + 1
    return float(freqs[idx])


# ---------------------------------------------------------------
# Top-level summary.
# ---------------------------------------------------------------

def _warn_ideal_skipped(desc) -> None:
    # An ideal branch-form element (R_on = 0: g_on = inf) whose branch
    # unknown was not found: no v·i to report. Say so instead of dropping
    # the row silently (review M5).
    if desc.get("params", {}).get("branch_form"):
        warnings.warn(
            f"device_loss_summary: '{desc.get('name')}' is an ideal "
            "branch-form element (R_on = 0) whose branch current was not "
            "found in the result; it is left out of the summary (and of the "
            "thermal summary).", UserWarning, stacklevel=3)


def _impulse_cause(builder, result, rec) -> str:
    """The switch a re-initialisation record is booked to: the record's own
    ``cause`` (pwl / trbdf2: the gated element whose change entered the
    mode), else the record's switching element whose recorded state changed
    on the record's step (gated before diode), else its first element."""
    cause = getattr(rec, "cause", "") or ""
    if cause:
        return cause
    devices = list(getattr(rec, "devices", []) or [])
    try:
        states = np.asarray(result.switch_states, dtype=bool)
        times = np.asarray(result.times, dtype=float)
    except (AttributeError, TypeError, ValueError):  # no record: fall back
        states = times = None
    if states is not None and states.ndim == 2 and len(times) > 1:
        k = int(getattr(rec, "sample", -1))
        if k < 1:
            k = int(np.searchsorted(times, float(rec.t), side="right"))
        k = min(max(k, 1), len(times) - 1)
        before, after = states[k - 1], states[k]
        # dsed: the event's own row k is its left limit, its right limit is kept apart; on a
        # dt_out grid row k - 1 lies up to dt_out back and read the dead-time diode turn-on
        # as the cause (synchronous buck, dt_out 1e-6: DL booked -10 uJ, P_avg negative)
        ri = getattr(result, "right_limit_index", None)
        if ri is not None and len(ri):
            j = int(np.searchsorted(ri, k))
            rs = np.asarray(result.right_limit_switch_states, dtype=bool)
            if j < len(ri) and ri[j] == k and rs.shape[1:] == states.shape[1:]:
                before, after = states[k], rs[j]
        changed = []
        for name in devices:
            try:
                bit = int(builder.switch_index_of(name))
            except (IndexError, KeyError, ValueError):  # not a switch-kind branch
                continue
            if 0 <= bit < states.shape[1] and before[bit] != after[bit]:
                changed.append(name)
        if changed:
            gated = [n for n in changed if n not in _diode_names(builder)]
            return (gated or changed)[0]
    return devices[0] if devices else ""


def _newton_stage_steps(result, builder, bid: int, times, a: float, b: float,
                        v, i, v_s, i_s):
    """``(dE, i_s')``: what a static Newton device's steps add over the product of its v
    and i lines, and its step-start currents ``i_s`` with the stage values in (a copy).
    A step from a stage-combination start (the restart rule's,
    ``_result_views.newton_stage_starts``) is its power's line from the stage power to the
    end's, and its current's line from the stage current, as ``res.avg`` reads them (the
    current from the plain start read ll13's freewheel diode i_avg -11.7 %, i_rms -16 %).
    Any other step whose product of lines takes the sign opposite to both end powers
    inside it (the device changed mode in the step: a Shockley diode turning off,
    0.83 V, 0.38 A -> -12.8 V, ~0 A) is its power's line too, ``_recorders._product_pass``'s
    rule: the product booked a negative energy (ll13 0.00491 W against 0.0137 W at dt/10;
    a rectifier at dt 50 us -0.8 %). Steps cut by the window keep the product (shortcut: a
    window bound inside such a step reads P_avg / i_avg up to ~1.5e-3 off res.avg, measured;
    upgrade if a window must end there)."""
    from ._result_views import newton_stage_starts
    n = times.size
    got = newton_stage_starts(result, n, builder, bid)
    stage = np.zeros(n, dtype=bool)
    dE = 0.0
    i_out = i_s
    if got is not None:
        rows, i_st, p_s = got
        ok = rows + 1 < n
        rows, i_st, p_s = rows[ok], i_st[ok], p_s[ok]
        i_out = i_s.copy()
        i_out[rows] = i_st
        stage[rows] = True
        ok = (times[rows] >= a) & (times[rows + 1] <= b)
        r, p_s = rows[ok], p_s[ok]
        h = times[r + 1] - times[r]
        prod = h * (2.0 * v_s[r] * i_s[r] + v_s[r] * i[r + 1] + v[r + 1] * i_s[r]
                    + 2.0 * v[r + 1] * i[r + 1]) / 6.0
        dE = float(np.sum(0.5 * h * (p_s + v[r + 1] * i[r + 1]) - prod))
    # the mode-change steps (the product pass's test, on the plain starts)
    k = np.arange(n - 1)
    k = k[~stage[:-1] & (times[:-1] >= a) & (times[1:] <= b) & (times[1:] > times[:-1])]
    u0, i0, du, di = v_s[k], i_s[k], v[k + 1] - v_s[k], i[k + 1] - i_s[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        sv = -0.5 * (u0 / du + i0 / di)        # the product parabola's vertex
        qv = (u0 + du * sv) * (i0 + di * sv)
    p0, p1 = u0 * i0, v[k + 1] * i[k + 1]
    flip = (np.isfinite(sv) & (sv > 0) & (sv < 1) & (qv * p0 <= 0) & (qv * p1 <= 0)
            & (np.abs(qv) > 1e-9 * np.maximum(np.abs(p0), np.abs(p1))))
    if flip.any():   # line - product = h/6 * du * di per step
        dE += float(np.sum((times[k + 1] - times[k])[flip] * du[flip] * di[flip]) / 6.0)
    return dE, i_out


def _diode_names(builder) -> set:
    try:
        return {d.get("name", "") for d in builder.components() if d.get("kind") == "diode"}
    except AttributeError:  # a builder without components()
        return set()


def _warn_unsplit_loop(result, rec, cause, named) -> None:
    """Once per summary call and loop (the summary reads a view of the result): a capacitor
    loop whose energy is conserved but not split between its devices (the engine's walk
    follows one series path only)."""
    told = result.__dict__.setdefault("_unsplit_loop_warned", set()) if hasattr(result, "__dict__") else set()
    key = (cause, tuple(named))
    if key in told:
        return
    told.add(key)
    warnings.warn(
        f"losses: the capacitor loop closed at t = {float(rec.t):.9g} s through "
        f"{', '.join(repr(n) for n in named)} is not one series path with one time constant (a "
        f"branch point, a third capacitor, a device whose share has no closed form such as a "
        f"diode with a forward drop): its energy "
        f"dW = {float(rec.dW):.6g} J is conserved but not split between the devices. All of it "
        f"is booked to {cause!r}; the other devices of the loop read too little by their share. "
        f"engine='dsed' splits it by each device's law.", RuntimeWarning, stacklevel=3)


def impulse_losses(builder, result, *, t_from: Optional[float] = None,
                   t_to: Optional[float] = None) -> Dict[str, Dict[str, Any]]:
    """Impulsive re-initialisation energy per causing switch
    (add-branch-form-ideal-switch D4 / task 6.4).

    A mode with dependent states (a capacitor loop closed, an inductor
    cut-set opened by ideal elements) re-initialises them: the record
    ``result.reinit_records[k].dW`` is the energy that leaves the circuit at
    that instant (1 uF at 10 V closed onto 3 uF at 2 V through an ideal
    switch: 24 uJ). No resistor or switch conduction integral carries it.
    Returns ``{switch name: {"E_impulse_total", "n_impulses", "records"}}``;
    a record counts when its step starts inside ``[t_from, t_to)`` (the rule
    of the switching events). Engines without records give ``{}``. The exact
    engine's ``start_projection`` record (a given initial state the start mode
    cannot keep) is booked like any capacitor-loop closure when it names the
    ON switches / diodes the charge went through (``rec.devices``: a declared
    C_oss across a switch that is ON at t = 0); without devices it is caused
    by none and is not booked here. A record
    that carries per-device shares (``rec.energies``; ``engine='dsed'``: a
    projected collapse split by each switch / diode's law; ``pwl``: a
    capacitor loop closed inside one step through one series path, split by
    the devices' on-resistances) books each share to its device's
    ``E_impulse_total`` and the rest of ``dW`` to the cause. A pwl capacitor
    loop's ``energy_devices`` without ``energies`` names the loop's devices
    whose share is not derived (parallel paths, a forward drop, a Newton
    device): ``dW`` then stays the cause's. A share at or below
    ``1e-6·|dW|`` in size is left to the cause. A negative share (the
    cause's rest included) is not an impulse: the device dissipated less during the collapse than its
    collapsed (sampled) state does, so it corrects that device's sampled
    conduction (``"E_cond_correction"``, which ``device_loss_summary`` adds
    to ``E_total`` / ``P_avg``) and is not counted in ``n_impulses``.
    """
    out: Dict[str, Dict[str, Any]] = {}
    lo = -np.inf if t_from is None else float(t_from)
    hi = np.inf if t_to is None else float(t_to)
    for rec in getattr(result, "reinit_records", None) or []:
        if not (lo <= float(rec.t) < hi) or (
                getattr(rec, "kind", "") == "start_projection" and not rec.devices):
            continue
        # dsed's per-device split of a projected collapse; the rest of dW is the cause's
        shares = dict(zip(getattr(rec, "energy_devices", None) or (),
                          getattr(rec, "energies", None) or ()))
        cause = _impulse_cause(builder, result, rec)
        floor = 1e-6 * abs(float(rec.dW))
        named = list(getattr(rec, "energy_devices", None) or ())
        if named and not shares and getattr(rec, "kind", "") == "capacitor_loop" and abs(float(rec.dW)) > 0.0:
            _warn_unsplit_loop(result, rec, cause, named)
        shares = {k: float(v) for k, v in shares.items() if k != cause and abs(v) > floor}
        shares[cause] = float(rec.dW) - sum(shares.values())
        for name, E in shares.items():
            e = out.setdefault(name, {"E_impulse_total": 0.0, "n_impulses": 0, "records": []})
            if E < 0:
                e["E_cond_correction"] = e.get("E_cond_correction", 0.0) + E
                continue
            e["E_impulse_total"] += E
            e["n_impulses"] += 1
            e["records"].append(rec)
    return out


def device_loss_summary(
    builder,
    result,
    *,
    switch_fn: Optional[Callable[[float], Any]] = None,
    core_loss_specs: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    diode_specs: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    switch_specs: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    conduction_specs: Optional[Mapping[Any, Mapping[str, Any]]] = None,
    t_from: Optional[float] = None,
    t_to: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Walk every resistor, inductor, ideal-switch and switched-diode
    branch in ``builder`` and report each one's conduction
    statistics.

    Supported device kinds:

    * **resistor** — current is reconstructed from the node-voltage
      difference and ``R_ohms``. Reports ``i_avg``, ``i_rms``,
      ``i_peak`` plus ``P_avg`` and ``E_total``.
    * **inductor** — current is in the state vector directly.
      Reports the same current metrics. If a matching entry exists
      in ``core_loss_specs``, the entry also gets ``P_core_avg``,
      ``E_core_total`` and ``B_peak`` (Steinmetz / iGSE).
    * **diode** (ideal switched diode with ``g_on`` / ``g_off``) —
      the per-sample conduction state is the stamp the solver recorded
      (:mod:`pulsim._diode_state`; NOT ``v_D > V_th`` — a conducting
      PWL diode drops ``i / g_on``, far below ``V_th``). Reports the
      same current + power metrics as the resistor path, plus
      ``duty_conducting`` (time-weighted fraction of the run carrying
      forward current). A ``RuntimeWarning`` names the diode when the
      result carries no record (the state is then replayed from the
      kernel rule) or when the engine held it across its own
      commutation rule.
    * **switch** (ideal switch with ``g_on`` / ``g_off``) — the
      recorded stamped mask; without a record, ``switch_fn`` is
      re-evaluated (with a warning), and without either the switch
      entry is skipped (kept honest — no silent default).
    * **in-kernel loss ports** (``CircuitBuilder.set_device_losses``) —
      when ``result`` carries kernel commutation records
      (``result.loss_events(name)``), switching counts and energies
      (``E_sw_on_total``, ``E_sw_off_total``, ``E_sw_total``,
      ``P_sw_avg``, ``n_turn_on_events``, ``n_turn_off_events``,
      ``f_sw_estimate``) are read directly from those records over
      ``[t_from, t_to)`` rather than re-estimated from sampled
      waveforms, even when ``switch_specs`` / ``diode_specs`` are
      omitted. Circuits without ``set_device_losses`` are unaffected.
    * **ideal branch form** (``form='branch'``, ``R_on = 0``) — the solved
      branch current and ``v · i`` (``form='branch'``; 0 W of conduction),
      and always the impulsive category ``E_impulse_total`` /
      ``n_impulses`` / ``P_impulse_avg`` (0 when nothing was booked to it).
      A branch-form element with ``R_on > 0`` is reported as a conductance
      switch (``g_on = 1/R_on``) and gets the impulsive keys only when
      energy was booked to it. When a device with a kernel loss port has
      impulsive energy booked to it, the kernel deposited that energy in
      the port's junction too (``impulse_in_junction=True``; the port's
      ``device_energy(...)["E_impulse"]``), a ``dsed`` split collapse's
      share included (a negative share lowers the port's conduction).
    * **shockley_diode** (``add_shockley_diode``) — the current is the
      kernel's exponential law at each stored state
      (``static_device_readings``). Reports ``i_avg``,
      ``i_rms``, ``i_peak``, ``P_avg`` / ``E_total`` (``v_D · i_D``)
      and the law's ``I_S``, ``n``, ``V_T``, ``BV``. Its current
      matches a 1 mOhm sense resistor in series to 3e-12 A.
    * **mosfet_level1**, **igbt_level1** (without a tail),
      **nonlinear_diode** — the current is the kernel's device law at
      each stored state (``static_device_readings``). Reports ``i_avg``,
      ``i_rms``, ``i_peak``, ``P_avg`` / ``E_total`` (``v · i`` across the
      drain-source / collector-emitter / anode-cathode pins).
    * **lauritzen_diode**, **nonlinear_capacitor**, **igbt_level1** with a
      tail (``pwl`` / ``trbdf2``) — the same fields from the kernel table's
      committed pin current; ``P_avg`` is the absorbed ``(1/T)∫v·i`` (an
      energy-storing device adds ΔW/T).
    * **power_mosfet** — ``v_DS · i_D`` at the external pins, ``i_D =
      res.i(name)``; the composite's row is the whole device, so it
      OVERLAPS its own parts' rows (``name.rd``, ``name_body``): do not sum
      both. Left out with a warning when ``res.i`` refuses (undeclared
      linear C_gd / C_ds).
    * **pmsm_mna**, **induction_machine_mna** phases (``M_a`` …) — the
      solved phase current; ``P_avg`` is the phase's terminal power.
    * **excess_loss** (``add_excess_loss``) — the same kernel-law path:
      ``i_*`` are the MMF statistics, ``P_avg`` / ``E_total`` the in-loop
      excess core loss ``F·dΦ/dt``; ``category='core_loss'``, with the
      law's ``c`` and ``eps``.

    By default every figure covers the whole run, start-up included.
    ``t_from`` / ``t_to`` restrict it to a window: on a 230 V bridge
    rectifier (0.1 Ohm, 470 uF, 1 kOhm, ``t_end = 0.1`` s) a diode's
    ``V_f0 = 0.7, r_on = 0.02`` conduction loss reads 2.338 W over the
    run and 0.1358 W over 80-100 ms, 17x less: the start-up inrush
    dominates the whole-run average.

    A run seeded with ``initial_state`` (or resumed from a snapshot
    without ``stamped_mask``) has an UNSOLVED row 0
    (``result.switch_states_unsolved``): its state came from a solve
    whose mask the record does not know, so no switched-branch current
    is defined there. Every statistic, average and integral then runs
    from the first solved sample to the end of the run (one step less
    than the run on a fixed grid); see
    ``pulsim._result_views.solved_part``. Every entry carries the
    window it was taken over, ``t_window_start`` / ``t_window_end``
    (``t_window_start`` is ``t[1]`` on such a run): an energy or charge
    total leaves out ``[t[0], t[1]]`` (an RL freewheel seeded with
    ``i0=5`` A: diode charge 7.6 % low at 20 steps, 0.08 % at 2000).

    Every ``i_peak`` comes with its instant, ``t_i_peak`` (NaN for an
    empty trace or a conduction that is not measured; an inductor's
    ``B_peak`` carries ``t_B_peak``, over its stored rows only). The
    peak is taken over the stored rows AND the event limits: a row stored
    at an event is its left limit, the right limit lives in
    ``right_limit_states``, and when the right limit is the larger value
    (a diode turning on into a capacitor) it is the peak, so ``i_peak``
    can exceed the maximum over the stored rows (466.66420 A against
    254 A on a bridge rectifier's D1 turn-on, ``engine='exact'``). It
    is an attained value: ``pulsim.with_event_limits(result)`` holds it
    in the right-limit row one ulp after ``t_i_peak``.

    Parameters
    ----------
    builder, result
        A populated :class:`CircuitBuilder` and the
        :class:`SimulationResult` produced by it.
    t_from, t_to : float, optional
        Window in seconds, default the whole run (the names of
        :func:`pulsim.time_average` / :func:`pulsim.steady_state_stats`).
        It must lie inside the simulated span and have positive width.
        Every average, RMS, peak, duty, energy and ``E_cond_model``
        then covers ``[t_from, t_to]`` and nothing else: a bound inside
        a step cuts that step's own model, the line of its current and,
        on the pwl / trbdf2 step that flips a switch or diode, the
        trapezoid of its end powers (``_window_conductance``), so
        adjacent windows add up to the window spanning them to
        rounding, wherever the cuts fall. On a variable-step buck
        (``engine='auto'``, ``t_from`` 7.7 us into a period, 100
        periods) the diode loss reads 2.4249 W against 2.4248 W on a
        1 ns fixed grid; starting at the first sample after
        ``t_from`` read 2.4103 W. Switching events (gate edges, diode
        turn-offs) are found on the whole run and count when their
        step starts inside the window (``t_from <= t < t_to``), so
        adjacent windows count each once; ``f_sw_estimate`` and
        ``P_sw_avg`` divide by the window length. A diode's recorded
        state and its warnings are read on the whole run. The window
        used is reported as ``t_window_start`` / ``t_window_end``.
    switch_fn : callable, optional
        ``t -> SwitchStateMask`` used during the simulation. Not needed
        for a result of :func:`pulsim.simulate`: switch states are read
        from the recorded stamped mask (``result.switch_states``).
        Only a result without that record falls back to re-evaluating
        it (exact for a stateless switch_fn; a RuntimeWarning says
        so).
    core_loss_specs : mapping, optional
        Per-inductor core-loss configuration. Keys are inductor
        branch *names* (preferred, case-sensitive) or numeric
        branch ids. **Unknown names / ids raise ``KeyError``** —
        the helper refuses to silently ignore a typo. Values are
        mappings with::

            {"material": "N87" | CoreMaterial,
             "N_turns": int, "A_core": float (m²),
             "V_core": float (m³),
             "use_igse": bool = True,
             "f_op": float (Hz)  # optional, Steinmetz fallback}

        An inline triplet ``{"K": ..., "alpha": ..., "beta": ...}``
        is also accepted in place of ``material``.
    diode_specs : mapping, optional
        Per-diode datasheet annotations for reverse-recovery
        switching loss (PSIM-style). Keys are diode branch names or
        numeric branch ids. Two equivalent entry points::

            # Raw recovery charge — assumes Q_rr ~ constant.
            {"Q_rr": float (C)}

            # Datasheet energy + reference voltage — preferred for
            # fast / soft-recovery diodes that quote E_rr directly.
            {"E_rr_ref": float (J), "V_R_ref": float (V)}

            # Nonlinear datasheet E_rr(I_F) curve at V_R_ref — the most
            # faithful: E_rr is interpolated at the forward current the
            # diode carried just before each recovery.
            {"E_rr_curve": [(I_F, E_rr), …], "V_R_ref": float (V)}

        Any form also accepts ``"t_rr": float (s)``, the reverse
        recovery time (default 100 ns). For each end of a conducting
        stretch of the diode's recorded state the helper takes the
        reverse voltage ``V_R = max(−v_D, 0)`` at ``t_off + t_rr`` (one
        recovery time after
        the turn-off, a physical instant independent of the step size)
        and accumulates ``E_rr_event = Q_rr · V_R`` or
        ``E_rr_event = E_rr_ref · (V_R / V_R_ref)``, capped at the
        stretch's own forward charge times ``V_R``; stretches whose
        forward charge is below ``1e-3`` of the recovery charge asked
        for are dropped (by peak forward current when the spec is an
        ``E_rr_curve`` or gives no recovery, see
        ``_diode_switching_loss``). Every recorded stretch counts.
        Every diode entry reports ``n_possible_chatter_gaps``:
        blocking gaps between conducting stretches of at most 2 steps
        each, across which no step average of ``v_D`` falls below
        ``−2·V_th``, the signature of the fixed engine's trapezoidal
        chatter against a capacitor across the diode or in a tight
        loop with it; on the fixed-step engine a RuntimeWarning says
        which numbers that would inflate when they are most of the
        turn-offs and cover 1 % or more of the conducting time (see
        ``_chatter_gaps``). Reports ``E_sw_total``, ``P_sw_avg``,
        ``n_turn_off_events``, ``n_turn_off_events_dropped``,
        ``E_sw_dropped``, ``n_turn_off_events_capped``,
        ``n_turn_off_events_unresolved``, ``f_sw_estimate`` and the
        ``t_rr`` used. A RuntimeWarning names the diode when a
        turn-off falls on a step longer than ``t_rr`` (E_rr then
        follows the step size) or when events were capped.
    switch_specs : mapping, optional
        Per-switch datasheet annotations for MOSFET / IGBT-style
        turn-on / turn-off switching loss (PSIM-style). Keys are
        switch branch names or branch ids. Values::

            {"E_on_ref":  float (J),
             "E_off_ref": float (J),
             "V_ref":     float (V),
             "I_ref":     float (A)}

        Or, for the nonlinear datasheet energy-vs-current curves
        (interpolated at the actual switched current per event, linearly
        extrapolated beyond the tabulated range), supply ``E_on_curve``
        / ``E_off_curve`` instead of the single-point ``E_on_ref`` /
        ``E_off_ref`` (``I_ref`` is then unnecessary)::

            {"E_on_curve":  [(I, E_on), …],
             "E_off_curve": [(I, E_off), …],
             "V_ref":       float (V)}

        Transitions are read from the stamped mask the kernel
        recorded for every sample (``result.switch_states``); no
        ``switch_fn`` is needed for a result of
        :func:`pulsim.simulate`. Only a result without that record
        falls back to re-evaluating ``switch_fn`` (and warns). Per
        event::

            E_on  = E_on_ref  · (|V_blk| / V_ref) · (|I_load| / I_ref)
            E_off = E_off_ref · (|V_blk| / V_ref) · (|I_load| / I_ref)

        ``V_blk`` is the measured voltage across the OPEN switch
        (the sample before a turn-on, after a turn-off) and
        ``I_load`` the current through the CLOSED switch (the sample
        after a turn-on, before a turn-off), both as magnitudes. An
        edge whose two readings have OPPOSITE signs (passive
        convention) is soft and costs 0 J: the switch would deliver
        energy passing from one to the other, so the complementary
        device commutated the current (``thermal::commutation_point``,
        the rule of the in-kernel loss port), so give both switches of
        a leg a spec. Reports ``E_sw_on_total``,
        ``E_sw_off_total``, ``E_sw_total``, ``P_sw_avg``, plus
        ``n_turn_on_events`` / ``n_turn_off_events`` (soft edges
        included) / ``f_sw_estimate``.

        Soft and hard edges, measured on ``INV__HSa`` of a 600 V,
        10 kHz SPWM ``add_three_phase_vsi`` (10 Ohm + 5 mH star
        load, ``E_on_ref`` 4 mJ / ``E_off_ref`` 3.5 mJ at 600 V,
        50 A; ``t_from=20e-3`` over a 40 ms run, 200 edges each way):

        * with 1 us dead time, an edge where the switch carries
          FORWARD current (``i > 0``, n_pos to n_neg) blocks the bus
          plus the diode drop and is hard; an edge where the current
          is REVERSE sees the antiparallel diode's -0.8 V (signs
          agree) and costs that drop's share, 0.17 + 0.14 mJ.
          ``P_sw_avg`` 11.28 W;
        * with NO dead time the reverse-current edges see +600 V
          against a negative current: soft, 0 J (they cost
          120.6 + 99.9 mJ, 22.64 W, before add-ai-usage-guide 12.8).
          ``P_sw_avg`` 11.61 W, ``INV__LSa`` 10.99 W: the leg's
          22.60 W against the half-cycle closed form
          ``2 f (E_on + E_off) I / (50 A pi)`` = 22.65 W. It is 0.3 W over
          the dead-time value because the dead time lowers the load
          current (16.24 against 16.77 A rms), not a second edge.
    conduction_specs : mapping, optional
        Per-diode / per-switch offset+slope conduction model. Keys are
        device names or branch ids. Values give the PWL device
        characteristic (datasheet aliases accepted)::

            {"V_f0": float (V),   # forward-voltage offset (or V_ce0)
             "r_on": float (Ω)}   # ohmic slope        (or r_ce / r_d)

        When present, the entry gains ``P_cond_model_avg`` /
        ``E_cond_model`` computed as ``V_f0·|i| + r_on·i²`` over the
        device's actual current trace — strictly more accurate than the
        pure-resistive ``v²·g`` ``P_avg`` for IGBTs and diodes (the
        ``V_f0`` offset dominates conduction loss at low current). MOSFETs
        set ``V_f0 = 0`` and use ``r_on`` alone.

    Returns
    -------
    list of dict
        One entry per known device in branch-id order. Unknown
        kinds (sources, capacitors, ...) are skipped silently.
    """
    from ._recorders import refuse_decimated
    if not hasattr(result, "times"):   # it was "'str' object has no attribute 'times'"
        from .errors import options_error
        raise options_error("result", (
            "device_loss_summary(builder, result): result must be the result of a run "
            f"of this builder (pulsim.simulate(...)); got {type(result).__name__} "
            f"{result!r:.80}"))
    refuse_decimated(result, "device_loss_summary")
    # The window every statistic is taken over (the whole run by
    # default), checked against the run as simulated.
    # The events inside stored steps as rows (the fixed engine's event
    # split under the restart rule; _result_views.with_inner_events).
    result = _views.with_inner_events(result)
    t_all = np.asarray(result.times, dtype=float)
    span = (float(t_all[0]), float(t_all[-1])) if t_all.size else None
    # From the first solved sample on: a seeded, unsolved row 0 has no
    # defined switched-branch current (_result_views.solved_part).
    result = _views.solved_part(result)
    states = _states_as_array(result)
    times = _times_as_array(result)
    win = _views.TimeWindow(times, t_from, t_to, span=span,
                            what="device_loss_summary", band=_views.end_band(result))
    times_w = win.times
    T = win.span if times.size > 1 else 1.0

    def _duty(mask: np.ndarray) -> float:
        return (_time_fraction(mask, times) if win.whole
                else win.fraction(mask))

    try:
        comps_by_bid = {c["branch_id"]: c for c in builder.components()}
    except Exception:
        comps_by_bid = {}
    known_names = {c.get("name") for c in comps_by_bid.values()
                     if c.get("name")}
    known_bids = set(comps_by_bid)
    magnetic_resistances = set()
    if getattr(builder, "magnetic_nodes", None) is not None and builder.magnetic_nodes():
        for c in comps_by_bid.values():
            nm = c.get("name")
            if c.get("kind") != "resistor" or not nm:
                continue
            try:
                builder.magnetic_element(nm)
            except KeyError:
                continue
            magnetic_resistances.add(nm)

    def _build_spec_lookup(
        specs: Optional[Mapping[Any, Mapping[str, Any]]],
        kw: str,
    ) -> tuple[Dict[int, Mapping[str, Any]],
                  Dict[str, Mapping[str, Any]]]:
        """Split a ``{name|bid: spec}`` mapping into name- and
        bid-keyed lookups, raising loudly on unknown references."""
        by_bid: Dict[int, Mapping[str, Any]] = {}
        by_name: Dict[str, Mapping[str, Any]] = {}
        if specs is None:
            return by_bid, by_name
        for key, spec in specs.items():
            if isinstance(key, int):
                if key not in known_bids:
                    raise KeyError(
                        f"{kw}: branch_id={key!r} not found in the "
                        f"builder (known ids: {sorted(known_bids)}).")
                by_bid[key] = spec
            else:
                k_str = str(key)
                if k_str not in known_names:
                    raise KeyError(
                        f"{kw}: no device named {k_str!r} in the "
                        f"builder (known names: {sorted(known_names)}).")
                by_name[k_str] = spec
        return by_bid, by_name

    # Build per-spec lookups (name + bid keyed) with strict validation
    # — unknown references are user errors, not silent skips.
    core_by_bid, core_by_name = _build_spec_lookup(
        core_loss_specs, "core_loss_specs")
    diode_by_bid, diode_by_name = _build_spec_lookup(
        diode_specs, "diode_specs")
    switch_by_bid, switch_by_name = _build_spec_lookup(
        switch_specs, "switch_specs")
    # A diode's recovery TABLE is read on the exact steady-state route's
    # period map only; here it used to be ignored without a word.
    for bid_, desc_ in comps_by_bid.items():
        if desc_.get("kind") == "diode" and (
                bid_ in switch_by_bid or desc_.get("name") in switch_by_name):
            raise ValueError(
                f"switch_specs names diode {desc_.get('name')!r}: a diode's "
                "recovery-energy table (E_off_table) is read on the exact "
                "steady-state route's period map only (pulsim.design "
                "Evaluator, steady=SteadySpec(method='pss'), engine "
                "'dsed'); give the sampled summary its recovery through "
                "diode_specs.")
    cond_by_bid, cond_by_name = _build_spec_lookup(
        conduction_specs, "conduction_specs")
    # A gated PWL device (IGBT with reverse blocking, GTO, thyristor) is a
    # diode row: its switching energies would be dropped in silence.
    for c in comps_by_bid.values():
        if "gate" in (c.get("params") or {}) and (
                int(c["branch_id"]) in switch_by_bid
                or str(c.get("name")) in switch_by_name):
            raise ValueError(
                f"switch_specs: {c.get('name')!r} is a gated PWL device "
                "(IGBT with reverse_blocking, GTO, thyristor); its switching "
                "energies are not modelled by device_loss_summary yet. Drop "
                "the entry, or use reverse_blocking=False for the IGBT.")

    # Kernel loss-port records (add-in-kernel-event-losses task 5.1):
    # empty dict when the circuit has no set_device_losses ports.
    kernel_loss_records = _kernel_loss_records(result)

    # The kernel's per-sample record of the stamped mask (None for a
    # result that carries none) and each switch-kind branch's bit.
    kernel_masks, _ = _views.recorded_switch_states(result, builder)
    try:
        switch_bits = _views.switch_bits_by_branch(builder)
    except Exception:  # noqa: BLE001 — a duck-typed builder
        switch_bits = {}
    # Where each step STARTS (the right limit of the sample before it;
    # the sample itself except at an engine='dsed' event). Every time
    # integral below runs each step from there to its end sample.
    states_s, masks_s = _views.step_start_states(result, states,
                                                 kernel_masks)
    # every time integral (i_avg, i_rms, E) of the PWL diodes, switches,
    # resistors, inductors and branch-form ideal elements: from the restart
    # rule's quadrature starts where stored (the same arrays otherwise);
    # edges and peaks keep the state values above
    states_q, masks_q = _views.quadrature_overlay(result, states_s, masks_s)
    # the interval means (esdirk43, exact) per step: the conductance
    # branches read each one-stamp step as the quadratic through it
    states_m = _row_means(result, np.asarray(times, dtype=float), states.shape[1])
    states_q, masks_q, mean_starts = _views.mean_step_right_limits(
        result, states_q, masks_q, states_m)
    # The fixed engine's steps that start from a sample solved under another
    # mask (no right limit stored there): its trapezoidal rule takes such a
    # step half under each mask, so every current in it jumps at the step's
    # midpoint (a buck's inductor current lags h/2 * di/dt: 3.4101 A against
    # the exact 3.4280 A at dt = 1e-7), and the trapezoid of the end powers
    # is that jump; a resistor reads them as a switch does. TR-BDF2's step
    # after an edge starts AT the edge (3.4280 A) under the end mask: every
    # conductance branch reads it from its end values (`at_end`).
    flip = at_end = None
    engine = getattr(result, "engine_used", None)
    if (engine in ("pwl", "trbdf2") and kernel_masks is not None
            and masks_s is not None and masks_s.shape == kernel_masks.shape):
        cols = slice(None)
        if engine == "trbdf2":
            # gate edges only: at a diode's own event the stored row is at
            # the crossing and the trapezoid of r.i stays the reading
            # (rectifier charge within 9e-5 of the load's; the rectangle
            # read it up to 2.0e-4 off)
            try:
                gated = {int(c.get("branch_id", -1)) for c in builder.components()
                         if c.get("kind") == "switch"}
            except Exception:  # noqa: BLE001 — a duck-typed builder
                gated = set()
            cols = [b for bid, b in switch_bits.items()
                    if bid in gated and 0 <= b < kernel_masks.shape[1]]
        flip = np.zeros(kernel_masks.shape[0], dtype=bool)
        flip[1:] = np.any(masks_s[:-1, cols] != kernel_masks[1:, cols], axis=1)
        if engine == "trbdf2":
            flip, at_end = None, flip
    # The same, restricted to the window (bounds interpolated). States
    # and masks are read on the WHOLE run first: a diode's recorded
    # state, its turn-offs and a switch's edges need the samples
    # around the window bounds too.
    states_w, states_s_w = win.cont(states, states_s)
    states_q_w = states_s_w if states_q is states_s else win.cont(states, states_q)[1]
    # The readers that integrate the solved state itself (Newton devices,
    # branch-form ideal elements) start TR-BDF2's step after a gate edge
    # from its end row, as `_window_conductance` does with `at_end`: their
    # current jumps there too (a Shockley diode in series with the buck's
    # switch read i_rms -1.35e-4 at dt = 5e-8 against the restart-rule
    # reference, the switch +2.3e-5). Peaks do not move: an end row is a sample.
    # Built on first use (two copies of the states), by those readers only.
    _edge_cache: Dict[str, np.ndarray] = {}

    def _edge_starts() -> "Tuple[np.ndarray, np.ndarray, np.ndarray]":
        if not _edge_cache:
            e, q, q_w = states_s, states_q, states_q_w
            if at_end is not None and at_end.any():
                k = np.flatnonzero(at_end)
                e, q = states_s.copy(), states_q.copy()
                e[k - 1] = q[k - 1] = states[k]
                q_w = win.cont(states, q)[1]
            _edge_cache.update(e=e, q=q, q_w=q_w)
        return _edge_cache["e"], _edge_cache["q"], _edge_cache["q_w"]

    _sq_fn = getattr(result, "_interval_sq_fn", None) if states_m is not None else None
    _sq_cache: Dict[Tuple[int, int, float], np.ndarray] = {}

    def _branch_vsq(desc_nodes, off: float = 0.0) -> "Optional[np.ndarray]":
        """Per sample the exact mean of ``(v - off)²`` over its step, ``v`` the branch
        voltage (grid runs on engine='dsed'; NaN where none), or None. One native pass
        for every two-terminal branch of the circuit, and every diode / switch at its
        V_f, on first use. With the offset inside the square there is no cancellation
        (mean v² − 2·V_f·mean v + V_f² lost the 1 mV over a 0.7 V drop)."""
        if _sq_fn is None:
            return None
        key = (int(desc_nodes[0]), int(desc_nodes[1]), float(off))
        if key not in _sq_cache:
            comps = builder.components() if hasattr(builder, "components") else ()
            keys = {(int(c["nodes"][0]), int(c["nodes"][1]), 0.0) for c in comps
                    if len(c.get("nodes") or ()) == 2 and None not in c["nodes"]}
            keys |= {(int(c["nodes"][0]), int(c["nodes"][1]), float(c["params"]["V_f"]))
                     for c in comps if len(c.get("nodes") or ()) == 2
                     and None not in c["nodes"] and (c.get("params") or {}).get("V_f")}
            keys = sorted((keys | {key}) - set(_sq_cache))
            got = _sq_fn([[(c, w) for c, w in ((a, 1.0), (b, -1.0)) if c >= 0]
                          + ([(-1, -o)] if o else []) for a, b, o in keys],
                         [(j, j) for j in range(len(keys))])
            if got is None:
                return None
            tf = np.asarray(times, dtype=float)
            rows = _rows_of_intervals(tf, got[0], got[1], np.asarray(got[2], dtype=float))
            _window_part_sq(rows, tf, keys, got, lambda cut: _sq_fn(
                [[(c, w) for c, w in ((a, 1.0), (b, -1.0)) if c >= 0]
                 + ([(-1, -o)] if o else []) for a, b, o in keys],
                [(j, j) for j in range(len(keys))], cut))
            _sq_cache.update({pq: rows[:, j] for j, pq in enumerate(keys)})
        return _sq_cache[key]

    def _window_part_sq(rows, tf, keys, got, head) -> None:
        """A step a window bound cuts holds, in ``rows``, the exact mean square over its part
        inside the window (native cut, ``head``), not over the whole step: an inductor cut's
        spike at a step's start sat outside [86 us, 96 us) and read -121 J for 5.5e-12 J."""
        if win.whole or tf.size < 2:
            return
        ov, h = win.overlap(), np.diff(tf, prepend=tf[0])
        for k in np.flatnonzero((ov > 0.0) & (ov < h * (1.0 - 1e-12))):
            def part(x):   # ∫ over [t[k-1], t[k-1] + x], per key
                if x <= 0.0:
                    return 0.0
                if x >= h[k] * (1.0 - 1e-12):
                    return rows[k] * h[k]
                g2 = head([(int(k), float(x))])
                ok = g2 is not None and len(g2[0]) == 1 and np.isclose(
                    g2[0][0], tf[k - 1], rtol=0.0, atol=1e-12 * abs(tf[k - 1]) + 1e-300)
                return x * np.asarray(g2[2], dtype=float)[0] if ok else None
            lo, hi = part(max(win.a, tf[k - 1]) - tf[k - 1]), part(min(win.b, tf[k]) - tf[k - 1])
            # None: NaN, the step keeps the quadratic through its mean, pro rata
            rows[k] = np.nan if lo is None or hi is None else (hi - lo) / ov[k]

    def _branch_v(st: np.ndarray, desc_nodes) -> np.ndarray:
        f, to = desc_nodes
        return (_node_voltage_trace(st, int(f))
                - _node_voltage_trace(st, int(to)))

    _imp_cache: Dict[str, List[float]] = {}

    def _impulse_times() -> Dict[str, List[float]]:
        """{switch: the start times of the steps that carried an impulse of
        its structure} (its cause and the elements that flipped with it),
        computed once."""
        if not _imp_cache:
            _imp_cache["\0"] = []
            for r in getattr(result, "reinit_records", None) or []:
                if not float(r.dW) > 0:
                    continue
                for n in {_impulse_cause(builder, result, r), *r.devices}:
                    _imp_cache.setdefault(n, []).append(float(r.t))
        return _imp_cache

    def _ideal_entry(bid: int, desc, kind: str) -> "Optional[Dict[str, Any]]":
        # An ideal branch-form element (R_on = 0) has no conductance law:
        # its current is its own solved unknown i_s (what result.i reads),
        # its voltage the node difference. Each step is the line in i; the
        # power is the line between the step's end powers v·i (V_f·i while
        # ON — linear in i, so exact; g_off·v² while OFF), never v-line
        # times i-line: across a commutation step that product invents a
        # loss (0.038 W on a 24 V, 0.5 A ideal buck) the element cannot have.
        try:
            col = int(builder.pool.branch_var_id_for_switch(bid, builder.graph))
        except Exception:  # noqa: BLE001 — no branch unknown: leave it out
            return None
        nodes = desc.get("nodes", (None, None))
        if col < 0 or nodes[0] is None or nodes[1] is None:
            return None
        _, states_qe, states_qe_w = _edge_starts()
        i_w, i_ws, i_wq = states_w[:, col], states_s_w[:, col], states_qe_w[:, col]
        p_w, p_ws = win.cont(_branch_v(states, nodes) * states[:, col],
                             _branch_v(states_qe, nodes) * states_qe[:, col])
        if times_w.size > 1 and T > 0:
            i_avg = _views.pl_integral(times_w, i_w, i_wq) / T
            E = _views.pl_integral(times_w, p_w, p_ws)
            P = E / T
        else:
            i_avg, E, P = float(i_w.mean()), 0.0, float(p_w.mean())
        bit = switch_bits.get(int(bid), -1)
        entry: Dict[str, Any] = {
            "branch_id": int(bid), "kind": kind, "name": desc.get("name", ""),
            "form": "branch",
            "i_avg": float(i_avg),
            "i_rms": _time_weighted_rms(i_w, times_w, i_wq),
            **_peak_at(times_w, i_w, i_ws),
            "P_avg": float(P), "E_total": float(E),
        }
        params = desc.get("params", {})
        if kind == "diode":
            entry["V_th"] = float(params.get("V_th", 0.0))
            entry["V_f"] = float(params.get("V_f", 0.0))
        if kernel_masks is not None and 0 <= bit < kernel_masks.shape[1]:
            closed = np.asarray(kernel_masks[:, bit], dtype=bool)
            entry["duty_conducting" if kind == "diode" else "duty_closed"] = _duty(closed)
            spec = (switch_by_bid.get(bid) or switch_by_name.get(entry["name"])
                    if kind == "switch" else None)
            k_rec = kernel_loss_records.get(entry["name"])
            if _use_kernel_switching(k_rec, spec):
                entry.update(_kernel_switching_loss(
                    result.loss_events(entry["name"]), win, kind=kind))
            elif spec is not None:
                closed_s = closed
                if masks_s is not None and masks_s is not kernel_masks:
                    closed_s = np.asarray(masks_s[:, bit], dtype=bool)
                imp_t = _impulse_times().get(entry["name"], [])
                entry.update(_switch_switching_loss(
                    closed, times, _branch_v(states, nodes), states[:, col], spec,
                    closed_start=closed_s, v_start=_branch_v(states_s, nodes),
                    i_start=states_s[:, col], window=win, law=_edge_law(kind, desc.get("params", {})),
                    impulse_t=imp_t, name=entry["name"],
                    projected_limits=getattr(result, "engine_used", None) == "dsed"))
        else:
            spec = (switch_by_bid.get(bid) or switch_by_name.get(entry["name"])
                    if kind == "switch" else None)
            if _use_kernel_switching(kernel_loss_records.get(entry["name"]), spec):
                # the loss port's events need no mask
                entry.update(_kernel_switching_loss(
                    result.loss_events(entry["name"]), win, kind=kind))
                left = "its duty is"
            else:
                left = "its duty and switching energy are"
            warnings.warn(
                f"device_loss_summary: ideal {kind} {entry['name']!r} has no recorded "
                f"mask in this result: {left} left out.",
                RuntimeWarning, stacklevel=3)
        ignored = [k for k, by_bid, by_name in (
            ("conduction_specs", cond_by_bid, cond_by_name),
            ("diode_specs", diode_by_bid, diode_by_name))
            if by_bid.get(bid) or by_name.get(entry["name"])]
        if ignored:
            warnings.warn(
                f"device_loss_summary: {', '.join(ignored)} for ideal (R_on = 0) "
                f"{kind} {entry['name']!r} ignored: its conduction is the solved v·i "
                "and it has no reverse-recovery model.", RuntimeWarning, stacklevel=3)
        return entry

    summary: List[Dict[str, Any]] = []
    switch_seq_idx = 0  # increments once per Switch / Diode branch
                        # in branch-id order — matches the kernel
                        # convention in pulsim/pwl/assemble.hpp.

    for bid in range(builder.graph.num_branches):
        desc = comps_by_bid.get(bid, {})
        kind = desc.get("kind", "unknown")
        name = desc.get("name", "")

        if kind == "inductor":
            try:
                i_idx = builder.pool.branch_var_id_for_inductor(
                    bid, builder.graph)
            except Exception:
                continue
            i_arr = states_w[:, i_idx]
            i_arr_s = states_s_w[:, i_idx]
            i_arr_q = states_q_w[:, i_idx]
            entry: Dict[str, Any] = {
                "branch_id": int(bid),
                "kind": "inductor",
                "name": name,
                "i_avg": (_views.pl_integral(times_w, i_arr, i_arr_q) / T
                          if T > 0 and times.size > 1
                          else float(i_arr.mean())),
                "i_rms": _time_weighted_rms(i_arr, times_w, i_arr_q),
                **_peak_at(times_w, i_arr, i_arr_s),
            }
            # Optional Steinmetz / iGSE core loss.
            spec = core_by_bid.get(bid) or core_by_name.get(name)
            if spec is not None:
                L = float(desc.get("params", {}).get(
                    "L_henries", float("nan")))
                if np.isfinite(L) and L > 0:
                    entry.update(
                        _inductor_core_loss(i_arr, times_w, L, spec))
            summary.append(entry)
            continue

        if kind == "resistor":
            R = float(desc.get("params", {}).get("R_ohms", float("nan")))
            if not np.isfinite(R) or R <= 0:
                continue
            nodes = desc.get("nodes", (None, None))
            if nodes[0] is None or nodes[1] is None:
                continue
            v_R, v_R_s = _branch_v(states, nodes), _branch_v(states_q, nodes)
            g_R = np.full_like(v_R, 1.0 / R)
            i_R = _probes.law_current(builder, name, bid, states, times)
            br = _window_conductance(
                win, v_R, g_R, v_R_s, g_R, i=i_R,
                i_start=_probes.law_current(builder, name, bid, states_q, times),
                flip=flip, at_end=at_end,
                v_mean=None if states_m is None else _branch_v(states_m, nodes),
                v_sq=_branch_vsq(nodes))
            stats = _conduction_stats(v_R, g_R, times, v_R_s, g_R, branch=br)
            if states_q is not states_s:   # the peak: state values only
                stats.update(_peak_at(br[0], *win.cont(i_R, _probes.law_current(
                    builder, name, bid, states_s, times))))
            if name and name in magnetic_resistances:
                # add-permeance-magnetic-domain: F = R_m*dPhi/dt, so the
                # "current" statistics are the flux rate [V] and P_avg is
                # the in-loop core loss R_m*(dPhi/dt)^2.
                summary.append({
                    "branch_id": int(bid),
                    "kind": "magnetic_resistance",
                    "category": "core_loss",
                    "name": name,
                    "R_m": R,
                    **stats,
                })
                continue
            summary.append({
                "branch_id": int(bid),
                "kind": "resistor",
                "name": name,
                "R_ohms": R,
                **stats,
            })
            continue

        if kind == "shockley_diode":
            # Exponential junction: its current is the kernel's law of v_D
            # alone; the summary reports the law's parameters, the device's
            # own value fields (the ones the stamp reads).
            prm = {f: float(builder.get_value(f"{name}.{f}"))
                   for f in ("I_S", "n", "V_T", "BV")}
            nodes = desc.get("nodes", (None, None))
            if nodes[0] is None or nodes[1] is None:
                continue
            v_full = _branch_v(states, nodes)
            states_e = _edge_starts()[0]
            v_full_s = _branch_v(states_e, nodes)
            # Each step is a line in v_D AND in i_D (the per-step model
            # every integral here uses), so a window bound inside a step
            # interpolates the current too, not the law at a voltage.
            v_D, v_D_s = win.cont(v_full, v_full_s)
            # the kernel's law at each state (the reading res.i takes)
            from . import _pulsim as _kmod
            i_full = np.asarray(_kmod.static_device_readings(
                builder.graph, builder.pool, states, int(bid))[0], float)
            i_full_s = np.asarray(_kmod.static_device_readings(
                builder.graph, builder.pool, states_e, int(bid))[0], float)
            i_D, i_D_s = win.cont(i_full, i_full_s)
            i_q_s = i_D_s   # the current's line starts (stage values on restart steps)
            if times.size > 1 and T > 0:
                E = _views.pl_integral_product(times_w, v_D, i_D,
                                               v_D_s, i_D_s)
                dE, i_st = _newton_stage_steps(result, builder, int(bid), times, win.a, win.b,
                                               v_full, i_full, v_full_s, i_full_s)
                E += dE
                if i_st is not i_full_s:
                    i_q_s = win.cont(i_full, i_st)[1]
                i_avg = _views.pl_integral(times_w, i_D, i_q_s) / T
            else:
                i_avg, E = float(i_D.mean()), 0.0
            summary.append({
                "branch_id": int(bid),
                "kind": "shockley_diode",
                "name": name,
                **{k: float(prm[k]) for k in ("I_S", "n", "V_T", "BV")},
                "i_avg": float(i_avg),
                "i_rms": _time_weighted_rms(i_D, times_w, i_q_s),
                **_peak_at(times_w, i_D, i_D_s),
                "P_avg": (float(E) / T if times.size > 1 and T > 0
                          else float((v_D * i_D).mean())),
                "E_total": float(E),
            })
            continue

        xtr = getattr(result, "_xdev_trace", None)
        fq_mos = kind == "power_mosfet"   # the f/q device or (9.2) the composite
        if fq_mos or (kind in ("lauritzen_diode", "nonlinear_capacitor", "igbt_level1")
                      and xtr is not None and name in xtr.names()):
            # add-power-mosfet-datasheet-device 5.3 (fq_device only): v_DS · i_D across the
            # EXTERNAL drain / source pins (switching + conduction loss, R_d
            # included; the gate drive is not). i_D = res.i(name).
            # add-unified-device-interface 9.2: the stored-charge kinds (an IGBT
            # with a tail among them) the same way, i = the kernel table's
            # committed pin current. P_avg is the ABSORBED power (1/T)∫v·i, as
            # for every kind here: a device that stores energy adds ΔW/T.
            # shortcut: the device is continuous, so i_D's right limit is
            # its sample; a switch event elsewhere moves only v's right limit
            if fq_mos:
                pins = desc.get("pins", (None, None))
                nodes = (builder.node_id_of(pins[0]), builder.node_id_of(pins[1]))
            else:
                nodes = tuple(desc.get("nodes", (None, None)))[:2]
            try:
                i_full = np.asarray(result.i(name), float)
            except _refusal.UnsupportedError as exc:   # a composite's undeclared linear C_gd / C_ds
                warnings.warn(f"device_loss_summary: {name!r} ({kind}) is left "
                              f"out: {exc}", UserWarning, stacklevel=2)
                continue
            if i_full.shape[0] == states.shape[0] + 1:   # solved_part dropped row 0
                i_full = i_full[1:]
            if i_full.shape[0] != states.shape[0]:
                # shortcut: an inner-event row inserted by with_inner_events has no
                # device reading; skip rather than guess (upgrade: read it there)
                warnings.warn(f"device_loss_summary: {name!r} ({kind}) is left "
                              "out: the result carries inner-event rows the device "
                              "trace does not.", UserWarning, stacklevel=2)
                continue
            v_D, v_D_s = win.cont(_branch_v(states, nodes), _branch_v(states_s, nodes))
            i_D, i_D_s = win.cont(i_full, i_full)
            if times.size > 1 and T > 0:
                i_avg = _views.pl_integral(times_w, i_D, i_D_s) / T
                E = _views.pl_integral_product(times_w, v_D, i_D, v_D_s, i_D_s)
            else:
                i_avg, E = float(i_D.mean()), 0.0
            summary.append({
                "branch_id": int(bid), "kind": kind, "name": name,
                "i_avg": float(i_avg),
                "i_rms": _time_weighted_rms(i_D, times_w, i_D_s),
                **_peak_at(times_w, i_D, i_D_s),
                "P_avg": (float(E) / T if times.size > 1 and T > 0
                          else float((v_D * i_D).mean())),
                "E_total": float(E),
            })
            continue

        if kind in ("mosfet_level1", "igbt_level1", "nonlinear_diode",
                    "excess_loss", "pmsm_mna", "induction_machine_mna"):
            # add-unified-device-interface 9.3: the static Newton kinds'
            # current from the kernel's device law at each stored state
            # (and right limit), integrated as the Shockley diode's above.
            # An IGBT with a tail is skipped (its delta needs the stored
            # charge): no entry rather than a wrong one. A machine phase
            # (9.1): its solved current, P_avg its terminal power (phase -> neutral).
            from . import _pulsim as _kmod
            nodes = desc.get("nodes", (None, None))
            rd = _kmod.static_device_readings(builder.graph, builder.pool,
                                              states, int(bid))
            states_e = _edge_starts()[0]
            rd_s = _kmod.static_device_readings(builder.graph, builder.pool,
                                                states_e, int(bid))
            if rd is None or rd_s is None or nodes[0] is None or nodes[1] is None:
                warnings.warn(
                    f"device_loss_summary: {name!r} ({kind}) is left out: its "
                    "current needs a stored charge (an IGBT tail). Put a 1 mOhm "
                    "resistor in series and read its v*i.", UserWarning,
                    stacklevel=2)
                continue
            v_full, v_full_s = _branch_v(states, nodes), _branch_v(states_e, nodes)
            i_full, i_full_s = np.asarray(rd[0], float), np.asarray(rd_s[0], float)
            v_D, v_D_s = win.cont(v_full, v_full_s)
            i_D, i_D_s = win.cont(i_full, i_full_s)
            i_q_s = i_D_s
            if times.size > 1 and T > 0:
                E = _views.pl_integral_product(times_w, v_D, i_D, v_D_s, i_D_s)
                if kind in ("mosfet_level1", "igbt_level1"):   # as the Shockley diode's
                    dE, i_st = _newton_stage_steps(result, builder, int(bid), times, win.a,
                                                   win.b, v_full, i_full, v_full_s, i_full_s)
                    E += dE
                    if i_st is not i_full_s:
                        i_q_s = win.cont(i_full, i_st)[1]
                i_avg = _views.pl_integral(times_w, i_D, i_q_s) / T
            else:
                i_avg, E = float(i_D.mean()), 0.0
            extra = {}
            if kind == "excess_loss":
                # add-permeance-magnetic-domain 4.2: the "current" is the
                # MMF F [A] and the "voltage" the flux rate u [V] of the
                # unit winding's node, so P_avg is the in-loop excess loss
                prm = desc.get("params", {})
                extra = {"category": "core_loss", "c": float(prm.get("c", float("nan"))),
                         "eps": float(prm.get("eps", float("nan")))}
            summary.append({
                "branch_id": int(bid),
                "kind": kind,
                **extra,
                "name": name,
                "i_avg": float(i_avg),
                "i_rms": _time_weighted_rms(i_D, times_w, i_q_s),
                **_peak_at(times_w, i_D, i_D_s),
                "P_avg": (float(E) / T if times.size > 1 and T > 0
                          else float((v_D * i_D).mean())),
                "E_total": float(E),
            })
            continue

        if kind == "diode":
            # PWL SwitchedDiode. Its ON state is g_on in series with the
            # forward drop V_f — the drop is V_f + i/g_on whatever V_th
            # is; V_th only gates the OFF→ON commutation — so
            # `v_D > V_th` is NOT the conduction state (it called a
            # 48 A bridge diode idle). P_avg already contains V_f·i.
            # The state comes from the one shared reconstruction in
            # pulsim._diode_state, also used by result.i() and the
            # thermal summary.
            params = desc.get("params", {})
            g_on  = float(params.get("g_on", float("nan")))
            g_off = float(params.get("g_off", float("nan")))
            V_th  = float(params.get("V_th", 0.0))
            V_f   = float(params.get("V_f", 0.0))
            from .loss_tables import feedback_params_series as _fb_params
            g_on_fb, V_f_fb = _fb_params(result, name, times, g_on, V_f)
            has_fb_d = (isinstance(g_on_fb, np.ndarray)
                        or isinstance(V_f_fb, np.ndarray))
            if (not (np.isfinite(g_on) and np.isfinite(g_off))
                    and not (has_fb_d and np.isfinite(g_off))):
                ideal = (_ideal_entry(bid, desc, "diode")
                         if params.get("branch_form") else None)
                if ideal is None:
                    _warn_ideal_skipped(desc)
                else:
                    summary.append(ideal)
                switch_seq_idx += 1
                continue
            from_id, to_id = desc.get("nodes", (None, None))
            if from_id is None or to_id is None:
                switch_seq_idx += 1
                continue
            d_trace = _diode_state.diode_state_trace(
                builder, result, bid, switch_fn=switch_fn, stacklevel=3)
            # The whole run's branch, cut at the window (current and,
            # on a step that flips the stamp, power; _window_conductance).
            v_D = np.asarray(d_trace.v, dtype=float)
            g_on_d = d_trace.g_on
            V_f_d = d_trace.V_f
            g_D = np.where(d_trace.closed, g_on_d, g_off)
            v_q, c_q, i_q = _diode_integral_starts(
                builder, result, d_trace, int(bid), (from_id, to_id),
                switch_bits.get(int(bid), -1), states_q, masks_q, times, mean_starts)
            g_D_s = np.where(c_q, g_on_d, g_off)
            if has_fb_d:
                br = _window_vi_branch(
                    win, v_D, v_q, d_trace.current, i_q,
                    d_trace.closed, c_q, at_end=at_end)
            else:
                # i = g·(v − V_f) while ON; None keeps V_f = 0 bit-identical.
                o_D, o_D_s = ((d_trace.v_off, np.where(c_q, V_f_d, 0.0))
                              if V_f_d else (None, None))
                br = _window_conductance(win, v_D, g_D, v_q,
                                         g_D_s, o_D, o_D_s, i=d_trace.current,
                                         i_start=i_q, at_end=at_end,
                                         v_mean=None if states_m is None
                                         else _branch_v(states_m, (from_id, to_id)),
                                         v_sq=_branch_vsq((from_id, to_id)),
                                         vo_sq=None if not np.isscalar(V_f_d) or not V_f_d
                                         else (float(V_f_d), _branch_vsq((from_id, to_id),
                                                                         float(V_f_d))))
            i_D, i_D_s = br[1], br[2]
            stats = _conduction_stats(v_D, g_D, times, v_q,
                                      g_D_s, branch=br)
            if states_q is not states_s:   # the peak: state values only
                stats.update(_peak_at(br[0], *win.cont(d_trace.current,
                                                       d_trace.current_start)))
            cond_d = np.asarray(d_trace.conducting, dtype=bool)
            V_f_entry = (float(V_f_d[-1])
                         if isinstance(V_f_d, np.ndarray) and V_f_d.size
                         else V_f)
            g_on_warn = (float(g_on_d[-1])
                         if isinstance(g_on_d, np.ndarray) and g_on_d.size
                         else g_on)
            entry: Dict[str, Any] = {
                "branch_id": int(bid),
                "kind": "diode",
                "name": name,
                "V_th": V_th,
                "V_f": V_f_entry,
                "duty_conducting": _duty(cond_d),
                **stats,
            }
            d_flip = _other_bits_flipped(kernel_masks,
                                         switch_bits.get(int(bid), -1))
            # Chatter gaps are detected on the whole run; those that
            # start inside the window are counted.
            in_gap, n_chatter = _chatter_gaps(d_trace)
            ks_off = np.flatnonzero(cond_d[:-1] & ~cond_d[1:]) + 1
            if not win.whole:
                gap_k = np.flatnonzero(
                    in_gap & ~np.concatenate(([False], in_gap[:-1])))
                n_chatter = int(np.count_nonzero(
                    win.starts_inside(gap_k)))
                ks_off = ks_off[win.starts_inside(ks_off)]
            entry["n_possible_chatter_gaps"] = int(n_chatter)
            if n_chatter and times.size > 1:
                ov = win.overlap()[1:]
                _warn_chatter_gaps(
                    name, n_chatter, int(ks_off.size),
                    float(np.dot(ov, in_gap[1:])),
                    float(np.dot(ov, cond_d[1:])), V_th, g_on_warn,
                    getattr(result, "engine_used", None))
            # Optional datasheet offset+slope conduction model
            # (V_f0 + r_d·I) applied to the actual current trace. With
            # a simulated V_f > 0, P_avg already holds V_f·i: a V_f0
            # here is a separate estimate, not an addition to it.
            c_spec = (cond_by_bid.get(bid) or cond_by_name.get(name))
            if c_spec is not None:
                V_f0, r_on = _conduction_model_coeffs(c_spec)
                E_m = _conduction_model_energy(
                    times_w, i_D, i_D_s, c_spec)
                entry["P_cond_model_avg"] = (
                    E_m / T if T > 0 and times.size > 1
                    else float(_conduction_power_offset_slope(
                        i_D, c_spec).mean()))
                entry["E_cond_model"] = E_m
                entry["V_f0"] = V_f0
                entry["r_on"] = r_on
            # Switching / reverse-recovery loss: read kernel loss_events
            # when present (set_device_losses); otherwise use post-hoc
            # diode_specs on the whole run, filtered to the window.
            d_spec = (diode_by_bid.get(bid)
                      or diode_by_name.get(name))
            k_rec = kernel_loss_records.get(name)
            if _use_kernel_switching(k_rec, d_spec):
                entry.update(_kernel_switching_loss(
                    result.loss_events(name), win, kind="diode"))
            elif d_spec is not None:
                t_rr = _recovery_time(d_spec, name)
                offs = _diode_turn_offs(
                    d_trace, times, t_rr=t_rr, other_flip=d_flip,
                    i_peak=None if win.whole else entry["i_peak"],
                    controlled=getattr(result, "engine_used", None) == "trbdf2",
                    interpolable=_rule_held((getattr(result, "diagnostics", None) or {}).get("output_grid")))
                if not win.whole:
                    offs = [ev for ev in offs
                            if win.a <= ev["t_off"] < win.b]
                entry.update(
                    _diode_switching_loss(offs, times_w, v_D, d_spec,
                                          i_D=i_D))
                entry["t_rr"] = t_rr
                _warn_recovery_quality(name, entry, t_rr)
            summary.append(entry)
            switch_seq_idx += 1
            continue

        if kind == "switch":
            params = desc.get("params", {})
            g_on  = float(params.get("g_on", float("nan")))
            g_off = float(params.get("g_off", float("nan")))
            from .loss_tables import feedback_params_series as _fb_params
            g_on_eff, _ = _fb_params(result, name, times, g_on, 0.0)
            has_fb_sw = isinstance(g_on_eff, np.ndarray)
            if (not (np.isfinite(g_on) and np.isfinite(g_off))
                    and not (has_fb_sw and np.isfinite(g_off))):
                ideal = (_ideal_entry(bid, desc, "switch")
                         if params.get("branch_form") else None)
                if ideal is None:
                    _warn_ideal_skipped(desc)
                else:
                    summary.append(ideal)
                switch_seq_idx += 1
                continue
            sw_bit = switch_bits.get(int(bid), switch_seq_idx)
            if switch_fn is None and not (
                    kernel_masks is not None
                    and 0 <= sw_bit < kernel_masks.shape[1]):
                # No recorded mask and no switch_fn: no way to know the
                # per-step state, so no conduction. A loss port's events
                # need no mask: its switching energy is still measured,
                # and the conduction reads NaN by name, never 0 J.
                k_rec = kernel_loss_records.get(name)
                s_spec = switch_by_bid.get(bid) or switch_by_name.get(name)
                if _use_kernel_switching(k_rec, s_spec):
                    nan = float("nan")
                    entry = {"branch_id": int(bid), "kind": "switch",
                             "name": name, "i_avg": nan, "i_rms": nan,
                             "i_peak": nan, "t_i_peak": nan, "P_avg": nan, "E_total": nan,
                             "not_measured": ("conduction",)}
                    entry.update(_kernel_switching_loss(
                        result.loss_events(name), win, kind="switch"))
                    summary.append(entry)
                    warnings.warn(
                        f"device_loss_summary: switch {name!r}: its conduction "
                        "is not measured (NaN): the result carries no record "
                        "of the stamped switch mask and switch_fn= was not "
                        "given. Its switching energy is read from the loss "
                        "port's events.", RuntimeWarning, stacklevel=2)
                    switch_seq_idx += 1
                    continue
                warnings.warn(
                    f"device_loss_summary: switch {name!r} is left out: the "
                    "result carries no record of the stamped switch mask and "
                    "switch_fn= was not given (pass the callable used in "
                    "simulate()).", RuntimeWarning, stacklevel=2)
                switch_seq_idx += 1
                continue
            nodes = desc.get("nodes", (None, None))
            if nodes[0] is None or nodes[1] is None:
                switch_seq_idx += 1
                continue
            v_SW = _branch_v(states, nodes)
            # The kernel's record of the stamped mask; without one, a
            # SwitchMaskRecorder, else switch_fn re-evaluated under a
            # voltage-consistency guard (see _result_views).
            closed = _views.resolve_switch_closed_trace(
                switch_fn=switch_fn, result=result, times=times,
                switch_idx=sw_bit, v_branch=v_SW, name=name)
            closed_s = closed
            if (masks_s is not None and masks_s is not kernel_masks
                    and 0 <= sw_bit < masks_s.shape[1]):
                closed_s = np.asarray(masks_s[:, sw_bit], dtype=bool)
            v_SW_s = _branch_v(states_s, nodes)
            # Whole run (edges are read on it) ...
            i_SW = _probes.law_current(builder, name, bid, states, times,
                                       closed, result=result)
            i_SW_s = _probes.law_current(builder, name, bid, states_s, times,
                                         closed_s, result=result)
            # ... and the window (every average, integral and peak).
            g_SW = np.where(closed, g_on_eff, g_off)
            g_SW_s = np.where(closed_s, g_on_eff, g_off)
            v_q, g_q, i_q, c_q_eff = v_SW_s, g_SW_s, i_SW_s, closed_s
            if states_q is not states_s and masks_q is not None and 0 <= sw_bit < masks_q.shape[1]:
                c_q = np.asarray(masks_q[:, sw_bit], dtype=bool)
                v_q, g_q = _branch_v(states_q, nodes), np.where(c_q, g_on_eff, g_off)
                i_q = _probes.law_current(builder, name, bid, states_q, times,
                                          c_q, result=result)
                c_q_eff = c_q
            if has_fb_sw:
                br = _window_vi_branch(win, v_SW, v_q, i_SW, i_q,
                                       closed, c_q_eff, at_end=at_end)
            else:
                br = _window_conductance(win, v_SW, g_SW, v_q, g_q,
                                         i=i_SW, i_start=i_q, at_end=at_end,
                                         v_mean=None if states_m is None
                                         else _branch_v(states_m, nodes),
                                         v_sq=_branch_vsq(nodes))
            i_w, i_s_w = br[1], br[2]
            stats = _conduction_stats(v_SW, g_SW, times, v_q, g_q,
                                      branch=br)
            if i_q is not i_SW_s:   # the peak: state values only
                stats.update(_peak_at(br[0], *win.cont(i_SW, i_SW_s)))
            entry: Dict[str, Any] = {
                "branch_id": int(bid),
                "kind": "switch",
                "name": name,
                "duty_closed": _duty(closed),
                **stats,
            }
            # Optional offset+slope conduction model (V_ce0 + r_ce·I for
            # an IGBT, or r_on·I for a MOSFET) on the actual current.
            c_spec = (cond_by_bid.get(bid) or cond_by_name.get(name))
            if c_spec is not None:
                V_f0, r_on = _conduction_model_coeffs(c_spec)
                E_m = _conduction_model_energy(times_w, i_w, i_s_w,
                                               c_spec)
                entry["P_cond_model_avg"] = (
                    E_m / T if T > 0 and times.size > 1
                    else float(_conduction_power_offset_slope(
                        i_w, c_spec).mean()))
                entry["E_cond_model"] = E_m
                entry["V_f0"] = V_f0
                entry["r_on"] = r_on
            s_spec = (switch_by_bid.get(bid)
                      or switch_by_name.get(name))
            k_rec = kernel_loss_records.get(name)
            if _use_kernel_switching(k_rec, s_spec):
                entry.update(_kernel_switching_loss(
                    result.loss_events(name), win, kind="switch"))
            elif s_spec is not None:
                entry.update(
                    _switch_switching_loss(closed, times, v_SW,
                                            i_SW, s_spec,
                                            closed_start=closed_s,
                                            v_start=v_SW_s,
                                            i_start=i_SW_s,
                                            window=win,
                                            law=_edge_law(kind, params),
                                            name=name))
            summary.append(entry)
            switch_seq_idx += 1
            continue

        # Other kinds (sources, capacitors, ...) — skip silently.

    # A capacitor loop dumped through a switch or diode inside one step: its
    # charge is the record's (ReinitRecord.charges), on no stored row; the
    # mean current takes it (i_rms cannot: an impulse has no finite RMS)
    if times.size > 1:
        from ._recorders import impulse_charge
        for entry in summary:
            if "i_avg" in entry:
                q = impulse_charge(result, entry.get("name", ""), float(win.a), float(win.b))
                if q:
                    entry["i_avg"] = float(entry["i_avg"]) + q / T

    # Impulsive re-initialisation energy (task 6.4): its own category,
    # booked to the switch that entered the dependent mode. Not part of
    # E_total (the ideal element's v·i is 0 on both sides of the pulse).
    impulses = impulse_losses(builder, result, t_from=t_from, t_to=t_to)
    # A branch-form element always carries the category (0 J when nothing
    # was booked to it): its conduction is ~0 by construction, so leaving
    # the key out would read as "not computed".
    has_records = any(getattr(r, "kind", "") != "start_projection" or r.devices
                      for r in getattr(result, "reinit_records", None) or ())
    if has_records or any(e.get("form") == "branch" for e in summary):
        for entry in summary:
            # a resistor in series on a pwl capacitor loop gets its share (ReinitRecord.energies)
            if (entry.get("kind") in ("switch", "diode") and (
                    has_records or entry.get("form") == "branch")) or (
                    entry.get("kind") == "resistor" and entry.get("name") in impulses):
                imp = impulses.pop(entry.get("name", ""), None) or {}
                E_imp = float(imp.get("E_impulse_total", 0.0))
                entry["E_impulse_total"] = E_imp
                entry["n_impulses"] = int(imp.get("n_impulses", 0))
                entry["P_impulse_avg"] = E_imp / T if T > 0 else 0.0
                corr = float(imp.get("E_cond_correction", 0.0))
                if corr and "E_total" in entry:   # dsed: the collapse below the sampled state
                    entry["E_total"] = float(entry["E_total"]) + corr
                    entry["P_avg"] = float(entry["E_total"]) / T if T > 0 else 0.0
        # A loss port (set_device_losses) books the impulsive energy of the
        # records caused by its device into its junction in the kernel
        # (E_impulse of device_energy; add-in-kernel-event-losses item 3).
        names = getattr(builder, "_device_loss_names", None)
        ported = set(names()) if callable(names) else set()
        for entry in summary:
            if entry.get("name") in ported and entry.get("E_impulse_total"):
                entry["impulse_in_junction"] = True
        # a source charging a capacitor at the start (dsed / trbdf2 list the
        # source): no device carries that energy, so there is no entry to miss
        sources = {c.get("name") for c in builder.components()
                   if str(c.get("kind", "")).endswith("voltage_source")}
        for name, imp in impulses.items():
            if name in sources:
                continue
            warnings.warn(
                f"device_loss_summary: {imp['E_impulse_total']:.6g} J of impulsive "
                f"re-initialisation booked to {name!r}, which has no entry here.",
                RuntimeWarning, stacklevel=2)

    _event_limit_peaks(summary, builder,
                       _views.diode_event_limits(result, times), win,
                       switch_bits, result)

    # The window every statistic above was taken over: from the first
    # SOLVED sample (t[1] on a run seeded with initial_state / i0= /
    # c0=), so a shortened window shows in the data, not only here.
    if times.size:
        for entry in summary:
            entry["t_window_start"] = float(win.a)
            entry["t_window_end"] = float(win.b)
    _add_loss_units(summary, builder)
    return summary
