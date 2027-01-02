"""Datasheet switching-energy tables E(v, i, Tj) — audit C.1.

Pulsim already annotated switching loss PSIM-style: one energy
curve ``E(I)`` measured at a reference bus voltage, scaled
linearly by the actual blocking voltage. That model has no
temperature axis at all, and switching energy is strongly
temperature-dependent.

Measured against a 600 V / 100 A Si IGBT's own datasheet, reading
the 25 °C / 300 V curve and asking for a 600 V bus at a 125 °C
junction:

    I (A)    what it gives    datasheet    error
      25        2.60 mJ        4.40 mJ    -40.9 %
     100       11.00 mJ       18.00 mJ    -38.9 %
     200       24.00 mJ       38.60 mJ    -37.8 %

Roughly **40 % of the switching loss missing**, and it separates
cleanly:

    voltage       linear 300 -> 600 V scaling      -5.2 %
    temperature   25 °C table read at 125 °C      -35.6 %

So the linear voltage scaling was a decent approximation all
along; what was missing was the junction temperature. This module
adds it as a real axis rather than a correction factor, which is
what PLECS does and what a datasheet's own tables are shaped
like.

A table is read with trilinear interpolation and **linear
extrapolation** past its edges — the same choice the existing 1-D
curve makes, and for the same reason: clamping would silently
report a converter running past its datasheet as if it were at
the last tabulated point.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def _ascending(name: str, axis) -> np.ndarray:
    a = np.asarray(axis, dtype=float).ravel()
    if a.size == 0:
        raise ValueError(f"LossTable: {name} axis is empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"LossTable: {name} axis has non-finite entries "
                         f"{a.tolist()}")
    if a.size > 1 and not np.all(np.diff(a) > 0):
        raise ValueError(
            f"LossTable: {name} axis must be strictly ascending, got "
            f"{a.tolist()}. Interpolation and the extrapolation "
            "slopes both read it in order, so an unsorted axis "
            "silently returns energies from the wrong cells.")
    return a


def _interp_axis(q: np.ndarray, axis: np.ndarray):
    """Index + weight for linear interpolation, extrapolating
    linearly past both ends.

    Returns ``(lo, hi, w)`` with the value being
    ``(1 - w) * f[lo] + w * f[hi]``; ``w`` is allowed outside
    [0, 1], which is exactly what makes it extrapolate.
    """
    n = axis.size
    if n == 1:
        z = np.zeros_like(q, dtype=int)
        return z, z, np.zeros_like(q, dtype=float)
    lo = np.clip(np.searchsorted(axis, q, side="right") - 1, 0, n - 2)
    hi = lo + 1
    w = (q - axis[lo]) / (axis[hi] - axis[lo])
    return lo, hi, w


@dataclass(frozen=True)
class LossTable:
    """Switching energy on a rectilinear ``(v, i, Tj)`` grid.

    Parameters
    ----------
    v_axis, i_axis, tj_axis
        Strictly ascending grids: blocking voltage [V], switched
        current [A], junction temperature [°C]. Any of them may be
        a single point, which collapses that dimension (useful
        when a datasheet only characterises one voltage).
    energy
        Array of shape ``(len(v_axis), len(i_axis), len(tj_axis))``
        in joules.
    """

    v_axis: np.ndarray
    i_axis: np.ndarray
    tj_axis: np.ndarray
    energy: np.ndarray

    def __post_init__(self) -> None:
        v = _ascending("v", self.v_axis)
        i = _ascending("i", self.i_axis)
        tj = _ascending("tj", self.tj_axis)
        e = np.asarray(self.energy, dtype=float)
        want = (v.size, i.size, tj.size)
        if e.shape != want:
            raise ValueError(
                f"LossTable: energy has shape {e.shape}, but the axes "
                f"say it should be {want} (v x i x Tj). Datasheet "
                "tables are usually transcribed current-major, so "
                "check the axis order before the numbers.")
        if np.any(e < 0):
            raise ValueError(
                "LossTable: switching energy must be >= 0; got a "
                f"minimum of {float(e.min()):g}")
        if not np.all(np.isfinite(e)):
            raise ValueError("LossTable: energy has non-finite entries")
        object.__setattr__(self, "v_axis", v)
        object.__setattr__(self, "i_axis", i)
        object.__setattr__(self, "tj_axis", tj)
        object.__setattr__(self, "energy", e)

    # -- reading ----------------------------------------------------
    def __call__(self, v, i, tj) -> np.ndarray:
        """Energy [J] at each ``(v, i, tj)``, trilinearly.

        Broadcasting follows numpy's rules, so scalars mix freely
        with arrays. The result is clamped to ``>= 0``: linear
        extrapolation below the first tabulated current can run
        negative, and a negative switching energy is never a
        physical answer.
        """
        vq, iq, tq = np.broadcast_arrays(
            np.asarray(v, dtype=float),
            np.asarray(i, dtype=float),
            np.asarray(tj, dtype=float))
        shape = vq.shape
        vq, iq, tq = vq.ravel(), iq.ravel(), tq.ravel()
        for name, q in (("v", vq), ("i", iq), ("tj", tq)):
            if not np.all(np.isfinite(q)):
                # NaN propagated, +-inf gave NaN, inf or a clamped 0: a
                # silent number where the kernel table refuses
                raise ValueError(f"LossTable: non-finite {name} query")

        v0, v1, wv = _interp_axis(vq, self.v_axis)
        i0, i1, wi = _interp_axis(iq, self.i_axis)
        t0, t1, wt = _interp_axis(tq, self.tj_axis)

        e = self.energy
        out = np.zeros_like(vq)
        for av, ww_v in ((v0, 1.0 - wv), (v1, wv)):
            for ai, ww_i in ((i0, 1.0 - wi), (i1, wi)):
                for at, ww_t in ((t0, 1.0 - wt), (t1, wt)):
                    out += e[av, ai, at] * ww_v * ww_i * ww_t
        return np.maximum(out, 0.0).reshape(shape)

    def total(self, v, i, tj) -> float:
        """``float(np.sum(self(v, i, tj)))`` for 1-D ``v, i, tj`` of one
        length: each point read by the kernel table (the same rule, bit
        for bit), summed as numpy sums. A non-finite query takes this
        class's own path, which refuses it as the kernel does."""
        v, i, tj = (np.asarray(a, dtype=float) for a in (v, i, tj))
        if not (np.isfinite(v).all() and np.isfinite(i).all()
                and np.isfinite(tj).all()):
            return float(np.sum(self(v, i, tj)))
        f = self._kernel()
        return float(np.sum([f(a, b, c) for a, b, c in zip(
            v.tolist(), i.tolist(), tj.tolist())]))

    def _kernel(self):
        """The kernel copy of this table, built once per table."""
        k = _KERNEL.get(id(self))
        if k is None or k[0]() is not self:
            key = id(self)
            k = (weakref.ref(self, lambda _r, key=key: _KERNEL.pop(key, None)),
                 self.to_kernel())
            _KERNEL[id(self)] = k
        return k[1]

    def to_kernel(self):
        """The same table as a kernel `pulsim._pulsim.LossTable3D`
        (`core/include/pulsim/thermal/loss_table.hpp`), which reads it
        with this class's rule: multilinear, extrapolated, clamped at 0."""
        from ._pulsim import LossTable3D
        return LossTable3D(self.v_axis.tolist(), self.i_axis.tolist(),
                           self.tj_axis.tolist(),
                           self.energy.ravel(order="C").tolist())

    # -- construction ----------------------------------------------
    @classmethod
    def from_curves(cls, curves: Mapping[Any, Sequence],
                     *, i_axis=None) -> "LossTable":
        """Build from the shape a datasheet actually publishes:
        ``E(I)`` curves, one per ``(V, Tj)`` pair.

        ``curves`` maps ``(V, Tj)`` to a sequence of ``(I, E)``
        points. The current axis is the union of every curve's
        currents unless ``i_axis`` is given, and each curve is
        interpolated onto it — so the curves need not share
        sample points, which they rarely do.

        Every ``(V, Tj)`` combination in the cross product must be
        present. A missing corner is refused rather than filled,
        because filling it would invent a datasheet number.
        """
        if not curves:
            raise ValueError("LossTable.from_curves: no curves given")
        vs = sorted({float(k[0]) for k in curves})
        ts = sorted({float(k[1]) for k in curves})
        missing = [(v, t) for v in vs for t in ts
                   if not any(abs(float(k[0]) - v) < 1e-12
                              and abs(float(k[1]) - t) < 1e-12
                              for k in curves)]
        if missing:
            raise ValueError(
                "LossTable.from_curves: the grid is incomplete — no "
                f"curve for (V, Tj) = {missing}. Every combination of "
                f"V in {vs} and Tj in {ts} needs one. Filling a "
                "missing corner would invent a datasheet number; give "
                "the curve, or drop that V or Tj from the set.")
        if i_axis is None:
            allc: list[float] = []
            for pts in curves.values():
                allc.extend(float(p[0]) for p in pts)
            i_ax = np.unique(np.asarray(allc, dtype=float))
        else:
            i_ax = _ascending("i", i_axis)

        e = np.zeros((len(vs), len(i_ax), len(ts)), dtype=float)
        for key, pts in curves.items():
            v, t = float(key[0]), float(key[1])
            arr = np.asarray(sorted((float(a), float(b))
                                     for a, b in pts), dtype=float)
            if arr.size == 0:
                raise ValueError(
                    f"LossTable.from_curves: curve for (V={v}, "
                    f"Tj={t}) is empty")
            iv = vs.index(v)
            it = ts.index(t)
            if arr.shape[0] == 1:
                e[iv, :, it] = arr[0, 1]
            else:
                e[iv, :, it] = np.interp(i_ax, arr[:, 0], arr[:, 1])
                # Match __call__'s linear extrapolation rather than
                # np.interp's clamping, so the table is consistent
                # with how it will be read.
                below = i_ax < arr[0, 0]
                if below.any():
                    s = (arr[1, 1] - arr[0, 1]) / (arr[1, 0] - arr[0, 0])
                    e[iv, below, it] = arr[0, 1] + s * (i_ax[below]
                                                         - arr[0, 0])
                above = i_ax > arr[-1, 0]
                if above.any():
                    s = ((arr[-1, 1] - arr[-2, 1])
                         / (arr[-1, 0] - arr[-2, 0]))
                    e[iv, above, it] = arr[-1, 1] + s * (i_ax[above]
                                                          - arr[-1, 0])
        return cls(np.asarray(vs, dtype=float), i_ax,
                    np.asarray(ts, dtype=float),
                    np.maximum(e, 0.0))

    def __repr__(self) -> str:  # pragma: no cover — debug aid
        return (f"LossTable(v={self.v_axis.tolist()}, "
                f"i={len(self.i_axis)} pts, "
                f"Tj={self.tj_axis.tolist()})")


# id(table) -> (weakref, kernel LossTable3D): the kernel copy of a table,
# built once (LossTable.total); not a field, so records still pickle
_KERNEL: dict = {}


def as_loss_table(obj) -> LossTable:
    """Accept a `LossTable`, or a mapping in `from_curves` form."""
    if isinstance(obj, LossTable):
        return obj
    if isinstance(obj, Mapping):
        return LossTable.from_curves(obj)
    raise TypeError(
        "expected a LossTable or a {(V, Tj): [(I, E), ...]} mapping, "
        f"got {type(obj).__name__}")


def resolve_tj(tj, times: np.ndarray) -> np.ndarray:
    """Junction temperature as an array over `times`.

    Accepts a scalar (a fixed junction temperature), an array of
    the same length as `times` (from a thermal simulation), or a
    callable ``t -> Tj``. Anything else is refused by name — a
    silently broadcast wrong shape would put the whole run at one
    temperature and read plausibly.
    """
    if callable(tj):
        fn = tj
        return np.asarray([float(fn(float(t))) for t in times],
                          dtype=float)
    arr = np.asarray(tj, dtype=float)
    if arr.ndim == 0:
        return np.full(times.shape, float(arr))
    if arr.shape != times.shape:
        raise ValueError(
            f"Tj has shape {arr.shape} but the result has "
            f"{times.shape} time points. Give a scalar for a fixed "
            "junction temperature, an array on the result's own time "
            "grid, or a callable t -> Tj.")
    return arr


# ---- add-in-kernel-event-losses: the loss port and its records ---------

def _kernel_table(obj, name, device):
    """A kernel ``LossTable3D`` from a :class:`LossTable` (or one already)."""
    if obj is None:
        return None
    from ._pulsim import LossTable3D
    if isinstance(obj, LossTable3D):
        return obj
    if isinstance(obj, LossTable):
        return obj._kernel()
    raise TypeError(f"set_device_losses({device!r}): {name} must be a "
                    f"pulsim.LossTable or LossTable3D, not "
                    f"{type(obj).__name__}")


def set_device_losses(self, device, *, junction=None, Tj=None,
                      heat_node=None, E_on=None, E_off=None, V_on=None,
                      conduction="electrical", electrical_feedback=False,
                      dT_refresh=5.0):
    """Give a PWL switch or diode a loss port read INSIDE the run
    (add-in-kernel-event-losses; ``engine='pwl'``, other engines refuse
    by name).

    At each commutation the kernel reads the blocking voltage and the
    commutated current by the reading rule (turn-on: ``v`` before,
    ``i`` after; turn-off: the reverse), evaluates ``E_on`` / ``E_off``
    (:class:`LossTable`, ``E(v, i, Tj)``; a diode's ``E_off`` is its
    recovery) at the junction temperature, and deposits the energy as a
    rectangular heat pulse over the next step. Conduction heat is the
    device's own ``v·i`` (``conduction="electrical"``) or
    ``V_on(|i|, Tj)·|i|`` from the on-state table ``V_on``
    (:class:`pulsim.ConductionTable`, ``conduction="table"``).

    ``electrical_feedback`` (bool, default ``False``) lets the junction
    temperature change the device's electrical on-state, not only its
    heat. ``T_ref`` is the junction temperature at the first accepted
    step; until then, and until ``|Tj - T_ref| > dT_refresh`` (kelvin,
    default ``5.0``), the device keeps the ``g_on`` / ``V_f`` it was built
    with. After each accepted step past that threshold the kernel re-fits
    the on-state from ``V_on`` at the present ``Tj`` (a diode: a
    least-squares line ``V_f + |i|/g_on`` over the table's positive
    currents; a switch: ``g_on`` only, a line through the origin), sets
    ``T_ref = Tj`` and refactors, so the next steps use the new values.
    The builder is not modified; ``res.device_energy(device)
    ["electrical_refreshes"]`` counts the refits and ``resume_from``
    continues them. Only ``engine='pwl'`` honours it (``engine='auto'``
    picks it when ``dt`` is given); ``'trbdf2'``, ``'dsed'`` /
    ``'exact'`` and ``'auto'`` without ``dt`` raise ``UnsupportedError``
    (feature ``electrical_feedback``). Refused here (``OptionsError``):
    ``electrical_feedback=True`` without ``junction=`` (or with ``Tj=``)
    or without ``V_on``, and a ``dT_refresh`` that is not finite and
    ``> 0`` or is a bool. Example: ``docs/losses-and-thermal.md``.

    Exactly one of ``junction`` (a thermal node of the circuit,
    temperature in °C as its voltage: closed loop) or ``Tj`` (fixed °C:
    open loop; heat into ``heat_node`` when given, else recorded only).
    The node that takes the heat needs a capacitor on it. Read the
    results with ``res.loss_events(device)`` and
    ``res.device_energy(device)``.
    """
    j = "" if junction is None else str(junction)
    tj = math.nan if Tj is None else float(Tj)
    if Tj is not None and not math.isfinite(tj):
        raise ValueError(f"set_device_losses({device!r}): Tj must be a "
                         f"finite temperature in °C, got {Tj!r}")
    from .errors import options_error
    if isinstance(dT_refresh, bool):
        raise options_error("dT_refresh", f"set_device_losses({device!r}): dT_refresh "
                            f"must be a positive float, not bool")
    dt_ref = float(dT_refresh)
    if not (math.isfinite(dt_ref) and dt_ref > 0.0):
        raise options_error("dT_refresh", f"set_device_losses({device!r}): dT_refresh must be "
                            f"finite and > 0, got {dT_refresh!r}")
    fb = bool(electrical_feedback)
    if fb:
        if junction is None or Tj is not None:
            raise options_error(
                "electrical_feedback",
                f"set_device_losses({device!r}): electrical_feedback=True "
                "requires junction= (closed-loop thermal node), not fixed Tj=")
        if V_on is None:
            raise options_error(
                "electrical_feedback",
                f"set_device_losses({device!r}): electrical_feedback=True "
                "requires a V_on (ConductionTable) table")
    e_on = _kernel_table(E_on, "E_on", device)
    e_off = _kernel_table(E_off, "E_off", device)
    if junction is not None and Tj is None:
        tables = [t for t in (e_on, e_off) if t is not None]
        if tables and all(len(t.tj_axis) == 1 for t in tables) and (
                V_on is None or len(V_on.tj_axis) == 1):
            import warnings
            warnings.warn(
                f"set_device_losses({device!r}): every table has one "
                "temperature knot, so the loss does not depend on T_j and "
                "junction= does not close a loop", RuntimeWarning,
                stacklevel=2)
    if fb or dt_ref != 5.0:
        self._set_device_losses(str(device), j, tj,
                                "" if heat_node is None else str(heat_node),
                                e_on, e_off, V_on, str(conduction), fb, dt_ref)
    else:
        self._set_device_losses(str(device), j, tj,
                                "" if heat_node is None else str(heat_node),
                                e_on, e_off, V_on, str(conduction))
    return self


def _record(self, device):
    for r in self._device_losses:
        if r.device == device:
            return r
    names = [r.device for r in self._device_losses]
    raise KeyError(f"no loss port named {device!r} in this result "
                   f"(devices with one: {names})")


LOSS_EVENT_DTYPE = np.dtype([("t", "f8"), ("kind", "U3"), ("v", "f8"),
                             ("i", "f8"), ("Tj", "f8"), ("E", "f8")])


def loss_events(self, device):
    """The commutations of ``device`` as a structured array with fields
    ``t, kind ('on'|'off'), v, i, Tj, E`` (``set_device_losses``)."""
    ev = _record(self, device).events
    out = np.empty(len(ev), dtype=LOSS_EVENT_DTYPE)
    for k, e in enumerate(ev):
        out[k] = (e.t, "on" if e.turn_on else "off", e.v, e.i, e.tj, e.e)
    return out


def device_energy(self, device):
    """``{"E_on", "E_off", "E_cond_electrical", "E_cond_table",
    "E_impulse", "n_on", "n_off", "electrical_refreshes"}`` of ``device``
    (energies in J). ``E_cond_electrical`` is the device's ``∫v·i``
    (always), ``E_cond_table`` the on-state table's (0 without one); the
    spec's ``conduction`` says which one was deposited as heat.
    ``E_impulse`` is the impulsive re-initialisation energy booked to the
    device (``result.reinit_records`` whose ``cause`` it is), deposited as
    heat. ``electrical_refreshes`` counts online ``V_on -> (V_f, g_on)``
    refactors (0 when ``electrical_feedback=False``)."""
    r = _record(self, device)
    return {"E_on": r.E_on, "E_off": r.E_off,
            "E_cond_electrical": r.E_cond_electrical,
            "E_cond_table": r.E_cond_table,
            "E_impulse": r.E_impulse,
            "n_on": int(r.n_on), "n_off": int(r.n_off),
            "electrical_refreshes": int(getattr(r, "electrical_refreshes", 0))}


def feedback_params_series(result, device: str, times: np.ndarray,
                           g_on_init: float, v_f_init: float = 0.0):
    """Per-sample ``(g_on, V_f)`` of ``device`` when online electrical
    feedback refactored its parameters during the run, or the unchanged
    scalar ``(g_on_init, v_f_init)`` otherwise."""
    recs = getattr(result, "_device_losses", None)
    if not recs:
        return g_on_init, v_f_init
    for r in recs:
        if r.device != device:
            continue
        upds = getattr(r, "_feedback_updates", None)
        if not upds:
            return g_on_init, v_f_init
        t_upd = np.asarray([float(u[0]) for u in upds], dtype=float)
        g_tab = np.asarray([float(g_on_init), *(float(u[1]) for u in upds)],
                           dtype=float)
        v_tab = np.asarray([float(v_f_init), *(float(u[2]) for u in upds)],
                           dtype=float)
        # Each refresh commits AFTER step t_upd[j] and applies to t > t_upd[j].
        idx = np.searchsorted(t_upd, times, side="left")
        return g_tab[idx], v_tab[idx]
    return g_on_init, v_f_init


def install(builder_cls, result_cls):
    builder_cls.set_device_losses = set_device_losses
    result_cls.loss_events = loss_events
    result_cls.device_energy = device_energy
