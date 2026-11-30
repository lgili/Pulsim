"""``Signal``: a per-sample trace that knows its time grid (add-probes-and-
recorders 9.1, design D4).

A variable-step or exact-engine result clusters its samples at events, so
an unweighted ``.mean()`` over them is not the time average (it once read
3.04 V for a 6.33 V output and was taken for an engine defect). ``res.v()``
on such a result returns a ``Signal``: ``.avg()`` / ``.rms()`` are the
time-weighted measures, ``.mean()`` / ``.std()`` warn with ``GridWarning``.

Rules (a ``t`` that no longer matches the samples is never carried):

* constructed only by the result (``res.v``) when its stored times are not
  a uniform grid; a uniform-grid result returns a plain ``ndarray``;
* indexing (``sig[a:b]``, ``sig[t > t0]``) indexes ``t`` the same way and
  stays a ``Signal`` while those times still increase (a window, a mask);
  a reordering index or a repeated one gives a plain ``ndarray``, a single
  index a scalar;
* an elementwise ufunc call keeps ``Signal`` (and ``t``) only when every
  ``Signal`` operand carries the same ``t`` (the same object or equal
  values) and the output has ``t``'s shape; everything else is a plain
  ``ndarray``: reductions (``sum``, ``max``, ``.all()``), ``np.*``
  functions (``np.diff``, ``np.concatenate``, ``np.interp``...),
  ``Signal``\\ s on different grids, broadcasting to another shape,
  shape-changing methods (``reshape``, ``ravel``);
* any other numpy-made view (``.view()``, ``.T``, ``take``, ``flat``,
  ``argsort``, ``partition``) is a ``Signal`` with no ``t`` (``.t`` raises,
  ``.mean()`` does not warn); in-place ``sort()`` / ``partition()`` are refused; ``copy()`` /
  ``astype()`` keep ``t``;
* ``np.asarray(sig)`` is the plain array sharing its memory; pickling keeps
  ``t``; ``np.mean(sig)`` / ``np.std(sig)`` warn like the methods.
"""
from __future__ import annotations

import warnings

import numpy as np

__all__ = ["GridWarning", "Signal"]


class GridWarning(UserWarning):
    """An unweighted sample statistic over a non-uniform time grid."""


class SignalError(ValueError):
    """A ``Signal`` built from mismatched times, or a bad window."""


def _plain(x):
    return x.view(np.ndarray) if isinstance(x, Signal) else x


class Signal(np.ndarray):
    """A trace on a non-uniform grid: ``ndarray`` with ``t``, ``avg()``,
    ``rms()``. See the module notes for when it stays a ``Signal``."""

    def __new__(cls, values, t):
        obj = np.asarray(values).view(cls)
        t = np.asarray(t, dtype=float)
        if t.shape != obj.shape or t.ndim != 1:
            raise SignalError(f"Signal: t has shape {t.shape}, the values {obj.shape}")
        obj._t = t
        return obj

    def __array_finalize__(self, obj):
        # a Signal made by numpy machinery (a view, sort, take, flat...)
        # carries no t: only the constructor, indexing, ufuncs, copy and
        # astype set one, where it provably matches
        self._t = None

    def copy(self, *a, **k):
        out = _plain(self).copy(*a, **k)
        return out if self._t is None else Signal(out, self._t)

    def astype(self, *a, **k):
        out = _plain(self).astype(*a, **k)
        return out if self._t is None or out.shape != self._t.shape else Signal(out, self._t)

    def sort(self, *a, **k):
        # in place: the values no longer sit at their times
        raise SignalError("Signal.sort() / partition() would move samples off "
                          "their times; use np.asarray(sig)")

    partition = sort

    @property
    def t(self) -> np.ndarray:
        """The sample times (the result's ``times``)."""
        if self._t is None:
            raise AttributeError("this Signal carries no time grid")
        return self._t

    def __getitem__(self, key):
        out = _plain(self)[key]
        if self._t is None or not isinstance(out, np.ndarray) or out.ndim != 1:
            return out
        # the times indexed the same way: they match the samples by
        # construction; kept only when they still increase (a window, a mask)
        t = self._t[key]
        if t.shape != out.shape or (t.size > 1 and not np.all(np.diff(t) > 0)):
            return out
        return Signal(out, t)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        outs = kwargs.get("out")
        if outs is not None:
            kwargs["out"] = tuple(_plain(o) for o in outs)
        out = getattr(ufunc, method)(*(_plain(x) for x in inputs), **kwargs)
        if outs is not None and method == "__call__":
            # in place (sig += 1): the operands keep their type and grid
            return outs[0] if len(outs) == 1 else outs
        if method != "__call__":
            return out
        ts = [x._t for x in inputs if isinstance(x, Signal)]
        t = ts[0] if ts else None
        if t is None or any(u is None or (u is not t and not np.array_equal(u, t))
                            for u in ts):
            return out

        def wrap(o):
            return Signal(o, t) if isinstance(o, np.ndarray) and o.shape == t.shape else o
        return tuple(wrap(o) for o in out) if isinstance(out, tuple) else wrap(out)

    def __array_function__(self, func, types, args, kwargs):
        if func in (np.mean, np.std, np.nanmean, np.nanstd, np.average):
            if func is not np.average or kwargs.get("weights") is None and len(args) < 3:
                self._warn(func.__name__)

        def conv(a):
            if isinstance(a, Signal):
                return _plain(a)
            if isinstance(a, (list, tuple)):
                return type(a)(conv(x) for x in a)
            return a
        return func(*conv(args), **{k: conv(v) for k, v in kwargs.items()})

    def __reduce_ex__(self, protocol):
        return (Signal, (np.array(_plain(self)), self._t)) if self._t is not None \
            else (np.array, (np.array(_plain(self)),))

    # a shape-changing method gives a plain array (its t would not match)
    def reshape(self, *a, **k):
        return _plain(self).reshape(*a, **k)

    def ravel(self, *a, **k):
        return _plain(self).ravel(*a, **k)

    def flatten(self, *a, **k):
        return _plain(self).flatten(*a, **k)

    def squeeze(self, *a, **k):
        return _plain(self).squeeze(*a, **k)

    def _warn(self, what: str) -> None:
        if self._t is None:
            return
        warnings.warn(
            f"{what}() of a Signal weights every sample equally, but its "
            "samples are not uniform in time (they cluster at events): use "
            ".avg() / .rms() (time-weighted), or np.asarray(sig) to mean the "
            "samples on purpose", GridWarning, stacklevel=3)

    def mean(self, *args, **kwargs):
        self._warn("mean")
        return _plain(self).mean(*args, **kwargs)

    def std(self, *args, **kwargs):
        self._warn("std")
        return _plain(self).std(*args, **kwargs)

    def avg(self, t0=None, t1=None) -> float:
        """Time average over ``[t0, t1]`` (default the whole record): the
        integral of the line between samples divided by the span."""
        t, y = self._window(t0, t1)
        from ._result_views import pl_integral
        return pl_integral(t, y) / float(t[-1] - t[0])

    def rms(self, t0=None, t1=None) -> float:
        """Time-weighted RMS over ``[t0, t1]`` (exact for the line between
        samples)."""
        t, y = self._window(t0, t1)
        from ._result_views import time_weighted_rms
        return time_weighted_rms(y, t)

    def _window(self, t0, t1):
        t, y = self.t, _plain(self).astype(float)
        a = t[0] if t0 is None else float(t0)
        b = t[-1] if t1 is None else float(t1)
        if not (t[0] <= a < b <= t[-1]):
            raise SignalError(f"Signal: window [{a!r}, {b!r}] is not inside "
                             f"[{t[0]!r}, {t[-1]!r}] with positive width")
        inner = (t > a) & (t < b)
        tw = np.concatenate([[a], t[inner], [b]])
        yw = np.concatenate([[np.interp(a, t, y)], y[inner], [np.interp(b, t, y)]])
        return tw, yw


def signal_of(result, values):
    """``values`` as a ``Signal`` when ``result``'s stored times are not a
    uniform grid (decided once per result), else as they are."""
    if not isinstance(values, np.ndarray) or values.ndim != 1:
        return values
    # the fixed engine stores a uniform grid: no O(n) test (simulate() reads
    # res.v on some pwl runs: +0.11 % instructions per step on buck_pwl)
    if getattr(result, "engine_used", None) == "pwl":
        return values
    t = np.asarray(result.times, dtype=float)
    if t.shape != values.shape or t.size < 3:
        return values
    # cached on the object (a view of a result has its own times: the key).
    # Never the times array itself: it is a view whose base is the result, and a
    # result holding it is a cycle the collector cannot see (ndarray is not
    # GC-tracked): every result read through res.v / res.i leaked whole
    key = (t.size, float(t[0]), float(t[-1]))
    memo = getattr(result, "_signal_grid", None)
    if memo is None or memo[0] != key:
        from ._result_views import grid_is_uniform
        memo = (key, grid_is_uniform(t))
        try:
            result._signal_grid = memo
        except AttributeError:   # a result type without a __dict__
            pass
    return values if memo[1] else Signal(values, t)
