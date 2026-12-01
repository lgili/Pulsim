"""add-exact-propagator-strategy D11, report-only slice: is each segment of a run exact-eligible?

A segment is the interval between two events; its mask decides its dynamics, so the record is
one row per mask visited, with the number of segments the run spent in it:

    {"mask": [bool, ...], "exact": bool, "reason": None | 'device' | 'source' | 'extraction'
     | 'cost', "device": str, "kind": str, "detail": str, "n_segments": int}

Reasons (D11 rules 1-4): 'device' -- a device with no linear / PWL law (named, with its kind);
'source' -- a source the exact kernel has no closed form for (a user b_extra_fn; PWM / pulse
sources are exact: level + ramp between corners, each corner a time event, D14);
'extraction' -- the per-mask state extraction fails (coupled inductors, a capacitor loop); 'cost' -- the mask's propagator is outside its accuracy tiers (a
near-defective eigenbasis with a stiff ||A*h||, tier 3; D11 names this rule 'cost': size and
stiffness are one cost question, D13). The default route of engine='auto' does not read this.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ._refusal import UnsupportedError


def _reason_of_tier3(detail: str) -> str:
    return "source" if ("source" in detail or "b_extra_fn" in detail) else "cost"


def segments_from_exact(exact: dict, switch_states: Any) -> list[dict]:
    """The route record of a finished dsed run: one row per mask of ``exact['masks']``."""
    rows = []
    S = None if switch_states is None else np.asarray(switch_states, dtype=bool)
    runs: dict[tuple, int] = {}
    if S is not None and S.ndim == 2 and len(S):
        # a row holds the mask of the interval ending at it; a segment is a maximal run of rows
        # (row 0, then each row whose mask differs from the previous one; ufuncs and
        # tolist(), not np.r_ / np.any / per-row generators: simulate() builds this
        # record on every exact run)
        starts = (np.logical_or.reduce(S[1:] != S[:-1], axis=1).nonzero()[0] + 1).tolist()
        starts.insert(0, 0)
        for key in map(tuple, S[starts].tolist()):
            runs[key] = runs.get(key, 0) + 1
    for m in exact.get("masks", []):
        tier, detail = int(m["tier"]), str(m.get("reason", ""))
        ok = tier in (1, 2)
        rows.append({
            "mask": list(m["mask"]),
            "exact": ok,
            "reason": None if ok else _reason_of_tier3(detail),
            "device": "",
            "kind": "",
            "detail": "" if ok else detail,
            "tier": tier,
            "n_segments": runs.get(tuple(map(bool, m["mask"])), 0),
        })
    return rows


class ExactRecord(dict):
    """``result.exact``: the native record, whose route rows (``'segments'``,
    ``'auto_would_route'``) are built on first read; simulate() made them on
    every exact run (~250 bytecodes, test_simulate_overhead) and few read them."""

    def _fill(self):
        if self.__dict__.pop("_pending", False):
            segs = segments_from_exact(self, self.__dict__.pop("_switch_states"))
            dict.__setitem__(self, "segments", segs)
            # 13.3, report only: would 'auto' route this run exact? (every segment exact)
            dict.__setitem__(self, "auto_would_route",
                             bool(segs) and all([seg["exact"] for seg in segs]))
        return self

    def __missing__(self, key):
        if "_pending" not in self.__dict__:
            raise KeyError(key)
        return dict.__getitem__(self._fill(), key)

    def get(self, key, default=None):
        return dict.get(self._fill(), key, default)

    def __contains__(self, key):
        return dict.__contains__(self._fill(), key)

    def __iter__(self):
        return dict.__iter__(self._fill())

    def __len__(self):
        return dict.__len__(self._fill())

    def keys(self):
        return dict.keys(self._fill())

    def items(self):
        return dict.items(self._fill())

    def values(self):
        return dict.values(self._fill())

    def __repr__(self):
        return dict.__repr__(self._fill())

    def __eq__(self, other):
        return dict.__eq__(self._fill(), other)

    def __ne__(self, other):
        return dict.__ne__(self._fill(), other)

    def pop(self, *a):
        return dict.pop(self._fill(), *a)

    def setdefault(self, *a):
        return dict.setdefault(self._fill(), *a)

    __hash__ = None   # (dict.get(rec, k) bypasses _fill: read through rec.get)

    def copy(self):
        return dict(self._fill())


def exact_record(exact: dict, switch_states: Any) -> ExactRecord:
    """Wrap a native ``exact`` dict; its route rows come from ``switch_states`` lazily."""
    rec = ExactRecord(exact)
    rec._switch_states = switch_states
    rec._pending = True
    return rec


def exact_route(builder, t_end: float, switch_fn=None, **simulate_kwargs) -> dict:
    """Classify every segment of the run ``simulate(builder, t_end, engine='exact', ...)`` as
    exact-eligible or not, with the reason (D11). Report only: nothing is refused here and the
    route of ``engine='auto'`` is unchanged.

    Returns ``{"exact": bool, "reason": str | None, "segments": [row, ...]}`` -- ``exact`` is
    True when every segment is eligible; ``reason`` is the first failing rule. A circuit that
    fails before any segment (a non-PWL device, an extraction refusal) gets one row with an
    empty mask. The run uses the event integrator (``integrator='rk45'``), the one that steps
    masks exactly."""
    from . import _pulsim as _kern
    from . import simulate

    def one_row(reason: str, device: str, kind: str, detail: str) -> dict:
        return {"exact": False, "reason": reason, "segments": [{
            "mask": [], "exact": False, "reason": reason, "device": device, "kind": kind,
            "detail": detail, "tier": 3, "n_segments": 0}]}

    def from_err(reason: str, err: UnsupportedError) -> dict:
        return one_row(reason, getattr(err, "device", "") or "", getattr(err, "kind", "") or "",
                       str(err).split("\n")[0])

    try:
        _kern._require_supported(builder.graph, builder.pool, "exact")
    except UnsupportedError as e:
        return from_err("device", e)
    # Rule 2 is structural: a user function has no closed form. Decided without a run (such a
    # run is numeric and can fail on its own account).
    if simulate_kwargs.get("b_extra_fn") is not None:
        return one_row("source", "", "", "b_extra_fn: a user source function has no closed form")
    kw = dict(simulate_kwargs)
    kw.setdefault("integrator", "rk45")
    kw.setdefault("allow_implicit_segments", True)   # classify, do not refuse (13.2)
    if switch_fn is not None:
        kw["switch_fn"] = switch_fn
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = simulate(builder, t_end=t_end, engine="exact", **kw)
    except UnsupportedError as e:
        if getattr(e, "feature", "") == "extraction":
            return from_err("extraction", e)
        raise
    if r.exact is None:
        # no tier record (a numeric integrator was asked for): "exact" would be a guess
        raise ValueError(
            "exact_route: this run kept no exact-tier record (it took integrator="
            f"{kw.get('integrator')!r}); leave `integrator` unset (the event integrator, 'rk45').")
    segs = r.exact.get("segments", [])
    bad = [s for s in segs if not s["exact"]]
    return {"exact": not bad, "reason": bad[0]["reason"] if bad else None, "segments": segs}
