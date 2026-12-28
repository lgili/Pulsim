"""Units on results (add-variable-nominal-and-units phase 1).

``res.unit(probe)`` and ``res.state_units`` read the run's circuit
(``_pulsim.probe_unit`` / ``_pulsim.state_units``, the C++ domain tables);
the loss summary's ``units`` map and the event records' ``units`` are named
here. Nothing in this module runs during a simulation and no number changes.
"""
from __future__ import annotations

from . import _pulsim

# device_loss_summary keys by their prefix (the text before the first "_"):
# every numeric key of an entry has one of these; `branch_id` is an index.
_LOSS_PREFIX = {"duty": "1", "n": "1", "P": "W", "E": "J", "i": "A", "I": "A", "Q": "C",
                "V": "V", "v": "V", "t": "s", "f": "Hz", "B": "T", "R": "Ohm", "r": "Ohm"}
# whole keys the prefix rule does not name (an excess-loss law's parameters)
_KEY_UNITS = {"c": "A/V^0.5", "eps": "V"}
# a through unit's across partner (the node a loss device sits between)
_ACROSS = {"A": "V", "W": "degC", "N\u00b7m": "rad/s"}


def _builder_of(res):
    b = getattr(res, "_builder", None)
    if b is None:
        raise RuntimeError("res.unit needs the result's circuit; use pulsim.simulate(...)")
    return b


def result_unit(self, probe: str) -> str:
    """Unit of a reading of this result: ``"v(tj)"`` -> ``"degC"``,
    ``"v(w)"`` of a PMSM speed node -> ``"rad/s"``, ``"i(R1)"`` -> ``"A"``
    (``"W"`` for a thermal element, ``"N·m"`` mechanical, ``"V"`` (flux rate)
    for a magnetic one), ``"p(D1)"`` -> ``"W"``, ``"S1.on"`` -> ``"1"``; a
    bare node name gives its across unit, a device name its current's unit,
    a state name (``builder.state_var_names()``: ``"V(out)"``) its column's.
    The same on every engine. ``ValueError`` for ``v(a,b)`` across two
    domains or an expression of several readings (``"v(a)*i(L1)"``: products
    of units are not computed); :class:`NetlistError` (a ``ValueError``) for
    an unknown name. An integral's unit is this unit times ``s``."""
    builder = _builder_of(self)
    alias = builder._resolve_alias(probe) if hasattr(builder, "_resolve_alias") else None
    if alias is not None:
        probe = alias[1]
    names = builder.state_var_names()   # "V(out)", "I(L)": a state column's own name
    if probe in names:
        return _pulsim.state_units(builder)[names.index(probe)]
    try:
        return _pulsim.probe_unit(builder, str(probe))
    except LookupError as exc:
        if len(exc.args) != 5:   # (probe, part, token, valid, message)
            raise
        from ._probes import _unknown
        raise _unknown(builder, *exc.args[:3], list(exc.args[3]), exc.args[4]) from None


def result_state_units(self) -> "list[str]":
    """One unit per column of ``res.states`` (node across units, then the
    source / inductor / branch-switch currents' through units)."""
    return _pulsim.state_units(_builder_of(self))


def loss_units(entry: dict, across: str = "V", through: str = "A") -> "dict[str, str]":
    """The ``units`` map of one ``device_loss_summary`` entry: every
    numeric key (bools and ``branch_id`` excluded) to its unit, for a device
    whose nodes read ``across`` and whose current reads ``through``."""
    tab = _LOSS_PREFIX if (across, through) == ("V", "A") else {
        **_LOSS_PREFIX, "i": through, "I": through, "V": across, "v": across,
        "P": f"{across}*{through}", "E": f"{across}*{through}*s",
        "R": f"{across}/{through}", "r": f"{across}/{through}"}
    return {k: _KEY_UNITS.get(k) or tab.get(k.partition("_")[0], "?") for k, v in entry.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "branch_id"}


def add_loss_units(summary: list, builder) -> None:
    """Set ``entry["units"]`` on every entry. A device in a thermal or
    mechanical network takes that domain's units (a thermal resistor's
    ``i_avg`` is a heat flow in W); an excess-loss element's summary reads
    MMF [A] and flux rate [V], so it keeps the electrical names."""
    n = builder.graph.num_nodes
    plain = all(u == "V" for u in _pulsim.state_units(builder)[:n])
    for e in summary:
        across, through = "V", "A"
        if not plain and e.get("kind") != "excess_loss":
            try:
                through = _pulsim.probe_unit(builder, f"i({e.get('name', '')})")
            except (LookupError, ValueError):   # an entry that is not one branch
                through = "A"
            across = _ACROSS.get(through, "V")
        e["units"] = loss_units(e, across, through)


def _commutation_units(self) -> "dict[str, str]":
    """Units of the members that hold a physical value."""
    return {"t_estimated": "s"}


def _reinit_units(self) -> "dict[str, str]":
    """Units of the members that hold a physical value (``projection_gap``
    is the largest residual of mixed constraint rows: no one unit;
    ``lambda_`` is a flux on a cut set, a charge on a capacitor loop)."""
    out = {"t": "s", "dW": "J", "charges": "C", "areas": "V*s", "energies": "J"}
    lam = {"cut_set": "V*s", "capacitor_loop": "C"}.get(self.kind)
    if lam:
        out["lambda_"] = lam
    return out


def install(result_cls) -> None:
    result_cls.unit = result_unit
    result_cls.state_units = property(result_state_units, doc=result_state_units.__doc__)
    _pulsim.CommutationEvent.units = property(_commutation_units, doc=_commutation_units.__doc__)
    _pulsim.ReinitRecord.units = property(_reinit_units, doc=_reinit_units.__doc__)
