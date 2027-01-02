"""Units on results (add-variable-nominal-and-units phase 1).

``res.unit(probe)`` and ``res.state_units`` read the run's circuit
(``_pulsim.probe_unit`` / ``_pulsim.state_units``, the C++ domain tables);
the loss summary's ``units`` map and the event records' ``units`` are named
here. Nothing in this module runs during a simulation and no number changes.
"""
from __future__ import annotations

from . import _pulsim

UNKNOWN = "?"   # a unit the circuit does not establish (a wrong unit is worse than none)
# device_loss_summary keys by their prefix (the text before the first "_"):
# every numeric key of an entry has one of these; `branch_id` is an index.
_LOSS_PREFIX = {"duty": "1", "n": "1", "P": "W", "E": "J", "i": "A", "I": "A", "Q": "C",
                "V": "V", "v": "V", "t": "s", "f": "Hz", "B": "T", "R": "Ohm", "r": "Ohm"}
# whole keys the prefix rule does not name (an excess-loss law's parameters,
# a Shockley diode's breakdown voltage)
_KEY_UNITS = {"c": "A/V^0.5", "eps": "V", "BV": "V"}
_NM = "N\u00b7m"
# across x through pairs whose product is a power, and their ratio's name
_POWER = {("V", "A"), ("A", "V"), ("rad/s", _NM)}
_RATIO = {("V", "A"): "Ohm", ("A", "V"): "A/V", ("degC", "W"): "degC/W",
          ("rad/s", _NM): "rad/(N\u00b7m\u00b7s)"}
_CHARGE = {"A": "C", "W": "J", "V": "V*s", _NM: "N\u00b7m\u00b7s"}
_LOSS_CACHE: "dict[tuple, dict[str, str]]" = {}


def _builder_of(res):
    b = getattr(res, "_builder", None)
    if b is None:
        raise RuntimeError("res.unit needs the result's circuit; use pulsim.simulate(...)")
    return b


def result_unit(self, probe: str) -> str:
    """Unit of a reading of this result: ``"v(tj)"`` -> ``"degC"``,
    ``"v(w)"`` of a machine's speed node -> ``"rad/s"``, ``"i(R1)"`` -> ``"A"``
    (the through unit that goes with the node's: ``"W"`` thermal, ``"N·m"``
    on a speed node, ``"V"`` (flux rate) magnetic), ``"p(D1)"`` -> ``"W"``
    (a thermal element's ``"degC*W"``: not a power), ``"S1.on"`` -> ``"1"``;
    a bare node name gives its across unit, a device name its current's
    unit, a state name (``builder.state_var_names()``: ``"V(out)"``) its
    column's. ``"?"`` where the circuit does not establish the unit (never a
    default). The same on every engine. ``ValueError`` for ``v(a,b)`` across
    two domains, an expression (``"v(a)*i(L1)"``, ``"v(a)/2"``), a bare name
    that is both a node and a device, or ``dev.power`` on a device without a
    power trace; :class:`NetlistError` (a ``ValueError``) for an unknown
    name. An integral's unit is this unit times ``s``."""
    cache = _cache_of(self)
    hit = cache.get(probe)
    if hit is None:
        hit = cache[probe] = _unit_uncached(self, probe)
    return hit


def _cache_of(res) -> dict:
    """The run's unit answers (strings only: the result never holds itself)."""
    c = res.__dict__.get("_unit_cache")
    if c is None:
        c = res._unit_cache = {}
    return c


def _unit_uncached(self, probe):
    builder = _builder_of(self)
    alias = builder._resolve_alias(probe) if hasattr(builder, "_resolve_alias") else None
    if alias is not None:
        probe = alias[1]
    names = builder.state_var_names()   # "V(out)", "I(L)": a state column's own name
    if probe in names:
        return result_state_units(self)[names.index(probe)]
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
    cache = _cache_of(self)
    su = cache.get(_STATE_UNITS)
    if su is None:
        su = cache[_STATE_UNITS] = tuple(_pulsim.state_units(_builder_of(self)))
    return list(su)


_STATE_UNITS = object()   # the cache key of res.state_units (no probe name)


def _domain_table(across: str, through: str) -> "dict[str, str]":
    if (across, through) == ("V", "A"):
        return _LOSS_PREFIX
    if UNKNOWN in (across, through):
        return {**_LOSS_PREFIX, **dict.fromkeys(("i", "I", "V", "v", "P", "E", "R", "r", "Q"),
                                                UNKNOWN)}
    power = "W" if (across, through) in _POWER else f"{across}*{through}"
    return {**_LOSS_PREFIX, "i": through, "I": through, "V": across, "v": across,
            "P": power, "E": "J" if power == "W" else f"{power}*s",
            "R": _RATIO.get((across, through), f"({across})/({through})"),
            "r": _RATIO.get((across, through), f"({across})/({through})"),
            "Q": _CHARGE.get(through, f"{through}*s")}


def loss_units(entry: dict, across: str = "V", through: str = "A") -> "dict[str, str]":
    """The ``units`` map of one ``device_loss_summary`` entry: every
    numeric key (bools and ``branch_id`` excluded) to its unit, for a device
    whose nodes read ``across`` and whose current reads ``through`` (a
    magnetic part: MMF ``A`` and flux rate ``V``, so its power is ``W``; a
    thermal one: ``degC`` and ``W``, so its "power" is ``degC*W``)."""
    tab = _domain_table(across, through)
    return {k: _KEY_UNITS.get(k) or tab.get(k.partition("_")[0], UNKNOWN)
            for k, v in entry.items() if _numeric(v) and k != "branch_id"}


def _numeric(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def add_loss_units(summary: list, builder) -> None:
    """Set ``entry["units"]`` on every entry, from the (across, through)
    units of the entry's branch (``_pulsim.branch_units``: a thermal
    resistor's ``i_avg`` is a heat flow in W, a magnetic resistance's
    ``R_m`` is A/V). An excess-loss element's summary reads MMF [A] and flux
    rate [V] under electrical names, so it keeps them. The map is computed
    once per (kind, units, numeric keys) and copied."""
    bu = None
    cache = _LOSS_CACHE
    for e in summary:
        kind = e.get("kind")
        if kind == "excess_loss":
            pair = _VA
        else:
            if bu is None:
                bu = _pulsim.branch_units(builder)
            bid = e.get("branch_id", -1)
            pair = bu[bid] if type(bid) is int and 0 <= bid < len(bu) else _NO_PAIR
        # keyed on the NUMERIC keys: a key whose value is None in one call
        # and a number in the next must not share a map (review N3)
        key = (kind, pair, tuple(k for k, v in e.items() if _numeric(v) and k != "branch_id"))
        units = cache.get(key)
        if units is None:
            if len(cache) > 1024:
                cache.clear()
            units = cache[key] = loss_units(e, *pair)
        e["units"] = units.copy()


_VA = ("V", "A")
_NO_PAIR = (UNKNOWN, UNKNOWN)


def _commutation_units(self) -> "dict[str, str]":
    """Units of the members that hold a physical value."""
    return {"t_estimated": "s"}


def _reinit_units(self) -> "dict[str, str]":
    """Units of the members that hold a physical value: ``t`` s, ``dW`` and
    ``energies`` J (electrical, magnetic and mechanical impulses; in a
    thermal network the product reads degC*J, which
    ``res.record_units(rec)`` names). The record does not see its circuit,
    so ``charges``, ``areas`` and ``lambda_`` (a flux on a cut set, a charge
    on a capacitor loop) read ``"?"`` here: their unit is their devices'
    domain (C / V*s electrical, N·m·s / rad on a machine shaft);
    ``res.record_units(rec)`` names them from the circuit's domains
    (``projection_gap`` mixes constraint rows: no one unit)."""
    out = {"t": "s", "dW": "J", "charges": UNKNOWN, "areas": UNKNOWN, "energies": "J"}
    if self.kind in ("cut_set", "capacitor_loop"):
        out["lambda_"] = UNKNOWN
    return out


def _times_s(u: str) -> str:
    """A unit integrated over time."""
    return {"A": "C", "V": "V*s", _NM: "N\u00b7m\u00b7s", "rad/s": "rad", "W": "J"}.get(
        u, UNKNOWN if u == UNKNOWN else f"{u}*s")


def _one(units) -> str:
    """The one unit of a set, else unknown."""
    us = set(units)
    return us.pop() if len(us) == 1 else UNKNOWN


def result_record_units(self, rec) -> "dict[str, str]":
    """Units of a re-initialisation record of this run (``res.reinit_records``),
    from the domains of its devices and nodes: a capacitor loop's
    ``charges`` / ``lambda_`` are its devices' through unit times s (C;
    N·m·s on a machine shaft), a cut set's ``lambda_`` and ``areas`` the
    across unit times s (V*s; rad on a speed node); ``dW`` / ``energies``
    are J (``degC*J`` in a thermal network, whose "power" is degC*W).
    ``"?"`` where the circuit does not establish one unit (devices of two
    domains, a clutch whose far side reads electrical).
    :class:`NetlistError` for a record whose devices or nodes this run's
    circuit does not hold (another run's record)."""
    out = _reinit_units(rec)
    builder = _builder_of(self)
    bu = _pulsim.branch_units(builder)
    pairs, foreign, nodes_named = [], [], list(rec.area_nodes)
    for label in rec.devices:
        # dsed names a constraint row "node b" (a node row) or "C1, C2" (its devices)
        if label.startswith("node "):
            nodes_named.append(label[5:])
            pairs.append(None)
            continue
        for name in label.split(", "):
            if not name:   # an internal (unnamed) branch: no unit to name, nothing to check
                pairs.append(None)
                continue
            try:
                pairs.append(bu[builder.branch_id_of(name)])
            except (LookupError, ValueError):   # a name the circuit does not hold
                foreign.append(name)
    for n in nodes_named:
        try:
            builder.node_id_of(n)
        except (LookupError, ValueError):
            foreign.append(n)
    if foreign:
        from .errors import netlist_error
        raise netlist_error(
            f"res.record_units(rec): the record names {foreign}, which this result's "
            "circuit does not hold; pass a record of this run (res.reinit_records)",
            device=foreign[0])
    # dW / energies: J only when every device's power is W (V*A, rad/s*N*m);
    # a thermal network's "energy" is degC*J (its power is degC*W); a mix of
    # domains or a device of unknown unit: "?"
    energies = {UNKNOWN if UNKNOWN in (a, t) else "J" if (a, t) in _POWER
                else f"{a}*J" if t == "W" else f"{a}*{t}*s"
                for a, t in filter(None, pairs)}
    if energies:
        out["dW"] = out["energies"] = _one(energies)
    if pairs:
        pairs = [pr or _NO_PAIR for pr in pairs]   # a row that is not a device: no one unit
        through = _one(t for _, t in pairs)
        across = _one(a for a, _ in pairs)
        out["charges"] = _times_s(through)
        if rec.kind == "capacitor_loop":
            out["lambda_"] = _times_s(through)
        elif rec.kind == "cut_set":
            out["lambda_"] = _times_s(across)
    nodes = list(rec.area_nodes)
    if nodes:
        out["areas"] = _times_s(_one(result_unit(self, f"v({n})") for n in nodes))
    return out


def install(result_cls) -> None:
    result_cls.unit = result_unit
    result_cls.record_units = result_record_units
    result_cls.state_units = property(result_state_units, doc=result_state_units.__doc__)
    _pulsim.CommutationEvent.units = property(_commutation_units, doc=_commutation_units.__doc__)
    _pulsim.ReinitRecord.units = property(_reinit_units, doc=_reinit_units.__doc__)
