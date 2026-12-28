"""Suggested nominal values (add-variable-nominal-and-units 2.3).

``suggest_nominals(builder)`` proposes a magnitude for each node and each
state branch of a circuit, with the reason, and applies nothing: nominals are
explicit only (design 5.1). Apply them with
``for k, (v, _) in s.items(): builder.set_nominal(k, v)``.

The heuristic is deliberately plain, offline and visible:

- a node takes the largest across-source magnitude (a voltage source, or a
  thermal / mechanical source in its own unit) in its network (the nodes
  joined by branches other than through ground), or a larger capacitor
  initial condition on it;
- a state branch (an inductor / winding / source current) takes that
  magnitude over the smallest resistance of its network, or the largest
  current source there, whichever is larger.

A node or branch no source reaches gets no suggestion.
"""
from __future__ import annotations

__all__ = ["suggest_nominals"]


def _across_magnitude(dev: dict) -> float:
    """The largest |value| among a voltage-like source's level fields."""
    if "VoltageSource" not in dev["kind"]:
        return 0.0
    vals = [abs(v) for k, v in dev["fields"].items()
            if k.lower().startswith("v") or k in ("amplitude", "offset")]
    return max(vals, default=0.0)


def _through_magnitude(dev: dict) -> float:
    """The largest |value| among a current source's level fields."""
    return max((abs(v) for k, v in dev["fields"].items()
                if k.lower().startswith("i") or k in ("amplitude", "offset")), default=0.0)


def suggest_nominals(builder) -> "dict[str, tuple[float, str]]":
    """``{"v(node)" | "i(device)": (value, reason)}`` for ``builder``'s
    nodes and state branches (see the module docs); applies nothing."""
    c = builder.build()
    nodes = list(c.nodes)
    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    devs = c.devices()
    for d in devs:
        # a four-pin kind (controlled source, coupling) joins (from, to) and
        # its control pair separately: each pair may be its own domain
        groups = [d["pins"][:2], d["pins"][2:]] if len(d["pins"]) == 4 else [d["pins"]]
        for g in groups:
            pins = [q for q in g if q >= 0]
            for q in pins[1:]:
                parent[find(q)] = find(pins[0])
    v_max, r_min, i_max = {}, {}, {}
    for d in devs:
        pins = [q for q in d["pins"][:2] if q >= 0]
        if not pins:
            continue
        g = find(pins[0])
        v_max[g] = max(v_max.get(g, 0.0), _across_magnitude(d))
        if d["kind"] == "Resistor" and d["fields"].get("R", 0.0) > 0:
            r_min[g] = min(r_min.get(g, float("inf")), d["fields"]["R"])
        if "CurrentSource" in d["kind"]:
            i_max[g] = max(i_max.get(g, 0.0), _through_magnitude(d))
    ics = c.initial_conditions()
    ic_at = {}
    for d in devs:
        if d["name"] in ics and d["kind"] == "Capacitor":
            for q in d["pins"]:
                if q >= 0:
                    ic_at[q] = max(ic_at.get(q, 0.0), abs(ics[d["name"]]))
    out: "dict[str, tuple[float, str]]" = {}
    for i, n in enumerate(nodes):
        g = find(i)
        v, ic = v_max.get(g, 0.0), ic_at.get(i, 0.0)
        unit = c.unit_of(n)
        if ic > v:
            out[f"v({n})"] = (ic, f"initial condition {ic:g} {unit} on a capacitor at {n}")
        elif v > 0:
            out[f"v({n})"] = (v, f"largest source {v:g} {unit} in its network")
    states = set(builder.state_var_names())
    for d in devs:
        name = d["name"]
        if not name or not ({f"I({name})", f"Is({name})"} & states):
            continue
        pins = [q for q in d["pins"][:2] if q >= 0]
        if not pins:
            continue
        g = find(pins[0])
        by_r = v_max.get(g, 0.0) / r_min[g] if g in r_min else 0.0
        by_i = i_max.get(g, 0.0)
        if by_r >= by_i and by_r > 0:
            out[f"i({name})"] = (by_r, f"source {v_max[g]:g} over the smallest resistance "
                                       f"{r_min[g]:g} Ohm in its network")
        elif by_i > 0:
            out[f"i({name})"] = (by_i, f"largest current source {by_i:g} in its network")
    return out
