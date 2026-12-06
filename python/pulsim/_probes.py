"""Probe names on a result (add-probes-and-recorders 5.1-5.3).

``record::ProbeSet`` (C++) parses a name and resolves it against the
circuit onto a reading the kernel already has; this module only routes:
which kernel call a resolved probe takes, the recorded mask passed as
data, and the two refusals (an unknown name, a reading the run did not
record).
"""
from __future__ import annotations

import difflib

import numpy as np

from . import _pulsim
from ._refusal import unsupported
from ._signal import signal_of
from .errors import netlist_error

# kinds whose reading is not the kernel's ProbeSet entry: a composite (its
# branch is the channel; `res.i` sums its parts) and an external device
# (its pins are in the run's trace)
_COMPOSITE = ("power_mosfet", "external_device")


def _names(builder, part: str) -> "list[str]":
    if part == "node":
        out = []
        for n in getattr(builder.graph, "nodes", []) or []:
            nm = n.get("name") if isinstance(n, dict) else getattr(n, "name", "")
            if nm:
                out.append(str(nm))
        return out
    return [d.name for d in builder.devices()]


def compile_probes(builder, names):
    """``_pulsim.probe_compile``; an unknown node, device, pin or channel,
    or a name outside the grammar, is a :class:`NetlistError` naming the
    probe and the nearest valid names."""
    try:
        return _pulsim.probe_compile(builder, list(names))
    except LookupError as exc:
        if len(exc.args) != 5:   # (probe, part, token, valid, message)
            raise
        probe, part, token, valid, msg = exc.args
        raise _unknown(builder, probe, part, token, list(valid), msg) from None


def _unknown(builder, probe, part, token, valid, msg):
    if part == "syntax":
        return netlist_error(f"{msg}", device=probe)
    pool = valid or _names(builder, part)
    near = difflib.get_close_matches(token, pool, n=3, cutoff=0.5)
    hint = (f"; nearest: {', '.join(near)}" if near
            else (f"; valid: {', '.join(valid)}" if valid else ""))
    err = netlist_error(f"{msg}{hint}", device="" if part == "node" else token,
                        node=token if part == "node" else "")
    err.probe, err.suggestions = probe, near or valid
    return err


def add_probe(self, name: str) -> str:
    """Declare the probe ``name`` on this circuit (add-probes-and-recorders
    7.4): ``"v(out)"``, ``"v(a,b)"``, ``"i(L1)"``, ``"i(R1.to)"``,
    ``"p(D1)"``, ``"S1.on"``. It is resolved now, against the devices the
    circuit already has: an unknown node, device, pin or channel, or a name
    outside the grammar, raises :class:`NetlistError` naming the nearest
    valid names, and nothing is declared. Declared probes travel with the
    circuit (``probes()``, ``build()``, ``to_yaml()``, YAML ``probes:``); a
    run records the ones that need the committed charge (``i(C)`` of a
    capacitor, as ``record_currents=["C"]``) and ``what=Probes()`` keeps
    exactly them. Returns the stored name (blanks removed)."""
    try:
        return self._declare_probe(str(name))
    except LookupError as exc:
        if len(exc.args) != 5:   # (probe, part, token, valid, message)
            raise
        probe, part, token, valid, msg = exc.args
        raise _unknown(self, probe, part, token, list(valid), msg) from None


add_probe._accepts_parameters = True  # type: ignore[attr-defined]  # no Parameter wrapper


def declared_capacitors(builder, probes) -> "list[str]":
    """The linear capacitors whose committed current the declared ``probes``
    read (``i(C)``, ``i(C.to)``, ``p(C)``; a power_mosfet composite's
    ``C_gd`` / ``C_ds``): the names ``record_currents=`` would take."""
    from ._recorders import capacitor_names
    ents = compile_probes(builder, probes).entries
    targets = [e["target"] for e in ents if e["kind"] in ("pin_current", "device_power")]
    kinds = {d.get("name"): d.get("kind") for d in builder.components()}
    return [n for n in capacitor_names(builder, targets) if kinds.get(n) == "capacitor"]


def law_current(builder, name: str, branch_id: int, states, times, closed=None,
                result=None) -> np.ndarray:
    """``i(name)`` as the kernel's stamped law reads it at every row of
    ``states`` (stored rows or step-start right limits) under ``closed``, the
    device's per-row mode (a switch / diode); raw rows: no hold, no left limits.
    The loss and thermal summaries' currents (add-probes-and-recorders 10.2).

    When ``result`` is given and carries online electrical-feedback refreshes
    for ``name``, conductance-form switches and diodes use the per-sample
    refreshed ``(g_on(t), V_f(t))`` instead of the builder's initial values.
    """
    if result is not None and name and getattr(result, "_device_losses", None):
        from .loss_tables import feedback_params_series as _fb_params
        for d in builder.components():
            if int(d.get("branch_id", -1)) != int(branch_id):
                continue
            kind = d.get("kind")
            prm = d.get("params", {}) or {}
            if kind in ("switch", "diode") and not prm.get("branch_form"):
                g_on_val = float(prm.get("g_on", 0.0))
                v_f_val = float(prm.get("V_f", 0.0))
                times_arr = np.asarray(times, dtype=float)
                g_on_eff, v_f_eff = _fb_params(
                    result, name, times_arr, g_on_val, v_f_val)
                if (isinstance(g_on_eff, np.ndarray)
                        or isinstance(v_f_eff, np.ndarray)):
                    if closed is None:
                        break
                    from ._result_views import node_voltage_trace
                    st_arr = np.asarray(states, dtype=float)
                    f_id, to_id = d["nodes"]
                    v_br = (node_voltage_trace(st_arr, int(f_id))
                            - node_voltage_trace(st_arr, int(to_id)))
                    c_arr = np.asarray(closed, dtype=bool)
                    g_off_val = float(prm.get("g_off", 0.0))
                    if (kind == "switch"
                            or (not isinstance(v_f_eff, np.ndarray)
                                and not v_f_eff)):
                        return np.where(c_arr, g_on_eff, g_off_val) * v_br
                    return np.where(
                        c_arr,
                        g_on_eff * (v_br - v_f_eff),
                        g_off_val * v_br,
                    )
            break
    # the bindings force-cast states / times to float and closed to bool
    if name:
        return _pulsim.probe_current(builder, name).evaluate(states, times, closed, None, False).ravel()
    # an unnamed device has no probe name: the same law by branch id
    return _pulsim.linear_branch_currents(builder.graph, builder.pool, states, times, closed,
                                          int(branch_id))


def _kind_of(builder, branch_id: int) -> str:
    for d in builder.components():
        if int(d.get("branch_id", -1)) == int(branch_id):
            return str(d.get("kind", "?"))
    return "?"


def result_getitem(self, probe: str):
    """``res["v(out)"]``, ``res["i(L1)"]``, ``res["i(R1.to)"]``,
    ``res["p(D1)"]``, ``res["S1.on"]``, ``res["X1.q"]``: one probe at every
    stored sample (a NumPy array, see ``docs/probes.md``; a ``pulsim.Signal``
    when the stored times are not uniform, as ``res.v``)."""
    return signal_of(self, _getitem(self, probe))


def _getitem(self, probe: str):
    if not isinstance(probe, str):
        raise TypeError(f"result[{probe!r}]: index a result by a probe name (a str)")
    tab = getattr(self, "_probe_table", None)
    if tab is not None:   # what=Probes: the kept columns only (7.5)
        key = "".join(probe.split())
        if key in tab:
            return tab[key].copy()
        raise unsupported("", "what", f'result["{probe}"]: this run kept only the probes '
                          f"{list(tab)} (what=Probes); add it to Probes([...]) or run "
                          "with what='all' (the default)")
    builder = getattr(self, "_builder", None)
    if builder is None:
        raise RuntimeError("result[...] needs the result's circuit; use pulsim.simulate(...)")
    ent = compile_probes(builder, [probe]).entries[0]
    kind, src, dev = ent["kind"], ent["source"], ent["target"]
    dkind = "" if ent["branch_id"] < 0 else _kind_of(builder, ent["branch_id"])
    if kind == "pin_current":
        if ent["channel"] and dkind in _COMPOSITE:
            raise _unknown(builder, probe, "pin", ent["channel"], ["(none: i(dev) is the drain / first pin)"],
                           f'probe "{probe}": a {dkind} has more terminals than a branch; '
                           f"its pin currents are res.device_output channels or its parts' i()")
        col = np.asarray(self.i(dev), dtype=float)   # res.i's routing, every kind
        if not ent["channel"]:
            return col
        s = ent["sign"] if ent["channel"] == "from" else -ent["sign"]
        return s * col
    if kind == "device_output":
        try:
            return np.asarray(self.device_output(dev, ent["channel"]), dtype=float)
        except KeyError as exc:
            msg = str(exc.args[0]) if exc.args else str(exc)
            have = msg.split("the device has ")[-1] if "the device has " in msg else ""
            valid = [c.strip(" '[]\"") for c in have.split(",") if c.strip(" '[]\"")]
            raise _unknown(builder, probe, "channel", ent["channel"], valid,
                           f'probe "{probe}": {dev!r} has no channel {ent["channel"]!r}') from None
    if kind == "device_power" and (src == "recorded" or dkind in _COMPOSITE):
        tr = getattr(self, "_xdev_trace", None)
        if tr is not None and dev in tr.names():
            return np.asarray(self.device_output(dev, "power"), dtype=float)
        if dkind in _COMPOSITE:
            raise unsupported(
                "", "probes",
                f'probe "{probe}": this {dkind} has no power trace; add the probes of '
                f"its parts (p({dev}), p({dev}.cds), p({dev}.cgd), p({dev}_body) of a "
                f"power_mosfet) or read its average, res.power({dev!r})",
                device=dev, kind=dkind)
        raise unsupported(
            "", "record_currents",
            f'probe "{probe}": the power of a {dkind} needs its committed current, '
            f"recorded only when the run declares it: simulate(..., "
            f"record_currents=[{dev!r}]) on engine='pwl' or 'trbdf2'",
            device=dev, kind=dkind)
    # v(n), v(a,b), p(dev), sw.on: the kernel's evaluation over the stored rows
    st = np.asarray(self.states, dtype=float)
    if kind == "device_power" and src == "linear" and dkind in ("switch", "diode"):
        from .loss_tables import feedback_params_series as _fb_params
        g_test, vf_test = _fb_params(self, dev, np.asarray(self.times, dtype=float), 0.0, 0.0)
        if isinstance(g_test, np.ndarray) or isinstance(vf_test, np.ndarray):
            for d in builder.components():
                if int(d.get("branch_id", -1)) == int(ent["branch_id"]):
                    f_id, to_id = d["nodes"]
                    from ._result_views import node_voltage_trace
                    v_ab = node_voltage_trace(st, int(f_id)) - node_voltage_trace(st, int(to_id))
                    return v_ab * np.asarray(self.i(dev), dtype=float)
    mask = unsolved = None
    if ent["bit"] >= 0:
        from ._result_views import recorded_switch_states, recorded_unsolved
        mask, why = recorded_switch_states(self, builder)
        if mask is None:
            raise unsupported(
                "", "switch_states",
                f'probe "{probe}": reads the stamped mode of {dev!r}, and this '
                f"result carries no record of it ({why}); run it through "
                f"pulsim.simulate(...), which records switch_states", device=dev, kind=dkind)
        unsolved = recorded_unsolved(self, int(st.shape[0]))
    ps = compile_probes(builder, [probe])
    return ps.evaluate(st, np.asarray(self.times, dtype=float), mask, unsolved, False)[:, 0]


def result_p(self, name: str):
    """Absorbed power of device ``name`` at every stored sample: the probe
    ``p(name)`` (``res.power(name)`` is its time average over the run)."""
    return result_getitem(self, f"p({name})")
