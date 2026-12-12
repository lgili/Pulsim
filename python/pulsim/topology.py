"""Pulsim v2 — composite-topology helpers.

These functions compose multiple ``CircuitBuilder.add_*`` calls into a
single one-shot construction of a common multi-device topology
(bridge rectifier, 3-phase VSI, 3-phase RL load, ...). They mirror
the v1 equivalents (``runtime_circuit.add_bridge_rectifier``,
``add_three_phase_vsi``, ``add_three_phase_rl_load``) but follow the
v2 philosophy of keeping **topology** and **control** separate:

* Topology helpers here build only the power-stage components.
* Switching/gate control is composed by the user via
  :class:`pulsim.v2.MixedDomainBlockChain` + the appropriate
  ``make_*_switch_fn`` builder.

The two layers are deliberately decoupled — that's what lets a
single VSI helper serve open-loop SPWM, closed-loop FOC, current
control, voltage control, and grid-forming use cases without a
parameter explosion on the topology side.

Each function returns a small dataclass with whatever switch /
device IDs the caller needs to wire control to.

Free functions (rather than methods on ``CircuitBuilder``) keep
these implementable in pure Python without re-touching the C++
pybind11 binding for every new helper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


__all__ = [
    "BridgeRectifierResult",
    "ThreePhaseVsiResult",
    "ThreePhaseRLLoadResult",
    "BuckResult",
    "BoostResult",
    "FlybackResult",
    "add_bridge_rectifier",
    "add_three_phase_vsi",
    "add_three_phase_rl_load",
    "add_buck",
    "add_boost",
    "add_flyback",
]


# =============================================================================
# Result types
# =============================================================================

@dataclass
class BridgeRectifierResult:
    """Output of :func:`add_bridge_rectifier`. Holds the branch IDs of
    the four diodes so the caller can probe individual diode currents
    or stamp losses."""
    diode_branch_ids: List[int] = field(default_factory=list)
    # Names of the auto-created devices, in (D1, D2, D3, D4) order.
    diode_names: List[str] = field(default_factory=list)


@dataclass
class ThreePhaseVsiResult:
    """Output of :func:`add_three_phase_vsi`.

    Attributes
    ----------
    switch_indices
        Six switch indices in the order
        ``[HSa, LSa, HSb, LSb, HSc, LSc]``. Use these as
        ``switch_indices=`` in
        :meth:`MixedDomainBlockChain.make_multi_pwm_switch_fn` to
        wire SPWM/FOC/etc. control to the bridge.
    high_side_switch_indices, low_side_switch_indices
        Convenience views — useful for half-bridge dead-time helpers.
    diode_names
        The six antiparallel freewheel diodes, in the same leg order
        as ``switch_indices``: ``[Dha, Dla, Dhb, Dlb, Dhc, Dlc]``.
        Empty when the bridge was built with
        ``with_freewheel_diodes=False``.
    """
    switch_indices: List[int] = field(default_factory=list)
    diode_names: List[str] = field(default_factory=list)

    @property
    def high_side_switch_indices(self) -> List[int]:
        return self.switch_indices[0::2]

    @property
    def low_side_switch_indices(self) -> List[int]:
        return self.switch_indices[1::2]


@dataclass
class ThreePhaseRLLoadResult:
    """Output of :func:`add_three_phase_rl_load`.

    Attributes
    ----------
    inductor_branch_ids
        Branch IDs of the three (or three line-to-line) inductors,
        in (A or AB, B or BC, C or CA) order. Use as input to
        :meth:`CircuitBuilder.pool.branch_var_id_for_inductor` to
        read per-leg current.
    intermediate_node_ids
        IDs of the auto-created mid nodes between R and L. Useful
        for probing the voltage across just R (loss calc).
    """
    inductor_branch_ids: List[int] = field(default_factory=list)
    intermediate_node_ids: List[int] = field(default_factory=list)


# =============================================================================
# Bridge rectifier
# =============================================================================

def add_bridge_rectifier(builder,
                            name: str,
                            *,
                            ac_a: str,
                            ac_b: str,
                            dc_pos: str,
                            dc_neg: str,
                            g_on: float = 1e3,
                            g_off: float = 1e-9,
                            V_th: float = 0.7,
                            V_f: float = 0.0,
                            form: str = "conductance",
                            ) -> BridgeRectifierResult:
    """Add a four-diode full-wave bridge rectifier to the builder.

    Topology
    --------
    Each diode is listed anode → cathode:
      * D1: ac_a → dc_pos (forward when ac_a is the high-side)
      * D2: ac_b → dc_pos
      * D3: dc_neg → ac_b  (return path)
      * D4: dc_neg → ac_a

    Parameters
    ----------
    builder
        A populated :class:`CircuitBuilder`.
    name
        Prefix for the auto-created diode names. The four diodes are
        registered as ``f"{name}__D1"``, …, ``f"{name}__D4"``.
    ac_a, ac_b
        AC-side input node names.
    dc_pos, dc_neg
        DC-side output node names.
    g_on
        Forward conductance (S) — diode resistance when ON is 1/g_on.
        Default 1e3 (R_on = 1 mΩ).
    g_off
        Reverse leakage conductance (S). Default 1e-9.
    V_th
        Turn-on (commutation) threshold (V). Default 0.7.

        This is NOT a forward voltage drop (that is ``V_f``). The PWL
        ``SwitchedDiode`` turns OFF -> ON when ``v_D >= max(V_th,
        V_f)``, ON -> OFF when its current reverses, and while ON it
        drops ``V_f + i / g_on`` (at the default ``V_f = 0``, 48 A at
        ``g_on = 1e3`` is 48 mV, for ``V_th = 0`` and ``0.7`` alike).
        ``V_th`` therefore adds no conduction loss, and because the
        diode's voltage collapses from ``V_th`` to ``V_f + i / g_on``
        the instant it turns on, a ``V_th`` above ``V_f`` in a
        low-impedance loop (a capacitor-input bridge) injects a
        turn-on current spike of roughly ``(V_th − V_f) / R_loop``.
    V_f
        Forward voltage drop while ON (V), PSIM's "Diode Voltage Drop":
        each diode is ``g_on`` in series with ``V_f``, so it conducts
        ``V_f·i + i²/g_on`` of loss. Default 0 (no drop, the behaviour
        before ``V_f`` existed). For a datasheet ``V_f0·|i| + r_on·i²``
        estimate on the simulated current instead, use
        ``device_loss_summary(..., conduction_specs={name: {"V_f0": ...,
        "r_on": ...}})`` — not both, or ``V_f`` is counted twice.
    form
        ``add_diode``'s ``form``: ``'conductance'`` (default) or
        ``'branch'`` (each diode ``R_on = 1/g_on``; ``g_on=math.inf`` is
        the ideal diode).

    Returns
    -------
    BridgeRectifierResult
        ``diode_names`` (``f"{name}__D1"`` ... ``__D4"``) and
        ``diode_branch_ids``. Read each diode's current with
        ``result.i(n) for n in diode_names``.
    """
    out = BridgeRectifierResult()
    # We compute the four branch IDs by reading the graph BEFORE and
    # AFTER each add_diode call (the builder doesn't return them).
    for tag, frm, to in (
        ("D1", ac_a,   dc_pos),
        ("D2", ac_b,   dc_pos),
        ("D3", dc_neg, ac_b),
        ("D4", dc_neg, ac_a),
    ):
        bid = builder.graph.num_branches
        diode_name = f"{name}__{tag}"
        builder.add_diode(diode_name, frm, to, g_on, g_off, V_th=V_th,
                          V_f=V_f, form=form)
        out.diode_branch_ids.append(int(bid))
        out.diode_names.append(diode_name)
    return out


# =============================================================================
# Three-phase Voltage Source Inverter
# =============================================================================

def add_three_phase_vsi(builder,
                            name: str,
                            *,
                            vdc_pos: str,
                            vdc_neg: str,
                            out_a: str,
                            out_b: str,
                            out_c: str,
                            R_on: float = 1e-3,
                            R_off: float = 1e9,
                            with_freewheel_diodes: bool = True,
                            V_f: float = 0.7,
                            R_d: float = 0.05,
                            V_th: float = 0.0,
                            form: str = "conductance",
                            ) -> ThreePhaseVsiResult:
    """Add the power stage of a 3-phase voltage source inverter: three
    half-bridges, each an upper and a lower switch WITH its
    antiparallel freewheel diode.

    Topology
    --------
    Each phase leg is a complementary pair (HS/LS) between the two
    DC rails, with the leg output going to the AC node. Six switches
    total::

           vdc_pos ─┬───HSa───┬───HSb───┬───HSc───┐
                    │         │         │         │
                  out_a     out_b     out_c
                    │         │         │
                    ├───LSa───┼───LSb───┼───LSc───┘
                    │
           vdc_neg ─┘

    The freewheel diodes are ON BY DEFAULT (v2.0), for the same reason
    a MOSFET's body diode is: they are part of the device, not an
    accessory. Without them the bridge cannot commutate an INDUCTIVE
    load at all — at the first PWM turn-off the motor current has
    nowhere to go, and what the user sees is not a clear error but a
    Newton failure a few hundred microseconds into the run. That was
    measured on a compressor drive: the run aborted at t = 168 us with
    the solver naming a capacitor node, and adding the six diodes moved
    it 75x further into the simulation.

    Pass ``with_freewheel_diodes=False`` for a bridge whose devices
    genuinely have no antiparallel path, or when you want to add your
    own (a discrete co-pack part with a specific recovery model, or a
    Shockley/Lauritzen junction). Note that PWL diodes and a Newton
    device in the same circuit can chatter — see
    ``test_newton_stall_and_mask_chatter.py`` — so a bridge feeding a
    Newton-stamped machine may want smooth junctions instead.

    The helper builds no PWM and no dead-time. For open-loop SPWM with a
    dead time, one call drives all six switches::

        legs = p.ThreePhaseLegIndices(*result.switch_indices)
        sw_fn = p.make_three_phase_spwm_fn(f_carrier, f_1, m, legs,
                                           builder.graph.num_switches,
                                           dead_time)

    (``carrier="triangle"`` for centre-aligned modulation; the default
    sawtooth gives a low/high diode split of about 1.08 on an R-L load,
    the triangle about 1.00.)

    The switches are bidirectional: a gated-on switch carries the
    freewheel current. Each diode is ``R_d`` in series with its forward
    drop ``V_f``, so once its switch is gated on it shares the current
    only while ``R_on·|i| > V_f``, carrying
    ``(R_on·|i| − V_f) / (R_on + R_d)`` (nothing at the defaults below
    700 A); otherwise it turns off and conducts only in the dead time.
    With no dead time the diodes never conduct. Read the split with
    ``res.i(f"{name}__HSa")`` and ``res.i(f"{name}__Dha")``.
    For closed-loop control, wire the gates via
    :class:`MixedDomainBlockChain` and one of:

      * :meth:`chain.make_multi_pwm_switch_fn(["ga","gb","gc"],
        num_switches=builder.graph.num_switches,
        switch_indices=result.high_side_switch_indices)`
        for complementary PWM with the low side derived as ¬HS,
      * or three independent gate channels for dead-time-aware SPWM.

    Parameters
    ----------
    builder
        Populated CircuitBuilder.
    name
        Prefix for auto-created switch names. Six switches are
        registered as ``{name}__HSa``, ``{name}__LSa``, …,
        ``{name}__LSc``.
    vdc_pos, vdc_neg
        DC-link positive and negative rail node names.
    out_a, out_b, out_c
        Three-phase AC output node names.
    R_on, R_off
        Switch on/off resistance (Ω). Default 1 mΩ / 1 GΩ.
    with_freewheel_diodes
        Add the six antiparallel diodes. Default True.
    V_f, R_d
        Each diode's forward voltage DROP (V) and ON resistance (Ω),
        PSIM-style: while ON the diode drops ``V_f + R_d·i`` and
        dissipates ``V_f·i + R_d·i²`` (``add_diode``'s ``V_f``).
        Defaults 0.7 V / 50 mΩ. (Before this release ``V_f`` was
        passed as the turn-on threshold ``V_th`` and added no
        conduction loss.) Do not also put a ``V_f0`` in
        ``device_loss_summary``'s ``conduction_specs`` for these
        diodes, or the drop is counted twice.
    V_th
        Turn-on threshold of each diode (V), effectively
        ``max(V_th, V_f)``. Default 0 (pure PSIM: turn on at ``V_f``).
        ``V_th > V_f`` (e.g. ``V_f + 1e-3``) gives a hysteresis band.
    form
        ``'conductance'`` (default) or ``'branch'`` for the switches and
        the diodes. ``R_on = 0`` / ``R_d = 0`` is the ideal element and
        needs ``form='branch'``; the conductance form refuses it (it used
        to become 1 mOhm silently). ``R_off`` must be > 0 (``math.inf``:
        an ideal open switch).

    Returns
    -------
    ThreePhaseVsiResult
        With ``switch_indices`` = [HSa, LSa, HSb, LSb, HSc, LSc] —
        the order MakeMultiPwmSwitchFn expects when you map gates
        to legs.

    Examples
    --------
    Open-loop SPWM::

        vsi = p.add_three_phase_vsi(b, "INV",
                  vdc_pos="vdc", vdc_neg="gnd",
                  out_a="ua", out_b="ub", out_c="uc")
        chain.add("ga", p.PwmGenerator(frequency=10e3),
                  inputs=dict(duty=0.5, t="time"), output="ga")
        # ... gb, gc shifted 120°, 240° ...
        sw_fn = chain.make_multi_pwm_switch_fn(
            ["ga","gb","gc"],
            num_switches=b.graph.num_switches,
            switch_indices=vsi.high_side_switch_indices)
        # Low-side: composed via a separate complementary observer
        # or a dead-time half-bridge helper.
    """
    branch = _form("add_three_phase_vsi", name, form) == "branch"
    if not R_off > 0:
        raise ValueError(f"add_three_phase_vsi({name!r}): R_off = {R_off} must be "
                         "> 0 (math.inf is the ideal open switch).")
    if not branch:
        for label, v in (("R_on", R_on), ("R_d", R_d)):
            if not v > 0 and (label == "R_on" or with_freewheel_diodes):
                raise ValueError(
                    f"add_three_phase_vsi({name!r}): {label} = {v}: the conductance "
                    f"form needs {label} > 0; {label} = 0 is the ideal element, "
                    "form='branch' (it is no longer replaced by 1 mOhm).")
    g_off = 1.0 / R_off
    sw = (dict(form="branch", R_on=R_on, g_off=g_off) if branch
          else dict(g_on=1.0 / R_on, g_off=g_off))
    out = ThreePhaseVsiResult()
    # Walk in (HS, LS) pairs so the resulting switch_indices list is
    # [HSa, LSa, HSb, LSb, HSc, LSc] — the order most natural for
    # half-bridge dead-time helpers.
    legs = [
        ("HSa", vdc_pos, out_a),  ("LSa", out_a, vdc_neg),
        ("HSb", vdc_pos, out_b),  ("LSb", out_b, vdc_neg),
        ("HSc", vdc_pos, out_c),  ("LSc", out_c, vdc_neg),
    ]
    for tag, frm, to in legs:
        sw_idx = builder.graph.num_switches
        builder.add_switch(f"{name}__{tag}", frm, to, **sw)
        out.switch_indices.append(int(sw_idx))
    if with_freewheel_diodes:
        # Antiparallel to each switch: the upper diode conducts from the
        # leg output UP to the positive rail, the lower one from the
        # negative rail UP to the leg output. Same order as the switches.
        dk = (dict(form="branch", R_on=R_d) if branch
              else dict(g_on=1.0 / R_d))
        for tag, frm, to in legs:
            d_name = f"{name}__D{tag[0].lower()}{tag[2]}"
            builder.add_diode(d_name, to, frm, g_off=g_off, V_th=V_th,
                              V_f=V_f, **dk)
            out.diode_names.append(d_name)
    return out


# =============================================================================
# Three-phase RL load
# =============================================================================

def add_three_phase_rl_load(builder,
                                 name: str,
                                 *,
                                 node_a: str,
                                 node_b: str,
                                 node_c: str,
                                 node_neutral: str = "gnd",
                                 R: float,
                                 L: float,
                                 topology: str = "star",
                                 unbalance: float = 0.0,
                                 ) -> ThreePhaseRLLoadResult:
    """Add a 3-phase R-L load (Star or Delta connection).

    Each phase leg is an R in series with an L. Intermediate nodes
    between R and L are auto-created (named ``{name}__mid_<leg>``)
    so the inductor's branch row carries the per-leg current — read
    it via ``builder.pool.branch_var_id_for_inductor(branch_id,
    builder.graph)`` and use as a state-vector index.

    Parameters
    ----------
    builder
        Populated CircuitBuilder.
    name
        Prefix for auto-created device + node names.
    node_a, node_b, node_c
        Phase input node names.
    node_neutral
        Common return point in Star topology. Ignored in Delta.
        Default ``"gnd"``.
    R, L
        Per-phase resistance (Ω) and inductance (H).
    topology
        ``"star"`` (Y, default) or ``"delta"`` (Δ).
    unbalance
        Optional asymmetry factor in ``[0, 1)``. Phase B is scaled
        by ``(1-u)``, Phase C by ``(1+u)``. Default 0.0 (balanced).

    Returns
    -------
    ThreePhaseRLLoadResult
        Three inductor branch IDs in (A, B, C) order — or
        (AB, BC, CA) for Delta — plus the three intermediate node IDs
        for voltage probing.
    """
    if R <= 0.0:
        raise ValueError("add_three_phase_rl_load: R must be > 0")
    if L < 0.0:
        raise ValueError("add_three_phase_rl_load: L must be >= 0")
    if not (0.0 <= unbalance < 1.0):
        raise ValueError(
            "add_three_phase_rl_load: unbalance must be in [0, 1)")
    topology = topology.lower()
    if topology not in ("star", "delta"):
        raise ValueError(
            f"add_three_phase_rl_load: topology must be 'star' or "
            f"'delta', got {topology!r}")

    scale_b = 1.0 - unbalance
    scale_c = 1.0 + unbalance

    out = ThreePhaseRLLoadResult()

    def emit_leg(suffix: str, left: str, right: str,
                  r_scale: float, l_scale: float) -> None:
        mid_name = f"{name}__mid_{suffix}"
        # add_node returns the node id — but the v2 builder uses
        # named nodes everywhere, so we just reference it by name and
        # let the builder create-on-first-use.
        builder.add_resistor(
            f"{name}__R_{suffix}", left, mid_name, R * r_scale)
        ind_bid = builder.graph.num_branches
        builder.add_inductor(
            f"{name}__L_{suffix}", mid_name, right, L * l_scale)
        out.inductor_branch_ids.append(int(ind_bid))
        # node id is resolved lazily by node_id_of (created by the
        # add_resistor / add_inductor calls above).
        out.intermediate_node_ids.append(
            int(builder.node_id_of(mid_name)))

    if topology == "star":
        emit_leg("A", node_a, node_neutral, 1.0,     1.0)
        emit_leg("B", node_b, node_neutral, scale_b, scale_b)
        emit_leg("C", node_c, node_neutral, scale_c, scale_c)
    else:
        emit_leg("AB", node_a, node_b, 1.0,     1.0)
        emit_leg("BC", node_b, node_c, scale_b, scale_b)
        emit_leg("CA", node_c, node_a, scale_c, scale_c)
    return out


# =============================================================================
# SMPS topology factories
# =============================================================================
#
# These collapse the 5–8 ``add_*`` calls that a typical DC/DC plant
# needs into one call. They DON'T compose a switch_fn — the caller
# still drives the switch with their own PWM/PI/controller. That's a
# deliberate split: plant and control stay decoupled, the way every
# textbook keeps them.

@dataclass
class BuckResult:
    """Output of :func:`add_buck`. Carries the deterministic device
    names + branch ids the caller needs to wire control / probe
    waveforms."""
    switch_name: str = ""
    switch_branch_id: int = -1
    diode_name: str = ""
    inductor_name: str = ""
    inductor_branch_id: int = -1
    capacitor_name: str = ""
    load_name: str = ""
    suggested_dt: float = 1e-7  # 1/10 of a 1 MHz switching period


@dataclass
class BoostResult:
    """Output of :func:`add_boost`."""
    switch_name: str = ""
    switch_branch_id: int = -1
    diode_name: str = ""
    inductor_name: str = ""
    inductor_branch_id: int = -1
    capacitor_name: str = ""
    load_name: str = ""
    suggested_dt: float = 1e-7


@dataclass
class FlybackResult:
    """Output of :func:`add_flyback`. Holds the primary + secondary
    branch ids so the caller can probe both windings."""
    switch_name: str = ""
    switch_branch_id: int = -1
    primary_name: str = ""
    primary_branch_id: int = -1
    secondary_name: str = ""
    secondary_branch_id: int = -1
    diode_name: str = ""
    capacitor_name: str = ""
    load_name: str = ""
    suggested_dt: float = 1e-7


def _form(fn: str, name: str, form: str) -> str:
    if form not in ("conductance", "branch"):
        raise ValueError(f"{fn}({name!r}): form={form!r}; expected 'conductance' "
                         "or 'branch'.")
    return form


def _suggested_dt_for(f_sw: float) -> float:
    """Heuristic: aim for ≥ 100 samples per switching period so PWM
    edges and ringing on L/C aren't aliased."""
    if f_sw <= 0:
        return 1e-7
    return 1.0 / (100.0 * f_sw)


def add_buck(builder,
              name: str = "buck",
              *,
              vin_node: str = "vin",
              vout_node: str = "vout",
              gnd_node: str = "gnd",
              V_in: float = 48.0,
              L: float = 100e-6,
              C: float = 100e-6,
              R_load: float = 4.0,
              f_sw: float = 100e3,
              g_on: float = 1e3,
              g_off: float = 1e-9,
              diode_g_on: float = 1e3,
              diode_g_off: float = 1e-6,
              V_th: float = 0.0,
              form: str = "conductance",
              ) -> BuckResult:
    """Add a synchronous-rectifier-style buck power stage.

    Topology::

        V_in ──HS────┬──── L ──── V_out ──┬── R_load ── gnd
                     │                     │
                     ⊽ D                  ═══ C
                     │                     │
                    gnd                   gnd

    Devices added (with deterministic names):

      * `{name}__Vin`   — DC source `vin_node` ↔ `gnd_node`, voltage `V_in`
      * `{name}__HS`    — ideal switch `vin_node` ↔ `sw_mid`
      * `{name}__D`     — freewheeling diode `gnd_node` ↔ `sw_mid`
      * `{name}__L`     — inductor `sw_mid` ↔ `vout_node`
      * `{name}__C`     — output capacitor `vout_node` ↔ `gnd_node`
      * `{name}__R`     — load resistor `vout_node` ↔ `gnd_node`

    The intermediate `sw_mid` node is auto-named `{name}__sw`.

    The function **does not** wire a PWM driver. The caller drives the
    switch via `simulate(switch_fn=...)` with their own PWM helper
    (see :func:`pulsim.make_pwm_switch_fn`) and may close the loop via
    :class:`pulsim.ClosedLoop` (`bind_pi_to_switch`).

    Parameters
    ----------
    builder
        A :class:`CircuitBuilder`. The function appends to it.
    name
        Prefix for the auto-created device + intermediate node names.
        Default ``"buck"``.
    vin_node, vout_node, gnd_node
        External node names for the source, output, and ground rails.
        Defaults wire the buck to a topology with `vin`/`vout`/`gnd`
        rails ready to connect to upstream / downstream devices.
    V_in, L, C, R_load
        Component values (V / H / F / Ω).
    f_sw
        Nominal switching frequency (Hz). Used only to compute
        `suggested_dt`; the caller picks the actual PWM frequency.
    g_on, g_off
        High-side switch on/off conductances. Default 1 kS / 1 nS
        (R_on = 1 mΩ, R_off = 1 GΩ).
    diode_g_on, diode_g_off, V_th
        Diode on/off conductances and commutation threshold. Default
        1 kS / 1 µS / 0 V. ``V_th`` is the turn-on threshold, NOT a
        forward drop: the on-state is ``diode_g_on`` alone.
    form
        ``'conductance'`` (default) or ``'branch'`` for the switch and the
        diode (``R_on = 1/g_on``; ``g_on=math.inf`` is the ideal element).
        ``add_boost`` and ``add_flyback`` take it too.

    Returns
    -------
    BuckResult
        Device names + branch ids for wiring loss summaries,
        thermal models, control. `suggested_dt` = 1 / (100·f_sw).
    """
    if V_in <= 0:
        raise ValueError("add_buck: V_in must be > 0")
    if L <= 0:
        raise ValueError("add_buck: L must be > 0")
    if C <= 0:
        raise ValueError("add_buck: C must be > 0")
    if R_load <= 0:
        raise ValueError("add_buck: R_load must be > 0")
    if f_sw <= 0:
        raise ValueError("add_buck: f_sw must be > 0")

    sw_mid = f"{name}__sw"
    out = BuckResult(
        switch_name=f"{name}__HS",
        diode_name=f"{name}__D",
        inductor_name=f"{name}__L",
        capacitor_name=f"{name}__C",
        load_name=f"{name}__R",
        suggested_dt=_suggested_dt_for(f_sw),
    )

    builder.add_voltage_source(f"{name}__Vin", vin_node, gnd_node, V_in)

    out.switch_branch_id = int(builder.graph.num_branches)
    builder.add_switch(out.switch_name, vin_node, sw_mid,
                          g_on=g_on, g_off=g_off, form=form)

    builder.add_diode(out.diode_name, gnd_node, sw_mid,
                          g_on=diode_g_on, g_off=diode_g_off, V_th=V_th,
                          form=form)

    out.inductor_branch_id = int(builder.graph.num_branches)
    builder.add_inductor(out.inductor_name, sw_mid, vout_node, L)

    builder.add_capacitor(out.capacitor_name, vout_node, gnd_node, C)
    builder.add_resistor(out.load_name, vout_node, gnd_node, R_load)
    return out


def add_boost(builder,
               name: str = "boost",
               *,
               vin_node: str = "vin",
               vout_node: str = "vout",
               gnd_node: str = "gnd",
               V_in: float = 12.0,
               L: float = 100e-6,
               C: float = 100e-6,
               R_load: float = 50.0,
               f_sw: float = 100e3,
               g_on: float = 1e3,
               g_off: float = 1e-9,
               diode_g_on: float = 1e3,
               diode_g_off: float = 1e-6,
               V_th: float = 0.0,
               form: str = "conductance",
               ) -> BoostResult:
    """Add a boost power stage.

    Topology::

                ┌── L ──┬── D ── V_out ──┬── R_load ── gnd
                │        │                │
        V_in ───┤        LS              ═══ C
                │        │                │
               gnd      gnd              gnd

    Devices added: `{name}__Vin`, `{name}__L`, `{name}__LS`,
    `{name}__D`, `{name}__C`, `{name}__R`. Intermediate switch /
    inductor node: `{name}__sw`.

    Same docstring + same caller contract as :func:`add_buck`.

    Parameters
    ----------
    V_th
        Commutation threshold of the output diode, NOT a forward drop:
        the on-state is ``diode_g_on`` alone. Other parameters as in
        :func:`add_buck`.
    """
    if V_in <= 0:
        raise ValueError("add_boost: V_in must be > 0")
    if L <= 0 or C <= 0 or R_load <= 0:
        raise ValueError("add_boost: L, C, R_load must be > 0")
    if f_sw <= 0:
        raise ValueError("add_boost: f_sw must be > 0")

    sw_mid = f"{name}__sw"
    out = BoostResult(
        switch_name=f"{name}__LS",
        diode_name=f"{name}__D",
        inductor_name=f"{name}__L",
        capacitor_name=f"{name}__C",
        load_name=f"{name}__R",
        suggested_dt=_suggested_dt_for(f_sw),
    )

    builder.add_voltage_source(f"{name}__Vin", vin_node, gnd_node, V_in)

    out.inductor_branch_id = int(builder.graph.num_branches)
    builder.add_inductor(out.inductor_name, vin_node, sw_mid, L)

    out.switch_branch_id = int(builder.graph.num_branches)
    builder.add_switch(out.switch_name, sw_mid, gnd_node,
                          g_on=g_on, g_off=g_off, form=form)

    builder.add_diode(out.diode_name, sw_mid, vout_node,
                          g_on=diode_g_on, g_off=diode_g_off, V_th=V_th,
                          form=form)

    builder.add_capacitor(out.capacitor_name, vout_node, gnd_node, C)
    builder.add_resistor(out.load_name, vout_node, gnd_node, R_load)
    return out


def add_flyback(builder,
                 name: str = "flyback",
                 *,
                 vin_node: str = "vin",
                 vout_node: str = "vout",
                 gnd_node: str = "gnd",
                 V_in: float = 48.0,
                 L_pri: float = 200e-6,
                 L_sec: float = 200e-6,
                 k: float = 0.99,
                 C: float = 100e-6,
                 R_load: float = 10.0,
                 f_sw: float = 100e3,
                 g_on: float = 1e3,
                 g_off: float = 1e-9,
                 diode_g_on: float = 1e3,
                 diode_g_off: float = 1e-6,
                 V_th: float = 0.0,
                 form: str = "conductance",
                 ) -> FlybackResult:
    """Add a flyback power stage.

    Topology::

        V_in ──┬── Lp(prim) ── LS ── gnd
               │
              gnd
               ┌── Ls(sec) ── D ── V_out ──┬── R_load ── gnd
               │                            │
              sec_ret                      ═══ C
               │                            │
              gnd                          gnd

    Coupled inductors `Lp` (primary) and `Ls` (secondary) with
    coupling coefficient `k`.

    Devices added: `{name}__Vin`, `{name}__Lp`, `{name}__Ls`,
    `{name}__LS`, `{name}__D`, `{name}__C`, `{name}__R`.
    Intermediate nodes: `{name}__sw` (primary-switch midpoint),
    `{name}__sec` (secondary-winding midpoint).

    Parameters
    ----------
    V_th
        Commutation threshold of the output diode, NOT a forward drop:
        the on-state is ``diode_g_on`` alone.
    """
    if V_in <= 0:
        raise ValueError("add_flyback: V_in must be > 0")
    if not (0 < k <= 1):
        raise ValueError(
            f"add_flyback: k must be in (0, 1], got {k}")
    if L_pri <= 0 or L_sec <= 0 or C <= 0 or R_load <= 0:
        raise ValueError(
            "add_flyback: L_pri, L_sec, C, R_load must be > 0")
    if f_sw <= 0:
        raise ValueError("add_flyback: f_sw must be > 0")

    sw_mid = f"{name}__sw"
    sec_mid = f"{name}__sec"
    out = FlybackResult(
        switch_name=f"{name}__LS",
        primary_name=f"{name}__Lp",
        secondary_name=f"{name}__Ls",
        diode_name=f"{name}__D",
        capacitor_name=f"{name}__C",
        load_name=f"{name}__R",
        suggested_dt=_suggested_dt_for(f_sw),
    )

    builder.add_voltage_source(f"{name}__Vin", vin_node, gnd_node, V_in)

    out.primary_branch_id = int(builder.graph.num_branches)
    builder.add_inductor(out.primary_name, vin_node, sw_mid, L_pri)

    out.switch_branch_id = int(builder.graph.num_branches)
    builder.add_switch(out.switch_name, sw_mid, gnd_node,
                          g_on=g_on, g_off=g_off, form=form)

    out.secondary_branch_id = int(builder.graph.num_branches)
    builder.add_inductor(out.secondary_name, sec_mid, gnd_node, L_sec)

    # Couple the two windings. This used to sit behind
    # `hasattr(builder, "add_inductor_coupling")` — a method that did
    # not exist — so every flyback this factory built had two
    # UNCOUPLED inductors and no transformer action at all, and the
    # branch-count test never noticed. The method exists now; call it.
    builder.add_inductor_coupling(out.primary_name, out.secondary_name, k)

    builder.add_diode(out.diode_name, sec_mid, vout_node,
                          g_on=diode_g_on, g_off=diode_g_off, V_th=V_th,
                          form=form)

    builder.add_capacitor(out.capacitor_name, vout_node, gnd_node, C)
    builder.add_resistor(out.load_name, vout_node, gnd_node, R_load)
    return out
