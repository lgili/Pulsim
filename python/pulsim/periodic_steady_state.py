"""Periodic steady state by Newton shooting on the true state.

A converter's periodic steady state is the fixed point of its
one-period map ``P``. This module solves

    G(x0) = P(x0) - x0 = 0,       (M - I).delta = -G(x0)

by Newton iteration, where ``x0`` is the TRUE state at the section
``t = 0`` (capacitor voltages and inductor currents, the reduced
state of the ``dsed`` engine) and ``M = dP/dx0`` is the monodromy
matrix, formed as the ordered product of the flow Jacobian of each
segment and the saltation matrix of each event:

    M = Phi_K . S_K . ... . S_1 . Phi_0,     Phi_k = exp(A_k h_k)
    S = I + (f+ - f-) . grad(g)^T / (grad(g)^T . f- + g_t)

Every map evaluation is one period of the ``dsed`` exact stepper
with its events located in time, so the commutation pattern is free
to change between iterations (a DCM buck started from zero passes
through a CCM pattern on its way to the orbit). ``M`` is the
derivative of the map as computed, so Newton converges
quadratically: 5 map evaluations from the zero state on the audit's
DCM buck, against thousands of periods of transient.

Slice 1 of ``add-periodic-steady-state-shooting``: it runs on
today's ``dsed`` exact stepper and therefore covers what that
stepper covers — linear R, L, C, controlled switches, PWL diodes,
DC and sine sources, gate schedules that can name their edges
(``make_pwm_switch_fn`` & co., ``NativePwm2Switch``,
``NativeMultiMaskPwm``, or a callable with ``next_edge_after``).
Everything else is REFUSED by name, never approximated: the fixed
and TR-BDF2 engines, nonlinear and stateful devices,
comparator-driven gates and controller states wait for the
Phase-2/3 changes the proposal lists.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ._pulsim import ConvergenceError  # type: ignore[import-not-found]

# The package, read at call time (tests replace its attributes); a
# function-level `from . import X` costs importlib calls per evaluation.
_pkg = sys.modules[__package__]

__all__ = [
    "periodic_steady_state",
    "PeriodicSteadyStateResult",
    "SampledModel",
]

_RTOL = 1e-9            # D4 scaled-norm relative tolerance
_ARMIJO = 1e-4
_N_LAMBDA = 9           # lambda in {1, 1/2, ..., 2^-8}
_MARGINAL = 1e-10       # | |mu| - 1 | below this: not an isolated orbit
_BRANCH_RE = re.compile(r"\(branch #(\d+)\)")
_DIODE_ON, _DIODE_OFF = 1, 2


def _err(msg: str) -> ValueError:
    return ValueError("periodic_steady_state: " + msg)


class _NoConvergence(ConvergenceError, ValueError):
    """The solve did not reach an isolated orbit: a ``ConvergenceError``
    (catch that), and the ``ValueError`` it was before."""


def _conv(msg: str) -> ValueError:
    """A non-convergence of the shooting (not a configuration error)."""
    return _NoConvergence("periodic_steady_state: " + msg)


def _unsup(feature: str, msg: str, *, device: str = "",
           kind: str = "", analysis: str = "periodic_steady_state") -> ValueError:
    """A capability refusal of this analysis (a ValueError subclass)."""
    from ._refusal import unsupported
    return unsupported(analysis, feature, f"{analysis}: " + msg,
                       device=device, kind=kind)


# ----------------------------------------------------------------------
# Result types
# ----------------------------------------------------------------------

@dataclass
class SampledModel:
    """``x[k+1] = A.x[k] + B.u[k]``, ``y[k] = C.x[k] + D.u[k]``
    around the orbit, sampled at the section once per period."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    inputs: list
    outputs: list
    period: float

    def response(self, frequencies) -> np.ndarray:
        """``H(z) = C (zI - A)^-1 B + D`` at ``z = exp(j 2 pi f T)``,
        shape ``(len(frequencies), n_outputs, n_inputs)``. Valid
        below the sampling Nyquist ``1/(2T)``."""
        f = np.atleast_1d(np.asarray(frequencies, dtype=float))
        n = self.A.shape[0]
        out = np.empty((f.size, self.C.shape[0], self.B.shape[1]),
                       dtype=complex)
        for k, fk in enumerate(f):
            z = np.exp(2j * np.pi * fk * self.period)
            out[k] = self.C @ np.linalg.solve(z * np.eye(n) - self.A,
                                              self.B) + self.D
        return out


@dataclass
class PeriodicSteadyStateResult:
    """The periodic orbit, its stability and what it cost."""

    #: The orbit's true state at the section (t = 0, the start of a
    #: period), in the order of ``state_labels``. Resume with
    #: ``simulate(..., engine='dsed', initial_state=x0)``.
    x0: np.ndarray
    state_labels: list
    #: One period of waveforms from ``x0``: :attr:`orbit` (a
    #: ``simulate`` result, run on first access) or its zero-argument
    #: maker.
    _orbit: Any
    #: ``M = dP/dx0`` on the true state.
    monodromy: np.ndarray
    #: Floquet multipliers (eigenvalues of ``M``).
    multipliers: np.ndarray
    #: ``max|mu| < 1``. An unstable orbit is returned, not refused.
    stable: bool
    #: ``(index, mu, kind)`` for every multiplier outside the unit
    #: circle; kind is ``flip (period-doubling)``, ``fold`` or
    #: ``complex pair (Neimark-Sacker)``.
    unstable_multipliers: list
    #: ``(event name, instant / T)`` at the orbit.
    pattern: list
    #: ``max|P(x0) - x0|`` of the verification period.
    residual: float
    #: ``max|P(x) - x|`` of every accepted Newton iterate.
    residual_history: list
    #: The event names of each of those iterates' periods (the
    #: pattern is free to change between iterations).
    pattern_history: list
    #: One-period runs, verification included (the cost meter).
    n_period_runs: int
    #: Engine steps over all those runs.
    n_engine_steps: int
    period: float
    _ctx: Any = field(default=None, repr=False)
    #: ``{parameter: dx*/dp}`` when ``sensitivities=`` was given
    #: (``(I - M)^-1 dP/dp``, in ``state_labels`` order).
    dx0: dict = field(default_factory=dict)
    #: ``{parameter: dP/dp}`` at ``x0`` (one sensitivity period).
    dPdp: dict = field(default_factory=dict)
    #: The orbit's :class:`pulsim.sensitivity.SensitivityResult`
    #: (``S(0) = dx*/dp``) when ``sensitivities=`` was given.
    sensitivity: Any = field(default=None, repr=False)
    #: The verification period as the kernel map returned it (with the
    #: integrals of the observables the caller asked for), or ``None``.
    _period: Any = field(default=None, repr=False)
    #: ``engine='pwl'``/``'trbdf2'``: the engine's full MNA vector at the
    #: section after the verification period (resume a transient from
    #: it); ``None`` on the exact path.
    full_state: Any = field(default=None, repr=False)
    #: ``max|(I - M)^-1 (P(x0) - x0)|`` at the accepted iterate: the
    #: next Newton correction, i.e. the first-order distance of ``x0``
    #: from the computed map's fixed point (the residual divided by about
    #: ``1 - |mu|``; the map's own error is not in it). The stop rule
    #: holds every component of it within ``rtol``.
    orbit_error_estimate: float = float("nan")
    #: Converged discrete controller states at the section (in
    #: ``controller_labels`` order); empty for open-loop shooting.
    controller_state: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=float))
    #: Labels of ``controller_state`` (suffix of ``state_labels``).
    controller_labels: list = field(default_factory=list)
    #: Closure tolerance ``rtol`` actually reached (equals the requested
    #: ``rtol``, or the relaxed closure on ``engine='trbdf2'`` when the
    #: default closure hits the period map's event-location noise floor).
    reached_rtol: float = _RTOL

    @property
    def circuit_state(self) -> np.ndarray:
        """The circuit portion of ``x0`` (excluding ``controller_state``)."""
        n_ctrl = len(self.controller_state)
        return self.x0 if n_ctrl == 0 else self.x0[:-n_ctrl]

    @property
    def orbit(self):
        """One period of waveforms from ``x0`` (a ``simulate`` result,
        ``engine='dsed'``); simulated on first access."""
        if callable(self._orbit):
            self._orbit = self._orbit()
        return self._orbit

    def kpi(self, signal, kind="avg", *, with_grad=True):
        """Orbit KPI over one period with its exact gradient (the second
        sensitivity period of D5); needs ``sensitivities=``."""
        if self.sensitivity is None:
            raise ValueError(
                "kpi: solve with periodic_steady_state(..., "
                "sensitivities=[...]) to get KPI gradients.")
        return self.sensitivity.kpi(signal, kind, with_grad=with_grad)

    @property
    def snapshot(self) -> np.ndarray:
        """Alias of ``x0`` (the resumable state)."""
        return self.x0

    @property
    def exact(self):
        """``orbit.exact``: the exact stepper's per-mask accuracy report."""
        return getattr(self.orbit, "exact", None)

    @property
    def floquet_radius(self) -> float:
        return float(np.abs(self.multipliers).max()) \
            if self.multipliers.size else 0.0

    def sampled_model(self, inputs: Sequence = (),
                      outputs: Sequence = ()) -> SampledModel:
        """Sampled-data small-signal model around the orbit.

        ``inputs``: ``("duty", switch_name)`` — the switch's turn-off
        edges move by ``T`` per unit (trailing-edge modulation) — or
        ``("source", dc_source_name)`` — the source's value. ``B`` is
        ``dP/du`` from the same propagators and saltation matrices as
        ``M``. ``outputs``: a state label, an inductor name or a node
        name, sampled at the section. ``A = M``."""
        return self._ctx.sampled_model(self, list(inputs),
                                       list(outputs))


# ----------------------------------------------------------------------
# Propagators
# ----------------------------------------------------------------------

def _phi_gamma(A: np.ndarray, h: float):
    """``exp(A h)`` and ``int_0^h exp(A s) ds`` in the modal form
    the dsed stepper uses; a Taylor scaling-and-squaring of the
    augmented block when the eigenbasis is unusable."""
    n = A.shape[0]
    lam, V = np.linalg.eig(A)
    if np.linalg.cond(V) < 1e10:
        Vi = np.linalg.inv(V)
        s = lam * h
        e = np.exp(s)
        small = np.abs(s) < 1e-6
        safe = np.where(small, 1.0, s)
        phi1 = np.where(small, 1 + s * (0.5 + s * (1 / 6 + s / 24)),
                        (e - 1) / safe)
        E = ((V * e) @ Vi).real
        G = ((V * (h * phi1)) @ Vi).real
        return E, G
    aug = np.zeros((2 * n, 2 * n))
    aug[:n, :n] = A * h
    aug[:n, n:] = np.eye(n) * h
    nrm = np.abs(aug).sum(axis=1).max()
    sq = max(0, int(math.ceil(math.log2(nrm))) + 1) if nrm > 0.5 else 0
    X = aug / 2.0 ** sq
    term = np.eye(2 * n)
    out = np.eye(2 * n)
    for k in range(1, 20):
        term = term @ X / k
        out = out + term
    for _ in range(sq):
        out = out @ out
    return out[:n, :n], out[:n, n:]


# ----------------------------------------------------------------------
# Applicability
# ----------------------------------------------------------------------

class _ConstSchedule:
    """All controlled switches open; diode bits belong to the
    scheduler. For circuits with diodes only."""

    def __init__(self, n):
        from . import SwitchStateMask
        self._m = SwitchStateMask(n)

    def __call__(self, t):
        return self._m

    def next_edge_after(self, t):
        return math.inf


def _schedule_edges(sf, t_lo, t_hi):
    out, t = [], t_lo
    while True:
        e = float(sf.next_edge_after(t))
        if not (e <= t_hi) or not math.isfinite(e):
            return out
        if e <= t:
            raise _err(
                f"the gate schedule's next_edge_after({t!r}) returned "
                f"{e!r}, not a later instant — its edges cannot be "
                "located.")
        out.append(e)
        if len(out) > 100000:
            raise _err("the gate schedule has more than 1e5 edges in "
                       "one period.")
        t = e


def _direct_source(obj):
    """The one predicate for "follows a controller": a helper's
    ``_closed_loop`` mark, a C++ schedule's ``follows_controller``
    member, or a control graph's C++ gate / driven-source overlay."""
    from ._pulsim import (  # type: ignore[import-not-found]
        CxxChainBExtra, CxxChainPwmGate)
    src = getattr(obj, "_closed_loop", None)
    if isinstance(src, str):
        return src
    if getattr(obj, "follows_controller", False) is True:
        return "make_combined_switch_fn with a control-graph gate in it"
    if isinstance(obj, CxxChainPwmGate):
        return "a control graph's PWM gate"
    if isinstance(obj, CxxChainBExtra):
        return "a control graph's driven-source overlay (b_extra_fn)"
    return None


def _closed_loop_source(sf):
    """Where ``sf`` comes from when it follows a controller (see
    `_direct_source`), or what its code closes over or reads as a global
    (a hand-written gate around ``duty_get`` of
    ``bind_pi_to_duty_callable``, a lambda around ``loop.switch_fn``)."""
    src = _direct_source(sf)
    if src or not callable(sf):
        return src
    import inspect
    try:
        cv = inspect.getclosurevars(sf)
    except (TypeError, ValueError):
        return None
    for v in (*cv.nonlocals.values(), *cv.globals.values()):
        src = _direct_source(v)
        if src:
            return src
    return None


def _refuse_graph_driven(builder, analysis="periodic_steady_state",
                         active_sinks=()):
    """A control graph's ``drive_source`` adds a 0 V / 0 A source whose
    value only the graph's observer supplies: without it the source
    would sit at zero."""
    from ._circuit_ir import c_blocks_of, graph_driven_of
    active = set(active_sinks)
    driven = [d for d in graph_driven_of(builder) if d not in active]
    if driven:
        raise _unsup(
            "closed_loop",
            f"source(s) {', '.join(driven)} are driven by a control graph "
            "(drive_source); the period runs run no controller, so they "
            "would sit at 0. Run simulate() to steady state.",
            device=driven[0], analysis=analysis)
    blocks = [str(getattr(h, "name", h)) for h in c_blocks_of(builder)]
    if blocks:
        raise _unsup(
            "closed_loop",
            f"C block(s) {', '.join(blocks)} (add_c_block) drive output "
            "sources or switches; the period runs tick no block, so these "
            "would hold the blocks' last outputs: an orbit under a frozen "
            "controller. Run simulate() to steady state.",
            device=blocks[0], analysis=analysis)


def _gate_is_active(sf, active_graphs) -> bool:
    if not active_graphs:
        return False
    from ._control_pss import gate_graph_ids
    ids = gate_graph_ids(sf)
    if ids and ids.issubset(active_graphs):
        return True
    if callable(sf):
        import inspect
        try:
            cv = inspect.getclosurevars(sf)
        except (TypeError, ValueError):
            return False
        for v in (*cv.nonlocals.values(), *cv.globals.values()):
            if _direct_source(v):
                v_ids = gate_graph_ids(v)
                if v_ids and v_ids.issubset(active_graphs):
                    return True
    return False


def _refuse_closed_loop(sf, analysis="periodic_steady_state",
                        active_graphs=()):
    """A gate that reads a controller's output (``bind_pi_to_switch``, a
    control graph's ``make_pwm_switch_fn``) is refused by name when its
    controller graph is not part of the shooting run: the period runs
    would hold a frozen duty."""
    src = _closed_loop_source(sf)
    if src and not _gate_is_active(sf, set(active_graphs)):
        raise _unsup(
            "closed_loop",
            f"switch_fn comes from {src}: the gate follows a controller "
            "whose state is not part of the section's true state, and the "
            "period runs do not run the controller, so the result would "
            "be an orbit of the plant under a frozen duty. Run simulate() "
            "to steady state, or shoot the open-loop plant at a fixed "
            "duty (make_pwm_switch_fn).", analysis=analysis)


def _check_schedule(sf, T, analysis="periodic_steady_state",
                    active_graphs=()):
    _refuse_closed_loop(sf, analysis, active_graphs=active_graphs)
    if isinstance(sf, _pkg.SwitchSchedule) and not sf.has_edges:
        raise _unsup(
            "switch_fn", "the gate schedule cannot name its edges (a "
            "make_combined_switch_fn with a plain Python callable in "
            "it). Its edges would be found by sampling, which is not "
            "reproducible to rounding between map evaluations, so the "
            "one-period map would not be differentiable. Build it "
            "from the C++ helpers only.")
    if not hasattr(sf, "next_edge_after"):
        raise _unsup(
            "switch_fn", "switch_fn is an opaque Python callable (no "
            "next_edge_after(t)). Its edges would be found by "
            "sampling, which is not reproducible to rounding between "
            "map evaluations. Use pulsim.make_pwm_switch_fn & co., "
            "NativePwm2Switch / NativeMultiMaskPwm, or give the "
            "callable a next_edge_after(t) method.")
    e1 = _schedule_edges(sf, 0.0, T)
    e2 = _schedule_edges(sf, T, 2 * T)
    tol = 1e-12 * T * 4
    same = (len(e1) == len(e2)
            and all(abs((b - T) - a) <= tol for a, b in zip(e1, e2)))
    if same:
        grid = [0.0] + e1 + [T]
        for a, b in zip(grid[:-1], grid[1:]):
            tm = 0.5 * (a + b)
            if not (sf(tm) == sf(tm + T)):
                same = False
                break
    if not same:
        raise _err(
            f"the gate schedule is not periodic with period={T!r}: "
            f"its edges in (0, T] are {e1[:6]}{'...' if len(e1) > 6 else ''} "
            f"and in (T, 2T] minus T are "
            f"{[b - T for b in e2[:6]]}{'...' if len(e2) > 6 else ''}. "
            "The period must be a multiple of every schedule's "
            "period.")


def _check_circuit(builder, T, comps):
    if builder.pool.has_nonlinear_devices():
        bad = [c for c in comps if c["kind"] in (
            "nonlinear_diode", "mosfet_level1", "igbt_level1",
            "saturable_inductor", "nonlinear_capacitor",
            "shockley_diode", "lauritzen_diode", "pmsm_mna", "power_mosfet",
            "excess_loss", "unknown")]
        names = [c["name"] for c in bad]
        raise _unsup(
            "", device=names[0] if names else "",
            kind=(builder.pool.kind_of(bad[0]["branch_id"]).name
                  if bad else ""), msg=
            "the circuit has nonlinear or stateful devices "
            f"({', '.join(names) or 'see builder.components()'}), "
            "whose state the exact-path solver cannot read or set "
            "(slice 1 covers linear R, L, C, controlled sources, "
            "switches, PWL diodes, DC, sine and current-waveform "
            "sources). They need the unified device "
            "interface; use a long transient meanwhile.")
    for c in comps:
        kind = c["kind"]
        if kind == "transmission_line":
            # D18: the line's state is its last tau of waves, not in x.
            raise _unsup(
                "", device=c["name"], kind="TransmissionLine", msg=
                f"the Bergeron line {c['name']!r} keeps the last delay of "
                "travelling waves as its state, which a shooting solve on "
                "the node and branch vector cannot read or set; use a long "
                "transient, or model='pi'.")
        if kind in ("pwm_voltage_source", "pulse_voltage_source"):
            raise _unsup(
                "", device=c["name"],
                kind=builder.pool.kind_of(c["branch_id"]).name, msg=
                f"source {c['name']!r} is a {kind}: the builder does not "
                "expose its period, so the section cannot be checked to "
                "be T-periodic, and the kernel period map behind the "
                "design KPIs takes DC sources only. Model the gate with "
                "a switch and a schedule, or use a transient.")
        why = _not_t_periodic(kind, c["params"], T)
        if why:
            raise _unsup(
                "period", device=c["name"],
                kind=builder.pool.kind_of(c["branch_id"]).name, msg=
                f"source {c['name']!r} ({kind}) is not periodic with "
                f"period={T!r}: {why}, so the circuit has no T-periodic "
                "steady state. Use the common period of all sources "
                "and schedules.")


def _scaled(v, x, scale, rtol):
    """``max_i |v_i| / (rtol (scale_i + |x_i|))``, the solver's norm."""
    den = rtol * (scale + np.abs(x))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(v == 0.0, 0.0, np.abs(v) / np.where(
            den > 0, den, 1e-300))
    return float(q.max())


def _rounding_floor(IM, scale):
    """``|(I - M)^-1| (u scale)``: one ulp of each state's scale, amplified.
    The period map's rounding is at least that; a residual that comes out
    exactly zero does not make the orbit exact (|mu| = 1 - 1e-9 returned a
    zero estimate 260x outside rtol=1e-9)."""
    return np.abs(np.linalg.inv(IM)) @ (np.finfo(float).eps * scale)


def _divides(P, T):
    """Is ``P`` a period of the section, i.e. ``T/P`` a positive integer?"""
    if not (P > 0 and math.isfinite(P)):
        return False
    k = round(T / P)
    return k >= 1 and abs(T / P - k) <= 1e-12 * max(1.0, T / P)


def _not_t_periodic(kind, prm, T):
    """Why a waveform source is not T-periodic on [0, inf), or ''."""
    if kind in ("sine_voltage_source", "sine_current_source"):
        f = float(prm.get("frequency", float("nan")))
        if f == 0.0:
            return ""      # a DC source
        if not _divides(1.0 / f if f > 0 else float("nan"), T):
            return f"at {f:g} Hz, f.T = {f * T:.12g} is not a positive integer"
    elif kind == "pulse_current_source":
        P, t0 = float(prm["period"]), float(prm["t_start"])
        d = float(prm["rise_time"]) + float(prm["pulse_width"]) + float(
            prm["fall_time"])
        if not (P > 0):
            return "a one-shot pulse (period 0)"
        if not _divides(P, T):
            return f"its period {P!r} does not divide T"
        if not (0.0 <= t0 and t0 + d <= P):
            # before t_start it sits at i_initial; a later period does not
            return (f"its first pulse (t_start {t0!r} + rise, width, fall "
                    f"{d!r}) does not end within its first period")
    elif kind == "pwl_current_source":
        t = prm["t"]
        if not prm["periodic"]:
            return "a table with periodic=False"
        if not _divides(t[-1] - t[0], T):
            return f"its table period {t[-1] - t[0]!r} does not divide T"
        if t[0] > 0.0:
            return f"its table starts at t = {t[0]!r} > 0 (constant before)"
    return ""


_LABELS: dict = {}   # (structure hash, section mask) -> (labels, devices)


def _labels(builder, cache, mask, comps):
    _A, _b, rows, is_cap, _B = cache.compute_lti_state_space(mask)
    graph = builder.graph
    labels, devices = [], []
    for r, cap in zip(rows, is_cap):
        r = int(r)
        if cap:
            labels.append(f"v({graph.node_name(r)})")
            devices.append([c["name"] for c in comps
                            if c["kind"] == "capacitor"
                            and r in tuple(c["nodes"])])
        else:
            name = None
            for c in comps:
                if c["kind"] != "inductor":
                    continue
                try:
                    if int(builder.pool.branch_var_id_for_inductor(
                            c["branch_id"], graph)) == r:
                        name = c["name"]
                        break
                except Exception:  # noqa: BLE001 — not an inductor row
                    continue
            labels.append(f"i({name})" if name else f"x[{r}]")
            devices.append([name] if name else [])
    return labels, devices


# ----------------------------------------------------------------------
# One period
# ----------------------------------------------------------------------

@dataclass
class _Traj:
    x0: np.ndarray
    x_end: np.ndarray
    seg_masks: list           # mask of each segment
    bounds: list              # [0, t1, ..., T]
    events: list              # dicts: t, name, type, old, new, x
    scale: np.ndarray         # max |x_i(t)| over the period
    n_steps: int
    M: Any = None             # the kernel's monodromy (dsed_period_map)
    grazing: str = ""         # the kernel's grazing diagnostic
    native: Any = None        # the kernel's period dict


def _from_circuit(builder):
    """``(builder, circuit)``: a :class:`pulsim.Circuit` runs on its own
    builder copy, its symbolic analysis shared with every circuit of its
    structure (``with_params`` / ``with_value``); a builder as it is."""
    if isinstance(builder, _pkg.Circuit):
        return builder.to_builder(), builder
    return builder, None


class _Solver:
    def __init__(self, builder, period, switch_fn):
        PwlStateSpaceCache, SwitchStateMask = (_pkg.PwlStateSpaceCache,
                                               _pkg.SwitchStateMask)
        _pulsim = _pkg._pulsim
        builder, circuit = _from_circuit(builder)
        self.builder = builder
        self.T = float(period)
        self.comps = list(builder.components())
        _refuse_graph_driven(builder)
        _check_circuit(builder, self.T, self.comps)
        n_sw = builder.graph.num_switches
        _n, _nd, controlled = _pulsim._switch_census(builder.graph,
                                                      builder.pool)
        if switch_fn is None:
            if len(controlled):
                raise _err(
                    f"the circuit has {len(controlled)} controlled "
                    "switch(es) and no switch_fn: there is no gate "
                    "schedule to be periodic in.")
            switch_fn = _ConstSchedule(n_sw)
        _check_schedule(switch_fn, self.T)
        self.sf = switch_fn
        self._SSM = SwitchStateMask
        self.n_sw = n_sw
        self.cache = PwlStateSpaceCache(builder.graph, builder.pool)
        if circuit is not None:   # one symbolic analysis per structure
            self.cache.share_symbolic(circuit)
        self.cache.build_lazy(self.T)
        self.ad = _pulsim._NativeCircuitBuilderAdapter(builder,
                                                       self.cache, None)
        self._run_native = _pulsim.run_ped_native_builder
        # the kernel diode-mode guard, as simulate's dsed runs set it
        from ._dsed_dispatch import MODE_GUARD, _shadow_h_e
        self._guard = ({"mode_guard_h_e": _shadow_h_e(builder, switch_fn, self.T)}
                       if MODE_GUARD and _nd else {})
        m0 = switch_fn(0.0)
        try:
            self.ad.set_mask(m0)
            n = self.ad.n_state
            # names of the state rows: structural, so once per structure
            # and section mask for a Circuit (an extraction otherwise)
            key = (None if circuit is None
                   else (circuit.structure_hash(), str(m0)))
            hit = _LABELS.get(key) if key is not None else None
            if hit is None:
                hit = _labels(builder, self.cache, m0, self.comps)
                if key is not None:
                    if len(_LABELS) > 256:
                        _LABELS.clear()
                    _LABELS[key] = hit
            self.labels = list(hit[0])     # copies: the cache is shared
            self.label_devices = [list(d) for d in hit[1]]
        except (RuntimeError, NotImplementedError) as e:
            raise _unsup(
                "state_space",
                "the exact stepper cannot extract this circuit's "
                f"state space ({str(e).splitlines()[0]}).") from e
        if n == 0:
            raise _err(
                "the circuit has no capacitors or inductors, so it "
                "has no periodic state: its solution is algebraic at "
                "every instant.")
        self.n = n
        self.dynamic = bool(self.ad.has_dynamic_sources)
        self._A = {}
        self.n_runs = 0
        self.n_steps = 0
        # the kernel period map (GIL released for the run, M and the
        # integrals); DC sources only, a sine b(t) takes the old path
        self._map = (None if self.dynamic
                     else getattr(_pulsim, "dsed_period_map", None))
        self._orbit = (None if self._map is None
                       else getattr(_pulsim, "dsed_periodic_orbit", None))
        self.n_python_callbacks = 0
        self.n_nogil_runs = 0

    # -- per-mask data ---------------------------------------------------
    def A(self, mask):
        key = str(mask)
        a = self._A.get(key)
        if a is None:
            self.ad.set_mask(mask)
            if self.ad.n_constraints():
                # the period map has no Jacobian of the mode-entry projection,
                # and K x = k gives a Floquet multiplier of exactly 1
                raise _unsup(
                    "dependent_states",
                    "a mode of the period has dependent states (a capacitor "
                    "loop or an inductor cut-set); its monodromy is not "
                    "derived. Add a series resistance, or use simulate().")
            if self.ad.gauge_nodes:
                # its boundary diodes' predicates and node rows read the island's
                # centre, a piecewise-affine function of the state (DECISIONS F16)
                raise _unsup(
                    "floating_node",
                    f"mode {mask} of the period has a gauge island (nodes with no path "
                    "to ground behind OFF ideal diodes); the period map of such a mode "
                    "is not derived. Give the diodes one g_off > 0, or use simulate().")
            a = np.asarray(self.ad.A_matrix(), dtype=float)
            self._A[key] = a
        return a

    def f(self, mask, t, x):
        self.ad.set_mask(mask)
        return np.asarray(self.ad.rhs(t, x), dtype=float)

    # -- the map -----------------------------------------------------------
    def run(self, x, sf=None, observables=None):
        x = np.asarray(x, dtype=float).copy()
        if sf is None and self._map is not None:
            return self._run_map(x, observables)
        sf = self.sf if sf is None else sf
        self.n_runs += 1
        try:
            r = self._run_native(
                self.ad, sf, x, self.T, rtol=1e-11, atol=1e-14,
                dt_init=self.T * 1e-6, dt_max=self.T, store_every=1,
                enable_event_projection=False, diode_law_rel=0.0, **self._guard)
        except RuntimeError as e:
            raise _conv(f"a period run failed: {e}") from e
        times = np.asarray(r["times"], dtype=float)
        states = np.asarray(r["states"], dtype=float)
        self.n_steps += int(r["n_accept"])
        events, bounds = [], [0.0]
        log = list(r["event_log"])
        if log:
            seg_masks = [log[0]["old_mask"]]
        else:
            row = np.asarray(r["switch_states"])[0]
            m = self._SSM(self.n_sw)
            for i, bit in enumerate(row):
                m.set(i, bool(bit))
            seg_masks = [m]
        for e in log:
            k = int(np.argmin(np.abs(times - e["t"])))
            events.append(dict(t=float(e["t"]), name=str(e["name"]),
                               type=int(e["predicate_type"]),
                               old=e["old_mask"], new=e["new_mask"],
                               x=states[k].copy()))
            bounds.append(float(e["t"]))
            seg_masks.append(e["new_mask"])
        bounds.append(self.T)
        return _Traj(x0=x, x_end=states[-1].copy(), seg_masks=seg_masks,
                     bounds=bounds, events=events,
                     scale=np.abs(states).max(axis=0), n_steps=int(
                         r["n_accept"]))

    def _run_map(self, x, spec):
        """One period on the kernel map: x(T), the events, M and, for
        ``spec`` (a ``_period_kpis.Spec``), the period integrals."""
        self.n_runs += 1
        try:
            d = self._map(
                self.ad, self.sf, x, self.T,
                spec.obs if spec is not None else [],
                spec.pairs if spec is not None else [], True, 1e-11, 1e-14,
                float(self._guard.get("mode_guard_h_e", 0.0)))
        except RuntimeError as e:
            if isinstance(e, (NotImplementedError, RecursionError)) or \
                    type(e).__name__ == "_CxxCancelled":
                raise       # a stub, a bug or a cancellation: not a non-convergence
            raise _conv(f"a period run failed: {e}") from e
        self.n_steps += int(d["n_accept"])
        self.n_python_callbacks += int(d["python_callbacks"])
        self.n_nogil_runs += bool(d["nogil"])
        return self._traj(x, d)

    def _traj(self, x, d):
        """A :class:`_Traj` from a kernel period dict."""
        log = list(d["events"])
        seg_masks = [log[0]["old_mask"] if log else d["first_mask"]]
        events, bounds = [], [0.0]
        for e in log:
            events.append(dict(t=float(e["t"]), name=str(e["name"]),
                               type=int(e["predicate_type"]),
                               old=e["old_mask"], new=e["new_mask"],
                               x=np.asarray(e["x"], dtype=float)))
            bounds.append(float(e["t"]))
            seg_masks.append(e["new_mask"])
        bounds.append(self.T)
        M = d["monodromy"]
        return _Traj(x0=x, x_end=np.asarray(d["x_end"], dtype=float),
                     seg_masks=seg_masks, bounds=bounds, events=events,
                     scale=np.asarray(d["scale"], dtype=float),
                     n_steps=int(d["n_accept"]),
                     M=None if M is None else np.asarray(M, dtype=float),
                     grazing=str(d["grazing"]), native=d)

    # -- events --------------------------------------------------------
    def _diode(self, name):
        m = _BRANCH_RE.search(name)
        if m:
            bid = int(m.group(1))
            for c in self.comps:
                if c["branch_id"] == bid and c["kind"] == "diode":
                    return c
        raise _err(
            f"event {name!r} is a state event whose predicate the "
            "solver cannot read, so its saltation matrix cannot be "
            "formed.")

    def _g(self, ad, ev, t, x):
        c = self._diode(ev["name"])
        a, k = (int(v) for v in c["nodes"])
        p = c["params"]
        if ev["type"] == _DIODE_OFF and p.get("branch_form"):
            # an ON branch-form diode turns off on its solved current
            var = int(self.builder.pool.branch_var_id_for_switch(
                c["branch_id"], self.builder.graph))
            ad.set_mask(ev["old"])
            return float(ad.node_pair_voltage(var, -1, t, x))
        V_f, V_th = float(p.get("V_f", 0.0)), float(p["V_th"])
        thr = V_f if ev["type"] == _DIODE_OFF else (
            V_th if V_f == 0.0 else max(V_th, V_f))
        ad.set_mask(ev["old"])
        return float(ad.node_pair_voltage(a, k, t, x)) - thr

    def _grad_g(self, ev):
        t, x = ev["t"], ev["x"]
        g0 = self._g(self.ad, ev, t, x)
        grad = np.empty(self.n)
        for j in range(self.n):
            xj = x.copy()
            xj[j] += 1.0           # affine in x: exact up to rounding
            grad[j] = self._g(self.ad, ev, t, xj) - g0
        g_t = 0.0
        if self.dynamic:
            dt = self.T * 1e-6
            g_t = (self._g(self.ad, ev, t + dt, x)
                   - self._g(self.ad, ev, t - dt, x)) / (2 * dt)
        return g0, grad, g_t

    def _saltation_terms(self, ev):
        g0, grad, g_t = self._grad_g(ev)
        fm = self.f(ev["old"], ev["t"], ev["x"])
        fp = self.f(ev["new"], ev["t"], ev["x"])
        den = float(grad @ fm) + g_t
        if abs(den) <= 1e-12 * (np.linalg.norm(grad)
                                 * np.linalg.norm(fm) + abs(g_t)):
            raise _conv(
                f"grazing event: {ev['name']} at t = "
                f"{ev['t'] / self.T:.12g} T is tangent to its switching "
                "surface (grad(g).f = 0), where the period map is not "
                "differentiable.")
        return g0, grad, den, fm, fp

    def pattern(self, traj):
        # The stepper brackets each event to max(4u|t|, 1e-12 h); a Newton
        # step on the instant moved the DCM turn-off by 3e-22 s (none on
        # the boost), so the located instant is reported as it is.
        return [(ev["name"], ev["t"] / self.T) for ev in traj.events]

    # -- monodromy (augmented with inputs) ----------------------------
    def jacobian(self, traj, inputs=()):
        """``[[M, B], [0, I]]`` for the augmented state ``(x, u)``."""
        if not inputs and traj.native is not None:
            # the kernel's product of the same propagators and saltations
            if traj.M is None:
                raise _conv(traj.grazing or "the period map returned no M")
            return traj.M.copy()
        n, m = self.n, len(inputs)
        J = np.eye(n + m)
        for k, mask in enumerate(traj.seg_masks):
            if k > 0:
                J = self._event_jump(traj.events[k - 1], inputs) @ J
            h = traj.bounds[k + 1] - traj.bounds[k]
            E, G = _phi_gamma(self.A(mask), h)
            P = np.eye(n + m)
            P[:n, :n] = E
            for i, inp in enumerate(inputs):
                beta = inp.dbdu(mask, traj.bounds[k])
                if beta is not None:
                    P[:n, n + i] = G @ beta
            J = P @ J
        return J

    def _event_jump(self, ev, inputs):
        n, m = self.n, len(inputs)
        S = np.eye(n + m)
        if ev["type"] in (_DIODE_ON, _DIODE_OFF):
            g0, grad, den, fm, fp = self._saltation_terms(ev)
            gtil = np.zeros(n + m)
            gtil[:n] = grad
            for i, inp in enumerate(inputs):
                gtil[n + i] = inp.dgdu(ev)
            S[:n, :] += np.outer(fp - fm, gtil) / den
        else:
            for i, inp in enumerate(inputs):
                dtau = inp.dtau(ev)
                if dtau:
                    fm = self.f(ev["old"], ev["t"], ev["x"])
                    fp = self.f(ev["new"], ev["t"], ev["x"])
                    S[:n, n + i] += (fm - fp) * dtau
        return S

    # -- diagnostics ---------------------------------------------------
    def name_states(self, v, scale=None):
        v = np.abs(np.asarray(v))
        if scale is not None and np.all(scale > 0):
            v = v / scale       # compare in units of each state's swing
        idx = [i for i in np.argsort(-v) if v[i] >= 0.1 * v.max()]
        parts = []
        for i in idx:
            dev = self.label_devices[i]
            parts.append(self.labels[i]
                         + (f" [{', '.join(dev)}]" if dev else ""))
        return ", ".join(parts)

    def output_row(self, name, mask0):
        """``(C row, node)`` for an output sampled at the section."""
        if name in self.labels:
            row = np.zeros(self.n)
            row[self.labels.index(name)] = 1.0
            return row, None
        if f"i({name})" in self.labels:
            row = np.zeros(self.n)
            row[self.labels.index(f"i({name})")] = 1.0
            return row, None
        try:
            node = int(self.builder.node_id_of(name))
        except Exception:  # noqa: BLE001 — not a node either
            node = None
        if node is None or node < 0:
            raise _err(
                f"output {name!r} is not a state label ({self.labels}), "
                "an inductor or a node name.")
        self.ad.set_mask(mask0)
        z = np.zeros(self.n)
        v0 = float(self.ad.node_pair_voltage(node, -1, 0.0, z))
        row = np.empty(self.n)
        for j in range(self.n):
            e = z.copy()
            e[j] = 1.0
            row[j] = float(self.ad.node_pair_voltage(node, -1, 0.0, e)) - v0
        return row, node

    def sampled_model(self, res, inputs, outputs):
        traj = self.orbit_traj
        objs = [self._input(spec, traj) for spec in inputs]
        try:
            J = self.jacobian(traj, objs)
        finally:
            for o in objs:
                o.close()
        n = self.n
        C = np.zeros((len(outputs), n))
        D = np.zeros((len(outputs), len(objs)))
        for r, name in enumerate(outputs):
            C[r], node = self.output_row(name, traj.seg_masks[0])
            if node is not None:
                for i, o in enumerate(objs):
                    D[r, i] = o.dydu(node, traj)
        return SampledModel(A=J[:n, :n].copy(), B=J[:n, n:].copy(), C=C,
                            D=D, inputs=list(inputs),
                            outputs=list(outputs), period=self.T)

    def _input(self, spec, traj):
        kind, name = spec
        if kind == "duty":
            return _DutyInput(self, name)
        if kind == "source":
            return _SourceInput(self, name, traj)
        raise _err(f"input kind {kind!r}: use 'duty' or 'source'.")


class _DutyInput:
    """Trailing-edge duty of one controlled switch."""

    def __init__(self, s, name):
        self.s = s
        self.bit = int(s.builder.switch_index_of(name))
        self.name = name

    def dbdu(self, mask, t):
        return None

    def dgdu(self, ev):
        return 0.0

    def dtau(self, ev):
        if ev["type"] == 0 and ev["old"].get(self.bit) \
                and not ev["new"].get(self.bit):
            return self.s.T
        return 0.0

    def dydu(self, node, traj):
        return 0.0

    def close(self):
        pass


class _SourceInput:
    """Value of one DC voltage source (b and the recovery are affine
    in it: differences against a second extraction are exact)."""

    def __init__(self, s, name, traj):
        from . import PwlStateSpaceCache
        from . import _pulsim
        self.s = s
        c = [c for c in s.comps if c["name"] == name]
        if not c or c[0]["kind"] != "voltage_source":
            raise _err(f"input source {name!r} is not a DC voltage "
                       "source of this circuit.")
        self.name = name
        self.V = float(c[0]["params"]["V"])
        self.dV = max(1.0, abs(self.V))
        self._b, self._g, self._y = {}, {}, {}
        b = s.builder
        b.set_value(f"{name}.V", self.V + self.dV)
        try:
            cache = PwlStateSpaceCache(b.graph, b.pool)
            cache.build_lazy(s.T)
            ad = _pulsim._NativeCircuitBuilderAdapter(b, cache, None)
            for k, mask in enumerate(traj.seg_masks):
                t = traj.bounds[k]
                ad.set_mask(mask)
                b2 = np.asarray(ad.b_vector(t), dtype=float)
                s.ad.set_mask(mask)
                b1 = np.asarray(s.ad.b_vector(t), dtype=float)
                self._b[(str(mask), t)] = (b2 - b1) / self.dV
            for ev in traj.events:
                if ev["type"] in (_DIODE_ON, _DIODE_OFF):
                    self._g[id(ev)] = (s._g(ad, ev, ev["t"], ev["x"])
                                       - s._g(s.ad, ev, ev["t"], ev["x"])
                                       ) / self.dV
            self._ad2 = ad
            self._mask0 = traj.seg_masks[0]
            self._x0 = traj.x0
            self._ymemo = {}
            for c2 in s.comps:
                for node in c2["nodes"]:
                    node = int(node)
                    if node >= 0 and node not in self._ymemo:
                        ad.set_mask(self._mask0)
                        s.ad.set_mask(self._mask0)
                        self._ymemo[node] = (
                            float(ad.node_pair_voltage(node, -1, 0.0,
                                                       self._x0))
                            - float(s.ad.node_pair_voltage(
                                node, -1, 0.0, self._x0))) / self.dV
        finally:
            b.set_value(f"{name}.V", self.V)

    def dbdu(self, mask, t):
        return self._b[(str(mask), t)]

    def dgdu(self, ev):
        return self._g.get(id(ev), 0.0)

    def dtau(self, ev):
        return 0.0

    def dydu(self, node, traj):
        return self._ymemo.get(node, 0.0)

    def close(self):
        self._ad2 = None


# ----------------------------------------------------------------------
# Newton
# ----------------------------------------------------------------------

def _refuse_dependent_states(s, x):
    """A singular I - M on a period through a constrained mode (a capacitor loop or an
    inductor cut-set: K x = k gives a Floquet multiplier of exactly 1) is that mode, refused by
    name (`_Solver.A` raises it) rather than reported as a non-isolated orbit."""
    for mask in s.run(x).seg_masks:
        s.A(mask)


def _kernel_orbit(s, x, rtol, max_period_runs, n_relax, spec):
    """:func:`periodic_steady_state`'s Newton loop as one kernel call
    (``dsed_periodic_orbit``): the same iteration, counters and typed
    outcomes, the messages formatted here."""
    d = s._orbit(
        s.ad, s.sf, x, s.T, spec.obs if spec is not None else [],
        spec.pairs if spec is not None else [], float(rtol),
        int(max_period_runs), int(n_relax), 1e-11, 1e-14,
        float(s._guard.get("mode_guard_h_e", 0.0)))
    s.n_runs = int(d["n_period_runs"])
    s.n_steps = int(d["n_engine_steps"])
    s.n_python_callbacks += int(d["python_callbacks"])
    s.n_nogil_runs += s.n_runs if d["nogil"] else 0
    history = [float(h) for h in d["history"]]
    patterns = [list(p) for p in d["patterns"]]
    st = d["status"]
    scale = np.asarray(d["scale"], dtype=float)
    tail = (f"Residual history max|P(x)-x|: {[f'{h:.3e}' for h in history]}; "
            f"last pattern: {[tuple(p) for p in d['last_pattern']]}; ")
    mu_last = np.asarray(d["last_mu"])
    if st == "budget":
        extra = (" (no run left for the verification period)"
                 if d["verify_budget"] else "")
        raise _conv(
            f"no periodic orbit found within max_period_runs="
            f"{max_period_runs}{extra}. {tail}multipliers of the last "
            f"monodromy: {mu_last}.")
    if st == "no_progress":
        raise _conv(
            "Newton made no progress after three rounds of "
            f"{n_relax} relaxation periods. {tail}multipliers: {mu_last}.")
    if st == "singular":
        _refuse_dependent_states(s, x)
        raise _conv(
            "I - M is singular: a Floquet multiplier equals 1, so "
            "the orbit is not isolated (a floating capacitor, an "
            "inductor loop with no resistance, an integrator with "
            "no path to its input). States of the marginal "
            f"direction: {s.name_states(d['marginal_direction'], scale)}.")
    if st == "marginal":
        raise _conv(
            f"the orbit is not isolated: Floquet multiplier "
            f"{complex(d['marginal_mu']):.12g} "
            "lies on the unit circle, so neighbouring solutions "
            "never decay to it (a lossless loop or an undamped "
            "integrator). States of the marginal direction: "
            f"{s.name_states(d['marginal_direction'], scale)}.")
    if st == "noise_floor":
        mu_max = float(np.abs(mu_last).max())
        raise _conv(
            f"the orbit error estimate |(I - M)^-1 G| = "
            f"{float(d['orbit_error_estimate']):.3e} stopped decreasing "
            f"above the requested rtol={rtol:g}: the period map's "
            f"rounding, amplified by 1/(1 - |mu|) (max|mu| = "
            f"{mu_max:.9g}), is above the tolerance. Loosen rtol.")
    if st == "grazing":
        raise _conv(str(d["message"]))
    if st == "run_failed":
        raise _conv(f"a period run failed: {d['message']}")
    if st == "irreproducible":
        raise _conv(
            f"the verification period moved the orbit by {d['residual']:.3e} "
            f"(the last Newton residual was {history[-1]:.3e}): the "
            "map is not reproducible between runs.")
    if st != "converged":
        raise RuntimeError(f"dsed_periodic_orbit: unknown status {st!r}")
    x0 = np.asarray(d["x0"], dtype=float)
    period = d["period"]
    traj = s._traj(x0, period)
    return (x0, np.asarray(d["monodromy"], dtype=float),
            np.asarray(d["multipliers"]), traj, history, patterns, period,
            float(d["residual"]), float(d["orbit_error_estimate"]))


def _classify(mu):
    if abs(mu.imag) > 1e-12 * max(1.0, abs(mu)):
        return "complex pair (Neimark-Sacker)"
    return "flip (period-doubling)" if mu.real < 0 else "fold"


def _pss_refusal(builder, period, switch_fn=None, engine="exact",
                 dt=None, options=None, closed_loops=None,
                 step_observer=None, controller_period=None, control=None):
    """The ``UnsupportedError`` :func:`periodic_steady_state` would raise
    for this circuit and schedule before its first run (its
    applicability checks), or ``None``."""
    from ._refusal import UnsupportedError
    try:
        if engine in ("exact", "dsed"):
            from ._control_pss import (
                check_hidden_controller_state, normalize_control_args,
            )
            b_res, _circ = _from_circuit(builder)
            switch_fn, closed_loops, step_observer, controller_period = \
                normalize_control_args(
                    b_res, switch_fn=switch_fn, closed_loops=closed_loops,
                    step_observer=step_observer,
                    controller_period=controller_period, control=control)
            check_hidden_controller_state(
                switch_fn=switch_fn, closed_loops=closed_loops,
                step_observer=step_observer,
                refuse_closed_loop_fn=None if (closed_loops or step_observer)
                else _refuse_closed_loop, period=float(period))
            if closed_loops or step_observer is not None:
                _ClosedLoopExactMap(
                    builder, float(period), switch_fn, closed_loops,
                    step_observer, controller_period)
            else:
                _Solver(builder, float(period), switch_fn)
        else:
            from ._transient_shooting import TransientMap
            TransientMap(builder, float(period), switch_fn, engine, dt,
                         options, closed_loops=closed_loops,
                         step_observer=step_observer,
                         controller_period=controller_period, control=control)
    except UnsupportedError as e:
        return e
    return None


def periodic_steady_state_supported(builder, period, switch_fn=None, *,
                                    engine="exact", dt=None, options=None,
                                    closed_loops=None, step_observer=None,
                                    controller_period=None, control=None):
    """``(True, "")`` when :func:`periodic_steady_state` can solve this
    circuit with this schedule on ``engine``, else ``(False, reason)``
    with the message of the ``UnsupportedError`` it would raise. Runs
    the same checks, and no period; a configuration error (a bad period,
    a schedule that is not T-periodic) still raises."""
    e = _pss_refusal(builder, period, switch_fn, engine, dt, options,
                     closed_loops=closed_loops, step_observer=step_observer,
                     controller_period=controller_period, control=control)
    return (True, "") if e is None else (False, str(e))


class _ClosedLoopExactMap:
    """One period of the exact stepper coupled to compiled control graphs."""

    loop = "fd-broyden"
    engine = "exact"

    def __init__(self, builder, T, switch_fn, closed_loops, step_observer,
                 controller_period):
        from ._control_plan import compose_control
        from ._control_pss import (
            ControlGraphStateMapper, _divides, active_graph_ids,
            active_sink_sources,
        )
        PwlStateSpaceCache = _pkg.PwlStateSpaceCache
        _pulsim = _pkg._pulsim

        builder, circuit = _from_circuit(builder)
        self.builder = builder
        self._orig_builder = builder if circuit is None else circuit
        self.T = float(T)
        self.comps = list(builder.components())
        self.user_sf = switch_fn
        self.user_loops = closed_loops
        self.user_obs = step_observer
        self.controller_period = controller_period

        plan = compose_control(
            builder, closed_loops, step_observer, controller_period,
            switch_fn, resume=False, snapshot=None)
        active_graphs = active_graph_ids(plan)
        active_sinks = active_sink_sources(plan)
        _refuse_graph_driven(builder, active_sinks=active_sinks)
        _check_circuit(builder, self.T, self.comps)

        plan_dsed = plan.for_variable_step("dsed")
        if plan_dsed.every_step:
            raise _unsup(
                "step_observer",
                "a step_observer without a Rate or controller_period has no "
                "discrete cadence on engine='exact'; give the control graph "
                "a Rate(period) or pass controller_period=.")
        ticks = list(plan_dsed.ticks)
        offsets = list(plan_dsed.tick_offsets) or [0.0] * len(ticks)
        for (_fn, p_tick), off in zip(ticks, offsets):
            if not _divides(float(p_tick), self.T):
                raise _unsup(
                    "period",
                    f"controller rate period {float(p_tick)!r} s does not "
                    f"divide shooting period={self.T!r} s.")
            if not (0.0 <= float(off) < float(p_tick)):
                raise _err(
                    f"controller offset {float(off)!r} must lie in "
                    f"[0, {float(p_tick)!r}).")

        n_sw = builder.graph.num_switches
        _n, _nd, controlled = _pulsim._switch_census(builder.graph,
                                                      builder.pool)
        sf = plan_dsed.switch_fn
        if sf is None:
            if len(controlled):
                raise _err(
                    f"the circuit has {len(controlled)} controlled "
                    "switch(es) and no switch_fn: there is no gate "
                    "schedule to be periodic in.")
            sf = _ConstSchedule(n_sw)
        _check_schedule(sf, self.T, active_graphs=active_graphs)
        self.sf = sf
        self.n_sw = n_sw

        self.cache = PwlStateSpaceCache(builder.graph, builder.pool)
        if circuit is not None:
            self.cache.share_symbolic(circuit)
        self.cache.build_lazy(self.T)
        self.ad = _pulsim._NativeCircuitBuilderAdapter(
            builder, self.cache, plan_dsed.b_extra_fn)
        self._run_native = _pulsim.run_ped_native_builder
        from ._dsed_dispatch import MODE_GUARD, _shadow_h_e
        self._guard = (
            {"mode_guard_h_e": _shadow_h_e(builder, sf, self.T)}
            if MODE_GUARD and _nd else {})

        m0 = sf(0.0)
        try:
            self.ad.set_mask(m0)
            n_circ = self.ad.n_state
            key = (None if circuit is None
                   else (circuit.structure_hash(), str(m0)))
            hit = _LABELS.get(key) if key is not None else None
            if hit is None:
                hit = _labels(builder, self.cache, m0, self.comps)
                if key is not None:
                    if len(_LABELS) > 256:
                        _LABELS.clear()
                    _LABELS[key] = hit
            circ_labels = list(hit[0])
            circ_devs = [list(d) for d in hit[1]]
        except (RuntimeError, NotImplementedError) as e:
            raise _unsup(
                "state_space",
                "the exact stepper cannot extract this circuit's "
                f"state space ({str(e).splitlines()[0]}).") from e
        if n_circ == 0:
            raise _err(
                "the circuit has no capacitors or inductors, so it "
                "has no periodic state: its solution is algebraic at "
                "every instant.")

        self.mapper = ControlGraphStateMapper(plan.graphs, self.T)
        self.n_circuit = n_circ
        self.n_ctrl = self.mapper.n_ctrl
        self.n = self.n_circuit + self.n_ctrl
        self.labels = [*circ_labels, *self.mapper.labels]
        self.label_devices = [*circ_devs, *self.mapper.devices]
        self.ctrl_labels = list(self.mapper.labels)

        self._tick_kw = ({
            "tick_fns": [f for f, _p in ticks],
            "tick_periods": [float(p) for _f, p in ticks],
            "tick_offsets": [float(o) for o in offsets],
            "tick_monitors": [
                bool(getattr(f, "_pulsim_monitor", False)) for f, _p in ticks
            ],
        } if ticks else {})

        dyn = bool(self.ad.has_dynamic_sources)
        self.fd_rel = 1e-5 if dyn else 1e-6
        run_noise = 1e-11 if dyn else 1e-14
        self.marginal = max(1e-6, 100.0 * run_noise / self.fd_rel)
        self.n_runs = self.n_steps = 0
        self.n_jacobians = self.n_broyden = 0

    def initial_x0(self) -> np.ndarray:
        return np.concatenate([
            np.zeros(self.n_circuit, dtype=float),
            self.mapper.initial_state(),
        ])

    def run(self, x):
        x = np.asarray(x, dtype=float)
        x_circ = x[:self.n_circuit].copy()
        x_ctrl = x[self.n_circuit:].copy()
        self.mapper.seed(x_ctrl)
        self.n_runs += 1
        try:
            r = self._run_native(
                self.ad, self.sf, x_circ, self.T, rtol=1e-11, atol=1e-14,
                dt_init=self.T * 1e-6, dt_max=self.T, store_every=1,
                enable_event_projection=False, diode_law_rel=0.0,
                event_log=True, **self._tick_kw, **self._guard)
        except RuntimeError as e:
            if isinstance(e, (NotImplementedError, RecursionError)) or \
                    type(e).__name__ == "_CxxCancelled":
                raise       # a stub, a bug or a cancellation: not a non-convergence
            raise _conv(f"a period run failed: {e}") from e
        states = np.asarray(r["states"], dtype=float)
        self.n_steps += int(r["n_accept"])
        x_circ_end = states[-1].copy()
        sc_circ = np.abs(states).max(axis=0)
        if self.n_ctrl > 0:
            x_ctrl_end = self.mapper.read()
            x_end = np.concatenate([x_circ_end, x_ctrl_end])
            ref_sc = (float(sc_circ.max())
                      if sc_circ.size and float(sc_circ.max()) > 0 else 1.0)
            sc_ctrl = np.maximum(
                np.maximum(np.abs(x_ctrl), np.abs(x_ctrl_end)),
                1e-3 * ref_sc)
            sc = np.concatenate([sc_circ, sc_ctrl])
        else:
            x_end = x_circ_end
            sc = sc_circ
        return x_end, sc, r

    def name_states(self, v, scale=None):
        return _Solver.name_states(self, v, scale)

    def sampled_model(self, res, inputs, outputs):
        raise _unsup(
            "sampled_model",
            "sampled_model() is not supported with closed-loop "
            "controllers (open-loop exact shooting only).",
            kind="closed_loop",
        )


def _solve_closed_loop_exact(builder, period, switch_fn, closed_loops,
                             step_observer, controller_period, start_from,
                             max_period_runs, n_relax, rtol, sensitivities):
    if sensitivities is not None:
        raise _unsup(
            "sensitivities",
            "orbit sensitivities are not supported with closed-loop "
            "controllers (open-loop exact shooting only).")
    m = _ClosedLoopExactMap(
        builder, float(period), switch_fn, closed_loops, step_observer,
        controller_period)
    n = m.n
    if start_from is None:
        x = m.initial_x0()
    elif isinstance(start_from, PeriodicSteadyStateResult):
        x = np.asarray(start_from.x0, dtype=float).copy()
    else:
        x = np.asarray(start_from, dtype=float).reshape(-1).copy()
    if x.shape != (n,):
        raise _err(f"start_from has {x.size} entries; the state has {n} "
                   f"({m.labels}).")

    from ._control_state import suppress_sweep_points
    from ._transient_shooting import solve

    solved = False   # any failure (KeyboardInterrupt too) restores the caller's controller state
    try:
        x0, M, mu, history, _full, residual, vrun, err_est, reached_rtol = solve(
            m, x, rtol=rtol, max_period_runs=max_period_runs, n_relax=n_relax)
        solved = True
    finally:
        if not solved:
            m.mapper.restore_original()

    # Seed the converged controller initial state cleanly
    x_ctrl_star = x0[m.n_circuit:].copy()
    m.mapper.seed(x_ctrl_star)

    def orbit():
        from . import simulate as _simulate
        with suppress_sweep_points():
            m.mapper.seed(x_ctrl_star)
            return _simulate(
                m._orig_builder, t_end=m.T, dt=m.T, engine="dsed",
                switch_fn=m.user_sf, closed_loops=m.user_loops,
                step_observer=m.user_obs,
                controller_period=m.controller_period,
                initial_state=x0[:m.n_circuit], rtol=1e-11, atol=1e-14)

    unstable = [(i, complex(v), _classify(v)) for i, v in enumerate(mu)
                if abs(v) >= 1.0]
    pattern = [(str(ev["name"]), float(ev["t"]) / m.T)
               for ev in vrun.get("event_log", ())]
    return PeriodicSteadyStateResult(
        x0=x0, state_labels=list(m.labels), _orbit=orbit, monodromy=M,
        multipliers=mu, stable=not unstable, unstable_multipliers=unstable,
        pattern=pattern, residual=residual, residual_history=history,
        pattern_history=[], n_period_runs=m.n_runs, n_engine_steps=m.n_steps,
        period=m.T, _ctx=m, orbit_error_estimate=err_est,
        controller_state=x_ctrl_star, controller_labels=list(m.ctrl_labels),
        reached_rtol=reached_rtol)


def _warn_relaxed(engine, rtol, res) -> None:
    """The default closure was relaxed (``engine='trbdf2'``): say so once,
    at the caller's line."""
    import warnings
    from .c_block import _outside_package
    warnings.warn(
        f"periodic_steady_state(engine={engine!r}): the closure asked for, "
        f"rtol={rtol:g}, stalled on the period map's event-location noise; "
        f"the orbit was accepted at rtol={res.reached_rtol:g} (orbit error "
        f"estimate {res.orbit_error_estimate:.3g}, in result.reached_rtol "
        f"and result.orbit_error_estimate). To hold rtol={rtol:g}, pass it "
        "explicitly (an explicit rtol is never relaxed: it raises "
        "ConvergenceError instead), or use engine='exact'.",
        RuntimeWarning, stacklevel=_outside_package())


def periodic_steady_state(builder, *, period: float, switch_fn=None,
                          start_from=None, max_period_runs: int = 60,
                          n_relax: int = 5,
                          rtol: float | None = None,
                          sensitivities=None,
                          engine: str = "exact",
                          dt: float | None = None,
                          options: dict | None = None,
                          closed_loops=None,
                          step_observer=None,
                          controller_period: float | None = None,
                          control=None,
                          _observables=None,
                          _python_loop: bool = False) -> PeriodicSteadyStateResult:
    """Periodic steady state of a switching circuit by Newton shooting
    on the true state, on the ``dsed`` exact stepper.

    Parameters
    ----------
    builder
        The circuit (linear R, L, C, switches, PWL diodes, DC and sine
        sources): a :class:`CircuitBuilder` or a :class:`pulsim.Circuit`
        (its derivations by ``with_params`` share one symbolic analysis).
        Anything else is refused by name.
    period
        ``T``. Every gate schedule and waveform source (sine, pulse
        and table current sources included) must be periodic in it
        (their own periods divide it); one that is not is refused.
    switch_fn
        A gate schedule that can name its edges: ``make_pwm_switch_fn``
        & co., ``NativePwm2Switch``, ``NativeMultiMaskPwm`` or a
        callable with ``next_edge_after(t)``. Omit only for a circuit
        without controlled switches.
    start_from
        Initial guess for the state at the section: a vector in
        ``state_labels`` order or a previous result. Default zero.
    max_period_runs
        Budget of one-period runs; exceeding it raises with the
        residual history, the last pattern and the last multipliers.
    n_relax
        Periods of plain transient taken when no backtracking step is
        accepted (at most three such rounds).
    rtol
        Scaled-norm tolerance on the ORBIT ERROR: stop when every
        ``|G_i| <= rtol (scale_i + |x_i|)`` AND every component of the
        error estimate ``(I - M)^-1 G`` (the next Newton correction)
        meets the same bound; ``scale_i`` is the largest ``|x_i(t)|``
        seen over the period runs. With a slow mode the state error is
        about ``|G| / (1 - |mu|)``, not ``|G|``; the estimate is
        ``orbit_error_estimate``. When rounding of the period map,
        amplified by ``1 / (1 - |mu|)``, keeps the estimate above the
        tolerance, ``ConvergenceError`` says so. Default (``None``):
        ``1e-9``. On ``engine='trbdf2'``, when ``rtol`` is not passed,
        if the estimate stalls at
        the period map's event-location noise floor within ``100x`` of
        ``1e-9``, the closure relaxes tenfold (at most twice, to
        ``1e-7``), the reached closure is recorded in ``reached_rtol``
        and a ``RuntimeWarning`` names both closures; an ``rtol`` passed
        explicitly (``1e-9`` included) is never relaxed.

    sensitivities
        Parameter names (``"<component>.<field>"``: ``R``, ``L``, ``C``,
        ``V`` of linear elements and DC sources, ``"<switch>.duty"`` of a
        trailing-edge PWM). Sets ``dx0`` = ``(I - M)^-1 dP/dp`` and
        ``sensitivity`` (orbit KPI gradients through ``kpi``) at the
        cost of one more period run; see ``pulsim.sensitivity``.

    engine
        ``'exact'`` (also ``'dsed'``; default): the exact stepper, ``M``
        from its propagators and saltation matrices. ``'pwl'`` (the fixed
        trapezoidal engine, ``dt`` required, ``T/dt`` an integer, a gate
        edge at ``t = 0``) or ``'trbdf2'`` (variable step): the orbit of
        THAT engine's own transient, ``M`` by finite differences with
        Broyden updates; ``sensitivities`` are refused there.
    dt, options
        The step and further ``simulate`` keywords of the period runs on
        ``'pwl'`` / ``'trbdf2'``.

    The section is ``t = 0``: for the zero-phase built-in PWM helpers
    that is the rising gate edge.
    """
    if not (period > 0 and math.isfinite(period)):
        raise _err(f"period must be a positive finite number, got "
                   f"{period!r}")
    relax = rtol is None   # only the default closure may be relaxed (trbdf2)
    rtol = _RTOL if rtol is None else float(rtol)
    from ._control_pss import (
        check_hidden_controller_state, normalize_control_args,
    )
    b_res, _circ = _from_circuit(builder)
    switch_fn, closed_loops, step_observer, controller_period = \
        normalize_control_args(
            b_res, switch_fn=switch_fn, closed_loops=closed_loops,
            step_observer=step_observer, controller_period=controller_period,
            control=control)
    has_ctrl = bool(closed_loops) or step_observer is not None
    check_hidden_controller_state(
        switch_fn=switch_fn, closed_loops=closed_loops,
        step_observer=step_observer,
        refuse_closed_loop_fn=None if has_ctrl else _refuse_closed_loop,
        period=float(period))
    if engine not in ("exact", "dsed"):
        if engine not in ("pwl", "trbdf2"):
            raise _err(f"engine must be 'exact', 'dsed', 'pwl' or "
                       f"'trbdf2', got {engine!r}")
        from ._transient_shooting import periodic_steady_state_on
        res = periodic_steady_state_on(
            builder, period=float(period), switch_fn=switch_fn,
            engine=engine, dt=dt, options=options, start_from=start_from,
            max_period_runs=max_period_runs, n_relax=n_relax, rtol=rtol,
            relax=relax,
            sensitivities=sensitivities, closed_loops=closed_loops,
            step_observer=step_observer, controller_period=controller_period)
        if res.reached_rtol != rtol:
            _warn_relaxed(engine, rtol, res)
        return res
    if dt is not None or options:
        raise _err("dt and options set the period runs of engine='pwl' / "
                   "'trbdf2'; the exact stepper takes neither.")
    if has_ctrl:
        return _solve_closed_loop_exact(
            builder, period, switch_fn, closed_loops, step_observer,
            controller_period, start_from, max_period_runs, n_relax, rtol,
            sensitivities)
    s = _Solver(builder, period, switch_fn)
    n = s.n
    if start_from is None:
        x = np.zeros(n)
    elif isinstance(start_from, PeriodicSteadyStateResult):
        x = np.asarray(start_from.x0, dtype=float).copy()
    else:
        x = np.asarray(start_from, dtype=float).reshape(-1).copy()
    if x.shape != (n,):
        raise _err(f"start_from has {x.size} entries; the state has {n} "
                   f"({s.labels}).")
    s.loop = "python"
    if s._orbit is not None and not _python_loop:
        # the whole Newton loop in the kernel, GIL released (DECISIONS 19)
        s.loop = "kernel"
        x0, M, mu, traj, history, patterns, period, residual, err_est = \
            _kernel_orbit(s, x, rtol, max_period_runs, n_relax, _observables)
        return _result(builder, s, x0, M, mu, traj, history, patterns,
                       period, residual, sensitivities, err_est=err_est,
                       rtol=rtol)

    scale = np.zeros(n)

    def norm(traj):
        nonlocal scale
        scale = np.maximum(scale, traj.scale)
        G = traj.x_end - traj.x0
        den = rtol * (scale + np.abs(traj.x0))
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(G == 0.0, 0.0, np.abs(G) / np.where(
                den > 0, den, 1e-300))
        return float(q.max())

    history: list = []
    patterns: list = []
    last = {"pattern": None, "mu": None}

    def budget(extra=""):
        if s.n_runs >= max_period_runs:
            raise _conv(
                f"no periodic orbit found within max_period_runs="
                f"{max_period_runs}{extra}. Residual history "
                f"max|P(x)-x|: {[f'{h:.3e}' for h in history]}; last "
                f"pattern: {last['pattern']}; multipliers of the last "
                f"monodromy: {last['mu']}.")

    traj = s.run(x)
    relax_rounds = 0
    # the estimate a FULL step (lambda = 1) from r <= 1 started at; -1: none
    polished = -1.0
    err_est = float("nan")
    while True:
        r = norm(traj)
        history.append(float(np.abs(traj.x_end - traj.x0).max()))
        patterns.append([ev["name"] for ev in traj.events])
        M = s.jacobian(traj)
        mu = np.linalg.eigvals(M)
        last["mu"] = mu
        last["pattern"] = [(ev["name"], ev["t"] / s.T)
                           for ev in traj.events]
        IM = np.eye(n) - M
        U, sig, Vt = np.linalg.svd(IM)
        singular = sig[-1] <= 1e-10 * max(1.0, sig[0])
        G = traj.x_end - traj.x0
        if r <= 1.0:
            # A small residual is not a small state error: with a slow
            # mode (|mu| -> 1) the error is about residual/(1 - |mu|).
            # The error estimate is the next Newton correction
            # (I - M)^-1 G; stop when IT is within tolerance. A marginal
            # orbit is left to the multiplier check below the loop.
            if singular:
                err_est = float("nan")
                break
            corr = np.abs(np.linalg.solve(IM, G)) + _rounding_floor(IM, scale)
            est = _scaled(corr, traj.x0, scale, rtol)
            err_est = float(corr.max())
            if est <= 1.0:
                break
            # a full Newton step whose correction did not halve is the
            # map's rounding over (1 - |mu|) (NaN fails `<=`)
            if polished >= 0.0 and not est <= 0.5 * polished:
                raise _conv(
                    f"the orbit error estimate |(I - M)^-1 G| = "
                    f"{err_est:.3e} stopped decreasing above the requested "
                    f"rtol={rtol:g} ({est:.3g} times it): the period map's "
                    f"rounding, amplified by 1/(1 - |mu|) (max|mu| = "
                    f"{float(np.abs(mu).max()):.9g}), is above the "
                    "tolerance. Loosen rtol.")
            polished = est
        else:
            polished = -1.0
        if singular:
            _refuse_dependent_states(s, traj.x0)
            raise _conv(
                "I - M is singular: a Floquet multiplier equals 1, so "
                "the orbit is not isolated (a floating capacitor, an "
                "inductor loop with no resistance, an integrator with "
                "no path to its input). States of the marginal "
                f"direction: {s.name_states(Vt[-1], scale)}.")
        delta = np.linalg.solve(IM, G)    # (M - I) delta = -G
        accepted = False
        lam = 1.0
        for _ in range(_N_LAMBDA):
            budget()
            tt = s.run(traj.x0 + lam * delta)
            r_new = norm(tt)
            if r_new <= (1.0 - _ARMIJO * lam) * norm(traj) or (
                    r <= 1.0 and r_new <= 1.0):
                if lam < 1.0:   # damped: contracts by ~(1 - lam)
                    polished = -1.0
                traj = tt
                accepted = True
                break
            lam *= 0.5
        if accepted:
            continue
        relax_rounds += 1
        if relax_rounds > 3:
            raise _conv(
                "Newton made no progress after three rounds of "
                f"{n_relax} relaxation periods. Residual history "
                f"max|P(x)-x|: {[f'{h:.3e}' for h in history]}; last "
                f"pattern: {last['pattern']}; multipliers: {last['mu']}.")
        polished = -1.0
        for _ in range(n_relax):
            budget()
            traj = s.run(traj.x_end)

    # ---- the orbit ----
    x0 = traj.x0.copy()
    M = s.jacobian(traj)
    mu = np.linalg.eigvals(M)
    lam_, vec = np.linalg.eig(M)
    for i, m_ in enumerate(lam_):
        if abs(abs(m_) - 1.0) < _MARGINAL:
            raise _conv(
                f"the orbit is not isolated: Floquet multiplier {m_:.12g} "
                "lies on the unit circle, so neighbouring solutions "
                "never decay to it (a lossless loop or an undamped "
                "integrator). States of the marginal direction: "
                f"{s.name_states(vec[:, i], scale)}.")
    budget(" (no run left for the verification period)")
    from . import simulate as _simulate

    def orbit():
        return _simulate(builder, t_end=s.T, dt=s.T, engine="dsed",
                         switch_fn=s.sf, initial_state=x0, rtol=1e-11,
                         atol=1e-14)
    period = None
    if s._map is not None:
        # the verification period IS a kernel period, carrying the
        # caller's integrals; the waveforms are simulated on demand
        vt = s.run(x0, observables=_observables)
        x_back, period = vt.x_end, vt.native
    else:
        orbit = orbit()
        s.n_runs += 1
        s.n_steps += int(getattr(orbit, "n_accept", 0))
        x_back = np.asarray(orbit.states_reduced[-1], dtype=float)
    residual = float(np.abs(x_back - x0).max())
    if not residual <= 1e3 * max(history[-1], rtol * float(
            (scale + np.abs(x0)).max())):
        raise _conv(
            f"the verification period moved the orbit by {residual:.3e} "
            f"(the last Newton residual was {history[-1]:.3e}): the "
            "map is not reproducible between runs.")
    return _result(builder, s, x0, M, mu, traj, history, patterns, period,
                   residual, sensitivities, orbit, err_est, rtol=rtol)


def _result(builder, s, x0, M, mu, traj, history, patterns, period,
            residual, sensitivities, orbit=None, err_est=float("nan"),
            rtol: float = _RTOL):
    if orbit is None:
        from . import simulate as _simulate

        def orbit():
            return _simulate(builder, t_end=s.T, dt=s.T, engine="dsed",
                             switch_fn=s.sf, initial_state=x0, rtol=1e-11,
                             atol=1e-14)
    unstable = [(i, complex(m_), _classify(m_)) for i, m_ in
                enumerate(mu) if abs(m_) >= 1.0]
    res = PeriodicSteadyStateResult(
        x0=x0, state_labels=list(s.labels), _orbit=orbit, monodromy=M,
        multipliers=mu, stable=not unstable,
        unstable_multipliers=unstable, pattern=s.pattern(traj),
        residual=residual, residual_history=history,
        pattern_history=patterns, n_period_runs=s.n_runs, n_engine_steps=s.n_steps,
        period=s.T, _ctx=s, _period=period, orbit_error_estimate=err_est,
        reached_rtol=float(rtol))
    s.orbit_traj = traj
    if sensitivities is not None:
        from .sensitivity import orbit_sensitivities
        orbit_sensitivities(res, s, sensitivities)
    return res
