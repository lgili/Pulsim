"""Pulsim — thermal Foster networks + electro-thermal co-simulation.

Junction-temperature tracking for power devices, in two flavours:

1. **Post-processing** — given a power-dissipation trace P(t) and a
   Foster ``Z_th(t)`` model (a sum of exponentials), compute the
   junction-temperature rise ``ΔT_j(t)`` by direct convolution.
   Useful when you already have an electrical-only simulation result
   and want a quick thermal characterisation:

       T_j_trace = p.compute_temperature(times, p_loss_trace, stages,
                                            T_amb_C=25.0)

2. **Live co-simulation** — embed the Foster network as ordinary
   v2 R/C devices in the same `CircuitBuilder` as the electrical
   circuit, and inject the instantaneous power dissipation via a
   `step_observer` + `b_extra_fn` pair. Junction temperature is
   then just another node voltage you can read at each step:

       p.add_foster_network(builder, stages,
                              junction_node="T_j",
                              ambient_node="T_amb",
                              T_amb_C=25.0)
       observer, b_extra = p.make_thermal_observer(
           builder, mosfet_branch=q1_branch,
           junction_node="T_j", T_amb_C=25.0)

The Foster RC ladder is the standard SPICE-compatible representation
of a device's transient thermal impedance ``Z_th(t)``. Each stage
has a thermal resistance ``R_th_i [K/W]`` and a time constant
``τ_i = R_th_i · C_th_i [s]``. The corresponding ``Z_th(t)`` is

    Z_th(t) = Σ R_th_i · (1 − exp(−t / τ_i))

For unit conversion convenience this module uses the standard
"temperature = voltage" / "power = current" analogy:
  * R_th [K/W] → resistance [Ω]
  * C_th [J/K] → capacitance [F]
  * T [°C]   → node voltage [V]
  * P [W]    → injected current [A]

…so the existing v2 transient solver runs the thermal network with
no special handling.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import numpy as np

from . import _diode_state, _probes
from . import _result_views as _views
from . import losses as _losses


__all__ = [
    "FosterStage",
    "CauerStage",
    "fit_foster_from_zth",
    "predict_zth_curve",
    "compute_temperature",
    "add_foster_network",
    "add_cauer_thermal_network",
    "make_thermal_observer",
    "ThermalLimitMonitor",
    "device_thermal_summary",
    # Shared heatsink — N devices coupled through one sink (P1).
    "HeatsinkDevice",
    "SharedHeatsink",
    "shared_heatsink_steady_state",
    "add_shared_heatsink",
    "make_heatsink_observer",
    # Temperature-dependent loss + electro-thermal feedback (P2).
    "TempCoLoss",
    "electrothermal_steady_state",
    "make_electrothermal_heatsink_observer",
    # Heatsink + TIM sizing helpers (P5).
    "TIM_CATALOG",
    "tim_resistance",
    "convection_coefficient",
    "convection_resistance",
]


# =============================================================================
# Foster-stage dataclass
# =============================================================================

@dataclass
class FosterStage:
    """One Foster pole: a parallel R_th // C_th block.

    Time constant ``τ = R_th · C_th`` is the more intuitive parameter
    when fitting from a Z_th(t) datasheet curve, so both are stored.
    """
    R_th_K_per_W: float       # thermal resistance, K/W
    tau_s: float              # time constant, s

    @property
    def C_th_J_per_K(self) -> float:
        return self.tau_s / max(self.R_th_K_per_W, 1e-30)


# =============================================================================
# Foster fitting + prediction
# =============================================================================

def predict_zth_curve(t: np.ndarray,
                          stages) -> np.ndarray:
    """Predict ``Z_th(t)`` from a list of FosterStage.

    Sum-of-exponentials:
        Z_th(t) = Σ R_th_i · (1 − exp(−t / τ_i))
    """
    t = np.asarray(t, dtype=float)
    z = np.zeros_like(t)
    for s in stages:
        z += s.R_th_K_per_W * (1.0 - np.exp(-t / s.tau_s))
    return z


def fit_foster_from_zth(t_samples,
                            zth_samples,
                            n_stages: int = 3,
                            tau_init=None,
                            n_iter: int = 30,
                            ) -> list:
    """Fit a Foster network to a measured / datasheet Z_th(t) curve.

    Uses alternating optimization:
      1. Fix τ, solve for R via linear least-squares (the inner
         problem is linear once τ is known).
      2. For each pole, take a small log-step in τ that reduces the
         squared residual (numerical gradient).
      3. Repeat `n_iter` times.

    This gives a much better fit than a single lstsq with fixed τ —
    typically converges to ≤ 1 % max error after ~20 iterations on
    smooth datasheet curves.

    Parameters
    ----------
    t_samples
        Times (s) of the Z_th measurements. Must be strictly positive.
    zth_samples
        Z_th values (K/W) at those times.
    n_stages
        Number of Foster stages.
    tau_init
        Optional list of initial time constants. Defaults to log-
        spaced from `t_samples.min()` to `t_samples.max()`.
    n_iter
        Number of alternating fit iterations. Set to 0 to get the
        single-shot lstsq result (fast but less accurate).

    Returns
    -------
    list[FosterStage]
        The fitted Foster ladder.
    """
    t = np.asarray(t_samples, dtype=float)
    z = np.asarray(zth_samples, dtype=float)
    if t.shape != z.shape:
        raise ValueError(
            "t_samples and zth_samples must have the same shape")

    if tau_init is None:
        tau_init = np.geomspace(t.min(), t.max(), n_stages)
    taus = np.asarray(tau_init, dtype=float)
    if len(taus) != n_stages:
        raise ValueError("tau_init must have length n_stages")

    def solve_R_for_tau(taus_arr):
        A = 1.0 - np.exp(-np.outer(t, 1.0 / taus_arr))
        R, *_ = np.linalg.lstsq(A, z, rcond=None)
        return np.maximum(R, 0.0)

    def residual(taus_arr, R_arr):
        z_model = (1.0 - np.exp(-np.outer(t, 1.0 / taus_arr))) @ R_arr
        return float(np.sum((z - z_model)**2))

    R_th = solve_R_for_tau(taus)
    err = residual(taus, R_th)

    # Coordinate descent on log(τ_k) — perturb each pole by ±step in
    # log-space and keep whichever reduces the residual.
    step = 0.3  # log-space step (≈ ×1.35)
    for _ in range(n_iter):
        improved = False
        for k in range(n_stages):
            for sign in (+1.0, -1.0):
                taus_try = taus.copy()
                taus_try[k] *= math.exp(sign * step)
                R_try = solve_R_for_tau(taus_try)
                err_try = residual(taus_try, R_try)
                if err_try < err * 0.999:
                    taus = taus_try
                    R_th = R_try
                    err = err_try
                    improved = True
                    break
        if not improved:
            step *= 0.5
            if step < 1e-4:
                break

    return [FosterStage(R_th_K_per_W=float(r), tau_s=float(tau))
              for r, tau in zip(R_th, taus)]


# =============================================================================
# Post-processing convolution
# =============================================================================

def compute_temperature(t: np.ndarray,
                            p_loss: np.ndarray,
                            stages,
                            T_amb_C: float = 25.0,
                            *,
                            should_continue=None,
                            piecewise_linear: bool = False) -> np.ndarray:
    """Convolve P(t) with Z_th(t) to get ΔT_j(t), then add T_amb.

    Uses the standard Foster decomposition: for each pole
    (R_th, τ), the per-step update is the discrete-time IIR
    ``T_i[n+1] = α_i · T_i[n] + R_th · (1 − α_i) · P[n+1]`` with
    α_i = exp(−dt / τ_i), then T_j = Σ T_i. Assumes a uniform dt
    inferred from `t` — for non-uniform sampling, interpolate first.

    Cancellation
    ------------
    When ``should_continue`` is non-``None``, it is invoked every
    1000 samples (or every 1 % of the trace, whichever is more
    frequent). Returning ``False`` raises :class:`pulsim.Cancelled`
    with ``where='compute_temperature'`` so a GUI's cancel button
    can preempt a long convolution within ~1 ms on a 100 kHz / 10 s
    trace. A callback that raises propagates. GUI Cancel button:
    ``should_continue=lambda: not cancel.is_set()`` with
    ``cancel = threading.Event()``.

    ``piecewise_linear=True``: no resample. Each pole is advanced over
    each step ``[t[n-1], t[n]]`` (any spacing, repeated instants
    included) EXACTLY for the power line from ``p[n-1]`` to ``p[n]``,
    ``T_i(h) = α T_i(0) + R_th (c − α a − (c − a) τ (1 − α) / h)``
    (``a``, ``c`` the line's ends): the time-weighted reading of the
    trace (the stats module's piecewise-linear waveform). One value
    per input sample.
    """
    t = np.asarray(t, dtype=float)
    p = np.asarray(p_loss, dtype=float)
    bad = ("t and p_loss must have the same shape" if t.shape != p.shape
           else "need at least 2 samples" if len(t) < 2
           else "t must be non-decreasing"
           if piecewise_linear and np.any(np.diff(t) < 0) else None)
    if bad:
        raise ValueError(bad)
    if piecewise_linear:
        return _foster_piecewise_linear(t, p, stages, T_amb_C, should_continue)
    # The IIR below advances on a FIXED dt. A variable-step trace
    # (engine='auto') has none — its spacing swings by orders of
    # magnitude between event clusters and smooth strides, so
    # t[1]-t[0] would set the whole thermal integration from
    # whatever the first step happened to be. Resample first
    # (no-op on a fixed grid).
    from ._result_views import grid_is_uniform, resample_uniform
    if not grid_is_uniform(t):
        t, p, dt = resample_uniform(t, p)
    else:
        dt = float(t[1] - t[0])
    # Per-pole IIR state.
    state = np.zeros(len(stages))
    T_out = np.zeros_like(p)
    # Cancellation cadence: min(1000, 1% of trace).
    check_interval = max(1, min(1000, len(p) // 100))
    for n in range(len(p)):
        if should_continue is not None and n % check_interval == 0:
            if not should_continue():
                from . import Cancelled as _Cancelled
                raise _Cancelled("compute_temperature",
                                  point_index=n)
        delta = 0.0
        for i, s in enumerate(stages):
            # n = 0 is the start (at ambient): heating P[0] there put
            # the trace one sample ahead of t (1.90 K at t = 0 for 20 W
            # into 1 K/W, tau = 1 s, dt = 0.1 s).
            if n > 0:
                alpha = math.exp(-dt / s.tau_s)
                state[i] = alpha * state[i] + \
                              s.R_th_K_per_W * (1.0 - alpha) * p[n]
            delta += state[i]
        T_out[n] = T_amb_C + delta
    return T_out


def _foster_piecewise_linear(t, p, stages, T_amb_C, should_continue):
    """compute_temperature(piecewise_linear=True): the exact response of
    each Foster pole to the piecewise-linear power through the samples."""
    h = np.diff(t)   # non-decreasing: compute_temperature checked it
    out = np.full(t.shape, 0.0)
    a, c = p[:-1], p[1:]
    for s in stages:
        x = h / s.tau_s
        alpha = np.exp(-x)
        # tau (1 - alpha) / h, -> 1 as h -> 0 (a repeated instant: no change)
        ratio = np.ones_like(x)
        nz = x > 0
        ratio[nz] = -np.expm1(-x[nz]) / x[nz]
        drive = s.R_th_K_per_W * (c - alpha * a - (c - a) * ratio)
        T = 0.0
        Ts = np.empty(t.shape)
        Ts[0] = 0.0
        check = max(1, min(1000, h.size // 100))
        for n in range(h.size):
            if should_continue is not None and n % check == 0 and not should_continue():
                from . import Cancelled as _Cancelled
                raise _Cancelled("compute_temperature", point_index=n)
            T = alpha[n] * T + drive[n]
            Ts[n + 1] = T
        out += Ts
    return T_amb_C + out


# =============================================================================
# Foster network as an embedded sub-circuit
# =============================================================================

@dataclass
class CauerStage:
    """One stage of a Cauer (physical) thermal ladder.

    Cauer parametrisation gives the per-layer R_th and C_th
    directly — these are the values you'd extract from a finite-
    element thermal simulation of the device's material stack,
    or from a Cauer fit of measured Z_th(t).

    Foster parametrisation (used by :class:`FosterStage`) uses
    R_th + τ instead, fitted from the impedance spectrum without
    physical interpretation per stage.

    Topologically both parametrisations feed into the same ladder
    (R between consecutive nodes, C from each node to ambient) —
    only the numerical values differ. Use whichever your data
    source provides; conversions are well-defined but not always
    elementary.
    """
    R_th_K_per_W: float
    C_th_J_per_K: float


def _thermal_nodes(builder, *names) -> None:
    """Declare a thermal network's nodes thermal (add-immutable-circuit-ir
    9.4): an electrical pin on one of them is refused at ``build()``, a
    floating network is a thermal-domain preflight finding, and a probe
    reports degC. Only a pulsim ``CircuitBuilder`` takes the tag (a
    subsystem proxy or a test double gets the names as before)."""
    from ._pulsim import CircuitBuilder
    if isinstance(builder, CircuitBuilder):
        for n in names:
            if n not in ("gnd", "GND", "0"):
                builder.node(n, "thermal")


def add_cauer_thermal_network(builder,
                                    stages,
                                    *,
                                    junction_node: str = "T_j",
                                    ambient_node: str = "T_amb",
                                    T_amb_C: float = 25.0,
                                    name_prefix: str = "Th") -> None:
    """Embed a Cauer RC ladder using direct (R, C) parameters.

    R between consecutive nodes, C from each node to ambient (a
    Foster network, :func:`add_foster_network`, puts each C across its
    own R instead). Takes :class:`CauerStage` (R + C). Convenient when
    the user has material-stack thermal values rather than
    impedance-fit values.

    Example
    -------
    ::

        stages = [
            p.CauerStage(R_th_K_per_W=0.05, C_th_J_per_K=0.001),
            p.CauerStage(R_th_K_per_W=0.10, C_th_J_per_K=0.010),
            p.CauerStage(R_th_K_per_W=0.20, C_th_J_per_K=0.100),
        ]
        p.add_cauer_thermal_network(b, stages,
            junction_node="T_j", T_amb_C=25.0)
    """
    n = len(stages)
    if n == 0:
        raise ValueError(
            "add_cauer_thermal_network: at least one stage required")
    builder.add_voltage_source(f"{name_prefix}_amb",
                                  ambient_node, "gnd",
                                  float(T_amb_C))
    prev = ambient_node
    for k, s in enumerate(stages):
        if k == n - 1:
            curr = junction_node
        else:
            curr = f"{name_prefix}_stage_{k}"
        builder.add_resistor(f"{name_prefix}_R{k}",
                                prev, curr,
                                float(s.R_th_K_per_W))
        builder.add_capacitor(f"{name_prefix}_C{k}",
                                  curr, ambient_node,
                                  float(s.C_th_J_per_K))
        prev = curr
    # after the devices, so the node order (every index) is as before
    _thermal_nodes(builder, ambient_node, junction_node,
                   *(f"{name_prefix}_stage_{k}" for k in range(n - 1)))


class ThermalLimitMonitor:
    """Halts a simulation when junction temperature exceeds a limit.

    Designed to plug into ``simulate(should_continue=...)``. The
    monitor reads the node voltage at ``junction_node_idx`` from a
    Python step_observer that the user passes alongside; the monitor
    itself just remembers whether the limit was tripped and reports
    via :meth:`should_continue`.

    Example
    -------
    ::

        mon = p.ThermalLimitMonitor(T_limit_C=150.0)

        def observe(t, x):
            T_j = x[junction_node_idx]
            mon.update(t, T_j)

        res = p.simulate(b, t_end=10.0, dt=1e-4,
                            step_observer=observe,
                            should_continue=mon.should_continue)
        if mon.tripped:
            print(f"Thermal trip at t={mon.trip_time:.3f}s, "
                  f"T_j={mon.trip_temperature:.1f} °C")

    Attributes
    ----------
    T_limit_C
        Trip threshold (°C — matches the absolute-temperature
        convention used by :func:`add_foster_network` and
        :func:`add_cauer_thermal_network`).
    tripped
        True once the monitor saw ``T_j > T_limit_C``.
    trip_time
        Wall-clock simulation time at which the trip occurred.
    trip_temperature
        ``T_j`` value at the trip moment.
    peak_temperature
        Highest ``T_j`` observed across the run.
    """

    def __init__(self, *, T_limit_C: float, hysteresis_C: float = 0.0):
        self.T_limit_C = float(T_limit_C)
        self.hysteresis_C = float(hysteresis_C)
        self.tripped = False
        self.trip_time = float("nan")
        self.trip_temperature = float("nan")
        self.peak_temperature = -float("inf")
        self._last_time = 0.0

    def update(self, t: float, T_j: float) -> None:
        """Feed one (t, T_j) sample. Sets ``tripped`` when
        T_j > T_limit_C (or stays tripped while T_j > T_limit_C −
        hysteresis_C when ``hysteresis_C > 0``)."""
        T = float(T_j)
        if T > self.peak_temperature:
            self.peak_temperature = T
        self._last_time = float(t)
        if self.tripped:
            # Latch — only reset when below limit minus hysteresis.
            if T < self.T_limit_C - self.hysteresis_C:
                self.tripped = False
        else:
            if T > self.T_limit_C:
                self.tripped = True
                self.trip_time = float(t)
                self.trip_temperature = T

    def should_continue(self) -> bool:
        """Returns False once the limit was tripped — meant to
        be passed to ``simulate(should_continue=mon.should_continue)``.
        """
        return not self.tripped


def add_foster_network(builder,
                          stages,
                          *,
                          junction_node: str = "T_j",
                          ambient_node: str = "T_amb",
                          T_amb_C: float = 25.0,
                          name_prefix: str = "Th") -> None:
    """Embed a Foster RC ladder into an existing CircuitBuilder.

    Adds, in order:
      * A DC voltage source from `ambient_node` to gnd at value
        `T_amb_C` (so node voltage = absolute temperature in °C).
      * For each Foster stage, a parallel R_th // C_th block in
        cascade between `ambient_node` and `junction_node`. Each
        stage's intermediate node is named
        ``"{name_prefix}_stage_{k}"``.

    Power injection: at runtime, push a current of magnitude P_loss
    [A as W] into `junction_node` via `b_extra_fn` (see
    :func:`make_thermal_observer`).

    Notes
    -----
    The Foster ladder is *physically* a series of R-parallel-C
    blocks between the heat source and ambient. The implementation
    here uses voltage-source units (V ↔ °C) and current-source units
    (A ↔ W), which means R values are in K/W and C values in J/K —
    numerically identical to ohms and farads from the solver's POV.
    """
    n = len(stages)
    if n == 0:
        raise ValueError("at least one Foster stage required")
    # Ambient reference.
    builder.add_voltage_source(f"{name_prefix}_amb",
                                  ambient_node, "gnd", float(T_amb_C))
    # Build the cascade: ambient → stage_0 → stage_1 → … → junction.
    # Each stage is R || C between consecutive nodes.
    prev = ambient_node
    for k, s in enumerate(stages):
        if k == n - 1:
            curr = junction_node
        else:
            curr = f"{name_prefix}_stage_{k}"
        builder.add_resistor(f"{name_prefix}_R{k}",
                                prev, curr,
                                float(s.R_th_K_per_W))
        # Across its own R (Foster). To ambient it was a Cauer ladder:
        # 10 W into (0.05, 1e-4), (0.3, 5e-3), (0.8, 0.5) read 0.016 K
        # at 1 ms against the Foster 1.06 K.
        builder.add_capacitor(f"{name_prefix}_C{k}",
                                  curr, prev,
                                  float(s.C_th_J_per_K))
        prev = curr
    # after the devices, so the node order (every index) is as before
    _thermal_nodes(builder, ambient_node, junction_node,
                   *(f"{name_prefix}_stage_{k}" for k in range(n - 1)))


def make_thermal_observer(builder,
                              *,
                              junction_node: str,
                              power_fn,
                              ambient_node: str = "T_amb",
                              T_amb_C: float = 25.0):
    """Return a ``(step_observer, b_extra_fn)`` pair that drives the
    embedded thermal network from runtime power dissipation.

    Parameters
    ----------
    builder
        The CircuitBuilder that ALREADY has the Foster network added
        via :func:`add_foster_network`.
    junction_node
        Name of the junction node (same name passed to
        :func:`add_foster_network`).
    power_fn
        Callable ``power_fn(t, x) -> P_W`` returning the
        instantaneous power dissipation. Typical implementation:
        ``lambda t, x: (x[i_idx]**2) * R_DS_ON_value`` for a MOSFET.
    ambient_node
        Same name passed to :func:`add_foster_network`.
    T_amb_C
        Same value passed to :func:`add_foster_network`. Used to
        compute T_j = T_amb_C + ΔT.

    Returns
    -------
    (step_observer, b_extra_fn)
        Both should be passed to ``simulate(...)``. The observer
        captures the latest computed P_loss in a closure; the
        b_extra_fn reads that closure to inject the current at each
        step.
    """
    state_size = builder.pool.state_size(builder.graph)
    j_idx = builder.node_id_of(junction_node)

    latest = {"P": 0.0}

    def step_observer(t, x):
        latest["P"] = float(power_fn(t, x))

    def b_extra_fn(t):
        out = [0.0] * state_size
        # Inject the current at the junction node — current source
        # of value P (W) entering the node from outside the network.
        # Convention: positive entry in `b` adds to the right-hand
        # side of node-`i`'s KCL row; for a current source flowing
        # INTO node i we add +I to b[i]. The kernel's residual is
        # J·x + b = 0, so adding +I to b[i] means node i sees an
        # external current of −I being injected; we want +I (power
        # heats the junction → raises its voltage), so set b[i] = −I.
        out[j_idx] = -latest["P"]
        return out

    def read_T_j(x) -> float:
        """Convenience: read T_j (°C) from a state vector."""
        return float(x[j_idx])

    # Attach the reader as an attribute on the observer for ergonomic
    # access during post-processing.
    step_observer.read_T_j = read_T_j  # type: ignore[attr-defined]

    return step_observer, b_extra_fn


# =============================================================================
# Post-hoc convenience: per-device P(t) → T_j(t) pipeline
# =============================================================================
#
# The result-walk primitives (states_as_array, node_voltage_trace,
# evaluate_switch_mask_trace) are shared with :mod:`pulsim.losses` via
# :mod:`pulsim._result_views`.


def _step_mid(start, end) -> np.ndarray:
    """Per step, the midpoint of the line from ``start[k]`` to ``end[k + 1]``."""
    return 0.5 * (np.asarray(start, dtype=float)[:-1] + np.asarray(end, dtype=float)[1:])


def _offset_slope_mid(i_start, i_end, spec) -> np.ndarray:
    """``_step_mid`` for ``V_f0·|i| + r_on·i²`` of a current line: the
    value whose Simpson weight gives the step the exact integral (the
    ``|i|`` term's own where the line crosses zero, as ``pl_integral_abs``)."""
    V_f0, r_on = _losses._conduction_model_coeffs(spec)
    i_s, i_e = np.asarray(i_start, dtype=float)[:-1], np.asarray(i_end, dtype=float)[1:]
    a, c, m = np.abs(i_s), np.abs(i_e), 0.5 * (i_s + i_e)
    cross = i_s * i_e < 0
    mean_abs = np.where(cross, (a * a + c * c) / np.where(cross, 2.0 * (a + c), 1.0), 0.5 * (a + c))
    return V_f0 * (6.0 * mean_abs - a - c) / 4.0 + r_on * m * m


def _with_step_starts(times: np.ndarray, p: np.ndarray,
                      p_start: np.ndarray, p_mid: "np.ndarray | None" = None):
    """``(times, p)`` with the step-start power inserted wherever it
    differs from the stored sample (the right limit of an
    ``engine='dsed'`` event, see ``_result_views.step_start_states``),
    a hair (1e-6 of the step) after the sample.

    So T_j sees the same per-step power waveform that ``P_cond_avg``
    integrates. From the stored samples alone (the left limits), T_j
    on a DSED boost disagreed with ``R_th · P_cond_avg`` by up to 2 %
    (D1 CCM ratio 0.980, Q1 1.010); pwl and trbdf2 store no right
    limits, so they are returned unchanged.

    ``p_mid`` (one per step): the power at the step's midpoint when it is
    the product of two per-step lines (``v·i``, ``g·v²``), which
    ``P_cond_avg`` integrates exactly (``pl_integral_product``). A point is
    inserted mid-step whose value makes the piecewise-linear step's
    integral that exact one (Simpson: ``4·m/3 − (a + c)/6``); the line
    through the ends alone overstated a boost switch's ``g·v²`` across a
    one-line on-time by 0.22 % on the output-rule grid (F-2-4)."""
    t = np.asarray(times, dtype=float)
    p = np.asarray(p, dtype=float)
    p_start = np.asarray(p_start, dtype=float)
    if t.size < 2 or p_start.shape != p.shape:
        return t, p
    h = np.diff(t)
    st = (p_start[:-1] != p[:-1]) & (h > 0)
    idx = np.nonzero(st)[0]
    t_ins, p_ins, at = t[idx] + 1e-6 * h[idx], p_start[idx], idx + 1
    if p_mid is not None:
        k = np.nonzero(h > 0)[0]
        t0 = t[k] + np.where(st[k], 1e-6 * h[k], 0.0)
        m = (4.0 / 3.0) * np.asarray(p_mid, dtype=float)[k] - (p_start[k] + p[k + 1]) / 6.0
        # np.insert orders equal indices as given: the step start before its midpoint
        t_ins, p_ins = np.r_[t_ins, 0.5 * (t0 + t[k + 1])], np.r_[p_ins, m]
        at = np.r_[at, k + 1]
    if at.size == 0:
        return t, p
    return np.insert(t, at, t_ins), np.insert(p, at, p_ins)


# The kinds device_thermal_summary reconstructs a P_cond(t) for.
_THERMAL_KINDS = frozenset((
    "resistor", "inductor", "switch", "diode", "shockley_diode",
    "mosfet_level1", "igbt_level1", "nonlinear_diode", "lauritzen_diode",
    "nonlinear_capacitor"))


def device_thermal_summary(
    builder,
    result,
    *,
    thermal_specs,
    T_ambient_C: float = 25.0,
    switch_fn=None,
    switch_specs=None,
    diode_specs=None,
    core_loss_specs=None,
    conduction_specs=None,
    t_from=None,
    t_to=None,
):
    """End-to-end ``per-device P(t) → T_j(t)`` glue.

    .. note::
       Switch and diode states are read from the mask the solver
       stamped for every sample (``result.switch_states``) — exact for
       closed-loop (PI / PFC / FOC) controllers too, with no
       ``switch_fn`` call. Only a result built without that record
       re-evaluates ``switch_fn`` post-hoc (with a warning): fine for
       stateless PWM, but a stateful controller has since converged;
       there, wrap it in :class:`pulsim.SwitchMaskRecorder` and pass
       that to both :func:`pulsim.simulate` and this call.

    When a device appears in ``conduction_specs`` (``{name|bid:
    {"V_f0"/"V_ce0": …, "r_on"/"r_ce": …}}``) its conduction power trace
    uses the datasheet offset+slope model ``V_f0·|i| + r_on·i²`` instead
    of the pure-resistive ``v²·g`` reconstruction — more accurate for
    IGBTs and diodes whose forward-voltage offset dominates at low
    current, so the resulting ``T_j`` is correspondingly more faithful.

    Walks every R / inductor / switch / diode branch the user
    supplied a thermal model for, reconstructs the per-step
    conduction power ``P_cond(t)``, layers the PSIM-style
    switching-loss average ``P_sw_avg`` on top (constant — the
    thermal time constants are orders of magnitude longer than the
    nanosecond switching event, so smearing the impulse is the
    standard convention), and convolves the result with the Foster
    network via :func:`compute_temperature`.

    Parameters
    ----------
    builder, result
        The populated :class:`CircuitBuilder` and the
        :class:`SimulationResult` it produced.
    thermal_specs : mapping
        Per-device Foster network. Keys are branch *names*
        (preferred) or numeric branch ids. Values are mappings
        with::

            {"stages":      list[FosterStage],   # required
             "T_ambient_C": float}               # optional, defaults
                                                 # to the top-level
                                                 # ``T_ambient_C``
    T_ambient_C : float, default 25.0
        Fallback ambient temperature when a device spec omits its
        own.
    switch_fn, switch_specs, diode_specs, core_loss_specs
        Forwarded into the loss-reconstruction phase — same shapes
        and semantics as :func:`pulsim.device_loss_summary`.
        ``switch_fn`` is required only when a switch entry is listed
        in ``thermal_specs`` and the result carries no stamped-mask
        record.
    t_from, t_to : float, optional
        Window in seconds for the reported averages and peaks
        (``P_*_avg``, ``T_j_avg``, ``T_j_peak``), default the whole
        run; same rules as :func:`pulsim.device_loss_summary`. The
        Foster network still runs from the start of the run, so the
        junction state inside the window is the physical one, and
        ``T_j_trace`` keeps covering the whole run. The constant
        switching / core offset added to the power is the WINDOW's
        ``P_sw_avg + P_core_avg`` (the steady-state value, not one
        inflated by start-up events), applied from ``t = 0``. On a
        100 kHz buck (5 ms, ``t_from=3e-3``, one 50 us Foster stage)
        ``T_j_avg`` matched ``T_ambient + R_th · P_total_avg`` to
        1e-3 K on ``engine='pwl'`` and ``'trbdf2'``, and to 8e-3 K on
        ``'dsed'``.

    Returns
    -------
    list of dict
        One entry per thermally-modelled device in branch-id
        order. Each carries::

            {"branch_id": int, "kind": str, "name": str,
             "P_cond_avg": float, "P_sw_avg": float,
             "P_core_avg": float, "P_total_avg": float,
             "T_j_trace": np.ndarray,  # °C (see below)
             "T_j_avg": float, "T_j_peak": float,
             "T_ambient_C": float,
             "R_th_total": float,      # sum of Foster R_th [K/W]
             "t_window_start": float, "t_window_end": float}  # [s]

    ``T_j_trace`` is the IIR output on :func:`compute_temperature`'s
    grid: ``result.times`` on a fixed grid (``engine='pwl'``), a
    uniform resample of it on a variable-step one (``'trbdf2'`` /
    ``'auto'``). On ``engine='dsed'`` (``result.engine_used``), whose
    step-start power is inserted after each event (and, where the power
    is a product of per-step lines — ``v·i``, ``g·v²``, the offset-slope
    model — a mid-step point that gives each step that product's exact
    integral, the one ``P_cond_avg`` takes), it is sampled back
    at ``result.times`` (one value per sample) for every device, and
    ``T_j_avg`` / ``T_j_peak`` are read on the uniform internal grid,
    so the average is over time. On a variable grid that average is
    only as good as the linear resample of the power: against the
    exact single-stage identity
    ``mean ΔT = R·P_avg − τ·ΔT_end / T_span`` it measured −0.50 K of a
    182 K rise (DSED boost, R_th 1000 K/W, τ 0.1 ms, 2 ms), +0.83 K on
    ``'auto'`` and −0.002 K on the fixed grid. A seeded, unsolved row 0 has no defined
    switched-branch power: the network starts at the first solved
    sample, and a trace on ``result.times`` reads ``T_ambient_C`` at
    the dropped row; ``t_window_start`` /
    ``t_window_end`` give the window the averages were taken over.

    Notes
    -----
    * For inductors with a ``core_loss_specs`` entry the magnetic
      loss is averaged (Steinmetz / iGSE deliver a scalar density)
      and folded into ``P_sw_avg`` so the same constant-offset
      assumption applies.
    * Switching loss for diodes (Q_rr / E_rr_ref) and MOSFET / IGBT
      ideal switches (E_on / E_off) is averaged over the window (the
      whole run by default) via :func:`pulsim.device_loss_summary`
      and added to the constant offset. When a device carries in-kernel
      commutation records from ``set_device_losses``
      (``result.loss_events``), ``P_sw_avg`` comes directly from those
      kernel records over ``[t_from, t_to)`` (even without
      ``switch_specs`` / ``diode_specs``, and without double-counting
      when they are also passed).
    * A Shockley diode (``add_shockley_diode``) dissipates
      ``v_D · i_D`` with ``i_D`` its exponential law at the recorded
      ``v_D``.
    * A level-1 MOSFET, a level-1 IGBT without a tail and a smooth
      diode dissipate ``v · i`` with ``i`` the kernel's device law at
      each stored state.
    * Every device's ``P_cond_avg`` is its :func:`pulsim.device_loss_summary`
      entry's (:func:`pulsim.losses.conduction_power_avg`), and its trace
      follows the same model, so the two summaries agree for every kind
      and form. A device ``thermal_specs`` names whose kind has no loss
      model (a source, a capacitor) is refused by name.
    * A branch-form switch / diode with ``R_on > 0`` follows its conductance
      law as the conductance form does (``conduction_specs`` included); an
      ideal one (``R_on = 0``) dissipates its solved ``v · i`` (0 W). Either
      adds its impulsive re-initialisation energy as a constant offset
      (``P_impulse_avg``, :func:`pulsim.losses.impulse_losses`); its entry
      carries ``form='branch'`` and ``P_impulse_avg``. A kernel loss port
      (``set_device_losses``) carries that energy into its own junction
      (``device_energy(...)["E_impulse"]``).
    """
    if not thermal_specs:
        return []
    is_dsed = getattr(result, "engine_used", None) == "dsed"

    # From the first solved sample on, as device_loss_summary: a
    # seeded, unsolved row 0 has no defined switched-branch current
    # (_result_views.solved_part). T_j_trace keeps one sample per
    # result.times: the dropped rows read T_ambient, where the network
    # starts.
    # The events inside stored steps as rows (the fixed engine's event
    # split; _result_views.with_inner_events); T_j_trace drops them again.
    result = _views.with_inner_events(result)
    inner_keep = getattr(result, "_inner_keep", None)
    has_limits = (inner_keep is not None
                  or getattr(result, "right_limit_index", None) is not None)
    t_all = np.asarray(result.times, dtype=float)
    n_full = int(t_all.shape[0])
    result = _views.solved_part(result)
    states = _views.states_as_array(result)
    times = np.asarray(result.times, dtype=float)
    n_lead = n_full - times.size
    # The window the averages and peaks are taken over (the whole run
    # by default). The Foster network still runs from the start of the
    # run, so its state at the window is the physical one.
    win = _views.TimeWindow(
        times, t_from, t_to,
        span=(float(t_all[0]), float(t_all[-1])) if n_full else None,
        what="device_thermal_summary", band=_views.end_band(result))

    # Resolve thermal_specs into branch_id-keyed mapping.
    try:
        comps_by_bid = {c["branch_id"]: c for c in builder.components()}
    except Exception:
        comps_by_bid = {}
    comps_by_name = {c.get("name"): c for c in comps_by_bid.values()
                       if c.get("name")}

    thermal_by_bid = {}
    for key, spec in thermal_specs.items():
        if isinstance(key, int):
            thermal_by_bid[int(key)] = spec
        else:
            desc = comps_by_name.get(str(key))
            if desc is None:
                raise KeyError(
                    f"device_thermal_summary: no device named "
                    f"{key!r} in the builder.")
            thermal_by_bid[int(desc["branch_id"])] = spec

    # Pull the per-device average switching / core losses from the
    # standard loss summary; we'll layer those on the conduction
    # trace as constant offsets (thermal time constants ≫ switching
    # transition duration).
    loss_entries = _losses.device_loss_summary(
        builder, result,
        switch_fn=switch_fn,
        core_loss_specs=core_loss_specs,
        diode_specs=diode_specs,
        switch_specs=switch_specs,
        conduction_specs=conduction_specs,
        t_from=None if win.whole else win.a,
        t_to=None if win.whole else win.b,
    )
    loss_by_bid = {int(e["branch_id"]): e for e in loss_entries}

    # Resolve conduction_specs (name|bid → spec) for the per-device
    # P_cond(t) reconstruction below.
    cond_by_bid = {}
    if conduction_specs:
        for key, spec in conduction_specs.items():
            if isinstance(key, int):
                cond_by_bid[int(key)] = spec
            else:
                d = comps_by_name.get(str(key))
                if d is None:
                    raise KeyError(
                        f"device_thermal_summary: conduction_specs names "
                        f"unknown device {key!r}.")
                cond_by_bid[int(d["branch_id"])] = spec

    # Each switch-kind branch's SwitchStateMask bit, and the kernel's
    # per-sample record of the stamped mask (None if the result has
    # none — then switch_fn is re-evaluated, see _result_views).
    switch_seq_idx_by_bid = _views.switch_bits_by_branch(builder)
    kernel_masks, _ = _views.recorded_switch_states(result, builder)
    # Where each step starts (the right limit at an engine='dsed'
    # event, see _result_views.step_start_states), so P_cond_avg
    # integrates the same per-step waveform as device_loss_summary.
    states_s, masks_s = _views.step_start_states(result, states,
                                                 kernel_masks)
    # a PWL diode's / switch's power: from the restart rule's quadrature
    # starts where stored, as device_loss_summary integrates it
    states_q, masks_q = _views.quadrature_overlay(result, states_s, masks_s)

    out = []
    for bid, t_spec in sorted(thermal_by_bid.items()):
        desc = comps_by_bid.get(bid, {})
        kind = desc.get("kind", "unknown")
        name = desc.get("name", "")
        stages = t_spec.get("stages")
        if not stages:
            raise ValueError(
                f"thermal_specs[{name!r}] is missing required key "
                f"'stages' (list of FosterStage).")
        T_amb_dev = float(t_spec.get("T_ambient_C", T_ambient_C))

        if kind not in _THERMAL_KINDS:
            from ._pulsim import OptionsError  # type: ignore[import-not-found]
            err = OptionsError(  # a ValueError, typed
                f"device_thermal_summary: thermal_specs names {name!r} "
                f"(kind {kind!r}), which has no loss model here (supported: "
                f"{', '.join(sorted(_THERMAL_KINDS))}).")
            err.option = "thermal_specs"
            raise err
        loss = loss_by_bid.get(bid)
        if loss is None:
            if (kind == "switch" and switch_fn is None and kernel_masks is None
                    and not desc.get("params", {}).get("branch_form")):
                raise ValueError(
                    f"thermal_specs targets switch {name!r}, the result "
                    "carries no record of the stamped switch mask, and "
                    "switch_fn= was not provided — pass the same "
                    "callable you used in simulate().")
            warnings.warn(
                f"device_thermal_summary: {name!r} ({kind}) has no entry in "
                "device_loss_summary (no loss reconstruction for it in this result); it is left out.",
                RuntimeWarning, stacklevel=2)
            continue
        P_sw_avg = float(loss.get("P_sw_avg", 0.0))
        P_core_avg = float(loss.get("P_core_avg", 0.0))
        P_constant = P_sw_avg + P_core_avg
        # A branch-form element's impulsive re-initialisation energy: a
        # constant offset, as P_sw_avg.
        P_impulse_avg = None
        if desc.get("params", {}).get("branch_form"):
            P_impulse_avg = float(loss.get("P_impulse_avg", 0.0))
            P_constant += P_impulse_avg

        # P_cond(t) per kind, on the model device_loss_summary used for
        # this device (its entry): the conduction_specs model where one
        # applies, else the solved v*i. The average is the entry's own.
        # P_mid_t: the power at each step's midpoint where the entry
        # integrates it as a product of per-step lines (_with_step_starts).
        P_mid_t = None
        if loss.get("form") == "branch":
            # An ideal branch-form element (R_on = 0) has no conductance
            # law: its conduction is the solved v*i (0 W while ON with
            # V_f = 0), what device_loss_summary integrated.
            col = int(builder.pool.branch_var_id_for_switch(bid, builder.graph))
            from_id, to_id = desc["nodes"]
            v_B = (_views.node_voltage_trace(states, int(from_id))
                   - _views.node_voltage_trace(states, int(to_id)))
            v_B_s = (_views.node_voltage_trace(states_s, int(from_id))
                     - _views.node_voltage_trace(states_s, int(to_id)))
            P_cond_t = v_B * states[:, col]
            P_start_t = v_B_s * states_s[:, col]
        elif kind == "resistor":
            from_id, to_id = desc["nodes"]
            v_R = (_views.node_voltage_trace(states, int(from_id))
                   - _views.node_voltage_trace(states, int(to_id)))
            v_R_s = (_views.node_voltage_trace(states_s, int(from_id))
                     - _views.node_voltage_trace(states_s, int(to_id)))
            # the kernel's current (probes 10.2); power = v·i
            i_R = _probes.law_current(builder, name, bid, states, times)
            i_R_s = _probes.law_current(builder, name, bid, states_s, times)
            P_cond_t = v_R * i_R
            P_start_t = v_R_s * i_R_s
            P_mid_t = _step_mid(v_R_s, v_R) * _step_mid(i_R_s, i_R)
        elif kind == "inductor":
            # Ideal inductor — conduction loss is zero. Any thermal
            # rise comes from P_core_avg above.
            P_cond_t = np.zeros_like(times)
            P_start_t = P_cond_t
        elif kind in ("mosfet_level1", "igbt_level1", "nonlinear_diode", "shockley_diode"):
            # the kernel's device law at each state, as device_loss_summary
            from . import _pulsim as _kmod
            from_id, to_id = desc["nodes"]
            rd = _kmod.static_device_readings(builder.graph, builder.pool,
                                              states, int(bid))
            rd_s = _kmod.static_device_readings(builder.graph, builder.pool,
                                                states_s, int(bid))
            v_D = (_views.node_voltage_trace(states, int(from_id))
                   - _views.node_voltage_trace(states, int(to_id)))
            v_D_s = (_views.node_voltage_trace(states_s, int(from_id))
                     - _views.node_voltage_trace(states_s, int(to_id)))
            if rd is None:   # an IGBT with a tail: the kernel table's current, as the summary
                rd = rd_s = (np.asarray(result.i(name), float),)
            P_cond_t = v_D * np.asarray(rd[0], float)
            P_start_t = v_D_s * np.asarray(rd_s[0], float)
            P_mid_t = _step_mid(v_D_s, v_D) * _step_mid(rd_s[0], rd[0])
        elif kind in ("lauritzen_diode", "nonlinear_capacitor"):
            # 9.2: the kernel table's committed current (the summary's i); continuous
            from_id, to_id = desc["nodes"]
            i_D = np.asarray(result.i(name), float)
            v_D = (_views.node_voltage_trace(states, int(from_id))
                   - _views.node_voltage_trace(states, int(to_id)))
            v_D_s = (_views.node_voltage_trace(states_s, int(from_id))
                     - _views.node_voltage_trace(states_s, int(to_id)))
            P_cond_t = v_D * i_D
            P_start_t = v_D_s * i_D
            P_mid_t = _step_mid(v_D_s, v_D) * _step_mid(i_D, i_D)
        elif kind == "diode":
            # Same recorded stamp as device_loss_summary / result.i()
            # (a PWL diode's ON drop is V_f + i/g_on, not V_th — see
            # pulsim._diode_state). The loss summary above already
            # warned about this diode, so stay quiet here.
            d_trace = _diode_state.diode_state_trace(
                builder, result, bid, switch_fn=switch_fn, warn=False)
            v_D = d_trace.v
            v_D_s, _, i_D_s = _losses._diode_integral_starts(
                builder, result, d_trace, int(bid), desc["nodes"],
                switch_seq_idx_by_bid.get(bid, -1), states_q, masks_q, times)
            i_D = d_trace.current
            c_spec = cond_by_bid.get(bid)
            if c_spec is not None:
                P_cond_t = _losses._conduction_power_offset_slope(
                    i_D, c_spec)
                P_start_t = _losses._conduction_power_offset_slope(
                    i_D_s, c_spec)
                P_mid_t = _offset_slope_mid(i_D_s, i_D, c_spec)
            else:
                P_cond_t = v_D * i_D
                P_start_t = v_D_s * i_D_s
                P_mid_t = _step_mid(v_D_s, v_D) * _step_mid(i_D_s, i_D)
        else:  # switch
            sidx = switch_seq_idx_by_bid[bid]
            from_id, to_id = desc["nodes"]
            v_SW = (_views.node_voltage_trace(states, int(from_id))
                    - _views.node_voltage_trace(states, int(to_id)))
            # Use the recorded mask when available, else re-evaluate
            # switch_fn with a voltage-consistency guard — robust to the
            # closed-loop post-hoc mask desync (see _result_views).
            closed = _views.resolve_switch_closed_trace(
                result, switch_fn, times, sidx, v_SW, name=name)
            closed_s = closed
            if (masks_q is not None and masks_q is not kernel_masks
                    and 0 <= sidx < masks_q.shape[1]):
                closed_s = np.asarray(masks_q[:, sidx], dtype=bool)
            v_SW_s = (_views.node_voltage_trace(states_q, int(from_id))
                      - _views.node_voltage_trace(states_q, int(to_id)))
            i_SW = _probes.law_current(builder, name, bid, states, times,
                                       closed, result=result)
            i_SW_s = _probes.law_current(builder, name, bid, states_q, times,
                                         closed_s, result=result)
            c_spec = cond_by_bid.get(bid)
            if c_spec is not None:
                P_cond_t = _losses._conduction_power_offset_slope(i_SW, c_spec)
                P_start_t = _losses._conduction_power_offset_slope(i_SW_s, c_spec)
                P_mid_t = _offset_slope_mid(i_SW_s, i_SW, c_spec)
            else:
                P_cond_t = v_SW * i_SW
                P_start_t = v_SW_s * i_SW_s
                P_mid_t = _step_mid(v_SW_s, v_SW) * _step_mid(i_SW_s, i_SW)

        # the exact engine only: each of its steps starts from its own
        # right limit (one stamp per step), the lines P_cond_avg integrates
        t_aug, p_aug = _with_step_starts(
            times, P_cond_t + P_constant, P_start_t + P_constant,
            None if P_mid_t is None or not is_dsed else P_mid_t + P_constant)
        on_grid = t_aug.size == times.size and not is_dsed
        pl = not on_grid and (is_dsed or has_limits)
        # pwl / trbdf2 without event limits: compute_temperature's own
        # grid (a variable-step trace resampled to a uniform one). An
        # event result (engine='dsed', or step-start powers inserted): the
        # exact response to the piecewise-linear power on its own grid, no
        # resample. The resample's grid fell between the edges unless its
        # spacing divided the period: on the exact engine's output-rule
        # grid (T_j_avg - 25)/R_th/P_cond_avg read 0.978 / 1.011 on a
        # boost, 0.994 / 0.994 with the grid on the edges (F-2-4).
        T_j_int = compute_temperature(t_aug, p_aug, stages, T_amb_dev,
                                      piecewise_linear=pl)
        if on_grid:
            T_j_trace = T_j_int
            T_j_avg = float(np.mean(T_j_trace))
            T_j_peak = float(np.max(T_j_trace))
            on_times = _views.grid_is_uniform(times)
        elif not pl:
            # step starts inserted on a result without event limits (pwl /
            # trbdf2 reinit records): the uniform resample, as before
            t_int = (t_aug if _views.grid_is_uniform(t_aug)
                     else _views.resample_uniform(t_aug, p_aug)[0])
            T_j_trace = np.interp(times, t_int, T_j_int)
            T_j_avg = float(np.mean(T_j_int))
            T_j_peak = float(np.max(T_j_int))
            on_times = True
        else:
            # one value per result.times sample (t_aug holds every one of
            # them), averaged over TIME (a plain mean of the trace at the
            # clustered event times is not)
            T_j_trace = np.interp(times, t_aug, T_j_int)
            T_j_avg = (_views.pl_integral(t_aug, T_j_int)
                       / float(t_aug[-1] - t_aug[0]))
            T_j_peak = float(np.max(T_j_int))
            on_times = True
        if not win.whole:
            # Over the window, on the grid the network ran on.
            t_net = (t_aug if pl or _views.grid_is_uniform(t_aug)
                     else _views.resample_uniform(t_aug, p_aug)[0])
            w_net = _views.TimeWindow(t_net, win.a, win.b,
                                      what="device_thermal_summary")
            T_w = w_net.cont(T_j_int)[0]
            T_j_avg = _views.pl_integral(w_net.times, T_w) / w_net.span
            T_j_peak = float(np.max(T_w))
        if n_lead and on_times:
            # One value per result.times sample (a resampled
            # variable-step trace is on its own grid and stays so).
            T_j_trace = np.concatenate(
                (np.full(n_lead, T_amb_dev), T_j_trace))
        if inner_keep is not None and np.shape(T_j_trace) == inner_keep.shape:
            T_j_trace = np.asarray(T_j_trace)[inner_keep]
        P_cond_avg = _losses.conduction_power_avg(loss)
        extra = {} if P_impulse_avg is None else {"form": "branch",
                                                  "P_impulse_avg": P_impulse_avg}
        out.append({
            **extra,
            "branch_id": int(bid),
            "kind": kind,
            "name": name,
            "P_cond_avg": P_cond_avg,
            "P_sw_avg": P_sw_avg,
            "P_core_avg": P_core_avg,
            "P_total_avg": P_cond_avg + P_constant,
            "T_j_trace": T_j_trace,
            "T_j_avg": T_j_avg,
            "T_j_peak": T_j_peak,
            "T_ambient_C": T_amb_dev,
            "R_th_total": float(sum(s.R_th_K_per_W for s in stages)),
            # The averages' window: from the first solved sample, or
            # t_from / t_to.
            "t_window_start": float(win.a) if times.size else 0.0,
            "t_window_end": float(win.b) if times.size else 0.0,
        })
    return out


# =============================================================================
# Shared heatsink — N devices coupled through ONE sink (P1)
# =============================================================================
#
# Real high-power designs mount several devices (IGBTs, diodes, a bridge
# module, …) on a *single* heatsink. Their dissipations SUM at the sink,
# so the sink temperature is driven by the TOTAL power, and that rise
# lifts every device's junction temperature together. A per-device model
# (each device with its own junction→ambient impedance) misses this
# coupling and underestimates T_j — exactly where it matters when pushing
# an inverter to higher power.
#
# Thermal path per device, with the standard analogy (T↔V, P↔I,
# R_th↔Ω, C_th↔F):
#
#   junction ─(junction_to_case ladder)─ case ─[R_th_case_to_sink]─┐
#                                                                  │
#   ambient(=T_amb) ─[R_th_sink_to_amb]─ T_sink ──────────────────┤  (shared)
#                                          │                       │
#                                     C_th_sink                  (every device)
#
# All devices share ``T_sink`` → coupled.


@dataclass
class HeatsinkDevice:
    """One device mounted on a shared heatsink.

    Attributes
    ----------
    name
        Label used for thermal-node naming and for keying powers /
        results.
    junction_to_case
        The device's junction-to-case transient thermal impedance, as a
        list of :class:`FosterStage` (R_th + τ) **or** :class:`CauerStage`
        (R_th + C_th). Both expose ``R_th_K_per_W`` and ``C_th_J_per_K``,
        so either parametrisation works. May be empty (junction ≡ case).
    R_th_case_to_sink_K_per_W
        Case-to-sink thermal resistance [K/W] — the thermal-interface
        material / insulator pad (datasheet ``R_th_ch``). ``0`` means the
        case is bonded straight to the sink.

    Notes
    -----
    Multiple :class:`HeatsinkDevice` passed to
    :func:`shared_heatsink_steady_state` or :func:`add_shared_heatsink`
    are **coupled** through the shared sink node.
    """

    name: str
    junction_to_case: Sequence = field(default_factory=list)
    R_th_case_to_sink_K_per_W: float = 0.0

    @property
    def R_th_jc_total_K_per_W(self) -> float:
        """Total junction-to-case thermal resistance [K/W] (Σ stages)."""
        return float(sum(s.R_th_K_per_W for s in self.junction_to_case))


@dataclass
class SharedHeatsink:
    """Handle returned by :func:`add_shared_heatsink`.

    Carries the thermal-node names so the caller can inject per-device
    power (:func:`make_heatsink_observer`) and read junction / sink
    temperatures from a state vector.
    """

    sink_node: str
    ambient_node: str
    junction_nodes: dict          # {device_name: junction node name}
    case_nodes: dict              # {device_name: case node name}
    T_amb_C: float


def shared_heatsink_steady_state(
    devices: "Sequence[HeatsinkDevice]",
    powers: "Union[Mapping, Sequence[float]]",
    *,
    R_th_sink_to_amb_K_per_W: float,
    T_amb_C: float = 25.0,
) -> dict:
    """Steady-state junction temperatures for N devices on ONE heatsink.

    This is the sizing answer to *"does this heatsink keep every device
    under its T_j limit at power level X?"* — solved analytically from
    the coupled steady-state network::

        T_sink   = T_amb + R_th_sa · Σ_i P_i          # ← the coupling
        T_case_i = T_sink + R_th_cs_i · P_i
        T_j_i    = T_case_i + R_th_jc_i · P_i

    The ``Σ_i P_i`` term is what a per-device (independent) model misses:
    every junction temperature depends on the **total** dissipation
    through the shared sink, so adding a hotter device next to a cooler
    one raises *both*.

    Parameters
    ----------
    devices
        List of :class:`HeatsinkDevice`.
    powers
        Average dissipation per device [W], either a mapping
        ``{device_name: P_W}`` or a sequence aligned to ``devices``.
    R_th_sink_to_amb_K_per_W
        Heatsink-to-ambient thermal resistance [K/W] for the *shared*
        sink (one value for the whole assembly — natural or forced
        convection).
    T_amb_C
        Ambient temperature [°C].

    Returns
    -------
    dict
        ::

            {"T_sink_C": float,
             "P_total_W": float,
             "devices": {name: {"P_W", "T_case_C", "T_j_C",
                                 "delta_T_jc", "delta_T_cs",
                                 "delta_T_sink",
                                 "R_th_jc", "R_th_cs"}}}

        ``delta_T_sink`` (= ``R_th_sa · P_total``) is identical for every
        device — it is the shared-coupling contribution.

    Examples
    --------
    Three IGBTs + three diodes on one 0.5 K/W sink::

        igbt = lambda n: p.HeatsinkDevice(n,
            [p.FosterStage(R_th_K_per_W=0.30, tau_s=0.05)],
            R_th_case_to_sink_K_per_W=0.20)
        dio  = lambda n: p.HeatsinkDevice(n,
            [p.FosterStage(R_th_K_per_W=0.50, tau_s=0.03)],
            R_th_case_to_sink_K_per_W=0.20)
        devs = [igbt(f"Q{i}") for i in range(3)] + \
               [dio(f"D{i}") for i in range(3)]
        res = p.shared_heatsink_steady_state(
            devs, {**{f"Q{i}": 18.0 for i in range(3)},
                   **{f"D{i}": 6.0 for i in range(3)}},
            R_th_sink_to_amb_K_per_W=0.5, T_amb_C=40.0)
        print(res["T_sink_C"], res["devices"]["Q0"]["T_j_C"])
    """
    if R_th_sink_to_amb_K_per_W < 0:
        raise ValueError("R_th_sink_to_amb_K_per_W must be >= 0")
    if isinstance(powers, Mapping):
        missing = [d.name for d in devices if d.name not in powers]
        if missing:
            raise KeyError(
                f"powers mapping is missing device(s): {missing}")
        P = {d.name: float(powers[d.name]) for d in devices}
    else:
        powers = list(powers)
        if len(powers) != len(devices):
            raise ValueError(
                f"powers sequence has {len(powers)} entries but there "
                f"are {len(devices)} devices")
        P = {d.name: float(p_i) for d, p_i in zip(devices, powers)}

    P_total = float(sum(P.values()))
    delta_T_sink = R_th_sink_to_amb_K_per_W * P_total
    T_sink = T_amb_C + delta_T_sink

    out_devices = {}
    for d in devices:
        Pi = P[d.name]
        R_cs = float(d.R_th_case_to_sink_K_per_W)
        R_jc = d.R_th_jc_total_K_per_W
        delta_cs = R_cs * Pi
        delta_jc = R_jc * Pi
        T_case = T_sink + delta_cs
        T_j = T_case + delta_jc
        out_devices[d.name] = {
            "P_W": Pi,
            "T_case_C": T_case,
            "T_j_C": T_j,
            "delta_T_sink": delta_T_sink,
            "delta_T_cs": delta_cs,
            "delta_T_jc": delta_jc,
            "R_th_jc": R_jc,
            "R_th_cs": R_cs,
        }
    return {
        "T_sink_C": T_sink,
        "P_total_W": P_total,
        "devices": out_devices,
    }


def add_shared_heatsink(
    builder,
    devices: "Sequence[HeatsinkDevice]",
    *,
    R_th_sink_to_amb_K_per_W: float,
    C_th_sink_J_per_K: float = 0.0,
    ambient_node: str = "T_amb",
    sink_node: str = "T_sink",
    T_amb_C: float = 25.0,
    name_prefix: str = "HS",
) -> SharedHeatsink:
    """Embed a COUPLED shared-heatsink thermal network into ``builder``.

    Builds, from ordinary R/C/source primitives (T↔V, P↔I, R_th↔Ω,
    C_th↔F):

    * a DC source ``ambient_node`` = ``T_amb_C``;
    * a shared ``R_th_sink_to_amb`` between ambient and ``sink_node``,
      plus an optional ``C_th_sink`` (sink thermal mass) from
      ``sink_node`` to ambient;
    * per device: an optional ``R_th_case_to_sink`` (sink → case), then
      its junction-to-case ladder (case → … → junction), with each
      stage capacitance referenced to ambient.

    Because every device hangs off the single ``sink_node``, their power
    injections sum there and the junction temperatures are coupled — run
    it with :func:`make_heatsink_observer` + ``simulate`` to get the
    coupled transient ``T_j(t)`` for all devices, or solve the
    steady-state directly with :func:`shared_heatsink_steady_state`.

    Returns
    -------
    SharedHeatsink
        Node-name handle for power injection and temperature read-out.
    """
    if not devices:
        raise ValueError("add_shared_heatsink: at least one device required")
    if R_th_sink_to_amb_K_per_W < 0:
        raise ValueError("R_th_sink_to_amb_K_per_W must be >= 0")
    if R_th_sink_to_amb_K_per_W == 0:
        # Stamped literally, a 0 K/W sink-to-ambient resistance is a
        # 0-ohm resistor, and that leaves T_sink with no pivot: the
        # run fails later as "numerically singular at node T_sink",
        # which says nothing about where the 0 came from. Name it
        # here instead. (shared_heatsink_steady_state accepts 0 —
        # it is closed-form and never builds a matrix.)
        raise ValueError(
            "add_shared_heatsink: R_th_sink_to_amb_K_per_W must be > 0 "
            "for a transient run — 0 is stamped as a 0-ohm resistor "
            "and leaves the sink node unconstrained (the run would "
            "fail as 'numerically singular at node T_sink'). For a "
            "sink bonded straight to ambient use a small positive "
            "value such as 1e-6 K/W, which is thermally invisible.")

    names = [d.name for d in devices]
    if len(set(names)) != len(names):
        raise ValueError(
            f"add_shared_heatsink: device names must be unique (got {names})")

    _thermal_nodes(builder, ambient_node, sink_node)
    builder.add_voltage_source(f"{name_prefix}_amb",
                                  ambient_node, "gnd", float(T_amb_C))
    builder.add_resistor(f"{name_prefix}_Rsa",
                            ambient_node, sink_node,
                            float(R_th_sink_to_amb_K_per_W))
    if C_th_sink_J_per_K and C_th_sink_J_per_K > 0:
        builder.add_capacitor(f"{name_prefix}_Csink",
                                  sink_node, ambient_node,
                                  float(C_th_sink_J_per_K))

    junction_nodes: dict = {}
    case_nodes: dict = {}
    for d in devices:
        pfx = f"{name_prefix}_{d.name}"
        R_cs = float(d.R_th_case_to_sink_K_per_W)
        if R_cs > 0:
            case_node = f"{pfx}_case"
            _thermal_nodes(builder, case_node)
            builder.add_resistor(f"{pfx}_Rcs", sink_node, case_node, R_cs)
            prev = case_node
        else:
            # Case bonded straight to the sink.
            case_node = sink_node
            prev = sink_node
        case_nodes[d.name] = case_node

        stages = list(d.junction_to_case)
        n = len(stages)
        for k, s in enumerate(stages):
            curr = f"{pfx}_Tj" if k == n - 1 else f"{pfx}_stage{k}"
            _thermal_nodes(builder, curr)
            builder.add_resistor(f"{pfx}_R{k}", prev, curr,
                                    float(s.R_th_K_per_W))
            # Foster stage: C across its own R; Cauer stage: C to ambient.
            c_ref = prev if isinstance(s, FosterStage) else ambient_node
            builder.add_capacitor(f"{pfx}_C{k}", curr, c_ref,
                                      float(s.C_th_J_per_K))
            prev = curr
        # When there are no junction-to-case stages, junction ≡ case.
        junction_nodes[d.name] = prev

    return SharedHeatsink(
        sink_node=sink_node,
        ambient_node=ambient_node,
        junction_nodes=junction_nodes,
        case_nodes=case_nodes,
        T_amb_C=float(T_amb_C),
    )


def make_heatsink_observer(
    builder,
    heatsink: SharedHeatsink,
    power_fns: "Mapping[str, Callable]",
):
    """``(step_observer, b_extra_fn)`` injecting each device's power into
    its junction node of a :func:`add_shared_heatsink` network.

    Parameters
    ----------
    builder
        The CircuitBuilder that already has the shared-heatsink network
        (same one passed to :func:`add_shared_heatsink`).
    heatsink
        The :class:`SharedHeatsink` returned by
        :func:`add_shared_heatsink`.
    power_fns
        Mapping ``{device_name: power_fn}`` where ``power_fn(t, x) -> P_W``
        returns the device's instantaneous dissipation. Devices omitted
        from the mapping dissipate zero.

    Returns
    -------
    (step_observer, b_extra_fn)
        Pass both to ``simulate(...)``. ``step_observer.read_T_j(x)``
        returns ``{device_name: T_j_°C}`` and
        ``step_observer.read_T_sink(x)`` returns the shared-sink
        temperature.
    """
    state_size = builder.pool.state_size(builder.graph)
    j_idx = {name: builder.node_id_of(node)
             for name, node in heatsink.junction_nodes.items()}
    sink_idx = builder.node_id_of(heatsink.sink_node)

    fns = dict(power_fns)
    unknown = [n for n in fns if n not in j_idx]
    if unknown:
        raise KeyError(
            f"make_heatsink_observer: power_fns names not on this "
            f"heatsink: {unknown}")
    latest = {name: 0.0 for name in fns}

    def step_observer(t, x):
        for name, fn in fns.items():
            latest[name] = float(fn(t, x))

    def b_extra_fn(t):
        out = [0.0] * state_size
        # Power P (W) injected INTO the junction node = current source.
        # Same sign convention as make_thermal_observer: b[i] = -P.
        for name, P in latest.items():
            out[j_idx[name]] = -P
        return out

    def read_T_j(x) -> dict:
        return {name: float(x[idx]) for name, idx in j_idx.items()}

    def read_T_sink(x) -> float:
        return float(x[sink_idx])

    step_observer.read_T_j = read_T_j        # type: ignore[attr-defined]
    step_observer.read_T_sink = read_T_sink  # type: ignore[attr-defined]
    return step_observer, b_extra_fn


# =============================================================================
# Temperature-dependent loss + closed-loop electro-thermal coupling (P2)
# =============================================================================
#
# At fixed device currents (set by the converter's control loop), the
# *coefficients* of the loss model drift with junction temperature:
#   * conduction: Rds_on(T) rises (~+0.4…+0.8 %/°C for Si MOSFETs);
#     diode/IGBT V_f has the opposite (negative) tempco;
#   * switching:  E_on/E_off rise with T.
# Because loss ↑ raises T_j, and T_j ↑ raises loss, the steady state is a
# self-consistent fixed point — and if the positive feedback is strong
# enough relative to the heatsink's ability to remove heat, there is NO
# stable equilibrium: thermal runaway. A model with Rds_on fixed at 25 °C
# (the P1 helpers) reports an optimistic T_j and cannot see runaway at all.


@dataclass
class TempCoLoss:
    """A device's dissipation as a function of junction temperature.

    Anchored at a reference temperature (datasheet conditions)::

        P(T_j) = P_cond_ref · (1 + a_cond · (T_j − T_ref))
               + P_sw_ref   · (1 + a_sw   · (T_j − T_ref))

    The reference powers ``P_cond_ref`` / ``P_sw_ref`` come from a loss
    run at ``T_ref`` (e.g. :func:`pulsim.device_loss_summary` or your own
    breakdown). The linear tempcos ``a_cond`` / ``a_sw`` [1/°C] come from
    the datasheet's Rds_on(T) / V_ce(T) / E_sw(T) curves:

    * MOSFET conduction (Rds_on-dominated): ``a_cond`` **positive**
      (≈ +0.006 for a Si MOSFET that roughly doubles Rds_on by 150 °C).
    * Diode conduction (V_f-dominated): ``a_cond`` **negative**
      (V_f falls ≈ −2 mV/°C).
    * Switching energy: ``a_sw`` typically small-positive.
    """

    P_cond_ref_W: float
    P_sw_ref_W: float = 0.0
    a_cond_per_C: float = 0.0
    a_sw_per_C: float = 0.0
    T_ref_C: float = 25.0

    @property
    def P_ref_total_W(self) -> float:
        """Total dissipation at the reference temperature [W]."""
        return float(self.P_cond_ref_W + self.P_sw_ref_W)

    @property
    def dP_dT_W_per_C(self) -> float:
        """Loss–temperature slope dP/dT_j [W/°C] — the feedback gain.

        ``P_cond_ref · a_cond + P_sw_ref · a_sw``. Positive means loss
        grows with temperature (the destabilising direction).
        """
        return float(self.P_cond_ref_W * self.a_cond_per_C
                     + self.P_sw_ref_W * self.a_sw_per_C)

    def power_at(self, T_j_C: float) -> float:
        """Dissipation [W] at junction temperature ``T_j_C`` [°C]."""
        dT = float(T_j_C) - self.T_ref_C
        return float(self.P_cond_ref_W * (1.0 + self.a_cond_per_C * dT)
                     + self.P_sw_ref_W * (1.0 + self.a_sw_per_C * dT))


def electrothermal_steady_state(
    devices: "Sequence[HeatsinkDevice]",
    loss_models: "Mapping[str, TempCoLoss]",
    *,
    R_th_sink_to_amb_K_per_W: float,
    T_amb_C: float = 25.0,
) -> dict:
    """Self-consistent steady-state T_j with temperature-dependent loss.

    Solves the coupled fixed point for N devices on a shared heatsink::

        P_i   = loss_models[i].power_at(T_j_i)          # loss rises with T
        T_j_i = T_amb + R_sa·Σ_j P_j + (R_cs_i+R_jc_i)·P_i

    Because :class:`TempCoLoss` is **linear** in T_j, the fixed point is
    solved in closed form (no iteration). Writing ``T_j = T_amb·1 + M·P``
    with ``M_ij = R_sa + δ_ij·(R_cs_i+R_jc_i)`` and
    ``P = P0 + K·(T_j − T_ref)``, ``K = diag(dP/dT_i)``::

        (I − M·K) · T_j = T_amb·1 + M·(P0 − K·T_ref)

    The feedback gain matrix is ``G = M·K``. The loop is stable iff the
    spectral radius ``ρ(G) < 1``; ``ρ(G) ≥ 1`` is **thermal runaway**
    (no stable equilibrium — every iteration drives T_j higher).

    Reduces exactly to :func:`shared_heatsink_steady_state` when all
    tempcos are zero (``K = 0`` → ``ρ = 0``).

    Parameters
    ----------
    devices
        List of :class:`HeatsinkDevice` (provides R_th_case_to_sink +
        the junction-to-case ladder → R_jc).
    loss_models
        ``{device_name: TempCoLoss}`` — one per device (all required).
    R_th_sink_to_amb_K_per_W, T_amb_C
        Shared heatsink-to-ambient resistance and ambient temperature.

    Returns
    -------
    dict
        On a stable solve, the :func:`shared_heatsink_steady_state`
        breakdown at the converged powers, plus::

            {"converged": True, "runaway": False,
             "feedback_gain": float,        # ρ(G); margin = 1 − ρ
             "final_powers_W": {name: P_W}}

        On runaway (``ρ ≥ 1``)::

            {"converged": False, "runaway": True,
             "feedback_gain": float, "message": str,
             "T_ambient_C": float}
    """
    devices = list(devices)
    if not devices:
        raise ValueError("electrothermal_steady_state: no devices")
    names = [d.name for d in devices]
    missing = [n for n in names if n not in loss_models]
    if missing:
        raise KeyError(
            f"electrothermal_steady_state: loss_models missing "
            f"device(s): {missing}")
    if R_th_sink_to_amb_K_per_W < 0:
        raise ValueError("R_th_sink_to_amb_K_per_W must be >= 0")

    N = len(devices)
    R = np.array([d.R_th_case_to_sink_K_per_W + d.R_th_jc_total_K_per_W
                  for d in devices], dtype=float)
    P0 = np.array([loss_models[n].P_ref_total_W for n in names], dtype=float)
    k = np.array([loss_models[n].dP_dT_W_per_C for n in names], dtype=float)
    Tref = np.array([loss_models[n].T_ref_C for n in names], dtype=float)
    Rsa = float(R_th_sink_to_amb_K_per_W)

    # Thermal map T_j = T_amb·1 + M·P  with  M_ij = Rsa + δ_ij·R_i.
    M = np.full((N, N), Rsa) + np.diag(R)
    K = np.diag(k)
    G = M @ K
    eig = np.linalg.eigvals(G)
    rho = float(np.max(eig.real)) if N else 0.0

    if rho >= 1.0:
        return {
            "converged": False,
            "runaway": True,
            "feedback_gain": rho,
            "T_ambient_C": float(T_amb_C),
            "R_th_sink_to_amb_K_per_W": Rsa,
            "message": (
                f"thermal runaway: loss-temperature feedback gain "
                f"ρ(M·K) = {rho:.3f} ≥ 1 — no stable equilibrium. "
                f"Lower R_th, the tempcos, or the dissipation."),
        }

    rhs = float(T_amb_C) + M @ (P0 - k * Tref)
    T_j = np.linalg.solve(np.eye(N) - G, rhs)
    P = P0 + k * (T_j - Tref)
    powers = {n: float(P[i]) for i, n in enumerate(names)}

    base = shared_heatsink_steady_state(
        devices, powers,
        R_th_sink_to_amb_K_per_W=Rsa, T_amb_C=T_amb_C)
    base["converged"] = True
    base["runaway"] = False
    base["feedback_gain"] = rho
    base["final_powers_W"] = powers
    return base


def make_electrothermal_heatsink_observer(
    builder,
    heatsink: SharedHeatsink,
    loss_models: "Mapping[str, TempCoLoss]",
):
    """Closed-loop electro-thermal observer for the transient path.

    Like :func:`make_heatsink_observer`, but each device's injected power
    is recomputed every step from its **current** junction temperature
    via ``loss_models[name].power_at(T_j)`` — closing the loss↔temperature
    loop. The feedback is explicit (one step lagged), which is exact in
    the limit and harmless because the thermal time constants are orders
    of magnitude longer than the step.

    Pair with :func:`add_shared_heatsink` + ``simulate`` to get the
    coupled transient ``T_j(t)`` *with* temperature-dependent losses; the
    settled values match :func:`electrothermal_steady_state`.
    """
    j_idx = {name: builder.node_id_of(node)
             for name, node in heatsink.junction_nodes.items()}
    unknown = [n for n in loss_models if n not in j_idx]
    if unknown:
        raise KeyError(
            f"make_electrothermal_heatsink_observer: loss_models names "
            f"not on this heatsink: {unknown}")

    power_fns = {}
    for name, model in loss_models.items():
        idx = j_idx[name]
        power_fns[name] = (
            lambda t, x, _idx=idx, _m=model: _m.power_at(float(x[_idx])))
    return make_heatsink_observer(builder, heatsink, power_fns)


# =============================================================================
# Heatsink + thermal-interface-material sizing helpers (P5)
# =============================================================================
#
# Convenience for turning physical geometry into the R_th values the
# shared-heatsink API consumes:
#   * ``tim_resistance``  → R_th_case_to_sink (the TIM / insulator pad)
#   * ``convection_resistance`` → R_th_sink_to_amb (sink → air)
# The TIM resistance is exact physics (R = thickness / (k·area)); the
# convection coefficient is a first-cut engineering estimate — prefer the
# heatsink datasheet's R_th-vs-airflow curve when you have it.


# Bulk thermal conductivity k [W/(m·K)] of common interface materials.
TIM_CATALOG = {
    "thermal_grease":  3.0,    # silicone heat-sink compound (typical)
    "ceramic_grease":  5.0,    # ceramic/metal-oxide filled grease
    "graphite_pad":    5.0,    # graphite thermal pad
    "silicone_pad":    2.0,    # filled silicone gap pad
    "phase_change":    4.0,    # phase-change material
    "thermal_epoxy":   1.5,
    "mica":            0.7,    # classic TO-220 mica insulator
    "kapton":          0.2,    # polyimide insulating film
    "bare_aluminium":  220.0,  # direct metal contact (no insulator)
}


def tim_resistance(area_m2: float,
                   thickness_m: float,
                   *,
                   material: "Optional[str]" = None,
                   k_W_per_mK: "Optional[float]" = None) -> float:
    """Conductive resistance of a thermal-interface layer [K/W].

    ``R_th = thickness / (k · area)`` — the case-to-sink resistance you
    pass as ``R_th_case_to_sink_K_per_W`` to :class:`HeatsinkDevice`.

    Provide either a catalog ``material`` (see :data:`TIM_CATALOG`) or an
    explicit ``k_W_per_mK``. ``area_m2`` is the contact area, ``thickness_m``
    the bond-line thickness.
    """
    if k_W_per_mK is None:
        if material is None:
            raise ValueError(
                "tim_resistance: provide material= or k_W_per_mK=")
        if material not in TIM_CATALOG:
            raise KeyError(
                f"tim_resistance: unknown material {material!r}; "
                f"known: {sorted(TIM_CATALOG)}")
        k = float(TIM_CATALOG[material])
    else:
        k = float(k_W_per_mK)
    if area_m2 <= 0 or thickness_m < 0 or k <= 0:
        raise ValueError("tim_resistance: area>0, thickness>=0, k>0 required")
    return float(thickness_m) / (k * float(area_m2))


def convection_coefficient(airflow_m_per_s: float = 0.0) -> float:
    """Approximate convective heat-transfer coefficient h [W/(m²·K)].

    First-cut engineering estimate: ~10 W/m²K in still air (natural
    convection), rising with forced airflow (~25 at 2 m/s, ~35 at 5 m/s).
    Valid for roughly 0–15 m/s. **Prefer the heatsink datasheet's
    R_th-vs-airflow curve** for a real design — this is a sizing aid.
    """
    v = max(float(airflow_m_per_s), 0.0)
    return 10.45 - v + 10.0 * math.sqrt(v)


def convection_resistance(area_m2: float,
                          *,
                          airflow_m_per_s: float = 0.0,
                          h_W_per_m2K: "Optional[float]" = None) -> float:
    """Sink-to-ambient convective resistance ``R_th = 1 / (h · area)`` [K/W].

    The value you pass as ``R_th_sink_to_amb_K_per_W`` to
    :func:`shared_heatsink_steady_state` / :func:`add_shared_heatsink` /
    :func:`electrothermal_steady_state`. ``h`` is taken from
    ``h_W_per_m2K`` if given, else estimated from ``airflow_m_per_s`` via
    :func:`convection_coefficient` (approximate — see its note).
    """
    h = (float(h_W_per_m2K) if h_W_per_m2K is not None
         else convection_coefficient(airflow_m_per_s))
    if area_m2 <= 0 or h <= 0:
        raise ValueError("convection_resistance: area>0 and h>0 required")
    return 1.0 / (h * float(area_m2))
