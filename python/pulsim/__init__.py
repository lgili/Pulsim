"""Pulsim — power-electronics circuit simulator.

This top-level module re-exports the C++ kernel bindings from
``pulsim._pulsim`` and the Python helper modules under a flat
``pulsim`` namespace, plus a high-level :func:`simulate` helper
that wraps the cache-build / run_transient dance for the common
case.

Usage:

    import pulsim as p

    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "n0", "gnd", 5.0)
    b.add_resistor("R1", "n0", "n1", 100.0)
    b.add_capacitor("C1", "n1", "gnd", 1e-6)

    res = p.simulate(b, t_end=1e-3, dt=1e-5)
    print(res.num_steps(), "samples; last state =", res.states[-1])

For full control, fall back to the explicit pipeline:

    cache = p.PwlStateSpaceCache(b.graph, b.pool)
    cache.build(dt=1e-5)
    opts = p.SimulationOptions(t_start=0.0, t_end=1e-3, dt=1e-5)
    res = p.run_transient(
        cache, b.graph, b.pool, opts,
        switch_fn=lambda t: p.SwitchStateMask(0),
    )
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from ._pulsim import (  # type: ignore[import-not-found]
    # v2.0 Phase 2 — raised when a transient cannot continue. Unlike
    # a bare RuntimeError it carries `.partial` (everything computed
    # before the failure) and `.t_failed` (the step it could not
    # take), so a run that dies at 90 % is not a total loss. Still a
    # subclass of RuntimeError: returning a truncated result as if it
    # were whole would be the silent wrong answer this API exists to
    # avoid, so the partial trace has to be asked for.
    SimulationAborted,
    NewtonRoundoffBudgetExceeded,
    ConvergenceError,
    # add-engine-conformance-matrix: the typed refusal (a ValueError
    # carrying engine / feature / device / kind) and the kernel's
    # device-kind capability table it is raised from.
    UnsupportedError,
    # add-kernel-simulation-object: the base of every pulsim error, and
    # the refusal of a RunOptions value (a ValueError carrying `option`).
    PulsimError,
    OptionsError,
    # An engine broke its own invariant (a pulsim bug; a RuntimeError).
    InternalError,
    # A control value that is NaN / inf (a ValueError naming channel, block, t).
    NonFiniteControlError,
    engine_capabilities,
    # add-compiled-control-graph: algebraic loop / two writers / unknown
    # block kind, raised when a control graph is built.
    ControlGraphBuildError,
    # Builder API (Layer 6).
    Circuit,
    CircuitBuilder,
    Parameter,
    # Topology / device handles (opaque — produced by the
    # builder and consumed by the cache).
    Graph,
    DevicePool,
    SwitchStateMask,
    shockley_saturation_current_at,
    shockley_voltage_for_current,
    thermal_voltage,
    # Cache + simulation.
    PwlStateSpaceCache,
    SimulationOptions,
    DevicePath,
    SimulationResult,
    GridKind,
    RunStats,
    CommutationEvent,
    PreflightFinding,
    PreflightIssue,
    PreflightOptions,
    PreflightReport,
    # Phase-0 fix #4 helper (private): controlled-vs-diode census.
    _switch_census,
    run_transient,
    run_transient_trbdf2,
    # Smooth-blend nonlinear diode params (Layer 4 V3).
    IdealDiodeParams,
    # YAML loader (Layer 8).
    LoadedCircuit,
    load_yaml_string,
    load_yaml_file,
    # Source helpers (Layer 2 V5+).
    make_pwm_switch_fn,
    DutyRegister,
    make_carrier_pwm_fn,
    make_edge_list_fn,
    make_phase_control_fn,
    make_constant_switch_fn,
    make_dead_time_pwm_pair_fn,
    make_spwm_pair_fn,
    ThreePhaseLegIndices,
    make_three_phase_spwm_fn,
    make_phase_shift_full_bridge_fn,
    # What the helpers above return: mask + analytic next_edge_after.
    SwitchSchedule,
    # Bridge.12 — native PWM switch_fn classes for the DSED engine.
    # Detected by the C++ scheduler binding and called without GIL
    # roundtrips per scheduler step. ~25× faster per call than the
    # equivalent Python `class PWM` pattern.
    NativePwm2Switch,
    NativeMultiMaskPwm,
)

from .control import (
    PIController,
    PIDController,
    # add-python-closed-loop-helper (v1.5)
    ClosedLoop,
    bind_pi_to_switch,
    bind_pi_to_duty_callable,
    Comparator,
    RateLimiter,
    SampleHold,
    FirstOrderLowPass,
    LookupTable1D,
    MovingAverageFilter,
    # Math
    Gain,
    Sum,
    Subtract,
    MathBlock,
    # Standalone control
    Integrator,
    Differentiator,
    TransferFunction,
    StateMachine,
    OpAmp,
    # Signal
    Limiter,
    DelayBlock,
    # Modulation
    PwmGenerator,
    SpaceVectorModulator,
    # Transforms
    ClarkeTransform,
    InverseClarkeTransform,
    ParkTransform,
    InverseParkTransform,
    # Sync
    PLL,
    # Routing
    SignalMux,
    SignalDemux,
    # Auto-tuning
    tune_pi_from_bode,
    loop_gain,
    phase_margin_from_loop,
    gain_margin_from_loop,
)
from .ac_analysis import (
    AcSweepResult,
    run_ac_sweep,
    extract_phasor,
    plot_bode,
    plot_nyquist,
    stability_margins,
    save_freq_response,
)
from .discovery import (
    catalog,
    example,
    tour,
    list_topologies,
)
from .plot import (
    scope,
    scope_grid,
    plot_currents,
    scope_fft,
    compare,
)
from .blockchain import (
    MixedDomainBlockChain,
    BlockSpec,
    Continuous,
    PythonBlock,
    Rate,
    parse_block_chain,
)
from .dc_strategy import (
    compute_dc_op,
    PseudoTransientConfig,
    SettleConfig,
    SourceStepConfig,
)
from .mna_sweep import (
    MnaSweepResult,
    run_mna_sweep,
)
from .adaptive import (
    AdaptiveResult,
    run_transient_adaptive,
)
from .sweep import (
    SweepResult,
    sweep,
    monte_carlo,
    # v1.4.0 — path-aware variants exploiting refactor_parametric
    sweep_path_aware,
    monte_carlo_path_aware,
)
# Phase-0 fix #8: the migration guide documents
# `p.run_periodic_shooting(...)` but the symbol was never exported —
# users landed on a misleading AttributeError from the PEP 562 hook.
from .periodic import (
    PeriodicShootingResult,
    run_periodic_shooting,
)
from .stats import TimeStats, time_window, time_average, time_rms, steady_state_stats
from ._recorders import (Decimate, EventRows, Period, Probes, RecordOptions, Recorder,
                         Recording)
from ._signal import GridWarning, Signal
from ._signal import signal_of as _signal_of
from ._result_views import with_event_limits
from .kpi import (
    KpiGate,
    KpiReport,
    KpiCheckResult,
    load_baseline,
    save_baseline,
)
from .snubber import (
    SnubberRecommendation,
    predict_overshoot,
    recommend_snubber,
)
from .thermal import (
    FosterStage,
    CauerStage,
    fit_foster_from_zth,
    predict_zth_curve,
    compute_temperature,
    add_foster_network,
    add_cauer_thermal_network,
    make_thermal_observer,
    device_thermal_summary,
    ThermalLimitMonitor,
    # Shared heatsink — N devices coupled through one sink (P1).
    HeatsinkDevice,
    SharedHeatsink,
    shared_heatsink_steady_state,
    add_shared_heatsink,
    make_heatsink_observer,
    # Temperature-dependent loss + electro-thermal feedback (P2).
    TempCoLoss,
    electrothermal_steady_state,
    make_electrothermal_heatsink_observer,
    # Heatsink + TIM sizing helpers (P5).
    TIM_CATALOG,
    tim_resistance,
    convection_coefficient,
    convection_resistance,
)
from . import fast_block as _fast_block_module  # noqa: F401  (registers submodule)
from .fast_block import (
    FastBlock,
    fast_block,
)
# Module access: `import pulsim.fast_block` or
# `sys.modules['pulsim.fast_block']`; `pulsim.fast_block` itself
# resolves to the decorator (re-exported above).
from .topology import (
    BuckResult,
    BoostResult,
    FlybackResult,
    BridgeRectifierResult,
    ThreePhaseVsiResult,
    ThreePhaseRLLoadResult,
    add_buck,
    add_boost,
    add_flyback,
    add_bridge_rectifier,
    add_three_phase_vsi,
    add_three_phase_rl_load,
)
from .grid import (
    add_three_phase_grid,
    add_three_phase_line_impedance,
    sequence_components,
    instantaneous_power_3phase,
    voltage_unbalance_factor,
)
from .magnetic import (
    CoreMaterial,
    core_material,
    list_core_materials,
    steinmetz_loss_density,
    igse_loss_density,
    core_loss,
    CoreLossElements,
    fit_core_loss_elements,
)
from .switchgear import (
    add_rc_snubber,
    make_thyristor_switch_fn,
    make_fuse_switch_fn,
)
from .motors import (
    Mechanical,
    DcMotor,
    PMSM,
    BLDC,
    InductionMotor,
    MotorObserverBundle,
    add_dc_motor,
    make_dc_motor_observer,
    add_pmsm,
    make_pmsm_observer,
    add_bldc,
    make_bldc_observer,
    add_induction_motor,
    make_induction_motor_observer,
    im_parameters_from_nameplate,
)
from .observers import (
    SlidingModeObserver,
    FluxMRASObserver,
)
from .hysteresis import (
    JilesAthertonParams,
    JilesAthertonModel,
    reference_material,
    list_reference_materials,
    compute_bh_loop,
    core_loss_jiles_atherton,
    fit_ja_from_bh_curve,
    BHLoopResult,
    HystereticInductor,
    add_hysteretic_inductor,
    make_hysteretic_inductor_observer,
)
# DSED public subpackage — bound as a namespace attribute so users
# can write `pulsim.dsed.run_user_lti(...)`. The PEP 562
# `__getattr__` at the bottom of this module would otherwise reject
# the access with the v1-migration error. v1.6.3 demoted the
# pure-Python schedulers to `python/tests/_dsed_reference/`; the
# public `pulsim.dsed` surface is now just `run_user_lti` + the
# `CircuitBuilderAdapter` for Bridge.10 advanced users.
from . import dsed as dsed  # noqa: F401  (re-export submodule)
# Phase 4 C.5: the parts library — pulsim.lib.igbt('IKW40N120T2'),
# pulsim.lib.import_plecs_xml(path).
from . import lib as lib  # noqa: F401  (re-export submodule)
from .yaml_chain import wire_chain_from_yaml
from .integrators import (
    AdaptiveSolution,
    DormandPrince5,
    RadauIIA3,
)
from .spice_import import (
    SpiceElement,
    parse_spice_value,
    parse_spice_netlist,
    spice_to_builder,
)
# add-power-mosfet-datasheet-device: charge laws, double pulse, fitters.
from ._pulsim import ChannelTable, ChargeLaw, ChargeTable  # type: ignore[import-not-found]
from ._pulsim import FluxMapDQ  # type: ignore[import-not-found]
# add-in-kernel-event-losses: kernel datasheet tables (LossTable.to_kernel()).
from ._pulsim import ConductionTable, LossTable3D  # type: ignore[import-not-found]
from . import datasheet as datasheet  # noqa: F401  (re-export submodule)
from .double_pulse import DoublePulseResult, double_pulse_metrics, double_pulse_test
from .stream import LiveStream, NativeLiveStream
from ._exact_route import exact_route
from ._fields import device_fields
from .electrothermal import (
    TempCoResistance,
    make_bidirectional_observer,
    runaway_margin,
)
from .loss_tables import LossTable
from .losses import (
    LossAccumulator,
    EfficiencyCalculator,
    device_loss_summary,
    average_power_at_node,
)
# Custom-code block ("C block"): user code (Python / C / C++) wired to
# the circuit, running at its own sample time.
from .c_block import (
    add_c_block, CBlockHandle, CBLOCK_ABI, wire_c_blocks_from_yaml)
from .c_export import export_c, CExport
# External devices: equations to C (SymPy, the `codegen` extra) and the free
# function add_external_device(builder, ..., lib= | code=).
from . import xdev as xdev  # noqa: F401  (re-export submodule)
from .xdev import add_external_device
# Records the true per-step switch mask at simulate-time so closed-loop
# loss/thermal summaries don't re-evaluate a stateful switch_fn post-hoc.
from ._result_views import SwitchMaskRecorder
# MMC re-exports — kept as top-level attributes for backward
# compatibility but EXCLUDED from `__all__` so `dir(p)` and
# `from pulsim import *` stay focused on the everyday surface.
# MMC users either name them explicitly (`from pulsim import
# MmcArmAverage`) or qualify via the submodule
# (`from pulsim.mmc import ...`). A `noqa: F401` comment quiets the
# linter on these intentional unused imports.
from .mmc import (
    MmcArmAverageParams,  # noqa: F401
    MmcArmAverageResult,  # noqa: F401
    mmc_arm_average_step,  # noqa: F401
    simulate_mmc_arm_average,  # noqa: F401
    # Builder-side wiring (Phase 20.4).
    MmcArmAverage,  # noqa: F401
    add_mmc_arm_average,  # noqa: F401
    make_mmc_arm_observer,  # noqa: F401
    make_mmc_arms_observer,  # noqa: F401
    # Three-phase DC/AC topology helper (Phase 20.4 step 2).
    MmcThreePhaseDcAc,  # noqa: F401
    add_mmc_three_phase_dc_ac,  # noqa: F401
    # L1 multilevel arm — Phase 20.5.
    MmcArmMultilevelParams,  # noqa: F401
    MmcArmMultilevelResult,  # noqa: F401
    ps_pwm_switching_function,  # noqa: F401
    ipd_switching_function,  # noqa: F401
    mmc_arm_multilevel_step,  # noqa: F401
    simulate_mmc_arm_multilevel,  # noqa: F401
    # L2 SM-equivalent arm (dead-time aware) — Phase 20.6.
    MmcArmEquivalentParams,  # noqa: F401
    MmcArmEquivalentState,  # noqa: F401
    MmcArmEquivalentResult,  # noqa: F401
    make_l2_state,  # noqa: F401
    mmc_arm_equivalent_step,  # noqa: F401
    simulate_mmc_arm_equivalent,  # noqa: F401
    # L3 detailed (per-SM balancing) — Phase 20.7.
    MmcArmDetailedParams,  # noqa: F401
    MmcArmDetailedState,  # noqa: F401
    MmcArmDetailedResult,  # noqa: F401
    make_l3_state,  # noqa: F401
    mmc_arm_detailed_step,  # noqa: F401
    simulate_mmc_arm_detailed,  # noqa: F401
    # Builder integration for L1/L2/L3 — Phase 20.8.
    MmcArmMultilevel,  # noqa: F401
    add_mmc_arm_multilevel,  # noqa: F401
    make_mmc_arm_multilevel_observer,  # noqa: F401
    make_mmc_arm_multilevel_observers,  # noqa: F401
    MmcArmEquivalent,  # noqa: F401
    add_mmc_arm_equivalent,  # noqa: F401
    make_mmc_arm_equivalent_observer,  # noqa: F401
    make_mmc_arm_equivalent_observers,  # noqa: F401
    MmcArmDetailed,  # noqa: F401
    add_mmc_arm_detailed,  # noqa: F401
    make_mmc_arm_detailed_observer,  # noqa: F401
    make_mmc_arm_detailed_observers,  # noqa: F401
)

# v2.0 Phase 4 — sampled-data frequency response (audit F.2).
from .sampled_ac import (
    frequency_response,  # noqa: F401
    FrequencyResponse,  # noqa: F401
)

# v2.0 Phase 4 — periodic steady state by shooting on the
# monodromy map (audit F.2).
from .steady_state import (
    steady_state,  # noqa: F401
    SteadyStateResult,  # noqa: F401
)
from .periodic_steady_state import (
    periodic_steady_state,  # noqa: F401
    periodic_steady_state_supported,  # noqa: F401
    PeriodicSteadyStateResult,  # noqa: F401
    SampledModel,  # noqa: F401
)
# add-parameter-sensitivities — exact gradients on the dsed path.
from .sensitivity import (
    value_and_grad,  # noqa: F401
    KpiValue,  # noqa: F401
    SensitivityResult,  # noqa: F401
)

# v2.0 Phase 3 — subsystems: define once, instantiate many, with
# scoped names (audit A.7). Pure builder-level; the kernel never
# learns about hierarchy because instantiation FLATTENS.
from .subsystem import (
    Subsystem,  # noqa: F401
    SubsystemInstance,  # noqa: F401
    ScopedBuilder,  # noqa: F401
    define_subsystem,  # noqa: F401
)

# v2.0 Phase 3 — GGJ Thevenin arm (exact aggregation; supersedes the
# delayed co-simulation L3 path for fixed-step pwl runs).
from .mmc_thevenin import (
    MmcThevArm,  # noqa: F401
    add_mmc_thevenin_arm,  # noqa: F401
)

# Schematic renderer — optional, gated behind `[schematic]` extras
# (schemdraw + networkx + cairosvg + anthropic). Importing the
# submodule does NOT require the heavy deps; render/layout calls
# raise a clear ImportError pointing at the install command.
from . import schematic  # noqa: F401

# LiveScope is optional (pyqtgraph + a Qt binding) and slow to import
# (about half of `import pulsim`), so `pulsim.LiveScope` is resolved on
# first access by the module `__getattr__` below; `import pulsim` never
# imports `pulsim.scope`. Availability is probed without importing.
try:
    import importlib.util as _ilu
    _HAS_SCOPE = _ilu.find_spec("pyqtgraph") is not None
except ValueError:  # already in sys.modules without a __spec__ (a stub)
    import sys as _sys
    _HAS_SCOPE = _sys.modules.get("pyqtgraph") is not None

# Importing the ``pulsim.scope`` submodule makes the import system bind
# the *module* to the package attribute ``scope``, which silently replaced
# the ``pulsim.scope(builder, result, ...)`` plotting function imported
# from ``.plot`` -- ``p.scope(...)`` then raised ``TypeError: 'module'
# object is not callable``. The package refuses that one rebinding (see
# `_PulsimModule` at the end of this file), so ``import pulsim.scope``
# and ``from pulsim.scope import LiveScope`` work at any time and leave
# the function in place. (``import pulsim.scope as m`` resolves the
# attribute first and therefore yields the function; use
# ``from pulsim.scope import LiveScope`` or ``pulsim.LiveScope``.)
from .plot import scope  # noqa: E402,F811

# The usage guide (AI_GUIDE.md). Only the accessor is imported here, never
# the ``pulsim.guide`` CLI module: importing it eagerly would make
# ``python -m pulsim.guide`` warn that the module is already loaded.
from ._ai_guide import ai_guide  # noqa: E402



__all__ = [
    "NominalWarning",
    "ResolutionWarning",
    "SourceTermWarning",
    "ai_guide",
    "schematic",          # the renderer subpackage (a module, on purpose)
    "get_include",
    "add_external_device",
    "Circuit",
    "CircuitBuilder",
    "Parameter",
    "Graph",
    "DevicePool",
    "SwitchStateMask",
    "shockley_saturation_current_at",
    "shockley_voltage_for_current",
    "thermal_voltage",
    "PwlStateSpaceCache",
    "SimulationOptions",
    "DevicePath",
    "SimulationResult",
    "GridKind",
    "RunStats",
    "CommutationEvent",
    "PreflightFinding",
    "PreflightIssue",
    "PreflightOptions",
    "PreflightReport",
    "run_transient",
    "IdealDiodeParams",
    "LoadedCircuit",
    "load_yaml_string",
    "load_yaml_file",
    "NativePwm2Switch",
    "NativeMultiMaskPwm",
    "wire_chain_from_yaml",
    "make_pwm_switch_fn",
    "DutyRegister",
    "make_carrier_pwm_fn",
    "make_edge_list_fn",
    "make_phase_control_fn",
    "make_constant_switch_fn",
    "make_dead_time_pwm_pair_fn",
    "make_spwm_pair_fn",
    "ThreePhaseLegIndices",
    "make_three_phase_spwm_fn",
    "make_phase_shift_full_bridge_fn",
    "make_combined_switch_fn",
    "SwitchSchedule",
    # Proposal #3.3 ergonomics — high-level entry point.
    "simulate",
    # add-exact-propagator-strategy D11 (report only).
    "exact_route",
    "device_fields",
    # add-python-named-lookups (v1.5).
    "NameNotFoundError",
    # add-python-builder-ergonomics (v1.5).
    "Cancelled",
    "RetiredDeviceError",
    "SimulationAborted",
    "NewtonRoundoffBudgetExceeded",
    "ConvergenceError",
    "periodic_steady_state_supported",
    "UnsupportedError",
    "PulsimError",
    "OptionsError",
    "NetlistError",
    "suggest_nominals",
    "SingularError",
    "InternalError",
    "NonFiniteControlError",
    "ControlGraphBuildError",
    "value_and_grad",
    "KpiValue",
    "SensitivityResult",
    "engine_capabilities",
    "option_capabilities",
    "RunOptions",
    "Simulation",
    # Closed-loop control building blocks (Phase 2 + add-python-closed-loop-helper v1.5).
    "PIController",
    "ClosedLoop",
    "bind_pi_to_switch",
    "bind_pi_to_duty_callable",
    "PIDController",
    "Comparator",
    "RateLimiter",
    "SampleHold",
    "FirstOrderLowPass",
    "LookupTable1D",
    "MovingAverageFilter",
    # Math blocks (v1 parity Phase A.1)
    "Gain", "Sum", "Subtract", "MathBlock",
    # Standalone control blocks (v1 parity Phase A.1)
    "Integrator", "Differentiator", "TransferFunction",
    "StateMachine", "OpAmp",
    # Signal-shaping (v1 parity Phase A.1)
    "Limiter", "DelayBlock",
    # Modulation (v1 parity Phase A.1)
    "PwmGenerator", "SpaceVectorModulator",
    # Transforms (v1 parity Phase A.1)
    "ClarkeTransform", "InverseClarkeTransform",
    "ParkTransform", "InverseParkTransform",
    # Sync (v1 parity Phase A.1)
    "PLL",
    # Routing (v1 parity Phase A.1)
    "SignalMux", "SignalDemux",
    # Auto-tuning helpers (loop-shaping from a measured Bode).
    "tune_pi_from_bode",
    "loop_gain",
    "phase_margin_from_loop",
    "gain_margin_from_loop",
    # AC small-signal analysis (swept-sine Bode).
    "AcSweepResult",
    "run_ac_sweep",
    "extract_phasor",
    "plot_bode",
    "plot_nyquist",
    "stability_margins",
    "save_freq_response",
    # Discovery helpers (introspect the available surface).
    "catalog",
    "example",
    "tour",
    "list_topologies",
    # Plot helpers (one-line waveform + multi-panel).
    "scope",
    "scope_grid",
    "plot_currents",
    "scope_fft",
    "compare",
    # Mixed-domain block-chain executor (v1 parity Phase A.1 stage 2).
    "MixedDomainBlockChain",
    "BlockSpec",
    "parse_block_chain",
    "PythonBlock",
    "Rate",
    "Continuous",
    # DC operating-point strategies (v1 parity Phase A.2).
    "compute_dc_op",
    "PseudoTransientConfig",
    "SettleConfig",
    "SourceStepConfig",
    # Fast frequency sweep via impulse-response (v1 parity Phase A.3).
    "MnaSweepResult",
    "run_mna_sweep",
    # Adaptive (variable-step) transient driver (Phase B.1).
    "AdaptiveResult",
    "run_transient_adaptive",
    # Parameter sweep + Monte Carlo (Phase E.3).
    "SweepResult",
    "sweep",
    "monte_carlo",
    "sweep_path_aware",
    "monte_carlo_path_aware",
    # Periodic steady-state shooting (documented in the migration
    # guide since v1.5; exported as of Phase 0).
    "PeriodicShootingResult",
    "run_periodic_shooting",
    # Time-weighted statistics (correct on variable-step grids).
    "TimeStats",
    "time_window",
    "time_average",
    "EventRows",
    "GridWarning",
    "Signal",
    "Probes",
    "RecordOptions",
    "Decimate",
    "Period",
    "Recorder",
    "Recording",
    "time_rms",
    "steady_state_stats",
    "with_event_limits",
    # KPI gates + baselines (Phase E.5).
    "KpiGate",
    "KpiReport",
    "KpiCheckResult",
    "load_baseline",
    "save_baseline",
    # Snubber advisor (Phase E.8).
    "SnubberRecommendation",
    "predict_overshoot",
    "recommend_snubber",
    # Thermal Foster networks + electro-thermal co-sim (Phase C.1).
    "FosterStage",
    "CauerStage",
    "fit_foster_from_zth",
    "predict_zth_curve",
    "compute_temperature",
    "add_foster_network",
    "add_cauer_thermal_network",
    "make_thermal_observer",
    "device_thermal_summary",
    "ThermalLimitMonitor",
    # Switch-mask recorder — exact masks for closed-loop loss/thermal.
    "SwitchMaskRecorder",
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
    # PSIM/PLECS-style JIT control block (Numba — optional dep).
    "FastBlock",
    "fast_block",
    # Solver options bundle (v1.5 ergonomics — bundles 11 advanced
    # kernel knobs into one dataclass so `simulate()`'s top-level
    # signature stays focused on the everyday kwargs).
    "SolverOptions",
    # SMPS topology factories (v1.5 ergonomics).
    "BuckResult",
    "BoostResult",
    "FlybackResult",
    "BridgeRectifierResult",
    "ThreePhaseVsiResult",
    "ThreePhaseRLLoadResult",
    "add_buck",
    "add_boost",
    "add_flyback",
    "add_bridge_rectifier",
    "add_three_phase_vsi",
    "add_three_phase_rl_load",
    # Three-phase grid helpers (Phase C.2).
    "add_three_phase_grid",
    "add_three_phase_line_impedance",
    "sequence_components",
    "instantaneous_power_3phase",
    "voltage_unbalance_factor",
    # Magnetic core-loss models (Phase C.3).
    "CoreMaterial",
    "core_material",
    "list_core_materials",
    "steinmetz_loss_density",
    "igse_loss_density",
    "core_loss",
    "CoreLossElements",
    "fit_core_loss_elements",
    # Switchgear & protection (Phase C.4).
    "add_rc_snubber",
    "make_thyristor_switch_fn",
    "make_fuse_switch_fn",
    # Electromechanical motor models (Phase D).
    "Mechanical",
    "DcMotor",
    "PMSM",
    "BLDC",
    "InductionMotor",
    "add_dc_motor",
    "make_dc_motor_observer",
    "MotorObserverBundle",
    "add_pmsm",
    "make_pmsm_observer",
    "add_bldc",
    "make_bldc_observer",
    "add_induction_motor",
    "make_induction_motor_observer",
    "im_parameters_from_nameplate",
    # Sensorless observers (Phase 2.3).
    "SlidingModeObserver",
    "FluxMRASObserver",
    # Magnetic hysteresis — Jiles-Atherton (Phase 2.2).
    "JilesAthertonParams",
    "JilesAthertonModel",
    "reference_material",
    "list_reference_materials",
    "compute_bh_loop",
    "core_loss_jiles_atherton",
    "fit_ja_from_bh_curve",
    "BHLoopResult",
    "HystereticInductor",
    "add_hysteretic_inductor",
    "make_hysteretic_inductor_observer",
    # Adaptive RK integrators (Phase 2.4).
    "AdaptiveSolution",
    "DormandPrince5",
    "RadauIIA3",
    # SPICE netlist import (Phase E.10).
    "SpiceElement",
    "parse_spice_value",
    "parse_spice_netlist",
    "spice_to_builder",
    "ChargeLaw",
    "ChannelTable",
    "ChargeTable",
    "FluxMapDQ",
    "LossTable3D",
    "ConductionTable",
    "DoublePulseResult",
    "double_pulse_metrics",
    "double_pulse_test",
    # Live streaming output + cancellation (foundation for GUI scope).
    "LiveStream",
    "NativeLiveStream",
    # Post-hoc loss + efficiency helpers (parity with v1 surface).
    "LossAccumulator",
    "LossTable",
    "TempCoResistance",
    "make_bidirectional_observer",
    "runaway_margin",
    "EfficiencyCalculator",
    "device_loss_summary",
    "average_power_at_node",
    # Custom-code block (C block).
    "add_c_block",
    "CBlockHandle",
    "CBLOCK_ABI",
    "wire_c_blocks_from_yaml",
    "export_c",
    "CExport",
    # Modular Multilevel Converter (Phase 20) helpers live as
    # top-level attributes for backward compatibility, but are
    # excluded from `__all__` so `from pulsim import *` and
    # `dir(pulsim)`-driven completion stay focused on the
    # everyday surface. MMC users still import them directly:
    #
    #     from pulsim import MmcArmAverage, add_mmc_arm_average
    #
    # or namespace-qualify via the dedicated submodule:
    #
    #     from pulsim.mmc import MmcArmDetailed, simulate_mmc_arm_average
    #
    # 40+ MMC symbols intentionally NOT listed here.
]

if _HAS_SCOPE:
    __all__.append("LiveScope")


# add-python-builder-ergonomics (v1.5) — patch IC + alias helpers onto
# CircuitBuilder, define Cancelled exception, expose simulate-wrapped
# analyses with `should_continue` cancellation.
from . import _builder_ergonomics as _berg
from ._circuit_ir import KERNEL_RUN as _KERNEL_RUN, PWL_RECIPE as _PWL_RECIPE
from ._circuit_ir import RunPlan, Tie, c_blocks_of as _c_blocks_of
from .c_block import drives_switches as _c_block_drives_switches
from . import _plan as _planning  # add-kernel-simulation-object Stage A
from ._circuit_ir import install as _install_parameters
_berg.install(CircuitBuilder)
_install_parameters(CircuitBuilder)  # after _berg: wraps its add_* too


# add-fixed-step-resolution-diagnostics thresholds (design D3).
_RESOLUTION_LTE_MAX = 1e-2
_RESOLUTION_UNESTIMATED_MAX = 0.5


def _warn_unlocated_edges(res):
    """Fixed-step loop counters that mean a less accurate step: say so once.

    * ``unlocated_gate_steps`` (review M3 / L4, F-SB-2): gate changes of a
      switch_fn without an edge oracle that were not bisected (more than
      eight in one step). The others are bisected to ``split_snap*dt`` and
      split at (``n_gate_events_bisected``; a pulse that opens and closes
      between two grid samples is not seen);
    * ``split_event_overflows`` (L5): steps with more events than the
      split takes; the rest were taken unsplit (first order there);
    * ``n_gate_events_unresolved`` (tasks 3.4/5.5): step events (gate
      edges, source and declared b_extra_fn jumps) merged into an earlier
      one closer than ``split_snap*dt``;
    * ``stage2_retry_failures`` (M3): restart stage-2 backward-Euler
      re-tries that failed, so the SDIRK stage 2 they were checking was
      kept (it may carry an overshoot of the diode mode change).
    """
    # res.counters, not getattr(..., None) or {}: a pwl result always has the dict, and the
    # 6 bytecodes saved pay for the right-limit check (test_simulate_overhead's pwl ceiling)
    c = res.counters
    if res.n_right_limit_fallbacks:
        _warn_right_limit_fallbacks(res)
    n = c.get("unlocated_gate_steps", 0)
    if n:
        _planning.emit("unlocated_edges",
            f"simulate(enable_substep_state_correction=True): {n} gate "
            "change(s) came from a switch_fn without next_edge_after(t) "
            "and could not be located inside the step (more than eight in "
            "one step); each was taken at the next grid point (first order "
            "there). Reduce dt or give the schedule an oracle "
            "(make_pwm_switch_fn & co. have one). See res.counters.",
            UserWarning, stacklevel=4)
    n = c.get("split_event_overflows", 0)
    if n:
        _planning.emit("unlocated_edges",
            f"simulate(enable_substep_state_correction=True): {n} step(s) "
            "had more events than the event split takes (8 per step); "
            "the events beyond it were taken unsplit, first order there. "
            "Reduce dt. See res.counters['split_event_overflows'].",
            UserWarning, stacklevel=4)
    n = c.get("n_gate_events_unresolved", 0)
    if n:
        _planning.emit("unlocated_edges",
            f"simulate(enable_substep_state_correction=True): {n} step "
            "event(s) fell closer than split_snap*dt to an earlier one and "
            "were merged into it (a gate pulse or a source / b_extra_fn jump "
            "that close is lost). "
            "Reduce dt. See res.counters['n_gate_events_unresolved'].",
            UserWarning, stacklevel=4)
    n = c.get("stage2_retry_failures", 0)
    if n:
        _planning.emit("unlocated_edges",
            f"simulate(discontinuity_restart=True): {n} restart step(s) "
            "changed a diode's mode in SDIRK stage 2 and the backward-Euler "
            "re-try that checks it failed; the SDIRK stage 2 was kept and "
            "may overshoot the mode change. Reduce dt. See "
            "res.counters['stage2_retry_failures'].",
            UserWarning, stacklevel=4)
    n = c.get("newton_tie_accepts", 0)
    if n:
        _warn_newton_tie(res, n, c.get("newton_tie_residual_max", 0.0))


def _warn_newton_tie(res, n, worst) -> None:
    """The fixed engine's last retry (nonlinear_solve.hpp, NewtonTieRetry):
    ``n`` solves that would have aborted the run were accepted with an
    isolated island's preflight tie stiffened to 1 kOhm, leaving at most
    ``worst`` amperes on the original equations. Said once per run, and
    kept in ``res.diagnostics['newton_tie']``."""
    try:
        res.diagnostics = {**(getattr(res, "diagnostics", None) or {}),
                           "newton_tie": {"accepts": int(n),
                                          "residual_max": float(worst)}}
    except AttributeError:  # pragma: no cover - a result without attributes
        pass
    _planning.emit("newton_tie",
        f"simulate(): {n} Newton solve(s) that would have aborted the run "
        f"were accepted with the floating subnet tied: the preflight's tie "
        f"to ground of an isolated subnet (a transformer secondary, say) was "
        f"stiffened to 1 kOhm for those solves. As that subnet's only path "
        f"to ground the tie carries no current in exact arithmetic; in the "
        f"computed solution it left at most {worst:.3g} A on the original "
        f"equations, accepted under the scale-relative residual test the "
        f"solver already uses; the tie, not the circuit, set that subnet's "
        f"potential there. To remove the approximation, connect the floating "
        f"subnet (a rectifier output's negative rail, say) to ground through "
        f"an explicit resistor. See res.counters['newton_tie_accepts'].",
        RuntimeWarning, stacklevel=5)


def _resolution_flagged(res) -> bool:
    """True when :func:`_warn_resolution` warns for this run."""
    rd = getattr(res, "resolution", None)
    return rd is not None and bool(
        rd.lte_max > _RESOLUTION_LTE_MAX or list(rd.ringing)
        or rd.unestimated_fraction > _RESOLUTION_UNESTIMATED_MAX)


def _warn_resolution(builder, res, dt):
    """One ResolutionWarning per run (see ResolutionWarning)."""
    if not _resolution_flagged(res):
        return
    rd = res.resolution
    ring = list(rd.ringing)
    unest = rd.unestimated_fraction > _RESOLUTION_UNESTIMATED_MAX
    lines = []
    if rd.lte_max > _RESOLUTION_LTE_MAX:
        name = builder.graph.branch_name(rd.lte_branch) or \
            f"branch #{rd.lte_branch}"
        lines.append(
            f"  * {name}: estimated truncation {rd.lte_max:.3g} of its "
            f"peak in one step, at t = {rd.lte_time:.6g} s.")
    if ring:
        try:
            names = builder.state_var_names()
        except (AttributeError, TypeError):  # test doubles without names
            names = []
        worst = max(ring, key=lambda r: r.length)
        nm = names[worst.var] if worst.var < len(names) else \
            f"x[{worst.var}]"
        lines.append(
            f"  * {nm}: {worst.length} sign-alternating steps from "
            f"t = {worst.t_start:.6g} s (largest step change "
            f"{worst.max_delta:.4g}); {len(ring)} such run(s) in all.")
    if unest:
        lines.append(
            f"  * {rd.unestimated_fraction:.0%} of the steps could not be "
            "estimated (a mask change, restart, split or source jump "
            "within three steps): the run is not shown to be resolved.")
    _planning.emit("resolution",
        f"simulate(): dt = {dt:.4g} s does not resolve this circuit "
        "(fixed-step engine).\n" + "\n".join(lines) +
        "\n  Reduce dt, or omit dt to let the variable-step engine "
        "choose. The estimate is not an error bound. Details: "
        "res.resolution.",
        ResolutionWarning, stacklevel=4)


class ResolutionWarning(UserWarning):
    """A fixed-step (`pwl`) run whose `dt` does not resolve the circuit:
    a large truncation estimate or a Nyquist alternation
    (`res.resolution`). Silence with
    ``warnings.filterwarnings("ignore", category=pulsim.ResolutionWarning)``
    or by leaving ``resolution_diagnostics`` off (the default)."""


class NominalWarning(UserWarning):
    """A warning about declared nominal values (``set_nominal``): a nominal
    the run capped because nothing of its kind came within a tenth of it, or
    a raw kernel entry that does not read them. Silence with
    ``warnings.filterwarnings("ignore", category=pulsim.NominalWarning)``."""

_PKG_DIR = __import__("os").path.join(__import__("os").path.dirname(__file__), "")


class SourceTermWarning(UserWarning):
    """A ``b_extra_fn`` declared ``interpolate_between_steps = True`` that a
    run does not apply: the declaration is read by the fixed-step engine
    (``'pwl'``) only, and only when every summed part declares it. The run
    then reads the function at its own instants, as without the declaration.
    """


def _drop_b_extra_linear(fn, why):
    """One SourceTermWarning when `fn` declares the line and `why` drops it."""
    if getattr(fn, "interpolate_between_steps", False):
        # attributed to the first caller outside the package (the paths differ in depth)
        f, d = _sys._getframe(0), 0
        while f is not None and f.f_code.co_filename.startswith(_PKG_DIR):
            f, d = f.f_back, d + 1
        _planning.emit(
            "b_extra_linear",
            f"b_extra_fn.interpolate_between_steps is not applied: {why}. "
            "b_extra_fn is read at the run's own instants instead (as "
            "without the declaration).",
            SourceTermWarning, stacklevel=d + 1)


Cancelled = _berg.Cancelled
RetiredDeviceError = _berg.RetiredDeviceError


def _yaml_retired_as_retired_error(native):
    import functools

    @functools.wraps(native)
    def load(*args, **kwargs):
        try:
            return native(*args, **kwargs)
        except RuntimeError as e:
            # The C++ loader's refusal of a retired type stays a
            # RuntimeError (every YAML refusal is) and is also the
            # builder's RetiredDeviceError, so one except catches both.
            if " is retired: " in str(e) and not isinstance(
                    e, RetiredDeviceError):
                raise _berg.RetiredYamlDeviceError(str(e)) from None
            raise
    return load


load_yaml_string = _yaml_retired_as_retired_error(load_yaml_string)
load_yaml_file = _yaml_retired_as_retired_error(load_yaml_file)
from ._refusal import unsupported as _unsupported  # noqa: E402
from ._refusal import _UnsupportedNotImplemented  # noqa: E402
from ._control_plan import compose_control as _compose_control  # noqa: E402
from ._control_plan import make_combined_switch_fn  # noqa: E402  (records the known bits)
from ._control_plan import monitor_flags as _monitor_flags  # noqa: E402
from ._control_state import save_into as _save_control_state  # noqa: E402
from ._pulsim import RunOptions  # type: ignore[import-not-found]  # noqa: E402
from . import _run_options as _ro  # noqa: E402
# Module handles for simulate()'s hot path (an in-function `from . import`
# costs an import-machinery round trip on every call).
from . import _pulsim as _pulsim_module  # type: ignore[import-not-found]  # noqa: E402
from . import _dsed_dispatch as _dsed_dispatch_module  # noqa: E402
from ._run_options import option_capabilities  # noqa: E402
from ._simulation import Simulation  # noqa: E402

# add-mna-native-machines: CircuitBuilder.add_dc_machine (a linear
# composite of existing kernel elements, solved inside the matrix).
from . import machines as _machines  # noqa: E402
_machines.install(CircuitBuilder)
FluxMapDQ.from_tables = staticmethod(_machines.flux_map_from_tables)  # type: ignore[attr-defined]

# add-realistic-passives: esr / esl / c_par / rac keywords on
# add_capacitor / add_inductor and add_transmission_line (composites).
from . import passives as _passives  # noqa: E402
_passives.install(CircuitBuilder)



# add-kernel-simulation-object 8.1: the exception hierarchy's one home.
from .errors import NameNotFoundError, NetlistError, SingularError  # noqa: E402


def _result_v(self, name: str, t=None):
    """Return the node-voltage trace for ``name``.

    A row stored at an event is its LEFT limit (every engine): a plain
    trapezoid of this trace across an event draws the jump as a ramp to
    the next row (-0.21 % on a bridge rectifier's average diode current,
    ``engine='exact'``). Average or integrate with ``result.avg`` /
    ``result.rms`` / ``result.integral`` (``"v(name)"``) instead, or read
    the recorders; ``pulsim.with_event_limits(result)`` is for plots and
    peaks, not integrals.

    See :class:`NameNotFoundError` for the typed error raised on
    unknown names. The result wrapper stores the source
    :class:`CircuitBuilder` as ``self._builder`` so name lookup
    works without forcing callers to re-pass it.

    Parameters
    ----------
    name : str
        Node name passed to ``CircuitBuilder.add_*`` (or a
        registered alias when alias support is enabled). A ground
        name (``"gnd"``, ``"GND"``, ``"0"``) returns zeros.
    t : int | slice | array-like, optional
        SAMPLE selection (an index into ``times``, not a time).
        ``None`` (default) returns the full per-sample trace as a
        ``numpy.ndarray``; when the stored times are not a uniform
        grid (trbdf2, the exact engine) a :class:`pulsim.Signal`, whose
        ``.avg()`` / ``.rms()`` are time-weighted and whose ``.mean()``
        / ``.std()`` warn (:class:`pulsim.GridWarning`). An ``int``
        returns a scalar ``float``. For the value at a time use
        ``np.interp(t, res.times, res.v(name))``.
    """
    import numpy as _np
    builder = getattr(self, "_builder", None)
    if builder is None:
        raise RuntimeError(
            "SimulationResult.v requires the result to carry a "
            "_builder reference. Use pulsim.simulate(...) so the "
            "wrapper is attached automatically, or set "
            "result._builder = builder by hand."
        )
    # add-python-builder-ergonomics: consult the alias map first.
    # If `name` is a registered alias for a node, route through to
    # the canonical name's node_id_of.
    alias = builder._resolve_alias(name) if hasattr(
        builder, "_resolve_alias") else None
    if alias is not None and alias[0] == "node":
        name = alias[1]
    try:
        idx = builder.node_id_of(name)
    except IndexError:
        # Pulsim's Graph exposes nodes as a list of dicts
        # ``[{"id": int, "name": str}, ...]``. We walk it to suggest
        # close matches when a typo lands here.
        candidates: list[str] = []
        try:
            for node in builder.graph.nodes:
                n_name = node.get("name") if isinstance(node, dict) \
                          else getattr(node, "name", "")
                if n_name:
                    candidates.append(str(n_name))
        except (AttributeError, TypeError):  # a graph without named nodes
            pass
        import difflib as _difflib
        sugg = _difflib.get_close_matches(name, candidates, n=3, cutoff=0.6)
        raise NameNotFoundError(name, "node", sugg) from None
    states = _np.asarray(self.states)
    if idx < 0:
        # Ground ("gnd", "GND", "0") is the reference, not a state:
        # node_id_of returns -1 for it, and states[:, -1] is the LAST
        # state column (a branch current), which this used to return.
        col = _np.zeros(states.shape[0], dtype=float)
        return _signal_of(self, col) if t is None else col[t]
    # `states` is a READ-ONLY zero-copy view over the kernel buffer
    # (v2.0). A per-signal trace is small (one column), and v1.x
    # handed back a writable owned array here — so copy the column
    # out rather than leaking read-onlyness (and a reference pinning
    # the whole run) into `res.v(...)`.
    col = _np.array(states[:, idx], dtype=float)
    if t is None:
        return _signal_of(self, col)   # 9.1: a Signal on a non-uniform grid
    return col[t]


def _branch_current(self, name: str, t=None, *, port=None, _smooth=False):
    """Return the branch-current trace for ``name``.

    A row stored at an event is its LEFT limit (every engine): a plain
    trapezoid of this trace across an event draws the jump as a ramp to
    the next row (-0.21 % on a bridge rectifier's average diode current,
    ``engine='exact'``). Average or integrate with ``result.avg`` /
    ``result.rms`` / ``result.integral`` (``"i(name)"``) instead, or read
    the recorders / :func:`device_loss_summary`;
    ``pulsim.with_event_limits(result)`` is for plots and peaks, not
    integrals. On ``trbdf2`` ``result.avg`` starts each step at a diode
    event's right limit and the loss summary at the stored row; there the
    summary is the closer reading (``docs/known-limitations.md``).

    ``result.i()`` aims at the PLECS-style output-equation convention:
    the simulator's state vector ``x`` is the small set of MNA
    natives (node voltages + augmented inductor / voltage-source
    currents), and any branch current is a deterministic function of
    that state plus the device's stored params + (for switched
    devices) the active switch mask. Reading any current is therefore
    a per-step evaluation of that function — no need for sentinel
    probes or sense resistors in the topology.

    Supported branch kinds and their reconstruction:

    +----------------------------+-----------------------------------------+
    | kind                        | ``i(t)``                                |
    +============================+=========================================+
    | ``inductor``               | ``states[:, branch_var_id_for_inductor]`` |
    | ``voltage_source``         | ``states[:, branch_var_id_for_source]`` |
    | ``pwm_voltage_source``     | ditto                                   |
    | ``sine_voltage_source``    | ditto                                   |
    | ``pulse_voltage_source``   | ditto                                   |
    | ``resistor``               | ``(V_from − V_to) / R_ohms``            |
    | ``capacitor``              | the committed companion current, with   |
    |                            | ``record_currents=`` (refused without); |
    |                            | ``C·dv/dt``: ``res.derived.i_smooth``   |
    | ``current_source``         | constant ``I`` from params              |
    | ``sine_current_source``,   | the source's value at each sample time  |
    | ``pulse_current_source``,  | (positive OUT of ``n_pos``, as for      |
    | ``pwl_current_source``     | ``current_source``)                     |
    | ``vccs``                   | ``gm·(V_in_pos − V_in_neg)`` out of     |
    |                            | ``n_pos``                               |
    | ``cccs``                   | ``gain·i(control)`` out of ``n_pos``    |
    | ``ccvs``                   | its branch unknown (a voltage source)   |
    | ``gyrator``                | ``port=2`` (default): ``i_2 = −g·v_1``; |
    |                            | ``port=1``: ``i_1 = g·v_2``; both INTO  |
    |                            | the device at ``p1_pos`` / ``p2_pos``   |
    | ``diode`` (PWL switched)   | ``g_on·(V_from − V_to − V_f)`` on       |
    |                            | samples the solver stamped the diode    |
    |                            | ON, ``g_off·(V_from − V_to)`` otherwise |
    |                            | (the kernel's per-sample                |
    |                            | ``switch_states`` record; NOT           |
    |                            | ``v_D > V_th`` — V_th is a commutation  |
    |                            | threshold, V_f the forward drop)        |
    | ``switch``                 | ``(V_from − V_to)·G`` where             |
    |                            | ``G = g_on`` when the recorded stamped  |
    |                            | mask bit is set, ``g_off`` otherwise    |
    | ``mosfet_level1``,         | the kernel's device law at each stored  |
    | ``igbt_level1`` (no tail), | state (``static_device_readings``):     |
    | ``nonlinear_diode``,       | drain / collector / anode current       |
    | ``shockley_diode``         |                                         |
    | ``lauritzen_diode``,       | the kernel's pin current recorded at    |
    | ``nonlinear_capacitor``,   | each stored row (law at the committed   |
    | ``igbt_level1`` + tail     | charge, plus the committed dq/dt)       |
    +----------------------------+-----------------------------------------+

    Sentinel handling. Pulsim uses ``node_id = −1`` for the
    ground / reference node (no column in the state vector;
    implicit zero in the MNA solve). The reconstruction treats
    ``node_id < 0`` as ``V = 0`` instead of Python's
    negative-indexing into ``states``.

    Switch / diode state. Every engine records, per stored sample,
    the mask it STAMPED for the solve that produced it
    (``result.switch_states``); switch and diode currents read that,
    with no ``switch_fn`` call. Row 0 of a run seeded with
    ``initial_state`` (including the state ``c0=`` / ``i0=`` build) is
    not a solve in this run (``switch_states_unsolved``): its state
    came from a solve whose mask this run does not know, so a switch
    or diode current there is undefined. Reading it with any guessed
    mask can invent a ``g_on·V`` current (48 kA through a buck's
    MOSFET seeded on a gate edge), so that row returns the value of
    the FIRST SOLVED sample after it instead: a real current, one step
    late, never a phantom. (NaN would be more literal, but every
    ``i0=`` / ``c0=`` run has such a row, and plots and sums of
    ``result.i()`` would break.) The loss and thermal summaries do not
    use the row at all. Only a result built another way (no record) needs
    ``result._switch_fn = your_switch_fn`` for a switch, and then the
    switch_fn is re-evaluated with a warning.

    The static Newton kinds read the kernel's device law at each stored
    state; a ``saturable_inductor`` is its own branch-current column. A
    ``lauritzen_diode``, ``nonlinear_capacitor`` or IGBT with a tail needs
    a stored charge the states do not hold: the kernel records its pin
    currents and power at every stored row (``engine='pwl'`` / ``'trbdf2'``,
    also ``res.device_output(name, 'i(from)' | 'power')``); row 0 reads the
    histories seeded from the start state, or on a resumed run the
    histories loaded from the snapshot. The ``power_mosfet`` composite
    (without ``fq_device``) reads its drain-pin current: ``R_d``'s current
    when ``R_d > 0``, else the sum of its parts at the internal drain
    (channel + ``C_ds`` − ``C_gd`` − body diode), whose linear ``C_gd`` /
    ``C_ds`` need ``record_currents=[name]`` (refused without).

    Sign convention. Current is positive flowing from the ``from``
    terminal to the ``to`` terminal of the ``add_*`` call (matches
    the inductor / voltage-source convention).

    Parameters
    ----------
    name
        Branch name (any supported kind from the table above).
    t
        Optional step selection (``int`` / ``slice`` / array-like).
        ``None`` returns the full per-sample trace.
    port
        Gyrator only: ``1`` or ``2`` (default ``2``, the branch).
    """
    import numpy as _np
    from ._result_views import (
        node_voltage_trace as _node_v,
        resolve_switch_closed_trace as _resolve_switch_closed,
        states_as_array as _sa,
        times_as_array as _ta,
    )
    builder = getattr(self, "_builder", None)
    if builder is None:
        raise RuntimeError(
            "SimulationResult.i requires the result to carry a "
            "_builder reference. Use pulsim.simulate(...) so the "
            "wrapper is attached automatically."
        )
    # Same alias resolution as `.v`.
    alias = builder._resolve_alias(name) if hasattr(
        builder, "_resolve_alias") else None
    if alias is not None and alias[0] == "branch":
        name = alias[1]
    try:
        b_id = builder.branch_index_of(name)
    except IndexError:
        candidates = [d.name for d in builder.devices()]
        import difflib as _difflib
        sugg = _difflib.get_close_matches(name, candidates, n=3, cutoff=0.6)
        raise NameNotFoundError(name, "branch", sugg) from None

    if _smooth:   # before the state fast paths (an inductor's is one)
        k_s = {d.get("branch_id"): d.get("kind") for d in builder.components()}.get(b_id)
        if k_s != "capacitor":
            raise ValueError(f"result.derived.i_smooth({name!r}): a linear capacitor's "
                             f"reading; this branch is {k_s!r}")
    if port is not None:
        kinds = {d.get("branch_id"): d.get("kind")
                 for d in builder.components()}
        if kinds.get(b_id) != "gyrator" or port not in (1, 2):
            raise ValueError(
                f"result.i({name!r}, port={port!r}): `port` is 1 or 2 and "
                f"only for a gyrator (this branch is "
                f"{kinds.get(b_id)!r}).")

    # ------------- power MOSFET f/q device: the drain-terminal current -------------
    # add-power-mosfet-datasheet-device 5.3 (fq_device=True only; the default
    # composite keeps its channel-branch reading). Every C_gd / C_ds is inside
    # the device, so its drain-pin current (f + dq/dt, recorded every accepted
    # step) is the whole current at d' (= R_d's current when there is one).
    # Before the state fast path: a Lauritzen body diode's charge is on this branch.
    if getattr(self, "_xdev_trace", None) is not None and any(
            d.get("kind") == "power_mosfet" and int(d.get("branch_id", -1)) == int(b_id)
            and d.get("params", {}).get("fq_device") for d in builder.components()):
        col = _np.asarray(_rec_mod.result_device_output(self, name, "i(d)"), dtype=float)
        return _signal_of(self, col) if t is None else col[t]

    # ---- probes (add-probes-and-recorders 5.2): record::ProbeSet --------
    # `i(name)` resolved by the kernel onto the reading it already has: a
    # branch unknown (inductor, transformer winding, the voltage-source
    # family, a branch-form switch) or the law the solver stamped (below).
    from . import _pulsim as _kmod
    from ._result_views import recorded_unsolved as _uns
    states = _sa(self)
    _ps = _kmod.probe_current(builder, name)   # the name whole: no grammar

    def _probe(closed=None, left_limits=False):
        # a switched branch's unsolved rows read the next solved row (the kernel's hold)
        return _ps.evaluate(
            states, _np.asarray(_ta(self), dtype=float),
            None if closed is None else _np.asarray(closed, dtype=bool),
            None if closed is None else _uns(self, int(states.shape[0])), left_limits)[:, 0]

    if _ps.entries[0]["source"] == "column":
        col = _probe()
        return _signal_of(self, col) if t is None else col[t]   # 9.1, as res.v

    # ---- Slow path: dispatch on `kind` from components() ----
    desc = None
    try:
        for d in builder.components():
            if int(d.get("branch_id", -1)) == int(b_id):
                desc = d
                break
    except (AttributeError, TypeError):  # a builder without components()
        desc = None
    if desc is None:
        raise RuntimeError(
            f"result.i({name!r}): branch_id {b_id} not found in "
            f"`builder.components()`. This usually means the binding "
            f"signature drifted — check `python/bindings.cpp::components`.")

    kind = desc.get("kind", "unknown")
    params = desc.get("params", {}) or {}
    from_id, to_id = desc.get("nodes", (None, None))

    def _need_nodes() -> "tuple[int, int]":
        if from_id is None or to_id is None:
            raise RuntimeError(
                f"result.i({name!r}): descriptor missing terminal "
                f"node IDs.")
        return int(from_id), int(to_id)

    def _v_branch() -> "_np.ndarray":
        f, to = _need_nodes()
        return _node_v(states, f) - _node_v(states, to)

    def _finalize(col):   # 9.1: a Signal on a non-uniform grid, as res.v
        return _signal_of(self, col) if t is None else col[t]

    # ---- linear / PWL kinds: the law the solver stamped (9.2, 5.2) -------
    # pwl::LinearBranchLaw at each stored row, through the probe: resistor
    # v/R, current sources at the row's time, VCCS / CCCS / gyrator, and a
    # PWL switch / diode under the stored mask of that row (the mode it was
    # solved in).
    def _finalize_k(col):
        return _signal_of(self, col) if t is None else col[t]

    if kind == "gyrator" and port == 1:   # the probe reads the branch (port 2)
        out = _kmod.linear_branch_currents(
            builder.graph, builder.pool, states, _np.asarray(_ta(self), dtype=float),
            None, int(b_id), 1, False)
        return _finalize_k(_np.asarray(out, dtype=float))
    if kind in ("resistor", "current_source", "vccs", "cccs", "gyrator"):
        return _finalize_k(_probe())

    # ----------------------- capacitor -------------------------------
    # add-probes-and-recorders 6.1 (BREAKING): the companion current
    # the integrator committed at each stored row (KCL-consistent), read
    # from the kernel's per-row table when the run declared it
    # (record_currents=); C·dv/dt is res.derived.i_smooth(name).
    if kind == "capacitor" and not _smooth:
        xtr = getattr(self, "_xdev_trace", None)
        if xtr is not None and name in xtr.names():
            return _finalize(_np.asarray(
                _rec_mod.result_device_output(self, name, "i(from)"), dtype=float))
        from ._refusal import unsupported
        raise unsupported(
            "", "record_currents",
            f"result.i({name!r}): a capacitor's current is the companion "
            f"current the integrator committed, recorded only when the run "
            f"declares it: simulate(..., record_currents=[{name!r}]) or "
            f"builder.add_probe('i({name})') on "
            f"engine='pwl' or 'trbdf2'. The derivative C·dv/dt of the stored "
            f"voltage (the reading before this release) is res.derived.i_smooth({name!r})",
            device=name, kind="capacitor")
    if kind == "capacitor":   # res.derived.i_smooth: the reading before 6.1
        try:
            C_F = float(params["C_farads"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"result.i({name!r}): capacitor params missing "
                f"`C_farads` ({exc!r})") from None
        if C_F <= 0.0:
            raise ValueError(
                f"result.i({name!r}): non-positive C_farads={C_F}")
        v_C = _v_branch()
        times_arr = _ta(self)
        # C·dv/dt of the stored voltage: second-order central differences
        # at interior samples, one-sided at the ends. Not the current the
        # solve enforced (no KCL at a row; across an edge it smears the jump).
        if times_arr.size < 2 or v_C.size < 2:
            return _finalize(_np.zeros_like(v_C))
        col = C_F * _np.gradient(v_C, times_arr)
        return _finalize(col)

    if kind in ("sine_current_source", "pulse_current_source",
                "pwl_current_source"):
        # a result that keeps event limits reads a jump's left side at its
        # row (the kernel's rule, pwl::LinearBranchLaw::to_left_limits)
        return _finalize_k(_probe(
            left_limits=getattr(self, "right_limit_index", None) is not None))
    # ----------------------- diode -----------------------------------
    def _hold_unsolved_rows(col, unsolved):
        if not _np.any(unsolved):
            return col
        out = _np.array(col, dtype=float, copy=True)
        nxt = float("nan")
        for r in range(out.shape[0] - 1, -1, -1):
            if unsolved[r]:
                out[r] = nxt
            else:
                nxt = float(out[r])
        return out

    if kind == "diode":
        # PWL switched diode: g_on in series with the forward drop V_f
        # while ON (i = g_on·(v_D − V_f)), plain g_off while OFF; V_th only
        # gates OFF→ON. The per-row mode is the kernel's record of the
        # stamped mask, read through the one helper shared with
        # device_loss_summary and device_thermal_summary
        # (`pulsim._diode_state`); the current is the kernel's law under it.
        _need_nodes()
        from ._diode_state import diode_state_trace as _diode_trace
        tr = _diode_trace(builder, self, b_id, stacklevel=3)
        if tr.i_branch is None and (
            isinstance(tr.g_on, _np.ndarray) or isinstance(tr.V_f, _np.ndarray)
        ):
            return _finalize_k(_hold_unsolved_rows(tr.current, _uns(self, int(states.shape[0]))))
        return _finalize_k(_probe(tr.closed))

    # ----------------------- switch ----------------------------------
    if kind == "switch":
        sf = getattr(self, "_switch_fn", None)
        try:
            seq_idx = int(builder.switch_index_of(name))
        except (IndexError, ValueError, AttributeError, TypeError) as exc:  # usage error
            raise RuntimeError(
                f"result.i({name!r}): switch_index_of failed "
                f"({exc!r}); make sure {name!r} is a switch added "
                f"via `builder.add_switch`.") from None
        from ._result_views import recorded_switch_states as _rec_sw
        if sf is None and _rec_sw(self, builder)[0] is None:
            raise NotImplementedError(
                f"result.i({name!r}): this result carries no record of "
                f"the stamped switch mask, and switch current "
                f"reconstruction then needs the original `switch_fn`. "
                f"`pulsim.simulate(...)` records the mask on every "
                f"engine; if you built this result another way, set "
                f"`result._switch_fn = your_switch_fn` before calling "
                f"`.i()`.")
        times_arr = _ta(self)
        # The kernel's record of the stamped mask; without one, a
        # recorder, else switch_fn re-evaluated under a
        # voltage-consistency guard (_result_views).
        closed = _resolve_switch_closed(
            self, sf, times_arr, seq_idx, _v_branch(), name=name)
        from .loss_tables import feedback_params_series as _fb_params
        g_on_eff, _ = _fb_params(self, name, times_arr, float(params.get("g_on", 0.0)), 0.0)
        if isinstance(g_on_eff, _np.ndarray):
            G_arr = _np.where(closed, g_on_eff, float(params.get("g_off", 0.0)))
            return _finalize_k(_hold_unsolved_rows(_v_branch() * G_arr, _uns(self, int(states.shape[0]))))
        return _finalize_k(_probe(closed))

    # ------------- static Newton kinds: the kernel's law ---------------
    if kind in ("mosfet_level1", "igbt_level1", "nonlinear_diode", "shockley_diode",
                "excess_loss"):
        # add-unified-device-interface 9.2: the device law at each stored
        # state (the reading the in-loop recorders take); drain / collector
        # / anode current. A MOSFET's body diode is its own branch.
        from . import _pulsim as _kmod
        rd = _kmod.static_device_readings(builder.graph, builder.pool,
                                          states, int(b_id))
        if rd is not None:
            return _finalize(_np.asarray(rd[0], dtype=float))

    # ------ power_mosfet composite: the drain-pin current (9.2) ---------
    # KCL at the internal drain d': channel + C_ds - C_gd - body diode, each
    # its kernel reading; with R_d > 0 the whole drain current is R_d's.
    if kind == "power_mosfet":
        sub = {d.get("name"): d.get("kind") for d in builder.components()}
        if sub.get(f"{name}.rd") == "resistor":
            return self.i(f"{name}.rd", t)
        parts = [(f"{name}.cds", 1.0), (f"{name}.cgd", -1.0), (f"{name}_body", -1.0)]
        xtr = getattr(self, "_xdev_trace", None)
        lin = [n for n, _ in parts if sub.get(n) == "capacitor"
               and (xtr is None or n not in xtr.names())]
        if lin:   # a NotImplementedError too: it raised that before (9.2)
            from ._refusal import _UnsupportedNotImplemented, unsupported
            raise unsupported(
                "", "record_currents",
                f"result.i({name!r}): the drain current of this power_mosfet "
                f"(R_d = 0) includes its linear {', '.join(lin)}, whose current "
                f"is recorded only when the run declares it: "
                f"simulate(..., record_currents=[{name!r}]) on engine='pwl' or "
                f"'trbdf2' (naming the device declares its capacitors)",
                device=name, kind="power_mosfet", cls=_UnsupportedNotImplemented)
        col = _np.asarray(_kmod.static_device_readings(
            builder.graph, builder.pool, states, int(b_id))[0], dtype=float)
        for n, sgn in parts:
            if n in sub:
                col = col + sgn * _np.asarray(self.i(n), dtype=float)
        return _finalize(col)

    # ------ stored-charge kinds: the kernel's per-row table (9.1) ------
    # A nonlinear capacitor (f + the committed dq/dt), a Lauritzen diode and
    # an IGBT with a tail (their law at the committed charge, which the
    # states do not hold): pin currents recorded at each stored row.
    xtr = getattr(self, "_xdev_trace", None)
    if (xtr is not None and kind in ("lauritzen_diode", "nonlinear_capacitor", "igbt_level1")
            and name in xtr.names()):
        return _finalize(_np.asarray(
            _rec_mod.result_device_output(self, name, "i(from)"), dtype=float))

    # ----------------------- not yet supported -----------------------
    raise NotImplementedError(
        f"branch {name!r} has kind={kind!r}; result.i() does not yet "
        f"reconstruct currents for this device family, and "
        f"device_loss_summary does not report it either. Currently "
        f"supported: inductor, voltage_source (incl. pwm / sine / "
        f"pulse variants), resistor, capacitor, current_source (incl. "
        f"sine / pulse / pwl), vccs, cccs, ccvs, gyrator, "
        f"diode, shockley_diode, switch, saturable_inductor, "
        f"nonlinear_diode, mosfet_level1, igbt_level1, excess_loss, "
        f"and on engine='pwl' / 'trbdf2' lauritzen_diode, "
        f"nonlinear_capacitor and power_mosfet. To measure this device's "
        f"current, put a small resistor in series with it (1 mOhm) "
        f"and read `res.i(<that resistor>)`; its loss is then the "
        f"time average of v_device * i over a window "
        f"(`pulsim.time_average`).")


def _result_power(self, device_name: str) -> float:
    """Return the average absorbed power ``(1/T)∫v·i dt`` of
    ``device_name`` over the run, the ``P_avg`` of
    :func:`device_loss_summary` (for a device that stores energy it
    includes the stored-energy change over ``T``). A device the summary
    lists without ``P_avg`` (an inductor) raises
    :class:`NotImplementedError`.
    """
    builder = getattr(self, "_builder", None)
    if builder is None:
        raise RuntimeError(
            "SimulationResult.power requires the result to carry a "
            "_builder reference. Use pulsim.simulate(...) so the "
            "wrapper is attached automatically."
        )
    # ``device_loss_summary`` returns a list[dict[str, Any]] keyed
    # by ``name``. Walk it once to find the match.
    summary = device_loss_summary(builder, self)
    by_name = {row.get("name"): row for row in summary if "name" in row}
    if device_name not in by_name:
        candidates = list(by_name.keys())
        import difflib as _difflib
        sugg = _difflib.get_close_matches(device_name, candidates, n=3, cutoff=0.6)
        raise NameNotFoundError(device_name, "branch", sugg)
    row = by_name[device_name]
    if "P_avg" in row:
        return float(row["P_avg"])
    raise NotImplementedError(
        f"device {device_name!r} ({row.get('kind', '?')}) doesn't "
        f"expose P_avg in device_loss_summary (an ideal inductor "
        f"absorbs no average power there; its entry has i_avg / i_rms)."
    )


def _result_signal(self, name: str):
    """Return a user-recorded trace by name (e.g.
    ``result.signal("M1.omega")``).

    Sources, in resolution order:

    1. ``self._motor_traces`` — populated by motor observer bundles
       (PMSM / BLDC / DC motor / IM) when their ``attach_to_result``
       was called. :func:`pulsim.simulate` does this automatically
       when it detects a :class:`MotorObserverBundle` in
       ``step_observer`` or inside ``closed_loops``.
    2. Future-extensible: any other observer that registers traces
       under the same dict can be reached the same way.

    Returns
    -------
    numpy.ndarray
        The recorded samples. Use ``self.signal(f"{name}.t")`` if you
        also need the timestamp array (motor bundles publish their
        own ``<motor>.t`` alongside each motor for convenience —
        these typically equal ``self.times`` but the motor observer
        captures the value at observer-call time, which can differ
        from kernel sample time in an adaptive integrator).

    Raises
    ------
    NameNotFoundError
        When `name` isn't registered. The error carries fuzzy
        suggestions over the registered trace names.
    """
    traces = getattr(self, "_motor_traces", None) or {}
    if name in traces:
        return traces[name]
    candidates = list(traces.keys())
    import difflib as _difflib
    sugg = _difflib.get_close_matches(name, candidates, n=3, cutoff=0.5)
    raise NameNotFoundError(name, "signal", sugg)


def _result_signals(self) -> "list[str]":
    """Return the sorted list of registered signal names (e.g.
    ``['M1.T_em', 'M1.i_a', 'M1.i_b', 'M1.i_c', 'M1.i_d',
       'M1.i_q', 'M1.omega', 'M1.t', 'M1.theta']``).
    """
    return sorted((getattr(self, "_motor_traces", None) or {}).keys())


def _result_currents(self, *, skip_unsupported: bool = True
                        ) -> "dict[str, object]":
    """Return ``{branch_name: ndarray}`` with every supported branch's
    current trace — pulsim's nearest equivalent to PLECS' "all currents
    from the output equation" UX.

    Walks ``builder.components()`` and calls :meth:`i` on every branch
    whose kind has a reconstruction implementation (inductor,
    voltage_source family, resistor, capacitor when the run named it in
    ``record_currents=``, current_source, diode,
    shockley_diode, switch). When ``skip_unsupported`` is True (default), kinds without
    a Python-side reconstruction
    (``mosfet_level1``/``igbt_level1``/``nonlinear_diode``/``vcvs``/
    ``saturable_inductor``) are silently omitted from the result —
    pass ``False`` to surface their ``NotImplementedError`` instead.

    Returns
    -------
    dict[str, numpy.ndarray]
        Branch name → per-sample current trace. Empty dict if the
        result wasn't produced via ``pulsim.simulate(...)`` (no builder
        reference attached).
    """
    builder = getattr(self, "_builder", None)
    out: "dict[str, object]" = {}
    if builder is None:
        return out
    try:
        comps = list(builder.components())
    except (AttributeError, TypeError):  # a builder without components()
        return out
    for d in comps:
        n = d.get("name", "")
        if not n:
            continue
        try:
            out[n] = self.i(n)
        except (NotImplementedError, RuntimeError, ValueError):
            if not skip_unsupported:
                raise
            continue
    return out


def _magnetic_segment(self, name: str, what: str):
    """(element, F trace) of a permeance-type magnetic element."""
    builder = getattr(self, "_builder", None)
    if builder is None:
        raise RuntimeError(
            f"SimulationResult.{what} requires the result to carry a "
            "_builder reference; use pulsim.simulate(...).")
    el = builder.magnetic_element(name)
    if el["kind"] not in ("permeance", "saturable_permeance"):
        raise ValueError(
            f"{what}({name!r}): '{name}' is a {el['kind']}; flux, B and H are "
            "defined for a permeance, an air gap or a saturable permeance.")
    return el, self.v(el["m_a"]) - self.v(el["m_b"])


def _result_flux(self, name: str):
    """Flux Phi [Wb] through the permeance-type element ``name`` (a
    permeance, an air gap or a saturable permeance), per sample: P*F, or
    the element's law Phi(F) (add-permeance-magnetic-domain)."""
    import numpy as _np
    el, F = _magnetic_segment(self, name, "flux")
    if el["kind"] == "permeance":
        return el["P"] * F
    law = el["law"]
    return _np.array([law.charge(float(f)) for f in F])


def _result_b_field(self, name: str):
    """Flux density B = Phi/area [T] of an air gap or a saturable
    permeance (elements built from geometry)."""
    el, _ = _magnetic_segment(self, name, "b_field")
    if el["area"] is None:
        raise ValueError(f"b_field({name!r}): '{name}' has no area (built "
                         "from a permeance value, not from geometry).")
    return _result_flux(self, name) / el["area"]


def _result_h_field(self, name: str):
    """Field H = F/length [A/m] of an air gap or a saturable permeance
    (elements built from geometry)."""
    el, F = _magnetic_segment(self, name, "h_field")
    if el["length"] is None:
        raise ValueError(f"h_field({name!r}): '{name}' has no length (built "
                         "from a permeance value, not from geometry).")
    return F / el["length"]


# Monkey-patch the methods onto the C++-bound SimulationResult class.
# We can't subclass it cleanly because run_transient returns the
# concrete C++ type, but the type itself accepts attribute injection
# (py::dynamic_attr() on the binding).
SimulationResult.v = _result_v          # type: ignore[attr-defined]
# add-probes-and-recorders D3: every engine returns this one type (the
# exact engine's adapter fills an empty SimulationResult), so the
# accessors bind once.
def _result_i(self, name: str, t=None, *, port=None):
    return _branch_current(self, name, t, port=port)


_result_i.__doc__ = _branch_current.__doc__
SimulationResult.i = _result_i
SimulationResult.power = _result_power  # type: ignore[attr-defined]
from ._probes import result_getitem as _result_getitem, result_p as _result_p  # noqa: E402
SimulationResult.__getitem__ = _result_getitem  # type: ignore[attr-defined]
SimulationResult.p = _result_p  # type: ignore[attr-defined]
SimulationResult.signal = _result_signal      # type: ignore[attr-defined]
SimulationResult.signals = _result_signals    # type: ignore[attr-defined]
SimulationResult.currents = _result_currents  # type: ignore[attr-defined]
SimulationResult.flux = _result_flux          # type: ignore[attr-defined]
SimulationResult.b_field = _result_b_field    # type: ignore[attr-defined]
SimulationResult.h_field = _result_h_field    # type: ignore[attr-defined]


def _exact_stat(attr: str, field: str):
    """A read-only exact-engine counter over ``res.stats``. Absent
    (AttributeError) on the other engines' results, as before the
    result types were merged, so ``getattr(res, name, default)`` keeps
    telling the engines apart."""
    def get(self):
        st = self.stats
        if st.engine != "dsed":
            raise AttributeError(
                f"'SimulationResult' has no attribute {attr!r} on a "
                f"{st.engine or 'kernel'} run (read res.stats.{field})")
        return getattr(st, field)
    return property(get, doc=f"Exact engine only: res.stats.{field}.")


for _a, _f in (("n_accept", "n_accept"), ("n_reject", "n_reject"),
               ("n_events", "n_mode_events"), ("n_rk45_steps", "n_rk45_steps"),
               ("n_bdf2_steps", "n_bdf2_steps"),
               ("n_exact_steps", "n_exact_steps"),
               ("cpu_time_seconds", "cpu_time_seconds")):
    setattr(SimulationResult, _a, _exact_stat(_a, _f))
del _a, _f

from . import _recorders as _rec_mod  # noqa: E402
SimulationResult.avg = _rec_mod.result_avg            # type: ignore[attr-defined]
SimulationResult.rms = _rec_mod.result_rms            # type: ignore[attr-defined]
SimulationResult.integral = _rec_mod.result_integral  # type: ignore[attr-defined]
SimulationResult.minmax = _rec_mod.result_minmax      # type: ignore[attr-defined]
SimulationResult.at = _rec_mod.result_at              # type: ignore[attr-defined]
SimulationResult.device_output = _rec_mod.result_device_output  # type: ignore[attr-defined]
from . import _units as _units_mod  # noqa: E402
_units_mod.install(SimulationResult)  # res.unit, res.state_units, record .units
from .nominals import suggest_nominals  # noqa: E402


class DerivedReadings:
    """``res.derived``: readings computed from the stored arrays after the
    run, not values the engine committed."""

    __slots__ = ("_res",)

    def __init__(self, res):
        self._res = res

    def i_smooth(self, name: str, t=None):
        """A linear capacitor's ``C·dv/dt`` of the stored voltage
        (``numpy.gradient``): what ``res.i(name)`` returned before it became
        the committed companion current. No KCL at a row; smears an edge."""
        return _branch_current(self._res, name, t, _smooth=True)


def _result_derived(self):
    """``res.derived.i_smooth(name)``: readings computed from the stored
    arrays after the run (a capacitor's ``C·dv/dt``)."""
    return DerivedReadings(self)


SimulationResult.derived = property(_result_derived)  # type: ignore[attr-defined]


def _result_plot(self, *signals, save=None, show=None, **kwargs):
    """Plot one or more signals from this simulation result.

    Each ``signal`` can be:

    * ``"vout"``, ``"node_name"`` — a node voltage. Resolved via
      :meth:`~SimulationResult.v`.
    * ``"L1"``, ``"R_load"``, ``"M1"``, ... — a branch current.
      Resolved via :meth:`~SimulationResult.i`.

    The result must carry a back-reference to its builder (which
    :func:`simulate` sets automatically). Standalone
    ``run_transient`` consumers without the builder attached must
    use :func:`pulsim.scope` directly.

    Parameters
    ----------
    signals
        Variable-length list of signal names. Each must resolve as
        either a node voltage or a branch current — unknown names
        raise :class:`NameNotFoundError` with the same fuzzy
        "Did you mean ...?" suggestion path used by
        :meth:`SimulationResult.v` / :meth:`.i`.
    save
        Optional path; passed through to :func:`pulsim.scope`.
    show
        If ``True`` (default when called interactively), display
        the figure. If ``False``, just return it.
    **kwargs
        Forwarded into :func:`pulsim.scope` (titles, axes options,
        etc.).

    Returns
    -------
    matplotlib.figure.Figure
        The figure produced by :func:`pulsim.scope`.

    Raises
    ------
    AttributeError
        If the result has no `_builder` back-reference. Use
        :func:`pulsim.scope(builder, result, signals=[...])` for
        that case.
    NameNotFoundError
        If any signal can't be resolved as a node OR a branch.
    """
    builder = getattr(self, "_builder", None)
    if builder is None:
        raise AttributeError(
            "SimulationResult.plot() requires the result to carry a "
            "back-reference to its builder. Use "
            "`pulsim.scope(builder, result, signals=[...])` directly "
            "when the result came from `run_transient` without going "
            "through `simulate()`.")
    from .plot import scope as _scope
    return _scope(builder, self, signals=list(signals),
                    save=save, show=show, **kwargs)


SimulationResult.plot = _result_plot  # type: ignore[attr-defined]

# add-in-kernel-event-losses: CircuitBuilder.set_device_losses,
# SimulationResult.loss_events / device_energy.
from . import loss_tables as _loss_tables  # noqa: E402
_loss_tables.install(CircuitBuilder, SimulationResult)
# add-immutable-circuit-ir: the circuit that ran and what the run did to it.
for _cls in (SimulationResult,):
    _cls.plan = property(  # type: ignore[attr-defined]
        lambda self: getattr(self, "_run_plan", None),
        doc="The run's RunPlan (circuit, ties, preflight); None for a run "
            "from a builder stand-in.")
    _cls.circuit = property(  # type: ignore[attr-defined]
        lambda self: getattr(getattr(self, "_run_plan", None), "circuit", None),
        doc="The pulsim.Circuit this run simulated (with any regularising "
            "ties); the caller's builder is never changed.")
del _cls


# =============================================================================
# SolverOptions — bundle advanced kernel knobs (v1.5 ergonomics)
# =============================================================================

@dataclass
class SolverOptions:
    """Advanced kernel options for :func:`simulate`.

    Most users never need to touch any of these — the defaults are
    tuned for typical SMPS workloads. They cover three families:

    * **Newton / nonlinear refresh** — when the circuit has smooth
      diodes, MOSFET / IGBT level-1 models, or saturable inductors.
    * **Event detection** — sub-step commutation timing accuracy.
    * **Adaptive RK schema** (Phase 2.4) — `integrator`, `rtol`,
      `atol`, `dt_init`. Today only `integrator="kernel"` is wired
      to actually run; `"dopri5"` / `"radau"` raise
      ``NotImplementedError`` pointing at the v1.6 cache refactor.

    Two equivalent ways to use:

    1. **Bundle**:
       ::

           opts = p.SolverOptions(max_newton_iterations=200,
                                     tol_newton_res=1e-11)
           res = p.simulate(b, t_end=..., dt=..., solver=opts)

    2. **Flat kwargs** (backward compatible):
       ::

           res = p.simulate(b, t_end=..., dt=...,
                              max_newton_iterations=200,
                              tol_newton_res=1e-11)

    When both are given, the flat kwargs override the corresponding
    fields on `solver`.

    ``tol_newton_dx`` / ``tol_newton_res`` are ABSOLUTE (engine
    default 1e-9) on purpose — an absolute step test is what keeps
    Newton off a spurious root. Do not loosen them to get past a
    Newton abort: on the snubbed flyback of
    ``test_saturable_transformer.py`` that turned a TR-BDF2 abort into
    a run reporting 3.53 V where ``engine='pwl'`` gives 15.31 V.
    Cross-check on the other engine instead (``engine='pwl'`` with an
    explicit ``dt`` after a TR-BDF2 abort); on the fixed engine a
    smaller ``dt`` is not the remedy (``docs/gotchas.md`` (e)).

    Fields (``None`` = the engine's default; the engines that take each are
    in the option table of ``docs/known-limitations.md``):

    * ``enable_nonlinear_refresh``: stamp the Newton devices each step
      (default: on when the circuit has any).
    * ``enable_newton_line_search`` / ``enable_newton_lm``: damp the Newton
      step by a line search / by Levenberg-Marquardt (default off).
    * ``max_event_iterations``: bound of the diode event iteration (default
      16); 0 disables it.
    * ``discontinuity_restart`` (fixed engine): three SDIRK(2,2) steps after
      every discontinuity, the gate sampled at the step start (default on;
      off under ``mmc_arms``).
    * ``enable_substep_state_correction`` (fixed engine): split a step at a
      gate edge, source jump or diode crossing inside it (default: follows
      ``discontinuity_restart``).
    * ``split_snap`` (fixed engine): the event split's snap band, a fraction
      of ``dt`` in [1e-12, 0.25] (default 1e-6).
    * ``resolution_diagnostics`` (fixed engine): record ``res.resolution``
      and warn once (``ResolutionWarning``) when ``dt`` does not resolve the
      circuit.
    * ``auto_regularize``: the topology preflight's repair of floating
      nodes and loops (default True; False opts out).
    * ``store_every``: store every m-th step (1 = every step); the run
      still integrates at ``dt``.
    * ``inductor_freeze_di_max`` / ``inductor_abs_clamp`` (fixed engine):
      post-solve guards on an inductor's current step and magnitude
      (default off; 0.0 is OFF as well).
    """
    # Newton / nonlinear refresh ------------------------------------
    enable_nonlinear_refresh: Optional[bool] = None
    # None = the default (50); 0 is deprecated as a "not set" sentinel.
    max_newton_iterations: Optional[int] = None
    tol_newton_dx: Optional[float] = None
    tol_newton_res: Optional[float] = None
    enable_newton_line_search: Optional[bool] = None
    enable_newton_lm: Optional[bool] = None

    # Event detection -----------------------------------------------
    # None = engine default (16). 0 is a MEANINGFUL value — it
    # disables event iteration entirely (the pre-V2.1 behaviour) —
    # so it cannot double as the "not set" sentinel.
    max_event_iterations: Optional[int] = None
    # Fixed engine: split a step at a gate edge (schedules with
    # next_edge_after), source jump or diode crossing inside it; needs
    # discontinuity_restart (None = follows the restart rule).
    enable_substep_state_correction: Optional[bool] = None
    # Fixed engine: three SDIRK(2,2) steps after every discontinuity,
    # gate sampled at the step start (None = on; off under mmc_arms).
    discontinuity_restart: Optional[bool] = None
    # Fixed engine: the event split's snap, a fraction of dt in
    # [1e-12, 0.25]; needs the split on (None = 1e-6; 2.1.0: 0.01).
    split_snap: Optional[float] = None
    # Fixed engine: record res.resolution and warn once
    # (ResolutionWarning) when dt does not resolve the circuit
    # (None = on).
    resolution_diagnostics: Optional[bool] = None

    # Topology preflight ---------------------------------------------
    # None = engine default (True). False must mean "the user
    # explicitly opted out", which a plain `bool = True` could not
    # express — see the sentinel rules above.
    auto_regularize: Optional[bool] = None

    # Output ---------------------------------------------------------
    # Record every m-th step (1 = every step). The solver still
    # integrates at `dt`; only what is stored changes, and the
    # recorded grid stays uniform at m*dt so FFT / harmonic analysis
    # remains valid.
    store_every: int = 1

    # Inductor regularisation (rare — kept for completeness) --------
    # Optional because 0.0 is the documented OFF switch for both
    # guards, not merely "engine default" — using it as the "not
    # set" sentinel silently overrode an explicit flat request to
    # DISABLE them (same contract violation as the store_every bug).
    inductor_freeze_di_max: Optional[float] = None
    inductor_abs_clamp: Optional[float] = None

    # Adaptive RK schema (Phase 2.4 — execution deferred to v1.6) ---
    #
    # All Optional with a None default: a dataclass cannot otherwise
    # tell "the user set this" from "this is the class default", and
    # these four carry PWL-flavoured values. Merging them
    # unconditionally pushed dt_init=0.0 and integrator="kernel"
    # into the DSED path, so ANY `simulate(engine='dsed',
    # solver=...)` died on "dt_init must be positive, got 0.0" for a
    # parameter the caller never touched — and every PWL run with a
    # bundle emitted a bogus "these kwargs are ignored" warning.
    integrator: Optional[str] = None
    rtol: Optional[float] = None
    atol: Optional[float] = None
    dt_init: Optional[float] = None


def _step_loop_python_callbacks(**hooks) -> "tuple[str, ...]":
    """Names of the hooks that put a Python callable in the step loop.

    Pass the objects actually handed to the engine. A switch_fn is
    native when the kernel calls it in C++: a native PWM class, or a
    `SwitchSchedule` with an edge oracle (a combination that holds a
    Python callable has none). Any other non-None hook is Python.
    """
    _k = _pulsim_module  # (not an import: simulate() pays on every call)
    CxxChainBExtra = _k.CxxChainBExtra
    CxxChainPwmGate = _k.CxxChainPwmGate
    CxxChainTick = _k.CxxChainTick
    out = []
    for name, fn in hooks.items():
        if fn is None:
            continue
        if name == "switch_fn" and (
                isinstance(fn, (NativePwm2Switch, NativeMultiMaskPwm,
                                CxxChainPwmGate))
                or (isinstance(fn, SwitchSchedule) and fn.has_edges)):
            continue
        if name == "step_observer" and isinstance(fn, CxxChainTick) \
                and not getattr(fn, "_n_python_blocks", 0):
            continue          # control graphs composed in C++
        if name == "b_extra_fn" and isinstance(fn, CxxChainBExtra):
            continue          # a graph's driven sources, in C++
        if name == "closed_loops" and not any(
                getattr(lp.step_observer, "_n_python_blocks", 1)
                for lp in fn):
            continue          # control-graph loops with no PythonBlock
        out.append(name)
    return tuple(out)


def _zero_newton_iterations_is_none(n):
    """simulate(max_newton_iterations=0): the deprecated "default" spelling."""
    if n is not None and n == 0:  # False too: it was "not set" (False == 0)
        _planning.emit("deprecated_option",
            "simulate(max_newton_iterations=0): 0 as 'the default' is "
            "deprecated; pass None (the default, 50). 0 is refused "
            "from 4.0.", DeprecationWarning, stacklevel=4)
        return None
    return n


def _warn_impulses(res) -> None:
    """simulate(on_impulse='warn'): one warning naming the first of the
    run's impulsive re-initialisations (pwl or the exact engine)."""
    recs = list(getattr(res, "reinit_records", None) or ())
    if not recs:
        return
    r0 = recs[0]
    _planning.emit("impulses",
        f"simulate(on_impulse='warn'): {len(recs)} "
        f"impulsive re-initialisation(s); first at t = {r0.t:g}: "
        f"{', '.join(r0.devices)} made {', '.join(r0.states)} dependent "
        f"({r0.kind}, {r0.dW:.6g} J removed). See res.reinit_records.",
        UserWarning, stacklevel=4)


# A cut-set record warns when it removes more than this fraction of the
# largest energy the run's inductors / capacitors store (orchestrator,
# 2026-11-23): a locator residual (F-Y-4: 2e-15 J) never does.
IMPULSE_ENERGY_FRACTION = 1e-6


def _largest_stored_energy(res, builder) -> float:
    """max over the samples and the linear L / C of L i^2 / 2, C v^2 / 2.
    shortcut: nonlinear / saturable / magnetic elements are not read; a
    circuit with none of the linear kinds gives 0 (no scale: no warning)."""
    import numpy as _np
    w = 0.0
    for c in builder.components():
        k, prm = c["kind"], c["params"]
        try:
            if k == "inductor":
                x, half = _np.asarray(res.i(c["name"]), dtype=float), 0.5 * float(prm["L_henries"])
            elif k == "capacitor":
                a, b_ = (_np.zeros(1) if n < 0 else _np.asarray(res.v(builder.graph.node_name(n)), dtype=float)
                         for n in c["nodes"][:2])
                x, half = a - b_, 0.5 * float(prm["C_farads"])
            else:
                continue
        except (KeyError, AttributeError, IndexError, TypeError, ValueError, RuntimeError):
            continue
        if x.size:
            w = max(w, half * float(_np.nanmax(x * x)))
    return w


def _warn_start_projection(res, builder, r0) -> None:
    """The exact engine discarded a declared start state (a capacitor declared
    across a switch that is ON at t = 0: its 'start_projection' record): one
    warning naming the states and the energy, by the cut records' rule (above
    IMPULSE_ENERGY_FRACTION of the largest stored energy). on_impulse='warn'
    says it through its own warning, 'error' refuses the run."""
    if not r0.dW > IMPULSE_ENERGY_FRACTION * _largest_stored_energy(res, builder):
        return
    dev = r0.devices[0] if r0.devices else ""
    # a node shared by two capacitors is labelled "Chi, Clo": each device once
    names = list(dict.fromkeys(n for s in r0.states for n in str(s).split(", ")))
    _planning.emit("start_projection",
        f"simulate(engine='dsed'): the declared start state of "
        f"{', '.join(repr(s) for s in names)} is not a state of the start mode "
        f"(a mode faster than the engine resolves holds it: a capacitor across a "
        f"switch or diode that conducts at t = {r0.t:g}); it was discarded at the "
        f"start (moved by up to {r0.projection_gap:.6g}) and {r0.dW:.6g} J left the "
        f"circuit there"
        + (f", booked to '{dev}' as an impulse" if dev else "")
        + ". Row 0 holds the state after it; pwl and trbdf2 store the declared "
        "state and integrate the discharge. Declare a consistent start to avoid "
        "it. See res.reinit_records[0].",
        UserWarning, stacklevel=4)


def _warn_impulse_energy(res, builder, on_impulse, pwl=False) -> None:
    """A cut-set record destroys energy (dW = L i^2 / 2 of the current it
    cuts): warned once per run by that energy, whatever dt, under
    on_impulse='record' / 'warn' ('error' refuses the run instead). The
    voltage check (voltage_sanity_factor) is a separate signal. ``pwl``: the
    fixed engine's loss booking of such a run is not reliable where the impulse
    spans several nodes or devices (DIAG8 row 45: the forward converter without
    a reset winding booked the rectifier's 1.12 W to the switch at T/200, lost
    27 % of the total at T/5000); said only there."""
    if on_impulse == "error":
        return
    recs = list(getattr(res, "reinit_records", None) or ())
    if on_impulse == "record" and recs and recs[0].kind == "start_projection":
        _warn_start_projection(res, builder, recs[0])   # dsed only writes the kind
    cuts = [r for r in recs if r.kind == "cut_set" and r.dW > 0]
    if not cuts:
        return
    w_max = _largest_stored_energy(res, builder)
    hot = [r for r in cuts if r.dW > IMPULSE_ENERGY_FRACTION * w_max]
    if not (w_max > 0) or not hot:
        return
    by_dev = {}
    for r in hot:
        dev = r.cause or (r.devices[0] if r.devices else "?")
        by_dev[dev] = by_dev.get(dev, 0.0) + r.dW
    dev = max(by_dev, key=by_dev.get)
    states = sorted({s for r in hot for s in r.states})
    total = sum(r.dW for r in hot)
    # Other devices can take part in the collapse only where its voltage impulse spans
    # more than one node (areas past 1e-3 of the largest) or the cut opens more than one
    # device. synchronous_flyback's cuts jump one node (S_pri's second area is 1e-6 of
    # its first) and pwl books S_pri as dsed and trbdf2 do (0.0081901 / 0.0081909 /
    # 0.008171 J); flyback_converter and forward_converter jump the secondary by 0.02 to
    # 0.7 of the drain, where trbdf2, which integrates the collapse, books 2.9 / 2.2 mJ
    # to the rectifier that pwl books to the switch.
    shared = pwl and any(
        len(r.devices) > 1 or (len(r.areas) > 1 and sum(
            abs(a) > 1e-3 * max(abs(x) for x in r.areas) for a in r.areas) > 1)
        for r in hot)
    # dsed's split collapse a diode law breaks inside: energy_devices without energies
    inexact = sorted({d for r in hot if not getattr(r, "energies", None)
                      for d in getattr(r, "energy_devices", None) or ()})
    _planning.emit("impulse_energy",
        f"simulate(): {len(hot)} instantaneous current cut(s) of "
        f"{', '.join(repr(s) for s in states)} destroyed {total:.4g} J "
        f"(largest stored energy {w_max:.4g} J; '{dev}' cut {by_dev[dev]:.4g} J of it): "
        f"nothing gives the inductor current a path when it opens. "
        f"Add a freewheel diode or snubber; on_impulse='error' refuses the "
        f"run instead. See res.reinit_records."
        + (f" Device losses of such a run are not reliable on pwl: the cut's voltage "
           f"impulse reaches other devices, which can conduct during the collapse, but "
           f"its energy is booked whole to '{dev}', and part of it is missed when dt "
           f"nears the cut's L*g_off time constant; read losses from engine='trbdf2'."
           if shared else "")
        + (f" dsed booked these cuts whole to '{dev}': a diode's law breaks inside the "
           f"collapsed transient, so the shares of {', '.join(repr(d) for d in inexact)} "
           f"are not exact; read their losses from engine='trbdf2'." if inexact else ""),
        UserWarning, stacklevel=4)


def _carry_jumps(fn, parts):
    """Give a composed b_extra_fn the declared jumps of its parts.

    A part declares its jump instants with `next_jump_after(t)` (first
    jump strictly after t); the composition jumps at the earliest.
    Undeclared parts stay undeclared (the restart rule cannot see them).
    `interpolate_between_steps` holds for the sum only when every part
    declares it; a declared part summed with an undeclared one (a control
    graph's driven sources, an M3C's or a step hook's b_extra) is told so
    (SourceTermWarning).
    """
    nj = [q.next_jump_after for q in parts
          if q is not None and hasattr(q, "next_jump_after")]
    if nj:
        fn.next_jump_after = lambda t, _nj=nj: min(f(t) for f in _nj)
    given = [q for q in parts if q is not None]
    lin = [q for q in given if getattr(q, "interpolate_between_steps", False)]
    if lin and len(lin) == len(given):
        fn.interpolate_between_steps = True
    elif lin:
        _drop_b_extra_linear(lin[0], "it is summed with a part that does not "
                             "declare it (a control graph's driven sources, "
                             "an M3C's or a step hook's b_extra)")
    return fn


def _compose_step_hooks(step_observer, b_extra_fn, obs, b, state_size,
                        label):
    """Compose an internal (observer, b_extra) pair with the user's.

    The internal one runs FIRST, so a hook that refactors the cache
    or reads state does so before the user's observer sees the
    step. `b_extra` vectors are summed, with the user's checked for
    shape: a scalar or short vector would BROADCAST over the sum and
    inject current into every row.
    """
    if obs is not None:
        if step_observer is None:
            step_observer = obs
        else:
            _u_obs = step_observer

            def _obs(t, x, _i=obs, _u=_u_obs):
                _i(t, x)
                _u(t, x)
            step_observer = _obs
    if b is not None:
        if b_extra_fn is None:
            b_extra_fn = b
        else:
            _u_b = b_extra_fn

            def _b(t, _i=b, _u=_u_b, _n=state_size, _lbl=label):
                import numpy as _np
                u = _np.asarray(_u(t), dtype=float)
                if u.shape != (_n,):
                    raise ValueError(
                        f"b_extra_fn returned shape {u.shape}, "
                        f"expected ({_n},) when composed with {_lbl}")
                return _np.asarray(_i(t)) + u
            b_extra_fn = _carry_jumps(_b, (b, _u_b))
    return step_observer, b_extra_fn


# An `OptionsError` (a ValueError) naming the option, as the kernel's own
# value checks raise it (one error type for a bad count on every path).
from .errors import options_error as _options_error  # noqa: E402


def _new_pwl_cache(builder, circuit, dt):
    """The fixed-step PWL cache — lazy (Phase-0 fix #7), one symbolic
    analysis per structure."""
    cache = PwlStateSpaceCache(builder.graph, builder.pool)
    if circuit is not None:
        cache.share_symbolic(circuit)
    cache.build_lazy(dt)
    return cache


# simulate()'s driver keywords that always reach _run_on_simulation (the
# options carry the last two): any other key needs a setter.
_SIM_RUN_BASE_KW = frozenset(("switch_fn", "start_from_dc_op",
                              "enable_nonlinear_refresh"))
# ... and the keys _run_on_simulation hands to a setter.
_SIM_RUN_KW = _SIM_RUN_BASE_KW | {
    "b_extra_fn", "step_observer", "initial_state", "should_continue",
    "live_ring", "resume_from", "tick_periods", "tick_fns", "tick_before",
    "cont_chain"}


class _OnCacheView:
    """What simulate(on_cache=hook) hands the hook: the run's own cache
    (its refactors reach the pool the run solves; refactor_parametric
    checks the branch's kind), minus the calls that would desynchronise it
    from the run: build / build_lazy re-key every factor on another dt,
    share_symbolic swaps its symbolic analysis.
    Writes through the caller's builder never reach a run (the run solves
    its own copy, add-immutable-circuit-ir): resolve ids there, write here.
    """

    __slots__ = ("_cache",)
    _REFUSED = frozenset(("build", "build_lazy", "share_symbolic"))

    def __init__(self, cache):
        self._cache = cache

    def __getattr__(self, name):
        if name in _OnCacheView._REFUSED:
            raise _options_error("on_cache",
                f"simulate(on_cache=...): the hook called cache.{name}(), "
                "which would rebuild the run's factors on another step "
                "and desynchronise them from the run; refused")
        # (object.__getattribute__: an unset slot, as in copy.copy, is an
        # AttributeError, not a recursion)
        return getattr(object.__getattribute__(self, "_cache"), name)


def _check_run_numbering(caller, run, keyword):
    """The hooks (mmc_arms, on_cache) resolve branch / node ids on the
    CALLER's builder and write through the run's cache: refuse, naming the
    keyword, unless the run's builder numbers the caller's nodes and
    branches the same (preflight ties may only append branches)."""
    g = getattr(caller, "graph", None)
    if g is None:  # a Circuit: the run's builder is its own lowering
        return
    h = run.graph
    n = g.num_branches
    if (h.num_nodes != g.num_nodes or h.num_branches < n
            or h.branches[:n] != g.branches
            or any(h.branch_name(i) != g.branch_name(i) for i in range(n))
            or any(h.node_name(i) != g.node_name(i)
                   for i in range(g.num_nodes))):
        raise _options_error(keyword,
            f"simulate({keyword}=...): the run's circuit numbers the "
            "nodes / branches differently from your builder, so the "
            "hook's branch and node ids would address other devices; "
            "this is a kernel defect, please report it")


def _run_on_simulation(circuit, run_opts, kw, sim=None):
    """One pwl run through the kernel object, with simulate()'s resolved
    driver keywords (`kw`, as `run_transient` takes them). Returns
    ``(result, builder)``."""
    if sim is None:  # (simulate() builds it first for the cache hooks)
        sim = Simulation(circuit, run_opts, True)
    sim.set_switch_fn(kw["switch_fn"])
    _rec_mod.attach_loop_feed(sim, "pwl")  # recorders in the loop (0b.6)
    trace = _rec_mod.attach_xdev_trace(sim)  # record=True external devices
    if not kw.keys() - _SIM_RUN_BASE_KW:  # the common call: nothing else
        return _with_trace(_pulsim_module._run_simulation(sim), trace), sim.builder
    get = kw.get
    if get("b_extra_fn") is not None:
        sim.set_source_term(kw["b_extra_fn"])
    if get("step_observer") is not None:
        sim.set_step_observer(kw["step_observer"])
    if get("initial_state") is not None:
        sim.set_initial_state(kw["initial_state"])
    if get("should_continue") is not None:
        sim.set_cancel(kw["should_continue"])
    if get("live_ring") is not None:
        sim.set_live_ring(kw["live_ring"])
    if get("resume_from") is not None:
        sim.restore(kw["resume_from"], False)  # simulate()'s t_start wins
    if get("tick_periods"):
        _graphs = get("tick_marks_from", -1)
        if _graphs < 0:
            for period, fn in zip(kw["tick_periods"], kw["tick_fns"]):
                sim.add_tick(period, fn)
        else:  # design D11: the control graphs' rate groups after them
            _register_graph_ticks(sim, kw, _graphs)
    if get("tick_before") is not None:
        sim.set_tick_before(kw["tick_before"])
    if get("cont_chain") is not None:
        sim.set_continuous_chain(kw["cont_chain"])
    # A resume's tick grid: the kernel re-derives it from the snapshot (the
    # _resume_tick_origins rule); any other key here would be dropped.
    _left = kw.keys() - _SIM_RUN_KW
    if _left and not (get("tick_marks_from", -1) >= 0
                      and _left <= _SIM_GRAPH_TICK_KW) \
            and not (get("resume_from") is not None
                     and _left <= {"tick_origins", "tick_next_ks"}):
        raise AssertionError(
            f"simulate(): run keyword(s) {sorted(_left)} have no "
            "Simulation setter (a kernel defect, please report it)")
    # simulate() attaches the handles; the result reads the builder whose
    # pool the run stamped device state into.
    return _with_trace(_pulsim_module._run_simulation(sim), trace), sim.builder


# The list hand-off of graph rate groups (ControlPlan.fixed_tick_kwargs).
_SIM_GRAPH_TICK_KW = frozenset((
    "tick_origins", "tick_next_ks", "tick_closed_ends", "tick_marks_from",
    "tick_catch_ups", "tick_slots"))


def _register_graph_ticks(sim, kw, n_py):
    """The tick sources of a plan with control graphs on the object: the
    Python ones (add_tick, each at its snapshot slot; a resume's grid is
    re-derived by the kernel), then each graph rate group (add_graph_tick,
    on the graph's grid as fixed_tick_kwargs computed it)."""
    slots = kw["tick_slots"]
    for j, (period, fn) in enumerate(zip(kw["tick_periods"], kw["tick_fns"])):
        if j < n_py:
            sim.add_tick(period, fn, 0.0, False, slots[j])
            continue
        cxx, gi = fn._graph_group
        sim.add_graph_tick(cxx, gi, period, kw["tick_origins"][j],
                           kw["tick_next_ks"][j], kw["tick_closed_ends"][j],
                           kw["tick_catch_ups"][j], slots[j])


def _with_trace(res, trace):
    if trace is not None:
        res._xdev_trace = trace
    return res


def _resolve_loaded_circuit(lc, t_end, dt, t_start, store_every):
    """Unpack a :class:`LoadedCircuit` for :func:`simulate`.

    Returns ``(builder, t_end, dt, t_start, store_every)`` with the
    YAML's ``simulation:`` values filling what the caller left unset,
    or raises ``ValueError`` naming ``lc.source`` when the window it
    would run is empty.
    """
    opts = lc.options
    if t_start == 0.0:
        t_start = float(lc.t_start)
    if t_end is None:
        t_end = float(lc.t_end)
        if not (t_end > t_start):
            why = ("has no top-level 'simulation:' block"
                   if not lc.has_simulation else
                   "has a simulation: block without a t_end after "
                   f"t_start ({t_start!r})")
            raise _options_error("t_end",
                f"simulate(): the YAML {lc.source!r} {why}, so its run "
                f"window is empty (t_end = {t_end!r}). Add a top-level "
                "'simulation: {t_end: ..., dt: ...}' (a sibling of "
                "'circuit:', not nested under it), or pass t_end= to "
                "simulate().")
    if dt is None and lc.dt > 0.0:
        dt = float(lc.dt)
    if store_every is None and int(opts.store_every) != 1:
        store_every = int(opts.store_every)
    return lc.builder, t_end, dt, t_start, store_every


# The `simulation:` keys of a LoadedCircuit that are not its run window:
# simulate() keywords of the same name (add-ai-usage-guide 12.15).
_YAML_RUN_KW = ("enable_newton_line_search", "enable_newton_lm",
                "enable_substep_state_correction", "max_event_iterations",
                "max_newton_iterations", "tol_newton_dx", "tol_newton_res",
                "integrator", "rtol", "atol", "dt_init")
_YAML_WINDOW_KW = ("t_start", "t_end", "dt", "store_every")


def _loaded_run_options(lc) -> dict:
    """The run options a :class:`LoadedCircuit` carries besides its window:
    every key its YAML sets, and every field of ``lc.options`` changed
    from the default since. A changed field simulate() has no keyword for
    is refused by name, never dropped."""
    opts, base = lc.options, SimulationOptions()
    keys = set(getattr(lc, "simulation_keys", ()))
    out = {}
    for name in dir(base):
        if name.startswith("_") or name in _YAML_WINDOW_KW:
            continue
        val = getattr(opts, name)
        if callable(val):
            continue
        if name not in keys and val == getattr(base, name):
            continue
        if name not in _YAML_RUN_KW:
            raise _options_error(name,
                f"simulate(): {lc.source!r}'s loaded.options.{name} = {val!r} "
                "is not its default, and simulate() reads only the YAML "
                f"simulation: keys from a LoadedCircuit; pass it as a keyword "
                "(see help(pulsim.simulate)) or leave loaded.options.{name} "
                "at its default.")
        out[name] = val
    return out


_YAML_PLACEHOLDER = {"integrator": ("kernel", "default"), "dt_init": (0.0,)}


def _yaml_keys_not_honoured(filled, engine, dt, source) -> "list[str]":
    """The YAML run keys of `filled` (name -> value, each filling a keyword
    left unset) to drop: those an engine the run can land on cannot
    honour. Before 12.15 simulate() never read them, so a file that ran
    keeps running: they are dropped with one RuntimeWarning, never raised
    on and never dropped silently. A value that asks nothing is dropped
    without a word: the loader's placeholders (`integrator: kernel` /
    `default`, `dt_init: 0`) and a value equal to the kernel default."""
    eng = {"exact": "dsed"}.get(engine, engine)
    # 'auto': an explicit dt requests the fixed step; without one the
    # run may land on either MNA engine (a blocker routes it to pwl).
    landing = (eng,) if eng in ("pwl", "trbdf2", "dsed") else (
        ("pwl",) if dt is not None else ("pwl", "trbdf2"))
    drop, loud = [], []
    for k, v in filled.items():
        if (v in _YAML_PLACEHOLDER.get(k, ())
                or (_ro.DEFAULTS.get(k) is not None and v == _ro.DEFAULTS[k])):
            drop.append(k)
            continue
        if k == "integrator":
            ok = all(e == "dsed" or (e == "trbdf2" and v == "esdirk43")
                     for e in landing)
        else:
            ok = all(_ro.honoured(k, e) or not _ro.is_requested(k, v, e)
                     for e in landing)
        if not ok:
            drop.append(k)
            loud.append(f"{k}={v!r}")
    if loud:
        _planning.emit("yaml_keys_not_honoured",
            f"simulate({source!r}): the YAML simulation: key(s) "
            f"{', '.join(loud)} are not used: this run can land on "
            f"engine={'/'.join(landing)!r}, which cannot honour them "
            "(pulsim.option_capabilities()). Pass engine= to choose the "
            "engine that does, or remove the key(s).",
            RuntimeWarning, stacklevel=3)
    return drop


# Stage A's plan.resolved_from: where each simulate() keyword's value came
# from. 'explicit' = not the signature's default (an explicit default reads
# 'default'); 'yaml' / 'solver' = filled from a LoadedCircuit / SolverOptions.
_SOLVER_KW = ("enable_nonlinear_refresh", "max_newton_iterations",
              "max_event_iterations", "store_every", "auto_regularize",
              "tol_newton_dx", "tol_newton_res", "enable_newton_line_search",
              "enable_newton_lm", "enable_substep_state_correction",
              "discontinuity_restart", "split_snap", "resolution_diagnostics",
              "inductor_freeze_di_max", "inductor_abs_clamp", "integrator",
              "rtol", "atol", "dt_init")


def _resolved_from(args: tuple) -> "_planning.ResolvedFrom":
    # args: simulate()'s values after `builder`, in signature order
    return _planning.ResolvedFrom(args, _SIMULATE_DEFAULTS)


def _apply_ties(builder, run_circuit, kernel_run, ties):
    """The topology preflight's regularising ties: the ONE place a run
    changes its circuit. Returns ``(run_circuit, report, ties)``: the run's
    own circuit with the ties (the caller's builder and Circuit are never
    changed), or a stand-in builder regularised in place (test doubles);
    sweep(circuit, ...) hands the ties of the run it already made."""
    report = None
    if kernel_run is not None:
        report, ties = kernel_run.preflight, kernel_run.ties
    elif run_circuit is not None:
        run_circuit, report, ties = (
            run_circuit.with_preflight(
                PreflightOptions(auto_regularize=True)))
    else:  # a builder stand-in (test doubles)
        report = builder.run_preflight(
            PreflightOptions(auto_regularize=True))
    return run_circuit, report, ties


def _mark_resolved(resolved: dict, source: str, keys, was, now) -> None:
    for k, a, b in zip(keys, was, now):
        if a is not b:
            resolved.mark(k, source)


# add-complementarity-mode-selection task 4b.3: the fixed engine's default
# guard (a settle ending in a mode that violates a diode's law is re-decided by
# the LCP). Module switch for A/B measurements only, as _dsed_dispatch.MODE_GUARD.
_PWL_MODE_GUARD = True


def _mode_auto_record(chosen, reason, warn=False):
    """mode_selection='auto' resolved: (mode for the run, the record kept
    in ``result.diagnostics['mode_selection_auto']``). ``warn``: the reason
    is a keyword the caller passed, so the fallback is said out loud."""
    if warn:
        _planning.emit("mode_selection_auto",
            f"simulate(mode_selection='auto'): the complementarity selection "
            f"does not apply ({reason}); this run uses the legacy settle.",
            UserWarning, stacklevel=6)
    return chosen, {"requested": "auto",
                    "chosen": "lcp" if chosen == "lcp" else "legacy",
                    "reason": reason}


def _resolve_mode_auto(builder, engine, max_event_iterations,
                       sensitivities=None):
    """mode_selection='auto', resolved in ONE place (`_route`, every engine;
    DECISIONS 26): 'lcp' wherever it applies, the settle (None) where 'lcp'
    would refuse; the reason recorded. The rule per engine: pwl asks the
    kernel (`_lcp_circuit_refusal`: no PWL diode, a gated or Newton device)
    and the max_event_iterations=0 warning; trbdf2 has no 'auto' rule yet;
    the exact engine takes 'lcp' when the circuit has a PWL diode (its
    capability table refuses Newton devices before the run) and the settle
    with sensitivities= (the sensitivity run differentiates the settle)."""
    _k = _pulsim_module  # (not an import: simulate() pays on every call)
    if engine == "dsed":
        if sensitivities is not None:
            return _mode_auto_record(None, "sensitivities")
        _, n_diodes, _ = _k._switch_census(builder.graph, builder.pool)
        return (_mode_auto_record("lcp", None) if n_diodes
                else _mode_auto_record(None, "no_diodes"))
    if engine == "trbdf2":
        return _mode_auto_record(None, "engine 'trbdf2' (no 'auto' rule there yet)")
    reason, device = _k._lcp_circuit_refusal(builder.graph, builder.pool)
    if reason:
        return _mode_auto_record(
            None, f"{reason} ({device})" if device else reason)
    if max_event_iterations is not None and int(max_event_iterations) == 0:
        return _mode_auto_record(None, "max_event_iterations=0", warn=True)
    # _mode_auto_record("lcp", None), inline (pwl's common case, every call)
    return "lcp", {"requested": "auto", "chosen": "lcp", "reason": None}


def simulate(
    builder: "CircuitBuilder | Circuit | LoadedCircuit",
    t_end: Optional[float] = None,
    dt: Optional[float] = None,
    *,
    # --- engine selector ---
    engine: str = "auto",
    # --- DSED variable-step kwargs (only used when engine='dsed') ---
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    dt_init: Optional[float] = None,
    integrator: Optional[str] = None,
    stiffness_threshold: Optional[float] = None,
    h_bdf2: Optional[float] = None,
    # --- common kwargs ---
    t_start: float = 0.0,
    switch_fn: Optional[Callable[[float], SwitchStateMask]] = None,
    b_extra_fn: Optional[Callable[[float], "list[float]"]] = None,
    step_observer: Optional[Callable[[float, "object"], None]] = None,
    start_from_dc_op: bool = False,
    enable_nonlinear_refresh: Optional[bool] = None,
    max_newton_iterations: Optional[int] = None,
    max_event_iterations: Optional[int] = None,
    strict_event_iterations: bool = False,
    max_dt_halvings: Optional[int] = None,
    voltage_sanity_factor: Optional[float] = None,
    store_every: Optional[int] = None,
    auto_regularize: Optional[bool] = None,
    tol_newton_dx: Optional[float] = None,
    tol_newton_res: Optional[float] = None,
    enable_newton_line_search: Optional[bool] = None,
    enable_newton_lm: Optional[bool] = None,
    newton_roundoff_budget: Optional[int] = None,
    enable_substep_state_correction: Optional[bool] = None,
    discontinuity_restart: Optional[bool] = None,
    split_snap: Optional[float] = None,
    resolution_diagnostics: Optional[bool] = None,
    on_impulse: str = "record",
    device_path: Optional[str] = None,
    inductor_freeze_di_max: Optional[float] = None,
    inductor_abs_clamp: Optional[float] = None,
    progress: "bool | int | str" = False,
    initial_state=None,
    should_continue=None,
    closed_loops=None,
    live_stream=None,
    mmc_arms=None,
    on_cache=None,
    controller_period: Optional[float] = None,
    resume_from=None,
    control_tick: str = "state",
    # --- SolverOptions bundle (v1.5 Round 2 ergonomics polish) ---
    solver: Optional["SolverOptions"] = None,
    # --- forward parameter sensitivities (exact path only) ---
    sensitivities: "Optional[Sequence[str]]" = None,
    mode_selection: Optional[str] = None,
    allow_implicit_segments: Optional[bool] = None,
    undriven: Optional[str] = None,
    recorders=None,
    output_rtol: Optional[float] = None,
    record_currents: "Optional[Sequence[str]]" = None,
    dt_out: Optional[float] = None,
    interp_tol: Optional[float] = None,
    edge_limits: Optional[bool] = None,
) -> SimulationResult:
    """Build the cache and run a transient simulation.

    **The one rule** (``engine='auto'``, the v2.0 default)::

        dt given  ->  fixed step, exactly as before
        no dt     ->  the engine picks, and takes the
                      variable-step path whenever it can

    An explicit ``dt`` is a REQUEST for a fixed step, not a hint —
    reading it as the variable engine's step ceiling would silently
    change the answer of every script that already passes one. So
    the modern engine is opt-in by OMISSION, and
    ``result.engine_used`` always says which one ran (with
    ``result.engine_route_reason`` when ``auto`` did not pick the
    variable-step one).

    The engines:

    * ``engine='auto'`` (default) — routes. Variable-step TR-BDF2
      when the circuit and kwargs qualify, fixed-step otherwise.
      Raises, naming the blocker and asking for a ``dt``, when
      neither can serve.

    * ``engine='trbdf2'`` — the variable-step engine by name:
      L-stable second-order composite (TR + BDF2), LTE-controlled
      step, gate edges and controller ticks landed exactly, diode
      crossings localized between steps. ``dt`` (if given) is the
      step CEILING. REFUSES rather than routing, which is what a
      caller who asked for it by name wants to know. Scope: linear
      PWL circuits (nonlinear devices need a Newton loop per stage,
      not wired yet).

    * ``engine='pwl'`` — fixed-step trapezoidal companion + PWL
      state-space cache. **Requires a positive `dt`.** Bit-exact
      reproducibility; matches v1.4.0 output to machine precision.
      Everything the other engines refuse runs here.

    * ``engine='dsed'`` — Path-Based Event-Driven scheduler with
      automatic RK45 / BDF2 dispatch and exact LTI stepping.
      ``dt`` (if supplied) acts as the maximum-step cap ``dt_max``.

    Decision tree, short version:

    * **"Não sei qual escolher"** → pass nothing. That is what
      ``auto`` is for — but read the next section before you
      average anything.
    * **"Preciso do grid fixo / reprodutibilidade bit-exata"** →
      pass ``dt``.

    **Statistics over the result.** Without ``dt`` (and always on
    ``engine='trbdf2'`` / ``'dsed'``) the samples are NOT evenly spaced: the step controller packs them
    around switching edges and diode events — down to femtosecond
    steps after a turn-off — and stretches them across quiet
    intervals. ``result.times`` is that variable grid, so plain sample
    statistics weight each SAMPLE equally instead of each second:

    * ``v[t > t0].mean()`` is wrong. On an L–D–RC rectifier whose
      output averages 6.33 V it reads 3.04 V on ``engine='trbdf2'``
      and 5.01 V with the defaults.
    * ``np.sqrt((v**2).mean())`` is wrong for the same reason.
    * ``v.max()`` / ``v.min()`` need no weighting, but they include
      every event-landing sample, sub-nanosecond excursions too.
    * Slicing by sample index (``v[int(0.7 * len(v)):]``) does not
      select the last 30 % of the TIME.

    Use the time-weighted helpers instead, which are exact for the
    piecewise-linear waveform through the samples on any grid::

        s = pulsim.steady_state_stats(result, "out", last=10 / f_sw)
        s.mean, s.rms, s.ripple_pp
        pulsim.time_average(result.times, result.v("out"), t_from=2e-3)

    With an explicit ``dt`` the grid is uniform and ``.mean()`` agrees
    with them to ~4 significant digits; the helpers are still the
    form that survives dropping the ``dt``.

    Examples
    --------

    Fixed-step (v1.4.0 behaviour)::

        result = pulsim.simulate(b, t_end=5e-3, dt=1e-7)

    Variable-step with default tolerances::

        result = pulsim.simulate(b, t_end=5e-3, engine='dsed')

    Variable-step with tighter accuracy::

        result = pulsim.simulate(
            b, t_end=5e-3, engine='dsed',
            rtol=1e-8, atol=1e-11,
        )

    Variable-step forcing RK45-only (deprecated: warns, removed in the next release)::

        result = pulsim.simulate(
            b, t_end=5e-3, engine='dsed',
            integrator='rk45',
        )

    From a YAML netlist, pass the :class:`LoadedCircuit` itself::

        lc = pulsim.load_yaml_file("examples/rc_circuit.yaml")
        result = pulsim.simulate(lc)          # t_end / dt from the file

    Parameters
    ----------
    builder
        A populated :class:`CircuitBuilder`, an immutable :class:`Circuit`
        (``builder.build()``), or a :class:`LoadedCircuit`
        from :func:`load_yaml_file` / :func:`load_yaml_string`. The run
        never changes it: preflight ties go on the run's own copy
        (``result.plan.ties``, ``result.circuit``). From a
        ``LoadedCircuit`` the run takes ``t_end``, ``dt`` (when the YAML
        sets one), ``t_start`` (when ``t_start`` is left at 0.0) and
        ``store_every`` (when not passed) from its ``simulation:``
        block, and every other key that block sets (Newton tolerances,
        ``integrator``, ``rtol`` / ``atol``, ...: ``loaded.simulation_keys``)
        as the keyword of the same name; a keyword you pass, then
        ``solver=``, wins. A ``loaded.options`` field changed in Python
        that is not a ``simulation:`` key is refused by name. A
        ``LoadedCircuit`` whose ``t_end`` is not after ``t_start`` (no
        top-level ``simulation:`` block, or no ``t_end`` in it) is
        refused with a ``ValueError`` naming the YAML file.
    t_end
        End time, in seconds. Required with a :class:`CircuitBuilder`;
        must be greater than ``t_start``.
    dt
        ``engine='auto'``: given → fixed step of exactly ``dt``;
        omitted → variable-step TR-BDF2 (non-uniform ``result.times``),
        or a ``ValueError`` naming what keeps the circuit off it. ``engine='pwl'``: the fixed step, required.
        ``engine='trbdf2'`` / ``'dsed'``: the step CEILING (``dsed``
        defaults to 10 µs, and steps every ``dt_max / 10`` = 1 µs when the
        gate names no edge: a Python callable without ``next_edge_after``, or
        one whose ``next_edge_after`` answers +inf, which is never read as
        "no edge"; with no ``switch_fn`` the constant mask has no edge and is
        polled only when ``dt`` is given, every ``dt / 10``, except on
        ``integrator='bdf2'`` (every ``h_bdf2 / 10``: its step), on a
        circuit with a diode, when recorders read the stored rows (no
        in-loop feed) and with
        ``sensitivities=...``: those still poll without ``dt``);
        the grid is variable either way.
    engine
        ``'auto'`` (default), ``'trbdf2'``, ``'pwl'`` or ``'exact'`` —
        see above. ``'auto'`` without ``dt`` is ``'trbdf2'``, with ``dt``
        ``'pwl'`` (the route to the exact engine is not a default: pass
        ``engine='exact'``). ``'exact'`` is the canonical name of the event-driven
        exact engine; ``'dsed'`` is its alias (one engine: the result's
        ``engine_used`` and refusals name ``'dsed'``).
        :func:`pulsim.exact_route` reports which segments of a run are
        exact-eligible.
    rtol, atol
        Relative / absolute tolerance for the DSED PI controller.
        Ignored if ``engine='pwl'`` (warning emitted). Defaults:
        ``rtol=1e-6, atol=1e-9``. For ``'trbdf2'`` / ``'auto'``
        (defaults ``1e-5`` / ``1e-8``) they bound the local error
        estimate, which since update-trbdf2-error-control is the true
        local error (it was half of it): pass doubled values for the
        previous step density.
    dt_init
        Initial step for the DSED PI controller (default 1e-9).
    integrator
        DSED override: ``'auto'`` (default), ``'rk45'``, or ``'bdf2'``.
        ``'auto'`` advances every mode that has a closed-form
        propagator (LTI, supported sources, non-defective eigenbasis)
        with the exact stepper, capped at ``dt``; only modes without
        one go to the stiffness detector, which picks DOPRI5 or BDF2.
        ``result.n_exact_steps`` counts the exact steps. ``'bdf2'``
        starts each segment with one backward-Euler step.
        ``'fixed'`` (needs ``dt``): the exact steps go from grid point to
        grid point (k·dt), a full cell ``x <- Φ·x + Γ`` from a cache keyed on
        (mode, dt); a diode event between grid points is located exactly and
        the cell finished by an exact sub-step (counters in
        ``result.exact``: ``n_fixed_steps``, ``fixed_step_flops``).
    stiffness_threshold
        DSED override: ``|λ_max|·h`` ratio above which auto-dispatch
        picks BDF2 (default 10.0).
    h_bdf2
        Fixed step for BDF2 segments under ``integrator='bdf2'`` or
        ``'auto'`` (default 1e-6).
    t_start, default 0.0
        Start time, in seconds: an ABSOLUTE label. Gates, sources,
        ``b_extra_fn`` and recorder windows are read at absolute ``t`` on
        every engine, so the run equals the tail of a run from 0 started
        from the same state. On the exact engine a fresh ``t_start`` run
        refuses the circuit's time-varying sources and controllers by name.
    switch_fn
        Callable ``t -> SwitchStateMask`` controlling the
        switch state at each sample. Without one, a circuit with controlled
        switches is refused (``undriven='refuse'``, the release default).
        On ``engine='trbdf2'`` a callable that does not declare its
        edges (no ``next_edge_after``) is seen only where it is called:
        at each step's start, at equal points of the step plus one
        walking point, and in the bisection (to ``h_min``) of an edge a
        sample finds. Per gate bit: before the bit has closed a pulse
        nothing is guaranteed. Its samples are ``h/4`` apart (at most
        ``h_max/4``) while no other bit toggles, and as coarse as the
        step's end and the walking point while one with wider pulses
        does, so a first pulse can be stepped over unreported (pass
        ``dt`` of at most 4x its width with a single gate bit, start it
        on a source breakpoint or a controller tick, or declare the
        edges). Once it has closed a
        pulse, no later pulse at least half as wide as ``w`` is stepped
        over: while the bit keeps toggling (within twice its last
        period) the samples are ``w/2`` apart, ``w`` the narrower of
        its last high and low widths (at most 4096 samples per step:
        a step longer than ``2048 w`` is sampled ``h/4096`` apart);
        while it is quiet the step is capped at twice the narrowest
        pulse of the run. A floor the step cannot go below (``h_min``,
        a mode's conditioning floor) wins over the cap, and a pulse
        shorter than ``max(16 h_min, 1e-6 h_max)`` is not learned.
    b_extra_fn
        PWL-only: Callable ``t -> list[float]`` adding to the constant
        residual F = J·x + b at each step.  An entry ``e`` on a voltage
        source's row gives v(+) − v(−) = V − e (write −v to add v); on
        a node row it draws a current ``e`` out of the node.  Defaults
        to None.  ``fn.interpolate_between_steps = True`` declares it
        linear between the grid instants (a value a ``step_observer``
        sets every step): a read inside a step (a restart stage, a split
        piece) is then the line between the step-end values; without it
        each read is a call at its time (a held value that jumps). The
        declaration is pwl only, and kept for a sum only when every part
        declares it; otherwise a :class:`SourceTermWarning` says it is
        not applied. A resumed run (``resume_from``, each
        ``Simulation.run_until`` chunk) reads its first step by calls.
    start_from_dc_op
        PWL-only: If ``True``, seed the initial state from
        :func:`compute_dc_op` instead of zero.
    should_continue
        ``() -> bool`` polled once per step. ``False`` stops the run and
        returns the trace up to there: ``result.times[-1] < t_end``, no
        exception (a live scope keeps what it drew). A callback that
        raises propagates. The analyses raise :class:`Cancelled` instead
        (``compute_dc_op``, ``run_ac_sweep``, ``run_mna_sweep``,
        ``compute_temperature``). GUI Cancel button:
        ``should_continue=lambda: not cancel.is_set()`` with
        ``cancel = threading.Event()``.
    enable_nonlinear_refresh
        ``None`` (default): the kernel stamps the Newton devices when
        the circuit has any. ``True`` forces the static chain.
        ``False`` on a circuit with a smooth / Shockley diode, MOSFET
        or IGBT raises :class:`UnsupportedError` (it would simulate
        them as open circuits).
    closed_loops, step_observer, controller_period
        Controllers, on ``pwl``, ``trbdf2`` and ``dsed`` (``dsed``: from
        ``t_start=0``; every-step observers refused). Each ``ClosedLoop`` (``period``) and a
        ``step_observer`` with ``controller_period`` (or a ``.period``)
        is a tick source: source j runs at ``t_start + k*T_j``,
        ``ceil(span / T_j)`` times, sources due at one instant in
        registration order (loops, then the observer). ``trbdf2``
        lands each instant; ``pwl`` delivers it at the first grid
        point at or after it (warns when ``T_j`` is not a multiple of
        ``dt``; ``T_j < dt`` raises). A ``step_observer`` without a
        period runs every ``pwl`` step. ``controller_period`` without
        a ``step_observer`` raises ``ValueError``. The result carries
        ``control_tick_counts`` and ``control_tick_jitter_max``.
    max_newton_iterations, max_event_iterations
        PWL-only: forwarded to :class:`SimulationOptions`.
    tol_newton_dx, tol_newton_res
        ABSOLUTE Newton tolerances on ``||dx||_inf`` and
        ``||residual||_inf``; ``None`` keeps the engine default
        (1e-9). Do not loosen them to get past a Newton abort — that
        has produced silently wrong operating points (see
        :class:`SolverOptions`). Cross-check on the other engine
        instead (``engine='pwl'`` with an explicit ``dt`` after a
        TR-BDF2 abort). Nominals declared on the circuit
        (``CircuitBuilder.set_nominal``): ``engine='pwl'``'s transient
        step test also passes per unknown at ``tol_newton_dx *
        max(1, nominal)``; nothing declared: the absolute test alone.
    newton_roundoff_budget
        ``pwl`` / ``trbdf2``: the most consecutive Newton solves that
        may be accepted at roundoff with no converged solve between
        them (default 130, ten times the worst honest run measured).
        One more raises :class:`NewtonRoundoffBudgetExceeded`, a
        :class:`SimulationAborted` with the partial result.
        On ``trbdf2`` an accept whose last Newton step is within the
        rounding of the iterate's own magnitudes is not counted, also
        when the state stays large from step to step (a 1e12 V run
        completes at any budget); the budget then stops only runs of
        accepts that a start state larger than the iterate let through.
    sensitivities
        ``engine='dsed'`` only (every other engine refuses it):
        parameter names ``"<component>.<field>"`` (``R``, ``L``,
        ``C``, ``V``; ``"<switch>.duty"`` of a trailing-edge PWM).
        The run is the exact stepper with events located and no event
        projection; the result gains ``.sensitivity`` (``states``
        ``(n, n_state, n_p)``), ``.sens(signal, param)`` and
        ``.kpi(signal, kind, with_grad=True)``. Exact or refused, never
        a finite difference: see :mod:`pulsim.sensitivity`.

    mode_selection
        How PWL diodes are decided at an event. ``None`` / ``'legacy'``
        (default): the settle; on ``engine='dsed'`` a guard judges
        each settled mode on its own exact trajectory and re-decides an
        event whose mode violates a diode's law with the complementarity
        problem (LCP) — counted in ``result.diagnostics['mode_guard']``.
        On ``engine='pwl'`` the same guard runs after every settle that
        ends without a consistent mode (a mask cycle or an exhausted
        budget). ``'lcp'``: the LCP decides every event (on ``trbdf2``
        every zero-time diode cascade whose settled mode is not a clear,
        consistent answer),
        counters in ``result.diagnostics['mode_selection']``.
        ``'shadow'``: the default run, plus the LCP solved beside it;
        disagreements in ``result.diagnostics['mode_shadow']``.
        ``'auto'``: ``'lcp'`` wherever it applies, the legacy settle where
        ``'lcp'`` would refuse (no PWL diode, a gated device, a Newton
        device, ``sensitivities=``, ``max_event_iterations=0``) and on
        ``engine='trbdf2'``, where an explicit ``'lcp'`` runs but there
        is no 'auto' rule yet; the choice and its reason in
        ``result.diagnostics['mode_selection_auto']``, with a warning for
        ``max_event_iterations=0`` only. A failure of the LCP during
        the run is not caught (it raises as under ``'lcp'``).
    allow_implicit_segments
        ``engine='exact'`` (alias ``'dsed'``) only. A segment whose mode the
        exact kernel cannot step (a user ``b_extra_fn``: ``feature='source'``;
        a stiff, near-defective mode: ``'cost'``; a circuit its extractor
        rejects: ``'extraction'``) raises :class:`UnsupportedError` naming the
        rule, unless this is ``True`` (the segment is then integrated
        numerically and recorded in ``result.exact['segments']``).
        ``integrator='bdf2'`` (deprecated) is numeric throughout and is not
        refused. On other engines passing it raises :class:`UnsupportedError`.

    undriven
        Controlled switches that nothing drives (no ``switch_fn``, no
        closed loop's gate). ``None`` (default): ``'refuse'`` since the
        number-changing release (``pulsim._plan.DEFAULT_UNDRIVEN``; before
        it ``pwl`` and ``'exact'`` ran them all CLOSED with a warning and
        ``'trbdf2'`` refused them: pass ``undriven='closed'`` for the old
        fixed-step / exact behaviour). The policy applies when nothing
        drives any switch (a partial drive is the drive's). ``'refuse'``:
        :class:`UnsupportedError` (``feature='switch_fn'``) naming every
        undriven switch, on every engine. ``'open'`` / ``'closed'``: they
        run OPEN / CLOSED on every engine and through ``'auto'`` (which
        may then take ``trbdf2``), with one entry in
        ``result.diagnostics['undriven']`` instead of a warning.

    resolution_diagnostics
        ``engine='pwl'`` only, default OFF (it costs 5-14 %): ``True``
        records ``res.resolution`` (a per-step truncation estimate of
        the linear capacitors and inductors relative to each one's
        running peak, floored at 1e-3 of its kind's peak, the runs of
        >= 4 sign-alternating steps of any state entry, and the fraction
        of steps that could not be estimated) and warns once
        (:class:`ResolutionWarning`) when ``lte_max > 1e-2``, a run
        exists or over half the steps are unestimated. An estimate, not
        an error bound; the states are the same bit for bit either way.

    recorders
        Every engine. A list of :class:`pulsim.Recorder`: kernel probes
        (``"v(dp) - v(dn)"``, ``"v(out)*i(L1)"``) with exact windowed /
        per-period statistics (time-weighted, clipped exactly at the
        window edges), kept samples (every / every n-th / none) and both
        limits at events (exact engine). Read ``res.recorded[name]``
        (:class:`pulsim.Recording`). Fed in the loop where the engine
        allows it, otherwise by a kernel-side pass over the stored arrays
        (``res.recorder_feed["why"]``; ``store_every > 1`` is refused by
        name there). In the loop of ``engine='exact'`` each step's integral
        and RMS are the closed form of its mode (independent of the output
        grid); a piece without one (``res.recorder_feed["closed_form"]``)
        is the line between samples and warns. ``resume_from`` continues
        the record from the snapshot's recorder state. Without it nothing
        changes. A :class:`pulsim.RecordOptions` in the list selects what
        the result keeps: ``what=pulsim.Probes(["v(out)", "i(L1)"])``
        stores one column per probe (``res["v(out)"]``) and releases the
        state rows (``res.states`` raises naming ``what``); ``Probes()``
        takes the circuit's declared probes (``builder.add_probe``).

    record_currents
        ``engine='pwl'`` / ``'trbdf2'``: names of linear capacitors whose
        current the run records at every stored row, the companion current
        the integrator committed (KCL holds there with the other devices'
        ``res.i``). ``res.i(C)`` of a capacitor reads it and refuses on a run
        that did not name it; ``res.derived.i_smooth(C)`` is ``C·dv/dt`` of
        the stored voltage. A run that names none pays nothing per step.
        ``builder.add_probe("i(C)")`` declares the same recording on the
        circuit (one mechanism: the same table and law).

    output_rtol
        ``engine='exact'`` only. Default ``None``: ``1e-5``
        (``pulsim._plan.DEFAULT_OUTPUT_RTOL``) where the rule can act, since
        the number-changing release; ``0`` turns the rule off (the old
        samples: one per step — the 10 us step cap without ``dt``, or its
        1 us gate poll (``dt_max / 10``) when a plain-callable gate names no edge). Without
        ``dt``, ``store_every`` or sensitivities (and not with
        ``integrator='bdf2'``), the exact engine returns every event instant (both
        limits where the state jumps) and between events samples spaced so
        that, between events, linear interpolation of the returned samples
        is within ``max(output_rtol * range, atol, floor)`` of the exact
        solution at every instant, for every STORED COLUMN — the states and
        the recovered node voltages and branch currents (``range``: that
        column's range over the run so far, through the end of the exact
        step that holds the line, at least 1e-3 of its peak; ``atol``: the
        run's absolute tolerance, one scalar, default 1e-9 — an absolute
        floor, so a column near 0 is held to ``atol``, not to rounding;
        ``floor``: the column's rounding floor, ``16·eps·Σ|terms|`` of its
        evaluation from the modal state). No column is promised below its
        own rounding floor: a column whose chord bound only fits through its
        floor is certified constant up to rounding at that floor, does not
        cut the samples, and is counted
        (``diagnostics['output_grid']``: ``n_output_floored`` rule calls,
        ``output_floor_max``, ``output_floor_by_column`` per stored column).
        The sample at an event is its left limit; after an event that
        changed the mode or a source's piece the solution 2 ps later is a
        sample too, so plain interpolation of ``res.times`` draws a jump of
        a node voltage as a jump (over those 2 ps: the one line outside the
        promise), not as a ramp to the next sample.
        "Exact solution" here is the flow WITH the parasitic cluster
        projected at each event: modes whose time constant is below 1e-6 of
        the run's resolved time scale are settled at the event instant (the
        run without the rule lets them decay over their few time constants).
        Every such projection is recorded (``diagnostics['output_grid']``:
        ``n_projections``, ``projection_max_by_column``, and ``projections``,
        the first 1000 as ``{t, amplitude, column, tau}``: the largest
        projected amplitude, its stored column and the cluster's slowest time
        constant). Recorders on such a run read a window's min / max inside a
        step from its closed form where one exists (a constant plus one damped
        sinusoid or at most two real exponentials), else at the step ends,
        counted (``res.recorder_feed['closed_form']['n_extrema_ends']``).
        The samples are read from the exact steps the run takes without the rule
        (``n_exact_steps`` counts steps, the samples are ``n_output_samples``;
        a step end that the chord from the last stored sample already covers
        is not stored, so a slow or constant stretch keeps few samples);
        the event projection then removes only the parasitic cluster. Read
        ``res.diagnostics['output_grid']``: ``n_output_capped`` (intervals
        where the 4096-sample cap bit) and ``n_output_unbounded`` (steps of
        a mode without a diagonalising basis, which keep the step cap's
        grid); both warn. ``output_budget_t`` is the time the run's sample
        budget (2e6 cut steps, ``pulsim._dsed_dispatch.OUTPUT_BUDGET``) ran
        out, from where the step cap's grid holds (warns; ``None`` when it
        did not). Ignored with ``dt`` / ``store_every``; with recorders the
        run is the one without them (the rule also sets how events are
        located and projected), and their statistics stay closed forms
        (see ``recorders``); refused by name on the other engines, with
        ``integrator='bdf2'``, sensitivities, and the non-native fallback.

    dt_out
        ``engine='exact'`` only, default ``None`` (the rows are the steps).
        An output grid separate from the step: the stored rows are the run's
        start, every ``t_start + k*dt_out`` before ``t_end``, every event
        instant (its left limit; the right limit in ``res.right_limit_states``,
        as without the grid) and ``t_end``. A grid row is the exact flow from
        the start of the step that holds it, so the steps, events, ticks and
        states are those of the run without it. A step end within rounding
        of a grid instant is that row. The event-driven integrator only:
        refused by name with ``output_rtol``, ``store_every``,
        ``integrator='fixed'``, a circuit routed to another integrator (pass
        ``integrator='rk45'``), ``resume_from``, sensitivities, a numeric
        (non-exact) segment and the junction temperature loop.

    interp_tol
        ``engine='trbdf2'`` only, default ``None`` (1e-3; ``0`` = off; not
        the step control before 3.2: a mode change's probe still commits by
        backward Euler). The stage-point interpolation test: a
        TR-BDF2 step is rejected and retaken smaller when its trapezoidal
        stage (at ``t + (2-sqrt(2))*h``) lies farther than
        ``interp_tol*S + atol`` from the straight line between the step's
        two ends, on any node voltage or branch current (``S``: the largest
        ``|value|`` the node voltages, or the branch currents, of that
        unknown's connected part of the circuit have reached, so a far rail
        or a thermal network does not set it); its ratio also
        bounds how fast the next step grows. The truncation estimate sees
        only capacitor voltages and inductor currents; a switch node with
        no capacitance commutates on node voltages and branch currents
        alone, and without the test an IGBT leg's turn-on energy read
        +396 % and a 48 V buck's turn-off -14 %. Exempt: restart steps,
        ESDIRK43 except after a gate edge whose probe moved the states (it
        then tests its stage at ``c = 1/2``), the run's first step (its start state need not be
        consistent), steps at or below ``min(1e-4*h_max, 1e-2*r)`` (``h_max``
        the step ceiling, ``r`` the shortest rise or fall of a pulse
        source), deviations within
        the linear solve's round-off (10x ``tol_newton_dx`` on Newton
        steps), and a step whose deviation does not fall as the step
        shrinks (a jump no step resolves).
        ``res._trbdf2_stats['n_interp_rejects']`` counts its rejects and
        ``['n_interp_standdowns']`` the spans it stood down over (split
        ``_jump`` / ``_floor`` / ``_newton``). It costs time as well as
        steps; ``docs/solvers.md`` tabulates both.
        Refused by name on the other engines.

    edge_limits
        ``engine='trbdf2'`` only, default ``None`` (False, opt-in). ``True``
        stores the right limit of every gate edge (``res.right_limit_index``),
        including a linear circuit's, whose restart solves none, of a start
        settle that changed the mode, and of a chatter break's decision; the
        views and ``res.avg`` read them. Opt-in because on 13 of the 113
        shipped references they moved derived readings away from
        ``engine='dsed'`` (e.g. a Newton-diode clamp read kilovolts).
        ``False``/``None``: the records before 3.2. Refused by name on the
        other engines, which always store their events' right limits.

    The keywords below are honoured on the engines named; any other engine
    refuses a set value by name (``UnsupportedError``, ``feature`` = the
    keyword; ``pulsim.option_capabilities()`` is the table), except a value
    that means "off", which passes: ``False`` for ``strict_event_iterations``,
    ``enable_newton_line_search``, ``enable_newton_lm``,
    ``enable_substep_state_correction`` and ``discontinuity_restart``, and
    ``max_dt_halvings=0``. ``engine='dsed'`` also accepts
    ``device_path='legacy'`` (and refuses ``'interface'``). ``engine='auto'``
    without ``dt`` routes to ``pwl`` for a ``pwl``-only one.

    strict_event_iterations
        ``pwl``, default False: True raises when a step's diode iteration
        exceeds ``max_event_iterations``, instead of keeping the last
        consistent solve with a warning.
    max_dt_halvings
        ``pwl``, default None (6): a step that fails at ``dt`` is retaken as
        up to 2**n sub-steps (``res.dt_retries``); 0 disables the retry.
    voltage_sanity_factor
        Every engine, default None (100): warn (``implausible_voltage``)
        when a node voltage exceeds this many times what the sources explain.
    auto_regularize
        Every engine, default None (True): tie floating subnets to ground
        through 1 GOhm on the run's copy and say so; False keeps the error.
    enable_newton_line_search
        ``pwl`` / ``trbdf2``, default None (off): damp each Newton step by a
        line search.
    enable_newton_lm
        ``pwl`` / ``trbdf2``, default None (off): Levenberg-Marquardt
        fallback for a Newton solve that stalls.
    enable_substep_state_correction
        ``pwl``, default None (follows ``discontinuity_restart``): split a
        step at a commutation inside it.
    discontinuity_restart
        ``pwl``, default None (True; not under ``mmc_arms``): restart the
        integration at each switching event.
    split_snap
        ``pwl``, default None (1e-6; 2.1.0: 0.01): band, as a fraction of
        ``dt``, inside which a split edge snaps to the grid point.
    on_impulse
        Every engine, default ``'record'``: an impulsive re-initialisation is
        recorded in ``res.reinit_records``; ``'warn'`` also warns,
        ``'error'`` raises ``UnsupportedError(feature='impulse')``.
    device_path
        ``pwl`` / ``trbdf2``, default None (``'interface'``): which code
        stamps the Newton devices; ``'legacy'`` is deprecated (4.0).
    inductor_freeze_di_max, inductor_abs_clamp
        ``pwl``, default None (off): post-solve guards that overwrite an
        inductor's current (freeze a jump larger than this, then clamp
        ``|i|``); each firing is listed on the result.
    progress
        Every engine, default False: True prints every 10 %, an int every N %,
        ``'bar'`` an ASCII bar.
    initial_state
        Every engine, default None (the circuit's ICs): the state vector to
        start from.
    live_stream
        ``pwl`` / ``trbdf2``, default None: a ``NativeLiveStream`` that
        receives the stored rows as the run goes.
    mmc_arms
        ``pwl``, default None: MMC arm blocks driven by the fixed-step
        observer / ``b_extra`` pair.
    on_cache
        ``pwl``, default None: ``hook(cache)`` called with the run's PWL
        cache; may return an ``(observer, b_extra)`` pair (e.g. an
        electro-thermal loop that refactors resistances mid-run).
    control_tick
        Every engine, default ``'state'``: a controller samples the state at
        its own tick instant; ``'label'`` is deprecated (4.0).

    Returns
    -------
    SimulationResult
        The full per-sample state-vector history, on a uniform grid
        when ``dt`` was given and a variable one otherwise (see
        *Statistics over the result* above).

    Raises
    ------
    ValueError
        On unknown ``engine``; on ``engine='pwl'`` without ``dt``;
        on invalid DSED options (negative tolerance, unknown
        ``integrator``).
    ResolutionWarning
        A ``UserWarning``: the fixed ``dt`` does not resolve the circuit
        (see ``resolution_diagnostics``).
    UserWarning
        When DSED-only kwargs are passed with ``engine='pwl'`` (they
        are silently ignored — the warning is informational so
        scripts that copy-paste kwargs don't break suddenly).
    UnsupportedError
        A ``ValueError`` naming ``engine`` and the ``device`` (branch)
        or ``feature`` (keyword) the engine cannot simulate or honour;
        ``pulsim.engine_capabilities()`` is the device-kind table.
        Catch it by name, never with ``except Exception``.
    NotImplementedError
        On ``engine='dsed'`` from a :class:`CircuitBuilder` when
        the per-mask (A, b) extractor rejects the circuit (e.g.
        coupled inductors); it is also an ``UnsupportedError``. For
        PED today with a user-supplied LTI system, use
        :func:`pulsim.dsed.run_user_lti` directly.
    """
    # add-probes-and-recorders: above every engine dispatch, so every
    # engine's result goes through the same kernel recorder pass.
    if recorders:
        # F-B2-1: in-loop recorders on the exact engine integrate each step in
        # closed form, so output_rtol is kept: the run is the one without them
        _kw = {k: v for k, v in locals().items() if k != "recorders"}
        from ._recorders import simulate_with_recorders as _with_rec
        return _with_rec(simulate, _kw, recorders)
    if record_currents is not None and not _pulsim_module._XdevTrace._record_currents():
        # probes 6.1: the capacitors whose committed current the run records
        return _rec_mod.simulate_recording_currents(simulate, dict(locals()),
                                                    record_currents)
    # add-kernel-simulation-object Stage A: plan -> engine table -> finalize.
    # Whatever applies to every engine is resolved in _plan_run, above the
    # dispatch; an engine runner reads only the plan (test_run_plan.py).
    # Positional, not **locals(): locals() of this frame costs ~1 us per
    # call. Two tuples of <= 30 names each: a longer call or tuple literal
    # compiles to one LIST_APPEND per name. test_run_plan keeps both
    # halves, and _plan_run's tuple, equal to the signature's order.
    # add-kernel-simulation-object 8.3: the run's warnings, recorded as
    # they are emitted (_planning.emit) and kept on the result.
    _msgs = []
    _tok = _RUN_MESSAGES.set(_msgs)
    try:
        plan = _plan_run(builder, *((
            t_end, dt, engine, rtol, atol, dt_init, integrator,
            stiffness_threshold, h_bdf2, t_start, switch_fn, b_extra_fn,
            step_observer, start_from_dc_op, enable_nonlinear_refresh,
            max_newton_iterations, max_event_iterations, strict_event_iterations,
            max_dt_halvings, voltage_sanity_factor, store_every, auto_regularize,
            tol_newton_dx, tol_newton_res, enable_newton_line_search,
            enable_newton_lm, newton_roundoff_budget) + (
            enable_substep_state_correction, discontinuity_restart, split_snap,
            resolution_diagnostics, on_impulse, device_path,
            inductor_freeze_di_max, inductor_abs_clamp, progress, initial_state,
            should_continue, closed_loops, live_stream, mmc_arms, on_cache,
            controller_period, resume_from, control_tick, solver, sensitivities,
            mode_selection, allow_implicit_segments, undriven, recorders, output_rtol,
            record_currents, dt_out, interp_tol, edge_limits)))
        try:
            res = (_step_sensitivities(plan, sensitivities)
                   if sensitivities is not None
                   else _finalize(_ENGINES[plan.engine](plan), plan))
        except UnsupportedError as e:   # 'auto' took the exact engine, which refused by name
            res = _auto_exact_fallback(builder, plan, e)
    except TypeError:   # a time given as text: named (no bytecode unless one is raised)
        _planning.refuse_text_times(t_end=t_end, dt=dt, t_start=t_start, dt_init=dt_init,
                                    dt_out=dt_out)
        raise
    finally:
        _RUN_MESSAGES.reset(_tok)
    # _keep_messages inlined: a call frame per simulate() (overhead ratchet)
    d = getattr(res, "diagnostics", None)
    if d is None:
        d = res.diagnostics = {}
    d["messages"] = tuple(_msgs)
    return res


# Set while 'auto' re-plans a run the exact engine refused: the route then
# keeps the variable step (update-number-changing-release).
_AUTO_EXACT_OFF = contextvars.ContextVar("pulsim_auto_exact_off", default=False)


def _auto_exact_replan(builder, args, err):
    """The plan of the same call with the exact route off (trbdf2, or the
    'auto' rule's own refusal), the exact engine's refusal kept as the first
    route reason. (A snapshot the exact engine wrote has no other route: its
    refusal stands.)"""
    if _exact_snapshot(args[list(_SIMULATE_DEFAULTS).index("resume_from")]):
        raise err
    run = _RUN_MESSAGES.get()
    n = len(run) if run is not None else 0
    tok = _AUTO_EXACT_OFF.set(True)
    try:
        plan2 = _plan_run(builder, *args)
    finally:
        _AUTO_EXACT_OFF.reset(tok)
    _drop_repeats(n)
    why = (f"engine='auto': the exact engine refused the run "
           f"({getattr(err, 'feature', '') or type(err).__name__}: "
           f"{str(err).splitlines()[0][:160]})")
    return plan2._replace(route_reasons=(why, *plan2.route_reasons))


def _auto_exact_fallback(builder, plan, err):
    """engine='auto' routed a run to the exact engine and it refused by name:
    the same call again with the exact route off. A refusal raised mid-run
    has already called the run's callbacks once. (A refusal of the exact
    route's PLAN is re-planned in _plan_run.) Any other run's refusal is
    re-raised unchanged."""
    if plan.engine_asked != "auto" or plan.engine != "dsed":
        raise err
    run = _RUN_MESSAGES.get()
    n = len(run) if run is not None else 0
    plan2 = _auto_exact_replan(builder, plan.resolved_from._args, err)
    res = _finalize(_ENGINES[plan2.engine](plan2), plan2)
    _drop_repeats(n)
    return res


_RUN_MESSAGES = _planning.RUN_MESSAGES


def _drop_repeats(n: int) -> None:
    """After an 'auto' fallback re-planned (and re-ran) the call: a message the
    refused attempt already recorded (the run's first ``n``) is recorded once."""
    run = _RUN_MESSAGES.get()
    if run is not None:
        seen = set(run[:n])
        run[n:] = [m for m in run[n:] if m not in seen]


def _step_sensitivities(plan, names):
    """simulate(sensitivities=[...]) on 'pwl' / 'trbdf2': the kernel's
    stage recurrence (add-parameter-sensitivities group 5) carried by the
    run itself; ``res.sensitivity`` / ``res.sens`` as on the exact path."""
    from .sensitivity import StepSensitivityResult, _step_names
    engine = plan.engine
    if engine == "dsed":   # the exact path's post-pass, planned in _plan_run
        return _finalize(_ENGINES[engine](plan), plan)
    names = _step_names(names, engine)
    d = plan.drive
    ctl = d.control
    if (d.user_b_extra_fn is not None or d.user_step_observer is not None
            or d.user_closed_loops or (ctl is not None and ctl.ticks)
            or d.mmc_arms or d.on_cache is not None
            or _c_block_drives_switches(plan.builder)):
        raise _unsupported(
            engine, "sensitivities",
            f"simulate(engine={engine!r}, sensitivities=...): a b_extra_fn, "
            "step_observer, closed loop, control tick, C block that drives "
            "switches, mmc_arms or on_cache "
            "hook feeds the circuit values the sensitivity recurrence cannot "
            "differentiate. Use engine='dsed' for a closed loop.")
    via = (plan.step.via_simulation if engine == "pwl"
           else plan.circuit is not None and plan.kernel_run is None)
    if not via:
        raise _unsupported(
            engine, "sensitivities",
            f"simulate(engine={engine!r}, sensitivities=...): this run takes "
            "the driver outside the kernel Simulation object (a sweep "
            "replay or a control_tick='state' graph), which carries no "
            "sensitivities.")
    plan.step.run_options.sensitivities = _step_duty_names(plan, names)
    res = _finalize(_ENGINES[engine](plan), plan)
    sr = StepSensitivityResult.from_trace(
        res.sensitivity_trace, plan.builder, engine)
    sr.params = list(names)
    res.sensitivity = sr
    res.sens = sr.sens
    return res


def _step_duty_names(plan, names):
    """'<switch>.duty' on pwl / trbdf2 (add-parameter-sensitivities 6.1): the
    gate must be a fixed-period trailing-edge PWM of that switch alone (the
    exact path's own check); the kernel gets '<switch>.duty#T=<period>' and
    moves the OFF edge by dτ/dD = T."""
    from .sensitivity import _duty_period
    out = []
    for nm in names:
        comp, _, fld = nm.rpartition(".")
        if fld != "duty":
            out.append(nm)
            continue
        b = plan.builder
        bit = int(b.switch_index_of(comp))
        sf = plan.drive.switch_fn
        if sf is None or not hasattr(sf, "next_edge_after"):
            raise _unsupported(
                plan.engine, "sensitivity_parameter",
                f"sensitivities: {nm!r}: the duty is a parameter only of a "
                "gate built with make_pwm_switch_fn (its edges are known).")
        T, _D = _duty_period(sf, bit, plan.t_end, nm,
                             int(b.graph.num_switches))
        out.append(f"{nm}#T={T!r}")
    return out


# Stage A's plan.resolved_from compares each keyword with these: taken from
# the function object at import (a caller may wrap pulsim.simulate).
_SIMULATE_DEFAULTS = {"t_end": simulate.__defaults__[0],
                      "dt": simulate.__defaults__[1], **simulate.__kwdefaults__}


def _undriven(engine, builder, stacklevel=2, policy=None):
    """The switch_fn of a run given none (Stage A, task 5.2): ONE function.
    ``policy`` 'open' / 'closed' (simulate(undriven=...), decided by
    `_undriven_policy` above the dispatch): that constant mask on every
    engine, silent (the plan carries the one diagnostic). ``policy`` None:
    today's three per-engine behaviours (DECISIONS 8 / 23.1). 'trbdf2': all
    OPEN, silent. 'pwl' / 'dsed': all
    CLOSED (the v1 legacy), with a warning when the circuit has controlled
    switches (a bridge leg would shoot through). Each engine calls it where
    it always decided this: trbdf2 while planning, pwl after the cache hooks,
    dsed inside its dispatcher (`stacklevel`: the caller's frame depth)."""
    n_sw = builder.graph.num_switches
    if policy is not None:
        mask = SwitchStateMask(n_sw)
        for i in range(n_sw if policy == "closed" else 0):
            mask.set(i, True)
        return make_constant_switch_fn(mask)   # native: no Python call per step
    if engine == "trbdf2":
        # No driver: all-OPEN here (the v2.0 semantics; the
        # fixed engine's all-CLOSED legacy default is what the
        # router sends this case to instead — flipping THAT is
        # its own breaking change, not this one).
        return make_constant_switch_fn(SwitchStateMask(n_sw))
    if engine == "pwl":
        try:
            _, _n_diode, _controlled = _switch_census(
                builder.graph, builder.pool)
        except (AttributeError, TypeError):  # test doubles w/o pool
            _controlled = []
    else:
        try:
            from ._pulsim import _switch_census as _census
            _, _nd, _controlled = _census(
                builder.graph, builder.pool)
        except (AttributeError, TypeError):  # test doubles w/o pool
            _controlled = []
    if _controlled:
        if engine == "pwl":
            _planning.emit("undriven_switches",
                f"simulate(): no switch_fn was given, but the "
                f"circuit has {len(_controlled)} controlled "
                f"switch(es) (indices {list(_controlled)}). They "
                "default to ALL CLOSED, which short-circuits "
                "bridge legs (shoot-through). Pass an explicit "
                "switch_fn / closed_loops that drives these bits. "
                "simulate(undriven='refuse') makes this an "
                "error.",
                stacklevel=stacklevel)
        else:
            _planning.emit("undriven_switches",
                f"simulate(engine='dsed'): no switch_fn was given, "
                f"but the circuit has {len(_controlled)} controlled "
                f"switch(es) (indices {list(_controlled)}). They "
                "default to ALL CLOSED, which short-circuits bridge "
                "legs (shoot-through). Pass an explicit switch_fn.",
                stacklevel=stacklevel)
    default_mask = SwitchStateMask(n_sw)
    for i in range(n_sw):
        default_mask.set(i, True)
    if engine == "pwl":
        # Evaluated in C++: no Python callable in the step loop.
        return make_constant_switch_fn(default_mask)
    try:   # native and edge-free: no Python call per step (pwl's default too)
        from . import _pulsim as _nat   # type: ignore[attr-defined]
        return _nat.make_constant_switch_fn(default_mask)
    except (ImportError, AttributeError):
        return lambda _t: default_mask


def _undriven_policy(builder, policy, engine):
    """simulate(undriven='refuse' | 'open' | 'closed') when nothing drives
    the switches (task 11.3, DECISIONS 26): None when the circuit has no
    controlled switch (diode bits are the solver's), else ``(policy,
    names)``; 'refuse' raises, naming every undriven switch. Above the
    route: the same answer on every engine and through 'auto'."""
    try:
        _, _nd, controlled = _switch_census(builder.graph, builder.pool)
    except (AttributeError, TypeError):  # test doubles w/o pool
        return None
    if not controlled:
        return None
    by_bit = {}
    g = builder.graph
    for br in range(g.num_branches):
        name = g.branch_name(br)
        try:
            by_bit[builder.switch_index_of(name)] = name
        except IndexError:   # not a switching branch
            pass
    names = tuple(by_bit.get(i, f"#{i}") for i in controlled)
    if policy == "refuse":
        raise _unsupported(
            engine, "switch_fn",
            f"simulate(undriven='refuse'): {len(names)} controlled switch(es) "
            f"have no driver: {', '.join(names)}. Drive them with switch_fn= "
            "(e.g. make_pwm_switch_fn) or closed_loops=, or pass "
            "undriven='open' / 'closed' to run them in that state.",
            device=names[0])
    return policy, names


def _uniform_checks(engine, store_every, max_event_iterations, max_dt_halvings,
                    on_impulse, integrator):
    """_plan.UNIFORM_ENGINE_RULES (the number-changing release, DECISIONS
    26), right after the route: (1) the count checks with ONE message on
    every engine that reads the count — pwl all three, trbdf2
    max_event_iterations (the exact engine refuses all three by name in
    `_route`) — before pwl's mmc_arms combinations (today pwl's own block
    checks them after those, trbdf2's kernel words its own message); (2)
    on_impulse='warn' / 'error' refused by name where the run cannot detect
    an impulse: the exact engine's integrator='bdf2' (numeric throughout, no
    projection, no record). The messages are pwl's (its block keeps them
    inline: simulate()'s fixed overhead)."""
    if engine == "pwl" and store_every is not None and int(store_every) < 1:
        raise _options_error("store_every",
            f"simulate(store_every={store_every}): must be >= 1 "
            "(1 records every step)")
    if engine != "dsed" and max_event_iterations is not None \
            and int(max_event_iterations) < 0:
        raise _options_error("max_event_iterations",
            f"simulate(max_event_iterations={max_event_iterations}"
            "): must be >= 0 (0 disables event iteration)")
    if engine == "pwl" and max_dt_halvings is not None and int(max_dt_halvings) < 0:
        raise _options_error("max_dt_halvings",
            f"simulate(max_dt_halvings={max_dt_halvings}): must "
            "be >= 0 (0 disables the retry)")
    if engine == "dsed" and on_impulse != "record" and integrator == "bdf2":
        raise _unsupported(
            "dsed", "on_impulse",
            f"simulate(engine='dsed', integrator='bdf2', on_impulse="
            f"{on_impulse!r}): the deprecated bdf2 integrator is numeric "
            "throughout and never projects a dependent state, so an impulsive "
            "re-initialisation is neither recorded nor refused. Drop "
            "integrator='bdf2' (the exact integrators record it), or "
            "on_impulse.")


def _compose(builder, closed_loops, step_observer, controller_period,
             switch_fn, b_extra_fn, resume_from, control_tick):
    """ONE composition of what drives the circuit, for every engine (Stage
    A, task 5; fix-control-tick-semantics): closed loops, observers with a
    period, C blocks and control graphs from the circuit, the user's
    switch_fn, and the graphs' driven sources summed into b_extra_fn.
    Returns ``(control_plan, b_extra_fn)``; `_compose_for` specialises the
    plan for the engine the run lands on."""
    if control_tick != "state":   # one test on the common path (overhead ratchet)
        if control_tick != "label":
            raise _options_error("control_tick",
                f"simulate(control_tick={control_tick!r}): use 'state' (the "
                "default) or 'label'")
        _planning.emit("deprecated_option",
            "simulate(control_tick='label') is deprecated and removed in "
            "4.0: 2.x's label time; use control_tick='state' (the default) "
            "or leave it unset.", DeprecationWarning, stacklevel=4)
    _plan = _compose_control(builder, closed_loops, step_observer,
                             controller_period, switch_fn,
                             resume=resume_from is not None,
                             snapshot=resume_from,
                             control_tick=control_tick)
    # A control graph's driven sources reach every engine (above the
    # dispatch: add-compiled-control-graph).
    b_extra_fn = _plan.merge_b_extra(b_extra_fn)
    return _plan, b_extra_fn


def _compose_for(engine, _plan, *, t_start, t_end, dt, sensitivities,
                 switch_fn, step_observer, b_extra_fn, closed_loops,
                 resume_from=None):
    """The control plan for the engine the run landed on (Stage A, task
    5): its tick sources on the variable-step event queue (trbdf2, dsed)
    or the fixed grid (pwl), the gates merged into one switch_fn. Returns
    ``(control, switch_fn, step_observer, user_step_observer,
    user_b_extra_fn, user_closed_loops)``; the user_* are the callables as
    passed (pwl only: the motor-trace attachment walks them)."""
    _step_observer_user = _b_extra_fn_user = _closed_loops_user = None
    if engine == "dsed":
        # Controllers tick on the integrator's event queue
        # (add-unified-event-queue group 3), as on trbdf2.
        _plan = _plan.for_variable_step("dsed")
        if _plan.every_step:
            raise _unsupported(
                "dsed", "step_observer",
                "simulate(engine='dsed'): a step_observer needs a cadence: "
                "this engine has no fixed grid to ride, so pass "
                "controller_period=<T_ctrl seconds> and the ticks are "
                "scheduled exactly. A ClosedLoop from bind_pi_to_switch "
                "carries its own period.")
        if sensitivities is not None and resume_from is not None:
            raise _unsupported(
                "dsed", "resume_from",
                "simulate(engine='dsed', sensitivities=..., resume_from=...): the "
                "sensitivity run starts from t = 0 and carries no snapshot. Drop "
                "one of them.")
        if (resume_from is not None and _plan.ticks
                and len(_resume_tick_origins(resume_from, len(_plan.ticks)))
                != len(_plan.ticks)):
            # without the first run's grid the ticks would restart at the
            # snapshot's t: the controllers would leave their grid silently
            raise _unsupported(
                "dsed", "resume_from",
                f"simulate(engine='dsed', resume_from=...): this run has "
                f"{len(_plan.ticks)} control tick source(s) and the snapshot "
                f"carries the grid of {len(list(resume_from.tick_origin))}: the "
                "ticks cannot continue the first run's grid. Resume with the "
                "controllers of the run that wrote the snapshot.")
        if _plan.ticks and float(t_start) != 0.0 and resume_from is None:
            raise _unsupported(
                "dsed", "step_observer",
                "simulate(engine='dsed', t_start != 0) with controllers: the "
                "engine runs the gate in its own time from 0, the controller "
                "in simulate()'s time. Start at t_start=0, or use "
                "engine='trbdf2'.")
        switch_fn = _plan.switch_fn
    elif engine == "trbdf2":
        # ---- controllers on an EXACT cadence ----
        # Each tick source of the plan is scheduled at its own
        # t_start + k*T_j, landed like a gate edge; `.tick` (the
        # loop's unthrottled update) is what the plan holds. An
        # every-step observer has no grid to ride here.
        # A control graph with rates runs on its group ticks here.
        _plan = _plan.for_variable_step()
        if _plan.every_step:
            raise _unsupported(
                "trbdf2", "step_observer",
                "simulate(engine='auto'): a step_observer needs a "
                "cadence. This engine has no fixed grid to ride, "
                "so pass controller_period=<T_ctrl seconds> (the "
                "rate your controller samples at) and the tick "
                "instants are scheduled exactly. A ClosedLoop from "
                "bind_pi_to_switch carries its own period.")
        switch_fn = _plan.switch_fn
    else:
        # T2.2: snapshot the user's original observer/closed_loops args
        # so the post-run motor-trace auto-attach can walk them. The
        # local names get rebound below by the progress / closed_loops
        # / compose-observer wrappers.
        if (_plan.continuous_chain is not None
                and _plan.continuous_chain.continuous_has_comparators):
            raise _unsupported(
                "pwl", "continuous_comparator",
                f"simulate(engine='pwl'): continuous Comparator "
                f"'{_plan.continuous_chain.continuous_first_comparator_name}' "
                "requires state-event location; use engine='auto', 'trbdf2', "
                "or 'dsed'.")
        _step_observer_user = step_observer
        _b_extra_fn_user = b_extra_fn
        _closed_loops_user = closed_loops
        _switch_fn_user = switch_fn


        # Controllers, closed-loop graphs and C blocks from the plan composed
        # above the dispatch (_control_plan.compose_control; its b_extra was
        # merged there too): the gates merged into one switch_fn, the graphs
        # ticking themselves, Python tick sources through the integer-k
        # scheduler, then the every-step observers.
        switch_fn = _plan.switch_fn
        step_observer = _plan.for_fixed_step(float(t_start), float(t_end),
                                             float(dt))
    return (_plan, switch_fn, step_observer, _step_observer_user,
            _b_extra_fn_user, _closed_loops_user)


def _dsed_refused(builder, _opt_values, device_path, enable_nonlinear_refresh,
                  max_newton_iterations, max_event_iterations, tol_newton_dx,
                  tol_newton_res, enable_newton_line_search, enable_newton_lm,
                  newton_roundoff_budget, should_continue, store_every,
                  record_currents, live_stream):
    """The keywords (and C blocks) the exact engine cannot honour, by the
    option x engine table: `_route` asks it for engine 'dsed' and for the
    'auto' rule without dt (a function, not a closure in `_route`: the
    closure's cells cost every route, the exact one or not)."""
    return _ro.refused("dsed", {
        **_opt_values, "c_blocks": bool(_c_blocks_of(builder)),
        "device_path": device_path,
        "enable_nonlinear_refresh": enable_nonlinear_refresh,
        "max_newton_iterations": max_newton_iterations,
        "max_event_iterations": max_event_iterations,
        "tol_newton_dx": tol_newton_dx,
        "tol_newton_res": tol_newton_res,
        "enable_newton_line_search": enable_newton_line_search,
        "enable_newton_lm": enable_newton_lm,
        "newton_roundoff_budget": newton_roundoff_budget,
        "should_continue": should_continue, "store_every": store_every,
        "record_currents": record_currents, "live_stream": live_stream})


_EXACT_SNAPSHOT_WHY = (
    "the snapshot was written by the exact engine, whose state has no companion "
    "history (the trapezoidal i_C / v_L this engine's step needs), so it does "
    "not map one to one onto this engine's state. Resume with engine='dsed'.")


def _exact_snapshot(resume_from):
    """True for a snapshot the exact engine wrote (controller-state kind 3)."""
    cs = getattr(resume_from, "controller_state", None)
    return cs is not None and cs[0] == 3


def _route(
    engine, builder, _dsed, _plan, _opt_values, dt, t_start, resume_from,
    step_observer, closed_loops, controller_period, live_stream, progress,
    start_from_dc_op, strict_event_iterations, max_dt_halvings, store_every,
    mmc_arms, on_cache, enable_substep_state_correction, discontinuity_restart,
    resolution_diagnostics, inductor_freeze_di_max, inductor_abs_clamp,
    switch_fn, rtol, atol, dt_init, integrator, stiffness_threshold, h_bdf2,
    allow_implicit_segments, mode_selection, _mode_auto, max_event_iterations,
    _engine_asked, device_path, enable_nonlinear_refresh,
    max_newton_iterations, tol_newton_dx, tol_newton_res,
    enable_newton_line_search, enable_newton_lm, newton_roundoff_budget,
    should_continue, _undriven_plan, record_currents,
):
    """The route (add-kernel-simulation-object Stage A, task 4): the engine
    the run lands on and why, from the option x engine table
    (sim::kRunOptionTable via _run_options) and the engines' capability
    tables. engine 'dsed': every keyword the exact engine cannot honour
    is refused by name (it never routes). 'auto' / 'trbdf2': the
    variable-step blockers, the 'auto' rule (an explicit dt requests the
    fixed step), the mode-selection 'auto' rule, and the refusals of the
    engine landed on. Returns ``(engine, route_reasons, mode_selection,
    mode_auto)``."""
    if start_from_dc_op and _plan.c_graph is not None:
        from .c_block import warn_dc_op_with_c_blocks
        warn_dc_op_with_c_blocks(builder)
    _auto_exact = []
    if engine == "auto" and _planning.AUTO_EXACT_ROUTE and (dt is None or dt <= 0) \
            and not _AUTO_EXACT_OFF.get():
        # opt-in (_plan.AUTO_EXACT_ROUTE; add-exact-propagator-strategy D11,
        # the rule of benchmarks/tools/next_defaults.py ROUTE): without dt,
        # 'auto' takes the exact engine when every device has an exact
        # segment (the kernel's exact capability table: no Newton device), no
        # user source function and no keyword the exact engine refuses; else
        # the variable step as before. A refusal by name during the exact run
        # falls back to trbdf2 (simulate()).
        try:
            _pulsim_module._require_supported(builder.graph, builder.pool, "exact")
            # a user b_extra_fn: the exact engine refuses it by name at the
            # run, and simulate() falls back to trbdf2
            _exact_ok = not _dsed_refused(
                builder, _opt_values, device_path, enable_nonlinear_refresh,
                max_newton_iterations, max_event_iterations, tol_newton_dx,
                tol_newton_res, enable_newton_line_search, enable_newton_lm,
                newton_roundoff_budget, should_continue, store_every,
                record_currents, live_stream)
            if _exact_ok and getattr(builder, "probes", None) and builder.probes():
                # a declared i(C) is record_currents=["C"] (probes 7.4), which
                # the exact engine does not record: not taken by 'auto'
                from ._probes import declared_capacitors
                _exact_ok = not declared_capacitors(builder, builder.probes())
            if _exact_ok and _plan.continuous_chain is not None \
                    and not _plan.continuous_chain.continuous_all_pwa:
                _exact_ok = False
        except UnsupportedError:
            _exact_ok = False
        if _exact_ok:
            engine = "dsed"
            _auto_exact = ["engine='auto' without dt: every device has an exact "
                           "segment, so the exact engine runs it"]
    if engine == "auto" and _exact_snapshot(resume_from):
        raise _unsupported(
            "auto", "resume_from",
            "simulate(engine='auto', resume_from=...): " + _EXACT_SNAPSHOT_WHY
            + (" (This call does not take the exact route: it passes dt or a "
               "keyword the exact engine refuses. Resume with the options of the "
               "run that wrote the snapshot.)" if _planning.AUTO_EXACT_ROUTE else ""))
    if engine == "dsed":
        # Hard-fail on kwargs the DSED path cannot honor. Silently
        # dropping these is the worst failure mode a simulator can
        # have: a closed-loop circuit would run OPEN-loop and return
        # plausible-looking (wrong) waveforms. C blocks were a warning
        # followed by an open-loop run until add-engine-conformance-
        # matrix; they change the physics, so they refuse too.
        # The option x engine table (sim::kRunOptionTable): every keyword
        # the exact engine cannot honour, plus C blocks (they drive the
        # circuit through b_extra, which this engine does not consume).
        # Controllers (closed_loops, controller_period, a periodic
        # step_observer, control_tick) tick on its event queue: rows.
        # ('auto' landed here only with none: not asked twice)
        _offending = [] if _auto_exact else _dsed_refused(
            builder, _opt_values, device_path, enable_nonlinear_refresh,
            max_newton_iterations, max_event_iterations, tol_newton_dx,
            tol_newton_res, enable_newton_line_search, enable_newton_lm,
            newton_roundoff_budget, should_continue, store_every,
            record_currents, live_stream)
        if _offending:
            raise _unsupported(
                "dsed", _offending[0],
                f"simulate(engine='dsed'): {', '.join(_offending)} "
                "is/are not supported by the DSED engine yet — the "
                "run would silently ignore them (e.g. a closed-loop "
                "converter would simulate OPEN-loop). Use "
                "engine='pwl' for these features, or drop the "
                "kwarg(s) if the open-loop behaviour is intended. "
            )
        if (_plan.continuous_chain is not None
                and not _plan.continuous_chain.continuous_all_pwa):
            _blk_name, _blk_kind = _plan.continuous_chain.continuous_non_pwa_info
            raise _unsupported(
                "dsed", "continuous_control",
                f"simulate(engine='dsed'): continuous block '{_blk_name}' "
                f"({_blk_kind}) is not piecewise-affine; use engine='auto' or "
                "engine='trbdf2'.")
        if mode_selection == "auto":   # the one place, as below
            mode_selection, _mode_auto = _resolve_mode_auto(
                builder, engine, None, _opt_values["sensitivities"])
        return engine, _auto_exact, mode_selection, _mode_auto
    _route_reasons: "list[str]" = []
    if engine in ("auto", "trbdf2"):
        _route_reasons = _trbdf2_blockers(
            builder, dt=dt, step_observer=step_observer,
            closed_loops=closed_loops,
            controller_period=controller_period,
            live_stream=live_stream, progress=progress,
            start_from_dc_op=start_from_dc_op,
            strict_event_iterations=strict_event_iterations,
            max_dt_halvings=max_dt_halvings,
            store_every=store_every, mmc_arms=mmc_arms,
            on_cache=on_cache,
            enable_substep_state_correction=(
                enable_substep_state_correction),
            discontinuity_restart=discontinuity_restart,
            resolution_diagnostics=resolution_diagnostics,
            inductor_freeze_di_max=inductor_freeze_di_max,
            inductor_abs_clamp=inductor_abs_clamp,
            switch_fn=switch_fn, opt_values=_opt_values,
            undriven=_undriven_plan)
        # the tick sources trbdf2 registers (for_variable_step's count)
        _tick_origins = [] if resume_from is None else _plan.resume_tick_origins(
            resume_from, len(_plan.ticks) + len(_plan.rate_ticks)
            + len(getattr(_plan.c_graph, "_rate_ticks", None) or []))
        if resume_from is not None and any(
                _off_tick_grid(_g._cxx_chain, t_start, _tick_origins)
                for _g in _plan.graphs):
            # without the snapshot's tick origins trbdf2 ticks at t_start +
            # k*T: a graph resumed between two of its ticks would tick off
            # its own grid (G26)
            _rb = _Blocker(
                "resume_from: a control graph resumes between two of its "
                "ticks and the snapshot carries no tick grid for this run's "
                "controllers (pickled before version 4, built by hand, or "
                "from a run with other controllers), so the variable-step "
                "engine would schedule ticks at t_start + k*T, off the "
                "graph's grid; resume on a tick instant, or use engine='pwl'")
            _rb.feature = "resume_from"
            _route_reasons = [*_route_reasons, _rb]
        if engine == "trbdf2":
            # Task 9.3: trbdf2 lands its steps on a C block's ticks
            # (state-time law); only 'auto' keeps routing them to pwl,
            # so no existing auto run changes engine.
            _route_reasons = [r for r in _route_reasons
                              if getattr(r, "feature", "") != "c_blocks"]
        if engine == "auto":
            # ROUTE, don't refuse: 'auto' means "pick the engine",
            # and a script written against the fixed-step API must
            # keep working when it becomes the default.
            #
            # AN EXPLICIT dt IS A REQUEST FOR A FIXED STEP. Reading
            # it as the variable engine's step CEILING instead
            # would silently change the answer of every script that
            # already passes one (measured: a closed-loop buck
            # moved 4.985 -> 4.968 V). So the rule is simply:
            #   dt given      -> fixed step, as before
            #   no dt         -> the engine picks, and uses the
            #                    variable-step path when it can
            # which makes the new engine opt-in by OMISSION.
            # A branch-form circuit trbdf2 refuses routes, not raises (review H4).
            _k = _pulsim_module
            try:
                _k._require_supported(builder.graph, builder.pool, "trbdf2")
            except UnsupportedError as e:
                if e.feature in ("branch_form", "dependent_states", "electrical_feedback"):
                    _why = _Blocker(str(e))   # the refusal names the feature
                    _why.feature = e.feature
                    _route_reasons = [*_route_reasons, _why]
            if dt is not None and dt > 0:
                _route_reasons = _route_reasons or [
                    "an explicit dt was given, which requests a "
                    "fixed step"]
            if _route_reasons:
                if dt is None or dt <= 0:
                    raise _unsupported(
                        "trbdf2", getattr(_route_reasons[0], "feature", ""),
                        "simulate(): this circuit cannot use the "
                        "variable-step engine — "
                        + "; ".join(_route_reasons)
                        + ". The fixed-step engine can run it, but "
                        "needs a step: pass dt=<seconds> (or "
                        "engine='dsed' for the event-driven "
                        "path).")
                engine = "pwl"
                # Validation ran against the engine the caller
                # ASKED for, so kwargs the fixed engine ignores
                # (rtol/atol/dt_init/integrator) passed silently.
                # Re-check now that we know where the run lands —
                # a dropped kwarg the user believed in is exactly
                # the failure mode the leak warning exists for.
                _dsed._validate_engine_kwargs(
                    engine="pwl", dt=dt, rtol=rtol, atol=atol,
                    dt_init=dt_init, integrator=integrator,
                    stiffness_threshold=stiffness_threshold,
                    h_bdf2=h_bdf2)
            else:
                engine = "trbdf2"
        elif _route_reasons:
            raise _unsupported(
                "trbdf2", getattr(_route_reasons[0], "feature", ""),
                "simulate(engine='trbdf2'): "
                + "; ".join(_route_reasons)
                + ". Use engine='auto' to route to the fixed-step "
                "engine automatically, or engine='pwl' explicitly.")

    # engine is now 'trbdf2' or 'pwl' ('auto' never routes to dsed)
    if allow_implicit_segments is not None:
        raise _unsupported(
            engine, "allow_implicit_segments",
            f"simulate(engine={_engine_asked!r}, allow_implicit_segments="
            f"{allow_implicit_segments!r}): the keyword governs the exact "
            f"engine's numeric segments; this run lands on engine={engine!r}, "
            "which has no exact segments. Use engine='exact', or drop it.")
    if mode_selection == "auto":
        mode_selection, _mode_auto = _resolve_mode_auto(
            builder, engine, max_event_iterations)

    # Phase 2.4 — adaptive RK selector (schema v1.5, wiring v1.6).
    # Today only the kernel trap path is wired into run_transient.
    # Reject other choices with a clear pointer at the deferred
    # cache refactor so users get actionable feedback instead of a
    # silent default-back to "kernel".
    if integrator not in ("kernel", "default", None) and engine == "pwl":
        if integrator not in ("dopri5", "radau"):
            raise _unsupported("pwl", "integrator",
                f"simulate(integrator={integrator!r}): unknown "
                "integrator for engine='pwl'. Supported names: "
                "'kernel' (default), 'dopri5', 'radau'. For DSED's "
                "RK45/BDF2/auto integrators, use engine='dsed'."
            )
        raise _unsupported(
            "pwl", "integrator", cls=_UnsupportedNotImplemented, message=
            f"simulate(integrator={integrator!r}) is reserved for "
            "the v1.6 cache refactor — `PwlStateSpaceCache` would "
            "need to expose continuous-time (G, M, b) and the "
            "Python adaptive RK integrators would need DAE Index-1 "
            "support (M·dx/dt = g, with M structurally singular "
            "for augmented MNA). Track this under the "
            "'add-adaptive-runge-kutta-solvers' OpenSpec proposal. "
            "For Phase 2.4, the integrator name and its tolerances "
            "round-trip through `SimulationOptions` and YAML so "
            "your config stays forward-compatible — drop "
            "`integrator='kernel'` (or omit) to run today. "
            "Note: engine='dsed' offers RK45/BDF2/auto today via the "
            "Path-Based Event-Driven scheduler."
        )
    # The option x engine table: every keyword the landing engine cannot
    # honour is refused by name (they used to be warned about and ignored:
    # rtol / atol / dt_init on the fixed step, the exact engine's
    # integrator / stiffness_threshold / h_bdf2 on both MNA engines).
    if engine == "trbdf2" and integrator not in (None, "esdirk43"):
        raise _unsupported(
            "trbdf2", "integrator",
            f"simulate(engine={_engine_asked!r}, integrator={integrator!r}): "
            "this run lands on engine='trbdf2', whose integrators are TR-BDF2 "
            "(the default: omit integrator) and 'esdirk43'. The exact "
            "engine's integrators run on engine='exact'.")
    _refused = _ro.refused(engine, _opt_values)
    if _refused:
        _routed = ("" if engine == _engine_asked else
                   f" (engine={_engine_asked!r} routed it there: "
                   + "; ".join(_route_reasons) + ")")
        raise _unsupported(
            engine, _refused[0],
            f"simulate(engine={_engine_asked!r}): this run lands on "
            f"engine={engine!r}{_routed}, which cannot honour "
            f"{', '.join(_refused)}: "
            + "; ".join(_ro.why(n) for n in _refused)
            + ". Drop the keyword(s), or pick the engine that honours them "
            "(pulsim.option_capabilities()).")
    if engine == "trbdf2":
        # The capability table by name (the branch form runs here).
        _k = _pulsim_module
        _k._require_supported(builder.graph, builder.pool, "trbdf2")
    return engine, _route_reasons, mode_selection, _mode_auto


def _plan_run(
    builder, t_end, dt, engine, rtol, atol, dt_init, integrator,
    stiffness_threshold, h_bdf2, t_start, switch_fn, b_extra_fn, step_observer,
    start_from_dc_op, enable_nonlinear_refresh, max_newton_iterations,
    max_event_iterations, strict_event_iterations, max_dt_halvings,
    voltage_sanity_factor, store_every, auto_regularize, tol_newton_dx,
    tol_newton_res, enable_newton_line_search, enable_newton_lm,
    newton_roundoff_budget, enable_substep_state_correction,
    discontinuity_restart, split_snap, resolution_diagnostics, on_impulse,
    device_path, inductor_freeze_di_max, inductor_abs_clamp, progress, initial_state,
    should_continue, closed_loops, live_stream, mmc_arms, on_cache,
    controller_period, resume_from, control_tick, solver, sensitivities,
    mode_selection, allow_implicit_segments, undriven, recorders, output_rtol,
    record_currents, dt_out, interp_tol, edge_limits,
):
    """simulate()'s keywords resolved, above the engine dispatch
    (add-kernel-simulation-object Stage A): every statement here applies
    to every engine. Takes exactly simulate()'s parameters."""
    # The values as passed, captured now (tuples, not locals(): ~1 us).
    _resolved = _resolved_from((
        t_end, dt, engine, rtol, atol, dt_init, integrator,
        stiffness_threshold, h_bdf2, t_start, switch_fn, b_extra_fn,
        step_observer, start_from_dc_op, enable_nonlinear_refresh,
        max_newton_iterations, max_event_iterations, strict_event_iterations,
        max_dt_halvings, voltage_sanity_factor, store_every, auto_regularize,
        tol_newton_dx, tol_newton_res, enable_newton_line_search,
        enable_newton_lm, newton_roundoff_budget) + (
        enable_substep_state_correction, discontinuity_restart, split_snap,
        resolution_diagnostics, on_impulse, device_path,
        inductor_freeze_di_max, inductor_abs_clamp, progress, initial_state,
        should_continue, closed_loops, live_stream, mmc_arms, on_cache,
        controller_period, resume_from, control_tick, solver, sensitivities,
        mode_selection, allow_implicit_segments, undriven, recorders, output_rtol,
        record_currents, dt_out, interp_tol, edge_limits))
    # ---- LoadedCircuit (YAML) + the run window. ----
    # Above everything else, so every engine sees the same t_end / dt.
    # A YAML whose run settings did not load (no top-level
    # `simulation:` block) used to reach the engines as t_end = dt = 0
    # and died on an engine-specific message about the step ceiling;
    # refuse it here and name the file.
    _yaml_run = None
    if isinstance(builder, LoadedCircuit):
        _yaml_run = _loaded_run_options(builder)
        _yaml_src = builder.source
        _was = (t_end, dt, t_start, store_every)
        builder, t_end, dt, t_start, store_every = _resolve_loaded_circuit(
            builder, t_end, dt, t_start, store_every)
        _mark_resolved(_resolved, "yaml", ("t_end", "dt", "t_start", "store_every"),
                       _was, (t_end, dt, t_start, store_every))
    # add-immutable-circuit-ir (BREAKING since 2.x): the run works on its
    # OWN circuit. A builder is snapshotted here — before any kwarg can
    # fail — and never mutated; a Circuit is immutable. The engines take
    # a mutable CircuitBuilder, so the run gets a private clone of the
    # run's circuit below, after the preflight.
    _run_circuit = None
    _caller_builder = builder  # identity checks (MMC arms) name the caller's
    if isinstance(builder, Circuit):
        if mmc_arms:
            raise _options_error("mmc_arms",
                "simulate(circuit, mmc_arms=...): MMC arms are registered "
                "on a CircuitBuilder; pass that builder, not a "
                "pulsim.Circuit")
        _run_circuit = builder
    elif isinstance(builder, CircuitBuilder):
        # C blocks and graph-driven sources ride in the circuit
        # (ControlDecls); the run reads them from its own builder.
        _run_circuit = builder._snapshot()
    if t_end is None:
        raise TypeError(
            "simulate(): missing required argument 't_end' (end time, s). "
            "Only a LoadedCircuit with a simulation: block supplies it.")
    if not (t_end > t_start):
        raise _options_error("t_end",
            f"simulate(): t_end ({t_end!r}) must be greater than t_start "
            f"({t_start!r}). If these came from a YAML's "
            "loaded.options, the file had no top-level simulation: block "
            "(loaded.has_simulation is False); pass the LoadedCircuit "
            "itself, simulate(loaded), to have the file named, or pass "
            "t_end=.")

    # ---- Merge `solver` bundle (v1.5 Round 2 ergonomics). ----
    # For every advanced kernel knob, the flat kwarg wins when the
    # user explicitly passed something non-default; otherwise we pull
    # from `solver` if supplied. Purely additive — every existing
    # call site that uses the flat kwargs continues to behave
    # identically. This runs BEFORE the engine dispatch so the merged
    # rtol/atol/dt_init/integrator values also flow into the DSED
    # path when the user authors via `solver=`.
    # add-kernel-simulation-object: 0 was "not set" for this one keyword
    # (every other uses None): deprecated for one release, then refused.
    # Before the merge, so an explicit 0 still defers to the bundle.
    if max_newton_iterations is not None:
        max_newton_iterations = _zero_newton_iterations_is_none(
            max_newton_iterations)
    if solver is not None:
        _was = (enable_nonlinear_refresh, max_newton_iterations,
                max_event_iterations, store_every, auto_regularize,
                tol_newton_dx, tol_newton_res, enable_newton_line_search,
                enable_newton_lm, enable_substep_state_correction,
                discontinuity_restart, split_snap, resolution_diagnostics,
                inductor_freeze_di_max, inductor_abs_clamp, integrator, rtol,
                atol, dt_init)
        if enable_nonlinear_refresh is None:
            enable_nonlinear_refresh = solver.enable_nonlinear_refresh
        if max_newton_iterations is None:
            max_newton_iterations = solver.max_newton_iterations
        if max_event_iterations is None:
            max_event_iterations = solver.max_event_iterations
        # `1` is a MEANINGFUL value here ("record every step"), not a
        # "not passed" sentinel like the 0s above — so the flat kwarg
        # only defers to the bundle when it was genuinely omitted.
        # Using 1 as the sentinel silently discarded an explicit
        # store_every=1 in favour of a bundle's decimation.
        if store_every is None:
            store_every = solver.store_every
        if auto_regularize is None:
            auto_regularize = solver.auto_regularize
        if tol_newton_dx is None:
            tol_newton_dx = solver.tol_newton_dx
        if tol_newton_res is None:
            tol_newton_res = solver.tol_newton_res
        if enable_newton_line_search is None:
            enable_newton_line_search = solver.enable_newton_line_search
        if enable_newton_lm is None:
            enable_newton_lm = solver.enable_newton_lm
        if enable_substep_state_correction is None:
            enable_substep_state_correction = (
                solver.enable_substep_state_correction)
        if discontinuity_restart is None:
            discontinuity_restart = solver.discontinuity_restart
        if split_snap is None:
            split_snap = solver.split_snap
        if resolution_diagnostics is None:
            resolution_diagnostics = solver.resolution_diagnostics
        if inductor_freeze_di_max is None:
            inductor_freeze_di_max = solver.inductor_freeze_di_max
        if inductor_abs_clamp is None:
            inductor_abs_clamp = solver.inductor_abs_clamp
        if integrator is None:
            integrator = solver.integrator
        if rtol is None:
            rtol = solver.rtol
        if atol is None:
            atol = solver.atol
        if dt_init is None:
            dt_init = solver.dt_init
        _mark_resolved(_resolved, "solver", _SOLVER_KW, _was, (
            enable_nonlinear_refresh, max_newton_iterations,
            max_event_iterations, store_every, auto_regularize,
            tol_newton_dx, tol_newton_res, enable_newton_line_search,
            enable_newton_lm, enable_substep_state_correction,
            discontinuity_restart, split_snap, resolution_diagnostics,
            inductor_freeze_di_max, inductor_abs_clamp, integrator, rtol,
            atol, dt_init))

    # The YAML's own run keys fill what neither a keyword nor solver= set.
    if _yaml_run:
        _ykw = {"enable_newton_line_search": enable_newton_line_search,
                "enable_newton_lm": enable_newton_lm,
                "enable_substep_state_correction":
                    enable_substep_state_correction,
                "max_event_iterations": max_event_iterations,
                "max_newton_iterations": max_newton_iterations,
                "tol_newton_dx": tol_newton_dx, "tol_newton_res": tol_newton_res,
                "integrator": integrator, "rtol": rtol, "atol": atol,
                "dt_init": dt_init}
        _now = {k: (_yaml_run[k] if v is None and k in _yaml_run else v)
                for k, v in _ykw.items()}
        _drop = _yaml_keys_not_honoured(
            {k: _now[k] for k in _YAML_RUN_KW
             if _ykw[k] is None and k in _yaml_run},
            engine, dt, _yaml_src)
        for k in _drop:
            _now[k] = None
        _mark_resolved(_resolved, "yaml", _YAML_RUN_KW,
                       tuple(_ykw[k] for k in _YAML_RUN_KW),
                       tuple(_now[k] for k in _YAML_RUN_KW))
        enable_newton_line_search = _now["enable_newton_line_search"]
        enable_newton_lm = _now["enable_newton_lm"]
        enable_substep_state_correction = _now[
            "enable_substep_state_correction"]
        max_event_iterations = _now["max_event_iterations"]
        max_newton_iterations = _now["max_newton_iterations"]
        tol_newton_dx, tol_newton_res = (_now["tol_newton_dx"],
                                         _now["tol_newton_res"])
        integrator, rtol, atol, dt_init = (_now["integrator"], _now["rtol"],
                                           _now["atol"], _now["dt_init"])

    if enable_nonlinear_refresh is not None:
        _planning.emit("deprecated_option",
            "simulate(enable_nonlinear_refresh=...) is deprecated and "
            "removed in 4.0: the kernel stamps every Newton device itself "
            "(add-unified-device-interface); omit the keyword. True is the "
            "default behaviour; False is refused on a circuit with Newton "
            "devices.",
            DeprecationWarning, stacklevel=3)  # (one frame below simulate)
    # The bundle's 0 (SolverOptions(max_newton_iterations=0)), too.
    if max_newton_iterations is not None:
        max_newton_iterations = _zero_newton_iterations_is_none(
            max_newton_iterations)
    # The option x engine table (sim::kRunOptionTable) judges every keyword
    # against the engine the run lands on: honoured, or refused by name.
    # The table's rows the MNA engines can refuse, as passed; a literal, not
    # locals(): simulate() has ~150 locals and pays on every call. The rows
    # only the exact engine refuses are read in its branch, below.
    # test_simulation_object keeps both literals equal to the table.
    _opt_values = {
        "rtol": rtol, "atol": atol, "dt_init": dt_init,
        "integrator": integrator, "stiffness_threshold": stiffness_threshold,
        "h_bdf2": h_bdf2, "start_from_dc_op": start_from_dc_op,
        "strict_event_iterations": strict_event_iterations,
        "max_dt_halvings": max_dt_halvings,
        "enable_substep_state_correction": enable_substep_state_correction,
        "discontinuity_restart": discontinuity_restart,
        "split_snap": split_snap,
        "resolution_diagnostics": resolution_diagnostics,
        "inductor_freeze_di_max": inductor_freeze_di_max,
        "inductor_abs_clamp": inductor_abs_clamp, "progress": progress,
        "mmc_arms": mmc_arms,
        "on_cache": on_cache, "sensitivities": sensitivities,
        "mode_selection": mode_selection,
        "allow_implicit_segments": allow_implicit_segments,
        "output_rtol": output_rtol, "dt_out": dt_out, "interp_tol": interp_tol,
        "edge_limits": edge_limits,
    }

    # ---- Validate first — fail fast on user mistakes (DSED side). ----
    # `_validate_engine_kwargs` validates engine + DSED-specific kwargs
    # (rtol/atol/dt_init/integrator/stiffness_threshold/h_bdf2). For
    # engine='pwl' it just warns on DSED-only kwarg leakage.
    # add-exact-propagator-strategy D11: 'exact' is the canonical name of the
    # event-driven exact engine and 'dsed' its alias. One run: the result's
    # engine_used and every refusal keep naming 'dsed' (the capability-table
    # column) until the default flip (DECISIONS #3).
    if engine == "exact":
        engine = "dsed"
    # Every engine: pwl (branch form) and the exact engine (dependent
    # states) record; trbdf2 refuses dependent modes and never records.
    if on_impulse not in ("record", "warn", "error"):
        raise _options_error("on_impulse", f"simulate(on_impulse={on_impulse!r}): expected "
                         "'record', 'warn' or 'error'")
    if undriven is not None and undriven not in ("refuse", "open", "closed"):
        raise _options_error("undriven", (
            f"simulate(undriven={undriven!r}): expected None (each engine's "
            "own behaviour), 'refuse', 'open' or 'closed'"))
    # add-unified-device-interface (dual path): which code stamps the
    # Newton kinds; 'interface' refuses an unported kind by name.
    # None: _plan.DEFAULT_DEVICE_PATH on the engine the run lands on (the
    # exact engine stamps its own: resolved after the route).
    if device_path is not None:   # one test on the common path (overhead ratchet)
        if device_path not in ("legacy", "interface"):
            raise _options_error("device_path",
                                 f"simulate(device_path={device_path!r}): "
                                 "expected 'legacy' or 'interface'")
        if device_path == "legacy":
            _planning.emit("deprecated_option",
                "simulate(device_path='legacy') is deprecated and removed in "
                "4.0 with the hand stamps it selects; use "
                "device_path='interface' (the default on pwl and trbdf2) or "
                "leave it unset.", DeprecationWarning, stacklevel=3)
    # add-high-order-stiff-integrator: ESDIRK4(3) takes the variable-step
    # engine's steps; the fixed clock and the exact engine refuse it by name.
    if integrator == "esdirk43" and engine in ("pwl", "dsed"):
        raise _unsupported(
            engine, "integrator",
            f"simulate(engine={engine!r}, integrator='esdirk43'): the "
            "fourth-order ESDIRK takes the steps of the variable-step engine; "
            + ("the fixed-step engine has one step size and its own "
               "integrator" if engine == "pwl" else
               "the exact engine propagates its segments with its own "
               "integrators ('auto', 'rk45', 'bdf2')")
            + ". Use engine='trbdf2'.")
    _dsed = _dsed_dispatch_module
    _dsed._validate_engine_kwargs(
        engine=engine,
        dt=dt,
        rtol=rtol,
        atol=atol,
        dt_init=dt_init,
        integrator=integrator,
        stiffness_threshold=stiffness_threshold,
        h_bdf2=h_bdf2,
    )
    if mode_selection not in (None, "legacy", "shadow", "lcp", "auto"):
        raise _options_error("mode_selection",
            f"simulate(): mode_selection={mode_selection!r}; expected "
            "None, 'legacy', 'shadow', 'lcp' or 'auto'.")
    _mode_auto = None   # mode_selection='auto' is resolved in _route
    if newton_roundoff_budget is not None and (
            isinstance(newton_roundoff_budget, bool)
            or int(newton_roundoff_budget) != newton_roundoff_budget
            or int(newton_roundoff_budget) < 1):
        raise _options_error("newton_roundoff_budget",
            f"simulate(newton_roundoff_budget={newton_roundoff_budget}): "
            "must be an integer >= 1 (consecutive Newton solves accepted at roundoff "
            "before NewtonRoundoffBudgetExceeded; default 130).")

    # ---- Topology preflight (v2.0 Phase 2) --------------------------
    #
    # Placed BEFORE the engine dispatch so every engine runs the
    # regularised circuit. The ties go on the RUN's circuit
    # (add-immutable-circuit-ir): the caller's builder is never
    # changed, `result.plan.ties` lists them and `result.circuit` is
    # the circuit that ran.
    #
    # `None` means "not set"; resolve it here rather than relying on
    # an `is not False` identity test, which would silently treat
    # numpy.False_ or 0 as opt-IN.
    if auto_regularize is None:
        auto_regularize = True
    _preflight_report = None
    _ties = []
    _kernel_run = _KERNEL_RUN.get()  # sweep(circuit, ...): already ran
    if auto_regularize:
        _run_circuit, _preflight_report, _ties = _apply_ties(
            builder, _run_circuit, _kernel_run, _ties)
        if not _preflight_report.empty():
            _planning.emit("preflight_ties",
                "simulate(): " + _preflight_report.summary() +
                "\n  These ties give the MNA a voltage reference "
                "without loading the circuit (1 GΩ draws nanoamps). "
                "They were added to this run's own copy of the circuit "
                "(result.plan.ties, result.circuit); your builder is "
                "unchanged, so auto_regularize=False on it raises the "
                "original singular-matrix error.",
                stacklevel=3)  # (one frame below simulate)
    _run_plan = None
    if _run_circuit is not None:
        builder = (_kernel_run.builder if _kernel_run is not None
                   else _run_circuit.to_builder())
        _run_plan = RunPlan(circuit=_run_circuit, ties=tuple(
            Tie(*t) for t in _ties), preflight=_preflight_report)

    # add-python-builder-ergonomics: if the caller didn't pass an
    # explicit initial_state, ask the builder for its recorded ICs.
    # The C++ `initial_state()` synthesises from `c0=` / `i0=` /
    # `set_initial` calls. Returns an all-zero vector when no ICs
    # were set; we only override the simulate path when there's at
    # least one non-zero entry to avoid forcing a needless copy.
    #
    # This runs BEFORE the engine dispatch, and it has to. It used
    # to sit ~200 lines further down, past both early-return
    # branches, so `engine='dsed'` and `engine='trbdf2'` never saw
    # the builder's ICs at all: an inductor declared `i0=5.0` began
    # its run at 0 A. Nothing raised — the run converged and
    # produced a perfectly plausible exponential from the WRONG
    # state, and the same circuit gave two different answers
    # depending on which engine the router picked.
    #
    # It must also stay AFTER the preflight above, which may add
    # regularizing ties and therefore change the state vector's
    # length; asking the builder before that would size the vector
    # for a different circuit. Nothing between here and the PWL
    # cache mutates the graph, so one placement serves all three
    # engines.
    # ---- resume_from: refuse by name what cannot be honoured, ABOVE
    # the route (simulate() used to be three early returns; a check placed
    # after the first applied to one engine only). Before this the
    # DSED engine silently ignored the snapshot and started at t = 0,
    # and an invalid snapshot resumed from zero.
    if resume_from is not None:
        if not getattr(resume_from, "valid", False):
            _why = getattr(resume_from, "invalid_reason", "")
            if _why:   # the run that produced it said why it kept none
                raise _unsupported(
                    "dsed", "resume_from",
                    f"simulate(resume_from=...): the snapshot is not valid: {_why}.")
            raise _options_error("resume_from",
                "simulate(resume_from=...): the snapshot is not valid — "
                "it came from a run that produced none (an aborted run, "
                "a SolverSnapshot() built by hand and never populated, or an "
                "engine='dsed' run on a route that keeps none: integrator "
                "'bdf2' or a fresh t_start, whose cause an unpickled "
                "snapshot no longer carries). Resuming from it would start "
                "from zero without saying so.")
        # ('auto' is decided in _route: the resume leg takes the route that
        # wrote the snapshot, or is refused there)
        if engine not in ("dsed", "auto") and _exact_snapshot(resume_from):
            raise _unsupported(
                engine, "resume_from",
                f"simulate(engine={engine!r}, resume_from=...): " + _EXACT_SNAPSHOT_WHY)
    _ic_from_builder = False
    # A snapshot IS the state: builder ICs (i0=/c0=) must not be
    # synthesised alongside it, or the engines re-seed the stateful
    # devices from x after the restore (measured: an IGBT's 17.7 A
    # tail current lost on resume when its load inductor had i0=).
    if initial_state is None and resume_from is None:
        try:
            candidate = builder.initial_state()
            # (the ndarray method: np.any's Python wrapper costs ~60
            # bytecodes per call)
            if (_numpy.asarray(candidate) != 0.0).any():
                initial_state = candidate
                _ic_from_builder = True
        except ValueError:
            raise   # capacitor ICs that break KVL: a refusal, not a mock
        except AttributeError:  # a builder stand-in without initial_state
            pass
    # ---- Controllers: one composition for every engine ----
    # (fix-control-tick-semantics). Above the dispatch so its refusals
    # (controller_period without an observer, a bad period) hold on
    # every engine; dsed ticks them on its event queue.
    _plan, b_extra_fn = _compose(builder, closed_loops, step_observer,
                                 controller_period, switch_fn, b_extra_fn,
                                 resume_from, control_tick)
    # ---- undriven= (task 11.3): ONE policy for controlled switches nothing
    # drives, above the route, so 'auto' and every engine see it. None (and
    # _plan.DEFAULT_UNDRIVEN None) keeps each engine's own (DECISIONS 23.1).
    _undriven_plan = None
    if _plan.switch_fn is None and (
            undriven is not None or _planning.DEFAULT_UNDRIVEN is not None):
        _undriven_plan = _undriven_policy(
            builder, undriven or _planning.DEFAULT_UNDRIVEN, engine)

    # ---- Parameter sensitivities: the exact path, and the stage
    # recurrence of the time-stepping engines (add-parameter-sensitivities
    # group 5: pwl / trbdf2, no events). Above the dispatch (planned for
    # every engine), so every engine refuses or honours it.
    if sensitivities is not None and engine not in ("dsed", "pwl", "trbdf2"):
        raise _unsupported(
            engine, "sensitivities",
            f"simulate(engine={engine!r}, sensitivities=...): forward "
            "sensitivities are computed by the engine named: pass "
            "engine='dsed' (the exact path, events included), or "
            "engine='pwl' / 'trbdf2' (the derivative of the discrete step; "
            "a run that meets an event is refused there).")
    if sensitivities is not None and mode_selection in ("shadow", "lcp"):
        raise _unsupported(
            engine, "sensitivities",
            f"simulate(sensitivities=..., mode_selection={mode_selection!r})"
            ": the sensitivity run differentiates the legacy event "
            "settle; a mode chosen by the complementarity problem has no "
            "derivative here. Drop mode_selection.")

    # (engine 'dsed' resumes on its own absolute clock: t_end is absolute there)
    if engine != "dsed" and resume_from is not None and t_start == 0.0 \
            and not _exact_snapshot(resume_from):   # (that one resumes on the exact engine)
        # Resuming means TIME continues too: a sine source
        # restarted from phase zero makes the second segment see a
        # different waveform than the run it claims to continue
        # (caught by a rectifier whose resumed half disagreed with
        # the continuous run). An explicit t_start still wins.
        # The ONE clock rule of a resume (DECISIONS 26): pwl and trbdf2 start
        # at the snapshot's t when t_start is left at 0.0 (an explicit
        # t_start wins: the snapshot's state at that clock); the exact engine
        # resumes on its own absolute clock (t_end absolute), so its plan
        # keeps t_start ('default'). plan.resolved_from says which.
        try:
            t_start = float(resume_from.t)
            _resolved.mark("t_start", "resume_from")
        except AttributeError:  # pragma: no cover — duck-typed
            pass

    _engine_asked = engine
    # Positional, in _route's parameter order (test_run_plan): 45 keywords
    # compiled to a dict built name by name on every call.
    engine, _route_reasons, mode_selection, _mode_auto = _route(*((
        engine, builder, _dsed, _plan, _opt_values, dt, t_start, resume_from,
        step_observer, closed_loops, controller_period, live_stream, progress,
        start_from_dc_op, strict_event_iterations, max_dt_halvings,
        store_every, mmc_arms, on_cache, enable_substep_state_correction,
        discontinuity_restart, resolution_diagnostics) + (
        inductor_freeze_di_max, inductor_abs_clamp, switch_fn, rtol, atol,
        dt_init, integrator, stiffness_threshold, h_bdf2,
        allow_implicit_segments, mode_selection, _mode_auto,
        max_event_iterations, _engine_asked, device_path,
        enable_nonlinear_refresh, max_newton_iterations, tol_newton_dx,
        tol_newton_res, enable_newton_line_search, enable_newton_lm,
        newton_roundoff_budget, should_continue, _undriven_plan, record_currents)))
    if device_path is None:
        device_path = "legacy" if engine == "dsed" else _planning.DEFAULT_DEVICE_PATH
    _device_path = getattr(DevicePath, device_path.capitalize())
    # the release's uniform rules (DECISIONS 26); they read only these four
    # (a call that sets none of them pays no call: simulate()'s overhead)
    _uniform = _planning.UNIFORM_ENGINE_RULES
    if _uniform and (store_every is not None or max_event_iterations is not None
                     or max_dt_halvings is not None or on_impulse != "record"):
        _uniform_checks(engine, store_every, max_event_iterations,
                        max_dt_halvings, on_impulse, integrator)
    if engine == "pwl":
        # ---- engine='pwl' from here on ----
        # mypy/pyright: narrow Optional[float] → float.
        assert dt is not None and dt > 0
    try:
        (_plan, switch_fn, step_observer, _step_observer_user, _b_extra_fn_user,
         _closed_loops_user) = _compose_for(
            engine, _plan, t_start=t_start, t_end=t_end, dt=dt,
            sensitivities=sensitivities, switch_fn=switch_fn,
            step_observer=step_observer, b_extra_fn=b_extra_fn,
            closed_loops=closed_loops, resume_from=resume_from)
    except UnsupportedError as _e:
        # 'auto' took the exact route and its PLAN refuses by name (controllers
        # with t_start, ...): the variable step, as for a refusal in the run
        if _engine_asked != "auto" or engine != "dsed":
            raise
        return _auto_exact_replan(_caller_builder, _resolved._args, _e)
    if engine == "dsed":
        # ---- engine='dsed': the exact step (run by _run_dsed). ----
        # For engine='dsed', `integrator` ∈ {'auto', 'rk45', 'bdf2', None}.
        # The DSED dispatcher owns its own validation; main's Phase 2.4
        # adaptive-RK selector below is PWL-specific and must NOT apply
        # to DSED integrator names.
        # update-number-changing-release: the output-grid rule acts only where
        # the engine picks the samples (no dt, no store_every); anything
        # explicit keeps today's samples exactly. With recorders it acts as
        # without them (their statistics are closed forms: F-B2-1).
        # The release default (None -> _plan.DEFAULT_OUTPUT_RTOL) only where
        # the rule can act; 0 is the explicit off (the old samples).
        # (dt_out chooses the rows itself: the default does not act beside it)
        if output_rtol is None and sensitivities is None and integrator != "bdf2" and dt_out is None:
            output_rtol = _planning.DEFAULT_OUTPUT_RTOL
        if output_rtol is not None:
            if isinstance(output_rtol, bool) or not 0.0 <= output_rtol < float("inf"):
                raise _options_error("output_rtol", f"simulate(output_rtol={output_rtol!r}): must be >= 0 "
                                     "(0 = off: the old samples; None = the default)")
            if not output_rtol or dt is not None or (store_every or 1) != 1:
                output_rtol = None
        step = _planning.new(_planning.ExactStep, (
            dt, rtol, atol, dt_init, integrator, stiffness_threshold, h_bdf2,
            sensitivities, allow_implicit_segments, output_rtol, dt_out))
    elif engine == "trbdf2":
        # ---- v2.0 Phase 3: variable-step TR-BDF2 on the sparse
        #      MNA kernel. L-stable, LTE-controlled — no dt to
        #      guess; `dt` (optional) is the step CEILING h_max,
        #      which is also the gate-edge sampling resolution
        #      (switch_fn is sampled every h/4, so a first gate
        #      pulse narrower than h_max/4 can be missed SILENTLY;
        #      once a pulse is seen, later ones at least half as wide
        #      are not: see the switch_fn parameter). ----
        # Every unsupported combination was already caught by
        # _trbdf2_blockers above (which is also what routes
        # engine='auto' away from here).
        # 0 = let the kernel pick: it knows the circuit's fastest
        # periodic source and caps the ceiling at 20 steps per
        # period / a third of the narrowest pulse. Computing
        # span/1000 here instead would step straight over a narrow
        # pulse train on a long run (measured: a peak detector read
        # 0 V instead of 9.87).
        # The kernel resolves the options (sim::to_trbdf2_options): h_max
        # = dt or 0, h_init = dt_init or 0, rtol / atol from sim::Defaults.
        # _ro.trbdf2_options without the wrapper frame (hot path).
        _tro = _pulsim_module._run_options_kw(
            t_end, dt, "trbdf2", t_start,
            enable_nonlinear_refresh=enable_nonlinear_refresh,
            auto_regularize=False,  # applied above, on _run_circuit
            rtol=rtol, atol=atol, dt_init=dt_init or None,
            max_event_iterations=max_event_iterations,
            max_newton_iterations=max_newton_iterations,
            tol_newton_dx=tol_newton_dx, tol_newton_res=tol_newton_res,
            enable_newton_line_search=enable_newton_line_search,
            enable_newton_lm=enable_newton_lm,
            newton_roundoff_budget=newton_roundoff_budget,
            on_impulse=on_impulse, device_path=device_path,
            mode_selection=mode_selection, integrator=integrator,
            store_every=store_every,   # Decimate{n} on the accepted grid (8.1)
            interp_tol=interp_tol, edge_limits=edge_limits)
        _n_sw = builder.graph.num_switches
        if switch_fn is None:
            switch_fn = (_undriven("trbdf2", builder) if _undriven_plan is None
                         else _undriven("trbdf2", builder, 2, _undriven_plan[0]))
        step = _planning.new(_planning.VariableStep, (
            dt, rtol, atol, dt_init, integrator, _tro))
    else:
        # Build the PWL cache — LAZY by default (Phase-0 fix #7).
        # A PWM converter visits only a handful of the 2^N switch
        # states, and the eager enumeration made many-switch circuits
        # (3φ NPC: 2^12+ factorizations; MMC: unbuildable) hang before
        # the first step. Lazy mode factorises each mask on first
        # visit and produces bit-identical results for every visited
        # mask. This also makes the docs (gotchas.md "lazy-build is
        # the default") true — they previously described intent, not
        # behaviour.
        # v2.0 Phase 3 "obra №2" — GGJ Thevenin MMC arms. The driver
        # needs THIS cache (its observer refactors these factors in
        # place on gating events) and the run's dt, which is why the
        # wiring happens here and not in add_mmc_thevenin_arm. Compose
        # AROUND whatever hooks are already in place: the MMC observer
        # runs first (it mutates pool/cache before the solve), and the
        # b_extra vectors sum.
        # The tri-state defaults (None = this run's default): the restart
        # rule's, then the split's, which follows the rule (_plan.py). Under
        # mmc_arms the rule's default is not applied (the arm's full-dt
        # Thevenin stamp); an explicit True is still refused below.
        # Resolved to a bool here (the kernel's RunOptions has the same
        # defaults, sim::Defaults; an explicit value reaches it either way).
        if discontinuity_restart is None:
            discontinuity_restart = _planning.DEFAULT_DISCONTINUITY_RESTART
            if discontinuity_restart and mmc_arms:
                _route_reasons = [*_route_reasons, (
                    "mmc_arms: the restart rule's default is not applied (the "
                    "arm's full-dt Thevenin stamp cannot re-solve at dt/2)")]
                discontinuity_restart = False
        if enable_substep_state_correction is None:
            enable_substep_state_correction = bool(
                discontinuity_restart and _planning.DEFAULT_SUBSTEP_STATE_CORRECTION)
        if mmc_arms:
            # Combinations the arm bookkeeping cannot honour yet — each
            # would return plausible-looking wrong capacitor voltages
            # (all four demonstrated by the adversarial review), so they
            # refuse with the mechanism named instead.
            if store_every is not None and int(store_every) != 1:
                raise _options_error("store_every",
                    "simulate(mmc_arms=..., store_every>1): decimation "
                    "can drop the run's FINAL state, and the end-of-run "
                    "capacitor back-solve would then fold the last "
                    "step's stamp with a state up to store_every-1 "
                    "steps old — volts-scale v_c error in a switching "
                    "arm. Record at full rate and decimate afterwards.")
            if start_from_dc_op:
                raise _options_error("start_from_dc_op",
                    "simulate(mmc_arms=..., start_from_dc_op=True): the "
                    "DC operating point is computed BEFORE the arm's "
                    "first stamp and without its V_eq back-EMF, so a "
                    "pre-charged arm appears as a milliohm short and "
                    "the DC solve seeds kA-scale phantom currents. "
                    "Start from t=0 state (the default) or pass "
                    "initial_state= explicitly.")
            if max_dt_halvings is not None and int(max_dt_halvings) > 0:
                raise _options_error("max_dt_halvings",
                    "simulate(mmc_arms=..., max_dt_halvings>0): the "
                    "dt-halving retry re-solves a failed step at sub-dt "
                    "with the arm's FULL-dt companion (R_c = dt/2C and "
                    "V_eq are baked per step, and the observer does not "
                    "re-fire), silently corrupting the capacitor "
                    "bookkeeping. The ladder is disabled automatically "
                    "when mmc_arms is set; do not request it.")
            if discontinuity_restart:
                raise _options_error("discontinuity_restart",
                    "simulate(mmc_arms=..., discontinuity_restart=True): "
                    "the restart half-steps re-solve at dt/2 with the "
                    "arm's full-dt Thevenin stamp — the dt-halving "
                    "corruption again.")
            if enable_substep_state_correction:
                raise _options_error("enable_substep_state_correction",
                    "simulate(mmc_arms=..., "
                    "enable_substep_state_correction=True): the "
                    "commutation sub-split re-solves at dt1/dt2 with "
                    "the arm's full-dt Thevenin stamp — same corruption "
                    "mechanism as the dt-halving retry.")
            if initial_state is not None:
                _unset = [a.name for a in mmc_arms
                           if a.v_c_preset is None]
                if _unset:
                    raise _options_error("initial_state",
                        "simulate(mmc_arms=..., initial_state=...): "
                        f"arm(s) {_unset} have no v_c_preset. A "
                        "continuation restarts every arm from "
                        "v_c_init, which silently resets the submodule "
                        "capacitors while the network continues — an "
                        "unphysical energy jump. Recipe: re-register "
                        "the arm with v_c_preset=old_arm.v_c alongside "
                        "initial_state=res.states[-1].")
            # A failed step must FAIL (SimulationAborted carries the
            # partial trace), not silently retry with a wrong-dt arm.
            max_dt_halvings = 0
        # Construct options: the kernel resolves them from one RunOptions
        # (sim::to_simulation_options; every default in sim::Defaults).
        # (under the uniform rules `_uniform_checks` made these, above)
        if _uniform:
            pass
        elif store_every is not None and int(store_every) < 1:
            raise _options_error("store_every",
                f"simulate(store_every={store_every}): must be >= 1 "
                "(1 records every step)")
        elif max_event_iterations is not None and int(max_event_iterations) < 0:
            raise _options_error("max_event_iterations",
                f"simulate(max_event_iterations={max_event_iterations}"
                "): must be >= 0 (0 disables event iteration)")
        elif max_dt_halvings is not None and int(max_dt_halvings) < 0:
            raise _options_error("max_dt_halvings",
                f"simulate(max_dt_halvings={max_dt_halvings}): must "
                "be >= 0 (0 disables the retry)")
        # _ro.run_options without the wrapper frame (hot path).
        _run_opts = _pulsim_module._run_options_kw(
            t_end, dt, "pwl", t_start, start_from_dc_op=start_from_dc_op,
            enable_nonlinear_refresh=enable_nonlinear_refresh,
            auto_regularize=False,  # applied above, on _run_circuit
            store_every=store_every,
            max_newton_iterations=max_newton_iterations,
            max_event_iterations=max_event_iterations,
            strict_event_iterations=strict_event_iterations,
            max_dt_halvings=max_dt_halvings, tol_newton_dx=tol_newton_dx,
            tol_newton_res=tol_newton_res,
            enable_newton_line_search=enable_newton_line_search,
            enable_newton_lm=enable_newton_lm,
            newton_roundoff_budget=newton_roundoff_budget,
            enable_substep_state_correction=enable_substep_state_correction,
            discontinuity_restart=discontinuity_restart, on_impulse=on_impulse,
            split_snap=split_snap,
            mode_selection=mode_selection, mode_guard=_PWL_MODE_GUARD,
            device_path=device_path,
            control_tick=control_tick,
            resolution_diagnostics=resolution_diagnostics,
            inductor_freeze_di_max=inductor_freeze_di_max,
            inductor_abs_clamp=inductor_abs_clamp)
        # add-kernel-simulation-object 11.1: the run goes through the kernel
        # object (sim::Simulation, which owns the cache) unless sweep() replays
        # a recipe. The hooks (mmc_arms, on_cache) take the OBJECT's cache, so
        # their refactors reach the pool the run solves; the object is built
        # first for them, on the same RunOptions.
        # A control graph's rate groups reach the object through
        # Simulation.add_graph_tick (design D11 of add-unified-event-queue).
        # (an if, not a boolean expression: simulate() pays on every call)
        _via_sim = False
        if _run_circuit is not None and _kernel_run is None \
                and _PWL_RECIPE.get() is None:
            _via_sim = True
        step = _planning.new(_planning.FixedStep, (
            dt, store_every, max_dt_halvings, _run_opts, _via_sim))
    # Positional, in each record's field order (test_run_plan checks the
    # arity of every _planning.new and each field of a plan): keywords
    # compile to a dict built name by name, and the NamedTuple __new__ is a
    # Python frame; tuple.__new__ is neither.
    return _planning.new(_planning.SimPlan, (
        builder, _caller_builder, _run_circuit,  # builder, caller_builder, circuit
        _run_plan, _preflight_report,            # circuit_plan, preflight
        _kernel_run, _PWL_RECIPE.get(),          # kernel_run, recipe
        engine, _engine_asked, tuple(_route_reasons),  # engine, engine_asked, route_reasons
        t_start, t_end, step,
        _planning.new(_planning.NewtonOptions, (
            max_newton_iterations, tol_newton_dx, tol_newton_res,
            enable_newton_line_search, enable_newton_lm,
            newton_roundoff_budget, enable_nonlinear_refresh)),
        _planning.new(_planning.EventOptions, (
            max_event_iterations, strict_event_iterations, mode_selection,
            _mode_auto, on_impulse, discontinuity_restart,
            enable_substep_state_correction)),
        _planning.new(_planning.Initial, (
            initial_state, _ic_from_builder, resume_from, start_from_dc_op)),
        _planning.new(_planning.Drive, (
            _plan, switch_fn, b_extra_fn,                # control, ...
            step_observer, should_continue, closed_loops,
            _step_observer_user, _b_extra_fn_user,       # user_step_observer, ...
            _closed_loops_user, mmc_arms, on_cache, live_stream, progress)),
        device_path, _device_path,        # device_path, device_path_enum
        voltage_sanity_factor, auto_regularize, _resolved,  # ..., resolved_from
        _undriven_plan))


def _run_dsed(plan):
    """engine 'dsed' (canonical 'exact'): the event-driven exact engine, or
    its forward-sensitivity run. Reads only the plan."""
    s, d, i = plan.step, plan.drive, plan.initial
    builder = plan.builder; t_end = plan.t_end; t_start = plan.t_start
    dt = s.dt; rtol = s.rtol; atol = s.atol; dt_init = s.dt_init
    integrator = s.integrator; stiffness_threshold = s.stiffness_threshold
    h_bdf2 = s.h_bdf2; sensitivities = s.sensitivities
    allow_implicit_segments = s.allow_implicit_segments
    switch_fn = d.switch_fn; b_extra_fn = d.b_extra_fn; progress = d.progress
    _plan = d.control
    _drop_b_extra_linear(b_extra_fn, "engine='dsed' (the declaration is pwl only)")
    initial_state = i.state; _ic_from_builder = i.from_builder
    mode_selection = plan.events.mode_selection
    _mode_auto = plan.events.mode_auto
    _dsed = _dsed_dispatch_module
    if t_start and i.resume_from is None:
        # t_start is an absolute label (docs/internals/run-planning.md): the
        # engine's clock runs from 0, so the drive is shifted onto it here
        switch_fn, b_extra_fn = _dsed.on_absolute_clock(
            builder, float(t_start), switch_fn, b_extra_fn)
    # The DSED branch returns here, ~400 lines before the PWL
    # tail that attaches `_builder` / `_preflight`. Attach the
    # preflight report on the way out, so `result._preflight` —
    # which the warning tells every user to read — is not a
    # PWL-only attribute.
    try:
        if sensitivities is not None:
            if s.output_rtol is not None:
                raise _unsupported(
                    "dsed", "output_rtol",
                    "simulate(engine='exact', sensitivities=..., output_rtol=...): the "
                    "sensitivity run keeps its own grid. Drop output_rtol, or pass dt.")
            if s.dt_out is not None:
                raise _unsupported(
                    "dsed", "dt_out",
                    "simulate(engine='exact', sensitivities=..., dt_out=...): the "
                    "sensitivity run keeps its own grid. Drop dt_out.")
            from .sensitivity import simulate_sensitivities
            if switch_fn is None and plan.undriven is not None:
                from .sensitivity import _ConstSchedule  # an edge oracle (inf)
                switch_fn = _ConstSchedule(builder.graph.num_switches,
                                           plan.undriven[0] == "closed")
            _dsed_res = simulate_sensitivities(
                builder, t_end, sensitivities=sensitivities, dt=dt,
                t_start=t_start, switch_fn=switch_fn,
                initial_state=None if _ic_from_builder else initial_state,
                ic_from_builder=_ic_from_builder, dt_init=dt_init,
                b_extra_fn=b_extra_fn, integrator=integrator,
                ticks=[(f, p, o) for (f, p), o in zip(
                    _plan.ticks, _plan.tick_offsets or [0.0] * len(_plan.ticks))])
            if _mode_auto is not None:
                _diag = getattr(_dsed_res, "diagnostics", None)
                if isinstance(_diag, dict):
                    _diag["mode_selection_auto"] = _mode_auto
                else:
                    try:
                        _dsed_res.diagnostics = {"mode_selection_auto": _mode_auto}
                    except AttributeError:
                        pass  # a result without diagnostics: the record has nowhere to go
        else:
            _dsed_res = _dsed.run_dsed_from_builder(
                builder=builder,
                t_end=t_end,
                dt=dt,
                rtol=rtol,
                atol=atol,
                dt_init=dt_init,
                integrator=integrator,
                stiffness_threshold=stiffness_threshold,
                h_bdf2=h_bdf2,
                t_start=t_start,
                switch_fn=switch_fn,
                b_extra_fn=b_extra_fn,
                # Builder ICs (c0= / i0=) are a full-MNA vector: the
                # dispatcher maps them per device onto the reduced state.
                initial_state=None if _ic_from_builder else initial_state,
                builder_initial_state=initial_state if _ic_from_builder else None,
                progress=progress,
                mode_selection=mode_selection,
                allow_implicit_segments=bool(allow_implicit_segments),
                output_rtol=s.output_rtol,
                output_rtol_explicit=(s.output_rtol is not None
                                      and plan.resolved_from["output_rtol"] == "explicit"),
                dt_out=s.dt_out,
                ticks=[(f, p, o) for (f, p), o in zip(
                    _plan.ticks, _plan.tick_offsets or [0.0] * len(_plan.ticks))],
                resume_from=i.resume_from,
                tick_origins=_plan.resume_tick_origins(i.resume_from),
                tick_next_k=_resume_tick_next_k(i.resume_from, len(_plan.ticks)),
                undriven=plan.undriven[0] if plan.undriven is not None else None,
                mode_auto=_mode_auto,
                cont_chain=_plan.continuous_chain,
            )
            _save_control_state(_plan.graphs, _dsed_res)   # the snapshot's controllers
    except (PulsimError, RuntimeError) as e:   # typed give-ups (DiodeModeInconsistentError is a RuntimeError)
        if t_start and i.resume_from is None:   # the engine's clock: relabel
            _dsed.relabel_failure(e, float(t_start))
        raise
    return _planning.new(_planning.RunOutcome, (
        _dsed_res, builder, switch_fn, b_extra_fn, None, None, None, None,
        None))


def _run_trbdf2(plan):
    """engine 'trbdf2': the variable-step TR-BDF2 engine, through the kernel
    object (sim::Simulation) unless sweep() replays a run. Reads only the
    plan."""
    s, d, i = plan.step, plan.drive, plan.initial
    builder = plan.builder; t_end = plan.t_end; t_start = plan.t_start
    _run_circuit = plan.circuit; _kernel_run = plan.kernel_run
    _tro = s.run_options
    switch_fn = d.switch_fn; b_extra_fn = d.b_extra_fn
    should_continue = d.should_continue; _plan = d.control
    initial_state = i.state; resume_from = i.resume_from
    _drop_b_extra_linear(b_extra_fn, "engine='trbdf2' (the declaration is pwl only)")
    enable_nonlinear_refresh = plan.newton.nonlinear_refresh
    _device_path = plan.device_path_enum
    _preflight_report = plan.preflight; _run_plan = plan.circuit_plan
    _span = float(t_end) - float(t_start)
    try:
        if _run_circuit is not None and _kernel_run is None:
            # add-kernel-simulation-object 11.1: through the kernel object.
            _sim = Simulation(_run_circuit, _tro, True)
            _sim.set_switch_fn(switch_fn)
            _rec_mod.attach_loop_feed(_sim, "trbdf2")
            _xtrace = _rec_mod.attach_xdev_trace(_sim)
            if b_extra_fn is not None:   # (the kernel's own: told above)
                _pulsim_module.Simulation.set_source_term(_sim, b_extra_fn)
            if initial_state is not None:
                _sim.set_initial_state(initial_state)
            if d.live_stream is not None:   # the stored rows, during the run (9.3)
                _live_ring, should_continue = _attach_live_stream(
                    d.live_stream, _sim.builder, should_continue)
                _sim.set_live_ring(_live_ring)
            if d.progress is not False and d.progress is not None:
                _sim.set_progress(_progress_printer(d.progress, float(t_start),
                                                    float(t_end)))
            if should_continue is not None:
                _sim.set_cancel(should_continue)
            if resume_from is not None:   # simulate()'s t_start wins
                _plan.restore_resume(_sim, resume_from)
            for (_f, _p), _o, _m in zip(
                    _plan.ticks,
                    _plan.tick_offsets or [0.0] * len(_plan.ticks),
                    _monitor_flags(_plan.ticks), strict=True):
                _sim.add_tick(_p, _f, _o, _m)
            if _plan.continuous_chain is not None:
                _sim.set_continuous_chain(_plan.continuous_chain)
            res = _with_trace(_pulsim_module._run_simulation(_sim), _xtrace)
            _stats = _sim.trbdf2_stats
            builder = _sim.builder  # the pool the run stamped state into
        else:
            for _kw in ("live_stream", "progress"):   # streamed by the kernel object only
                if getattr(d, _kw) not in (None, False):
                    raise _unsupported("trbdf2", _kw,
                        f"simulate(engine='trbdf2', {_kw}=...): this run does not go "
                        "through the kernel Simulation object (a sweep replay or a "
                        "circuit it cannot compile), which streams the stored rows")
            if (_tro.store_every or 1) > 1:   # decimated in the kernel object's run only
                raise _unsupported("trbdf2", "store_every",
                    "simulate(engine='trbdf2', store_every>1): this run does not go "
                    "through the kernel Simulation object (a sweep replay or a circuit "
                    "it cannot compile), where the accepted grid is decimated")
            _to = _pulsim_module._to_trbdf2_options(_tro)
            _h_max = _to["h_max"]
            cache = PwlStateSpaceCache(builder.graph, builder.pool)
            if _run_circuit is not None:  # one analysis per structure
                cache.share_symbolic(_run_circuit)
            # Lazy build only needs a positive dt to mark the cache
            # dynamic; the stepper solves at its own per-step dt via
            # solve_at, never at this value.
            cache.build_lazy(_h_max if _h_max > 0.0 else _span / 1000.0)
            res, _stats = run_transient_trbdf2(
                cache, builder.graph, builder.pool,
                t_start=float(t_start), t_end=float(t_end),
                rtol=_to["rtol"], atol=_to["atol"],
                h_init=_to["h_init"], h_max=_h_max,
                switch_fn=switch_fn,
                b_extra_fn=b_extra_fn,
                initial_state=initial_state,
                resume_from=resume_from,
                max_event_iterations=_to["max_event_iterations"],
                should_continue=should_continue,
                observer_periods=[_p for _, _p in _plan.ticks],
                observers=[_f for _f, _ in _plan.ticks],
                observer_offsets=list(_plan.tick_offsets),
                observer_monitors=_monitor_flags(_plan.ticks),
                observer_origins=_plan.resume_tick_origins(resume_from),
                observer_next_k=_resume_tick_next_k(resume_from,
                                                    len(_plan.ticks)),
                # None: the kernel stamps the Newton devices itself.
                enable_nonlinear_refresh=enable_nonlinear_refresh,
                max_newton_iterations=_to["max_newton_iterations"],
                tol_newton_dx=_to["tol_newton_dx"],
                tol_newton_res=_to["tol_newton_res"],
                enable_newton_line_search=_to["enable_newton_line_search"],
                enable_newton_lm=_to["enable_newton_lm"],
                newton_roundoff_budget=_to["newton_roundoff_budget"],
                on_impulse_error=_to["on_impulse_error"],
                device_path=_device_path,
                mode_selection=_to["mode_selection"],
                integrator=_to["integrator"],
                interp_tol=_to["interp_tol"],
                cont_chain=_plan.continuous_chain,
                edge_limits=_to["edge_limits"],
            )
    except SimulationAborted as _aborted:
        try:
            _partial = _aborted.partial
            _partial._builder = builder
            _partial._preflight = _preflight_report
            _partial._run_plan = _run_plan
            _partial._switch_fn = switch_fn
            # The wreckage gets the same handles the survivors
            # get — including an empty-but-present stats dict,
            # so post-mortem code can read it unconditionally.
            _partial._trbdf2_stats = {}
        except AttributeError:  # pragma: no cover
            pass
        if "controller is grinding" in str(_aborted):
            _nodes = _inductor_only_nodes(builder)
            if _nodes:
                _aborted.args = (str(_aborted) + (
                    f". Node(s) {', '.join(_nodes)} have no capacitance "
                    "and no resistor: while every switch and diode on "
                    "them is OFF, an inductor drives them through g_off "
                    "alone (a mode of tau = L*g_off, femtoseconds), which "
                    "this engine's error estimate reads as error at any "
                    "step. Give the node a capacitance (a MOSFET's Coss, a "
                    "snubber) or use engine='pwl' with a fixed dt."),
                ) + tuple(_aborted.args[1:])
        _name_weak_group(_aborted, builder)
        raise
    return _planning.new(_planning.RunOutcome, (
        res, builder, switch_fn, b_extra_fn, d.step_observer, should_continue,
        _stats, None, None))


def _attach_live_stream(live_stream, builder, should_continue):
    """Attach simulate(live_stream=) to the run's state layout. Returns the
    native ring and the cancellation hook (the stream's pause / stop unless
    the caller passed one)."""
    state_size = builder.pool.state_size(builder.graph)
    # ``builder.state_var_names()`` returns a labelled list of
    # the same length as the kernel state vector — passes it
    # along so live-scope GUIs (``pulsim.LiveScope`` /
    # PulsimGUI) can resolve names → state indices without
    # re-computing the layout themselves.
    names = None
    try:
        names = list(builder.state_var_names())
    except AttributeError:  # older binaries lack it
        names = None
    live_stream.attach(state_size, names=names)
    live_ring = live_stream.native_ring
    # Auto-wire pause/stop into ``should_continue`` so the GUI's
    # pause button actually halts the kernel (instead of letting
    # samples accumulate during a "display-only" pause). Only when
    # the caller didn't pass their own should_continue — we don't
    # want to override a user-supplied cancellation hook.
    if should_continue is None \
            and hasattr(live_stream, "should_continue"):
        should_continue = live_stream.should_continue
    return live_ring, should_continue


def _progress_printer(progress, t_start, t_end):
    """simulate(progress=): fn(t) printing the share of [t_start, t_end]
    done. True: every 10 %; an int: every N %; "bar": an ASCII bar."""
    bar_mode = isinstance(progress, str) and progress.lower() == "bar"
    if bar_mode:
        print_every_pct = 1
    elif isinstance(progress, int) and progress is not True:
        print_every_pct = max(1, min(100, progress))
    else:
        print_every_pct = 10
    import sys as _sys
    import time as _time
    _start = _time.perf_counter()
    _last_pct_printed = [0]   # the first line at print_every_pct, not one below it
    _t_total = t_end - t_start

    def _progress(t):
        if _t_total <= 0:
            return
        pct = int(100.0 * (t - t_start) / _t_total)
        # once per multiple of print_every_pct (it is called every step)
        if pct >= _last_pct_printed[0] + print_every_pct:
            _last_pct_printed[0] = pct - (pct % print_every_pct)
            elapsed = _time.perf_counter() - _start
            if bar_mode:
                barw = 40
                filled = int(barw * pct / 100)
                bar = "\u2588" * filled + "\u2591" * (barw - filled)
                _sys.stdout.write(
                    f"\r  [{bar}] {pct:3d}% "
                    f"  t={t*1e3:.2f} ms  ({elapsed:5.1f}s)"
                )
            else:
                _sys.stdout.write(
                    f"  progress: {pct:3d}%  "
                    f"t={t*1e3:.2f} ms  "
                    f"({elapsed:.1f}s)\n"
                )
            _sys.stdout.flush()
    return _progress


def _run_pwl(plan):
    """engine 'pwl': the fixed-step engine, through the kernel object
    (sim::Simulation) unless sweep() replays a recipe; the cache hooks
    (mmc_arms, on_cache) compose here because they need the run's own cache.
    Reads only the plan."""
    s, d, i = plan.step, plan.drive, plan.initial
    # (fields read on rare paths only are read where they are used:
    # simulate() pays every read on every call)
    builder = plan.builder
    _run_circuit = plan.circuit; _kernel_run = plan.kernel_run
    t_start = plan.t_start
    dt = s.dt; _run_opts = s.run_options; _via_sim = s.via_simulation
    switch_fn = d.switch_fn; b_extra_fn = d.b_extra_fn
    step_observer = d.step_observer; should_continue = d.should_continue
    _plan = d.control; mmc_arms = d.mmc_arms; on_cache = d.on_cache
    live_stream = d.live_stream; progress = d.progress
    initial_state = i.state; resume_from = i.resume_from
    start_from_dc_op = i.start_from_dc_op
    enable_nonlinear_refresh = plan.newton.nonlinear_refresh
    _mmc_finalize = None
    _sim = cache = None
    if mmc_arms or on_cache is not None:
        if _via_sim:
            _sim = Simulation(_run_circuit, _run_opts, True)
            builder = _sim.builder
            cache = _sim.cache
            _check_run_numbering(plan.caller_builder, builder,
                                 "mmc_arms" if mmc_arms else "on_cache")
        else:
            cache = _new_pwl_cache(builder, _run_circuit, dt)
    elif not _via_sim:
        cache = _new_pwl_cache(builder, _run_circuit, dt)
    opts = (None if _via_sim
            else _pulsim_module._to_simulation_options(_run_opts))

    if mmc_arms:
        from .mmc_thevenin import make_mmc_thevenin_driver
        _mmc_obs, _mmc_b, _mmc_finalize = make_mmc_thevenin_driver(
            mmc_arms, plan.caller_builder, cache, dt,
            builder.pool.state_size(builder.graph))
        # With kernel ticks the drivers run before the ticks, as before.
        if _plan._kernel_ticks:
            _plan.tick_before, b_extra_fn = _compose_step_hooks(
                _plan.tick_before, b_extra_fn, _mmc_obs, _mmc_b,
                builder.pool.state_size(builder.graph), "mmc_arms")
        else:
            step_observer, b_extra_fn = _compose_step_hooks(
                step_observer, b_extra_fn, _mmc_obs, _mmc_b,
                builder.pool.state_size(builder.graph), "mmc_arms")

    # v2.0 Phase 4 C.2 — hand the caller the cache the run will use,
    # so a hook can refactor parameters mid-run (the bidirectional
    # electro-thermal observer does this for temperature-dependent
    # resistances). Same shape as the MMC driver above: the hook
    # returns an (observer, b_extra) pair that composes with the
    # user's own.
    if on_cache is not None:
        _hooked = on_cache(_OnCacheView(cache))
        if _hooked is not None:
            try:
                _hk_obs, _hk_b = _hooked
            except (TypeError, ValueError):
                raise TypeError(
                    "simulate(on_cache=...): the hook must return "
                    "(step_observer, b_extra_fn) or None, got "
                    f"{type(_hooked).__name__}") from None
            if _plan._kernel_ticks:
                _plan.tick_before, b_extra_fn = _compose_step_hooks(
                    _plan.tick_before, b_extra_fn, _hk_obs, _hk_b,
                    builder.pool.state_size(builder.graph), "on_cache")
            else:
                step_observer, b_extra_fn = _compose_step_hooks(
                    step_observer, b_extra_fn, _hk_obs, _hk_b,
                    builder.pool.state_size(builder.graph), "on_cache")


    # Default switch_fn: all switches closed (v1.x behaviour).
    #
    # Phase-0 fix #4: this default is DANGEROUS for circuits with
    # controlled switches — a half-bridge with a forgotten gate
    # assignment becomes a dead short across the DC link (shoot-
    # through), and either dies with an unexplained singular-matrix
    # error or converges to absurd currents. Diode bits are solver-
    # owned (combine_masks overlays them), so for diode-only
    # rectifiers the default is harmless and stays silent. When
    # CONTROLLED switches exist, warn loudly; v2.0 flips the
    # default to all-OPEN and makes this an error.
    if switch_fn is None:
        switch_fn = (_undriven("pwl", builder, stacklevel=4)
                     if plan.undriven is None
                     else _undriven("pwl", builder, 4, plan.undriven[0]))

    # enable_nonlinear_refresh=None goes through as is: the kernel
    # stamps the Newton devices when the circuit has any, and refuses
    # False on such a circuit (it used to simulate them as open).

    # Progress bar via step_observer: print a percentage at
    # configurable intervals. The user can pass:
    #   progress=False              — no progress (default)
    #   progress=True               — auto: print every 10%
    #   progress=<int>              — print every N%
    #   progress="bar"              — full ASCII progress bar
    # If the user also supplied a step_observer, we wrap it.
    if progress is not False and progress is not None:
        _progress_t = _progress_printer(progress, float(t_start), float(plan.t_end))
        _user_observer = step_observer

        def _progress_observer(t, x):
            if _user_observer is not None:
                _user_observer(t, x)
            _progress_t(t)

        step_observer = _progress_observer

    # Live streaming hook: when the caller passes a NativeLiveStream
    # (or any object with ``.attach(state_size)`` + ``.native_ring``),
    # attach it now so the kernel can push (t, x) samples straight
    # into its ring buffer during the run. The kernel-side ``live_ring``
    # path uses atomics only — zero GIL contention with the GUI thread
    # that polls ``stream.get_new_samples()``.
    live_ring = None
    if live_stream is not None:
        live_ring, should_continue = _attach_live_stream(
            live_stream, builder, should_continue)

    # Fast-path: if step_observer carries an attached `_cxx_chain`
    # attribute (set by `MixedDomainBlockChain.make_step_observer`),
    # use `run_transient_with_chain` which invokes the C++ chain
    # directly each step — skipping the pybind11 std::function
    # wrap. Saves ~10-30 % wall time on chains > 5 blocks.
    # (Not with kernel tick sources: the chain entry point takes none.)
    cxx_chain = getattr(step_observer, "_cxx_chain", None) \
        if step_observer is not None and not (_plan._kernel_ticks
                                              or _plan._queue_groups) \
        else None
    if cxx_chain is not None and _via_sim \
            and _run_circuit.nominal_tables()[0]:
        cxx_chain = None  # declared nominals: the object's run reads them
    if cxx_chain is not None and _via_sim:  # the raw chain entry point
        if cache is None:  # (a hook's run keeps the object's cache/builder)
            cache = _new_pwl_cache(builder, _run_circuit, dt)
        opts = _pulsim_module._to_simulation_options(_run_opts)
    if cxx_chain is not None:
        from . import _pulsim as _k  # type: ignore[import-not-found]
        chain_dt = getattr(step_observer, "_chain_dt", dt)
        kwargs: dict = {
            "switch_fn": switch_fn,
            "start_from_dc_op": start_from_dc_op,
            "enable_nonlinear_refresh": enable_nonlinear_refresh,
        }
        if b_extra_fn is not None:
            kwargs["b_extra_fn"] = b_extra_fn
        if initial_state is not None:
            kwargs["initial_state"] = initial_state
        if should_continue is not None:
            kwargs["should_continue"] = should_continue
        if live_ring is not None:
            kwargs["live_ring"] = live_ring
        if resume_from is not None:
            # The fast path used to drop the snapshot on the floor.
            kwargs["resume_from"] = resume_from
        res = _k.run_transient_with_chain(
            cache, builder.graph, builder.pool, opts,
            chain=cxx_chain, chain_dt=chain_dt,
            **kwargs,
        )
    else:
        # Standard path — pybind11-wrapped step_observer (Python or
        # plain C++ via std::function).
        kwargs = {
            "switch_fn": switch_fn,
            "start_from_dc_op": start_from_dc_op,
            "enable_nonlinear_refresh": enable_nonlinear_refresh,
        }
        if b_extra_fn is not None:
            kwargs["b_extra_fn"] = b_extra_fn
        if step_observer is not None:
            kwargs["step_observer"] = step_observer
        if initial_state is not None:
            kwargs["initial_state"] = initial_state
        if should_continue is not None:
            kwargs["should_continue"] = should_continue
        if live_ring is not None:
            kwargs["live_ring"] = live_ring
        if resume_from is not None:
            kwargs["resume_from"] = resume_from
        # Python tick sources: scheduled by the kernel's event queue.
        kwargs.update(_plan.fixed_tick_kwargs(float(dt), float(t_start),
                                              resume_from))
        if _plan.continuous_chain is not None:
            kwargs["cont_chain"] = _plan.continuous_chain
        if plan.recipe is not None:  # sweep(circuit, ...) replays it
            plan.recipe.update(
                opts=opts, dt=dt, kwargs=dict(kwargs), mmc=bool(mmc_arms),
                on_cache=on_cache is not None,
                ic_from_builder=i.from_builder,
                auto_regularize=bool(plan.auto_regularize))
        try:
            if _kernel_run is not None:
                res = _kernel_run.result
            elif _via_sim:
                res, builder = _run_on_simulation(_run_circuit, _run_opts,
                                                  kwargs, _sim)
            else:
                res = run_transient(
                    cache, builder.graph, builder.pool, opts, **kwargs)
        except SimulationAborted as _aborted:
            # The partial trace is a fresh pybind-owned object with
            # none of the side-table attributes simulate() attaches
            # on success, so without this every name-based accessor
            # on it — .v(), .i(), .power(), .signal(), .plot() —
            # fails with a message telling the user to do the thing
            # they already did. Give the wreckage the same handles
            # the survivors get.
            try:
                _partial = _aborted.partial
                _partial._builder = builder
                _partial._preflight = plan.preflight
                _partial._run_plan = plan.circuit_plan
                _partial._switch_fn = kwargs.get("switch_fn")
            except AttributeError:  # pragma: no cover — defensive
                pass
            _name_weak_group(_aborted, builder)
            raise
    return _planning.new(_planning.RunOutcome, (
        res, builder, switch_fn, b_extra_fn, step_observer, should_continue,
        None, cxx_chain, _mmc_finalize))


# The engine table: simulate() = _plan_run -> _ENGINES[plan.engine] -> _finalize.
_ENGINES = {"pwl": _run_pwl, "trbdf2": _run_trbdf2, "dsed": _run_dsed}


def _finalize(out, plan):
    """The run's result, finished (Stage A, task 6.1): the handles every
    engine's result carries (builder, preflight, the circuit plan,
    engine_used, the route reason), and the post-run checks and warnings
    each engine runs today, in today's order. One function, one section
    per engine: what differs between them is recorded in DECISIONS 23."""
    res = out.result; builder = out.builder; switch_fn = out.switch_fn
    b_extra_fn = out.b_extra_fn
    engine = plan.engine
    # The handles every engine's result carries, set once, before the
    # checks below read them (add-probes-and-recorders 10.1): the builder
    # the name accessors resolve against, the preflight facts and circuit
    # plan (properties of the circuit a user reads off the result), and
    # which engine ran. Inline, not a helper: a call costs more bytecodes
    # than the three per-engine copies it replaced (test_simulate_overhead).
    res._builder = builder; res._preflight = plan.preflight
    res._run_plan = plan.circuit_plan; res.engine_used = engine
    voltage_sanity_factor = plan.voltage_sanity_factor
    on_impulse = plan.events.on_impulse
    # what the exact engine's section does not read is read after it (the
    # per-call overhead ratchet, test_simulate_overhead)
    if engine == "dsed":
        try:
            res.engine_route_reason = None
            # No switch_fn: the DSED dispatcher installs a Python
            # all-closed lambda, so a placeholder stands in for it.
            res.step_loop_python_callbacks = (
                _step_loop_python_callbacks(
                    switch_fn=(switch_fn if switch_fn is not None
                               else "default"),
                    b_extra_fn=b_extra_fn))
        except AttributeError:  # pragma: no cover
            pass
        _auto_check_voltage_sanity(res, builder,
                                    voltage_sanity_factor)
        _check_right_limit_voltage(res, builder, voltage_sanity_factor)
        # on_impulse on the exact engine (its dependent-state projections,
        # recorded after the run): 'error' refuses the run as pwl's kernel
        # does at the event, 'warn' warns.
        _recs = list(getattr(res, "reinit_records", None) or ())
        if _recs and on_impulse == "error" and _recs[0].kind == "start_projection":
            r0 = _recs[0]
            raise _unsupported(
                "dsed", "impulse",
                f"on_impulse='error': the given initial state is not a state of the start "
                f"mode: projecting it moves {', '.join(r0.states)} by up to "
                f"{r0.projection_gap:.6g} at t = {r0.t:g} and removes {r0.dW:.6g} J.")
        if _recs and on_impulse == "error":
            r0 = _recs[0]
            cut = r0.kind == "cut_set"
            dev = r0.devices[0] if r0.devices else ""
            raise _unsupported(
                "dsed", "impulse",
                f"on_impulse='error': at t = {r0.t:g} '{dev}' makes "
                f"{', '.join(r0.states)} dependent ("
                f"{'an inductor cut-set' if cut else 'a capacitor loop'}); "
                f"re-initialising them moves {r0.lambda_:.6g} "
                f"{'V*s' if cut else 'C'} and removes {r0.dW:.6g} J.",
                device=dev, kind=(_impulse_kind(builder, dev)
                                  if _planning.UNIFORM_ENGINE_RULES else ""))
        if on_impulse == "warn":
            _warn_impulses(res)
        if _recs:   # the energy check reads cut-set records only (no call per run without one)
            _warn_impulse_energy(res, builder, on_impulse)
        if plan.undriven is not None:
            _note_undriven(res, plan.undriven)
        return res
    step_observer = out.step_observer
    should_continue = out.should_continue
    cxx_chain = out.cxx_chain; _mmc_finalize = out.mmc_finalize
    d = plan.drive
    _mode_auto = plan.events.mode_auto; _route_reasons = plan.route_reasons
    _plan = d.control; closed_loops = d.closed_loops; progress = d.progress
    dt = plan.step.dt
    _step_observer_user = d.user_step_observer
    _b_extra_fn_user = d.user_b_extra_fn
    _closed_loops_user = d.user_closed_loops
    if engine == "trbdf2":
        res._switch_fn = switch_fn
        _stats = out.stats
        res._trbdf2_stats = _stats   # alias of res.stats for one release
        _set_run_info(res, "trbdf2", _stats)
        res.control_tick_counts = list(_stats["control_tick_counts"])
        res.control_tick_jitter_max = 0.0
        if plan.events.mode_selection in ("shadow", "lcp"):
            res.diagnostics = dict(res.mode_diagnostics)
        res.engine_route_reason = None
        if _mode_auto is not None:
            res.diagnostics = {**(getattr(res, "diagnostics", None) or {}),
                               "mode_selection_auto": _mode_auto}
        res.step_loop_python_callbacks = _step_loop_python_callbacks(
            switch_fn=switch_fn, b_extra_fn=b_extra_fn,
            # the loops' ticks are reported under closed_loops
            step_observer=step_observer,
            should_continue=should_continue,
            closed_loops=closed_loops or None)
        # The implausible-voltage detector is engine-independent
        # (it reads the trace, not the stepper) and this engine's
        # new all-OPEN default mask makes the inductor-open case it
        # exists for MORE likely, not less. Run it here too — the
        # pwl tail that normally does it is 500 lines below the
        # auto return.
        _auto_check_voltage_sanity(res, builder,
                                    voltage_sanity_factor)
        _trbdf2_warn_stats(res, builder, _stats, plan.engine_asked)
        if on_impulse == "warn":
            _warn_impulses(res)
        if getattr(res, "reinit_records", None):
            _warn_impulse_energy(res, builder, on_impulse)
        _save_control_state(_plan.graphs, res)
        if plan.undriven is not None:
            _note_undriven(res, plan.undriven)
        return res
    # Close the progress bar with a newline if we were in bar mode.
    if progress is True or (isinstance(progress, str)
                              and progress.lower() == "bar"):
        import sys as _sys
        _sys.stdout.write("\n")
        _sys.stdout.flush()
    # Phase-0 fix #9: the kernel no longer throws away a whole run
    # on diode event-iteration cycles/budget exhaustion — it records
    # breaches and continues. Surface them LOUDLY so the accepted
    # per-step diode-state error is never silent.
    _breaches = getattr(res, "event_iteration_breaches", None)
    if _breaches:
        _b0 = _breaches[0]
        _planning.emit("event_iterations",
            f"simulate(): diode event iteration failed to settle on "
            f"{len(_breaches)} of {len(res.times)} steps (first at "
            f"t={_b0.t:.6g}, "
            f"{'mask cycle' if _b0.cycle_detected else 'budget hit'}). "
            "The solver kept the last consistent solve each time and "
            "continued; waveforms near those instants carry a one-"
            "flip diode-state error. Inspect "
            "result.event_iteration_breaches, reduce dt, or pass "
            "strict_event_iterations=True to restore the old hard "
            "failure.",
            stacklevel=3)

    try:
        # When the caller said 'auto' and did not get the variable-step
        # one, why. A router that cannot be interrogated is a router
        # that surprises people.
        _set_run_info(res, "pwl")
        res.diagnostics = dict(res.mode_diagnostics)
        if _mode_auto is not None:
            res.diagnostics["mode_selection_auto"] = _mode_auto
        res.engine_route_reason = (
            "; ".join(_route_reasons) if _route_reasons else None)
        res.step_loop_python_callbacks = _step_loop_python_callbacks(
            switch_fn=switch_fn, b_extra_fn=b_extra_fn,
            # the chain fast path runs the observer's C++ chain; the
            # kernel's Python tick sources are step-loop observers too
            step_observer=([f for f, _p in _plan._kernel_ticks]
                           or (None if cxx_chain is not None
                               else step_observer)),
            should_continue=should_continue,
            closed_loops=_closed_loops_user or None)
    except AttributeError:  # pragma: no cover
        pass
    try:
        # Per tick source, registration order; the largest lateness
        # of a tick on this grid (0 when every T_j is a multiple of dt).
        res.control_tick_counts, res.control_tick_jitter_max = \
            _plan.fixed_tick_counts(res)
    except AttributeError:  # pragma: no cover
        pass
    # Stash the (composed) switch_fn so `result.i(switch_name)` can
    # reconstruct switch-branch currents post-hoc by replaying the
    # mask schedule at each result time. ``switch_fn`` here is the
    # post-compose version (closed_loops + user) so it sees every
    # switch the result actually exercised.
    try:
        res._switch_fn = switch_fn
    except AttributeError:  # pragma: no cover
        pass

    # A post-solve inductor guard that FIRED replaced the solver's
    # answer with a number the caller configured. Reading that limit
    # off a plot as if it were current is the failure this warning
    # exists to prevent: on the drive these guards were written for,
    # the reported line current peaks at exactly 100.000 A because
    # the clamp is 100 A.
    # An inductor whose conduction path opens produces an unbounded
    # voltage in an idealized model, and Pulsim reports it finitely
    # and without comment — 2.9 MV on a 48 V circuit, `isfinite` true
    # throughout. The current guards cannot see it: they watch i_L,
    # which stays believable. Check the voltage against what the
    # circuit's own sources can account for.
    # ONE voltage check on every engine (task 6.2): the same function as
    # the trbdf2 / exact sections above, at the same frame depth, so the
    # warning names the same caller line. (Its try covers ONLY the kernel
    # call: under `-W error` the warning must still raise.)
    _auto_check_voltage_sanity(res, builder, voltage_sanity_factor, dt)

    # A retried step integrated its interval more finely than the
    # caller asked for. That is a change in ACCURACY, and the record
    # exists because they are entitled to know — which is worth
    # nothing if nobody says it out loud.
    _retries = list(getattr(res, "dt_retries", []) or [])
    if _retries:
        worst = max(d.halvings for d in _retries)
        first = min(_retries, key=lambda d: d.t)
        _planning.emit("dt_retries",
            f"simulate(): {len(_retries)} step(s) would not converge "
            f"at dt = {dt:g} and were re-taken at a smaller step "
            f"(down to dt/{1 << worst}), first at t = "
            f"{first.t:.6g} s. The sampling grid is unchanged — what "
            f"changed is that those intervals were integrated more "
            f"finely than you asked for. If it happens often, the "
            f"run is telling you dt is too coarse for this circuit. "
            f"Inspect result.dt_retries; pass max_dt_halvings=0 to "
            f"get the failure back instead.\n  First reason: "
            f"{first.reason[:200]}",
            stacklevel=3)

    _warn_newton_roundoff(res, "simulate()")
    _warn_resolution(builder, res, dt)
    _warn_unlocated_edges(res)
    if on_impulse == "warn":
        _warn_impulses(res)
    if getattr(res, "reinit_records", None):
        _warn_impulse_energy(res, builder, on_impulse, pwl=True)

    _guards = list(getattr(res, "inductor_guard_actions", []) or [])
    if _guards:
        lines = []
        for g in _guards:
            name = builder.graph.branch_name(g.branch_id) or \
                f"branch #{g.branch_id}"
            lines.append(
                f"  * {name}: the guard replaced the solver's "
                f"current on {g.total()} step(s), first at "
                f"t = {g.t_first:.6g} s. Peak raw solve "
                f"{g.worst_solved:.4g} A; limit reported "
                f"{g.reported_limit:.4g} A. A guard that stays "
                f"engaged over many steps is HOLDING the trajectory "
                f"there, not trimming an outlier.")
        _planning.emit("inductor_guard",
            "simulate(): a post-solve inductor guard replaced the "
            "solver's answer.\n" + "\n".join(lines) +
            "\n  These guards do not solve anything — they substitute "
            "a limit you configured for a current the solver "
            "computed, so what you plot for these inductors is the "
            "limit. Before trusting the trace, find out WHY the "
            "underlying current went there: re-run with the guard "
            "off and with a smaller dt. If the value is unchanged by "
            "dt, it is your model's own trajectory (an unbounded "
            "open-loop stage, a missing snubber, a missing inrush "
            "limiter), not solver noise — and clipping it is hiding "
            "a modelling result, not a numerical one. Inspect "
            "result.inductor_guard_actions.",
            stacklevel=3)

    # T2.2: auto-attach motor observer traces so
    # `res.signal('M1.omega')` works without manual wiring. We walk
    # the step_observer / b_extra_fn / closed_loops the user passed
    # in and any MotorObserverBundle gets `.attach_to_result(res)`.
    _auto_attach_motor_traces(
        res,
        step_observer=_step_observer_user,
        b_extra_fn=_b_extra_fn_user,
        closed_loops=_closed_loops_user,
        builder=builder,
    )
    # v2.0 Phase 3: fold the last step's charge transfer into the
    # Thevenin arms — the per-step observer only fires BEFORE
    # solves, so without this `arm.v_c` would be one step behind
    # the trace it was solved against.
    if _mmc_finalize is not None and len(res.states) > 0:
        _mmc_finalize(res.times[-1], res.states[-1])
    _save_control_state(_plan.graphs, res)
    if plan.undriven is not None:
        _note_undriven(res, plan.undriven)
    return res


def _impulse_kind(builder, dev):
    """The device kind an impulse refusal names (pwl / trbdf2: the kernel's
    `stored_kind_name`); '' when the record names a node, not a device."""
    try:
        return builder.pool.kind_of(builder.branch_id_of(dev)).name
    except IndexError:
        return ""


def _note_undriven(res, undriven):
    """simulate(undriven='open' | 'closed') applied: the one diagnostic,
    ``result.diagnostics['undriven']`` (the same keys on every engine)."""
    pol, names = undriven
    try:
        res.diagnostics = {**(getattr(res, "diagnostics", None) or {}),
                           "undriven": {"policy": pol, "switches": list(names)}}
    except AttributeError:  # pragma: no cover - a result without attributes
        pass


def _resume_tick_origins(resume_from, n: int) -> "list[float]":
    """The snapshot's per-source tick-grid origins when it has one per
    tick source of this run (the run that wrote it had the same
    controllers), else [] (each source's grid then starts at t_start)."""
    if resume_from is None or n == 0:
        return []
    origins = list(getattr(resume_from, "tick_origin", None) or [])
    return [float(o) for o in origins] if len(origins) == n else []


def _resume_tick_next_k(resume_from, n: int) -> "list[int]":
    """The snapshot's first unfired tick index per source (as
    _resume_tick_origins), else [] (the index is recomputed from t_start)."""
    if resume_from is None or n == 0:
        return []
    ks = list(getattr(resume_from, "tick_next_k", None) or [])
    return [int(k) for k in ks] if len(ks) == n else []


def _off_tick_grid(cxx, t_start: float, origins=()) -> bool:
    """A resumed graph whose rate groups do not all tick on origin +
    offset + k*period (what trbdf2's event queue schedules; origin is the
    snapshot's when every source shares one, else t_start): some group
    would leave its grid."""
    if not cxx.n_calls:
        return False
    origin = origins[0] if origins and len(set(origins)) == 1 else t_start
    n_groups = len(cxx.tick_counts())
    disc_groups = [gi for gi in range(1, n_groups) if float(cxx.group_period(gi)) > 0.0]
    for gi, due in zip(disc_groups, cxx.next_due_per_group()):
        period = float(cxx.group_period(gi))
        q = (float(due) - origin - float(cxx.group_offset(gi))) / period
        if abs(q - round(q)) > 1e-9 * max(1.0, abs(q)):
            return True
    return False


def _warn_newton_lm_floor(eng, n_lm) -> None:
    """Requested LM accepted solves at its floor (result.newton.lm_floor_accepts)."""
    _planning.emit("newton_lm_floor",
        f"{eng}: {n_lm} Levenberg-Marquardt Newton solve(s) were "
        f"accepted with the residual under tol_newton_res but the last "
        f"step not under tol_newton_dx: no damped step improved the "
        f"residual any further, or the plain finishing steps stalled at "
        f"round-off. A small residual alone does not bound the state on a "
        f"row a small conductance holds (1e-9 A into 1e-9 S is a volt). "
        f"Check result.newton.lm_floor_accepts; cross-check with "
        f"enable_newton_lm=False or on the other transient engine.",
        stacklevel=5)


def _warn_newton_roundoff(res, eng) -> None:
    """add-newton-roundoff-acceptance: say when a transient Newton
    solve was accepted at roundoff level instead of aborting."""
    n = int(getattr(res, "newton_roundoff_accepts", 0) or 0)
    if n > 0:
        _planning.emit("newton_roundoff",
            f"{eng}: {n} Newton solve(s) ran out of iterations with "
            f"||dx|| stagnated at roundoff and were accepted: every "
            f"row's residual is within "
            f"{res.newton_roundoff_omega_max:.2g} of the magnitudes it "
            f"sums (at most 8 eps; worst at MNA row "
            f"{res.newton_roundoff_row}, measured against the "
            f"magnitudes at the solve's start state). Each would "
            f"otherwise have aborted at its iteration budget; the "
            f"state kept is the iterate whose residual was checked. "
            f"It is not a loosened tol_newton_dx, and it does not "
            f"validate the state itself: a run that starts from a "
            f"wrong state can be accepted at roundoff all the way. "
            f"More than 130 consecutive accepts abort the run. Check "
            f"result.newton_roundoff_accepts.",
            stacklevel=4)
    try:   # (the common path's bytecodes are ratcheted: test_simulate_overhead)
        n_lm = res.newton.lm_floor_accepts
    except AttributeError:   # a test's stand-in result
        n_lm = 0
    if n_lm:
        _warn_newton_lm_floor(eng, n_lm)


def _warn_right_limit_fallbacks(res) -> None:
    """Restart rule: event rows whose value just after the event is missing
    (res.n_right_limit_fallbacks; DIAG 2026-12-18c rows 14, 21). The counter
    also counts located turn-offs solved through g_off, whose row IS stored
    (every diode half-wave rectifier has them): silent when every switch change
    has a row. store_every > 1 stores no event rows: there it warns on the counted
    rows that need a word (counters["right_limit_solved"] are those that do not: the
    stored ones, and a re-initialisation with no switch change, whose record holds the
    jump: a half-wave rectifier with V_f = 0.7 and a plain RC charged by its source at
    the start stay silent; the island below, 1 fallback and none stored, warns).
    An inner event (a source edge or corner inside a step) whose right limit
    failed keeps a NaN row in res.inner_events: named too (review 2026-12-18,
    a pulse edge beside a floating capacitor island, no switch in the circuit)."""
    n = res.n_right_limit_fallbacks
    import numpy as _np
    miss, nan_ie = None, []
    if res.store_every != 1:
        # No event rows to check: the kernel counts the counted rows that ARE stored
        # (a located diode turn-off: the V_f = 0.7 rectifier, 1 of 1; the row of a
        # source closing onto an uncharged capacitor: a plain RC, 1 of 1); the rest
        # are due rows that are missing (the island: 1 fallback, 0 stored).
        n -= getattr(res, "counters", {}).get("right_limit_solved", 0)
        if n <= 0:
            return
    else:
        try:   # missing rows: switch changes with neither a stored right limit nor an inner event
            t = _np.asarray(res.times, dtype=float)
            ss = _np.asarray(res.switch_states)
            rl = set(_np.asarray(res.right_limit_index if res.right_limit_index
                                 is not None else [], dtype=int).tolist())
            ie = res.inner_events
            it = _np.asarray(ie["times"] if ie else [], dtype=float)
            # k = 0 (the start's settle) is excluded: it is not one of the counted events
            miss = [t[k] for k in _np.flatnonzero(_np.any(ss[1:] != ss[:-1], axis=1))
                    if k and k not in rl and not _np.any((it > t[k]) & (it <= t[k + 1]))]
            # inner events whose right limit is missing (NaN right states)
            nan_ie = (it[_np.any(_np.isnan(_np.asarray(ie["right_states"], dtype=float)), axis=1)]
                      .tolist() if it.size else [])
        except (AttributeError, TypeError, ValueError, IndexError, KeyError):  # a diagnostic never breaks a run
            miss, nan_ie = None, []
    if miss == [] and not nan_ie:
        return
    # the counter has no instants: name the switch changes without a stored row, a
    # superset of the fallbacks (an event where nothing jumps stores no row either)
    where = (" Where to look: store_every > 1 stores no event rows, so the instants are "
             "not known; rerun with store_every=1 to name them." if res.store_every != 1
             else "" if not miss else
             f" Where to look: {len(miss)} switch change(s) have no stored event row, "
             "first at t = " + ", ".join(f"{x:.6g}" for x in miss[:5])
             + (", ..." if len(miss) > 5 else "") + " s.")
    if nan_ie:
        where += (f" {len(nan_ie)} inner event(s) (a source edge or corner inside a step) "
                  "have no right limit (NaN rows in res.inner_events), first at t = "
                  + ", ".join(f"{x:.6g}" for x in nan_ie[:5])
                  + (", ..." if len(nan_ie) > 5 else "") + " s.")
        where = where if where.startswith(" Where") else " Where to look:" + where
    _planning.emit("right_limit_fallbacks",
        f"simulate(): {n} event right limit(s) could not be computed "
        f"(res.n_right_limit_fallbacks): the solve for the value just after the "
        f"event failed or its diode mode did not hold, so the event row is "
        f"missing.{where} Distrust the event-row values at those instants and "
        f"readings built from them (pulsim.with_event_limits(res), peaks, the "
        f"voltage check): there the value shown is the next stored sample, which "
        f"can miss the spike or jump. A floating capacitor island (tie it to "
        f"ground) and a cut inductor current at a Newton diode's node are known "
        f"causes; cross-check with engine='dsed' or a smaller dt.",
        stacklevel=5)


def _set_run_info(res, engine: str, stats=None) -> None:
    """Fill ``res.grid`` / ``res.stats`` (add-probes-and-recorders D3)
    from what the engine reports; counters it does not report stay 0."""
    nw = res.newton
    d = {"n_solves": int(nw.solves), "n_factorizations": int(nw.factorizations),
         "n_newton_iterations": int(nw.iterations)}
    grid = GridKind.Uniform
    if engine == "trbdf2":
        grid = GridKind.Accepted
        st = stats or {}
        for k in ("n_accept", "n_reject", "n_solves", "n_gate_events",
                  "n_ctrl_ticks", "n_newton_retries", "n_newton_start_retries",
                  "n_forced_accepts",
                  "n_chatter_breaks", "n_gate_undersampled",
                  "gate_pulse_min", "gate_sample_spacing_max"):
            if k in st:
                d[k] = st[k]
        d["n_steps"] = int(st.get("n_accept", 0))
        d["n_state_events"] = int(st.get("n_diode_events", 0))
    res._set_run_info(engine, grid, d)


def _trbdf2_warn_stats(res, builder, stats, engine_asked) -> None:
    """The variable-step engine's own confessions, from its stats and
    its switch-state record. Each one names what the engine could not
    guarantee and how to cross-check it."""
    eng = f"simulate(engine={engine_asked!r})"
    # reads the `stats` argument (in simulate() the same numbers as
    # res.stats): tests drive the confessions with edited dicts
    def _st(k):
        return stats.get(k, 0)
    _warn_newton_roundoff(res, eng)
    if _st("n_forced_accepts") > 0:
        _planning.emit("trbdf2_stats",
            f"{eng}: "
            f"{_st('n_forced_accepts')} step(s) were "
            "accepted with the error estimate above tolerance "
            "because h had already reached its floor (usually "
            "the sliver between two events). The trace is "
            "still finite, but those steps carry more error "
            "than rtol promises — inspect "
            "result._trbdf2_stats and the event times if the "
            "waveform matters there.",
            stacklevel=4)
    # Threshold 3: a single boundary graze at startup is normal
    # (measured 1 on the hysteresis-banded flyback); a sliding model
    # produces them every few cycles (8 in 0.1 s on a V_th = 0 bridge
    # behind 0.1 ohm).
    if _st("n_chatter_breaks") > 3:
        _planning.emit("trbdf2_stats",
            f"{eng}: a diode rode its "
            f"conduction boundary on "
            f"{_st('n_chatter_breaks')} step(s): its "
            "current sat at zero while the engine decided its "
            "state (a SLIDING-MODE model; the usual cause is an "
            "ideal V_th=0 diode at a zero-current commutation, "
            "e.g. in DCM). This engine AVERAGES the slide. That "
            "average was correct to 0.1 mV on a flyback at the "
            "default rtol, but a tightened rtol can bias it by "
            "~0.5 %. Cross-check with a dt (engine='pwl'), or give "
            "the diode a V_th above its V_f (V_th - V_f IS the "
            "hysteresis band).",
            stacklevel=4)
    # A gate pulse landed although narrower than the switch_fn
    # sampling used while it was open (or before that bit's first
    # edge): it was found by luck, so pulses that narrow may have been
    # stepped over before its width was known (the step is capped at
    # twice the gate's recent pulses while it keeps toggling). A one-shot pulse that
    # no sample hit is not counted: nothing saw it.
    if _st("n_gate_undersampled") > 0:
        w = float(_st("gate_pulse_min"))
        sp = float(_st("gate_sample_spacing_max"))
        _planning.emit("trbdf2_stats",
            f"{eng}: switch_fn produced a gate pulse of {w:.3g} s, "
            "narrower than the spacing at which the engine had been "
            f"sampling that gate (at most {sp:.3g} s), so pulses that "
            "narrow may have been stepped over before then (this "
            "engine sees a Python switch_fn only where it calls it). "
            "Pass dt=<at most 4x the narrowest "
            "pulse> as the step ceiling (engine='trbdf2'), drive the "
            "gates with p.NativePwm2Switch, whose edges the engine "
            "computes, or use engine='pwl' with a dt on the PWM grid.",
            stacklevel=4)
    # The zero-time probe needed a longer step to factor: some subnet
    # reaches the rest of the circuit only through switches and diodes,
    # so while they are OFF its common mode is set by g_off alone. The
    # E3 reproducer (bridge, floating 470 uF DC side) still answers
    # right (321.851 V vs 321.852 V on dt = 1e-6), but its variants do
    # not: 10 mF across the rails read 323.94 V vs 324.51 V, and a
    # 1 mH DC choke put a 76.7 kV common-mode sample on dn.
    pf = float(stats.get("probe_floor_used", 0.0) or 0.0)
    subnets = None
    if pf > 0.0:
        subnets = _floating_subnets(builder)
        where = ("node(s) " + "; ".join(", ".join(sn) for sn in subnets)
                 if subnets else "some subnet")
        _planning.emit("trbdf2_stats",
            f"{eng}: {where} reach the rest of the circuit only "
            "through switches/diodes, so while those are OFF the "
            "subnet's common-mode voltage is set by their g_off alone "
            "and the zero-time diode probe could not factor it at its "
            f"default step (it used {pf:.3g} s). The differential "
            "answer is usually right, but this engine resolves that "
            "common mode less robustly than engine='pwl'. Tie the "
            "subnet to ground (ground a rail, e.g. dc_neg, or add a "
            "resistor to gnd) or cross-check with engine='pwl' and a "
            "fixed dt.",
            stacklevel=4)
    # A diode held in a state its own commutation rule forbids is a
    # commutation the engine missed: every switched branch after it is
    # suspect. The record says so per sample (the same check res.i
    # runs); say it HERE, where the run is, naming the diodes.
    try:
        has_pwl_diode = any(c.get("kind") == "diode"
                            for c in builder.components())
    except AttributeError:  # pragma: no cover — duck-typed builders
        has_pwl_diode = False
    if has_pwl_diode and getattr(res, "switch_states", None) is not None:
        from . import _diode_state
        bad = [tr for tr in _diode_state.diode_state_traces(
                   builder, res).values() if tr.n_rule_violations]
        if bad:
            first = min(tr.violation_t_range[0] for tr in bad)
            names = ", ".join(
                f"{tr.name!r} ({tr.n_rule_violations} samples, by up to "
                f"{tr.max_violation_V:.3g} V)" for tr in bad)
            if subnets is None:
                subnets = _floating_subnets(builder)
            # A floating DC choke: dq/dn swung to 76.7 kV common mode
            # with no probe floor learned, so name the subnet here too.
            hint = ("" if not subnets else
                    " Node(s) " + "; ".join(", ".join(sn) for sn in subnets)
                    + " reach the rest of the circuit only through "
                    "switches/diodes; grounding one of them (a DC rail) "
                    "removed this on a floating-rail bridge with a DC "
                    "choke.")
            _planning.emit("trbdf2_stats",
                f"{eng}: the variable-step engine held diode(s) {names} "
                f"in a state their commutation rule forbids, from "
                f"t = {first:.6g} s: a missed commutation, so every "
                "switched branch from there on is suspect. Rerun with "
                "engine='pwl' and a fixed dt and compare (res.i of each "
                "diode says which samples)." + hint,
                RuntimeWarning, stacklevel=4)


def _held_diodes(builder, res) -> list:
    """(name, its node indices) of each event diode the record holds against its
    commutation rule ([] if none)."""
    try:
        from . import _diode_state
        return [(tr.name, {br["from_"], br["to"]} - {-1})
                for tr in _diode_state.diode_state_traces(builder, res).values()
                if tr.n_rule_violations
                for br in (builder.graph.branches[builder.branch_id_of(tr.name)],)]
    except (AttributeError, TypeError, ValueError, IndexError, KeyError, RuntimeError):  # a diagnostic never breaks a run
        return []


def _floating_subnets(builder) -> list:
    """Node-name groups that reach ground only through switch
    branches (switches, diodes, body diodes) and hold a capacitor or
    inductor: union-find over every other branch except current
    sources, which carry no voltage reference. A group with no stored
    energy is left out: the node between two series switches, or an
    ideal transformer's primary (no graph branch of its own), is not a
    floating rail. Best effort: [] when the builder cannot be read."""
    try:
        g = builder.graph
        branches = list(g.branches)
        comps = builder.components()
        current_src = {c.get("branch_id") for c in comps
                       if "current_source" in str(c.get("kind", ""))}
        storage = {nd for c in comps
                   if c.get("kind") in ("capacitor", "inductor")
                   for nd in c.get("nodes", ()) if nd >= 0}
        n = int(g.num_nodes)
    except (AttributeError, TypeError):  # pragma: no cover
        return []
    parent = list(range(n + 1))       # slot n = ground

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def slot(node):
        return n if node < 0 else node

    for br in branches:
        kind = getattr(br["kind"], "name", str(br["kind"]))
        if kind.endswith("Switch") or br["id"] in current_src:
            continue
        ra, rb = find(slot(br["from_"])), find(slot(br["to"]))
        if ra != rb:
            parent[ra] = rb
    gnd = find(n)
    groups: dict = {}
    for i in range(n):
        r = find(i)
        if r != gnd:
            groups.setdefault(r, []).append(i)
    return sorted([g.node_name(i) or f"#{i}" for i in grp]
                  for grp in groups.values() if storage.intersection(grp))


def _inductor_only_nodes(builder) -> list:
    """Names of nodes whose only non-switch branches are inductors: while
    every switch/diode on them is OFF, their voltage is set by g_off alone
    (an L*g_off mode). Best effort: [] when the builder cannot be read."""
    try:
        g = builder.graph
        comps = builder.components()
    except AttributeError:  # pragma: no cover
        return []
    kinds: dict = {}
    for c in comps:
        k = str(c.get("kind", ""))
        if k in ("switch", "diode") or k.endswith("switch"):
            continue
        for nd in c.get("nodes", ()):
            if nd >= 0:
                kinds.setdefault(nd, set()).add(k)
    return [g.node_name(nd) or f"#{nd}" for nd, ks in sorted(kinds.items())
            if ks == {"inductor"}]


class _Blocker(str):
    """A `_trbdf2_blockers` reason; `.feature` is the keyword name."""

    feature = ""


def _trbdf2_blockers(builder, *, dt, step_observer, closed_loops,
                     on_cache=None,
                      controller_period, live_stream, progress,
                      start_from_dc_op, strict_event_iterations,
                      max_dt_halvings, store_every, mmc_arms,
                      enable_substep_state_correction,
                      inductor_freeze_di_max, inductor_abs_clamp,
                      switch_fn, discontinuity_restart=None,
                      resolution_diagnostics=None, opt_values=None,
                      undriven=None):
    """Why the variable-step engine cannot serve this run.

    Returns a list of human-readable reasons — empty means it can.
    `engine='auto'` routes on this: no blockers → TR-BDF2, else the
    fixed-step engine, so a script written for `simulate(b, t_end,
    dt=...)` keeps working while a dt-less one gets the variable
    engine whenever the circuit qualifies. `engine='trbdf2'` uses
    the same list to REFUSE, which is what a caller who explicitly
    asked for it wants to know.
    """
    why = []

    def _blk(feature, text):
        # A route reason that also names the keyword behind it, so the
        # explicit-engine refusal can say which feature it refuses.
        r = _Blocker(text)
        r.feature = feature
        return r
    # No device-kind blockers remain. Every nonlinear device is
        # served on the variable-step engine now: the diodes /
    # MOSFETs / IGBTs were always fine (each stage is a Newton solve
    # on the same companion, and their re-stamp carries no dt), and
    # the five that carry STATE — Coss, Lauritzen diode, IGBT tail,
    # MNA-native PMSM, saturable inductor — each have a derived BDF2
    # second stage keyed off `pwl/trbdf2_stage.hpp`.
    #
    # The saturable inductor was the last to go, and it needed more
    # than wiring. Its stamp advanced the flux as L(i_new)·Δi — a
    # right-endpoint rectangle rule for λ_new − λ_n, which is O(h)
    # in the residual and would have dragged the second-order stage
    # down to first order. It also rectifies: a zero-mean source was
    # driving the DC current from 63.6 A to 145.5 A over 400 cycles.
    # Putting λ(i) in the stamp fixed both. (A BDF2 stage in the old
    # L_eff·Δi form does exist — stage 1's own relation folds λ_γ
    # into one history scalar — it is simply first order. λ is what
    # makes the stage worth having, not what makes it possible.)
    #
    # The device scan used to live in a try/except wrapped around a
    # `BranchKind` import. With the scan gone the import was dead,
    # and `on_cache` — which has nothing to do with device kinds —
    # was still inside that guard: an import failure would have
    # dropped a real blocker in silence. It is a plain check now.
    # The fixed-step-only keywords: the rows of the option x engine table
    # (sim::kRunOptionTable) that pwl honours and trbdf2 does not.
    # simulate() passes its `_opt_values` (same values; no second dict).
    for n in _ro.refused(_ro.TRBDF2_ROUTE, opt_values if opt_values is not None else {
            "start_from_dc_op": start_from_dc_op,
            "strict_event_iterations": strict_event_iterations,
            "max_dt_halvings": max_dt_halvings, "store_every": store_every,
            "enable_substep_state_correction":
                enable_substep_state_correction,
            "discontinuity_restart": discontinuity_restart,
            "resolution_diagnostics": resolution_diagnostics,
            "inductor_freeze_di_max": inductor_freeze_di_max,
            "inductor_abs_clamp": inductor_abs_clamp, "progress": progress,
            "live_stream": live_stream, "mmc_arms": mmc_arms,
            "on_cache": on_cache}):
        why.append(_blk(n, _ro.why(n)))
    # each alone is served; the pair is not (Simulation::set_live_ring)
    if live_stream is not None and (store_every or 1) > 1:
        why.append(_blk("live_stream",
            "store_every>1 with live_stream: the variable-step engine picks "
            "the decimated rows after the run, so it cannot stream them live"))
    # A routing preference, not a capability: trbdf2 lands a C block's
    # ticks when asked by name (task 9.3), 'auto' keeps them on pwl.
    if _c_blocks_of(builder):
        why.append(_blk("c_blocks", _ro.why("c_blocks")))
    # Every controller needs its OWN cadence here — there is no grid
    # to ride (the same split `_compose_control` makes: a source with
    # no period runs every step, which only the fixed engine has).
    if step_observer is not None and controller_period is None \
            and getattr(step_observer, "period", None) is None \
            and not getattr(step_observer, "_rate_ticks", None) \
            and not getattr(step_observer, "_has_continuous", False):
        why.append(_blk("step_observer",
            "a step_observer with no cadence: no grid to ride (pass "
            "controller_period=<T_ctrl>, or use a ClosedLoop, "
            "which carries its own)"))
    if closed_loops and any(
            not float(getattr(_cl, "period", 0.0) or 0.0) > 0.0
            and not getattr(getattr(_cl, "step_observer", None),
                            "_has_continuous", False)
            for _cl in closed_loops):
        why.append(_blk("closed_loops", "closed_loops whose handles carry no period"))
    if switch_fn is None and not closed_loops and undriven is None \
            and not _c_block_drives_switches(builder):
        # (A ClosedLoop brings its own switch_fn, and a C block with
        # gate / duty wires its own gates, so the circuit is
        # driven even when the caller passed none. An undriven= policy
        # that applied, `undriven`, is the same on both engines.)
        # The two engines disagree on what an undriven controlled
        # switch means (fixed: all-CLOSED + warning, the v1 legacy;
        # variable: all-OPEN). Route to the one whose answer the
        # caller's script was written against; flipping the legacy
        # default is its own breaking change.
        try:
            _, _nd, _ctl = _switch_census(builder.graph,
                                           builder.pool)
        except (AttributeError, TypeError):  # test doubles w/o pool
            _ctl = []
        if _ctl:
            why.append(_blk("switch_fn",
                f"{len(_ctl)} controlled switch(es) with no "
                "switch_fn (the two engines' undriven-switch "
                "defaults differ)"))
    del dt
    return why


def _name_weak_group(exc, builder):
    """A pwl / trbdf2 abort (a factor singular, a step at h_min) on a mask
    the run recorded with a weakly tied node group: the abort's message
    names the group, as the post-run refusal does (fix-weakly-tied-floating-
    group; ratio 1e17: 'pivot there fell to ~0' / 'h already at h_min')."""
    if getattr(exc, "partial", None) is None or "node group {" in str(exc):
        return
    try:
        w = _pulsim_module._find_weak_group(builder.graph, builder.pool, exc.partial)
    except (AttributeError, TypeError):  # pragma: no cover — defensive
        return
    import sys as _sys
    # only a group below round-off (the post-run refusal's bound) can be the cause (review F3)
    if w is None or _sys.float_info.epsilon * w["ratio"] < 1.0:
        return
    exc.args = (f"{exc}. Likely cause: {w['text']}, below the round-off of its own "
                f"conductances (eps * ratio = {_sys.float_info.epsilon * w['ratio']:.2g}). Raise g_off "
                f"or lower g_on (the ties' and the group's conductances), or tie the group to "
                f"ground through a resistor.",) + tuple(exc.args[1:])


def _report_weak_group(w, res):
    """fix-weakly-tied-floating-group: a node group joined by g_int and tied
    to the rest only by g_b (the sum of its ties) has its common potential
    formed as a difference of g_int-sized terms, so every engine returns it
    off by about eps * g_int / g_b of the tie voltages (measured 0.03 to 1.1
    times that on dsed, pwl and trbdf2). At eps * ratio >= 1 the potential
    is below round-off: the run is refused (pwl returned 1e104 V there).
    Above the default relative tolerance it is warned. `w` is the group
    _find_weak_group found; the caller holds the no-group fast path (the
    call here cost the bytecode ceiling of test_simulate_overhead)."""
    _k = _pulsim_module
    import sys as _sys
    err = _sys.float_info.epsilon * w["ratio"]
    eng = getattr(res, "engine_used", None) or "simulate()"
    fix = ("Raise g_off or lower g_on (the ties' and the group's conductances), or tie "
           "the group to ground through a resistor")
    if err >= 1.0:
        e = _k.SingularError(
            f"simulate(engine='{eng}'): {w['text']}, so its potential is fixed only by "
            f"conductances below the round-off of its own (eps * ratio = {err:.2g} >= 1); "
            f"no solve can resolve it and the run's values there are not a result. {fix}.")
        e.partial, e.t_failed = res, None   # ConvergenceError's fields (errors.py)
        raise e
    exact = eng == "dsed"
    tol = _ro.DEFAULTS["rtol_exact" if exact else "rtol_variable"]
    if err > tol:
        _planning.emit("weak_group",
            f"simulate(engine='{eng}'): {w['text']}: its potential is solved to about "
            f"eps * ratio = {err:.2g} of the tie voltages, worse than {tol:g}, the default "
            f"relative tolerance of the {'exact' if exact else 'variable-step'} engine. "
            f"{fix}, if that group's voltage matters.",
            stacklevel=5)


def _auto_check_voltage_sanity(res, builder, factor, dt=None):
    """Run the implausible-voltage detector on any result: the ONE check,
    called from `_finalize` for pwl, trbdf2 and the exact engine
    (add-kernel-simulation-object task 6.2). With ``dt`` (the fixed engine,
    whose restart rule turns the spike into an impulse record) the records
    are read too: `_warn_impulse_voltage`. The try covers ONLY the
    kernel call: wrapping the warn() too meant that under `-W error` the
    detector produced no signal at all.

    Extracted so `engine='auto'` gets the same guard the pwl tail
    applies: the detector reads the recorded trace, not the
    stepper, so it is engine-independent — and the variable-step
    engine's all-OPEN default gate mask makes the inductor-open
    case it exists for (2.9 MV on a 48 V circuit, isfinite
    throughout) MORE likely, not less.

    Also says, once per island, which floating capacitor island the
    engine's common-mode correction found and did not correct
    (res.floating_island_notes, set at the run's setup).
    """
    notes = getattr(res, "floating_island_notes", None)
    if notes:
        for note in dict.fromkeys(notes):
            _planning.emit("floating_island", "simulate(): " + note, stacklevel=4)
    try:
        w = _pulsim_module._find_weak_group(builder.graph, builder.pool, res)
    except (AttributeError, TypeError):  # pragma: no cover — test doubles w/o pool
        w = None
    if w is not None:
        _report_weak_group(w, res)
    # written for the fewest bytecodes on the native no-finding path (the
    # ceiling of test_simulate_overhead): no locals, no isinstance
    try:
        f = (_ro.DEFAULTS["voltage_sanity_factor"] if factor is None
             else float(factor))
        try:
            volt = _pulsim_module.find_implausible_voltage(
                builder.graph, builder.pool, res, f)
        except TypeError:   # the dsed result: full-MNA samples as arrays
            import numpy as _np
            volt = _pulsim_module.find_implausible_voltage(
                builder.graph, builder.pool,
                list(_np.asarray(res.times, dtype=float)),
                _np.asarray(res.states, dtype=float), f)
    except (AttributeError, TypeError, IndexError, ValueError, RuntimeError):  # pragma: no cover — never break a good run (no refusal is raised in here)
        return
    if dt and volt is not None and volt.node < 0 and res.reinit_records:
        return _warn_impulse_voltage(res, builder, f, dt)
    if volt is not None and volt.node >= 0:
        res._implausible_voltage = volt
        msg = _pulsim_module.describe_implausible_voltage(builder.graph, builder.pool, volt)
        nb = (getattr(res, "_trbdf2_stats", None) or {}).get("n_chatter_breaks", 0)
        cut = msg.find(" Nothing in the solver is wrong")
        if nb and cut >= 0:   # the engine's own decision can be the cause (known-limitations)
            msg = msg[:cut] + (
                f" On engine='trbdf2' these rows can be the engine's error instead: the run "
                f"broke {nb} diode chatter(s) by deciding a diode from a step's end, and a "
                "node held only by inductors (a load star) can store a step's round-off "
                "times 2L/h at the femtosecond steps around such a decision, while the "
                "inductor currents stay close. Check that instant on engine='dsed' or with "
                "integrator='esdirk43' (docs/known-limitations.md, 'A phase current "
                "crossing zero inside a dead band').")
        elif cut >= 0 and (held := _held_diodes(builder, res)):
            # row 38: D1 held OFF across a source corner was the opened path (-i_L/g_off)
            msg = _with_held_diodes(msg, cut, held, volt.node, dt)
        _planning.emit("implausible_voltage", "simulate(): " + msg, stacklevel=4)


def _with_held_diodes(msg, cut, held, node, dt):
    """The implausible-voltage text when the record holds diode(s) against their
    rule: a cause only for a diode on the flagged node; the cross-check is one
    independent of the run's engine (dt: the fixed engine). Out of line: inlined,
    it pushed _auto_check_voltage_sanity's jumps past one byte (+2 bytecodes a run)."""
    at = ", ".join(repr(nm) for nm, ends in held if node in ends)
    check = ("engine='dsed' (a linear-switched circuit) or a smaller dt" if dt
             else "engine='pwl' and a fixed dt")
    if at:
        return msg[:cut] + (
            f" Here the run also held diode(s) {at}, on this node, in a "
            "state their commutation rule forbids: an OFF diode is the path such a "
            "voltage opens, so the engine's missed commutation, not the circuit, can "
            f"be the cause. Cross-check with {check}.")
    return msg + (" The run also held a diode against its commutation rule ("
                  + ", ".join(repr(nm) for nm, _ in held) + "), not on this node; "
                  f"that is not shown to be the cause here. Cross-check with {check}.")


def _warn_impulse_voltage(res, builder, f, dt):
    """Under the restart rule an inductor current cut in an instant is an
    impulse RECORD (``res.reinit_records``), not a stored megavolt: the
    largest record is judged as the spike one step would have held,
    |lambda| / dt across the device that cut the current (at the node it
    shares with the inductor) — by the same detector, so the factor, the
    source scale and its refusals to judge are the stored trace's."""
    import numpy as _np
    _k = _pulsim_module
    cuts = [r for r in res.reinit_records if r.kind == "cut_set" and r.devices]
    if not cuts:
        return
    r = max(cuts, key=lambda q: abs(q.lambda_))
    try:
        ends = [{br["from_"], br["to"]} - {-1} for br in (
            builder.graph.branches[builder.branch_id_of(n)]
            for n in (r.devices[0], *r.states[:1]))]
    except IndexError:  # the record names a node, not a device
        return
    row = _np.zeros((1, len(builder.graph.nodes)))
    row[0, sorted(ends[0] & ends[-1] or ends[0])] = abs(r.lambda_) / float(dt)
    volt = _k.find_implausible_voltage(builder.graph, builder.pool, [float(r.t)], row, f)
    if volt.node < 0:
        return
    res._implausible_voltage = volt
    _planning.emit("implausible_voltage",
        f"simulate(): '{r.devices[0]}' cut the current of "
        f"{', '.join(repr(n) for n in r.states)} in an instant ({len(cuts)} time(s); "
        f"largest at t = {r.t:.6g} s: an impulse of {abs(r.lambda_):.4g} V*s, "
        f"{r.dW:.4g} J removed, see res.reinit_records). Over one step of "
        f"{float(dt):g} s that is: "
        + _k.describe_implausible_voltage(builder.graph, builder.pool, volt),
        stacklevel=4)


def _check_right_limit_voltage(res, builder, factor):
    """The exact engine's right limits at its events, stored apart from the
    samples: an inductor current cut into g_off is a spike there and nowhere
    else (release finding F-5-10: v_sw = i_L / g_off = 2.4e9 V at the right
    limit, 48 V sampled). Same detector and warning as the samples' check."""
    rl = getattr(res, "right_limit_index", None)
    if getattr(res, "_implausible_voltage", None) is not None or rl is None or not len(rl):
        return
    try:
        import numpy as _np
        _k = _pulsim_module
        f = (_ro.DEFAULTS["voltage_sanity_factor"] if factor is None
             else float(factor))
        volt = _k.find_implausible_voltage(
            builder.graph, builder.pool,
            list(_np.asarray(res.times, dtype=float)[_np.asarray(rl, dtype=int)]),
            _np.asarray(res.right_limit_states, dtype=float), f)
    except (AttributeError, TypeError, IndexError, ValueError, RuntimeError):  # pragma: no cover — never break a good run (no refusal is raised in here)
        return
    if volt is not None and volt.node >= 0:
        res._implausible_voltage = volt
        _planning.emit("implausible_voltage",
            "simulate(): " + _k.describe_implausible_voltage(
                builder.graph, builder.pool, volt),
            stacklevel=4)


def _attach_native_machine_traces(result, builder) -> None:
    """Traces for `add_pmsm_mna` machines: `<name>.t/omega/theta/T_em/
    i_d/i_q`, with i_d/i_q by the FOC chain's amplitude-invariant
    Clarke–Park (d on the PM flux, q leading) and T_em from the same
    co-energy law the stamp uses. `add_induction_machine_mna` machines
    get `<name>.t/omega/T_em/psi_ra/psi_rb`."""
    import numpy as _np
    if builder is None:
        return
    pool = getattr(builder, "pool", None)
    machines = getattr(pool, "pmsm_mna_machines", None)
    if machines is None:
        return
    machines = machines()
    inductions = pool.induction_machines() if hasattr(
        pool, "induction_machines") else []
    if not machines and not inductions:
        return
    states = _np.asarray(result.states, dtype=float)
    times = _np.asarray(result.times, dtype=float)
    if states.ndim != 2 or states.shape[0] != times.shape[0]:
        return
    traces = getattr(result, "_motor_traces", None)
    if traces is None:
        traces = {}
        result._motor_traces = traces
    graph = builder.graph

    def node(k):  # a node tied to ground has index -1: read zeros, not the last column
        k = int(k)
        return states[:, k] if k >= 0 else _np.zeros(len(states))

    for m in machines:
        bids = [int(b) for b in m["branch_ids"]]
        name = builder.name_of(bids[0])
        if name.endswith("_a"):
            name = name[:-2]
        pp = float(m["params"]["pole_pairs"])
        psi = float(m["params"]["psi_pm"])
        L_d = float(m["params"]["L_d"])
        L_q = float(m["params"]["L_q"])
        omega = node(m["omega_node"])
        theta = node(m["theta_node"])
        cur = [states[:, int(pool.branch_var_id_for_inductor(b, graph))]
               for b in bids]
        i_a, i_b, i_c = cur
        th_e = pp * theta
        # Amplitude-invariant Clarke (i_a + i_b + i_c = 0 by KCL at the
        # star point) and the chain's Park matrix.
        i_alpha = i_a
        i_beta = (i_b - i_c) / _np.sqrt(3.0)
        c, sn = _np.cos(th_e), _np.sin(th_e)
        i_d = i_alpha * c + i_beta * sn
        i_q = -i_alpha * sn + i_beta * c
        # dq torque, identical to the abc co-energy expression.
        t_em = 1.5 * pp * (psi * i_q + (L_d - L_q) * i_d * i_q)
        harm = m["params"].get("harmonics") or []
        fmap = m["params"].get("flux_map")
        if fmap is not None:
            # (3/2)·pp·(λ_d·i_q − λ_q·i_d) from the map's own co-energy.
            lam = _np.array([fmap.evaluate(float(a), float(b))[1:3]
                             for a, b in zip(i_d, i_q)]).reshape(-1, 2)
            t_em = 1.5 * pp * (lam[:, 0] * i_q - lam[:, 1] * i_d)
        elif harm:
            # PM part from the series: pp·Σ_k dλ_pm,k/dθ_e·i_k (phases b, c
            # at θ_e ∓ 2π/3), plus the same reluctance term.
            t_em = 1.5 * pp * (L_d - L_q) * i_d * i_q
            for k, i_k in enumerate(cur):
                a = th_e + (0.0, -2.0 * _np.pi / 3.0, 2.0 * _np.pi / 3.0)[k]
                dl = sum(-h * ps * _np.sin(h * a + ph) for h, ps, ph in harm)
                t_em = t_em + pp * dl * i_k
        traces[f"{name}.t"] = times
        traces[f"{name}.omega"] = omega
        traces[f"{name}.theta"] = theta
        traces[f"{name}.T_em"] = t_em
        traces[f"{name}.i_d"] = i_d
        traces[f"{name}.i_q"] = i_q
    for m in inductions:
        bids = [int(b) for b in m["branch_ids"]]
        name = builder.name_of(bids[0])[:-2]
        pr = m["params"]
        k_r = pr["L_m"] / (pr["L_lr"] + pr["L_m"])
        i_a, i_b, i_c = (
            states[:, int(pool.branch_var_id_for_inductor(b, graph))]
            for b in bids)
        i_alpha = (2.0 * i_a - i_b - i_c) / 3.0
        i_beta = (i_b - i_c) / _np.sqrt(3.0)
        psi_a = node(m["rotor_nodes"][0])
        psi_b = node(m["rotor_nodes"][1])
        traces[f"{name}.t"] = times
        traces[f"{name}.omega"] = node(m["omega_node"])
        traces[f"{name}.T_em"] = 1.5 * pr["pole_pairs"] * k_r * (
            psi_a * i_beta - psi_b * i_alpha)
        traces[f"{name}.psi_ra"] = psi_a
        traces[f"{name}.psi_rb"] = psi_b


def _auto_attach_motor_traces(
    result,
    *,
    step_observer=None,
    b_extra_fn=None,
    builder=None,
    closed_loops=None,


) -> None:
    """Find every :class:`MotorObserverBundle` reachable from the
    caller's `simulate(...)` arguments and stash its traces on
    ``result._motor_traces``. Idempotent and exception-safe — a
    misbehaving custom step_observer must not break the post-sim
    result.
    """
    _Bundle = MotorObserverBundle  # (module level: simulate() pays per call)
    seen: set = set()

    def _visit(obj) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, _Bundle):
            try:
                obj.attach_to_result(result)
            except (AttributeError, TypeError):  # a result without attributes
                pass
            return
        # Composed observer (closed_loops path) — walks the inner
        # list we stash on the wrapper at compose time.
        for attr in ("_inner_observers", "_inner_bundles"):
            inner = getattr(obj, attr, None)
            if inner is None:
                continue
            try:
                for child in inner:
                    _visit(child)
            except TypeError:  # not iterable — skip
                pass

    _visit(step_observer)
    _visit(b_extra_fn)
    if closed_loops:
        try:
            for loop in closed_loops:
                _visit(loop)
                # The closed-loop wrapper itself bundles a
                # step_observer / switch_fn; visit those too.
                _visit(getattr(loop, "step_observer", None))
                _visit(getattr(loop, "switch_fn", None))
        except TypeError:  # not iterable
            pass

    # v2.0 Phase 4 C.3 — MNA-native machines have no observer; their
    # speed and angle are NODE voltages and their phase currents are
    # branch unknowns, so the traces are read straight from the state
    # vector and attached under the same names the observer path
    # uses, keeping `res.signal("M1.omega")` uniform across the two.
    try:
        _attach_native_machine_traces(result, builder)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError,
            RuntimeError):  # never break a finished result (it reads traces only)
        pass


# Note: SineVoltageSource (Layer 2 V11) is exposed as a
# CircuitBuilder method `add_sine_voltage_source`; there's
# no separate Python-side params class — pass v_dc,
# v_amplitude, frequency, phase as keyword args.

__version__ = "3.1.0"


def get_include() -> str:
    """Directory to pass as ``-I`` when compiling an external device model.

    It holds ``pulsim/xdev/pulsim_xdev.h``, the stable C header of the
    external device ABI (``#include <pulsim/xdev/pulsim_xdev.h>``); the
    wheel ships it, a source checkout finds it in ``core/include``.
    """
    import pathlib
    here = pathlib.Path(__file__).resolve().parent
    for d in (here / "include", here.parents[1] / "core" / "include"):
        if (d / "pulsim" / "xdev" / "pulsim_xdev.h").is_file():
            return str(d)
    raise FileNotFoundError("pulsim_xdev.h is not installed with this pulsim")


# ---------------------------------------------------------------------------
# Graceful failure for legacy v1 symbols
# ---------------------------------------------------------------------------
# v1 used to export ~150 symbols at the top level (Resistor, Circuit,
# Simulator, Preset, AdvancedOptions, codegen, fmu, parse_netlist, …).
# Code that references any of them now hits a NameError at attribute
# resolution. We override ``__getattr__`` (PEP 562) to give an actionable
# migration hint instead of the raw Python error.

_V1_SYMBOL_HINTS = {
    "Circuit":            "p.CircuitBuilder()",
    "RuntimeCircuit":     "p.CircuitBuilder()",
    "Simulator":          "p.simulate(b, t_end=..., dt=...)",
    "SimulationResult":   "p.SimulationResult (still exported)",
    "Resistor":           "b.add_resistor(name, from_node, to_node, R)",
    "Capacitor":          "b.add_capacitor(...)",
    "Inductor":           "b.add_inductor(...)",
    "VoltageSource":      "b.add_voltage_source(...)",
    "CurrentSource":      "b.add_current_source(...)",
    "Diode":              "b.add_diode(name, anode, cathode, g_on, g_off, V_th, V_f)",
    "MOSFET":             "b.add_mosfet_with_body_diode(...)",
    "IGBT":               "b.add_igbt(...)",
    "Preset":             "no longer exposed — pass an explicit SimulationOptions",
    "AdvancedOptions":    "no longer exposed — pass an explicit SimulationOptions",
    "PulseParams":        "p.make_pwm_switch_fn(...) for PWM gates",
    "YamlParser":         "p.load_yaml_file(path) returns a LoadedCircuit",
    "YamlParserOptions":  "no equivalent — load_yaml_file / load_yaml_string take no options",
    "RobustnessProfile":  "no equivalent — use enable_nonlinear_refresh + DC-OP strategies",
    "codegen":            "no equivalent",
    "fmu":                "no equivalent",
    "templates":          "moved to pulsim.schematic.templates",
    # schematic intentionally NOT listed here — `pulsim.schematic` is
    # the restored subpackage (Phase 1-17 of the schematic-renderer-v2
    # effort), so attribute access resolves normally and never falls
    # through to this hint dict.
    "parse_netlist":      "p.parse_spice_netlist (SPICE subset)",
    # ----- T3.1: 1.5 → 1.6 churn hints ---------------------------------
    # The retired pulsim.sweep helper *classes* (1.5 → 1.6).
    # `pulsim.sweep` ITSELF is now a function and resolves normally —
    # only these former subpackage attributes hit the hint path.
    "Distribution":       "lambda rng: rng.normal(mu, sigma) — pass the "
                          "distribution callable directly to p.monte_carlo("
                          "distributions={...}). See docs/migration-guide.md "
                          "§ '1.5 → 1.6 — API stability notes'.",
    "Cartesian":          "params={...} kwarg on p.sweep(builder_factory, "
                          "params={'R': [10, 20, 50]}, kpi_fn=..., ...). "
                          "See docs/migration-guide.md.",
    "metrics":            "build your own KPI lambda — `kpi_fn(res, "
                          "params) -> dict[str, float]` is the 1.6 contract. "
                          "See docs/migration-guide.md for examples "
                          "(rms_voltage, peak_current, settling_time).",
    "PmsmParams":         "no params struct — p.add_pmsm takes the parameters "
                          "as direct kwargs (R_s=, Ld=, Lq=, psi_pm=, "
                          "pole_pairs=, J=, ...). See docs/migration-guide.md "
                          "§ '1.5 → 1.6 — API stability notes'.",
    "ThreePhaseVsiParams": "no params struct — p.add_three_phase_vsi takes the "
                          "parameters as direct kwargs.",
    "BldcParams":         "no params struct — p.add_bldc takes the parameters "
                          "as direct kwargs.",
}


# Note: the original `_simulate_dsed()` stub (Gate 2 Phase 2.B-3) was
# replaced by `pulsim._dsed_dispatch.run_dsed_from_builder()` in the
# Gate 5+ API consolidation. The new dispatch lives in its own module
# (`_dsed_dispatch.py`) and provides validation + option resolution +
# the honest NotImplementedError-with-resolved-options message. See
# the `simulate(...)` body above for how it is wired in.


def __getattr__(name: str):
    """PEP 562 module-level ``__getattr__`` — fires only when a
    name isn't found in the normal namespace. Translates legacy v1
    attribute accesses into actionable migration hints."""
    if name in _V1_SYMBOL_HINTS:
        hint = _V1_SYMBOL_HINTS[name]
        raise AttributeError(
            f"pulsim.{name} was a v1 symbol and is not available in "
            f"pulsim {__version__} (the legacy kernel was retired in "
            f"1.0.0). Migration hint: {hint}. See "
            f"docs/migration-guide.md for the full mapping, and run "
            f"`python -m pulsim.guide` for the current API.")
    if name.startswith("__"):
        raise AttributeError(
            f"module 'pulsim' has no attribute {name!r}")
    if name == "LiveScope":
        try:
            from .scope import LiveScope
        except ImportError as exc:
            raise AttributeError(
                "pulsim.LiveScope needs the optional dependency "
                "pyqtgraph (and a Qt binding such as PySide6): "
                f"pip install pyqtgraph PySide6. ({exc})") from exc
        globals()["LiveScope"] = LiveScope
        return LiveScope
    # A name that lives in an already-imported submodule: say where.
    import sys as _sys
    homes = sorted(
        mod_name for mod_name, mod in list(_sys.modules.items())
        if mod_name.startswith("pulsim.") and mod is not None
        and not mod_name.rsplit(".", 1)[-1].startswith("_")
        and name in (getattr(mod, "__all__", None) or ()))
    where = (f" It is defined in {homes[0]}: `from {homes[0]} import "
             f"{name}`." if homes else "")
    raise AttributeError(
        f"module 'pulsim' (version {__version__}) has no attribute "
        f"{name!r}.{where} Run `python -m pulsim.guide` for the "
        f"current API, and see docs/migration-guide.md if you're "
        f"porting v1 code.")


import sys as _sys  # noqa: E402
import numpy as _numpy  # noqa: E402  (module-level: an import in _plan_run costs 4 bytecodes a call)
import types as _types  # noqa: E402


class _PulsimModule(_types.ModuleType):
    """Keeps ``pulsim.scope`` the plotting function: the import system
    sets the package attribute to the submodule on the first
    ``import pulsim.scope`` (see the note above ``from .plot import
    scope``)."""

    def __setattr__(self, name, value):
        if name == "scope" and isinstance(value, _types.ModuleType):
            return
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _PulsimModule
