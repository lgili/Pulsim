#pragma once

// =============================================================================
// Pulsim — variable-step TR-BDF2 transient on the sparse MNA kernel
// =============================================================================
//
// v2.0 Phase 3 — the audit's "modo default": TR-BDF2 variável com
// LTE direto no MNA esparso, eventos localizados entre passos
// (findings #38 no-lte-variable-step-mna, #39
// trap-damping-and-commutation-restart).
//
// WHAT THIS IS. One composite implicit step over h:
//
//   stage 1 (TR):    trapezoidal over γh,        γ = 2 − √2
//   stage 2 (BDF2):  BDF2 over the remaining (1−γ)h, using the
//                    stage point and the step start
//
// The method is L-stable (a decayed stiff mode stays decayed — the
// snubber ring after a commutation is crossed instead of resolved
// forever), second order, ONE-STEP (post-event restart needs no
// history bootstrap), and carries an embedded LTE estimate that
// drives a step controller — `simulate()` no longer needs the user
// to guess dt.
//
// WHY IT REUSES THE WHOLE TRAP KERNEL. γ = 2 − √2 makes the BDF2
// stage's derivative coefficient c1 = 2/γ, so the stage-2 matrix
//   G + (C_phys·c1/h) == G + C_phys·(2/(γh)) == the TRAP matrix at
// dt = γh. Both stages therefore solve through the SAME
// `cache.solve_at(mask, γh)` factor — one numeric factorization
// per (mask, h), the existing symbolic analysis, the existing
// (G, C, b) split, the existing companion history (whose stored
// state is PHYSICAL (v, i), making variable h legal by
// construction — the dt-retry sub-steps already rely on that).
// The per-device stage-2 assembly lives in
// `HistoryState::compute_b_extra_trbdf2_stage2` / `commit_trbdf2`;
// its algebra was validated against the dense matrix form to 1e-14
// before this file was written.
//
// EVENTS.
//   * Gate edges (switch_fn): before taking a step, the step is
//     CLAMPED to land exactly on the next gate edge, found by
//     bisection on switch_fn itself — no solves. The step's mask is
//     sampled at the step MIDPOINT, so a step that lands on an edge
//     uses the pre-edge mask and the next step starts on the
//     post-edge mask.
//   * Sampling blindness (shared with the fixed engine): a diode
//     conduction window that fits ENTIRELY inside one stage
//     sub-interval leaves the same sign at all three sample points
//     and is invisible — exactly as a sub-dt blip is invisible to
//     the fixed-trap engine. h_max bounds the blind window the way
//     dt does there.
//   * Diode crossings: after an LTE-accepted step, each diode's
//     per-direction signal (ON→OFF watches v_D − V_f, whose zero is
//     the current zero; OFF→ON watches v_D − V_on) is checked at the
//     stage and end points. A crossing is localized by Illinois
//     (regula falsi with endpoint halving) on trial TRAP solves at
//     dt* = t* − t, the step is committed at t*, the diode flips
//     there (`SwitchedDiode::decide`), and the
//     controller restarts small — the one-step method needs
//     nothing else.
//
// SCOPE. R, L, C, transformers, switches, switched diodes, every
// source kind (DC/PWM/sine/pulse via the same b_extra overlays
// run_transient uses), a user b_extra_fn, scheduled controller
// ticks, and NONLINEAR devices (Shockley diodes, MOSFET/IGBT L1):
// each stage then becomes a Newton solve on the same assembled
// companion, using the fixed engine's own refresh callback. That
// works because those devices are memoryless resistive I-V
// elements — no dt appears in their re-stamp, so nothing about
// them cares that h varies.
//
// Devices that carry STATE need more than that — each needs its own
// derived BDF2 second stage, since the two stages approximate dX/dt
// differently and only the CONDUCTANCE coincides. Five have one:
// the charge-based Coss, the Lauritzen diode, the IGBT turn-off
// tail, the MNA-native PMSM and the saturable inductor. There are
// no refusals left.

#include "pulsim/blockchain/chain.hpp"
#include "pulsim/sim/defaults.hpp"
#include "pulsim/solver/nominal_view.hpp"
#include "pulsim/dsed/exact_lti.hpp"
#include "pulsim/events/event_queue.hpp"
#include "pulsim/events/locate.hpp"
#include "pulsim/events/mode_set.hpp"
#include "pulsim/events/sampled_gate.hpp"
#include "pulsim/events/step_hooks.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/consistent_row.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/pwl/mode_ports.hpp"
#include "pulsim/pwl/history_state.hpp"
#include "pulsim/pwl/nonlinear_solve.hpp"
#include "pulsim/pwl/nonlinear_capacitor_history.hpp"
#include "pulsim/pwl/igbt_tail_history.hpp"
#include "pulsim/pwl/device_refresh.hpp"
#include "pulsim/pwl/stateful_histories.hpp"
#include "pulsim/pwl/lauritzen_diode_history.hpp"
#include "pulsim/pwl/nonlinear_refresh_igbt_tail.hpp"
#include "pulsim/pwl/nonlinear_refresh_lauritzen_diode.hpp"
#include "pulsim/pwl/nonlinear_refresh_mosfet_level1.hpp"
#include "pulsim/pwl/nonlinear_refresh_nonlinear_capacitor.hpp"
#include "pulsim/pwl/nonlinear_refresh_pmsm_mna.hpp"
#include "pulsim/pwl/nonlinear_refresh_saturable_inductor.hpp"
#include "pulsim/pwl/pmsm_mna_history.hpp"
#include "pulsim/pwl/trbdf2_stage.hpp"
#include "pulsim/pwl/assemble.hpp"
#include "pulsim/pwl/reinit.hpp"
#include "pulsim/models/switched_diode.hpp"
#include "pulsim/models/transformer.hpp"
#include "pulsim/solver/loss_tracker.hpp"
#include "pulsim/solver/result.hpp"
#include "pulsim/solver/step/controllers.hpp"
#include "pulsim/solver/step/esdirk43.hpp"
#include "pulsim/solver/step/inductor_held.hpp"
#include "pulsim/solver/step/island_cm.hpp"
#include "pulsim/solver/step/weak_group_cm.hpp"
#include "pulsim/solver/step/integrators.hpp"
#include "pulsim/solver/step/outer_loop.hpp"
#include "pulsim/solver/voltage_sanity.hpp"
#include "pulsim/solver/step/refine.hpp"
#include "pulsim/solver/step/sensitivity.hpp"
#include "pulsim/solver/step/source_accumulator.hpp"
#include "pulsim/solver/step/stepper.hpp"
#include "pulsim/solver/step/stepper_core.hpp"
#include "pulsim/solver/run_transient.hpp"   // combine_masks, SimulationAborted
#include "pulsim/sources/pwm_b_extra.hpp"
#include "pulsim/sources/current_waveform_b_extra.hpp"
#include "pulsim/sources/sine_b_extra.hpp"
#include "pulsim/sources/pulse_b_extra.hpp"
#include "pulsim/topology/graph.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace pulsim::solver {

struct TrBdf2Options {
    /// add-unified-device-interface DECISIONS #23 (see SimulationOptions).
    device::DevicePath device_path = device::DevicePath::Legacy;
    Real t_start = Real{0};
    Real t_end   = Real{0};
    Real rtol    = sim::Defaults::rtol_variable;  // was 1e-4
    Real atol    = sim::Defaults::atol_variable;  // was 1e-6
    /// 0 = auto (h_max / 100).
    Real h_init  = Real{0};
    /// Step ceiling — also the gate-edge SAMPLING resolution
    /// ceiling: an opaque switch_fn is sampled every h/4 inside a
    /// step, so an isolated on-off gate pulse narrower than h_max/4
    /// can be missed entirely and SILENTLY (nothing saw it to warn
    /// about); one at least h_max/4 wide is always landed. A periodic
    /// gate is safer: once two of its edges are seen the step is
    /// capped at twice the narrowest pulse. 0 = auto (span / 1000,
    /// lowered by the circuit's own periodic sources).
    Real h_max   = Real{0};
    /// Accepted-step floor. 0 = auto (span · 1e-11).
    ///
    /// The value is measured, not chosen: a buck's freewheel
    /// commutation needs landings below ~5e-13 s to stay accurate
    /// (span·1e-10 cost 1.2 mV on a 24 V output; span·1e-11 and
    /// span·1e-12 are identical at 0.48 mV), while going far below
    /// that only degrades conditioning — the trap companion stamps
    /// 2C/h, so 1e-15 s on a 47 µF capacitor is 1e11 S and the
    /// solve stops meaning anything. Note this is the floor for a
    /// COMMITTED step; diode PROBES have their own, much smaller,
    /// because nothing they compute is kept.
    Real h_min   = Real{0};
    Size max_steps = Size{10'000'000};
    Size max_event_iterations = sim::Defaults::max_event_iterations;
    /// Digital-controller sample period. When positive, the run
    /// LANDS a step boundary on every k·T_ctrl and fires the
    /// observer there — the cadence a discrete controller actually
    /// samples on, instead of "whichever step happened to cross
    /// the boundary". 0 = no controller ticks.
    Real observer_period = Real{0};
    /// Several controller rates (fix-control-tick-semantics): source
    /// j ticks at t_start + k*observer_periods[j], ceil(span/T_j)
    /// times, through `tick_fn(j, t, x)`; sources due at one instant
    /// fire in index order. Non-empty overrides `observer_period`.
    std::vector<Real> observer_periods;
    /// Per-source tick offset (add-unified-event-queue): source j ticks
    /// at t_start + offset_j + k*T_j, ceil((span - offset_j)/T_j) times.
    /// Empty = every offset 0; else as long as `observer_periods`.
    std::vector<Real> observer_offsets;
    /// Empty = none; else per source: true = a Monitor (events::Kind::
    /// Monitor, never landed, never invalidates the gate, called at the
    /// first accepted step at or after each instant).
    std::vector<char> observer_monitors;
    /// The tick grid's origin (add-unified-event-queue): ticks at
    /// (observer_origin + offset_j) + k*T_j, from the first one >= t_start.
    /// NaN (default) = t_start. A resumed run passes the original run's
    /// t_start so it ticks bit-exactly where the uninterrupted run would.
    Real observer_origin = std::numeric_limits<Real>::quiet_NaN();
    /// Empty = `observer_origin` for every source; else one origin per
    /// source (a resume passes its snapshot's `tick_origin`).
    std::vector<Real> observer_origins;
    /// With observer_origins: each source's first unfired index from the
    /// snapshot (`tick_next_k`), empty = recompute from t_start.
    std::vector<std::uint64_t> observer_next_k;
    /// Output samples to land on (add-probes-and-recorders 8.2, a recorder's
    /// `Times` with land = true), strictly increasing: each one inside the
    /// run ends a step (the tick landing rule), with no restart and no
    /// gate re-sample, so the state there is solved, not interpolated.
    std::vector<Real> output_land_times;
    /// Newton settings, used only when the circuit has nonlinear
    /// devices. Same knobs and defaults as the fixed engine. The
    /// tolerances are absolute; loosening them is not a fix for an
    /// h_min abort (see SimulationOptions::tol_newton_dx).
    Size max_newton_iterations = sim::Defaults::max_newton_iterations;
    Real tol_newton_dx  = sim::Defaults::tol_newton_dx;
    Real tol_newton_res = sim::Defaults::tol_newton_res;
    bool enable_newton_line_search = false;
    bool enable_newton_lm = false;
    /// Post-event restart (update-trbdf2-post-event-restart). After
    /// every gate-edge landing the edge cascade's probe (a trapezoidal
    /// solve of a few femtoseconds under the post-edge mask) is
    /// committed as a step, so the next step starts from post-edge
    /// derivatives; a gate edge settled at a step boundary replaces the
    /// derivative slots from its probe. Not at diode events or the
    /// initial settle (see the engine). The post-gate-edge step memory
    /// stores the controller's proposal instead of the accepted step.
    /// `false` reproduces the previous step sequence exactly.
    bool refresh_after_event = true;
    /// Transient Newton roundoff acceptance (add-newton-roundoff-
    /// acceptance) on every solve of this engine. C++ only: a test and
    /// bisect handle (`false` = abort or reject at an exhausted budget,
    /// as before that change).
    bool newton_roundoff_acceptance = true;
    /// Newton roundoff-acceptance run budget: the most consecutive
    /// solves that may be accepted at roundoff with no converged solve
    /// between them (add-newton-roundoff-acceptance DECISIONS 10d). One
    /// more raises NewtonRoundoffBudgetExceeded, which no retry ladder
    /// swallows. A test handle; 130 = 10x the worst honest run.
    Size newton_roundoff_budget = sim::Defaults::newton_roundoff_budget;
    /// L-stable restart (maintainer decision 1 of the TR-BDF2 follow-up):
    /// the number of Alexander SDIRK(2,2) steps taken after a diode
    /// event and after the initial diode settle, instead of TR-BDF2
    /// steps that read the stale pre-event derivative slots. Same factor
    /// as a TR-BDF2 step (gamma_s = gamma/2). 0 = previous behaviour.
    /// Circuits with a stateful device history (Coss, Lauritzen, IGBT
    /// tail, PMSM, saturable inductor) take none yet. One after a diode
    /// event and none after the settle won the baseline table, on
    /// circuits with a nonlinear refresh (a Newton device law) only
    /// (DECISIONS item 9);
    /// C++-only handles.
    Size sdirk_after_diode_event = 1;
    Size sdirk_after_settle = 0;
    /// Also on piecewise-linear circuits (no Newton law): off, it moved
    /// the bridges' event sequences and gained nothing there.
    bool sdirk_on_linear_circuits = false;
    /// Hosea-Shampine filter W^-1 est on the stage factor (linear circuits
    /// only). C++-only, off: it lets the bridge rectifier take steps that
    /// chatter a diode 4334 times in 2 ms (DECISIONS item 10).
    bool filter_error_estimate = false;
    /// No effect since 2026-12-17: every probe-sized linear solve (h <= span·1e-6)
    /// is now refined to a componentwise backward error of 64 eps (see the
    /// refine_probe comment in the run). Kept so callers that set it still build.
    bool refine_probe_solves = false;
    /// One SDIRK(2,2) step, its estimate filtered, after a turn-off of a
    /// diode with g_off > 0 on a linear circuit (add-branch-form-ideal-switch
    /// DECISIONS 24). C++-only; false restores the previous run.
    bool sdirk_after_turn_off = true;
    /// add-branch-form-ideal-switch D4: an impulsive re-initialisation
    /// raises UnsupportedError(feature='impulse') instead of being recorded
    /// (simulate(on_impulse='error')).
    bool on_impulse_error = false;
    /// Diode mode selection at the zero-time cascades (add-complementarity-
    /// mode-selection 4.2): 0 the settle, 1 'shadow' (the LCP beside it,
    /// recorded only), 2 'lcp' (the LCP decides where the settle's answer
    /// can differ from it).
    int mode_selection = 0;
    /// The estimate's round-off floor (add-high-order-stiff-integrator
    /// DECISIONS 17): 0 TR-BDF2's rule as before (an all-positive noise
    /// right-hand side), 1 alternating signs. ESDIRK always takes 1.
    int roundoff_floor = 0;
    /// Stage-point interpolation test (update-trbdf2-commutation-resolution):
    /// a TR-BDF2 step is rejected when its trapezoidal stage x_g lies farther
    /// than interp_tol·S + atol from the chord between the step's ends, for
    /// any unknown (S: the largest |value| of its kind, node voltages or
    /// branch currents, the run has accepted). Its ratio also bounds the
    /// next step's growth. ESDIRK43 tests its stage at c = 1/2, from a gate
    /// edge whose probe moved the states until a step above the floor is accepted. Exempt: restart (SDIRK) steps, the
    /// run's first step, steps below 1e-7 of the span, deviations within
    /// the solve's round-off, and a step span whose deviation does not fall
    /// as the step shrinks (a jump). 0 = off (not the step control before
    /// 3.2: a mode change's probe still commits by backward Euler).
    Real interp_tol = Real{1e-3};
    /// Store the right limit of every gate edge (a linear circuit's restart solves none),
    /// of a start settle that changed the mode, and of a chatter break's decision. False
    /// (the default since 0efa032a's comparison against dsed: opt-in until the derived
    /// readings it moves agree with the exact engine): the records before 3.2.
    bool edge_limits = false;
    /// Diagnostic (low-level binding only): record each forced accept in
    /// `TrBdf2Stats::forced_trace`. Off: nothing is recorded.
    bool trace_forced = false;
    /// The integrator of the variable step (add-high-order-stiff-integrator):
    /// 0 TR-BDF2, 1 ESDIRK4(3)6L[2]SA (`simulate(integrator='esdirk43')`).
    /// The phases are shared; only the stages, the estimate and the history
    /// commit differ (DECISIONS 15).
    int integrator = 0;
    /// add-parameter-sensitivities group 5 (see SimulationOptions).
    std::vector<std::string> sensitivities;
    /// live_stream / progress (refactor-unified-transient-stepper 9.3): each
    /// stored row (t, x, width) once, in order, during the run. A row goes
    /// out when the next attempt starts (the last row may still be replaced
    /// by the committed step), the rest when the loop ends. Empty: none.
    std::function<void(Real, const Real*, Size)> row_sink;
    /// add-variable-nominal-and-units 2.2 (see SimulationOptions). No consumer yet.
    NominalView nominal{};
};

struct TrBdf2Stats {
    Size n_accept = 0;
    Size n_reject = 0;
    Size n_gate_events = 0;
    Size n_diode_events = 0;
    Size n_solves = 0;
    /// Steps where a diode kept flipping at ONE time point until
    /// the chatter guard pushed through — the signature of an
    /// un-hysteresed (V_th = 0) diode RIDING its conduction
    /// boundary (a sliding-mode model). The Python layer warns.
    Size n_chatter_breaks = 0;
    /// Steps retaken to end inside a diode's forward window that all three of the
    /// step's points read reverse (the parabola through them peaks forward).
    Size n_hidden_windows = 0;
    /// Steps ACCEPTED with err > 1 because h had already hit
    /// h_min (typically the sliver between two events), or the
    /// span*1e-7 floor that holds for span*1e-4 after the chatter
    /// guard gave up. Zero on a
    /// healthy run; the Python layer warns when it is not.
    Size n_forced_accepts = 0;
    /// Controller ticks fired, all sources: ceil(span / T_j) per
    /// source (tick 0 at t_start, none at t_end).
    Size n_ctrl_ticks = 0;
    /// Per-source tick counts, in source order.
    std::vector<Size> ctrl_tick_counts;
    /// Steps retaken at a smaller h because Newton did not
    /// converge — the variable-step engine's answer to a hard
    /// nonlinear step, where the fixed one can only abort.
    Size n_newton_retries = 0;
    /// Narrowest gate pulse (one switch bit's time between two of its
    /// own toggles) the run saw from an opaque switch_fn, in seconds;
    /// 0 = none. It caps the step at twice that width, so the
    /// switch_fn samples a step takes (every h/4) stay half a pulse
    /// apart.
    Real gate_pulse_min = 0;
    /// Gate pulses that turned out NARROWER than the switch_fn
    /// sampling spacing (h/4) used while that pulse was open: it was
    /// landed by luck, so pulses that narrow may have been stepped
    /// over before the width was known. The Python layer warns. An
    /// isolated (one-shot) pulse narrower than h_max/4 that is never
    /// sampled is NOT counted — nothing saw it.
    Size n_gate_undersampled = 0;
    /// Largest switch_fn sampling spacing (h/4) the run used.
    Real gate_sample_spacing_max = 0;
    /// Steps that began with a diode held in a state its commutation
    /// rule forbids (on the bits the last decision used) and so were
    /// re-decided by a zero-time cascade before stepping.
    Size n_held_diode_redecided = 0;
    /// Gate edges found at a step boundary that no step had landed
    /// (an edge within an ulp of a step's end, e.g. one a controller
    /// tick ended the step on): the diodes were re-settled under the
    /// new gates before stepping, as at a landed edge.
    Size n_gate_boundary_settles = 0;
    /// The probe step a singular factorization forced (0 = the default
    /// h_probe_floor was enough). See `probe_solve`.
    Real probe_floor_used = 0;
    /// Post-gate-event restarts (see TrBdf2Options::refresh_after_event;
    /// each commits the edge probe, which adds one recorded sample and
    /// is not counted in n_accept), the probe solves taken only for a
    /// restart (no cascade ran, or it did not settle), and the smallest
    /// accepted step after a restart (0 = none).
    Size n_derivative_refreshes = 0;
    Size n_refresh_probes = 0;
    Real h_post_event_min = 0;
    /// What set the step ceiling h_max (update-trbdf2-error-control):
    /// 0 = span/1000, 1 = a source's period or pulse width,
    /// 2 = the user's h_max. The derived floors (h_min, probe floor,
    /// chatter floor, gate-pulse floor) scale with it, not with the
    /// span.
    Size h_max_basis = 0;
    /// Steps clamped to a source breakpoint (a pulse or PWM-source
    /// corner) and landed on it.
    Size n_source_breakpoints = 0;
    /// Accepted steps as long as the shortest transmission-line delay:
    /// the line, not accuracy, set them (h_max is clamped to it, D18).
    Size n_line_bound_steps = 0;
    /// Probe solves retaken at 100x the step because Newton did not
    /// converge (see `probe_solve`).
    Size n_probe_newton_retries = 0;
    /// Newton solves before the first accepted step that failed from the
    /// start state and converged from the step's linear solve.
    Size n_newton_start_retries = 0;
    /// Probe-sized solves whose first refinement step was kept / discarded
    /// because it did not lower the backward error or more than doubled the solution.
    Size n_probe_refine_applied = 0;
    Size n_probe_refine_rejected = 0;
    /// Accepted SDIRK(2,2) restart steps (see TrBdf2Options).
    Size n_sdirk_steps = 0;
    /// Of those, the re-initialisation steps after entering a mode with
    /// dependent states (add-branch-form-ideal-switch D4): three per entry.
    Size n_reinit_steps = 0;
    /// Steps whose error estimate was filtered (W^-1 est).
    Size n_filtered_estimates = 0;
    /// Secant (no-solve) diode turn-off landings that a probe floor moved
    /// past the secant root (their state is taken at the moved time).
    Size n_interp_floor_landings = 0;
    /// Steps accepted because their error estimate was within the
    /// estimate's own roundoff floor (eps * J^-1 (|J||x| + |b|) read
    /// through each entry), not within atol + rtol*|y|: the requested
    /// tolerance is below what the solve can resolve at that state.
    Size n_roundoff_floor_accepts = 0;
    /// With `trace_forced`: per forced accept {t, h, err, who, w}, `who` the
    /// branch id of the entry with the largest |estimate / scale| (or
    /// −1 − r for stateful q row r) and `w` that ratio.
    std::vector<std::array<Real, 5>> forced_trace;
    /// Diode flips a zero-time cascade or a landing declined because the
    /// crossing signal was within that solve's own round-off bound (a
    /// node held only by OFF conductances at a tiny probe step).
    Size n_noise_held_decisions = 0;
    /// Probes retaken 10x longer because a flip they proposed was inside
    /// their own round-off bound (see decide_probe).
    Size n_probe_noise_retakes = 0;
    /// Linear-cache factor traffic of the run (`solve_at`): fresh
    /// (mask, dt) entries (analysis + factor), numeric refactors of a
    /// known mask at a new dt, and solves on the resident factor.
    Size n_factor_builds = 0;
    Size n_factor_refactors = 0;
    Size n_factor_hits = 0;
    /// Steps retaken longer because their factorization was singular (a
    /// step below the matrix's conditioning floor), and the step floor
    /// that learned (0 = none).
    Size n_conditioning_rejects = 0;
    Real h_conditioning_floor = 0;
    /// Chatter-floor steps rejected on their filtered error (the floor-step
    /// reject; it stops for the rest of the run past 64 in one window).
    Size n_floor_rejects = 0;
    /// Steps rejected by the stage-point interpolation test (interp_tol).
    Size n_interp_rejects = 0;
    /// Times the interpolation test stood down over a span, per cause: a
    /// jump (the deviation did not fall as h^2), its reject chain reaching
    /// the step floor, and a Newton loss inside a reject chain or run.
    Size n_interp_standdowns_jump = 0;
    Size n_interp_standdowns_floor = 0;
    Size n_interp_standdowns_newton = 0;
};

namespace detail_trbdf2 {

// The diode crossing signal, its forbidden side and its noise band are the
// mode-set service's (add-unified-event-queue 8.2).
using events::crossing_signal;
using events::forbidden;
using events::held_tolerance;

// add-variable-nominal-and-units 3.1: with nominals declared, the absolute tolerance of
// unknown k is atol x its effective nominal, nu_k capped at 10 P with P the largest
// magnitude the unknowns of k's kind reached on the accepted states so far and on the step
// being judged; a row's (a current) is atol x rho_r capped alike by the largest branch
// current. Nothing seen yet, nu_k itself: before P is first nonzero and over the run's first
// 1e-6 of its span (round N9). A floor that follows a zero start down leaves the error test
// relative only, h ~ rtol^(1/3) t, under the h floor until t ~ 50 h_min at rtol 1e-5: 5 .. 14
// steps forced there on honestly declared runs (a two-stage LC: 25 steps under 1e-12 s, the
// last at 1.2e-12 s). A floor of 1e-3 nu_k for the whole run also cured it, but let a
// nominal 1e6x too large move a rectifier's average 2.1e-4 again (review of N9).
// Its own object, made only when something is declared: the undeclared engine holds one
// null pointer (round N9: four vectors, a flag and their closures in the engine's frame
// cost +1 % instructions per step with nothing declared).
struct NominalFloors {
    NominalView nom;
    Real atol = Real{0};
    Size n = 0, nn = 0;
    std::vector<Real> u, r, peak, peak_t;
    bool capped = false;   // a nominal is above its cap: the peaks are followed

    [[nodiscard]] Real of(const pwl::HistoryEntry& e) const {   // a stored state's floor
        if (e.kind != pwl::DevicePool::StoredKind::Capacitor) {
            return u[static_cast<Size>(e.inductor_branch_var_id)];
        }
        Real a = Real{0};   // a capacitor: the larger of its two nodes'
        for (const Index p : {e.from, e.to}) {
            if (p != topology::Graph::ground()) a = std::max(a, u[static_cast<Size>(p)]);
        }
        return a > Real{0} ? a : atol;
    }
    [[nodiscard]] Real across(Index a, Index b) const {   // a voltage across (a, b)
        Real v = Real{0};
        for (const Index p : {a, b}) {
            if (p != topology::Graph::ground()) v = std::max(v, u[static_cast<Size>(p)]);
        }
        return v > Real{0} ? v : atol;
    }
    [[nodiscard]] Real through(Index a, Index b) const {   // a current through (a, b)
        if (r.empty()) return atol;
        Real v = Real{0};
        for (const Index p : {a, b}) {
            if (p != topology::Graph::ground()) v = std::max(v, r[static_cast<Size>(p)]);
        }
        return v > Real{0} ? v : atol;
    }
    // The peaks over the accepted state `xs` (kept) and the trial `xt` (not kept: a
    // rejected trial may be wild), the floors from them, and each stored state's floor
    // into `est` when given. Past the start window P of the accepted states only grows: an
    // accepted step's floor only loosens towards the declared one, so none is re-judged.
    Real t_seen = -std::numeric_limits<Real>::infinity();   // before it: as declared
    PULSIM_STEP_DRIVER void refresh(const Vector& xs, const Vector* xt, Real t_now,
                                    std::vector<Real>* est = nullptr,
                                    const std::vector<pwl::HistoryEntry>* entries = nullptr) {
        const auto kd = [&](Size k) {
            return nom.kind.size() == n ? Size{nom.kind[k]} : Size{0};
        };
        peak.resize(256, Real{0});   // a kind id is one byte
        Real p_i = Real{0};
        for (Size k = 0; k < n; ++k) {
            auto& m = peak[kd(k)];
            m = std::max(m, std::abs(xs[static_cast<Index>(k)]));
        }
        peak_t = peak;
        for (Size k = 0; xt != nullptr && k < n; ++k) {
            auto& m = peak_t[kd(k)];
            const Real a = std::abs((*xt)[static_cast<Index>(k)]);
            if (a > m && std::isfinite(a)) m = a;
        }
        for (Size k = nn; k < n; ++k) p_i = std::max(p_i, peak_t[kd(k)]);
        // Nothing seen yet: as declared. No exception for a nominal at or below 1: the rule
        // has no absolute term, or a circuit and its copy at another level are judged
        // differently (tried: the battery's failing cells went 32 -> 44).
        const bool seen = t_now >= t_seen;
        const auto cap = [seen](Real nominal, Real pk) {
            return pk > Real{0} && seen ? std::min(nominal, Real{10} * pk) : nominal;
        };
        u.resize(n);
        capped = false;
        for (Size k = 0; k < n; ++k) {
            if (nom.nu[k] > Real{10} * peak_t[kd(k)]) capped = true;
            u[k] = atol * cap(nom.nu[k], peak_t[kd(k)]);
        }
        if (nom.rho.size() == n) {
            r.resize(nn);
            for (Size q = 0; q < nn; ++q) r[q] = atol * cap(nom.rho[q], p_i);
        }
        if (est != nullptr) fill(*est, *entries);
    }
    void fill(std::vector<Real>& est, const std::vector<pwl::HistoryEntry>& entries) const {
        for (Size i = 0; i < entries.size(); ++i) est[i] = of(entries[i]);
    }
    // At the end of a run: a DECLARED nominal still above its cap was never used as
    // declared; say which (simulate() warns with it). A default nominal (1) the user did
    // not write is capped silently (round N9: "nominal 1 A declared for i(V)" named an
    // unknown nobody declared); a derived one follows a declared node of its kind, which
    // is named itself.
    PULSIM_STEP_DRIVER std::string cap_note(const Vector& x, const topology::Graph& graph,
                                            const pwl::DevicePool& pool) {
        refresh(x, nullptr, std::numeric_limits<Real>::infinity());
        const auto cap_of = [&](Size k) {   // a kind that stayed at 0 has no cap: not reported
            const Size kd = nom.kind.size() == n ? Size{nom.kind[k]} : Size{0};
            return peak[kd] > Real{0} ? Real{10} * peak[kd] : std::numeric_limits<Real>::infinity();
        };
        const auto& declared = graph.nominal_names();
        Size worst = n, n_over = 0;
        for (Size k = 0; k < n; ++k) {
            if (!(nom.nu[k] > cap_of(k))) continue;
            if (std::ranges::find(declared, pwl::unknown_probe_name(graph, pool, static_cast<Index>(k)))
                == declared.end()) continue;
            ++n_over;
            if (worst == n || nom.nu[k] / cap_of(k) > nom.nu[worst] / cap_of(worst)) worst = k;
        }
        if (worst == n) return {};
        const std::string un = nom.unit.size() == n && !nom.unit[worst].empty()
            ? std::format(" {}", nom.unit[worst]) : std::string{};
        return std::format(
            "simulate(engine='trbdf2'): nominal {:.6g}{} declared for {}, but no unknown of its kind "
            "exceeded {:.6g}{} on this run's accepted steps: the tolerance floor atol x nominal is "
            "capped at 10x its kind's magnitude, so the declared value was not used; declare "
            "about {:.0e}{}.{}",
            nom.nu[worst], un, pwl::unknown_probe_name(graph, pool, static_cast<Index>(worst)),
            cap_of(worst) / Real{10}, un, cap_of(worst) / Real{10}, un,
            n_over > 1 ? std::format(" {} more declared nominal(s) were likewise unused.", n_over - 1)
                       : std::string{});
    }
};

}  // namespace detail_trbdf2

/// Variable-step TR-BDF2 transient. Returns the trace on the
/// ACCEPTED (irregular) time grid; SimulationResult's containers
/// are already grid-agnostic and every name-based accessor
/// downstream consumes `times` as data.
inline SimulationResult run_transient_trbdf2(
    pwl::PwlStateSpaceCache& cache,
    const topology::Graph& graph,
    const pwl::DevicePool& pool,
    const TrBdf2Options& opts,
    const std::function<topology::SwitchStateMask(Real)>& switch_fn,
    const std::function<Vector(Real)>& b_extra_fn_user = {},
    const std::optional<Vector>& initial_state = std::nullopt,
    TrBdf2Stats* stats_out = nullptr,
    /// Optional analytic gate-edge oracle (e.g. NativePwm2Switch::
    /// next_edge_after): returns the first switch_fn edge strictly
    /// after t. When given, edge landing costs ZERO switch_fn
    /// probes and no bisection.
    const std::function<Real(Real)>& next_edge_fn = {},
    /// Cancellation hook, polled once per step attempt. Returning
    /// false ends the run early and KEEPS the partial trace (the
    /// pwl engine's contract).
    const std::function<bool()>& should_continue = {},
    /// Fired at every k·T_ctrl with the state at that instant,
    /// BEFORE the mask for the coming step is sampled — so a
    /// controller can set a new duty and have this step see it
    /// (the fixed engine's step_observer contract, on an exact
    /// cadence).
    const std::function<void(Real, const Vector&)>& observer_fn =
        {},
    /// Per-Newton-iteration re-stamp of the nonlinear devices —
    /// the SAME callback the fixed-step engine uses. When present
    /// every stage solve becomes a Newton solve.
    const pwl::NonlinearRefreshFn& nl_refresh = {},
    /// v2.0 Phase 4 — resume from a previous run's `final_snapshot`
    /// (either engine's): x, the companion histories of every
    /// dynamic device, and the diode bits. A TR-BDF2 snapshot also
    /// carries the step controller's memory (`controller`), which the
    /// segment continues from; without it (another engine's snapshot, a
    /// pickle) the segment restarts from h_init. Exact in state, to the
    /// run's own tolerance in trajectory (DECISIONS 8 of
    /// refactor-unified-transient-stepper lists what is not carried).
    const SolverSnapshot* resume_from = nullptr,
    /// Multi-rate ticks: called as tick_fn(j, t, x) for source j of
    /// opts.observer_periods. Takes the place of observer_fn there.
    const std::function<void(Size, Real, const Vector&)>& tick_fn = {},
    /// Accepted-step / commutation listeners (events/step_hooks.hpp).
    events::StepHooks* hooks = nullptr,
    /// Compiled control graph with Continuous-rate blocks (optional).
    blockchain::BlockChain* cont_chain = nullptr) {
    const std::function<Vector(Real)> b_extra_fn =
        step::size_checked_b_extra(b_extra_fn_user, pool.state_size(graph));
    using topology::SwitchStateMask;
    blockchain::begin_run_epoch();

    if (!(opts.t_end > opts.t_start)) {
        throw std::invalid_argument(
            "run_transient_trbdf2: t_end must exceed t_start");
    }
    if (!switch_fn) {
        throw std::invalid_argument(
            "run_transient_trbdf2: switch_fn is required (pass an "
            "all-open mask function for uncontrolled circuits)");
    }
    // add-in-kernel-event-losses 3.1: the loss ports' tracker (null: none)
    std::optional<LossTracker> loss_tracker;
    if (!pool.device_losses().empty()) loss_tracker.emplace(graph, pool, "trbdf2");
    LossTracker* const lt = loss_tracker ? &*loss_tracker : nullptr;
    // add-realistic-passives D18 (2): the Bergeron lines' committed past
    // (null: no line, nothing reads or writes it). Read by every solve
    // (accumulate_sources), written once per committed time
    // (device_state_once, the funnel every commit site calls).
    std::optional<pwl::LineHistory> line_history;
    if (!pool.line_pairs().empty()) {
        line_history.emplace(graph, pool);
        if (opts.integrator == 1) {
            const auto& lname = line_history->tau_min_name();
            throw UnsupportedError("trbdf2", "integrator=esdirk43", lname,
                "TransmissionLine",
                "run_transient_trbdf2: integrator='esdirk43' does not run the "
                "transmission line '" + lname + "' yet: its linear far-end "
                "interpolation is second order, below the method's (D18). "
                "Use integrator='trbdf2'.");
        }
    }
    pwl::LineHistory* const lines = line_history ? &*line_history : nullptr;

    // ---- scope census ----
    // Nonlinear devices are fine: each stage becomes a Newton
    // solve on the same companion matrix (they are memoryless
    // resistive I-V elements — no dt appears in their refresh, so
    // nothing about them cares that h varies). The SATURABLE
    // inductor used to be refused here: its stamp divides by the
    // step and its flux history had no snapshot/restore. Both are
    // fixed — the state is now λ(i) with a derived BDF2 stage, and
    // the history snapshots like the other four — so the refusal is
    // gone rather than relaxed.
    // The static Newton chain (smooth / Shockley diodes, MOSFET,
    // IGBT) is the kernel's: a caller that supplies none gets the
    // standard one, so the stages never solve the linear skeleton.
    // The stateful kinds bring their own wrappers below.
    const pwl::NonlinearRefreshFn nl_static =
        pwl::static_device_refresh(pool, nl_refresh, opts.device_path);

    const Real span  = opts.t_end - opts.t_start;
    // Default step ceiling. span/1000 alone is a TRAP on a long
    // run: it is the sampling resolution for every discontinuity
    // the controller cannot see between steps, and it grows with
    // t_end. A 10 ms run of a 100 kHz narrow-pulse source got
    // h_max = 10 µs — one full period — and the engine stepped
    // straight over every pulse: a peak detector read 0 V instead
    // of 9.87 V, silently. So the default also respects the
    // FASTEST periodic source in the circuit: at least 20 steps
    // per period, and at most a third of the narrowest pulse.
    Real h_default = span / Real{1000};
    // the shortest rise / fall of a pulse source (the interpolation test's
    // step floor, tb_error): infinity without one
    Real ramp_min = std::numeric_limits<Real>::infinity();
    // Source breakpoints: the corners of every pulse source and the
    // edges of every PWM voltage source, per period. A step is clamped
    // to land on the next one (like a gate edge), so the error estimate
    // never straddles a jump or a ramp kink: a pulse-driven RC took 32
    // rejects and steps of 1.4e-14 s at its 3.3 us jump (p13b.py).
    struct SourceCorners {
        Real t0, period;   // period 0 = single shot
        std::array<Real, 4> off;
        int n;
        bool wraps = false;   // periodic before t0 too (a PWM's phase); a pulse is flat there
    };
    std::vector<SourceCorners> corners;
    // A pulse voltage source's ramps, as offsets from its start in each period:
    // {t0, period, rise end, fall start, fall end} (the rise starts at offset 0).
    std::vector<std::array<Real, 5>> ramps;
    for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
        if (graph.branch(b_id).kind != topology::BranchKind::Source) {
            continue;
        }
        switch (pool.kind_of(b_id)) {
        case pwl::DevicePool::StoredKind::PWMVoltageSource: {
            const auto& pp = pool.pwm_voltage_source_params(b_id);
            if (pp.frequency > Real{0}) {
                h_default = std::min(
                    h_default, Real{1} / (Real{20} * pp.frequency));
                const Real Tp = Real{1} / pp.frequency;
                SourceCorners c{pp.phase, Tp, {}, 0, true};
                c.off[static_cast<std::size_t>(c.n++)] = Real{0};
                if (pp.duty > Real{0} && pp.duty < Real{1}) {
                    c.off[static_cast<std::size_t>(c.n++)] = pp.duty * Tp;
                }
                corners.push_back(c);
            }
            break;
        }
        case pwl::DevicePool::StoredKind::SineVoltageSource: {
            const auto& sp = pool.sine_voltage_source_params(b_id);
            if (sp.frequency > Real{0}) {
                h_default = std::min(
                    h_default, Real{1} / (Real{20} * sp.frequency));
            }
            break;
        }
        case pwl::DevicePool::StoredKind::PulseVoltageSource: {
            const auto& up = pool.pulse_voltage_source_params(b_id);
            if (up.period > Real{0}) {
                h_default = std::min(
                    h_default, up.period / Real{20});
            }
            if (up.pulse_width > Real{0}) {
                h_default = std::min(
                    h_default, up.pulse_width / Real{3});
            }
            for (const Real rf : {up.rise_time, up.fall_time}) {
                if (rf > Real{0}) ramp_min = std::min(ramp_min, rf);
            }
            SourceCorners c{up.t_start, up.period, {}, 0};
            Real o = Real{0};
            for (const Real d : {Real{0}, up.rise_time, up.pulse_width,
                                 up.fall_time}) {
                o += d;
                if (c.n == 0 || o > c.off[static_cast<std::size_t>(c.n - 1)]) {
                    c.off[static_cast<std::size_t>(c.n++)] = o;
                }
            }
            corners.push_back(c);
            if (up.rise_time > Real{0} || up.fall_time > Real{0}) {
                const Real f0 = up.rise_time + up.pulse_width;
                ramps.push_back({up.t_start, up.period, up.rise_time, f0, f0 + up.fall_time});
            }
            break;
        }
        // add-controlled-source-set: the same caps for the current
        // sources (their corners are also landed on, below).
        case pwl::DevicePool::StoredKind::SineCurrentSource: {
            const Real f = pool.sine_current_source_params(b_id).w.frequency;
            if (f > Real{0}) {
                h_default = std::min(h_default, Real{1} / (Real{20} * f));
            }
            break;
        }
        case pwl::DevicePool::StoredKind::PulseCurrentSource: {
            const auto& up = pool.pulse_current_source_params(b_id).w;
            if (up.period > Real{0}) {
                h_default = std::min(h_default, up.period / Real{20});
            }
            if (up.pulse_width > Real{0}) {
                h_default = std::min(h_default, up.pulse_width / Real{3});
            }
            for (const Real rf : {up.rise_time, up.fall_time}) {
                if (rf > Real{0}) ramp_min = std::min(ramp_min, rf);
            }
            break;
        }
        default: break;
        }
    }
    // A Level-1 MOSFET's or IGBT's gate driven through a resistor into a
    // capacitor ramps over its RC however ideal the driving source's edges:
    // that time constant (the capacitance on the gate node over the
    // conductance on it) joins the ramps, so a slow PWM whose ramp comes
    // from Rg*Cgs is still resolved (a 48 V buck at a 10 ms period, 5 Ohm
    // into 1 nF: turn-off +7.09 % with the 50 ns floor, -1.1 % now).
    {
        using SK = pwl::DevicePool::StoredKind;
        std::vector<Index> gates;
        for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
            if (!pool.is_registered(b_id)) continue;
            const SK k = pool.kind_of(b_id);
            if (k == SK::MosfetLevel1) gates.push_back(pool.mosfet_level1_gate_node(b_id));
            if (k == SK::IgbtLevel1) gates.push_back(pool.igbt_level1_gate_node(b_id));
        }
        if (!gates.empty()) {
            const Index nn_g = static_cast<Index>(graph.num_nodes());
            std::vector<Real> c_n(static_cast<std::size_t>(nn_g), Real{0}), g_n = c_n;
            for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
                if (!pool.is_registered(b_id)) continue;
                const SK k = pool.kind_of(b_id);
                if (k != SK::Resistor && k != SK::Capacitor) continue;
                const Real v = k == SK::Resistor ? pool.resistor_params(b_id).G
                                                 : pool.capacitor_params(b_id).C;
                auto& acc = k == SK::Resistor ? g_n : c_n;
                const auto& br = graph.branch(b_id);
                for (const Index n : {br.from, br.to}) {
                    if (n >= 0 && n < nn_g) acc[static_cast<std::size_t>(n)] += v;
                }
            }
            for (const Index g : gates) {
                if (g < 0 || g >= nn_g) continue;
                const auto gi = static_cast<std::size_t>(g);
                if (c_n[gi] > Real{0} && g_n[gi] > Real{0}) {
                    ramp_min = std::min(ramp_min, c_n[gi] / g_n[gi]);
                }
            }
        }
    }
    // D18 (2): every stage reads the far end at most one delay back, which
    // must be committed: h <= tau_min (circuits with a line only).
    const Real h_max = std::min(opts.h_max > Real{0} ? opts.h_max : h_default,
                                lines ? lines->tau_min()
                                      : std::numeric_limits<Real>::infinity());
    // Span-free floors (update-trbdf2-error-control D3): every floor
    // scales with the resolved ceiling instead of t_end - t_start, as
    // the old span fraction of span_ref = 1000 * h_max. While the
    // ceiling IS span/1000, span_ref is the span itself, so the floors
    // are bit-identical to before (a roundoff-level change of h_chatter
    // tipped a diode bridge into a max_steps grind). The smallest step
    // that still advances the clock bounds h_min from below.
    const Real span_ref = (h_max == span / Real{1000})
        ? span : h_max * Real{1000};
    // The interpolation test's step floor (tb_error): 1e-7 of span_ref, so a
    // Shockley turn-on is not chased to 5e-14 s, but never above 1e-2 of a
    // pulse source's ramp or a gate's RC: span_ref follows the period (h_max = period/20),
    // and a 20 ns gate ramp at a 10 ms period sat under a 50 ns floor, the
    // test silent (+3.4 % / +4.4 % per edge; now -0.25 % / -0.02 %).
    const Real ip_h_floor = std::min(Real{1e-7} * span_ref, Real{1e-2} * ramp_min);
    const Real t_ulp = Real{16} * std::numeric_limits<Real>::epsilon()
        * std::max(std::abs(opts.t_start), std::abs(opts.t_end));
    const Real h_min = opts.h_min > Real{0}
        ? opts.h_min : std::max(t_ulp, span_ref * Real{1e-11});
    if (lines && h_min > lines->tau_min()) {
        const auto& lname = lines->tau_min_name();
        throw UnsupportedError("trbdf2", "h_min", lname, "TransmissionLine", std::format(
            "run_transient_trbdf2: h_min = {} s is longer than the delay {} s of the "
            "transmission line '{}': a step could read its far end from the "
            "future. Use h_min < delay.", h_min, lines->tau_min(), lname));
    }
    // Probe steps are a DIFFERENT quantity from the step floor.
    // A probe is a throwaway solve whose only job is to pin (v, i)
    // and ask the diodes which way they conduct — nothing is
    // committed, so it wants to advance as little time as
    // possible. The accepted-step floor wants the opposite (a
    // committed step at 2C/h = 1e11 S is meaningless). Conflating
    // them cost 1.2 mV and 100x the chatter on a buck when the
    // step floor was raised.
    const Real h_probe_floor = std::min(h_min, span_ref * Real{1e-12});
    const Real gamma = pwl::HistoryState::trbdf2_gamma();
    const Real c1    = pwl::HistoryState::trbdf2_c1();
    const Real c2    = pwl::HistoryState::trbdf2_c2();
    const Real c3    = pwl::HistoryState::trbdf2_c3();
    const Real clte  = pwl::HistoryState::trbdf2_lte_const();

    pwl::HistoryState history(graph, pool);
    pwl::DiodeEventState diodes(graph, pool);
    // A floating island's common mode, lost in each solve at ~eps·C/(h·g_hold) (2 mV per
    // 4 ns step, 78 V on a 2.8 fs edge step): the fixed engine's rule and shift
    // (step/island_cm.hpp), on every stored row. A current injected into a node row
    // (b_extra_fn, a loss port's heat) is not in the resistors' sum: no correction. A switch or
    // diode with both ends in one island is inside it (`inner`: it reads only their difference;
    // tutorial 03's floating secondary, `sec_gnd` up to 1.3e9 V before).
    step::IslandCommonMode cm;
    const bool cm_on = [&]() PULSIM_STEP_DRIVER -> bool {
        return cm.setup(graph, pool, history, diodes,
                        b_extra_fn ? "a b_extra_fn" : !pool.device_losses().empty() ? "device losses" : nullptr,
                        &cm.notes, true, true, true);
    }();
    // An island with a node only a winding brings in (shifted by w < 1 of the island) is
    // corrected at every solve, not only on its stored rows: the raw solve's round-off common
    // mode moves that node by w·alpha only, so a difference across its winding or its diode is
    // off by ~(1 - w)·alpha (eps·C/(h·g): ~5e3 V at 2 fs). Read by a diode it held Dout OFF
    // across a turn-off edge (a 6.3e4 V row); committed as a slot it compounded step to step
    // (1e283 V; two-tie flyback, ulp-perturbed ties). Elsewhere the shift is uniform and the
    // raw solve's differences are exact: those runs keep their solves and steps, bit for bit.
    // An island tied to ground only from winding-only nodes (cm.loose_tied: the flyback tied
    // from sec_pos alone) has its x_g corrected right after stage 1, before stage 2 reads it: a
    // raw x_g's winding current is off by dt/(2L)·(1 - w)·alpha, which stage 2 read as a current
    // source into the winding-only node (sec_gnd 3836 V on a 4.4e-13 s retry; 12 of 801 ulp
    // draws grew without bound, 1.9e37 V). Elsewhere x_g is corrected after stage 2: a corrected
    // x_g moves that node by w·alpha but not the winding's current, breaking its trapezoidal law
    // by G·(1-w)·alpha (5.8e-10 A on a 1.4 ps landing; on a DCM flyback tied from sec_pos and
    // vout, 786 V rows after a Dout event on 24 of 61 ulp draws).
    // esdirk43 keeps the stored-row correction (all its stages raw, so consistent; 0 of 301
    // single-tie draws diverge). Corrected at every stage it takes the initial h (t_end·1e-5)
    // straight after the t = 0 edge on every draw, over the island's ~2e-11 s L_leak/R_tie mode:
    // R(z) ~ 4.5e-3 of the 11.3 V jump stays in the 20 ns row (0.051 V), below its state estimate.
    // A floating capacitor group held by resistors, leaks and inductors (step/weak_group_cm.hpp):
    // each probe-sized linear solve is shifted onto the group's cut-branch KCL. Off with an
    // island correction (cm_on) or a current injected into a node row.
    step::WeakGroupCM wg;
    const bool wg_on = [&]() PULSIM_STEP_DRIVER -> bool {
        return !cm_on && !b_extra_fn && pool.device_losses().empty() && wg.setup(graph, pool, history);
    }();
    const bool cm_u = cm_on && !cm.u_node.empty() && opts.integrator == 0;
    const bool cm_g1 = cm_u && cm.loose_tied;   // x_g corrected before stage 2 reads it
    // the largest capacitor with an end in a corrected island (its probe-noise rule, below)
    const Real cm_c = [&]() -> Real {
        Real c = 0;
        if (!cm_u) return c;
        const auto in_isl = [&](Index v) {
            return v >= 0 && v < static_cast<Index>(cm.sn.size()) && cm.sn[static_cast<Size>(v)] >= 0;
        };
        for (const auto& e : history.entries()) {
            if (e.kind == pwl::DevicePool::StoredKind::Capacitor && (in_isl(e.from) || in_isl(e.to))) {
                c = std::max(c, e.C_or_L);
            }
        }
        return c;
    }();
    // m: the mode the row was solved under, dt_f: its trapezoidal companion's dt (0: its
    // states held, as the diode right limit's). A node only a winding brings into the island,
    // tied by a resistor (the two-tie flyback's sec_pos), shifts by its weight: its tie, its
    // diode and its winding's dt_f/(2L) (sec_gnd 1058 V off on a 2 fs row before)
    Real cm_amax = 0;   // the largest common mode removed since trap_solve began (its round-off)
    auto island_cm = [&](Vector& xs, const SwitchStateMask& m, Real dt_f) PULSIM_STEP_DRIVER {
        cm.apply(xs, pool, nullptr, &m, nullptr, nullptr, dt_f);
        if (cm.alpha.size() > 0) cm_amax = std::max(cm_amax, cm.alpha.cwiseAbs().maxCoeff());
    };
    // a row stored from a vector that is also a Newton warm start or a crossing signal:
    // shift a copy (those keep the solve's own values, as before)
    Vector x_cm;
    auto cm_row = [&](const Vector& xs, const SwitchStateMask& m, Real dt_f) PULSIM_STEP_DRIVER -> const Vector& {
        x_cm = xs;
        cm.apply(x_cm, pool, nullptr, &m, nullptr, nullptr, dt_f);
        return x_cm;
    };
    // an event's right side for the hooks (a stored row): out of line, the edge path is hot
    auto ev_row = [&](const Vector& xs, const SwitchStateMask& m, Real dt_f) PULSIM_STEP_DRIVER -> const Vector& {
        return cm_on ? cm_row(xs, m, dt_f) : xs;
    };
    // Bits the solver owns outright; a gated device's bit is its gate,
    // driven by switch_fn (add-pwl-igbt-and-thyristor).
    const SwitchStateMask diode_owned =
        diodes.diode_owned_bits().overlay(SwitchStateMask(
            static_cast<std::size_t>(graph.num_switches())),
            diodes.gated_bits());
    const bool has_diodes = diodes.entries().size() > 0;
    // add-branch-form-ideal-switch D3/D4 on this engine: the per-mode
    // structural pass (named refusals; ON ideal diodes closing a stiff loop
    // released OFF) and the re-initialisation record, shared with the fixed
    // engine. Inactive, and free, without an ideal branch-form element.
    pwl::BranchStructureChecker structure{graph, pool, "trbdf2"};
    pwl::ReinitTracker reinit{graph, pool, structure.active()};
    std::vector<Index> loop_released;
    Real loop_release_t = -std::numeric_limits<Real>::infinity();
    Size n_loop_releases = 0;
    const Real* t_now = nullptr;   // the step loop's clock, once it exists

    const Size state_size = pool.state_size(graph);
    Vector x = Vector::Zero(static_cast<Index>(state_size));
    // add-variable-nominal-and-units 3.1: the declared run's absolute floors
    // (detail_trbdf2::NominalFloors), made where the start code first reads a tolerance;
    // null when nothing is declared, and every site then reads opts.atol itself, bit for bit.
    std::unique_ptr<detail_trbdf2::NominalFloors> nomf;
    const auto atol_k = [&](Index k) { return nomf ? nomf->u[static_cast<Size>(k)] : opts.atol; };
    const auto atol_of = [&](const pwl::HistoryEntry& e) { return nomf ? nomf->of(e) : opts.atol; };
    const auto atol_v = [&](Index a, Index b) { return nomf ? nomf->across(a, b) : opts.atol; };
    const auto atol_i = [&](Index a, Index b) { return nomf ? nomf->through(a, b) : opts.atol; };
    if (initial_state.has_value()) {
        if (initial_state->size()
            != static_cast<Index>(state_size)) {
            throw std::invalid_argument(
                "run_transient_trbdf2: initial_state has size "
                + std::to_string(initial_state->size())
                + ", expected " + std::to_string(state_size));
        }
        x = *initial_state;
        history.seed_from_dc_op(x);
    }
    // The five stateful-device histories as one object
    // (add-unified-device-interface step 1); seeded from initial_state,
    // then the snapshot, which WINS: it is the state. Each is committed
    // only on ACCEPT under the rule its last solve stamped, so a
    // rejected step never touches them and no rollback is needed.
    pwl::StatefulHistories hs;
    hs.get<pwl::ExternalDeviceHistory>().set_start_time(opts.t_start);   // ctx->t of init
    // #31 device_state once per committed time: every commit site fires it,
    // and the iteration's end (tw_on_step) only if its last commit did not
    Real ds_t = std::numeric_limits<Real>::quiet_NaN();
    const bool hook_ds = hooks != nullptr && hooks->has_device_state();   // run-invariant
    auto device_state_once = [&](Real tc, const Vector& xc) {
        if (lines) lines->commit(tc, xc);   // D18: the one write (a repeat is ignored)
        if (!hook_ds || tc == ds_t) return;
        ds_t = tc;
        hooks->device_state(tc, xc, hs);
    };
    hs.init(graph, pool);
    hs.set_path(opts.device_path, graph, pool, "run_transient_trbdf2");
    blockchain::ContinuousRuntimeState cont_rt;
    if (cont_chain) cont_chain->compile();
    const bool has_cont = cont_chain != nullptr && cont_chain->has_continuous();
    if (has_cont) {
        cont_rt.init(&cont_chain->continuous_subgraph());
        hs.bind_continuous(&cont_rt, &cont_chain->signals(), /*inline_pwa=*/false, opts.t_start);
    }
    if (initial_state.has_value()) hs.seed_from_dc_op(x);
    if (resume_from != nullptr) {
        if (!resume_from->valid) {
            throw std::invalid_argument(
                "run_transient_trbdf2(resume_from=...): the snapshot "
                "is not valid — it came from a run that produced none "
                "(an aborted run, or a SolverSnapshot() built by hand "
                "and never populated).");
        }
        if (resume_from->x.size() != static_cast<Index>(state_size)) {
            throw std::invalid_argument(
                "run_transient_trbdf2(resume_from=...): the snapshot's "
                "state vector has "
                + std::to_string(resume_from->x.size())
                + " entries but this circuit has "
                + std::to_string(state_size)
                + " — it belongs to a different circuit.");
        }
        // Resume WINS over initial_state: the snapshot is the state.
        x = resume_from->x;
        // the device-state layout check comes before the mode bits
        hs.load(*resume_from, history, "run_transient_trbdf2");
        if (has_cont) {
            if (!resume_from->continuous_control_state.empty()) {
                cont_rt.deserialize(resume_from->continuous_control_state);
            } else {
                cont_rt = cont_chain->continuous_state();
            }
        }
        const auto& pre = resume_from->pre_edge_dev_state;
        if (hook_ds && resume_from->post_edge_derivatives
            && pre.size() == resume_from->dev_state.size() && !pre.empty()) {
            // row 0 is the left-limit row: read from the pre-edge state (#68);
            // out of line: its copies stay out of the run's main function
            [&]() PULSIM_STEP_DRIVER {
                SolverSnapshot s0 = *resume_from;
                s0.dev_state = pre;
                pwl::HistoryState h0 = history;
                auto hs0 = hs;
                hs0.load(s0, h0, "run_transient_trbdf2");
                hooks->device_state_at_start(opts.t_start, x, hs0, &h0);
            }();
        } else if (hook_ds) {
            hooks->device_state_at_start(opts.t_start, x, hs);
        }
        if (!resume_from->mask.empty()) {
            diodes.restore_on_bits(resume_from->mask);
        }
        // the turn-off bands (empty: an older snapshot, rebuilt from the first commits)
        diodes.restore_band(resume_from->diode_band);
    }
    if (lines) {   // D18 (4): the snapshot's past, else constant (seeded state) or at rest
        if (resume_from != nullptr) {
            lines->restore(resume_from->line_state, "run_transient_trbdf2",
                           opts.t_start - resume_from->t);
        } else {
            lines->start(opts.t_start, x, initial_state.has_value());
        }
    }
    if (has_cont) {
        if (resume_from == nullptr) {
            cont_rt.sg->settle_modes(x, cont_rt.xc_n, cont_chain->signals(), opts.t_start,
                                     cont_rt.regions, cont_rt.cmp_states,
                                     /*settle_comparators=*/true, Real{1e-12});
            cont_rt.refresh_derivatives(x, cont_chain->signals(), opts.t_start, false);
        }
        cont_chain->sync_continuous_signals(opts.t_start, cont_rt.cont_vals, /*record=*/true);
    }

    // The built-in sources' rows (refactor-unified-transient-stepper
    // group 1): step::SourceAccumulator, shared with run_transient and the
    // DSED adapter. Its per-row `0 + (−v)` adds equal the dense per-kind
    // passes this replaced bit for bit: `out` is a zeroed buffer plus
    // b_extra_fn, never −0.0 (DECISIONS 21).
    step::SourceAccumulator src_acc{pool, graph};
    Vector b_src, b_stage, x_g, x_1, x_trial, x_be;
    const bool has_iwave = src_acc.has_current_waveforms();

    // Source-only overlay at time `at_t` (no history terms).
    auto accumulate_sources = [&](Real at_t, Vector& out) {
        out.setZero(static_cast<Index>(state_size));
        if (b_extra_fn) {
            out += b_extra_fn(at_t);
        }
        src_acc.add(pool, graph, out, at_t, Real{0});
        if (lt) lt->inject(out);   // the heat owed, on every solve
        if (lines) lines->inject(out, at_t);   // the waves tau ago (D18)
    };

    // ---- the single solve point ----
    // Linear circuits go through the cache (one numeric factor per
    // (mask, dt), symbolic analysis retained). With nonlinear
    // devices each solve becomes a Newton loop on an assembled
    // companion — no factor is wasted, because Newton refactorizes
    // J_lin + J_nl every iteration anyway, so the segment is only
    // a carrier for (J, b). Both TR-BDF2 stages of a step use the
    // SAME dt = γh, so the assembly is reused between them.
    // ---- charge-based Coss across the two stages ----
    // Stage 1 is trapezoidal at gamma*h; stage 2 needs the BDF2
    // CHARGE history term. The conductance is identical in both
    // (c1/h = 2/(gamma*h)), which is why one factor still serves
    // the pair — but the history term is not, and stamping the
    // trapezoidal one in a BDF2 stage would converge to the wrong
    // answer with every outward sign of health.
    // One step context for every stateful stamp (add-unified-device-
    // interface step 2): every solve, probe and landing sets it once, so
    // no stamp can read a step that this solve did not set.
    pwl::StepCtx step_ctx{Real{0}, pwl::TrBdf2Stage::Trapezoidal, opts.t_start};
    const pwl::NonlinearRefreshFn nl_effective = pwl::build_device_refresh(
        nl_static, hs, step_ctx, /*sat_increment_form=*/true);

    // The last failed Newton solve, formatted only when a run aborts on it
    // (6.3, DECISIONS 41): the plain failures as data, a thrown one (LM,
    // structural singularity, a device refresh) as its text.
    struct NewtonLastError {
        pwl::NewtonFailure first, retry;
        std::string first_text, retry_text;
        bool retried = false;   // "; retried from the linear solve: " + retry
        [[nodiscard]] bool empty() const {
            return !first && first_text.empty() && !retried;
        }
        void clear() {
            first.kind = retry.kind = pwl::NewtonFailure::Kind::None;
            first_text.clear(); retry_text.clear(); retried = false;
        }
        void set(const pwl::NewtonFailure& f) {
            first = f; first_text.clear(); retried = false;
        }
        void set(const char* what) {
            first = {}; first_text = what; retried = false;
        }
        void set_retry(const pwl::NewtonFailure& f) {
            retry = f; retry_text.clear(); retried = true;
        }
        void set_retry(const char* what) {
            retry = {}; retry_text = what; retried = true;
        }
        PULSIM_STEP_DRIVER std::string str(const topology::Graph& g,
                                           const pwl::DevicePool& p) const {   // abort only: out of line
            std::string s = first ? first.message(g, p) : first_text;
            if (retried) {
                s += "; retried from the linear solve: ";
                s += retry ? retry.message(g, p) : retry_text;
            }
            return s;
        }
    };
    // On the heap, once per run: ~380 bytes per copy in these frames cost
    // the linear default path +0.1–0.27 % instructions per step.
    // [0] the record, [1] / [2] the two probe sites' saved copies.
    const auto newton_last_error_box = std::make_unique<NewtonLastError[]>(3);
    NewtonLastError& newton_last_error = newton_last_error_box[0];
    // Roundoff acceptance (add-newton-roundoff-acceptance), on for every
    // transient solve here: stages, probes, landings. Copied to the
    // result at the end.
    pwl::NewtonRoundoffAcceptance newton_roundoff;
    newton_roundoff.enabled = opts.newton_roundoff_acceptance;
    newton_roundoff.judge_own_scale = true;   // DECISIONS 12; pwl keeps 2.1.0's test
    newton_roundoff.cap_by_row_rounding = true;
    newton_roundoff.max_consecutive = opts.newton_roundoff_budget;
    Size ro_accepts = 0;
    Real ro_omega_max = 0;
    Index ro_row = kInvalidIndex;
    // Until the first accepted step a failed Newton solve is retried from
    // the consistent row 0 (when it differs from the start), then once from
    // the step's linear solve (solve_dispatch).
    bool newton_at_start = true;
    Vector nl_start_x;
    const Vector* nl_row0 = nullptr;   // row 0 once solved (row0s, below)
    Size n_newton_start_retries = 0;
    pwl::PwlSegment nl_seg;
    // One stamp-slot template for every assembly the engine does itself
    // (Newton carrier, round-off bounds): values bit-equal to
    // assemble_segment + compress_in_place, without its per-call
    // allocation (24 % of the bridge rectifier's run time).
    pwl::SegmentAssembler seg_asm;
    pwl::NewtonWorkspace newton_ws;   // one Newton analysis per pattern per run
    newton_ws.deep_backtrack = true;  // the follower IGBT's probe 2-cycle (nonlinear_solve.hpp)
    // add-parameter-sensitivities group 5: the stage recurrence (step/
    // sensitivity.hpp); off (no params) it is one test per stage.
    step::StageSensitivity sens{graph, pool, opts.sensitivities, "trbdf2",
                                opts.tol_newton_dx};
    if (sens.on()) {
        if (resume_from != nullptr) {
            throw UnsupportedError("trbdf2", "sensitivities", "", "",
                "sensitivities with resume_from: the sensitivity state is not "
                "part of a snapshot; run from the start.");
        }
        sens.refuse_setup(lt != nullptr, static_cast<bool>(nl_refresh),
                          opts.enable_newton_lm);
        sens.start(opts.t_start, x);
    }
    Real nl_seg_dt = Real{-1};
    topology::SwitchStateMask nl_seg_mask(
        static_cast<std::size_t>(graph.num_switches()));
    bool nl_seg_valid = false;
    // the sensitivity of a converged stage, on the factor it solved with
    // (the Newton workspace's, or the cache's resident one for (m, fdt))
    auto sens_stage = [&](int s, const step::StagePsi& psi, const SwitchStateMask& m,
                          Real fdt, const Vector& X, Real tx) {
        if (nl_effective) {
            sens.stage(s, psi, m, X, tx, sens.newton_factor(newton_ws, tx), &nl_seg.J);
        } else {
            sens.stage(s, psi, m, X, tx, cache.resident_factor(m, fdt), nullptr);
        }
    };
    // A probe-sized linear solve (h <= span_ref·1e-6, the probe ladder's cap) is
    // refined on the resident factor until its componentwise backward error
    // reaches 64 eps or stops falling (at most kRefineSteps steps) when its mask
    // leaves a node group held to ground by OFF leaks below step::kWeakHold and
    // inductors only (step/inductor_held.hpp) or the run has a
    // branch-form switch; any other solve refines its trapezoidal probe /
    // landing solves once (the post-edge samples and landings it stores) and not
    // its stage solves: measured 2026-12-17 on synchronous_flyback, 32 730 such
    // stage refinements changed no unknown by more than 6e-9 relative, and cost
    // +38 % wall time (half_bridge_transformer_dc +28 %: only the source
    // current's 2C/h round-off moved). At such a step
    // the inductor row carries 2L/h (1e12 at 2e-15 s) and a unit entry on its
    // nodes, so partial pivoting takes it as a node column's pivot and the node's
    // KCL comes back as a difference of 2L/h·i_L terms (3.4e-6 A on a 0.59 A
    // inductor, measured; refined: 4e-17 A). Under such a mask every solve, not
    // only the trapezoidal ones, and to 64 eps, not 1e-9: a node group held only by its
    // inductors' h/(2L) (a VSI star with a leg in its dead band) turns a KCL
    // residual r into a common-mode error r·2L/(3h); a stage solve at 4e-13 s
    // with a backward error of 1e-9 (|r| ~ 1e-9·13 A) read the star at 1e5 V,
    // one refinement step from 1e-11 still left 1.25e-12 (1.3e4 V at 2.6e-15 s).
    // A step is kept only if it lowers the backward error.
    const Real h_refine = nl_effective ? Real{-1} : span_ref * Real{1e-6};   // -1: never
    // only a probe-sized linear solve takes the out-of-line path below: every
    // other linear solve keeps the inline one
    const bool nl_path = static_cast<bool>(nl_effective);
    Size n_refine_applied = 0, n_refine_rejected = 0;
    step::RefineWork refine_work;   // sized on the first probe solve, reused
    Vector refine_b;
    constexpr int kRefineSteps = 4;   // 2.6e-15 s VSI star: 1e-11 -> 1.25e-12 -> eps in 3
    const bool refine_all = pool.num_branch_switches() > 0;
    // per mask, once; the last mask asked answers without a hash
    std::unordered_map<topology::SwitchStateMask, bool> weak_masks;
    const std::pair<const topology::SwitchStateMask, bool>* last_weak = nullptr;
    auto weakly_held = [&](const topology::SwitchStateMask& m) {
        if (refine_all) return true;
        if (last_weak == nullptr || !(last_weak->first == m)) {
            if (weak_masks.size() >= 256) weak_masks.clear();
            auto it = weak_masks.find(m);
            if (it == weak_masks.end())
                it = weak_masks.emplace(m, step::weakest_leak_hold(graph, pool, m)
                                               < step::kWeakHold).first;
            last_weak = &*it;   // stable until the clear above
        }
        return last_weak->second;
    };
    auto refine_probe = [&](const topology::SwitchStateMask& m, Real dt,
                            const Vector& b_ex, Vector& xs, bool trap) PULSIM_STEP_DRIVER {
        const bool full = weakly_held(m);
        if (!full && !trap) return;
        const Vector* bc = nullptr;
        const sparse::DirectSolver* f = nullptr;
        const sparse::Matrix* J = cache.resident_event_matrix(m, dt, &bc, &f);
        if (J == nullptr || f == nullptr) return;
        refine_b = -(*bc + b_ex);
        auto res = step::refine_once_checked(*J, refine_b, *f, xs, refine_work);
        if (res == step::Refined::Rejected) ++n_refine_rejected;
        if (res != step::Refined::Applied) return;
        // A step that more than doubles the solution is not a correction: refinement converges
        // only while kappa·eps < 1, and then |dx| <= kappa·eps·|x|. It is the factor's near-null
        // direction amplified, which omega cannot see (its |J|·|x| grows with x). llc_fb's
        // floating secondary (held by Rt's 1e-6 S against 2L/h ~ 1e10 at 6e-15 s stage solves)
        // went 400 V -> 1.7e7 V at omega 4.5e-16, then 1e14 V rows, and its diode signals lost
        // their digits (averages scattered by 0.2 % for a 0.1 % rtol change). The previous
        // iterate is in refine_work.x1 (refine_once_checked swapped it out).
        const Real x_cap = Real{2} * refine_work.x1.cwiseAbs().maxCoeff();
        const auto runaway = [&] {
            if (xs.cwiseAbs().maxCoeff() <= x_cap) return false;
            xs.swap(refine_work.x1);
            return true;
        };
        if (runaway()) {
            ++n_refine_rejected;
            return;
        }
        ++n_refine_applied;
        for (int k = 1; full && k < kRefineSteps && res == step::Refined::Applied; ++k) {
            res = step::refine_once_checked(*J, refine_b, *f, xs, refine_work);
            if (res == step::Refined::Applied && runaway()) return;
        }
    };
    // Returns false when Newton did not converge. The caller
    // REJECTS the step and shrinks h — which is a thing only a
    // variable-step engine can do, and it is why this engine
    // finishes circuits the fixed one aborts on (measured: an
    // ideal-Shockley flyback with a kV leakage spike, which the
    // fixed engine cannot take even split into 64 sub-steps).
    auto solve_dispatch = [&](const topology::SwitchStateMask& m,
                               Real dt_use, const Vector& b_ex,
                               Vector& out_x, bool trap) -> bool {
        return step::dispatch_solve(nl_path || dt_use <= h_refine,
            [&] { cache.solve_at(m, dt_use, b_ex, out_x); },   // solve-point
            [&]() PULSIM_STEP_DRIVER -> bool {   // out of line: the default path keeps its layout
        if (!nl_effective) {   // a probe-sized linear solve
            cache.solve_at(m, dt_use, b_ex, out_x);   // solve-point
            refine_probe(m, dt_use, b_ex, out_x, trap);
            if (wg_on) [[unlikely]] {
                const Vector* bc = nullptr;
                const sparse::DirectSolver* f = nullptr;
                if (const sparse::Matrix* J = cache.resident_event_matrix(m, dt_use, &bc, &f)) wg.apply(out_x, m, *J);
            }
            return true;
        }
        if (!nl_seg_valid || nl_seg_dt != dt_use
            || !(nl_seg_mask == m)) {
            seg_asm.assemble(graph, pool, m, dt_use, nl_seg.J,
                             nl_seg.b_constant);
            nl_seg.state_size = state_size;
            nl_seg_dt = dt_use;
            nl_seg_mask = m;
            nl_seg_valid = true;
        }
        pwl::NewtonFailure nf;   // a failed solve: data, no throw (6.3)
        try {
            Vector xr = pwl::solve_with_newton_b_extra(   // solve-point
                nl_seg, nl_effective, graph, pool, /*x_init=*/out_x,
                b_ex, opts.max_newton_iterations,
                opts.tol_newton_dx, opts.tol_newton_res,
                opts.enable_newton_line_search,
                opts.enable_newton_lm, &newton_ws, &newton_roundoff, &nf);
            if (!nf) {
                out_x = std::move(xr);
                if (newton_roundoff.accepted) {
                    ++ro_accepts;
                    if (newton_roundoff.omega >= ro_omega_max) {
                        ro_omega_max = newton_roundoff.omega;
                        ro_row = newton_roundoff.row;
                    }
                }
                return true;
            }
            newton_last_error.set(nf);
        } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
            throw;   // a run budget: never retried at a smaller h
        } catch (const std::runtime_error& e) {
            newton_last_error.set(e.what());
        }
        if (!newton_at_start) return false;
        // The start x keeps its algebraic unknowns at zero (row 0 is only
        // recorded): a gate source floating on a capacitance-free switch node
        // reads 12 V off its own constraint there, and with the diode at 0 V
        // and the MOSFET off nothing holds that node, so the factor collapsed
        // and LM stalled at every h down to h_min, decided by round-off (51
        // of 61 draws, update-3.0-follow-ups 13.26). Row 0 is that start's
        // algebraic part solved with its states held: the step's h -> 0 limit.
        if (nl_row0 != nullptr && nl_row0->size() == out_x.size() && *nl_row0 != out_x) {
            try {
                Vector xr = pwl::solve_with_newton_b_extra(   // solve-point
                    nl_seg, nl_effective, graph, pool, *nl_row0, b_ex,
                    opts.max_newton_iterations, opts.tol_newton_dx,
                    opts.tol_newton_res, opts.enable_newton_line_search,
                    opts.enable_newton_lm, &newton_ws, &newton_roundoff, &nf);
                if (!nf) {
                    out_x = std::move(xr);
                    ++n_newton_start_retries;
                    if (newton_roundoff.accepted) {
                        ++ro_accepts;
                        if (newton_roundoff.omega >= ro_omega_max) {
                            ro_omega_max = newton_roundoff.omega;
                            ro_row = newton_roundoff.row;
                        }
                    }
                    return true;
                }
            } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                throw;
            } catch (const std::runtime_error&) {
                // the linear-solve retry below, as before
            }
        }
        // From the run's start state the round-off acceptance measures
        // each row against the magnitudes it sums AT THAT STATE: a zero
        // start has none of the 2C/h·v terms whose round-off the
        // residual is (48 V behind 1 µF at h_min: 4.8e-6 A against a
        // scale of 48), so a solve converged in dx to 7e-16 V was
        // refused at every h. Retried once from the step's linear solve
        // (the nonlinear laws left out): a start whose terms are the
        // residual's. That start can still be far off (a diode law at
        // 48 V scales its row to 1e9 A), so a round-off acceptance from
        // it is re-measured by one more solve from the converged state.
        try {
            cache.solve_at(m, dt_use, b_ex, nl_start_x);   // solve-point
            if (!nl_start_x.allFinite()) return false;
            Vector xr = pwl::solve_with_newton_b_extra(   // solve-point
                nl_seg, nl_effective, graph, pool, nl_start_x, b_ex,
                opts.max_newton_iterations, opts.tol_newton_dx,
                opts.tol_newton_res, opts.enable_newton_line_search,
                opts.enable_newton_lm, &newton_ws, &newton_roundoff, &nf);
            if (nf) {
                newton_last_error.set_retry(nf);
                return false;
            }
            out_x = std::move(xr);
            if (newton_roundoff.accepted) {
                nl_start_x = out_x;
                xr = pwl::solve_with_newton_b_extra(   // solve-point
                    nl_seg, nl_effective, graph, pool, nl_start_x, b_ex,
                    opts.max_newton_iterations, opts.tol_newton_dx,
                    opts.tol_newton_res, opts.enable_newton_line_search,
                    opts.enable_newton_lm, &newton_ws, &newton_roundoff, &nf);
                if (nf) {
                    newton_last_error.set_retry(nf);
                    return false;
                }
                out_x = std::move(xr);
            }
        } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
            throw;
        } catch (const std::runtime_error& e2) {
            newton_last_error.set_retry(e2.what());
            return false;
        }
        ++n_newton_start_retries;
        if (newton_roundoff.accepted) {
            ++ro_accepts;
            if (newton_roundoff.omega >= ro_omega_max) {
                ro_omega_max = newton_roundoff.omega;
                ro_row = newton_roundoff.row;
            }
        }
        return true;
            });
    };

    // D3 on mode `m` (cached per mode): a floating island or an ideal
    // voltage loop of gated elements is refused by name; an ON ideal diode
    // that closes a loop of sources and closed ideal elements is turned OFF
    // (its only consistent state there: the CCM turn-on edge of an ideal
    // buck) and `m` re-formed. The same diode released twice at one instant
    // means the loop forward-biases it: refused (DECISIONS #12, #13 H1).
    auto settle_mode = [&](SwitchStateMask& m) {
        if (!structure.active()) return;
        const Real now = t_now != nullptr ? *t_now : opts.t_start;
        if (now != loop_release_t) {
            loop_released.clear();
            loop_release_t = now;
        }
        for (;;) {
            const auto& ms = structure.check(m, true);
            if (ms.loop_diodes.empty()) return;
            for (std::size_t q = 0; q < ms.loop_diodes.size(); ++q) {
                const Index d = ms.loop_diodes[q];
                if (std::find(loop_released.begin(), loop_released.end(), d)
                    == loop_released.end()) {
                    continue;
                }
                throw UnsupportedError(
                    "trbdf2", "ideal_voltage_loop",
                    std::string(graph.branch_name(d)), "Diode",
                    std::format(
                        "engine 'trbdf2': at t = {:.9g} the ideal diode '{}' (R_on "
                        "= 0) closes a loop of voltage sources and closed ideal "
                        "elements in mode {} (loop: {}), and the loop "
                        "forward-biases it (turned OFF, it turned back ON): its "
                        "current is undefined. Give it R_on > 0.",
                        now, graph.branch_name(d), m.to_string(),
                        ms.loop_texts[q]));
            }
            std::vector<bool> bits = diodes.snapshot_on_bits();
            const auto ents = diodes.entries();
            for (const Index d : ms.loop_diodes) {
                loop_released.push_back(d);
                for (Size q = 0; q < ents.size(); ++q) {
                    if (ents[q].branch_id != d) continue;
                    bits[q] = false;
                    m.set(ents[q].switch_idx, false);
                }
            }
            diodes.restore_on_bits(bits);
            ++n_loop_releases;
        }
    };

    auto raw_mask_at = [&](Real at_t) {
        SwitchStateMask m = switch_fn(at_t);
        if (has_diodes) {
            m = diodes.combine(m);
        }
        return m;
    };

    auto mask_at = [&](Real at_t) {
        SwitchStateMask m = raw_mask_at(at_t);
        settle_mode(m);
        return m;
    };

    // One TRAP solve over `dt` from the current committed state —
    // used for event localization trials, the event-landing
    // sub-step, and the zero-time initial-bit settle.
    auto trap_solve = [&](const SwitchStateMask& m, Real t0, Real dt,
                           Vector& out_x) -> bool {
        // EVERY trapezoidal solve tells the stateful devices which
        // step it is taking. The linear part always received `dt`
        // through compute_b_extra / solve_dispatch, but the Coss,
        // Lauritzen, IGBT-tail, PMSM and saturable-inductor stamps
        // read the step context, which the step loop assigns only
        // after this point — so the zero-time diode settle above the
        // loop, and every probe / landing solve inside it, stamped
        // those devices with h = 0 (the settle) or with the PREVIOUS
        // stage's h (the probes). A saturable inductor or a PMSM in
        // any circuit with a diode divided by zero in the settle and
        // took the process down (SIGSEGV, measured); a Coss produced
        // NaN diode bits in silence, because the settle discards the
        // solve's return value. Setting it here, at the one
        // choke point all trapezoidal solves pass through, is the
        // same fix run_transient applies to its `step_ctx`.
        // the single solve point (refactor-unified-transient-stepper
        // group 2): the stage's step context (t0 + dt: the external
        // devices' ctx->t), then the right-hand side and the dispatch
        cm_amax = 0;
        const bool ok = step::solve_stage(
            step_ctx, step::Trapezoidal::stage(dt), t0 + dt, [&] {
                history.compute_b_extra(dt, b_stage);
                accumulate_sources(t0 + dt, b_src);
                b_stage += b_src;
                return solve_dispatch(m, dt, b_stage, out_x, /*trap=*/true);
            });
        if (stats_out) { ++stats_out->n_solves; }
        if (ok && cm_u) [[unlikely]] island_cm(out_x, m, dt);   // before a diode or a slot reads it
        return ok;
    };

    // A probe retaken LONGER (probe_solve's ladder) and committed as a step: the
    // committed state is a backward-Euler step over dt from the start, not the
    // probe's trapezoid, which reads the PRE-edge derivative slot and so carries
    // dt/2 of the old slope (a 200 A cut into a diode clamp, the probe retaken to
    // 5e-11 s: I(L1) 2.7e-4 of range off pwl at every rtol; at 1 kV and
    // tol_newton_dx 1e-13, rtol 1e-8: 2.36e-5 -> 4.6e-6). Backward Euler over dt is the trapezoid
    // over 2 dt from zero slots, with the sources at t0 + dt. False (the history
    // restored): the caller keeps the probe.
    std::vector<pwl::HistoryEntry> be_keep, be_zero;
    auto be_probe_step = [&](const SwitchStateMask& m, Real t0, Real dt,
                             Vector& out_x) -> bool {
        history.snapshot_into(be_keep);
        be_zero = be_keep;
        for (auto& e : be_zero) {
            (e.kind == pwl::DevicePool::StoredKind::Capacitor ? e.i_prev : e.v_prev) = Real{0};
        }
        history.restore(be_zero);
        bool ok = false;
        try {
            ok = trap_solve(m, t0 - dt, Real{2} * dt, out_x) && out_x.allFinite();
        } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
            // Not a fallback to the trapezoid: the budget counts round-off
            // accepts across solves, so the probe that passed was itself
            // the run's last counted accept; the next solve would meet the
            // same budget.
            history.restore(be_keep);
            throw;
        } catch (const std::runtime_error&) {
            ok = false;
        }
        history.restore(be_keep);
        return ok;
    };

    // ---- probe solves: a conditioning floor learned on demand ----
    // A probe (the zero-time diode settle, every cascade) is a trap
    // step of h_probe_floor = span·1e-12, whose capacitor companion is
    // 2C/h: 470 µF at 6e-14 s is 1.6e10 S. A subnet tied to the rest of
    // the circuit only through OFF diodes (g_off = 1e-9 S) — a bridge
    // rectifier whose DC side floats — then has a common-mode pivot
    // 1e-19 of the diagonal, and the factorization refuses it
    // ("numerically singular ... node dn"), measured on a 325 V bridge
    // with 470 µF across a floating dc_pos/dc_neg. engine='pwl' runs the
    // same circuit because its dt (1e-6) keeps the companion at 940 S,
    // and no regularizing tie cures it here: a 1 GΩ tie adds 1e-9 S,
    // a 1 MΩ one 1e-6 S, both still below eps against 1.6e10 S. A
    // probe only pins (v, i) to ask the diodes which way they
    // conduct, so a longer probe is still a probe: on a singular
    // factorization retry at 100x the step, up to span·1e-6 (and never
    // past 1 % of h_max), and keep the step that worked as this run's
    // probe floor so the failure is paid once, not at every cascade.
    Real h_probe_learned = Real{0};
    // The learned step floor below which a step's factorization is
    // singular, per step-start mode (the island it comes from exists in
    // that mode only; see stage 1). h_cond: the current mode's (0 = none).
    std::unordered_map<SwitchStateMask, Real> h_cond_by_mode;
    constexpr Size kGrindSteps = 200'000;
    Size grind_n0 = 0;
    Real grind_t0 = opts.t_start;
    Real h_cond = Real{0};
    // Step and outcome of the last probe (the post-event refresh
    // reads the capacitor current back through this step).
    Real last_probe_dt = Real{0};
    bool last_probe_ok = false;
    Size n_probe_newton_retries = 0;
    auto is_singular_error = [](const std::runtime_error& e) {
        return std::string(e.what()).find("numerically singular")
               != std::string::npos;
    };
    // A probe whose NEWTON solve fails (a flux row's 2L/h at a 1e-16 s
    // probe puts one ulp of current far above the absolute tolerances)
    // climbs the same ladder: its out_x is the warm start, not a
    // solution, and deciding diode bits on it was a silent wrong answer
    // (a saturable buck inductor lost 10 A at a turn-off edge: the
    // cascade never turned the freewheeling diode on). A probe that
    // still fails at the cap returns false; no caller may read out_x.
    auto probe_solve = [&](const SwitchStateMask& m, Real t0, Real dt,
                            Vector& out_x) -> bool {
        Real dt_try = std::max(dt, h_probe_learned);
        const Real dt_cap = std::max(
            dt_try, span_ref * Real{1e-6});
        const Vector x_warm = out_x;
        bool learn_next = false;
        bool near_retried = false;
        for (;;) {
            bool ok = false, singular = false;
            try {
                ok = trap_solve(m, t0, dt_try, out_x);
                // Only a singular factor is learned: it is a property
                // of the mask and the companion size; a Newton failure
                // depends on the state and is retried per probe.
                if (ok && learn_next && dt_try > h_probe_learned) {
                    h_probe_learned = dt_try;
                }
            } catch (const std::runtime_error& e) {
                if (!is_singular_error(e)) {
                    throw;
                }
                if (dt_try >= dt_cap) {
                    // Every probe step up to the cap is below the matrix's
                    // conditioning floor (2C/h against g_off; C = 1 mF and
                    // g_off = 1e-12 S need h ~ 4e-7 s): no probe can say
                    // which way a diode conducts here.
                    throw std::runtime_error(std::format(
                        "run_transient_trbdf2: the diode probe at t = {:.9g} is "
                        "numerically singular at every probe step up to {} s "
                        "(the conditioning floor of this circuit is above "
                        "it): {} A node held only by OFF conductances has "
                        "2C/h far above g_off/eps at short steps; give it a "
                        "DC path (a resistor) or raise g_off.",
                        t0, dt_cap, e.what()));
                }
                singular = true;
            }
            // A probe that passes only as a floating-point fixed point at its own
            // magnitudes (DECISIONS 12) is kept, as a converged one: it passed the
            // absolute residual test, and the round-off accepts after it carry the
            // run (ll13 at rtol 1e-8 / 1e-10 and the 4913 ulp draws). Retaking it
            // 100x longer (8866e845) committed a probe of 300 tau across an L/R_off
            // spike: on ll13 at the defaults 11 of 13 turn-offs stepped over their
            // 0.17 ps spike, the switches read 168 W where the run's energy balance
            // gives 703 W.
            // A corrected island's probe holds its capacitors' voltages only to eps·|alpha| (the
            // common mode the correction removed, ~eps·C/(h·g): 1.2e5 V on a 2 fs probe of the
            // flyback's 47 uF on 1 MOhm ties), and what follows reads currents from it (2C/h·dv
            // in a slot: 1e-11 V is 0.33 A of Cout's). A Dout turn-off decided on such a probe
            // held 1.4 mA in the winding: its right limit read 1377 V through the ties (15 of
            // 120 two-tie draws, ulp-perturbed values). Retaken longer while that noise is
            // above the tolerance (it falls as 1/h^2), as a stalled one.
            if (ok && cm_u && dt_try < dt_cap && cm_c > Real{0}) [[unlikely]] {
                Real i_scale = 0;
                const bool i_nom = nomf && !nomf->r.empty();
                Real i_at = i_nom ? Real{0} : opts.atol;
                for (const auto& e : history.entries()) {
                    if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                        i_scale = std::max(i_scale, std::abs(e.i_prev));
                        if (i_nom) i_at = std::max(i_at, atol_i(e.from, e.to));
                    }
                }
                const Real noise = Real{8} * std::numeric_limits<Real>::epsilon() * cm_amax
                                   * Real{2} * cm_c / dt_try;
                if (noise > opts.rtol * i_scale + i_at) ok = false;   // counted as a retry
            }
            last_probe_dt = dt_try;
            last_probe_ok = ok;
            if (ok || dt_try >= dt_cap) {
                return ok;
            }
            if (!singular) ++n_probe_newton_retries;
            learn_next = singular;
            out_x = x_warm;
            // A Newton failure is first retaken at twice the step: at an L/R_off spike's
            // 1e8 V it is decided by round-off (ll13: 3 of 61 ulp draws), and 100x took
            // one probe of 23 tau across the spike, which the switches' energy lost
            // (ratio 0.90 for 0.95). Then 100x, as a singular factor is.
            const Real grow = singular || near_retried ? Real{100} : Real{2};
            near_retried = near_retried || !singular;
            dt_try = std::min(dt_try * grow, dt_cap);
        }
    };
    // A zero-time cascade whose probe failed at every step up to the cap
    // has no state to decide the diode bits on: refuse by name.
    auto require_probe = [&](bool ok, const char* where, Real at_t) {
        if (ok) return;
        throw std::runtime_error(
            std::string("run_transient_trbdf2: the zero-time diode cascade "
                        "at ") + where + " t = " + std::format("{:.9g}", at_t)
            + " has no converged probe solve (Newton failed at every "
              "probe step up to " + std::format("{:.9g}", last_probe_dt)
            + " s): " + newton_last_error.str(graph, pool)
            + " The diode bits cannot be decided at this event; run "
              "this circuit on engine='pwl' with an explicit dt.");
    };

    // ---- diode decisions above their own round-off ----
    // A probe or landing at a tiny step on a subnet held only by OFF
    // conductances (a bridge whose DC side floats on a 1 MΩ tie) has a
    // common mode that is round-off: 2C/h = 2.8e9 S against 1e-6 S puts
    // eps·J⁻¹(|J||x| + |b|) in the hundreds of volts. Reading a diode to
    // ground from it decided the bits by noise (a landing at 3.3e-13 s
    // put the bus 83 V up and turned the OFF return diode ON; a 1e-15
    // relative change of one resistor then ground the run to max_steps).
    // A flip counts only when the crossing signal is past its threshold
    // by more than that bound, read through the diode's two nodes (the
    // common mode cancels in a diode inside the subnet). The bound costs
    // two solves on the probe's factor and is taken only when a flip is
    // proposed; Newton circuits keep no factor and decide as before.
    sparse::Matrix pn_J;
    Vector pn_bc, pn_r, pn_rhs, pn_y, pn_y0;
    std::vector<Real> pn_bound;
    Size n_noise_held = 0;
    Size n_probe_noise_retakes = 0;
    auto proposes_flip = [&](const Vector& xs) {
        for (const auto& e : diodes.entries()) {
            const Real v = e.law_voltage(xs, e.is_on);
            if (models::SwitchedDiode::decide(e.is_on, v, e.params())
                != e.is_on) {
                return true;
            }
        }
        return false;
    };
    // pn_bound[d] for the state xs solved under (m, dt) with b_stage.
    auto predicate_noise = [&](const Vector& xs, const SwitchStateMask& m,
                               Real dt) {
        const Vector* bc = nullptr;
        const sparse::Matrix* J = cache.resident_event_matrix(m, dt, &bc);
        if (J == nullptr) {
            seg_asm.assemble(graph, pool, m, dt, pn_J, pn_bc);
            J = &pn_J;
            bc = &pn_bc;
        }
        pn_r = J->cwiseAbs() * xs.cwiseAbs();
        pn_r += bc->cwiseAbs() + b_stage.cwiseAbs();
        pn_rhs = -pn_r;
        cache.solve_at(m, dt, pn_rhs, pn_y);   // factor-reuse
        pn_rhs.setZero(static_cast<Index>(state_size));
        cache.solve_at(m, dt, pn_rhs, pn_y0);   // factor-reuse
        pn_y -= pn_y0;
        const auto ents = diodes.entries();
        pn_bound.assign(ents.size(), Real{0});
        for (Size d = 0; d < ents.size(); ++d) {
            const auto& e = ents[d];
            if (e.is_on && e.var >= 0) {
                // ON branch form: the signal is the solved current i_s.
                pn_bound[d] = std::numeric_limits<Real>::epsilon()
                    * (std::abs(pn_y[e.var]) + std::abs(xs[e.var]));
                continue;
            }
            pn_bound[d] = std::numeric_limits<Real>::epsilon()
                * (std::abs(stamping::read_node_voltage(pn_y, e.from)
                            - stamping::read_node_voltage(pn_y, e.to))
                   + std::abs(stamping::read_node_voltage(xs, e.from))
                   + std::abs(stamping::read_node_voltage(xs, e.to)));
        }
    };
    auto decide_diodes = [&](const Vector& xs, const SwitchStateMask& m,
                             Real dt) -> bool {
        if (!proposes_flip(xs)) return false;
        if (nl_effective) return diodes.update_from_state_floored(xs);   // pwl's floor: no noise bound here
        predicate_noise(xs, m, dt);
        const bool flipped = diodes.update_from_state(xs, pn_bound);
        if (proposes_flip(xs)) {
            ++n_noise_held;
        }
        return flipped;
    };
    // A flip proposed by xs but inside pn_bound (call predicate_noise
    // first).
    auto noise_holds = [&](const Vector& xs) {
        const auto ents = diodes.entries();
        for (Size d = 0; d < ents.size(); ++d) {
            const auto& e = ents[d];
            const Real v = e.law_voltage(xs, e.is_on);
            if (models::SwitchedDiode::decide(e.is_on, v, e.params())
                    != e.is_on
                && std::abs(models::SwitchedDiode::crossing_signal(
                       e.is_on, v, e.params())) <= pn_bound[d]) {
                return true;
            }
        }
        return false;
    };
    // decide_probe's twin check (below): pn_bound[d] = inf for each flip xp proposes that the
    // backward-Euler twin of the same probe does not. Linear circuits only (decide_probe's).
    Vector be_x, be_b, be_d, be_x0;
    Size n_be_held = 0;   // flips the twin held (a landing reads its signals off the right limit then)
    Vector be_held_xp, be_held_x;   // the last probe whose flip the twin held, and that twin
    auto be_twin_flips = [&](const Vector& xp, const SwitchStateMask& m) {
        // twin = xp − M⁻¹·(the slots' share of b_extra): two back-substitutions on the
        // probe's resident factor (as predicate_noise's), no solve counted, nothing moved
        history.snapshot_into(be_keep);
        be_zero = be_keep;
        for (auto& e : be_zero) {
            (e.kind == pwl::DevicePool::StoredKind::Capacitor ? e.i_prev : e.v_prev) = Real{0};
        }
        history.compute_b_extra(last_probe_dt, be_b);
        history.restore(be_zero);
        history.compute_b_extra(last_probe_dt, be_d);
        history.restore(be_keep);
        be_d -= be_b;   // −(the slots' share)
        bool ok = true;
        try {
            cache.solve_at(m, last_probe_dt, be_d, be_x);   // factor-reuse
            be_d.setZero(static_cast<Index>(state_size));
            cache.solve_at(m, last_probe_dt, be_d, be_x0);   // factor-reuse
            be_x += xp - be_x0;
            ok = be_x.allFinite();
        } catch (const std::runtime_error&) {
            ok = false;   // no twin: decide on the probe, as before
        }
        if (!ok) return;
        const Size held0 = n_be_held;
        const auto ents = diodes.entries();
        for (Size d = 0; d < ents.size(); ++d) {
            const auto& e = ents[d];
            const auto p = e.params();
            if (models::SwitchedDiode::decide(e.is_on, e.law_voltage(xp, e.is_on), p) != e.is_on
                && models::SwitchedDiode::decide(e.is_on, e.law_voltage(be_x, e.is_on), p) == e.is_on) {
                pn_bound[d] = std::numeric_limits<Real>::infinity();
                if (held0 == n_be_held) {
                    be_held_xp = xp;
                    be_held_x = be_x;
                }
                ++n_be_held;
            }
        }
    };
    // decide_diodes for the probe xp just solved by probe_solve(m, t0, ·).
    // A probe whose flip is inside its own round-off is no answer, and
    // holding the bit commits a step under it: the SEPIC's turn-off at
    // 9.8 µs probed at span·1e-12 = 2e-15 s, where 2C/h = 1e10 S against
    // the 2e-6 S of two OFF devices makes the coupling-capacitor subnet's
    // common mode undecidable (eps·G/g ≈ 1); the rectifier was held OFF,
    // the committed step drained both inductors through g_off, and the
    // run lost the first cycle's energy (0.17 % on V_out at 2 ms). Such a
    // probe is retaken 10x longer, up to span·1e-6, as a singular one is.
    auto decide_probe = [&](Vector& xp, const SwitchStateMask& m,
                            Real t0) -> bool {
        if (nl_effective || !proposes_flip(xp)) {
            return decide_diodes(xp, m, last_probe_dt);
        }
        const Real dt_cap = span_ref * Real{1e-6};
        for (;;) {
            predicate_noise(xp, m, last_probe_dt);
            const Real dt_next = last_probe_dt * Real{10};
            if (!noise_holds(xp) || dt_next > dt_cap) break;
            const Vector x_prev = xp;
            const Vector b_prev = b_stage;   // mode_site reads the probe's
            const Real dt_prev = last_probe_dt;
            if (!probe_solve(m, t0, dt_next, xp)) {
                // Not reached on a linear factor; if it were, neither the
                // failed state nor its b_stage may be read: keep the bits.
                xp = x_prev;
                b_stage = b_prev;
                last_probe_dt = dt_prev;
                last_probe_ok = true;
                ++n_noise_held;
                return false;
            }
            ++n_probe_noise_retakes;
            if (!proposes_flip(xp)) return false;
        }
        // pn_bound is fresh for (xp, m, last_probe_dt).
        // The probe is a trapezoid from the committed slots, the PRE-event derivatives. Across
        // a mode faster than the probe it reflects them: a DCM buck's D1 turn-off (L into two
        // OFF leaks, tau = L·g_off = 3e-13 s, probe 9.7e-13 s) read v(sw) = 24.78 V, i.e.
        // v_o + (v_o − v_left)·a/(g + a) with a = dt/2L, above the 24 V rail, and turned Q1's
        // body diode on for one zero-time round. A flip its backward-Euler twin (the same
        // factor and sources, the slots zeroed: Euler over dt/2, monotone in every mode) does
        // not propose is held; at a probe far shorter than the modes both read the instant.
        be_twin_flips(xp, m);
        const bool flipped = diodes.update_from_state(xp, pn_bound);
        if (proposes_flip(xp)) ++n_noise_held;
        return flipped;
    };

    // ---- complementarity mode selection at a zero-time cascade ----
    // (add-complementarity-mode-selection 4.2 / 4b.3 on trbdf2; DECISIONS
    // #47.) trbdf2 decides diode modes only at its zero-time cascades (the
    // initial settle, a gate edge, a diode event, a landing): those are its
    // sites. The site's system is the cascade's last probe, a trap step of
    // last_probe_dt from the committed state under the gates of t_gates,
    // whose b_extra (b_stage) does not depend on the mode; the LCP is posed
    // from the mode the cascade started in (bits0).
    //   'shadow': posed at every site beside the finished cascade; nothing
    //             it computes is used (a different mode is recorded).
    //   'lcp':    a settled cascade whose mode's crossing signals, on its
    //             own probe, are clear of zero by kQuietBand of the circuit
    //             scale is a nondegenerate solution of the site's LCP, which
    //             is then unique for a passive network: kept (quiet). Else
    //             (round budget hit, a signal inside the band: a tie, or a
    //             breach of the law) the LCP decides and its mode is probed.
    std::optional<pwl::PwlModePorts> mode_ports;
    events::ModeSelector mode_selector;
    events::PassivityClass mode_passivity;
    std::vector<std::string> mode_diode_names, mode_device_names;
    ModeReport mode_rep;
    Vector mode_bx, mode_bn, mode_xj, mode_u, mode_xq;
    DenseMatrix mode_Z;
    std::vector<char> mode_prev_on, mode_coords, mode_settled;
    if (opts.mode_selection < 0 || opts.mode_selection > 2) {
        throw std::invalid_argument(
            "run_transient_trbdf2: mode_selection must be 0 (settle), 1 (shadow) or 2 (lcp)");
    }
    if (opts.mode_selection != 0) {
        const char* mname = opts.mode_selection == 1 ? "shadow" : "lcp";
        auto refuse = [&](const std::string& why) {
            throw UnsupportedError(
                "trbdf2", "mode_selection", "", "",
                std::format("engine 'trbdf2': mode_selection='{}' {} Drop mode_selection.",
                            mname, why));
        };
        if (!has_diodes)
            refuse("decides PWL diodes and this circuit has none: nothing to select.");
        if (nl_effective)
            refuse("with a Newton device in the circuit: the diode port model is "
                   "linear, a Newton device's stamp moves with its operating point.");
        if (opts.max_event_iterations == 0)
            refuse("with max_event_iterations=0: the diode modes are frozen, nothing "
                   "is decided.");
        for (const auto& e : diodes.entries()) {
            if (e.gate == models::SwitchedDiode::Gate::None) continue;
            // the port and judge_mode know no gate (pwl refuses the same)
            throw UnsupportedError(
                "trbdf2", "mode_selection", std::string(graph.branch_name(e.branch_id)),
                "Diode",
                std::format("engine 'trbdf2': mode_selection='{}' with the gated device "
                            "'{}' (IGBT with reverse blocking, GTO, thyristor or TRIAC): "
                            "the complementarity port knows no gate. Drop mode_selection.",
                            mname, graph.branch_name(e.branch_id)));
        }
        mode_ports.emplace(cache, graph, pool, diodes);
        mode_passivity = pwl::passivity_of(graph, pool);
        mode_selector.passive = mode_passivity.passive();
        mode_selector.gauge_release = opts.mode_selection == 2;
        for (const auto& e : diodes.entries()) {
            mode_diode_names.push_back(pwl::branch_label(graph, e.branch_id));
            mode_device_names.emplace_back(graph.branch_name(e.branch_id));
        }
        mode_rep.mode = opts.mode_selection;
        mode_rep.passivity = mode_passivity.name();
        mode_rep.passivity_device = mode_passivity.device;
        mode_rep.passivity_kind = mode_passivity.kind;
    }
    // A cascade's flipping rounds (settle_rounds_total, 'lcp' only; DECISIONS
    // #47 / F8): read off its SettleReport and added inside mode_site, after
    // the default's early return, so the default runs the base's rounds.
    // F7: under 'lcp' no cascade round flips a bit; the cascade is the
    // site's one probe and the site's LCP decides the mode.
    auto cascade_flip = [&](Vector& xp, const SwitchStateMask& m, Real t0) {
        return opts.mode_selection != 2 && decide_probe(xp, m, t0);
    };
    auto flips_of = [](const events::SettleReport& r) -> Size {
        return r.rounds - (r.settled ? Size{1} : Size{0});
    };
    // The site's mask `base` (its gates) with diode bits `on` (no gated
    // diode here: refused above). No switch_fn call: 'shadow' moves nothing.
    SwitchStateMask mode_dm(static_cast<std::size_t>(graph.num_switches()));
    auto mode_mask_at = [&](const SwitchStateMask& base, const std::vector<char>& on) {
        const auto& es = diodes.entries();
        for (std::size_t j = 0; j < es.size(); ++j) mode_dm.set(es[j].switch_idx, on[j] != 0);
        return base.overlay(mode_dm, diodes.diode_owned_bits());
    };
    // Every diode's crossing signal on xs (solved under mask m with the
    // diodes' current bits) clear of zero by kQuietBand of the circuit
    // scale, the floating islands' KCL imposed first (pwl's quiet test).
    auto mode_quiet = [&](const Vector& xs, const SwitchStateMask& m, Real dt,
                          Real h_site, const Vector& x0) {
        constexpr Real kQuietBand = Real{1e-8};
        const Vector* xq = &xs;
        if (mode_ports->has_islands(m)) {
            mode_xq = xs;
            mode_ports->correct(m, dt, mode_bx, mode_xq);
            xq = &mode_xq;
        }
        const auto sc = mode_ports->scale(x0);
        const Real band_v = kQuietBand * sc.vscale;
        const Real band_i = kQuietBand * sc.iscale + band_v * sc.c_max / h_site;
        for (const auto& e : diodes.entries()) {
            const auto p = e.params();
            const Real v = e.law_voltage(*xq, e.is_on);
            if (e.is_on ? !(models::SwitchedDiode::branch_current(true, v, p) > band_i)
                        : !(v - models::SwitchedDiode::turn_on_voltage(p) < -band_v)) {
                return false;
            }
        }
        return true;   // x_trial: the probe of the selected mode
    };
    auto mode_note = [&](const events::ModeSelection& s) {
        auto& r = mode_rep;
        ++r.lcp_events;
        r.lcps += static_cast<Size>(s.lcps);
        r.pivots_total += static_cast<Size>(s.pivots_total);
        r.max_pivots_per_event = std::max(r.max_pivots_per_event, s.pivots_total);
        r.ties += static_cast<Size>(s.ties);
        r.widenings += static_cast<Size>(s.widenings);
        r.capped += static_cast<Size>(s.capped);
        r.leak_pins += static_cast<Size>(s.leak_pins);
        r.gauge_released += static_cast<Size>(s.gauge_released);
        r.pin_judgements += static_cast<Size>(s.pin_judgements);
        r.unfixed += static_cast<Size>(s.unfixed);
        r.enumerations += static_cast<Size>(s.enumerations);
        r.nonunique_modes += static_cast<Size>(s.nonunique_modes);
        r.released += static_cast<Size>(s.released);
        r.shorted_held += static_cast<Size>(s.shorted_held);
        r.shorted_released += static_cast<Size>(s.shorted_released);
        r.port_solves = mode_ports->solves();
        r.port_matrices = mode_ports->port_builds();
    };
    auto mode_str = [](const auto& on) {
        std::string s;
        for (const auto c : on) s += c ? '1' : '0';
        return s;
    };
    // The site after a cascade at t0 (gates of t_gates) that started from
    // bits0; `settled`: its last probe flipped nothing (x_trial is then the
    // solve of the final bits); `h_site`: the step the next site is away.
    // Returns true when 'lcp' re-probed (x_trial / m_site: its mode; the
    // caller takes x_sig from it); `settled` is then true.
    // 'lcp': the instant of the last selection and its mask (event-queue
    // 11.1: an instant is selected once; a later site at the same t under
    // the same mask keeps that answer, counted in cached_sites)
    Real sel_t = std::numeric_limits<Real>::quiet_NaN();
    SwitchStateMask sel_mask;
    auto mode_site = [&](Real t0, Real t_gates, const std::vector<bool>& bits0,
                         bool& settled, Real h_site, SwitchStateMask& m_site,
                         Size flips) -> bool {
        // m_site: the cascade's last mask (its gates are the site's)
        if (!mode_ports) return false;
        if (opts.mode_selection == 2) mode_rep.settle_rounds_total += flips;
        // 'lcp': no cascade round decided this instant (F7), so a site whose
        // LCP mode is singular or fails its probe falls back to the default's
        // settle by sign (counted)
        bool has_probe = (x_trial.size() == static_cast<Index>(state_size))
                         && !(structure.active()
                              && !structure.check(m_site, true).loop_diodes.empty());
        auto settle_by_sign = [&] {
            return events::settle(opts.max_event_iterations, [&](Size it) {
                if (it > 0 || !has_probe) {
                    m_site = mask_at(t_gates);
                    require_probe(probe_solve(m_site, t0, last_probe_dt, x_trial),
                                  "a mode selection,", t0);
                    has_probe = true;
                }
                const bool f = decide_probe(x_trial, m_site, t0);
                if (f) ++mode_rep.settle_rounds_total;
                return f ? events::Round::Flipped : events::Round::Settled;
            }).settled;
        };
        if (!last_probe_ok) return false;   // every cascade's require_probe threw first
        ++mode_rep.sites_restart;
        if (t0 == sel_t && m_site == sel_mask && opts.mode_selection == 2) {
            ++mode_rep.cached_sites;
            return false;   // as a quiet site: the cascade's probe of that mode
        }
        Real dt_site = last_probe_dt;
        mode_bx = b_stage;      // the last probe's b_extra (mode-independent)
        const auto bits_now = diodes.snapshot_on_bits();
        mode_settled.assign(bits_now.begin(), bits_now.end());
        if (opts.mode_selection == 2 && settled &&
            mode_quiet(x_trial, mode_mask_at(m_site, mode_settled), dt_site, h_site, x)) {
            ++mode_rep.quiet_sites;
            sel_t = t0;
            sel_mask = m_site;
            return false;
        }
        mode_prev_on.assign(bits0.begin(), bits0.end());
        events::ModeSelection sel;
        // 'lcp': a tie is re-posed on the next step h_site (stepper DECISIONS 39)
        if (opts.mode_selection == 2 && h_site > dt_site) {
            history.compute_b_extra(h_site, mode_bn);
            accumulate_sources(t0 + h_site, b_src);
            mode_bn += b_src;
        }
        auto pose = [&](bool next_pose) {
            return pwl::select_site(
                mode_selector, *mode_ports, cache, diodes,
                [&](const std::vector<char>& on) { return mode_mask_at(m_site, on); },
                mode_prev_on, x, dt_site, h_site, mode_bx, mode_Z, mode_u, mode_xj,
                mode_coords, nullptr, next_pose ? &mode_bn : nullptr);
        };
        if (opts.mode_selection == 1) {
            try {
                sel = pose(false);
                mode_note(sel);
                if (sel.status != events::LcpStatus::Solution &&
                    sel.status != events::LcpStatus::Trivial) {
                    ++mode_rep.errors;
                    mode_rep.last_error = std::string(events::to_string(sel.status));
                } else if (sel.on != mode_settled) {
                    {
                        ModeDisagreement d;
                        d.t = t0;
                        d.site = "event";
                        d.settle_mode = mode_str(mode_settled);
                        d.lcp_mode = mode_str(sel.on);
                        d.previous_mode = mode_str(mode_prev_on);
                        d.pivots = sel.pivots_total;
                        d.status = events::to_string(sel.status);
                        const auto sc = mode_ports->scale(x);
                        if (settled)
                            d.settle_consistent = pwl::judge_mode(
                                diodes, mode_settled, x_trial, sc, mode_selector.tol,
                                &d.settle_violation);
                        cache.solve_at(mode_mask_at(m_site, sel.on), dt_site, mode_bx,   // factor-reuse
                                       mode_xj);
                        d.lcp_consistent = pwl::judge_mode(
                            diodes, sel.on, mode_xj, sc, mode_selector.tol,
                            &d.lcp_violation);
                        mode_rep.disagreements.push_back(std::move(d));
                    }
                }
            } catch (const std::exception& e) {
                ++mode_rep.errors;
                mode_rep.last_error = e.what();
            }
            return false;
        }
        const Real dt_cap = std::max(dt_site, span_ref * Real{1e-6});
        bool ladder_step = false;
        for (;;) {
            const bool next_pose = opts.mode_selection == 2 && h_site > dt_site;
            try {
                sel = pose(next_pose);
                if (ladder_step) {
                    if (dt_site > h_probe_learned) h_probe_learned = dt_site;
                    last_probe_dt = dt_site;
                    b_stage = mode_bx;
                }
                break;
            } catch (const std::runtime_error& e) {
                if (!is_singular_error(e)) throw;
                if (dt_site >= dt_cap) {
                    // A candidate mode singular at every step up to the
                    // conditioning cap: fall back to settle_by_sign.
                    ++mode_rep.errors;
                    mode_rep.last_error = e.what();
                    settled = settle_by_sign();
                    sel_t = t0;
                    sel_mask = m_site;
                    return true;
                }
                dt_site = std::min(dt_site * Real{100}, dt_cap);
                history.compute_b_extra(dt_site, mode_bx);
                accumulate_sources(t0 + dt_site, b_src);
                mode_bx += b_src;
                ladder_step = true;
            }
        }
        mode_note(sel);
        if (sel.status != events::LcpStatus::Solution &&
            sel.status != events::LcpStatus::Trivial &&
            mode_Z.rows() == static_cast<Index>(mode_diode_names.size())) {
            // An ideal port shorted by a loop (Z_jj = 0) that the loop
            // forward-biases: refused by the same feature/device as legacy.
            const auto sc = mode_ports->scale(x);
            const Real tol_w = mode_selector.tol * sc.vscale;
            for (std::size_t j = 0; j < mode_diode_names.size(); ++j) {
                const auto jj = static_cast<Index>(j);
                if (!mode_ports->ideal(j) ||
                    std::abs(mode_Z(jj, jj)) * sc.iscale > tol_w ||
                    !(mode_u[jj] - mode_ports->ports()[j].V_f > tol_w)) {
                    continue;
                }
                std::string loop = mode_diode_names[j];
                if (structure.active()) {
                    std::vector<char> on_j = mode_coords;
                    on_j[j] = 1;
                    const auto& ms = structure.check(mode_mask_at(m_site, on_j), true);
                    const Index bj = diodes.entries()[j].branch_id;
                    for (std::size_t m = 0; m < ms.loop_diodes.size(); ++m)
                        if (ms.loop_diodes[m] == bj) loop = ms.loop_texts[m];
                }
                throw UnsupportedError(
                    "trbdf2", "ideal_voltage_loop", mode_device_names[j], "Diode",
                    std::format("engine 'trbdf2': at t = {:.9g} the ideal diode {} (R_on = 0) "
                                "closes a loop of voltage sources and closed ideal "
                                "elements (loop: {}) that forward-biases it by {} V "
                                "(mode_selection='lcp': no consistent mode): its "
                                "current is undefined. Give it R_on > 0.",
                                t0, mode_device_names[j], loop,
                                mode_u[jj] - mode_ports->ports()[j].V_f));
            }
            // No single port shorted: a loop through several ideal ports
            // leaves the LCP a secondary ray (find the loop by closing every
            // ideal port the posed network does not reverse-bias).
            if (structure.active() && sel.status == events::LcpStatus::SecondaryRay) {
                const std::vector<char> on_f =
                    mode_selector.closure_candidate(mode_ports->ports(), mode_coords, tol_w);
                const auto& ms = structure.check(mode_mask_at(m_site, on_f), true);
                if (!ms.loop_diodes.empty()) {
                    const auto name = std::string(graph.branch_name(ms.loop_diodes.front()));
                    throw UnsupportedError(
                        "trbdf2", "ideal_voltage_loop", name, "Diode",
                        std::format("engine 'trbdf2': at t = {:.9g} the ideal diode {} (R_on = 0) "
                                    "closes a loop of voltage sources and closed ideal "
                                    "elements (loop: {}) that no mode of its diodes can "
                                    "carry (mode_selection='lcp': no consistent mode): its "
                                    "current is undefined. Give it R_on > 0.",
                                    t0, name, ms.loop_texts.front()));
                }
            }
        }
        events::raise_if_refused(sel, "trbdf2", t0, mode_diode_names, mode_passivity,
                                 &mode_device_names);
        diodes.restore_on_bits(std::vector<bool>(sel.on.begin(), sel.on.end()));
        m_site = mode_mask_at(m_site, sel.on);
        if (structure.active()) {
            const auto& ms = structure.check(m_site, true);
            if (!ms.loop_diodes.empty()) {
                throw UnsupportedError(
                    "trbdf2", "ideal_voltage_loop",
                    std::string(graph.branch_name(ms.loop_diodes.front())), "Diode",
                    std::format("engine 'trbdf2': at t = {:.9g} mode_selection='lcp' left the "
                                "ideal diode '{}' ON in a loop of voltage sources and "
                                "closed ideal elements (mode {}, loop: {}): its current "
                                "is undefined. Give it R_on > 0.",
                                t0, graph.branch_name(ms.loop_diodes.front()),
                                m_site.to_string(), ms.loop_texts.front()));
            }
        }
        require_probe(probe_solve(m_site, t0, dt_site, x_trial),
                      "a mode selection,", t0);
        has_probe = true;
        const auto now = diodes.snapshot_on_bits();
        mode_settled.assign(now.begin(), now.end());
        // a mode its own probe violates is not committed as settled (the
        // gate-edge restart then re-probes instead of committing x_trial)
        // judged as the quiet test reads it: the floating islands' KCL first
        const Vector* xj = &x_trial;
        if (mode_ports->has_islands(m_site)) {
            mode_xq = x_trial;
            mode_ports->correct(m_site, dt_site, mode_bx, mode_xq);
            xj = &mode_xq;
        }
        settled = mode_ports->judge_resolved(diodes, mode_settled, m_site, dt_site, mode_bx,
                                             *xj, mode_ports->scale(x), mode_selector.tol) == 1;
        if (!settled) {
            ++mode_rep.inconsistent;
            // F7: the LCP's mode fails its own probe (floating bridges, at the
            // probe's femtoseconds): settle from it, every flip counted.
            settled = settle_by_sign();
        }
        sel_t = t0;
        sel_mask = m_site;
        return true;   // x_trial: the probe of the selected mode
    };

    // Mask recorded with sample 0 (SimulationResult::
    // switch_state_bits): the bits the run STARTS from, taken before
    // the settle below re-decides them. A zero IC is consistent with
    // every mask whose diodes are OFF (v = 0, so i = g·v = 0; an ON
    // diode with a forward drop would carry −g_on·V_f) — and every
    // diode starts OFF. A `resume_from` state is the
    // previous run's last solve and records the mask the snapshot
    // says it was stamped under (`stamped_mask`), NOT mask_at(t_start):
    // a run that ended exactly on a gate edge stored that sample under
    // the pre-edge mask, then re-decided the diodes under the
    // post-edge one, so diode_on + switch_fn(t_start) is the post-edge
    // circuit (a 48 kA g_on·V phantom through a buck's MOSFET at that
    // row). A state seeded from `initial_state`, or from a snapshot
    // without that mask, was solved by no mask this row knows and is
    // flagged unsolved.
    SwitchStateMask initial_mask;
    bool initial_seeded = initial_state.has_value();
    if (resume_from != nullptr) {
        if (snapshot_stamped_mask(*resume_from,
                static_cast<Size>(graph.num_switches()), initial_mask)) {
            initial_seeded = false;
        } else {
            initial_seeded = true;
            initial_mask = opts.mode_selection == 2 ? raw_mask_at(opts.t_start)
                                                    : mask_at(opts.t_start);
        }
    } else {
        initial_mask = opts.mode_selection == 2 ? raw_mask_at(opts.t_start)
                                                : mask_at(opts.t_start);
    }
    // The first step lands an edge at t_start (see the clamp's gate-edge
    // landing) only on a snapshot that knows its x's mask and committed
    // no edge at its end.
    bool edge_at_resume = resume_from != nullptr && !initial_seeded
        && !resume_from->post_edge_derivatives;
    // The mask the current x was solved under (final_snapshot).
    SwitchStateMask x_mask = initial_mask;
    bool x_mask_known = !initial_seeded;
    SwitchStateMask peak_mask = x_mask;   // the mask of the last on_peak note
    Real peak_t = std::numeric_limits<Real>::quiet_NaN();   // an edge's notes were taken at t
    bool peak_probe = false;   // the last note read an edge's probe: the next commit restarts it
    Real peak_probe_t = std::numeric_limits<Real>::quiet_NaN();   // where that probe reached
    // a seeded start decides its mode at the first step (from x0: no event)
    if (sens.on() && x_mask_known) [[unlikely]] sens.start_mode(initial_mask);
    // A resumed run continues its mode: no re-initialisation at the seam
    // (review M3). shortcut: a run cut within the 3 re-init steps of an
    // entry resumes with plain steps; carry reinit_left in the snapshot
    // if that matters.
    if (resume_from != nullptr && !initial_seeded && structure.active()) {
        reinit.note(initial_mask);
    }

    // ---- consistent initial diode bits (zero-time settle) ----
    // A tiny trap step pins every capacitor to its (v, i) and asks
    // the network which diodes conduct; iterate to a fixed point,
    // exactly run_transient's per-step event iteration at t_start.
    // The gates are read where the first step reads them (sw_now in
    // the edge clamp, t + h_min / 2): an edge closer than that is not
    // landed, so settling under mask_at(t_start) left a resume 1 ulp
    // before a buck's turn-on edge with D1 ON across M1 ON (24 kA).
    // `x_sig` is the state the diode bits were last DECIDED on: the
    // committed x after an ordinary step, but the last probe of a
    // zero-time cascade after one (a solve under the bits the cascade
    // settled on). The crossing detector reads each diode's signal at
    // the step START from it. Reading it from the committed x instead
    // — a solve under the PRE-cascade bits — is how a symmetric
    // V_th = 0 bridge ran half-wave: D1 and D3 crossed together, the
    // landing's x showed D1 at +ε, the cascade decided D1 stays OFF
    // (its probe said −ε once D3 conducted), and every later step then
    // started from the stale +ε, saw no sign change while D1's forward
    // bias grew to 6.9 V, and never turned it on again.
    Vector x_sig = x;
    // Run a zero-time diode cascade at (t0, t_gates). Under mode_selection='lcp',
    // an ON ideal diode in a voltage loop is NOT released by settle_mode:
    // the LCP decides it OFF (or refuses if forward-biased), so we skip the
    // singular start probe and hand settled=false directly to mode_site.
    auto run_cascade = [&](Real t0, Real t_gates, Real h_first, Real h_later,
                           const char* where, bool require_ok,
                           SwitchStateMask& m_out, bool& settled_out,
                           Size& flips_out) {
        if (opts.mode_selection == 2) {
            m_out = raw_mask_at(t_gates);
            if (structure.active() && !structure.check(m_out, true).loop_diodes.empty()) {
                const Real dt_try = std::max(h_first, h_probe_learned);
                history.compute_b_extra(dt_try, b_stage);
                accumulate_sources(t0 + dt_try, b_src);
                b_stage += b_src;
                last_probe_dt = dt_try;
                last_probe_ok = true;
                settled_out = false;
                flips_out = 0;
                return;
            }
        }
        const auto sr = events::settle(opts.max_event_iterations, [&](Size it2) {
            m_out = mask_at(t_gates);
            const Real dt_p = it2 == 0 ? h_first : h_later;
            const bool ok = probe_solve(m_out, t0, dt_p, x_trial);
            if (require_ok) {
                require_probe(ok, where, t0);
            } else if (!ok) {
                return events::Round::Stop;
            }
            const bool flipped = cascade_flip(x_trial, m_out, t0);
            x_sig = x_trial;
            return flipped ? events::Round::Flipped : events::Round::Settled;
        });
        settled_out = sr.settled;
        flips_out = flips_of(sr);
    };
    // the start settle's mode and state: row 0's right limit when it differs from row 0's mode
    SwitchStateMask start_rl_mask;
    Vector start_rl_x;
    if (has_diodes) {
        const Real h_probe = h_probe_floor;
        const Real t_gates = opts.t_start + Real{0.5} * h_min;
        // Outside the run's try: the budget abort is typed here too.
        try {
            const std::vector<bool> bits0 = diodes.snapshot_on_bits();
            SwitchStateMask m_site = initial_mask;
            bool settled = false;
            Size flips = 0;
            run_cascade(opts.t_start, t_gates, h_probe, h_probe, nullptr, false,
                        m_site, settled, flips);
            if (mode_site(opts.t_start, t_gates, bits0, settled,
                          opts.h_init > Real{0} ? opts.h_init : h_max / Real{100},
                          m_site, flips)) {
                x_sig = x_trial;
            }
            if (!(diodes.snapshot_on_bits() == bits0)) {
                start_rl_mask = mask_at(t_gates);
                start_rl_x = x_sig;
            }
        } catch (const pwl::NewtonRoundoffBudgetExceeded& e) {
            throw SimulationAborted(e.what(), SimulationResult{},
                                    opts.t_start,
                                    /*roundoff_budget=*/true);
        } catch (const std::runtime_error& e) {
            // A singular probe at every step up to the cap (above), typed
            // like every in-run failure instead of escaping untyped.
            if (!is_singular_error(e)) throw;
            throw SimulationAborted(e.what(), SimulationResult{},
                                    opts.t_start);
        }
    }

    SimulationResult result;
    result.floating_island_notes = std::move(cm.notes);   // islands found and not corrected
    result.times.reserve(4096);
    result.begin_switch_state_record(
        static_cast<Size>(graph.num_switches()), 4096);
    // the commanded gate per sample (2.2); cleared before the result leaves
    if (diodes.num_gated() > 0) {
        result.gate_mask_fn = [&diodes] { return diodes.gate_mask(); };
    }
    result.times.push_back(opts.t_start);
    // Row 0 and what the start's readers take from it; it outlives the start
    // (the hooks' run view points into it). One object and one out-of-line
    // call: per-run setup kept out of the step loop's frame and registers.
    struct StartRow {
        Vector row;   // empty: row 0 is x (read by the hooks' first sample)
        // the mode row 0 is solved under when it re-decides a diode (run_transient)
        topology::SwitchStateMask mask;
        bool redecided = false;
        Vector cap_b;              // per branch: a capacitor's current at the solved row
        std::vector<Real> cap;     // the same per history entry (StepRunView::row0_cap)
    } row0s;
    [&]() PULSIM_STEP_DRIVER {
        Vector& row0 = row0s.row;
        topology::SwitchStateMask& row0_mask = row0s.mask;
        bool& row0_redecided = row0s.redecided;
        std::vector<Real>& row0_cap = row0s.cap;
        row0_mask = initial_mask;
        if (resume_from == nullptr) {
            // the stored row 0: the start's algebraic part solved under the
            // mask it records (pwl/consistent_row.hpp); x stays the start
            Vector& row0_cap_b = row0s.cap_b;
            row0 = pwl::consistent_start_row(graph, pool, initial_mask, opts.t_start, x,
                                             static_cast<bool>(b_extra_fn), &row0_mask,
                                             nl_refresh ? nullptr : &nl_static,   // a caller's override: not called an extra time
                                             &result.start_row_newton_failed, &row0_cap_b);
            result.states.push_back(row0);
            row0_redecided = !(row0_mask == initial_mask);
            if (!row0_redecided && row0.size() == x.size()) nl_row0 = &row0;
            if (hooks && row0_cap_b.size() > 0) {   // read by the hooks' readers only
                for (const auto& e : history.entries()) {
                    const Real ic = row0_cap_b[e.branch_id];
                    row0_cap.push_back(std::isnan(ic) ? e.i_prev : ic);
                }
            }
        } else {
            result.states.push_back(x);
        }
        result.event_iteration_count.push_back(0);
        result.record_switch_state(row0_redecided ? row0_mask : initial_mask, !initial_seeded);
        if (hooks) {
            hooks->start(x, initial_mask, {&history, &hs, &last_probe_dt, nullptr, nullptr, nullptr, nullptr, false,
                                           row0.size() > 0 ? &row0 : nullptr,
                                           row0_redecided ? &row0_mask : nullptr,
                                           row0_cap.empty() ? nullptr : row0_cap.data()});
        }
        if (lt) {
            if (resume_from != nullptr && !resume_from->loss_state.empty()) {
                lt->restore(resume_from->loss_state);   // the heat in flight too
            } else {
                // the solved row and its mode (run_transient)
                lt->begin(row0.size() > 0 ? row0 : x, row0_redecided ? row0_mask : initial_mask);
            }
        }
    }();

    // Coupling-aware inductor di/dt for the LTE (a coupled winding's
    // v = L·di/dt + M·di_other/dt, so f ≠ v/L there). Resolved once.
    const auto& entries = history.entries();
    const auto& couplings = history.transformer_couplings();
    std::vector<Size> partner(entries.size(), Size(-1));
    std::vector<Real> partner_M(entries.size(), Real{0});
    // Set up here, before the start's probes and its consistency test read a tolerance: set up
    // after them, a 250 uV thermal RC's inconsistent start was judged at the scalar atol,
    // kept its slot and cost the run's first 7 trial steps (review of N7, L3). Out of line.
    if (opts.nominal.nu.size() == state_size) [&]() PULSIM_STEP_DRIVER {
        nomf = std::make_unique<detail_trbdf2::NominalFloors>();
        nomf->nom = opts.nominal;
        nomf->atol = opts.atol;
        nomf->n = state_size;
        nomf->nn = static_cast<Size>(graph.num_nodes());
        nomf->t_seen = opts.t_start + Real{1e-6} * span;
        nomf->refresh(x, nullptr, opts.t_start);
    }();
    for (const auto& tc : couplings) {
        if (tc.p_entry_idx < entries.size()
            && tc.s_entry_idx < entries.size()) {
            const Real M =
                models::TwoWindingTransformer::mutual_inductance(
                    tc.params);
            partner[tc.p_entry_idx] = tc.s_entry_idx;
            partner_M[tc.p_entry_idx] = M;
            partner[tc.s_entry_idx] = tc.p_entry_idx;
            partner_M[tc.s_entry_idx] = M;
        }
    }
    auto inductor_didt = [&](Size idx, Real v_own, Real v_partner,
                              Real /*i_own*/) -> Real {
        const Real L = entries[idx].C_or_L;
        if (partner[idx] == Size(-1)) {
            return v_own / L;
        }
        const Real Lo = entries[partner[idx]].C_or_L;
        const Real M  = partner_M[idx];
        const Real det = L * Lo - M * M;
        if (std::abs(det) < Real{1e-12} * L * Lo) {
            return v_own / L;   // k→1: estimate-only fallback
        }
        return (Lo * v_own - M * v_partner) / det;
    };
    auto entry_v = [&](const pwl::HistoryEntry& e, const Vector& xs) {
        return stamping::read_node_voltage(xs, e.from)
               - stamping::read_node_voltage(xs, e.to);
    };
    // x's capacitors charge-shared under mode m with the sources at t_src (a capacitor a
    // source forces takes its value, the others keep theirs), or none (an ideal ON element
    // would carry the charge: charge_projected_nodes refuses).
    auto cap_share = [&](const SwitchStateMask& m, Real t_src) -> std::optional<Vector> {
        std::vector<Index> caps;
        Vector target(static_cast<Index>(entries.size()));
        for (const auto& e : entries) {
            if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
            target[static_cast<Index>(caps.size())] = entry_v(e, x);
            caps.push_back(e.branch_id);
        }
        if (caps.empty()) return std::nullopt;
        target.conservativeResize(static_cast<Index>(caps.size()));
        return pwl::charge_projected_nodes(graph, pool, caps, target, x, t_src, false, &m);
    };
    // x becomes x0 and the capacitors it moves are recorded as a capacitor_loop at t_rec,
    // listing the voltage sources at their terminals with the charge KCL puts through them
    // under mode m (loop_charges; impulse 3.1: a source delivers C·Δv in zero time); false
    // (nothing changed) when none moves past its tolerance.
    auto record_source_share = [&](const Vector& x0, Real t_rec, long sample,
                                   const SwitchStateMask& m) -> bool {
        solver::ReinitRecord rec;
        std::vector<pwl::HistoryEntry> hv;
        history.snapshot_into(hv);
        Real q_dom = 0;
        for (auto& e : hv) {
            if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
            const Real va = entry_v(e, x), vb = entry_v(e, x0), dv = vb - va;
            if (std::abs(dv) <= atol_of(e) + opts.rtol * std::max(std::abs(va), std::abs(vb))) {
                continue;
            }
            rec.states.emplace_back(graph.branch_name(e.branch_id));
            rec.dW += Real{0.5} * e.C_or_L * dv * dv;
            rec.projection_gap = std::max(rec.projection_gap, std::abs(dv));
            if (std::abs(e.C_or_L * dv) > std::abs(q_dom)) q_dom = e.C_or_L * dv;
            e.v_prev = vb;
            for (Index b = 0; b < graph.num_branches(); ++b) {
                const auto& br = graph.branch(b);
                if (br.kind != topology::BranchKind::Source || !pool.is_registered(b)) continue;
                const auto k = pool.kind_of(b);
                if (k != pwl::DevicePool::StoredKind::VoltageSource
                    && k != pwl::DevicePool::StoredKind::PWMVoltageSource
                    && k != pwl::DevicePool::StoredKind::SineVoltageSource
                    && k != pwl::DevicePool::StoredKind::PulseVoltageSource) {
                    continue;
                }
                auto shared = [&](Index n) {   // a node both ends at (ground joins nothing)
                    return stamping::node_is_active(n) && (n == e.from || n == e.to);
                };
                const bool touches = shared(br.from) || shared(br.to);
                const std::string nm(graph.branch_name(b));
                if (touches && std::find(rec.devices.begin(), rec.devices.end(), nm)
                                   == rec.devices.end()) {
                    rec.devices.push_back(nm);
                }
            }
        }
        if (rec.states.empty()) return false;
        rec.t = t_rec;
        rec.kind = "capacitor_loop";
        rec.lambda = q_dom;
        rec.sample = sample;
        {
            auto cap_out = [&](Index n) {   // the charge the moved capacitors take out of n
                Real q = 0;
                for (const auto& e : hv) {
                    if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                    if (std::find(rec.states.begin(), rec.states.end(),
                                  graph.branch_name(e.branch_id)) == rec.states.end()) continue;
                    const Real dq = e.C_or_L * (entry_v(e, x0) - entry_v(e, x));
                    if (e.from == n) q += dq;
                    if (e.to == n) q -= dq;
                }
                return q;
            };
            const auto q_kcl = pwl::loop_charges(graph, pool, m, cap_out);
            for (const auto& nm : rec.devices) {
                Index b = 0;
                while (b < graph.num_branches() && graph.branch_name(b) != nm) ++b;
                rec.charges.push_back(b < graph.num_branches() ? q_kcl[static_cast<Size>(b)]
                                                               : std::numeric_limits<Real>::quiet_NaN());
            }
            pwl::list_source_charges(&rec, &rec + 1, graph, pool, q_kcl);
        }
        if (opts.on_impulse_error) {
            std::string sts;
            for (const auto& s : rec.states) sts += (sts.empty() ? "" : ", ") + s;
            throw UnsupportedError(
                "trbdf2", "impulse", rec.devices.empty() ? sts : rec.devices.front(),
                "VoltageSource",
                std::format("on_impulse='error': at t = {:.9g} the state is not a state of the "
                            "mode there: the sources charge {} by up to {:.6g} V and "
                            "remove {:.6g} J.", t_rec, sts, rec.projection_gap, rec.dW));
        }
        history.restore(hv);
        x = x0;
        result.reinit_records.push_back(std::move(rec));
        if (lt) lt->impulses(result.reinit_records);
        return true;
    };
    // A start whose solved row 0 moved a capacitor (a voltage source directly across an
    // uncharged one: no ideal element closes that loop, so the structure pass lists none):
    // the start IS that charge-shared row, recorded as the exact engine records it (a
    // capacitor_loop at t_start, sample 0, the sources at its terminals with charge 0).
    // Before, the start probe committed the jump as a 1e-16 s trapezoidal row reading
    // -2·C·Δv/h, whose trapezoid res.integral spread over both neighbouring steps (11x the
    // charge on a buck's Cin). From here the run is the one that declares row 0's capacitor
    // voltages as ICs (a seeded start: no start probe, below), a re-decided row 0 included.
    // shortcut: a sensitivity run keeps the old start (the projection's parameter
    // derivatives are not carried); carry them if sensitivities from such starts matter.
    bool start_projected = false;   // x is that row: a seeded start from here on
    if (resume_from == nullptr && row0s.row.size() == x.size()
        && !sens.on()) [&]() PULSIM_STEP_DRIVER {
        if (row0s.row == x) {
            // row 0 kept the given start because the share would pass a charge through an
            // ideal ON diode (10 V || Cin at 0 V, a diode into C1 at 5 V): the sources share
            // their charge with the diodes open, and the diode's loop is the start's loop
            // rule's (below). Before, Cin's charging was the first step's 5e-17 s row of
            // 9.66e11 A: res.integral('i(V)') -1.7657e-6 C for -5.0e-8.
            SwitchStateMask m_open = initial_mask;
            Size sw = 0;
            for (Index b = 0; b < graph.num_branches(); ++b) {
                if (graph.branch(b).kind != topology::BranchKind::Switch) continue;
                const Size k = sw++;
                if (pool.is_registered(b) && pool.kind_of(b) == pwl::DevicePool::StoredKind::Diode
                    && pool.diode_params(b).gate == models::SwitchedDiode::Gate::None) {
                    m_open.set(k, false);
                }
            }
            const auto y = cap_share(m_open, opts.t_start);
            if (y) start_projected = record_source_share(*y, opts.t_start, 0, m_open);
            return;
        }
        start_projected = record_source_share(row0s.row, opts.t_start, 0, initial_mask);
    }();
    // A capacitor that an ON switch or diode of row 0's mode shorts (a charged snubber across a
    // switch that closes at t_start) is discharging at t_start: the start moves at t, and its
    // derivative slots are row 0's solved capacitor currents and inductor voltages, not the zero
    // start's 0 (the capacitors in a loop with it share the discharge). A projected start skips
    // the start probe (above rule), and those slots read as an h-independent error: the first
    // step was rejected down to h_min and forced through there under a mode decided on round-off
    // (a series resonant converter: 1.96e20 V at 4 fs, an average output of 5.6e9 V for 47.47 V).
    // Other starts keep their slots (the projected start runs as its row 0 declared).
    if (resume_from == nullptr && !sens.on() && !initial_state.has_value()
        && row0s.cap_b.size() == static_cast<Index>(graph.num_branches())) [&]() PULSIM_STEP_DRIVER {
        const SwitchStateMask& m0 = row0s.redecided ? row0s.mask : initial_mask;
        std::vector<pwl::HistoryEntry> hv;
        history.snapshot_into(hv);
        bool shorted = false;
        for (Size k = 0; k < hv.size() && !shorted; ++k) {
            const auto& e = hv[k];
            if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
            const Real ic = row0s.cap_b[e.branch_id];
            if (!std::isfinite(ic) || ic == Real{0}) continue;
            Size sw = 0;
            for (Index b = 0; b < graph.num_branches() && !shorted; ++b) {
                const auto& br = graph.branch(b);
                if (br.kind != topology::BranchKind::Switch) continue;
                if (!m0.get(sw++)) continue;
                shorted = (br.from == e.from && br.to == e.to) || (br.from == e.to && br.to == e.from);
            }
        }
        if (!shorted) return;
        for (auto& e : hv) {
            if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                const Real ic = row0s.cap_b[e.branch_id];
                if (std::isfinite(ic)) e.i_prev = ic;
            } else if (e.kind == pwl::DevicePool::StoredKind::Inductor) {
                e.v_prev = entry_v(e, row0s.row);
            }
        }
        history.restore(hv);
    }();

    Real t = opts.t_start;
    t_now = &t;
    // The step memory is one object (refactor-unified-transient-stepper
    // 5.1): what a snapshot carries for an exact variable-step resume.
    // The names below are references into it.
    step::LteController lte_ctrl;
    Real& h = lte_ctrl.h;
    h = opts.h_init > Real{0} ? opts.h_init : h_max / Real{100};
    h = std::min(h, h_max);
    // A TR-BDF2 snapshot carries its step memory: the resumed run
    // proposes the step the stopped one would have (an explicit h_init
    // still wins). Any other controller's state is ignored.
    if (resume_from != nullptr
        && resume_from->controller.kind == step::ControllerState::Kind::Lte) {
        if (opts.h_init <= Real{0}) {
            lte_ctrl.load(resume_from->controller);
        } else {   // the floor-reject switch-off is run state, not step memory
            step::LteController c;
            c.load(resume_from->controller);
            lte_ctrl.floor_reject_off = c.floor_reject_off;
        }
    }
    Size steps = 0;
    // Zero-time chatter guard: a boundary-riding diode may flip at
    // the SAME time point repeatedly (bits ping-pong, no time
    // advance). After a few flips at one t, the step proceeds with
    // the bits as they are — run_transient's "accept the last
    // consistent solve" applied to the variable-step world.
    Real chatter_t = opts.t_start - span;
    Size chatter_n = 0;
    Real chatter_short_t = opts.t_start - span;
    Real hidden_window_t = opts.t_start - span;   // last t re-stepped for a jumped forward window
    // each diode's signal at the scan's last two distinct step starts (hw_t0 < hw_t1): the
    // fourth point that a jumped forward window's parabola must reproduce
    Real hw_t0 = opts.t_start - span, hw_t1 = hw_t0;
    std::vector<Real> hw_s0, hw_s1;
    Real chatter_x1_t = opts.t_start - span;
    Real chatter_exhaust_t = opts.t_start - span;
    // floor steps rejected on their filtered error (see the forced accept;
    // counted by lte_ctrl.take_floor_reject)
    bool& floor_reject_off = lte_ctrl.floor_reject_off;   // in the snapshot
    constexpr Size kFloorRejects = 64;   // 7x the forward converter's 9 per edge
    const Real h_chatter = std::max(h_min, span_ref * Real{1e-7});
    // Post-GATE-edge restart memory, one slot per edge parity (a
    // periodic PWM alternates rising/falling, and the two corners
    // want different h). Restarting at the h that survived the
    // same corner LAST cycle converted a measured 4-reject-per-
    // period shrink storm into ~24 rejects per 1000 periods on the
    // buck. Diode events deliberately have NO memory: lending a
    // smooth corner's large h to a conduction-boundary crossing
    // quintupled the flyback's event count and biased its average
    // (measured) — the controller's own h is the right restart
    // there.
    Real (&h_mem_gate)[2] = lte_ctrl.h_mem_gate;
    Real end_cut_h = Real{0};   // the last proposal t_end cut short (0 = none)
    int& pending_gate_slot = lte_ctrl.pending_gate_slot;
    // Gate-edge cache: an LTE-reject inside an edge-clamped step
    // re-enters with the SAME upcoming edge; re-bisecting it costs
    // ~30 switch_fn calls (Python round-trips in the common case).
    // Controller-tick schedule. Absolute k·T from t_start (never
    // accumulated) so the cadence cannot drift — the whole point
    // of scheduling it instead of throttling on elapsed time.
    // One entry per source; the single observer_period is source 0.
    const bool multi_rate = !opts.observer_periods.empty();
    const std::vector<Real> t_ctrl =
        multi_rate ? opts.observer_periods
        : (opts.observer_period > Real{0}
               ? std::vector<Real>{opts.observer_period}
               : std::vector<Real>{});
    const bool has_ticks =
        (multi_rate ? static_cast<bool>(tick_fn)
                    : static_cast<bool>(observer_fn))
        && !t_ctrl.empty();
    for (const Real T : t_ctrl) {
        if (!(T > Real{0}) || !std::isfinite(T)) {
            throw std::invalid_argument(
                "run_transient_trbdf2: every controller period must be "
                "a positive finite number of seconds");
        }
    }
    // The run's event queue (add-unified-event-queue): tick source j has
    // id j (registered first), then the gate-edge source (the analytic
    // oracle, or the edges the sampling below locates), then the end.
    if (!opts.observer_offsets.empty()
        && opts.observer_offsets.size() != opts.observer_periods.size()) {
        throw std::invalid_argument(
            "run_transient_trbdf2: observer_offsets must be empty or as "
            "long as observer_periods");
    }
    for (const Real off : opts.observer_offsets) {
        if (!(off >= Real{0}) || !std::isfinite(off)) {
            throw std::invalid_argument(
                "run_transient_trbdf2: every controller offset must be a "
                "finite number of seconds >= 0");
        }
    }
    if (!opts.observer_origins.empty()
        && opts.observer_origins.size() != t_ctrl.size()) {
        throw std::invalid_argument(
            "run_transient_trbdf2: observer_origins must be empty or one "
            "per controller source");
    }
    events::EventQueue queue;
    if (has_ticks) {
        for (std::size_t j = 0; j < t_ctrl.size(); ++j) {
            const Real off = multi_rate && !opts.observer_offsets.empty()
                ? opts.observer_offsets[j] : Real{0};
            const bool mon = multi_rate && j < opts.observer_monitors.size()
                && opts.observer_monitors[j] != 0;
            queue.add_periodic(mon ? events::Kind::Monitor : events::Kind::ControlTick,
                               events::Rate{t_ctrl[j], off,
                                            opts.observer_origins.empty()
                                                ? opts.observer_origin
                                                : opts.observer_origins[j],
                                            opts.observer_next_k.size() == t_ctrl.size()
                                                    && !opts.observer_origins.empty()
                                                ? opts.observer_next_k[j]
                                                : std::numeric_limits<std::uint64_t>::max()},
                               /*lands=*/!mon);
        }
    }
    // First source corner strictly after `after` (+inf when none).
    auto breakpoint_oracle = [&](Real after) {
        Real best = std::numeric_limits<Real>::infinity();
        for (const auto& c : corners) {
            Real k0 = Real{0};
            // a PWM's edges before its phase too (phase 1e-6 at 1 MHz: the 0.3 us edge was
            // no breakpoint and its row read 6.8e11 A)
            if (c.period > Real{0} && (after > c.t0 || c.wraps)) {
                k0 = std::floor((after - c.t0) / c.period);
            }
            for (int kk = 0; kk < 2; ++kk) {
                const Real base = c.period > Real{0}
                    ? c.t0 + (k0 + static_cast<Real>(kk)) * c.period
                    : c.t0;
                for (int j = 0; j < c.n; ++j) {
                    const Real bp = base + c.off[static_cast<std::size_t>(j)];
                    if (bp > after && bp < best) {
                        best = bp;
                    }
                }
                if (c.period <= Real{0}) {
                    break;
                }
            }
        }
        // The waveform current sources' corners (pulse edges, table
        // knots): landed, read at their left limit and restarted like
        // the voltage sources' (add-controlled-source-set).
        if (has_iwave) {
            best = std::min(best,
                sources::next_current_waveform_breakpoint(pool, graph, after));
        }
        return best;
    };
    const std::uint32_t edge_src = next_edge_fn
        ? queue.add_function(events::Kind::GateEdge, next_edge_fn)
        : queue.add_located(events::Kind::GateEdge);
    // Source breakpoints (task 7.1): the pulse / PWM sources' corners and
    // the waveform current sources' knots.
    const std::uint32_t bp_src =
        queue.add_function(events::Kind::SourceBreakpoint, breakpoint_oracle);
    queue.add_once(events::Kind::EndOfRun, opts.t_end);
    // h_min: a tick the previous run left out at its t_end (fire_due_ticks
    // stops at t_end - h_min) is a resumed run's first
    queue.start(opts.t_start, opts.t_end, h_min);
    std::size_t out_k = 0;   // the next output landing (opts.output_land_times)
    const bool has_out_samples = !opts.output_land_times.empty();
    // The earlier of the next output sample after t_now and a tick that is
    // still ahead (a tick at or before t_now cannot land).
    auto next_out_sample = [&](Real t_now, Real t_tick) PULSIM_STEP_DRIVER {
        const auto& ot = opts.output_land_times;
        while (out_k < ot.size() && !(ot[out_k] > t_now + Real{0.5} * h_min)) ++out_k;
        const Real t_out = out_k < ot.size() ? ot[out_k] : std::numeric_limits<Real>::infinity();
        return t_tick > t_now && !(t_out < t_tick) ? t_tick : t_out;
    };
    TrBdf2Stats local_stats;
    TrBdf2Stats& st = stats_out ? *stats_out : local_stats;
    const pwl::CacheMetrics cache_m0 = cache.metrics();
    auto record_factor_traffic = [&] {
        const pwl::CacheMetrics m1 = cache.metrics();
        st.n_factor_builds = static_cast<Size>(m1.event_builds - cache_m0.event_builds);
        st.n_factor_refactors =
            static_cast<Size>(m1.event_refactors - cache_m0.event_refactors);
        st.n_factor_hits = static_cast<Size>(m1.event_hits - cache_m0.event_hits);
    };
    st.ctrl_tick_counts.assign(t_ctrl.size(), 0);
    st.h_max_basis = opts.h_max > Real{0} ? Size{2}
        : (h_default < span / Real{1000} ? Size{1} : Size{0});
    // Earliest source corner strictly after t (+inf when none).
    // Earliest source breakpoint strictly after t + h_min/2, through the
    // queue's breakpoint source (asked again only once it is passed).
    // D18 (2): a front a source corner c launches into a line arrives at
    // c + tau: a breakpoint too, landed and restarted as a corner is (one
    // hop; what follows is found by the line's kinks in tb_clamp).
    std::vector<Real> line_taus;
    if (lines) line_taus = lines->taus();
    Real line_bp = -std::numeric_limits<Real>::infinity();   // cached, like the queue's
    auto next_breakpoint_after = [&](Real at_t) {
        const Real after = at_t + Real{0.5} * h_min;
        Real bp = queue.next_after(bp_src, after);
        // "none" is not cached: the old per-step query asked again.
        if (!std::isfinite(bp)) queue.invalidate(bp_src);
        if (!line_taus.empty()) {
            if (!(line_bp > after)) {
                line_bp = std::numeric_limits<Real>::infinity();
                for (const Real tau : line_taus) {
                    line_bp = std::min(line_bp, breakpoint_oracle(after - tau) + tau);
                }
            }
            bp = std::min(bp, line_bp);
        }
        return bp;
    };

    // ---- opaque switch_fn: sample densely, learn the pulse width ----
    // Without an edge oracle the engine sees the gates only where it
    // calls switch_fn. It used to call it at t and t + h only, so a
    // step longer than one PWM period whose ends fell on the same
    // phase saw no edge at all, and the bisection that followed any
    // edge it did see assumed ONE edge in [t, t + h] and could land on
    // a later one. A 100 kHz boost run for 20 ms (default ceiling
    // span/1000 = 20 µs) took 112 gate events instead of 3999 and
    // ended at 590 V against 48.04 V, with no warning about the gates.
    // Now a step samples switch_fn at h/4, h/2, 3h/4 and h (plus one
    // walking sample, below) and bisects
    // only the FIRST sub-interval whose end differs, and the step is
    // capped at kCapPulses narrowest pulses with ceil(2 h / w) samples, so
    // the samples stay half a pulse apart once a pulse is known.
    const bool learn_gates = !next_edge_fn;
    const Size n_sw_total = static_cast<Size>(graph.num_switches());
    // The opaque gate's learned state, its step caps and its sampling
    // (add-unified-event-queue 3.1): events/sampled_gate.hpp.
    events::SampledGate gate(n_sw_total, diode_owned,
                             switch_fn(opts.t_start + Real{0.5} * h_min),
                             h_min, h_max, span_ref, learn_gates,
                             st.n_gate_undersampled);
    // The gate bits the diode bits were last decided (or last solved)
    // under. A gate edge that falls within an ulp of a step's END is
    // not seen by that step's samples (t + h rounds to the pre-edge
    // side) and so is not landed, and the zero-time cascade a landed
    // edge gets never ran: the next step then solved the post-edge
    // gates with the pre-edge diode bits. Measured where a controller
    // tick (which ends a step exactly on k·T) met a 10 kHz buck's
    // turn-on: a 2.1e-11 s sample with Q1 ON and D1 ON, v_sw = +6 V
    // across two 1 mOhm stamps. The step start compares and settles.
    SwitchStateMask gates_decided = gate.last_gate();
    // `b` is a stamped mask: a gated device's bit there is its conduction
    // state, so its gate is compared with the gate it was decided under.
    const SwitchStateMask gated = diodes.gated_bits();
    auto gates_differ = [&](const SwitchStateMask& a,
                            const SwitchStateMask& b) {
        for (const Size i : gate.gate_bits()) {
            if (gated.get(i) ? a.get(i) != diodes.gate_of(i)
                             : a.get(i) != b.get(i)) {
                return true;
            }
        }
        return false;
    };
    // Diode bits found held in a forbidden state at a step's start
    // (see the crossing detector).
    Real held_redecide_t = opts.t_start - span;
    // The round-off bound of a landing whose own decision held a diode on its forbidden
    // side (no net flip), at land_noise_t: see the held-diode test.
    std::vector<Real> land_noise;
    Real land_noise_t = opts.t_start - span;
    std::vector<bool> held_ruled_out;   // at land_noise_t, by a cascade that flipped nothing
    std::vector<Size> ruled_at_event;   // per diode: st.n_diode_events at its last ruling-out

    // Time of a post-diode-event sample (see record_post_event below) that
    // is not a committed state: a sample the next commit would not lie
    // after is dropped, so the record stays increasing.
    Real event_sample_t = -std::numeric_limits<Real>::infinity();
    Real gate_sample_t = -std::numeric_limits<Real>::infinity();   // a post-edge one the hooks saw
    Real line_sample_t = -std::numeric_limits<Real>::infinity();   // a post-edge one the lines hold
    auto drop_superseded_event_sample = [&](Real t_new) {
        if (event_sample_t >= t_new && !result.times.empty()
            && result.times.back() == event_sample_t) {
            if (gate_sample_t == event_sample_t) hooks->sample(event_sample_t, nullptr, nullptr);
            if (line_sample_t == event_sample_t) lines->withdraw(event_sample_t);
            if (!result.probe_rows.empty() && result.probe_rows.back() == result.times.size() - 1) {
                result.probe_rows.pop_back();
            }
            result.times.pop_back();
            result.states.pop_back();
            result.event_iteration_count.pop_back();
            if (result.has_switch_states) {
                result.switch_state_bits.resize(
                    result.switch_state_bits.size()
                    - result.switch_state_stride);
                if (!result.gate_state_bits.empty()) {
                    result.gate_state_bits.resize(
                        result.gate_state_bits.size()
                        - result.switch_state_stride);
                }
            }
        }
        event_sample_t = -std::numeric_limits<Real>::infinity();
        gate_sample_t = line_sample_t = event_sample_t;
    };
    // Every recorded time: a sample below the previous one is the engine
    // breaking its own invariant, raised rather than returned as a result.
    auto push_time = [&](Real ts, const char* kind) {
        if (ts < result.times.back()) {
            throw InternalError(std::format(
                "run_transient_trbdf2: a {} sample at t = {:.17g} lies before "
                "the previous sample t = {:.17g} (time went backward; a "
                "pulsim bug)", kind, ts, result.times.back()));
        }
        result.times.push_back(ts);
    };
    // opts.row_sink (9.3): the stored rows below `upto`, each once. Rows
    // before the last are final (drop_superseded_event_sample pops only the
    // last one), so a lag of one row streams exactly what the result keeps.
    Size rows_sent = 0;
    const bool rows_live = static_cast<bool>(opts.row_sink);
    auto send_rows = [&](Size upto) PULSIM_STEP_DRIVER {
        const Real* d = result.states.data();
        const Size w = static_cast<Size>(result.states.cols());
        for (; rows_sent < upto; ++rows_sent) {
            opts.row_sink(result.times[rows_sent], d + rows_sent * w, w);
        }
    };
    // The sink rides the cancellation poll (one per attempt): a run without
    // one polls `should_continue` itself, as before.
    std::function<bool()> poll_rows;
    if (rows_live) {
        poll_rows = [&]() {
            send_rows(result.times.size() - 1);
            return !should_continue || should_continue();
        };
    }
    const std::function<bool()>& poll_fn = rows_live ? poll_rows : should_continue;

    // ---- post-gate-edge restart ----
    // A gate edge leaves the companion history holding the PRE-edge
    // derivatives (inductor v, capacitor i, each stateful device's
    // slot). The next step's trapezoidal stage and error estimate read
    // them, so its error is O(h), not O(h^3): the controller rightly
    // refused it, collapsing the buck's post-edge step to 9e-10 s (and
    // the accepted-step memory then pinned 8e-13 s for a whole run).
    // The edge cascade's last probe is a real trapezoidal solve over
    // h_p under the post-edge mask from the committed state: COMMIT it
    // (as a diode landing commits its sub-step). Its history then
    // carries the post-edge derivatives the method itself produced,
    // and the record gets a post-edge sample h_p after the edge, so
    // anything integrated over the trace (losses, charge) sees the
    // edge as a jump instead of a ramp across the first post-edge step
    // (measured: interpolating across a long first step moved a buck's
    // conduction loss by 5 % and a switched-branch charge 10x).
    //
    // GATE-driven events only. Not at a diode event: a turn-off at the
    // zero crossing of an inductor's current leaves that inductor on a
    // g_off-only path, the probe then holds the stiff L·g_off mode
    // (ps time constant) and the trapezoidal stage does not damp it. A
    // 325 V bridge with a 1 mH line went from 22 to 5814 diode events
    // and a Level-1 MOSFET half bridge's error from 4e-4 to 4e-2. Nor at
    // the initial settle: it moved the same bridge's later events
    // enough to grind it to max_steps. See
    // update-trbdf2-post-event-restart/DECISIONS.md.
    //
    // `settled`: x_trial is already the probe (the last probe of a
    // cascade that settled, solved under gates_decided); otherwise one
    // probe is taken here. With `commit` false, or no room before
    // t_end, only the derivative slots are replaced (states kept).
    bool post_event_pending = false;
    // Where the probe whose derivatives replaced the slots without a
    // commit reached (snapshot: x is then the pre-edge solve, the slots
    // post-edge; a sliver step to t_end may still follow).
    Real slots_only_t = std::numeric_limits<Real>::quiet_NaN();
    std::vector<Real> pre_edge_state;   // the device state before an unsampled edge moved the slots
    Real pre_edge_t = std::numeric_limits<Real>::quiet_NaN();
    // the run ends on an edge with no right-limit row: its snapshot keeps the
    // left side's state for a resume's row 0 (#68); out of line, as it runs at
    // most once per run and its copies would weigh on the edge path
    auto keep_pre_edge_state = [&]() PULSIM_STEP_DRIVER {
        pwl::HistoryState h_pre = history;
        if (lt) lt->retracted(h_pre);
        SolverSnapshot tmp;
        hs.save(h_pre, tmp);
        pre_edge_state = std::move(tmp.dev_state);
        pre_edge_t = t;
    };
    Size sdirk_left = 0;       // SDIRK restart steps still owed (set below)
    const bool sdirk_ok = opts.sdirk_on_linear_circuits || nl_effective;
    bool sdirk_gate = false;   // the pending restart came from a gate edge
    // The gate-edge restart's first h at this edge, and the edge whose
    // restart is retaken there as one L-stable step (see the forced accept)
    Real edge_h0 = 0, edge_hf = 0, edge_err0 = 0;
    Real edge_h0_t = std::numeric_limits<Real>::quiet_NaN();
    Real edge_jump_t = std::numeric_limits<Real>::quiet_NaN();
    // More forced L-stable steps after the jump while its end state is still out of Newton's
    // range (see the commit), and the instant one of them was retaken at the jump's h
    Size edge_jumps_left = 0;
    Real edge_rejump_armed_t = std::numeric_limits<Real>::quiet_NaN();
    Real edge_rejump_t = std::numeric_limits<Real>::quiet_NaN();
    // Where and under which mode a gate edge re-solved the slots (x itself
    // is the pre-edge solve): esdirk43's explicit stage may read them.
    Real edge_slots_t = std::numeric_limits<Real>::quiet_NaN();
    Vector x_edge;   // the edge's probe: the next step's Newton warm start
    Real x_edge_t = std::numeric_limits<Real>::quiet_NaN();
    SwitchStateMask edge_mask0 = initial_mask;   // the mode before that edge (jump record's cause)
    // The diodes a gate edge left on their forbidden side at x (decided bit
    // + 1, 0: none) and the end of the span the settle decided them over
    std::vector<char> edge_layer;
    Real edge_layer_t1 = -std::numeric_limits<Real>::infinity();
    // The forced jump step (the verdict's edge_jump_t) dissipates the mode
    // it damps; no stored sample resolves it, so its energy is booked as a
    // re-initialisation record (kind "edge_jump", caused by the edge's gated
    // switch). The loss views book the step's conduction as its end power
    // times h (the reinit partition), so dW = what the step dissipates beyond
    // that = sum over the stored states of E(start) - E(end) + h p(end)
    // (Tellegen at the end state: the sources' and resistors' work over h at
    // their end power; saturable L: trapezoid of i dλ). The cut-set of the d3
    // tests: E(start) - E(end) = 1/2 Leq di^2 (+1.2e-3), h p(end) -1.1e-4 J
    // (the mode's residue at the step's end, booked by its end power).
    // shortcut: a capacitor's h p(end) is left out (its end current is no
    // unknown), and a circuit with any other stateful kind gets no record;
    // upgrade with a stored-energy law and end power per kind.
    auto edge_jump_record = [&](const Vector& xa, const Vector& xb, Real t0, Real hj,
                                const SwitchStateMask& m) -> std::optional<solver::ReinitRecord> {
        if (!pool.transformer_couplings().empty()) return std::nullopt;
        using SK = pwl::DevicePool::StoredKind;
        auto vb = [&](const Vector& xv, Index b) {
            const auto& br = graph.branch(b);
            return stamping::read_node_voltage(xv, br.from)
                - stamping::read_node_voltage(xv, br.to);
        };
        solver::ReinitRecord rec;
        rec.t = t0;
        rec.kind = "edge_jump";
        long s = -1;
        for (Index b = 0; b < graph.num_branches(); ++b) {
            if (graph.branch(b).kind == topology::BranchKind::Switch) ++s;
            if (!pool.is_registered(b)) continue;
            Real dw = 0;
            switch (pool.kind_of(b)) {
            case SK::Inductor: {
                const Index v = pool.branch_var_id_for_inductor(b, graph);
                dw = Real{0.5} * pool.inductor_params(b).L
                    * (xa[v] * xa[v] - xb[v] * xb[v]) + hj * vb(xb, b) * xb[v];
                break;
            }
            case SK::SaturableInductor: {
                const Index v = pool.branch_var_id_for_inductor(b, graph);
                const auto& p = pool.saturable_inductor_params(b);
                dw = Real{0.5} * (xa[v] + xb[v])
                    * (models::SaturableInductor::flux(xa[v], p)
                       - models::SaturableInductor::flux(xb[v], p))
                    + hj * vb(xb, b) * xb[v];
                break;
            }
            case SK::Capacitor: {
                const Real a = vb(xa, b), c = vb(xb, b);
                dw = Real{0.5} * pool.capacitor_params(b).C * (a * a - c * c);
                break;
            }
            case SK::Resistor: case SK::VoltageSource: case SK::Switch: case SK::Diode:
            case SK::NonlinearDiode: case SK::CurrentSource: case SK::PWMVoltageSource:
            case SK::SineVoltageSource: case SK::PulseVoltageSource: case SK::VCVS:
            case SK::ShockleyDiode: case SK::IdealTransformer: case SK::VCCS: case SK::CCCS:
            case SK::CCVS: case SK::Gyrator: case SK::SineCurrentSource:
            case SK::PulseCurrentSource: case SK::PwlCurrentSource:
                if (s >= 0 && graph.branch(b).kind == topology::BranchKind::Switch
                    && pool.kind_of(b) != SK::Diode
                    && m.get(static_cast<Size>(s)) != edge_mask0.get(static_cast<Size>(s))) {
                    rec.devices.emplace_back(graph.branch_name(b));
                }
                continue;
            default:
                return std::nullopt;   // a stateful kind without a stored-energy law here
            }
            if (dw != Real{0}) rec.states.emplace_back(graph.branch_name(b));
            rec.dW += dw;
        }
        if (!(rec.dW > 0) || rec.devices.empty()) return std::nullopt;
        rec.cause = rec.devices.front();
        return rec;
    };
    SwitchStateMask edge_slots_m;
    // Origin of each right limit (1: a diode landing), parallel to
    // result.right_limit_index; result.gate_edge_right_limits counts the 0s
    // so a reader can skip the arrays when every right limit is a diode's.
    std::vector<std::uint8_t> rl_from_diode;
    result.gate_edge_right_limits = 0;
    auto pop_right_limit_origin = [&]() PULSIM_STEP_DRIVER {
        if (rl_from_diode.empty()) return;
        if (rl_from_diode.back() == 0) --result.gate_edge_right_limits;
        rl_from_diode.pop_back();
    };
    // An event's RIGHT limit (result.right_limit_*): the state at t under the
    // mask the cascade settled on (a diode event) or the edge's mask (a gate
    // edge or source corner of a circuit without a stateful kind), from the
    // probe xp and that probe's factor, back-substitutions only. Returns true
    // when the row is that consistent solve (false: the probe row was kept,
    // or nothing was recorded).
    // The row at t is the left limit (the pre-event mask); without this the
    // new state first showed on the next row, one step late (1.35e-7 s on
    // full_bridge_dc, the turn-off located within 6.5e-11 s). Recorded, not
    // committed: no factorization, the integration is unchanged. Skipped once a
    // post-event row was pushed at t (then the first event's stays) and
    // where a gate edge stored one at t (times.back() != t then).
    // The node sets mode m reaches only through inductors, as pwl's right-limit row finds
    // them (run_transient.hpp mark_cuts_new: every branch but the inductors and the
    // switches joins its nodes, an ON switch too, an ideal transformer's primary and a
    // gyrator's port; a set an OFF switch or diode with g_off > 0 touches leaks, the ground
    // set is held): each set of two or more inductor ends that neither leaks nor holds
    // ground, as (entry, +1 from-end / -1 to-end). None where a device's node references
    // the graph does not list (a machine, an external law). Built per call (once per edge).
    // Also ind_l1: each uncoupled inductor with an end alone in a set only OFF leaks touch
    // (not ground's), as (entry, the leaks' summed g_off): a DCM diode's turn-off, L into
    // two OFF leaks (pwl's leak1, run_transient.hpp).
    std::vector<std::vector<std::pair<Size, Real>>> ind_sets;
    std::vector<std::pair<Size, Real>> ind_l1;
    std::vector<Index> ind_uf;
    auto inductor_only_sets = [&](const SwitchStateMask& m) PULSIM_STEP_DRIVER
        -> const std::vector<std::vector<std::pair<Size, Real>>>& {
        ind_sets.clear();
        ind_l1.clear();
        const Index gnd = graph.num_nodes();
        ind_uf.resize(static_cast<Size>(gnd) + 1);
        std::iota(ind_uf.begin(), ind_uf.end(), Index{0});
        auto root = [&](Index a) {
            a = a < 0 ? gnd : a;
            while (ind_uf[static_cast<Size>(a)] != a) a = ind_uf[static_cast<Size>(a)];
            return a;
        };
        auto join = [&](Index a, Index b) { ind_uf[static_cast<Size>(root(a))] = root(b); };
        using SK = pwl::DevicePool::StoredKind;
        std::vector<char> is_ind(static_cast<Size>(graph.num_branches()), 0);
        for (const auto& en : entries) {
            if (en.kind == SK::Inductor) is_ind[static_cast<Size>(en.branch_id)] = 1;
        }
        std::vector<std::pair<Index, Index>> leaks;
        std::vector<Real> leak_g;   // per leak: its g_off (NaN: a kind whose g_off is unknown)
        Size si = 0;
        for (Index b = 0; b < graph.num_branches(); ++b) {
            const auto& br = graph.branch(b);
            const bool reg = pool.is_registered(b);
            const SK kb = reg ? pool.kind_of(b) : SK::Resistor;
            if (reg && (kb == SK::PmsmMna || kb == SK::InductionMachineMna || kb == SK::ExternalDevice)) {
                return ind_sets;
            }
            if (reg && (kb == SK::IdealTransformer || kb == SK::Gyrator)) {
                const auto [p1, q1] = kb == SK::Gyrator ? pool.control_nodes(b)
                                                        : pool.ideal_transformer_primary_nodes(b);
                join(p1, q1);
            }
            if (br.kind == topology::BranchKind::Switch) {
                if (m.get(si++)) {
                    join(br.from, br.to);
                } else {
                    Real goff = reg && kb == SK::Switch ? pool.switch_g_off(b) : Real{1};
                    bool known = reg && kb == SK::Switch;
                    for (const auto& d : diodes.entries()) {
                        if (d.branch_id == b) { goff = d.g_off; known = true; }
                    }
                    if (goff > Real{0}) {
                        leaks.emplace_back(br.from, br.to);
                        leak_g.push_back(known ? goff : std::numeric_limits<Real>::quiet_NaN());
                    }
                }
            } else if (!is_ind[static_cast<Size>(b)]) {
                join(br.from, br.to);
            }
        }
        std::vector<int> cnt(ind_uf.size(), 0);
        std::vector<char> bad(ind_uf.size(), 0);
        bad[static_cast<Size>(root(gnd))] = 1;
        for (const auto& [a, c] : leaks) bad[static_cast<Size>(root(a))] = bad[static_cast<Size>(root(c))] = 1;
        for (const auto& en : entries) {
            if (en.kind != SK::Inductor) continue;
            const Index ra = root(en.from), rb = root(en.to);
            if (ra != rb) { ++cnt[static_cast<Size>(ra)]; ++cnt[static_cast<Size>(rb)]; }
        }
        std::vector<Index> slot(ind_uf.size(), -1);
        for (Size j = 0; j < entries.size(); ++j) {
            const auto& en = entries[j];
            if (en.kind != SK::Inductor) continue;
            const Index ra = root(en.from), rb = root(en.to);
            if (ra == rb) continue;
            for (const auto& [r, sg] : {std::pair{ra, Real{1}}, std::pair{rb, Real{-1}}}) {
                const auto s = static_cast<Size>(r);
                if (bad[s] || cnt[s] < 2) continue;
                if (slot[s] < 0) { slot[s] = static_cast<Index>(ind_sets.size()); ind_sets.emplace_back(); }
                ind_sets[static_cast<Size>(slot[s])].emplace_back(j, sg);
            }
        }
        std::vector<Real> gl(ind_uf.size(), Real{0});
        for (Size i = 0; i < leaks.size(); ++i) {
            const auto [a, c] = leaks[i];
            gl[static_cast<Size>(root(a))] += leak_g[i];
            if (root(c) != root(a)) gl[static_cast<Size>(root(c))] += leak_g[i];
        }
        const Index rg = root(gnd);
        for (Size j = 0; j < entries.size(); ++j) {
            const auto& en = entries[j];
            if (en.kind != SK::Inductor || partner[j] != Size(-1)) continue;
            for (const Index r : {root(en.from), root(en.to)}) {
                const auto s = static_cast<Size>(r);
                if (r != rg && root(en.from) != root(en.to) && cnt[s] == 1 && gl[s] > Real{0}) {
                    ind_l1.emplace_back(j, gl[s]);
                    break;
                }
            }
        }
        return ind_sets;
    };
    Real last_edge_t = opts.t_start;   // the last gate edge taken (record_right_limit's t_res)
    std::vector<Real> rl_keep, rl_d;   // record_right_limit's buffers
    // per history entry, a capacitor's current at the last held right limit (the event row's
    // StepRunView::cap_event): the companion's, with the history it solved, v_prev - w_j
    // (M u_j = c_j holds state j at -1: see A ~ -I below)
    std::vector<Real> rl_cap;
    Vector rl_bd, rl_corr, rl_w;
    DenseMatrix rl_U, rl_A;
    auto record_right_limit = [&](const SwitchStateMask& m, const Vector& xp,
                                  bool from_diode) PULSIM_STEP_DRIVER -> bool {
        // none at t_end: the run stops there, no step starts from it (as dsed; an RLC's
        // edge at t_end read 6 right limits against dsed's 5, a VSI's 1.4e12 V)
        if (result.times.empty() || result.times.back() != t
            || event_sample_t == t || !xp.allFinite() || !(t < opts.t_end)) {
            return false;
        }
        const Size nb = static_cast<Size>(graph.num_switches());
        result.has_event_limits = true;
        result.event_limit_width = static_cast<Size>(xp.size());
        result.event_limit_switches = nb;
        const Size k = result.times.size() - 1;
        if (!result.right_limit_index.empty() && result.right_limit_index.back() == k) {
            result.right_limit_index.pop_back();   // a later event at t replaces it
            pop_right_limit_origin();
            result.right_limit_states.resize(result.right_limit_states.size() - xp.size());
            result.right_limit_switch_bits.resize(result.right_limit_switch_bits.size() - nb);
        }
        result.right_limit_index.push_back(k);
        rl_from_diode.push_back(from_diode ? 1 : 0);
        if (!from_diode) ++result.gate_edge_right_limits;
        // The state AT t, not h_p past it. x_sig is the trap probe over h_p
        // under m, M x_p = r (M = G + (2/h_p)C), and its states moved over
        // h_p (the half-wave RL turn-off, tau = L g_off = 1 ns: 7.8e-9 A,
        // V(out) 7.8e-3 V; a DCM buck's 0.3 ps mode, many tau past). The
        // state at t, x0, solves G x0 + C ẋ0 = b(t) with its states those
        // of t; as M x0 = r(t) − C(ẋ0 + slot), M x0 − r(t) lies in the span
        // of the k stamp columns c_j of C. So x0 = x_b + Σ u_j w_j with x_b
        // the probe's sources moved back to t, u_j = M⁻¹c_j, and the k × k
        // system "states of x0 = states of t" for w: k + 1 back-substitutions
        // with the probe's own resident factor, no factorization, no counter
        // moves. A Newton probe (no cache factor), a factor no longer
        // resident, or a singular k × k system (a state the equations fix,
        // a capacitor across a source) keeps the probe.
        Vector x_rr = xp;
        Real rr_dt = last_probe_dt;   // the probe's companion dt; 0 once its states are those of t
        Real f_dt = Real{0};
        const sparse::DirectSolver* f =
            !nl_effective && last_probe_ok && xp.size() == static_cast<Index>(state_size)
                ? cache.any_resident_factor(m, f_dt) : nullptr;
        if (f != nullptr && f_dt == last_probe_dt) {
            const Size k = entries.size();
            auto& keep = rl_keep;
            history.snapshot_into(keep);   // the states of t the probe started from
            accumulate_sources(t + last_probe_dt, rl_bd);
            accumulate_sources(t, rl_corr);
            rl_bd -= rl_corr;
            f->solve(rl_bd, rl_corr);   // M⁻¹(S(t + h_p) − S(t)): the sources back to t
            x_rr += rl_corr;
            auto z_of = [&](Size i, const auto& v) {
                const auto& en = entries[i];
                return en.kind == pwl::DevicePool::StoredKind::Capacitor
                           ? entry_v(en, v) : v[en.inductor_branch_var_id];
            };
            rl_U.resize(x_rr.size(), static_cast<Index>(k));
            rl_A.resize(static_cast<Index>(k), static_cast<Index>(k));
            rl_w.resize(static_cast<Index>(k));
            auto& d = rl_d;
            for (Size j = 0; j < k; ++j) {
                d.assign(keep.size(), Real{0});
                d[2 * j + (entries[j].kind == pwl::DevicePool::StoredKind::Capacitor ? 0 : 1)] = Real{1};
                history.restore(d);   // c_j as compute_b_extra stamps it: state j = 1, slots 0
                history.compute_b_extra(last_probe_dt, rl_bd);
                f->solve(rl_bd, rl_corr);
                rl_U.col(static_cast<Index>(j)) = rl_corr;
            }
            history.restore(keep);
            for (Size i = 0; i < k; ++i) {
                const auto& en = entries[i];
                const Real z0 = en.kind == pwl::DevicePool::StoredKind::Capacitor ? keep[2 * i]
                                                                                  : keep[2 * i + 1];
                rl_w[static_cast<Index>(i)] = z0 - z_of(i, x_rr);
                for (Size j = 0; j < k; ++j) {
                    rl_A(static_cast<Index>(i), static_cast<Index>(j)) = z_of(i, rl_U.col(static_cast<Index>(j)));
                }
            }
            // A node set the mode reaches only through inductors (a star of RL legs, as
            // pwl's row finds them: run_transient.hpp "unleaking inductor set"): with the
            // currents held its KCL ties them, the K x K system is singular and the set's
            // voltage free (the OFF devices' g_off passed the pivot test and the star read
            // 1.6e7 V for 266.67 V). That voltage follows from the derivative of the set's
            // KCL, sum of ±di/dt = 0 (di/dt as the LTE reads it, coupling included): one row
            // per set beside the held states, solved in least squares and kept only when
            // every row is met (else the probe, and the caller's fallback).
            const Index K = static_cast<Index>(k);
            bool ok = true;
            const auto& sets = inductor_only_sets(m);
            // A single inductor into OFF leaks that carries a leak current (|i| <= 2·Σg_off·
            // v_max, as pwl's leak1) is not held: its L·Σg_off mode (3e-13 s in a DCM buck)
            // ends at di/dt = 0, v = the far end's, the current the leaks' at those voltages
            // (the exact engine's row). Held, it kept the left current 4.8e-8 A (v(sw) 0 V,
            // 14.68 V off dsed's v(vout)).
            // Only where the mode is a jump at the run's resolution, by the exact engine's own
            // rule (dsed exact_settle_length: tau below kParasiticFraction of the time between
            // the surrounding time events); a slower one (g_off 1e-7 S: 1e-11 s against 5e-12)
            // is resolved there, and its row keeps the held current, as dsed's.
            Real vmax = Real{0};
            for (Index i = 0; i < graph.num_nodes() && i < x_rr.size(); ++i) vmax = std::max(vmax, std::abs(xp[i]));
            Real t_next = next_edge_fn ? next_edge_fn(t) : opts.t_end;
            if (!(t_next <= opts.t_end)) t_next = opts.t_end;
            const Real t_res = t_next - std::min(last_edge_t, t);
            std::erase_if(ind_l1, [&](const auto& e) {
                return !(std::abs(keep[2 * e.first + 1]) <= Real{2} * e.second * vmax)
                       || !(entries[e.first].C_or_L * e.second < dsed::kParasiticFraction * t_res);
            });
            if (!sets.empty() || !ind_l1.empty()) [[unlikely]] {
                const Index ns = static_cast<Index>(sets.size());
                DenseMatrix ag(K + ns, K);
                Vector bg(K + ns);
                ag.topRows(K) = rl_A;
                bg.head(K) = rl_w;
                auto didt = [&](const auto& v, Size j) {
                    const Real vp = partner[j] != Size(-1) ? entry_v(entries[partner[j]], v) : Real{0};
                    return inductor_didt(j, entry_v(entries[j], v), vp, Real{0});
                };
                for (const auto& [j, g] : ind_l1) {   // its held row becomes di/dt = 0
                    const auto r = static_cast<Index>(j);
                    Real sc = Real{0};
                    for (Index c = 0; c < K; ++c) {
                        ag(r, c) = didt(rl_U.col(c), j);
                        sc = std::max(sc, std::abs(ag(r, c)));
                    }
                    ok = ok && sc > Real{0};
                    if (ok) { ag.row(r) /= sc; bg[r] = -didt(x_rr, j) / sc; }
                }
                for (Index s = 0; s < ns; ++s) {
                    Real r = Real{0}, sc = Real{0};
                    for (Index c = 0; c < K; ++c) {
                        Real a = Real{0};
                        for (const auto& [j, sg] : sets[static_cast<Size>(s)]) a += sg * didt(rl_U.col(c), j);
                        ag(K + s, c) = a;
                        sc = std::max(sc, std::abs(a));
                    }
                    for (const auto& [j, sg] : sets[static_cast<Size>(s)]) r -= sg * didt(x_rr, j);
                    ok = ok && sc > Real{0};
                    if (ok) { ag.row(K + s) /= sc; bg[K + s] = r / sc; }
                }
                Real zs = Real{1};
                for (const Real z : keep) zs = std::max(zs, std::abs(z));
                if (ok) {
                    Eigen::ColPivHouseholderQR<DenseMatrix> qr(ag);
                    qr.setThreshold(Real{1e-10});
                    rl_w = qr.solve(bg);
                    ok = qr.rank() == K && rl_w.allFinite()
                         && (ag * rl_w - bg).cwiseAbs().maxCoeff() <= Real{1e-9} * zs;
                }
            } else {
            // Gauss with partial pivoting in place (k is the L/C count): A ≈ −I
            // (M⁻¹c_j holds state j at −1 to O(h_p/tau)); a pivot below 1e-8
            // against that unit scale is a state the equations fix
            for (Index c = 0; c < K && ok; ++c) {
                Index p = c;
                for (Index r = c + 1; r < K; ++r) if (std::abs(rl_A(r, c)) > std::abs(rl_A(p, c))) p = r;
                if (!(std::abs(rl_A(p, c)) > Real{1e-8})) { ok = false; break; }
                if (p != c) { rl_A.row(p).swap(rl_A.row(c)); std::swap(rl_w[p], rl_w[c]); }
                for (Index r = c + 1; r < K; ++r) {
                    const Real l = rl_A(r, c) / rl_A(c, c);
                    if (l == Real{0}) continue;
                    for (Index q = c; q < K; ++q) rl_A(r, q) -= l * rl_A(c, q);
                    rl_w[r] -= l * rl_w[c];
                }
            }
            for (Index c = K - 1; ok && c >= 0; --c) {
                Real v = rl_w[c];
                for (Index q = c + 1; q < K; ++q) v -= rl_A(c, q) * rl_w[q];
                rl_w[c] = v / rl_A(c, c);
            }
            }
            if (ok) {
                for (Index j = 0; j < K; ++j) x_rr += rl_w[j] * rl_U.col(j);
                rr_dt = Real{0};
                rl_cap.assign(k, Real{0});
                for (Size j = 0; j < k; ++j) {
                    const auto& en = entries[j];
                    if (en.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                    rl_cap[j] = models::Capacitor::g_eq(last_probe_dt, models::Capacitor::Params{en.C_or_L})
                                    * (entry_v(en, x_rr) - en.v_prev + rl_w[static_cast<Index>(j)])
                                - en.i_prev;
                }
            } else {
                x_rr = xp;
            }
            if (!x_rr.allFinite()) {
                x_rr = xp;
                rr_dt = last_probe_dt;
            }
        }
        // x_rr is this record's own copy (xp, e.g. x_sig, the crossing signal, stays): shift it in place
        if (cm_on) [[unlikely]] island_cm(x_rr, m, rr_dt);
        result.right_limit_states.insert(result.right_limit_states.end(),
                                         x_rr.data(), x_rr.data() + x_rr.size());
        for (Size b = 0; b < nb; ++b) {
            result.right_limit_switch_bits.push_back(m.get(b) ? 1 : 0);
        }
        return rr_dt == Real{0};
    };
    // A capacitor loop entered at a gate edge or at the start, recorded there
    // (assigned below, after the right-limit helpers it calls); the instant
    // and mode it recorded, so the restart step's commit does not record the
    // same entry again from its pre-jump start state.
    std::function<bool(const SwitchStateMask&, const Vector&)> project_loop_entry;
    Real loop_entry_t = std::numeric_limits<Real>::quiet_NaN();
    SwitchStateMask loop_entry_m = initial_mask;
    bool loop_rl_ok = false;   // project_loop_entry's last call left its right limit in x_sig
    // A gate edge that changes the mode (ESDIRK43's interpolation test starts there).
    bool ip_e_gate = false;
    // edge_island_slots: (entry, slot) of each island capacitor whose edge slot is re-read
    // from a longer probe (restart_after_gate_event, below); empty: none
    std::vector<std::pair<Size, Real>> isl_fix;
    std::vector<pwl::HistoryEntry> isl_hv;
    Vector x_isl;
    Vector x_isl2;
    auto edge_island_slots = [&](const SwitchStateMask& m, Real dtp, bool at_dtp) PULSIM_STEP_DRIVER {
        constexpr Real kEps = std::numeric_limits<Real>::epsilon();
        auto noisy = [&](const pwl::HistoryEntry& e, const Vector& xv, Real dt) {
            const Real mag = std::max(std::abs(stamping::read_node_voltage(xv, e.from)),
                                      std::abs(stamping::read_node_voltage(xv, e.to)));
            return Real{8} * kEps * mag * Real{2} * e.C_or_L / dt
                   > opts.rtol * std::abs(e.i_prev) + atol_i(e.from, e.to);
        };
        bool any = false;
        for (const auto& e : entries) {
            any = any || (e.kind == pwl::DevicePool::StoredKind::Capacitor && noisy(e, x_trial, dtp));
        }
        if (!any) return;
        const Real dtp_keep = last_probe_dt, learned_keep = h_probe_learned;
        const bool ok_keep = last_probe_ok;
        const pwl::NewtonRoundoffAcceptance ro_keep = newton_roundoff;
        const Size ro_n = ro_accepts, retries = n_probe_newton_retries;
        const Real ro_w = ro_omega_max;
        const Index ro_r = ro_row;
        const bool err_keep = !newton_last_error.empty();
        if (err_keep) newton_last_error_box[1] = newton_last_error;
        const pwl::StepCtx ctx_keep = step_ctx;
        const Real d_cap = std::min(span_ref * Real{1e-6}, Real{0.01} * h_max);
        Real d = dtp;
        bool clean = false;
        // plain trbdf2: the last try is d_cap itself (x100 past it stopped at 2.65e-11 s on a
        // 2.65e-15 s probe: three flybacks' 22 uF output kept that probe's slot, 6.5e-6 V off
        // dsed next step; with it 7.6e-7 V). Not esdirk43: there it moved a snubbed island's
        // worst step 3.0e-3 -> 1.9e-2 V. probe_solve never shortens d, so the loop ends.
        const bool to_cap = opts.integrator != 1;
        while (!clean && (to_cap ? d < d_cap : d * Real{100} <= d_cap)) {
            d = to_cap ? std::min(d * Real{100}, d_cap) : d * Real{100};
            x_isl = x_trial;
            bool ok = false;
            try {
                ok = probe_solve(m, t, d, x_isl) && x_isl.allFinite();
                d = last_probe_dt;
            } catch (const std::runtime_error&) {
                ok = false;
            }
            if (!ok) break;
            clean = true;
            for (const auto& e : entries) {
                clean = clean && !(e.kind == pwl::DevicePool::StoredKind::Capacitor
                                   && noisy(e, x_isl, d));
            }
        }
        // at_dtp: the slot of a probe committed as a step of dtp. The clean probe's slot is the
        // current at t + d, off that of t + dtp by O(d) (the old mode's slots it starts from,
        // the current's slope). A probe of 2 d extrapolates it back to dtp.
        Real d2 = Real{0};
        if (clean && at_dtp) {
            x_isl2 = x_isl;
            bool ok = false;
            try {
                ok = probe_solve(m, t, Real{2} * d, x_isl2) && x_isl2.allFinite();
                d2 = last_probe_dt;
            } catch (const std::runtime_error&) {
                ok = false;
            }
            if (!ok || !(d2 > d)) d2 = Real{0};
        }
        last_probe_dt = dtp_keep;
        h_probe_learned = learned_keep;
        last_probe_ok = ok_keep;
        newton_roundoff = ro_keep;
        ro_accepts = ro_n;
        n_probe_newton_retries = retries;
        ro_omega_max = ro_w;
        ro_row = ro_r;
        if (err_keep) newton_last_error = newton_last_error_box[1]; else newton_last_error.clear();
        step_ctx = ctx_keep;
        if (!clean) return;
        for (Size k = 0; k < entries.size(); ++k) {
            const auto& e = entries[k];
            if (e.kind != pwl::DevicePool::StoredKind::Capacitor || !noisy(e, x_trial, dtp)) continue;
            auto slot_of = [&](const Vector& xv, Real dd) {
                const Real v_p = stamping::read_node_voltage(xv, e.from)
                                 - stamping::read_node_voltage(xv, e.to);
                return Real{2} * e.C_or_L / dd * (v_p - e.v_prev) - e.i_prev;
            };
            // the committed probe: only a slow current's slot of a capacitor with both ends in
            // one floating island. A capacitor the clean probe moved by more than 1e-3 of its
            // voltage is in a mode as fast as d (an LLC's 200 pF switch node through the 1 mOhm
            // switch, tau 0.2 ps: its slot read 174 kA); an LLC's resonant capacitor (one end
            // on the switch node) fired it too (+25 % steps on three draws).
            if (at_dtp) {
                const auto isl_of = [&](Index v) {
                    return v >= 0 && v < static_cast<Index>(cm.sn.size()) ? cm.sn[static_cast<Size>(v)]
                                                                         : Index{-1};
                };
                if (isl_of(e.from) < 0 || isl_of(e.from) != isl_of(e.to)) continue;
                const Real v_d = stamping::read_node_voltage(x_isl, e.from)
                                 - stamping::read_node_voltage(x_isl, e.to);
                if (!(std::abs(v_d - e.v_prev)
                      <= Real{1e-3} * std::max(std::abs(v_d), std::abs(e.v_prev)))) continue;
            }
            const Real i1 = slot_of(x_isl, d);
            isl_fix.emplace_back(k, d2 > Real{0}
                                        ? i1 + (dtp - d) * (slot_of(x_isl2, d2) - i1) / (d2 - d)
                                        : i1);
        }
    };
    auto restart_after_gate_event = [&](bool settled, Real t_gates,
                                        Real hp, bool commit) {
        edge_layer_t1 = -std::numeric_limits<Real>::infinity();   // every path: no layer yet
        if (sens.on()) [[unlikely]] {   // group 6: the edge, at a landed instant
            sens.time_event(t, x_mask, settled ? gates_decided : mask_at(t_gates), true);
        }
        if (!opts.refresh_after_event) {
            return;
        }
        SwitchStateMask m_probe = gates_decided;
        if (!settled) {
            m_probe = mask_at(t_gates);
            try {
                probe_solve(m_probe, t, hp, x_trial);
            } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                throw;
            } catch (const std::runtime_error&) {
                return;   // no usable probe: keep the old slots
            }
            ++st.n_refresh_probes;
        }
        if (!last_probe_ok || !x_trial.allFinite()) {
            return;
        }
        // Entering a mode with dependent states: the probe is a trapezoidal
        // step of femtoseconds across an impulse (1e13 V on a 10 A cut-set),
        // no state to commit nor derivatives to keep; the next step is the
        // SDIRK re-initialisation from the committed state. A capacitor loop
        // is recorded here, at the edge (project_loop_entry).
        if (structure.active()
            && !reinit.entering(structure, m_probe, false).empty()) {
            // the band's scale from the loop's right limit, not the impulse probe: a load
            // dropped 1 us before the diode's zero at this edge kept the heavy band and the
            // turn-off was 245 us late (avg v(o) -0.475 V against dsed's -0.318 V)
            if (project_loop_entry(m_probe, x_trial) && loop_rl_ok && has_diodes) {
                if (peak_t != t) diodes.note_on_peak(x, !(x_mask == peak_mask) || peak_probe);
                diodes.note_on_peak(x_sig, true);
                peak_mask = m_probe;
                peak_t = t;
                peak_probe = true;   // the restart's commit restarts the peak
                peak_probe_t = std::numeric_limits<Real>::quiet_NaN();
            }
            return;
        }
        // A source edge across a capacitor (0 -> 10 V at 1 us into 1 uF || 1k): the probe
        // carried the jump as a femtosecond row of -2·C·Δv/h (-5.8e9 A; res.integral('i(V)')
        // -1.0185e-5 C for pwl's -4.0e-8). The edge's state is the charge-shared one under
        // the post-edge sources, recorded as the start records it; the probe is retaken from it.
        auto caps_jumped = [&]() {
            for (const auto& e : entries) {
                if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                const Real ya = entry_v(e, x), yb = entry_v(e, x_trial);
                if (!(std::abs(yb - ya)
                      <= atol_of(e) + opts.rtol * std::max(std::abs(ya), std::abs(yb)))) {
                    return true;
                }
            }
            return false;
        };
        // (an edge at t_end stores no row after it: nothing to record, as on pwl)
        if (!sens.on() && t_gates < opts.t_end - h_min && caps_jumped()) {
            // the share is linear in the sources: two shares past t extrapolate to its right
            // limit, so a ramp's corner (rise > 0) moves nothing and keeps its committed probe
            const auto y1 = cap_share(m_probe, t_gates);
            const auto y2 = cap_share(m_probe, t + Real{2} * (t_gates - t));
            if (y1 && y2
                && record_source_share(Real{2} * *y1 - *y2, t,
                                       static_cast<long>(result.times.size()), m_probe)) {
                try {
                    probe_solve(m_probe, t, hp, x_trial);
                } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                    throw;
                } catch (const std::runtime_error&) {
                    return;   // no usable probe: the projected state, the old slots
                }
                ++st.n_refresh_probes;
                if (!last_probe_ok || !x_trial.allFinite()) return;
            }
        }
        // probes R2 (slice 3c): the edge's two sides after the settle.
        if (hooks != nullptr && hooks->has_event() && !(m_probe == x_mask)) {
            hooks->event(t, x, x_mask, ev_row(x_trial, m_probe, last_probe_dt), m_probe);
        }
        // also under the same mask (a source corner): the readings jump
        if (lt) lt->event(t, x, x_mask, x_trial, m_probe);
        // The turn-off band's scale from the new mode's right limit: the first commit after
        // an edge may already lie past the diode's current zero (a load dropped 1 us before
        // it: the heavy band was kept and the diode stayed on for a half-cycle). The probe is
        // provisional: the next commit restarts the peak again unless it is past the zero (a
        // 1 pF output capacitor still carried the heavy current 2 fs after the drop).
        // The pre-edge commit is noted first (the iteration's end, which would, skips this t).
        if (has_diodes) {
            if (peak_t != t) diodes.note_on_peak(x, !(x_mask == peak_mask) || peak_probe);
            diodes.note_on_peak(x_trial, !(m_probe == x_mask));
            peak_mask = m_probe;
            peak_t = t;
            peak_probe = true;
            peak_probe_t = t + last_probe_dt;   // a committed probe is that state: not a restart
        }
        const Real dtp = last_probe_dt;
        ++st.n_derivative_refreshes;
        post_event_pending = true;
        // The step after an edge starts from the consistent x0+: the states
        // are continuous, the algebraic unknowns and the derivative slots
        // are those of the NEW mode at the edge. The probe used to be
        // COMMITTED as a trapezoidal step of h_p = 1e-6 x the pre-edge step
        // whose first slot is the PRE-edge derivative: across a channel /
        // C_oss loop of tau = 0.6 ps it stopped at 38.94 V where the ODE is
        // at 30.67 V, and the loss port booked it from the right limit's
        // 2.3 MW (+4.4 % conduction energy, release group D3).
        //  - A circuit with a stateful kind: the SDIRK(2,2) restart from x,
        //    as after a diode event; its backward-Euler stages read no slot,
        //    its commit stores the new mode's. (The probe is no right limit
        //    there: 0.47 tau of the C_oss loop, its slot half a decay late.)
        //  - Otherwise: the slots from the probe, which KCL balances under the
        //    new mode at t + h_p (the probe's companion current, not the stale
        //    slot), and the next step is TR-BDF2 from x. The SDIRK step there
        //    cost +40 .. +90 % accepted steps on linear PWM circuits (its
        //    estimate is first order), moved two esdirk43 scoreboard cells out
        //    of their class, and on a vcswitch forward converter (a Newton law,
        //    no stateful kind) its stage-2 base, extrapolated across the
        //    source jump, failed Newton down to h_min (ll13).
        // A stateful kind restarts by SDIRK only where the edge changes the
        // mode (a source corner under the same mask keeps TR-BDF2: SDIRK
        // there tripled the restart steps of a saturable boost's pulse
        // source and gave an idle IGBT tail extra steps). An edge under the
        // same mask (a corner, or a gate edge the stamped mask does not see)
        // commits its probe, as 2.1.0 did (below).
        const bool lin = !opts.sdirk_on_linear_circuits
            && !(hs.any() && !(m_probe == x_mask));
        const Real t_plus = t + dtp;
        // A probe whose Newton stalled at hp was retaken 100x longer: its
        // slots are then those of t + dtp, many time constants of the new
        // mode past the edge (ll13's off-state drain, tau ~ 2e-13 s, probe
        // 4.6e-12 s), not the right limit; a TR-BDF2 step from x reading
        // them was rejected down to h_min. That probe is a step of its own
        // and stays committed, as before D3.
        // Likewise a probe whose stored states MOVED over dtp by more than
        // their tolerance: on the flyback (leakage into a 1 uS open switch,
        // tau ~5 ps against a 1-3 ps probe) the step from x with its slots
        // was rejected down to h_min (744 forced accepts, 33 chatter breaks;
        // cad6ab6b: 0 / 0). The rule also takes edges that only ramp (a DCM
        // turn-on from i = 0): those keep cad6ab6b's committed probe. A
        // curvature test (a second probe over 2 dtp, y2 - 2 y1 + y0) told
        // ramps apart but left 22 forced accepts on the flyback (its turn-on
        // edges then took the sample path): not adopted (release D3 notes).
        auto probe_moved = [&]() {
            for (const auto& e : entries) {
                const bool cap = e.kind == pwl::DevicePool::StoredKind::Capacitor;
                const Real ya = cap ? entry_v(e, x) : x[e.inductor_branch_var_id];
                const Real yb = cap ? entry_v(e, x_trial) : x_trial[e.inductor_branch_var_id];
                if (!(std::abs(yb - ya)
                      <= atol_of(e) + opts.rtol * std::max(std::abs(ya), std::abs(yb)))) {
                    return true;
                }
            }
            return false;
        };
        bool rl_row = false;   // this edge wrote a right-limit row (below)
        // The edge's RIGHT limit, recorded on every path of this function from here on (the
        // trajectory is untouched): x(t+), the states those of t, every other unknown the new
        // mode's (or the post-corner sources') at t. Without a stateful kind it is the probe's
        // back-substitution (record_right_limit, no factorization); where that keeps the probe
        // (a Newton law, a state the equations fix) a probe 1e-3 dtp long, as below. Before,
        // only a stateful kind's mode change stored one: a linear circuit's edge showed its
        // after-value first on the post-edge row, dtp later (a 16 MHz ring at a 510 ps probe
        // read 12.52 V for 10.009 V), and an edge at a step boundary or a tick none at all.
        // edge_rl_short_probe: that short probe (see the post-edge row's note below); it
        // overwrites the last right-limit row on success.
        auto edge_rl_short_probe = [&]() PULSIM_STEP_DRIVER -> bool {
            Vector x_rl = x_trial;
            bool rl_ok = false;
            Real rl_dt = Real{0};   // the probe's own dt (restored below)
            {
                const Real dtp_keep = last_probe_dt, learned_keep = h_probe_learned;
                const bool ok_keep = last_probe_ok;
                const pwl::NewtonRoundoffAcceptance ro_keep = newton_roundoff;
                const Size ro_n = ro_accepts, retries = n_probe_newton_retries;
                const Real ro_w = ro_omega_max;
                const Index ro_r = ro_row;
                const bool err_keep = !newton_last_error.empty();   // copied only when set
                if (err_keep) newton_last_error_box[1] = newton_last_error;
                const pwl::StepCtx ctx_keep = step_ctx;
                try {
                    rl_ok = probe_solve(m_probe, t, dtp * Real{1e-3}, x_rl)
                            && last_probe_dt < dtp && x_rl.allFinite();
                    rl_dt = last_probe_dt;
                } catch (const std::runtime_error&) {
                    rl_ok = false;
                }
                last_probe_dt = dtp_keep;
                h_probe_learned = learned_keep;
                last_probe_ok = ok_keep;
                newton_roundoff = ro_keep;
                ro_accepts = ro_n;
                n_probe_newton_retries = retries;
                ro_omega_max = ro_w;
                ro_row = ro_r;
                if (err_keep) newton_last_error = newton_last_error_box[1]; else newton_last_error.clear();
                step_ctx = ctx_keep;
            }
            if (rl_ok) {   // the row's states: the last ones pushed
                if (cm_on) [[unlikely]] island_cm(x_rl, m_probe, rl_dt);
                std::copy(x_rl.data(), x_rl.data() + x_rl.size(),
                          result.right_limit_states.end() - x_rl.size());
            }
            return rl_ok;
        };
        // The last right-limit row withdrawn: the probe it holds moved over dtp and no short
        // probe replaced it (a Newton solve that failed, a sensitivity run), so it is not the
        // value at the edge (a ring with a Shockley diode stored 12.62 V for 10.09 V). The
        // edge is reported without one, counted in n_right_limit_fallbacks.
        auto drop_edge_rl = [&]() PULSIM_STEP_DRIVER {
            const Size w = static_cast<Size>(x_trial.size());
            const Size nb = static_cast<Size>(graph.num_switches());
            result.right_limit_index.pop_back();
            pop_right_limit_origin();
            result.right_limit_states.resize(result.right_limit_states.size() - w);
            result.right_limit_switch_bits.resize(result.right_limit_switch_bits.size() - nb);
            ++result.n_right_limit_fallbacks;
        };
        // The edge's right-limit row from `row` (a stateful kind's: the probe, then the short probe).
        auto push_edge_rl = [&](const Vector& row) PULSIM_STEP_DRIVER {
            const Size nb = static_cast<Size>(graph.num_switches());
            result.has_event_limits = true;
            result.event_limit_width = static_cast<Size>(row.size());
            result.event_limit_switches = nb;
            const Size k = result.times.size() - 1;
            if (!result.right_limit_index.empty() && result.right_limit_index.back() == k) {
                result.right_limit_index.pop_back();   // a second restart at t: the last one
                pop_right_limit_origin();
                result.right_limit_states.resize(result.right_limit_states.size() - row.size());
                result.right_limit_switch_bits.resize(result.right_limit_switch_bits.size() - nb);
            }
            result.right_limit_index.push_back(k);
            rl_from_diode.push_back(0);
            ++result.gate_edge_right_limits;
            result.right_limit_states.insert(result.right_limit_states.end(),
                                             row.data(), row.data() + row.size());
            for (Size b = 0; b < nb; ++b) {
                result.right_limit_switch_bits.push_back(m_probe.get(b) ? 1 : 0);
            }
        };
        // (record_right_limit's own guard: a post-event row at t keeps its event's)
        if (opts.edge_limits && lin && result.times.back() == t && event_sample_t != t && t < opts.t_end
            && x_trial.allFinite() && !record_right_limit(m_probe, x_trial, false)
            && probe_moved()) {
            // the probe kept (a Newton law, or a state the equations fix) is the right
            // limit to the step's own tolerance unless its states moved over dtp; only then
            // the short probe (a refactorization per edge: +800 on a VSI's 800 edges, and
            // two masks rebuilt). Not on a sensitivity run: the probe's sensitivity stage below reads the factor the
            // short probe would overwrite (1073 for -0.00152 on a gated RC with a Shockley
            // diode), and a run must keep its factor traffic with sensitivities on or off:
            // there the moved probe is withdrawn. With a Newton law the short probe is a
            // Newton solve 1e-3 dtp past the edge from the probe's state (the right limit to
            // 1e-3 of the probe's move); one that fails withdraws the row.
            if (sens.on() || !edge_rl_short_probe()) drop_edge_rl();
        }
        // ESDIRK43's interpolation test starts at a mode change whose femtosecond probe
        // moved the states: the edge excited a mode as fast as the probe (an L/R_off
        // spike: ll13 0.17 ps, a flyback 10 ps). Not at every mode change: a VSI's dead
        // band then resolved a late diode decision's residual current in g_off as a
        // spike (2389 V on the star for dsed's 557 V).
        if (lin && !(m_probe == x_mask) && probe_moved()) ip_e_gate = true;
        // A source corner under the same mode keeps 2.1.0's committed probe
        // too: the corner's slot is no jump (the states' derivatives are
        // continuous), and the restart from x with the probe's slots cost a
        // matched line into an RC load at rtol 1e-6 7 rejects (2.1.0: 2).
        if (lin && (dtp > hp * Real{1.0001} || probe_moved() || m_probe == x_mask) && commit
            && t_plus < opts.t_end - h_min
            && t_plus < queue.next_of(events::Kind::ControlTick) - h_min) {
            // A mode change commits backward Euler too: the probe's trapezoid takes the
            // PRE-edge slot, so it books dtp/2 of the old mode's drop where the new mode's
            // spike belongs (ll13's switches +22 % per turn-off, the loss port reading
            // the step at its end as backward Euler does).
            // Taken with sensitivities on as well (their stage is backward Euler on the
            // 2 dtp factor below): a run keeps its trajectory with them on or off.
            const bool be = (dtp > hp * Real{1.0001} || !(m_probe == x_mask)) && !hs.any()
                            && be_probe_step(m_probe, t, dtp, x_be);
            if (be) x_trial = x_be;
            // plain trbdf2: the committed probe's island capacitor slots, as on the
            // slots-from-probe path below (two interleaved flybacks: the second island at 1.2e7 V
            // common mode on a 1.2e-14 s probe, its 94 uF output's slot 11.8 A for 2.12 A, worst
            // step 1.7e-3 -> 1.9e-6 V against dsed over 21 ulp draws). Not esdirk43: there it
            // sent a forward converter with a reset winding to max_steps.
            isl_fix.clear();
            if (opts.integrator != 1 && cm_on && !sens.on()) [[unlikely]] {
                edge_island_slots(m_probe, dtp, true);
            }
            step::commit(history, hs, x_trial, dtp,
                         be ? pwl::TrBdf2Stage::BackwardEuler : pwl::TrBdf2Stage::Trapezoidal);
            if (!isl_fix.empty()) [[unlikely]] {
                history.snapshot_into(isl_hv);
                for (const auto& [k, i_new] : isl_fix) isl_hv[k].i_prev = i_new;
                history.restore(isl_hv);
            }
            if (learn_gates) {
                gate.learn_toggles(diodes.num_gated() > 0 ? switch_fn(t_gates)
                                                          : m_probe, t);
            }
            if (sens.on()) [[unlikely]] {   // the probe's step: trapezoid or backward Euler
                sens.begin_step(t, x);
                if (be) {   // be_probe_step's solve: the trapezoid over 2 dtp from zero slots
                    sens_stage(0, step::psi_backward_euler_on(Real{2} * dtp), m_probe,
                               Real{2} * dtp, x_trial, t_plus);
                } else {
                    sens_stage(0, step::psi_trapezoidal(dtp), m_probe, dtp, x_trial, t_plus);
                }
                sens.commit(t_plus);
            }
            x = x_trial;
            if (cm_on) [[unlikely]] island_cm(x, m_probe, dtp);
            x_sig = x;
            const Real t_hook0 = t;
            t = t_plus;
            drop_superseded_event_sample(t);
            if (be && result.times.back() == t_hook0) {
                // backward Euler's line starts at its end: the readings integrate the step
                // by its own rule (ll13's avg v(drain) read half of each long probe's
                // Lm*dI: 38.22 V against 45.46 V)
                const Size nb = static_cast<Size>(graph.num_switches());
                result.has_event_limits = true;
                result.event_limit_width = static_cast<Size>(x.size());
                result.event_limit_switches = nb;
                result.quadrature_after.push_back(result.times.size() - 1);
                result.quadrature_times.push_back(t_hook0);
                result.quadrature_states.insert(result.quadrature_states.end(), x.data(),
                                                x.data() + x.size());
                for (Size b = 0; b < nb; ++b) {
                    result.quadrature_switch_bits.push_back(m_probe.get(b) ? 1 : 0);
                }
                result.quadrature_held.push_back(0);
            }
            push_time(t, "gate-edge");
            result.states.push_back(x);
            result.event_iteration_count.push_back(0);
            result.record_switch_state(m_probe);
            device_state_once(t, x);
            if (hooks) hooks->accepted(t_hook0, t, x, m_probe);
            if (lt) lt->accept_step(t_hook0, t, x, m_probe, nullptr, be ? 0 : 0.5, 0, be ? 1 : 0.5);
            if (structure.active()) reinit.note(m_probe);
            x_mask = m_probe;
            x_mask_known = true;
            gates_decided = m_probe;
            return;
        }
        // The slots from the probe on both paths: the SDIRK stages read none,
        // but a diode landing inside that step solves a trapezoidal step from
        // them and commits it (review of D3: the pre-edge slots under the new
        // mask, the defect the probe commit had).
        const bool sampled = commit && t_plus < opts.t_end - h_min
            && t_plus < queue.next_of(events::Kind::ControlTick) - h_min;
        if (sampled) device_state_once(t, x);   // the left side's row, before the slots move
        // at most once per run (a cancel or tick stop here reads the post-edge slots)
        else if (t_plus >= opts.t_end - h_min) keep_pre_edge_state();
        if (sens.on()) [[unlikely]] {   // the slots move, x and t do not: mirrored
            sens.begin_step(t, x);
            sens_stage(0, step::psi_trapezoidal(dtp), m_probe, dtp, x_trial, t_plus);
            sens.adopt_stage_slots();
        }
        // A floating island's probe sits at the solve's round-off common mode (eps·C/(h·g): the
        // flyback's secondary, 47 uF on a 1 MOhm tie, at 1.07e5 V on a 2 fs probe), so a
        // capacitor's voltage in it is a difference of two 1e5 V values, good to ~1e-11 V, and its
        // slot 2C/h·dv is off by amperes (Cout 1.138 A for 0.376 A: the next 153 ns step moved
        // vout 0.88 mV against dsed). Such a capacitor's slot is read from a probe retaken
        // longer until that noise (it falls as 1/h^2) is below its tolerance; the edge's rows,
        // its other slots and its sample keep the short probe. (A probe with the island
        // correction at every solve, cm_u, has its own rule in probe_solve.)
        isl_fix.clear();
        if (lin && cm_on && !sens.on()) [[unlikely]] edge_island_slots(m_probe, dtp, false);
        history.refresh_derivatives(x_trial, dtp);
        if (!isl_fix.empty()) [[unlikely]] {
            history.snapshot_into(isl_hv);
            for (const auto& [k, i_new] : isl_fix) isl_hv[k].i_prev = i_new;
            history.restore(isl_hv);
        }
        if (lt) lt->slots_rewritten();
        hs.refresh_derivatives(x_trial, dtp);
        if (lin) {
            edge_slots_t = t;
            edge_slots_m = m_probe;
        } else {
            sdirk_left = std::max(sdirk_left, Size{1});
            sdirk_gate = true;
        }
        // The settle decided the diodes on the probe at t + dtp; the restart
        // starts from x at t. A diode the edge leaves on its FORBIDDEN side
        // at x (case A, a hard turn-on into a conducting Dl: OFF at
        // v_D = 0.71 V > V_f = 0.7 V, back below V_f 30 as later) read a
        // first step shorter than dtp as a crossing back and turned on
        // again: chatter, h floored at h_chatter, 174 forced accepts, the
        // turn-on energy +0.29 % (2.1.0, which committed the probe, +0.005 %).
        // Such a diode keeps the settle's bit over [t, t + dtp] (the span the
        // probe decided it on; 2.1.0 committed it there): its crossing test
        // is skipped on a step that ends inside that span; a longer step is
        // tested (its s1 and stage signal lie past the layer). (A floor h >= dtp instead forced a 1 ps step across
        // the C_oss buck's 0.6 ps loop: its conduction energy +0.06 -> +0.32 %.)
        edge_layer.assign(has_diodes ? diodes.entries().size() : 0, 0);
        if (!lin) {
            for (Size d = 0; d < edge_layer.size(); ++d) {
                const Real sx = detail_trbdf2::crossing_signal(diodes, d, x);
                if (detail_trbdf2::forbidden(diodes, d, sx)
                    && std::abs(sx) > detail_trbdf2::held_tolerance(diodes, d, x)) {
                    edge_layer[d] = diodes.entries()[d].is_on ? 2 : 1;   // the decided bit + 1
                    edge_layer_t1 = t_plus;
                }
            }
        }
        x_edge = x_trial;
        x_edge_t = t;
        // a real edge at the instant a jump repeat was armed (see the commit): its own
        // restart, from scratch, and no more repeats
        if (edge_rejump_armed_t == t) {
            edge_jump_t = edge_h0_t = edge_rejump_armed_t = std::numeric_limits<Real>::quiet_NaN();
        }
        edge_jumps_left = 0;
        edge_mask0 = x_mask;
        // x is the pre-edge solve and the slots are the probe's on both
        // paths: a snapshot taken before the next commit (a cancel stop)
        // must say so (post_edge_derivatives), or a resume reads the
        // post-edge slots as x's own without the restart (review A of D3).
        slots_only_t = t_plus;   // where the unused probe reached
        // No sample across t_end or a controller tick (the step to it
        // starts from x anyway): the slots only, for a snapshot, and the
        // right limit (a linear circuit's was recorded above).
        if (!sampled) {
            if (opts.edge_limits && !lin && !result.times.empty() && result.times.back() == t
                && t < opts.t_end) {
                push_edge_rl(x_trial);
                if (!edge_rl_short_probe() && probe_moved()) drop_edge_rl();
            }
            return;
        }
        // The toggle is at the edge, not at the next step's start.
        if (learn_gates) {
            // m_probe is a stamped mask: a gated device's bit there is its
            // conduction state, not its gate.
            gate.learn_toggles(diodes.num_gated() > 0 ? switch_fn(t_gates)
                                                      : m_probe, t);
        }
        // The right limit is recorded, not committed (as a diode event's):
        // the trace shows the edge as a jump, not a ramp across the first
        // step (losses and charges integrated over the samples, DECISIONS 7).
        x_sig = x_trial;
        gates_decided = m_probe;
        drop_superseded_event_sample(t);
        const Vector& x_row = cm_on ? cm_row(x_trial, m_probe, dtp) : x_trial;   // the stored post-edge row
        // The edge sample's RIGHT limit (result.right_limit_*, as the fixed
        // engine's restart steps record it): the probe under the new mode.
        // Without it the record integrates [t, t + dtp] from the left
        // limit: case A's Sh turns on at P0 = 1.6e8 W and P0 dtp / 2 was
        // lost (0.022 uJ at rtol 1e-9, 0.12 uJ at the defaults' 1.5 fs).
        // (A linear circuit's was recorded above, before the slots moved.)
        if (!lin && !result.times.empty() && result.times.back() == t && t < opts.t_end) {
            push_edge_rl(x_row);
            rl_row = true;
        }
        push_time(t_plus, "post-edge");
        result.probe_rows.push_back(result.times.size() - 1);
        result.states.push_back(x_row);
        result.event_iteration_count.push_back(0);
        result.record_switch_state(m_probe);
        event_sample_t = t_plus;
        // ONE rule for the post-edge sample (no right-limit field on this
        // engine yet; the integration line moves it there): every consumer
        // of the stored rows gets it as a stored state that is not a step.
        // The external devices' readings with the probe's slots (ds_t stays
        // t_e: the next commit's row is still due), the recorder feed's
        // sample, withdrawn with the row (drop_superseded_event_sample).
        if (hook_ds) hooks->device_state(t_plus, x_row, hs);
        // The lines' past holds the right limit too: with only x(t) and the
        // next commit, a front launched at the edge reached the far end a
        // delay later as a ramp over that step (the lattice's 5/9 plateau
        // read 0.5555555631, 2.1.0 committed the probe: exact).
        if (lines) {
            lines->commit(t_plus, x_trial);
            line_sample_t = t_plus;
        }
        if (hooks != nullptr && hooks->has_sample()) {
            hooks->sample(t_plus, &x_row, &m_probe);
            gate_sample_t = t_plus;
        }
        // The row is the CONSISTENT right limit the restart starts from:
        // x's states, the new mode's algebraic unknowns at t (a probe
        // 1e-3 dtp long: its states move 1e-3 of the edge probe's). The
        // edge probe itself sits dtp past the edge (1.5 fs into case A's
        // 0.6 ps loop at the defaults: v_sw -0.3586 against -0.71 before
        // and -0.70 on the next sample, a spike, when the first step was
        // shorter than dtp and the post-edge sample was dropped); it is
        // the fallback when this solve fails. What later code reads is
        // restored (probe dt / ok, learned floor, roundoff run, its counters,
        // step context) and it runs after every consumer of the probe; the
        // solve counters and one extra factorization per such edge remain.
        if (rl_row && !edge_rl_short_probe() && probe_moved()) drop_edge_rl();
    };

    // ---- L-stable SDIRK(2,2) restart (Alexander, gamma_s = 1 - 1/sqrt2) ----
    // Stage 1: backward Euler over gamma_s*h from x_n; stage 2: backward
    // Euler over gamma_s*h from x_n + ((1-gs)/gs)(X_1 - x_n). C/(gs h)
    // equals 2C/(gamma h), so both stages are the trapezoidal companion
    // at dt = gamma*h with the DERIVATIVE slots zeroed and the STATE slots
    // set to the stage's base: the same factor, no new history method.
    // The stateful kinds' q rows take the same BE stages (ed_sdirk_base /
    // ed_hs_commit, shared with esdirk43): every circuit can restart.
    const Real gs = step::Sdirk22::restart_gamma();
    // ---- the SDIRK restart after a diode turn-off on a linear circuit ----
    // A diode with g_off > 0 that turns off leaves the inductor it carried
    // on a g_off path: an L*g_off mode (tau ~ 2e-13 s on the DCM buck) the
    // raw TR-BDF2 estimate reads as error at any h, so each turn-off was
    // followed by a reject cascade down to ~1e-12 s and four or five steps
    // back up (1,806 steps below 1e-11 s in 400 periods). One SDIRK(2,2)
    // step damps it (L-stable, stiffly accurate); its embedded estimate
    // h(1-gs)(k1-k2) still reads the damped jump (k1 = jump/(gs h), constant
    // in h), so on that step the estimate is filtered, W^-1 est with the
    // stage factor W (Hosea-Shampine). Measured on the DCM buck: 7,608 ->
    // 4,212 accepted steps, 4,306 -> 2,753 rejects, no step below 1e-11 s
    // away from the event records (add-branch-form-ideal-switch DECISIONS 24).
    const bool sdirk_off_lin = opts.sdirk_after_turn_off
                               && !nl_effective && !sdirk_ok;
    bool sdirk_event = false;   // the pending restart came from such an event
    auto restart_ok = [&]() { return sdirk_ok || sdirk_event || sdirk_gate; };
    // A diode with g_off > 0 turned off (an ideal branch-form diode leaves
    // no L*g_off mode; its entries re-initialise by D4).
    auto turned_off = [&](const std::vector<bool>& before) {
        const std::vector<bool> now = diodes.snapshot_on_bits();
        const auto ents = diodes.entries();
        for (std::size_t i = 0; i < before.size() && i < now.size(); ++i) {
            if (before[i] && !now[i] && ents[i].g_off > Real{0}) return true;
        }
        return false;
    };
    // D4 (add-branch-form-ideal-switch): a step that enters a mode with
    // dependent states (an inductor cut-set opened, a capacitor loop closed
    // by ideal elements) through a gated change, or at the start, and the
    // two after it are SDIRK(2,2) steps on every circuit: backward-Euler
    // stages conserve flux / charge across the jump, where the trapezoidal
    // stage rings on the algebraic unknown for ever (+-397 V, 7.0e10 V).
    // The three-step count is the fixed engine's restart rule.
    constexpr Size kReinitSteps = 3;
    Size reinit_left = 0;
    Vector x_pre;   // the committed state before a step (records only)
    const Size n_sdirk_diode = opts.sdirk_after_diode_event;
    // ---- the SDIRK restart size, remembered per diode transition ----
    // The restart step was taken at the PRE-event h, which the step
    // controller sized for a smooth interval: on the MOSFET half bridge
    // 215 of 240 rejects were that step (err 2.4-3.5 at 4-5e-7 s, then
    // accepted at about half). Like the post-gate-edge memory, the
    // controller's proposal after the last accepted restart step for
    // the same diode turning the same way starts the next one.
    std::vector<Real>& h_mem_diode = lte_ctrl.h_mem_diode;
    Size& diode_slot = lte_ctrl.diode_slot;
    auto restart_size_after_diode_event = [&](Size d) {
        if (!restart_ok() || n_sdirk_diode == 0) {
            diode_slot = Size(-1);   // no restart: remember no size for it
            return;
        }
        const Size nd = diodes.entries().size();
        if (h_mem_diode.size() != 2 * nd) {
            h_mem_diode.assign(2 * nd, Real{0});
        }
        diode_slot = 2 * d + (diodes.entries()[d].is_on ? 1 : 0);
        if (h_mem_diode[diode_slot] > Real{0}) {
            h = std::min(h, h_mem_diode[diode_slot]);
        }
    };
    // ---- the post-event sample (ll08_buck_mosfet, 2026-11-13) ----
    // An SDIRK restart step is L-stable and its estimate sees the
    // differential variables only, so it may be long (500 ns on ll08,
    // where TR-BDF2 read stale derivatives and was rejected down to
    // ~10 ns). The algebraic variables JUMP at the event (V(sw) from
    // +24 V to -0.1 V when the freewheeling diode turns on), and with no
    // sample between the event and the end of that step the record
    // ramped across it: ll08's strict error 0.00231 -> 0.0252, its edge
    // instants 0.48 us late. The cascade's last probe is a real solve
    // under the post-event bits from the committed state, last_probe_dt
    // long: record it (not committed — the step still starts from x), so
    // the trace shows the jump where it happens.
    //
    // After a turn-off on a linear circuit the probe (femtoseconds) has not
    // moved the L*g_off mode (tau ~ 2e-13 s) the jump goes through: it read
    // v_D = -0.52 V where the circuit is at -34.7 V a picosecond later, and
    // the record then ramped across the 0.87 us restart step (a DCM boost's
    // recovery energy 9.9e-4 -> 2.4e-4 J). There the sample is a backward
    // Euler solve over dt_rec = max(h_min, 1e-4 h), the localisation's
    // conditioning floor: L-stable, it lands on the post-jump state.
    // The restart is kept only when that jump is instantaneous on the
    // trace: every state (inductor current, capacitor voltage) of the BE
    // solves over dt_rec and 2 dt_rec agrees within the step tolerance.
    // A slower mode is a transient the trace must show (a half-wave RL
    // rectifier: 31 mA decaying with tau = 1e-9 s through g_off = 1e-6 S;
    // skipped, its V(out) cell went 1.58e-5 -> 1.67e-4): TR-BDF2 steps.
    std::vector<pwl::HistoryEntry> hist_rec, hist_rec0, hist_ds;
    Vector b_rec, b_rec_src, x_rec, x_rec2;
    auto be_solve = [&](const SwitchStateMask& m, Real dt, Vector& out) {
        history.snapshot_into(hist_rec0);
        hist_rec = hist_rec0;
        for (auto& e : hist_rec) {   // backward Euler: no derivative slot
            if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                e.i_prev = Real{0};
            } else {
                e.v_prev = Real{0};
            }
        }
        history.restore(hist_rec);
        history.compute_b_extra(Real{2} * dt, b_rec);
        history.restore(hist_rec0);
        accumulate_sources(t + dt, b_rec_src);
        b_rec += b_rec_src;
        out = x;
        try {
            return solve_dispatch(m, Real{2} * dt, b_rec, out, /*trap=*/false)
                && out.allFinite();
        } catch (const std::runtime_error&) {
            return false;   // no record rather than a wrong one
        }
    };
    // each inductor entry's peak |i| over the rows since record_post_event's last esdirk43 cap
    std::vector<Real> ind_peak(entries.size(), Real{0});
    Size ind_peak_rows = 0;
    auto record_post_event = [&]() {
        // A record still pending is an earlier event's at this same t (every
        // commit drops or settles it): this event supersedes it. Kept, its
        // probe step could exceed this one's and the record went backward
        // (PSFB under 1e-15 fuzz: a post-event sample 8e-16 s before it).
        drop_superseded_event_sample(t);
        if (!restart_ok() || n_sdirk_diode == 0 || !last_probe_ok
            || !x_sig.allFinite()) {
            sdirk_event = false;   // the jump was not shown instant
            return;
        }
        Real tp = t + last_probe_dt;
        const Vector* xr = &x_sig;
        Real be_dt = Real{0};   // > 0: the row is the backward-Euler solve of this step
        // The mode is decided once (mask_at settles it: an ideal diode
        // closing a loop is released); the BE solves and the row read it.
        std::optional<SwitchStateMask> m_rec;
        if (sdirk_event) {
            // Pure overlay (no apply_gates: the event already applied them).
            m_rec = has_diodes ? switch_fn(t).overlay(diodes.current_diode_mask(),
                                                      diodes.diode_owned_bits())
                               : switch_fn(t);
            settle_mode(*m_rec);
            const Real dt_rec = std::max({h_min, Real{1e-4} * h,
                                          h_probe_learned});
            const bool solved = be_solve(*m_rec, dt_rec, x_rec)
                                && be_solve(*m_rec, Real{2} * dt_rec, x_rec2);
            bool instant = solved;
            for (Size i = 0; instant && i < entries.size(); ++i) {
                const auto& e = entries[i];
                const bool cap = e.kind == pwl::DevicePool::StoredKind::Capacitor;
                const Real ya = cap ? entry_v(e, x_rec)
                                    : x_rec[e.inductor_branch_var_id];
                const Real yb = cap ? entry_v(e, x_rec2)
                                    : x_rec2[e.inductor_branch_var_id];
                instant = std::abs(ya - yb) <= atol_of(e)
                    + opts.rtol * std::max(std::abs(ya), std::abs(yb));
            }
            if (!instant) {
                // esdirk43 (interpolation test off away from gate edges) accepted one
                // 0.35 us step across that mode, and its chord from the right limit
                // (an RCD clamp's 3.4e-5 A residual into g_off: 336 V) put 7.36 V on avg
                // v(d) against a 7.25 V excess: start the steps short, as TR-BDF2's
                // estimate makes it (the controller grows them once the mode has decayed)
                // Only for a material residual, judged on the inductors the turn-off left
                // decaying (those the two BE solves still move; all when a solve failed): either
                // a leftover above 1e-6 of the peak of the conduction it ends (the rows since the
                // last turn-off judged here), or a commutation (below).
                // A VSI phase current crossing zero inside a dead band leaves the locator's
                // 8e-7 A of 13 A (6e-8), cut off into g_off, and short steps there resolved it
                // into 5..7 kV where dsed reads 557 V (the documented workaround). The ratio
                // alone missed the RCD at Lp = 20 uH (2.9e-7) and the DCM buck (~7e-7), both
                // commutations. The commutation test alone missed cl_buck_pi's DCM turn-off: a
                // cut-off (i_s ~ 0) leaving 1e-5 A of 2.4 A, whose right limit (v(sw) = 0 with
                // 1e-5 A in g_off) the 0.5 us chord joined to v(sw) = 5 V: avg vL -2.74e-3 V
                // against L*di/T = -8.7e-14 V (7.3e-6 V with the short steps). Judged on the
                // run's peak, cl_buck_aggressive_pi's start-up 16.8 A hid the same 1.2e-5 A
                // leftover of a 2.85 A pulse (7e-7): avg vL -7.5e-4 V, 3.9e-7 V on the pulse's.
                if (opts.integrator == 1) {
                    for (; ind_peak_rows < result.states.size(); ++ind_peak_rows) {
                        const Vector& xs = result.states[ind_peak_rows];
                        if (xs.size() != x_sig.size()) continue;
                        for (Size i = 0; i < entries.size(); ++i) {
                            if (entries[i].kind == pwl::DevicePool::StoredKind::Capacitor) continue;
                            ind_peak[i] = std::max(ind_peak[i],
                                                   std::abs(xs[entries[i].inductor_branch_var_id]));
                        }
                    }
                    bool material = false;
                    for (Size i = 0; i < entries.size() && !material; ++i) {
                        const auto& e = entries[i];
                        if (e.kind == pwl::DevicePool::StoredKind::Capacitor) continue;
                        const Index v = e.inductor_branch_var_id;
                        if (solved && std::abs(x_rec[v] - x_rec2[v]) <= atol_k(v)
                                          + opts.rtol * std::max(std::abs(x_rec[v]), std::abs(x_rec2[v])))
                            continue;   // held: not the turn-off's leftover
                        const Real ii = std::abs(x_sig[v]);
                        material = ii > Real{1e-6} * std::max(ind_peak[i], ii);
                        // A fast mode seen by BE at d and 2d, i(d) = i_s + A/(1 + d/tau), gives
                        // rho = (i1 - i2)/(i0 - i1) = 1/(1 + 2d/tau) and A = (i0 - i1)(1 + rho)/
                        // (1 - rho). The current it leaves, i_s = i0 - A, above the solver's
                        // tolerance is a commutation (the current goes on in another path).
                        // Measured i_s: RCD flyback -5.8e-5 (Lp 20 uH), -2.1e-6 A (2 mH); DCM
                        // buck -2e-6..-4.9e-6 A; the VSI's dead band ~1e-9 A (8x under)
                        const Real d1 = x_sig[v] - x_rec[v], d2 = x_rec[v] - x_rec2[v];
                        const Real rho = d1 != Real{0} ? d2 / d1 : Real{-1};
                        if (!material && solved && rho > Real{0} && rho < Real{1}) {
                            const Real i_s = x_sig[v] - d1 * (Real{1} + rho) / (Real{1} - rho);
                            material = std::abs(i_s) > atol_k(v) + opts.rtol * ii;
                        }
                    }
                    if (material) h = std::min(h, Real{10} * dt_rec);
                    // the next turn-off is judged on its own conduction's peak
                    std::fill(ind_peak.begin(), ind_peak.end(), Real{0});
                }
                sdirk_event = false;   // TR-BDF2 steps, no record
                return;
            }
            tp = t + dt_rec;
            xr = &x_rec;
            be_dt = dt_rec;
        }
        if (tp >= opts.t_end - h_min
            || tp >= queue.next_of(events::Kind::ControlTick) - h_min) {
            sdirk_event = false;   // no post-jump sample: no turn-off restart
            return;
        }
        // The bits the probe was solved under (a landing has already
        // reset gates_decided to its pre-commutation mask).
        // Pure overlay: a record must not re-apply the gates (combine
        // sets g and opens a gate-held device). After an instant jump the
        // record is the mode the BE solves were decided under (m_rec).
        const SwitchStateMask m_row = m_rec ? *m_rec
            : has_diodes ? switch_fn(t).overlay(diodes.current_diode_mask(),
                                                diodes.diode_owned_bits())
                         : switch_fn(t);
        // the row only (x_sig is the crossing signal's); BE over be_dt: the companion at 2·be_dt
        if (cm_on) [[unlikely]] xr = &cm_row(*xr, m_row, be_dt > Real{0} ? Real{2} * be_dt : last_probe_dt);
        push_time(tp, "post-event");
        result.probe_rows.push_back(result.times.size() - 1);
        result.states.push_back(*xr);
        result.event_iteration_count.push_back(0);
        if (hook_ds) {   // a stored row: its device readings (as post-edge)
            // probes 6.1: a capacitor reads the companion current of the
            // solve that made the row (not committed: the slots after it)
            history.snapshot_into(hist_ds);
            if (be_dt > Real{0}) history.update_from_state_backward_euler(*xr, be_dt);
            else history.refresh_derivatives(*xr, last_probe_dt);
            hooks->device_state(tp, *xr, hs);
            history.restore(hist_ds);
        }
        result.record_switch_state(m_row);
        event_sample_t = tp;
    };
    // ReinitRecord.charges of the records from n0 on (res.avg / res.integral add them; the
    // fixed engine's rule): through each listed element, the charge its loop capacitors'
    // jumps (x -> xp) put through it by KCL (pwl::loop_charges: alone at an end, then
    // peeled along a chain of switches; 0 through an OFF one), NaN where undecided.
    auto record_charges = [&](Size n0, const SwitchStateMask& m, const Vector& xp,
                              const std::vector<Index>& caps) PULSIM_STEP_DRIVER {
        auto cap_out = [&](Index n) {
            Real q = 0;
            for (const auto& e : history.entries()) {
                if (std::find(caps.begin(), caps.end(), e.branch_id) == caps.end()) continue;
                const Real dq = e.C_or_L * (entry_v(e, xp) - entry_v(e, x));
                if (e.from == n) q += dq;
                if (e.to == n) q -= dq;
            }
            return q;
        };
        const auto q_kcl = pwl::loop_charges(graph, pool, m, cap_out);
        for (Size r = n0; r < result.reinit_records.size(); ++r) {
            auto& rec = result.reinit_records[r];
            rec.charges.clear();
            for (const auto& nm : rec.devices) {
                Index b = 0;
                while (b < graph.num_branches() && graph.branch_name(b) != nm) ++b;
                rec.charges.push_back(b < graph.num_branches() ? q_kcl[static_cast<Size>(b)]
                                                               : std::numeric_limits<Real>::quiet_NaN());
            }
        }
        if (n0 < result.reinit_records.size())
            pwl::list_source_charges(result.reinit_records.begin() + static_cast<std::ptrdiff_t>(n0),
                                     result.reinit_records.end(), graph, pool, q_kcl);
    };
    // An ideal diode (R_on = 0) whose threshold is above its ON drop (V_th >
    // V_f) closes a capacitor loop from a state V_th - V_f off the loop's
    // constraint: its turn-on is a charge transfer, as the exact engine
    // records it (capacitor_loop). Recorded here, at the landing, and the
    // charge-shared voltages (the event probe's) become the loop capacitors'
    // state, so the right limit and the next step start consistent. Before,
    // the restart's SDIRK step carried the jump: its row read -(2+2√2)·λ/h
    // (-1.2e4 A for 1e-11 C over 4e-15 s), the right limit +λ/h_probe.
    // V_th = V_f (V_th = 0 included): consistent by construction, untouched.
    auto project_diode_entry = [&](const SwitchStateMask& m) PULSIM_STEP_DRIVER {
        if (!structure.active()) return;
        // a gated bit changed too: every loop the mode enters, as at an edge
        if (reinit.gated_change(m)) {
            project_loop_entry(m, x_sig);
            return;
        }
        std::vector<Index> caps;
        for (const auto* d : reinit.entering(structure, m, false)) {
            if (d->kind != pwl::DependentStructure::Kind::Loop) continue;
            bool gap = false;
            for (const Index el : d->elements) {
                if (pool.kind_of(el) != pwl::DevicePool::StoredKind::Diode) continue;
                const auto& dp = pool.diode_params(el);
                gap = gap || models::SwitchedDiode::turn_on_voltage(dp) > dp.V_f;
            }
            // V_th = V_f but the pair turned on late (held OFF in the noise band while the
            // capacitor drooped 1.5e-5 V below a source): the event probe moves the loop
            // capacitors by more than a located landing's round-off, and the right limit
            // read that jump as λ/h_probe (-6.3e6 A, -1.58e-6 C booked on a 5e-13 s step)
            if (!gap) {
                Real r = 0, scale = 0;
                for (Size j = 0; j < d->states.size(); ++j) {
                    const auto& br = graph.branch(d->states[j]);
                    const Real a = stamping::read_node_voltage(x, br.from) -
                                   stamping::read_node_voltage(x, br.to);
                    const Real c = stamping::read_node_voltage(x_sig, br.from) -
                                   stamping::read_node_voltage(x_sig, br.to);
                    r += static_cast<Real>(d->signs[j]) * (a - c);
                    scale += std::abs(a) + std::abs(c);
                }
                // and less than the loop capacitors' voltages, before and after averaged (scale/2:
                // capacitors only, the loop's sources left out): a located V_th = V_f landing (the
                // clamp, a zero-threshold diode across C) leaves only its offset, 2.4e-10 / 1.1e-9
                // V, which the probe moves to 0 (scale = |r|: 41 records of 1e-17..1e-15 C); the
                // late re-entry moves 1.58e-5 V of a capacitor at 10 V
                gap = std::abs(r) > Real{1e-9} * scale && Real{2} * std::abs(r) < scale;
            }
            if (gap) caps.insert(caps.end(), d->states.begin(), d->states.end());
        }
        if (caps.empty()) return;
        const Size n0 = result.reinit_records.size();
        // sample: the next row, the end of the step that starts from the jump
        // (the readers' pulse-step convention, as a gated entry's record)
        reinit.record(structure, m, x, x_sig, t, static_cast<long>(result.times.size()),
                      opts.on_impulse_error, "trbdf2", result, false, false, last_probe_dt);
        if (result.reinit_records.size() == n0) return;
        record_charges(n0, m, x_sig, caps);
        std::vector<pwl::HistoryEntry> hv;
        history.snapshot_into(hv);
        for (auto& e : hv) {
            if (std::find(caps.begin(), caps.end(), e.branch_id) != caps.end()) {
                e.v_prev = entry_v(e, x_sig);
            }
        }
        history.restore(hv);
        if (lt) lt->impulses(result.reinit_records);
        // the right limit: a backward-Euler probe from the charge-shared state
        // (a trapezoidal one would read the pre-event current slot)
        Vector x_rl;
        if (be_solve(m, last_probe_dt, x_rl)) x_sig = x_rl;
    };
    // The same charge transfer entered by a gated switch, or by a diode a gate
    // edge forces ON (any gated bit changing at the instant took this path):
    // recorded at the edge from the edge probe `xp` (the loop's charge-shared
    // voltages), the loop capacitors' state set to it, and the right limit a
    // backward-Euler probe from there, as project_diode_entry does. Before,
    // the restart's SDIRK step from the pre-jump state carried the jump and
    // its row read the impulse (C1 = 1 uF at 10 V onto C2 = 3 uF at 2 V:
    // i(S) = -5.79e5 A at t = 0). A mode that also opens a cut-set keeps that restart
    // (no record here; the step's commit records the entry).
    project_loop_entry = [&](const SwitchStateMask& m, const Vector& xp) -> bool {
        // shortcut: a sensitivity run keeps the restart that integrates the jump (the
        // projection's parameter derivatives are not carried), until the tracker takes one
        loop_rl_ok = false;
        if (sens.on()) return false;
        // Recorded already at this instant under this mode: a diode landing just after an
        // unrelated gate edge takes this path, and the next step's edge probe re-reads the
        // jump from the committed (pre-jump) x and filed the same charge twice.
        if (loop_entry_t == t && loop_entry_m == m) return true;
        std::vector<Index> caps;
        for (const auto* d : reinit.entering(structure, m, false)) {
            if (d->kind != pwl::DependentStructure::Kind::Loop) return false;
            caps.insert(caps.end(), d->states.begin(), d->states.end());
        }
        if (caps.empty() || !xp.allFinite()) return false;
        const Size n0 = result.reinit_records.size();
        reinit.record(structure, m, x, xp, t, static_cast<long>(result.times.size()),
                      opts.on_impulse_error, "trbdf2", result, false, false, last_probe_dt);
        if (result.reinit_records.size() == n0) return false;   // consistent already
        // the record also projects loops already closed that share a state with these
        for (const auto& e : history.entries()) {
            for (Size r = n0; r < result.reinit_records.size(); ++r) {
                const auto& sts = result.reinit_records[r].states;
                if (std::find(sts.begin(), sts.end(), graph.branch_name(e.branch_id)) != sts.end()
                    && std::find(caps.begin(), caps.end(), e.branch_id) == caps.end()) {
                    caps.push_back(e.branch_id);
                }
            }
        }
        // a capacitor the mode's sources hold through the closing element is in no dependent
        // structure (100 V onto Cl through S beside a bare Cs across S): its jump to xp is the
        // sources' charge, booked with the loop's (none was: the restart's row read i(V)
        // +4.78e-4 C for -1.04e-4 C), its C·dv²/2 with the loop's energy
        for (const auto& e : history.entries()) {
            if (e.kind != pwl::DevicePool::StoredKind::Capacitor
                || std::find(caps.begin(), caps.end(), e.branch_id) != caps.end()) continue;
            const Real va = entry_v(e, x), vb = entry_v(e, xp);
            // round-off only (16 ulp, the loop record's own floor): under atol + rtol·|v| a
            // 1e-4 V jump kept its old slot and the next step's row read i(V) -5e-5 C for -1e-10
            if (std::abs(vb - va) <= Real{16} * std::numeric_limits<Real>::epsilon()
                                         * std::max(std::abs(va), std::abs(vb)))
                continue;
            caps.push_back(e.branch_id);
            auto& r0 = result.reinit_records[n0];
            r0.states.emplace_back(graph.branch_name(e.branch_id));
            r0.dW += Real{0.5} * e.C_or_L * (vb - va) * (vb - va);
        }
        record_charges(n0, m, xp, caps);
        std::vector<pwl::HistoryEntry> hv;
        history.snapshot_into(hv);
        for (auto& e : hv) {
            if (std::find(caps.begin(), caps.end(), e.branch_id) != caps.end()) {
                e.v_prev = entry_v(e, xp);
            }
        }
        history.restore(hv);
        if (lt) lt->impulses(result.reinit_records);
        loop_entry_t = t;
        loop_entry_m = m;
        Vector x_rl;
        if (be_solve(m, last_probe_dt, x_rl)) {
            x_sig = x_rl;
            record_right_limit(m, x_sig, true);
            loop_rl_ok = true;
        }
        return true;
    };
    sdirk_left = has_diodes ? opts.sdirk_after_settle : Size{0};
    // A run start with a stateful kind is an SDIRK restart step: the kinds'
    // derivative slots are init's zeros, not the current they carry (a
    // current-driven nonlinear capacitor: esdirk43's explicit first stage
    // read q' = 0, the q-row estimate was O(h) at any h and Newton stalled at
    // h_min, F-S-1). Its backward-Euler stages read no slot; the commit
    // stores the consistent one.
    // A CONSISTENT start needs no restart (a sine from zero into a saturable
    // L: v_L(0) = 0 is the slot; the first-order restart step cost it 5 % of
    // its error): a probe at t_start under the start mode gives each q row's
    // derivative there, and when no row's slot is off by more than its
    // tolerance over the first step, that step is the integrator's own.
    // Without a stateful kind (stateful = false) only the linear entries are
    // checked, and an inconsistent start takes the probe's slots, as a gate
    // edge does (below): ll13 from a zero start read v_L = 0 for the 48 V its
    // leakage inductor carries at t = 0+, the first step's estimate was
    // O(h) at every h (8e4 at 3e-14 s, 812 at 3e-16 s) and the step sat on
    // h_min = span * 1e-11. The floor then decided the run: forced-accepted
    // at 5e-16 s (50 us), Newton numerically singular at 3e-17 s (3 us).
    if (nomf) nomf->refresh(x, nullptr, t);   // the start state's magnitudes, for the cap
    bool start_probe_ok = false;
    std::optional<SwitchStateMask> start_probe_m;
    auto start_consistent = [&](bool stateful) {
        const Size nq = hs.stage_rows();
        if (stateful && nq == 0) return false;
        std::vector<Real> q0(nq), f0(nq), f1(nq), sc(nq);
        if (stateful) hs.stage_start(Real{1}, q0.data(), f0.data());
        x_trial = x;
        try {
            start_probe_m = mask_at(opts.t_start + Real{0.5} * h_min);
            if (!probe_solve(*start_probe_m, t, h_probe_floor, x_trial)
                || !x_trial.allFinite()) {
                return false;
            }
        } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
            throw;
        } catch (const std::runtime_error&) {
            return false;
        }
        start_probe_ok = true;
        // The linear entries too: a source switched onto a zero start (24 V
        // into a gated buck) leaves their slots inconsistent, and a TR-BDF2
        // first step was rejected down to 4e-13 s.
        history.snapshot_into(hist_rec0);
        history.refresh_derivatives(x_trial, last_probe_dt);
        history.snapshot_into(hist_rec);
        history.restore(hist_rec0);
        // the slot jump d_i(dtp) of entry i, or 0 (consistent by round-off)
        auto slot_jumps = [&](const std::vector<pwl::HistoryEntry>& rec, const Vector& xt) {
            std::vector<Real> d(rec.size(), Real{0});
            for (Size i = 0; i < rec.size(); ++i) {
                const auto& a = hist_rec0[i];
                const bool cap = a.kind == pwl::DevicePool::StoredKind::Capacitor;
                if (!stateful) {
                    // a probe that moved y by a few ulps (a DC start) rebuilds the
                    // slot from round-off amplified by 2h/dt ~ 2e7: consistent
                    const Real ya = cap ? entry_v(entries[i], x) : x[entries[i].inductor_branch_var_id];
                    const Real yb = cap ? entry_v(entries[i], xt)
                                        : xt[entries[i].inductor_branch_var_id];
                    if (std::abs(yb - ya) <= Real{8} * std::numeric_limits<Real>::epsilon()
                                                 * std::max(std::abs(ya), std::abs(yb))) {
                        continue;
                    }
                }
                d[i] = cap ? (rec[i].i_prev - a.i_prev) : (rec[i].v_prev - a.v_prev);
            }
            return d;
        };
        auto jumps_ok = [&](const std::vector<Real>& d) {
            for (Size i = 0; i < d.size(); ++i) {
                const auto& a = hist_rec0[i];
                const bool cap = a.kind == pwl::DevicePool::StoredKind::Capacitor;
                const Real y = cap ? a.v_prev : a.i_prev;
                if (!(std::abs(d[i]) * h / a.C_or_L <= atol_of(a) + opts.rtol * std::abs(y))) {
                    return false;
                }
            }
            return true;
        };
        const std::vector<Real> d1 = slot_jumps(hist_rec, x_trial);
        if (!jumps_ok(d1)) {
            if (stateful) return false;
            // A consistent start whose sources move (a ramp from 0) still sees the
            // slot change over the probe, d(dtp) = slot' * dtp + O(dtp^2) (rc_step at
            // rtol 1e-8: 5e9 V/s ramp). A second probe at 2 dtp extrapolates the
            // jump to dtp -> 0; an inconsistent slot (v_L = 0 for 48 V) keeps it.
            const Real dt1 = last_probe_dt;
            const Vector x1 = x_trial;
            const std::vector<pwl::HistoryEntry> rec1 = hist_rec;
            x_trial = x;
            bool ok2 = false;
            try {
                ok2 = probe_solve(*start_probe_m, t, Real{2} * dt1, x_trial) && x_trial.allFinite();
            } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                throw;
            } catch (const std::runtime_error&) {
                ok2 = false;
            }
            const Real dt2 = last_probe_dt;
            bool consistent = false;
            if (ok2 && dt2 > dt1 * Real{1.5}) {
                history.refresh_derivatives(x_trial, dt2);
                history.snapshot_into(hist_rec);
                history.restore(hist_rec0);
                const std::vector<Real> d2 = slot_jumps(hist_rec, x_trial);
                std::vector<Real> d0(d1.size());
                for (Size i = 0; i < d1.size(); ++i) {
                    d0[i] = (dt2 * d1[i] - dt1 * d2[i]) / (dt2 - dt1);
                }
                consistent = jumps_ok(d0);
            }
            if (!consistent) {
                // the adopt/commit paths (and the sensitivity stage) read the
                // first probe's factor, which the second solve evicted: re-solve.
                // A re-solve that fails or lands at another length (the 2 dtp
                // probe may have raised the learned floor) leaves a factor that
                // is not x1's: no probe to take, the init slots stay.
                x_trial = x;
                bool ok_re = false;
                try {
                    ok_re = probe_solve(*start_probe_m, t, dt1, x_trial)
                            && last_probe_dt == dt1;
                } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                    throw;
                } catch (const std::runtime_error&) {
                    ok_re = false;
                }
                if (!ok_re) {
                    start_probe_ok = false;
                    return false;
                }
            }
            x_trial = x1;   // the adopt/commit paths take the first probe
            last_probe_dt = dt1;
            hist_rec = rec1;
            if (!consistent) return false;
        }
        if (!stateful) return true;
        pwl::StatefulHistories::Snapshot snap;
        hs.snapshot_into(snap);
        hs.refresh_derivatives(x_trial, last_probe_dt);
        hs.stage_start(Real{1}, q0.data(), f1.data());
        hs.restore(snap);
        hs.q_scales(sc.data());
        for (Size r = 0; r < nq; ++r) {
            if (sc[r] < Real{0}) continue;   // no q entry
            if (!(std::abs(f1[r] - f0[r]) * h
                  <= opts.atol * sc[r] + opts.rtol * std::abs(q0[r]))) {
                return false;
            }
        }
        return true;
    };
    if (hs.any() && resume_from == nullptr && !start_consistent(true)) {
        sdirk_left = std::max(sdirk_left, Size{1});
    } else if (!hs.any() && resume_from == nullptr
               // Only the zero start: a given initial_state is seeded as a DC
               // operating point (zero slots by that contract), and a PSS
               // period run starts from one: the probe's capacitor slot
               // carries 2C ulp(v) / h_probe of round-off (mA on a 12 V,
               // 47 uF buck orbit), the period map's noise grew 2.6x (v_C)
               // to 6x (i_L) and the shooting stalled at 3.6e-8 above rtol.
               && !initial_state.has_value()
               // nor the start projected onto row 0 (above), which is that seeded state:
               // probed at the floor, a split DC link's 1 MOhm midpoint (2C/h ~ 2e10 S at 1e-14 s
               // against 1e-6 S) moved 208 V by round-off and was committed as a row
               && !start_projected
               && opts.refresh_after_event   // as at a gate edge
               && !opts.sdirk_on_linear_circuits   // the edge then restarts by SDIRK, no probe
               // a tick at t_start may change the gates the probe was solved under
               && queue.next_of(events::Kind::ControlTick) > t + h_min) {
        // The probe is optional here: it leaves no probe state behind (a
        // learned floor would lengthen every later probe of the run) and a
        // probe that fails, round-off budget included, keeps the init slots.
        const Real dtp_keep = last_probe_dt, learned_keep = h_probe_learned;
        const bool ok_keep = last_probe_ok;
        const pwl::NewtonRoundoffAcceptance ro_keep = newton_roundoff;
        const Size ro_n = ro_accepts, retries = n_probe_newton_retries;
        const Real ro_w = ro_omega_max;
        const Index ro_r = ro_row;
        const bool err_keep = !newton_last_error.empty();   // copied only when set
        if (err_keep) newton_last_error_box[2] = newton_last_error;
        const pwl::StepCtx ctx_keep = step_ctx;
        const Size start_retries_keep = n_newton_start_retries;
        const Vector x_trial_keep = x_trial;   // the next probe's warm start
        bool refresh = false;
        try {
            refresh = !start_consistent(false) && start_probe_ok;
        } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
            refresh = false;
        }
        // As at a gate edge: a start mode with dependent states is the SDIRK
        // re-initialisation's (its probe crosses an impulse), no probe's.
        if (refresh && structure.active()
            && !reinit.entering(structure, *start_probe_m, false).empty()) {
            refresh = false;
        }
        const Real dtp = last_probe_dt;
        // As at a gate edge: a probe retaken longer than the floor (its
        // slots are those of many fast time constants past t_start) or one
        // whose states moved over it is no right limit: it is committed as
        // a trapezoidal step of its own (ll13: Newton stalls at the floor
        // span * 1e-12, the probe is retaken 100x). Otherwise only the slots.
        bool moved = false;
        for (Size i = 0; refresh && !moved && i < entries.size(); ++i) {
            const auto& e = entries[i];
            const bool cap = e.kind == pwl::DevicePool::StoredKind::Capacitor;
            const Real ya = cap ? entry_v(e, x) : x[e.inductor_branch_var_id];
            const Real yb = cap ? entry_v(e, x_trial) : x_trial[e.inductor_branch_var_id];
            moved = !(std::abs(yb - ya)
                      <= atol_of(e) + opts.rtol * std::max(std::abs(ya), std::abs(yb)));
        }
        const bool commit = refresh && (moved || dtp > h_probe_floor * Real{1.0001});
        const Real t_plus = t + dtp;
        if (commit && !(t_plus < opts.t_end - h_min
                        && t_plus < queue.next_of(events::Kind::ControlTick) - h_min)) {
            refresh = false;   // no room for the probe's step: the init slots
        }
        last_probe_dt = dtp_keep;
        h_probe_learned = learned_keep;
        last_probe_ok = ok_keep;
        newton_roundoff = ro_keep;
        ro_accepts = ro_n;
        n_probe_newton_retries = retries;
        ro_omega_max = ro_w;
        ro_row = ro_r;
        if (err_keep) newton_last_error = newton_last_error_box[2]; else newton_last_error.clear();
        step_ctx = ctx_keep;
        n_newton_start_retries = start_retries_keep;
        // A capacitor the zero-start probe moved by round-off only (|dv| within 4 ulp of its
        // nodes: Cth -3.55e-15 V on a 25 V node) keeps its init slot (hist_ds, taken before
        // the probe's slots): the probe wrote 2C·dv/h = -0.70 mA, the first step's estimate
        // read it as 7 V/s and was retaken 8 times (13.31, decided by Cth's last bit).
        // shortcut: a sensitivity run keeps the probe's slot (its mirrored stage is not
        // reset), until sens can drop one entry's slot
        auto quiet_noise_slots = [&](const Vector& xa, const Vector& xb) {
            if (sens.on()) return;
            std::vector<pwl::HistoryEntry> hv;
            history.snapshot_into(hv);
            bool any = false;
            for (Size i = 0; i < hv.size() && i < hist_ds.size(); ++i) {
                auto& e = hv[i];
                if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                const Real band = Real{4} * std::numeric_limits<Real>::epsilon()
                    * std::max(std::abs(stamping::read_node_voltage(xa, e.from))
                                   + std::abs(stamping::read_node_voltage(xa, e.to)),
                               std::abs(stamping::read_node_voltage(xb, e.from))
                                   + std::abs(stamping::read_node_voltage(xb, e.to)));
                if (std::abs(entry_v(e, xb) - entry_v(e, xa)) > band) continue;
                any = any || e.i_prev != hist_ds[i].i_prev;
                e.i_prev = hist_ds[i].i_prev;
            }
            if (any) history.restore(hv);
        };
        if (refresh && commit) {
            const SwitchStateMask& m = *start_probe_m;
            const Vector x0 = x;
            const SwitchStateMask m0 = x_mask;
            history.snapshot_into(hist_ds);
            step::commit(history, hs, x_trial, dtp, pwl::TrBdf2Stage::Trapezoidal);
            quiet_noise_slots(x0, x_trial);
            if (sens.on()) [[unlikely]] {   // the probe is a trapezoidal step
                sens.begin_step(t, x);
                sens_stage(0, step::psi_trapezoidal(dtp), m, dtp, x_trial, t_plus);
                sens.commit(t_plus);
            }
            x = x_trial;
            if (cm_on) [[unlikely]] island_cm(x, m, dtp);
            x_sig = x;
            const Real t_hook0 = t;
            t = t_plus;
            push_time(t, "start-probe");
            result.states.push_back(x);
            result.event_iteration_count.push_back(0);
            result.record_switch_state(m);
            device_state_once(t, x);
            if (hooks) hooks->accepted(t_hook0, t, x, m);
            // the main loop's step sink (in-loop recorders) sees no step before it
            if (hooks && hooks->has_step()) hooks->step(t_hook0, x0, m0, t, x, m, false);
            if (lt) lt->accept_step(t_hook0, t, x, m, nullptr, 0.5, 0, 0.5);
            if (structure.active()) reinit.note(m);
            x_mask = m;
            x_mask_known = true;
            gates_decided = m;
            newton_at_start = false;   // x is no longer the start state
            ++st.n_derivative_refreshes;
        } else if (refresh) {
            if (sens.on()) [[unlikely]] {   // the slots move, x and t do not: mirrored
                sens.begin_step(t, x);
                sens_stage(0, step::psi_trapezoidal(dtp), *start_probe_m, dtp,
                           x_trial, t_plus);
                sens.adopt_stage_slots();
            }
            history.snapshot_into(hist_ds);
            history.restore(hist_rec);   // the probe's slots, the states are x's
            quiet_noise_slots(x, x_trial);
            if (lt) lt->slots_rewritten();
            // as the gate edge's slots-only path: the first step under this
            // mode takes them, and a snapshot before the first commit says
            // post_edge_derivatives (a resume must not land an edge again)
            edge_slots_t = t;
            edge_slots_m = *start_probe_m;
            slots_only_t = t + dtp;
            x_edge = x_trial;   // the first step's Newton warm start, as after an edge
            x_edge_t = t;
            ++st.n_derivative_refreshes;
        } else {
            x_trial = x_trial_keep;
        }
    }
    // A start mode that closes a capacitor loop on unequal voltages: recorded at t_start, as at
    // a gate edge (project_loop_entry), from a probe under that mode. Only when the start state
    // is off some loop's constraint (a consistent start, the common case, takes no probe here;
    // a loop with a source is probed, the record decides), under the mode the diode settle
    // decided. A diode's loop too: left to the first step, its SDIRK restart carried the jump
    // (10 V onto an equal capacitor through an ideal diode: a 5e-17 s row at -4.83e11 A, the
    // record without its charge, res.integral('i(D1)') -2.0455e-5 C for +5.0125e-6). Optional, as the start probe above: it leaves no learned floor or round-off
    // run behind, and a probe that fails, round-off budget included, keeps the old start. (The
    // probe's dt, its ok and x_trial stay: the recorded entry's right limit and the first
    // step's warm start are that probe's, as after a gate edge.)
    if (resume_from == nullptr && structure.active()) {
        bool off = false;
        // the start's mode with its diodes decided (the settle above), as the first step takes it
        const SwitchStateMask m0 = mask_at(opts.t_start + Real{0.5} * h_min);
        for (const auto* d : reinit.entering(structure, m0, false)) {
            if (d->kind != pwl::DependentStructure::Kind::Loop) continue;
            Real k = 0, sc = 0;
            for (Size j = 0; j < d->states.size(); ++j) {
                const auto& br = graph.branch(d->states[j]);
                const Real v = stamping::read_node_voltage(x, br.from)
                    - stamping::read_node_voltage(x, br.to);
                k += static_cast<Real>(d->signs[j]) * v;
                sc += std::abs(v);
            }
            off = off || !d->sources.empty() || std::abs(k) > Real{1e-12} * sc;
        }
        if (off) {
            const Real learned_keep = h_probe_learned;
            const pwl::NewtonRoundoffAcceptance ro_keep = newton_roundoff;
            const Size ro_n = ro_accepts, retries = n_probe_newton_retries;
            const Real ro_w = ro_omega_max;
            const Index ro_r = ro_row;
            const bool err_keep = !newton_last_error.empty();
            if (err_keep) newton_last_error_box[2] = newton_last_error;
            const Size start_retries_keep = n_newton_start_retries;
            Vector xp = x;
            try {
                if (probe_solve(m0, t, h_probe_floor, xp) && xp.allFinite()) {
                    project_loop_entry(m0, xp);
                }
            } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
            } catch (const std::runtime_error&) {
            }
            h_probe_learned = learned_keep;
            newton_roundoff = ro_keep;
            ro_accepts = ro_n;
            n_probe_newton_retries = retries;
            ro_omega_max = ro_w;
            ro_row = ro_r;
            if (err_keep) newton_last_error = newton_last_error_box[2]; else newton_last_error.clear();
            n_newton_start_retries = start_retries_keep;
        }
    }
    std::vector<pwl::HistoryEntry> hist_snap, hist_s1, hist_s2, hist_f;
    std::vector<Real> est_v, est_sc;
    // add-variable-nominal-and-units 3.1 (T1): the absolute floor of each differential state's
    // LTE scale, atol x its effective nominal (NominalFloors::of). Nothing declared: atol
    // itself, bit for bit. Out of line: it runs once (and per step while a cap binds).
    std::vector<Real> est_at;
    [&]() PULSIM_STEP_DRIVER {
        est_at.assign(entries.size(), opts.atol);
        if (nomf) nomf->fill(est_at, entries);
    }();
    sparse::Matrix noise_J;
    Vector noise_bc, noise_r, noise_rhs, noise_y, noise_y0;
    Vector b_filt, x_filt, x_filt0, b_zero;
    // est (state units: capacitor V, inductor A) -> W^-1 est: the
    // estimate as a state increment of a source-free BE step over
    // gamma_s*h = gamma*h/2, i.e. the companion at gamma*h with the state
    // slots = est and the derivative slots 0; solved on the step's
    // factor. solve_at adds b_constant, so the source-free part is
    // removed by linearity (one more solve on the same factor).
    auto filter_estimate = [&](const SwitchStateMask& m, Real dt,
                               std::vector<Real>& est) {
        history.snapshot_into(hist_snap);
        hist_f = hist_snap;
        for (Size i = 0; i < hist_f.size(); ++i) {
            auto& e = hist_f[i];
            if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                e.v_prev = est[i];
                e.i_prev = Real{0};
            } else {
                e.i_prev = est[i];
                e.v_prev = Real{0};
            }
        }
        history.restore(hist_f);
        history.compute_b_extra(dt, b_filt);
        history.restore(hist_snap);
        b_zero.setZero(static_cast<Index>(state_size));
        cache.solve_at(m, dt, b_filt, x_filt);   // factor-reuse
        cache.solve_at(m, dt, b_zero, x_filt0);   // factor-reuse
        x_filt -= x_filt0;
        for (Size i = 0; i < hist_f.size(); ++i) {
            const auto& e = hist_f[i];
            est[i] = e.kind == pwl::DevicePool::StoredKind::Capacitor
                ? entry_v(e, x_filt) : x_filt[e.inductor_branch_var_id];
        }
    };
    auto zero_derivatives = [](std::vector<pwl::HistoryEntry>& es) {
        for (auto& e : es) {
            if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                e.i_prev = Real{0};
            } else {
                e.v_prev = Real{0};
            }
        }
    };

    // ---- controller tick: every due source, in source order ----
    auto fire_due_ticks = [&]() {
        // None at t_end: no step follows (the run's tick count is ceil).
        if (t < queue.next_of(events::Kind::ControlTick) - h_min
            || t >= opts.t_end - h_min) {
            return;
        }
        // Every due source, in source order (the queue's order for
        // events of one kind).
        for (const auto& ev : queue.take_due(
                 t, h_min, events::kind_bit(events::Kind::ControlTick))) {
            const Size j = ev.source;
            if (multi_rate) {
                tick_fn(j, t, x);
            } else {
                observer_fn(t, x);
            }
            gate.note_tick(t);
            ++st.n_ctrl_ticks;
            ++st.ctrl_tick_counts[j];
        }
        // A controller just moved its duty, so switch_fn has a DIFFERENT
        // shape from here on and any bisected edge time is stale.
        // Closed-loop runs missed a quarter of their PWM edges (307 of 400
        // over 200 periods) before this.
        queue.invalidate(edge_src);
    };

    // ---- monitors: read only (Kind::Monitor) ----
    auto fire_due_monitors = [&]() {
        // a step may span several instants: take them all (one per
        // source per take_due call)
        // Not at t_end (as fire_due_ticks): an instant within h_min of
        // the end belongs to a resumed run, which takes it back from its
        // start tolerance; firing it here too called the monitor twice.
        const Real t_take = std::min(t, opts.t_end - Real{2} * h_min);
        while (t_take >= queue.next_of(events::Kind::Monitor) - h_min) {
            for (const auto& ev : queue.take_due(
                     t_take, h_min, events::kind_bit(events::Kind::Monitor))) {
                tick_fn(ev.source, t, x);
                ++st.ctrl_tick_counts[ev.source];
            }
        }
    };

    try {
        // The skeleton driver is the only driver (DECISIONS 19).
        // The attempt's locals that cross phases, (re)set where the loop body
        // declared them (class types by an in-place reset or a move: DECISIONS
        // 14 (1)).
        SwitchStateMask sw_now;
        SwitchStateMask mode_start;
        SwitchStateMask mask_step;
        // Per mode: cl_on[d] = ON diode d closes a loop of capacitors, voltage sources and the
        // mode's other ON switches (a dump: dump_holds). Recomputed only when the mode changes.
        SwitchStateMask cl_mask;
        bool cl_valid = false;
        std::vector<char> cl_on;
        auto cap_loop = [&](const SwitchStateMask& m) PULSIM_STEP_DRIVER {
            if (cl_valid && cl_mask == m) return;
            using SK = pwl::DevicePool::StoredKind;
            const Index gnd = graph.num_nodes();
            const auto& ents = diodes.entries();
            cl_on.assign(ents.size(), 0);
            std::vector<Index> uf(static_cast<Size>(gnd) + 1);
            auto root = [&](Index a) {
                a = a < 0 ? gnd : a;
                while (uf[static_cast<Size>(a)] != a) a = uf[static_cast<Size>(a)];
                return a;
            };
            for (Size d = 0; d < ents.size(); ++d) {
                if (!m.get(ents[d].switch_idx)) continue;
                std::iota(uf.begin(), uf.end(), Index{0});
                Size si = 0;
                for (Index b = 0; b < graph.num_branches(); ++b) {
                    const auto& br = graph.branch(b);
                    bool join = false;
                    if (br.kind == topology::BranchKind::Switch) {
                        join = m.get(si++) && b != ents[d].branch_id;
                    } else if (pool.is_registered(b)) {
                        const SK k = pool.kind_of(b);
                        join = k == SK::Capacitor || k == SK::VoltageSource
                            || k == SK::PWMVoltageSource || k == SK::SineVoltageSource
                            || k == SK::PulseVoltageSource;
                    }
                    if (join) uf[static_cast<Size>(root(br.from))] = root(br.to);
                }
                cl_on[d] = root(ents[d].from) == root(ents[d].to);
            }
            cl_mask = m;
            cl_valid = true;
        };
        std::vector<const pwl::DependentStructure*> reinit_new;
        Real h_lo = Real{0};
        // A Newton failure at h_lo retakes the step shorter: the floor holds
        // the LTE only (see tb_begin), and a retry clamped back to it is the
        // same failed solve until max_steps.
        bool newton_below_floor = false;
        // ESDIRK43: the step (t, h) and the diodes whose stage-only crossings a re-step to the
        // stage's instant ruled out; its retake does not count those crossings (tb_after)
        Real ed_nox_t = std::numeric_limits<Real>::quiet_NaN(), ed_nox_h = Real{0};
        std::vector<char> ed_nox;
        // the interpolation test's first reject in a chain: its step's start,
        // size and ratio; and the time it stands down until (tb_error)
        Real ip_rej_t = -std::numeric_limits<Real>::infinity(), ip_rej_h = Real{0};
        Real ip_rej_r = Real{0};
        Real ip_off_end = -std::numeric_limits<Real>::infinity();   // stood down until
        Real ip_acc_r = Real{0};   // the accepted step's ratio (bounds the next h)
        // ESDIRK43 tests only from a gate edge's fast mode (ip_e_gate) until a step longer
        // than ip_h_floor is accepted: the commutation's own transient (everywhere, it cut
        // smooth references' fourth-order steps to the chord's size: +40..270 % steps).
        bool ip_e_live = false;
        // a run of interpolation rejects (tb_error): the latest one's start
        // and size, and the run's first size
        Real ip_seq_t = -std::numeric_limits<Real>::infinity(), ip_seq_hp = Real{0};
        Real ip_seq_h0 = Real{0};
        // Its per-kind scales: the largest |node voltage| / |branch current|
        // the run has accepted. The step's own ends alone shrink with a
        // current rising from zero (a diode bridge's source current after
        // turn-on read the same ratio at every h: 1.29x the steps); a window
        // of the last 256-512 steps measured no better anywhere and cost 4 %
        // more steps on that bridge. A spike does blunt the test for the
        // rest of the run (an unsnubbed forward converter reaches 3.4e8 V at
        // every turn-off); measured there, the step ends' scale cost 70
        // steps and read 10 % worse at the smooth instants, so the run lost
        // nothing the test would have resolved.
        Real ip_sv = Real{0}, ip_si = Real{0};
        // The interpolation test's scale group of each unknown: the node
        // voltages, and apart the branch currents, of one connected part of
        // the circuit without ground (-1: its kind's scale); ip_sx is the
        // largest |x_j| accepted, ip_gs the scratch per-group maximum.
        Vector ip_sx, ip_gs, ip_sr;
        std::vector<Index> ip_grp;
        std::vector<char> ip_pin;   // node set by independent voltage sources
        std::vector<char> ip_heat;  // per part root: a thermal RC network (left out)
        if (opts.interp_tol > Real{0}) {
            const Index nn0 = static_cast<Index>(graph.num_nodes());
            std::vector<Index> up(static_cast<std::size_t>(nn0));
            for (Index k = 0; k < nn0; ++k) up[static_cast<std::size_t>(k)] = k;
            auto root = [&](Index k) {
                while (up[static_cast<std::size_t>(k)] != k) {
                    k = up[static_cast<std::size_t>(k)]
                      = up[static_cast<std::size_t>(up[static_cast<std::size_t>(k)])];
                }
                return k;
            };
            for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
                const auto& br = graph.branch(b_id);
                if (br.from >= 0 && br.from < nn0 && br.to >= 0 && br.to < nn0) {
                    up[static_cast<std::size_t>(root(br.from))] = root(br.to);
                }
            }
            // a line's two ports and a transformer's two windings are one part
            const auto join = [&](Index ba, Index bb) {
                const auto end = [&](Index b_id) {
                    const auto& br = graph.branch(b_id);
                    return br.from >= 0 && br.from < nn0 ? br.from
                         : br.to >= 0 && br.to < nn0 ? br.to : Index{-1};
                };
                const Index ea = end(ba), eb = end(bb);
                if (ea >= 0 && eb >= 0) up[static_cast<std::size_t>(root(ea))] = root(eb);
            };
            for (const auto& lp : pool.line_pairs()) join(lp.a, lp.b);
            for (const auto& tc : pool.transformer_couplings()) {
                join(tc.primary_branch_id, tc.secondary_branch_id);
            }
            ip_grp.assign(state_size, Index{-1});
            for (Index k = 0; k < nn0; ++k) ip_grp[static_cast<std::size_t>(k)] = root(k);
            for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
                const auto& br = graph.branch(b_id);
                const Index v = pool.is_voltage_source(b_id) ? pool.branch_var_id_for_source(b_id, graph)
                              : pool.is_inductor(b_id) ? pool.branch_var_id_for_inductor(b_id, graph)
                              : pool.branch_var_id_for_switch(b_id, graph);
                const Index e = br.from >= 0 && br.from < nn0 ? br.from : br.to;
                if (v >= nn0 && v < static_cast<Index>(state_size) && e >= 0 && e < nn0) {
                    ip_grp[static_cast<std::size_t>(v)] = nn0 + root(e);
                }
            }
            ip_gs = Vector::Zero(2 * nn0);
            ip_sr = Vector::Zero(nn0);
            // A node an independent voltage source ties to ground (directly or
            // through other such sources) follows its waveform: the source's
            // curvature is no commutation, and the LTE already sizes the step
            // for what it drives (a 50 kHz sine behind 1 MOhm took 2.2x the rows).
            using SK = pwl::DevicePool::StoredKind;
            ip_pin.assign(static_cast<std::size_t>(nn0), char{0});
            for (bool grew = true; grew;) {
                grew = false;
                for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
                    if (!pool.is_registered(b_id)) continue;
                    const SK k = pool.kind_of(b_id);
                    if (k != SK::VoltageSource && k != SK::PWMVoltageSource
                        && k != SK::SineVoltageSource && k != SK::PulseVoltageSource) continue;
                    const auto& br = graph.branch(b_id);
                    const auto pinned = [&](Index n) {
                        return n < 0 || (n < nn0 && ip_pin[static_cast<std::size_t>(n)] != 0);
                    };
                    for (const auto [a, c] : {std::pair{br.from, br.to}, std::pair{br.to, br.from}}) {
                        if (pinned(a) && c < nn0 && !pinned(c)) {
                            ip_pin[static_cast<std::size_t>(c)] = 1;
                            grew = true;
                        }
                    }
                }
            }
            // A part that holds a loss deposit node kick() serves and only resistors,
            // capacitors and DC sources is a thermal network: its source current carries the heat booked over
            // the step before as a power over this one (E/h, no step resolves it) and each
            // edge's impulse jumps its nodes, so the test read every edge as a jump (RL
            // chopper: 192 -> 320 rejects, one jump stand-down per edge). The LTE sizes its
            // steps, as for any RC network.
            ip_heat.assign(static_cast<std::size_t>(nn0), char{0});
            if (lt) {
                for (const Index n : lt->kicked_nodes(history)) {
                    if (n >= 0 && n < nn0) ip_heat[static_cast<std::size_t>(root(n))] = 1;
                }
                // a part with a node that still takes the old power delivery keeps the test
                // (its step after an edge is how long that power lasts: a Cauer ladder's T_j
                // 0.0147 -> 0.034 K off dsed at the defaults with the test off)
                const auto kicked = lt->kicked_nodes(history);
                for (const Index n : lt->deposit_nodes()) {
                    if (n >= 0 && n < nn0
                        && std::find(kicked.begin(), kicked.end(), n) == kicked.end()) {
                        ip_heat[static_cast<std::size_t>(root(n))] = 0;
                    }
                }
                for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
                    const auto& br = graph.branch(b_id);
                    const Index e = br.from >= 0 && br.from < nn0 ? br.from
                                  : br.to >= 0 && br.to < nn0 ? br.to : Index{-1};
                    if (e < 0) continue;
                    const bool passive = pool.is_registered(b_id)
                        && (pool.kind_of(b_id) == SK::Resistor || pool.kind_of(b_id) == SK::Capacitor
                            || pool.kind_of(b_id) == SK::VoltageSource
                            || pool.kind_of(b_id) == SK::CurrentSource);
                    if (!passive) ip_heat[static_cast<std::size_t>(root(e))] = 0;
                }
            }
        }
        bool step_forced_accept = false;   // counted when the step commits
        bool has_forced_trace_row = false;
        std::array<Real, 5> forced_trace_row{};
        Real t_stop = Real{0};
        Real h_ctrl = Real{0};
        Real bp_t = Real{0};
        Real h_pre_bp = Real{0};
        // The instant the clamp landed the step on (a tick, a source corner,
        // a gate edge: the number the queue or the locator returned), NaN
        // when none: the commit sets t TO it, not to t + h, which can miss
        // it by an ulp (release D3: an edge at t_end missed by 1.8e-18 s on
        // esdirk43 was never landed; one an ulp short is landed twice).
        Real t_land = std::numeric_limits<Real>::quiet_NaN();
        Real hg = Real{0};
        Real h_pt = Real{0};
        Real err = Real{0};
        bool landed_on_bp = false;
        bool landed_on_edge = false;
        bool gates_flat = false;
        bool reinit_step = false;
        bool sdirk = false;
        bool commutated = false;
        // ---- integrator='esdirk43' (add-high-order-stiff-integrator) ----
        // Runs on the skeleton only. The linear companions (C, L, coupled
        // windings) and every stateful kind take the five stages through
        // the stage form (βh, ψ) of StatefulHistories (DECISIONS 16, 17)
        // but the hysteretic core, refused by name.
        const bool esdirk = opts.integrator == 1;
        if (opts.integrator != 0 && !esdirk) {
            throw std::invalid_argument(
                "run_transient_trbdf2: integrator must be 0 (TR-BDF2) or 1 (ESDIRK4(3))");
        }
        if (esdirk) {
            for (const auto& e : hs.get<pwl::SaturableInductorHistory>().entries()) {
                if (!e.params.ja) continue;
                const std::string name(graph.branch_name(e.branch_id));
                throw UnsupportedError(
                    "trbdf2", "integrator=esdirk43", name, "SaturableInductor",
                    std::format("engine 'trbdf2': integrator='esdirk43' does not run the "
                                "Jiles-Atherton core '{}': its in-loop law is first order "
                                "in the step on both integrators (measured; a fourth-order "
                                "integrator buys nothing there). Drop integrator='esdirk43'.",
                                name));
            }
        }
        // the stateful kinds take the stages (their q rows below): every
        // ESDIRK stage, and an SDIRK(2,2) restart step on both integrators
        const bool ed_sf = hs.any();
        // The stages in entry space (capacitor v, inductor i): with a linear
        // q the stage combinations in x are those in q (design D2).
        std::vector<Real> ed_y0, ed_hd0, ed_psi;
        std::array<std::vector<Real>, step::Esdirk43::n_stages> ed_d;
        std::array<Vector, 4> ed_y;   // stages 1–4 (stage 5 is the output)
        // which step ed_y holds (start, length, output): the commit's interval
        // mean (result.interval_mean_*) is taken only from the step it commits
        Real ed_tag_t = std::numeric_limits<Real>::quiet_NaN(), ed_tag_h = ed_tag_t;
        const Vector* ed_tag_out = nullptr;
        Vector ed_mean;
        // ed_mean = the ESDIRK step's b-weight mean from the last stored row
        // (its right limit where one is stored) over Y1..Y4 to x_end; the
        // caller checked that the row starts the step ed_y holds
        auto ed_mean_of = [&](const Vector& x_end) {
            using E = step::Esdirk43;
            const Size nr = result.times.size();
            const Size w = static_cast<Size>(x_end.size());
            const bool rl = !result.right_limit_index.empty()
                && result.right_limit_index.back() == nr - 1
                && result.right_limit_states.size() >= w;
            const Real* x0 = rl ? result.right_limit_states.data()
                                      + result.right_limit_states.size() - w
                                : result.states.data() + (nr - 1) * w;
            ed_mean = E::b(0) * Eigen::Map<const Vector>(x0, static_cast<Index>(w))
                      + E::b(5) * x_end;
            for (int s = 0; s < 4; ++s)
                ed_mean += E::b(s + 1) * ed_y[static_cast<std::size_t>(s)];
            return true;
        };
        // The last stored row starts the step [t0, t0 + h]: at t0 or a sliver after it
        // (<= 1e-6 h: 0, its share of the mean is below 1e-6), or a gate edge's post-edge
        // probe row up to 1e-3 h after it (returns that sliver s; ed_mean_cut takes it out).
        // -1 otherwise. Wave 29: the step after each turn-on edge starts at the edge but its
        // row interval at the probe row ~1 ps later, so it stored no mean (chopper snubber
        // avg i(Rsn) 7.8e-5 A for -4.9e-7).
        auto ed_row_sliver = [&](Real t0, Real h, Size w) -> Real {
            const Size nr = result.times.size();
            if (nr == 0 || result.times[nr - 1] < t0
                || static_cast<Size>(result.states.cols()) != w) return Real{-1};
            const Real s = result.times[nr - 1] - t0;
            if (s <= Real{1e-6} * h) return Real{0};
            const bool probe = !result.probe_rows.empty() && result.probe_rows.back() == nr - 1;
            return probe && s <= Real{1e-3} * h ? s : Real{-1};
        };
        // ed_mean over [t0, t0 + h] -> over [t0 + s, t0 + h]: the sliver held at the probe
        // row (consistent in the step's mode), an O(s^2) error
        auto ed_mean_cut = [&](Real s, Real h) {
            if (s <= Real{0}) return;
            const Size nr = result.times.size();
            const Index w = ed_mean.size();
            ed_mean = (h * ed_mean - s * Eigen::Map<const Vector>(
                result.states.data() + (nr - 1) * static_cast<Size>(w), w)) / (h - s);
        };
        std::vector<pwl::HistoryEntry> ed_hist;
        bool ed_land = false;   // the pending landing was an ESDIRK step
        bool ed_forced = false;  // this SDIRK step was forced by kE (slots of another mode)
        // The capacitor slots of a localisation bracket's two ends and of the
        // last trial (ed_slots), for a landing interpolated between them.
        std::vector<Real> ed_ia, ed_ib, ed_it;
        Real ed_thp = Real{0};
        // The stateful kinds' q rows (StatefulHistories' stage form): step
        // start q0 and h·q̇0, the stage's base ψ and ψ − q0, the increments
        // q(Y_s) − ψ_s; the last stage's base (the commit's). (No bracket
        // slots: a stateful kind makes the run nonlinear, so no interpolated
        // landing.)
        std::vector<Real> ed_sq0, ed_shd0, ed_spsi, ed_sdpsi, ed_spsi5, ed_sdpsi5;
        std::array<std::vector<Real>, step::Esdirk43::n_stages> ed_sd;
        pwl::StatefulHistories::Snapshot ed_hs_snap;
        // The q rows in the error norm, both integrators (tb_error): TR-BDF2's
        // q_n, q̇_n and the increments at γ and at the step end; per row
        // atol_q / atol (set on the first estimate of the run).
        const bool q_rows = hs.any();
        std::vector<Real> q_n, q_fn, q_dg, q_d1, q_atol;
        // TR-BDF2's rows join from the first committed step: before it the
        // kinds' derivative slots are init's zeros (a resume carries real
        // ones), an O(h) error no step can shrink below Newton's reach (a
        // nonlinear capacitor from x = 0 behind a 60 V source aborted at
        // h_min). ESDIRK keeps its first-step estimate (DECISIONS 17): a
        // machine started from rest needs it.
        bool q_live = resume_from != nullptr || esdirk;
        // The five stages of one ESDIRK4(3) step on the factor of h/2
        // (G + C/(γh)): stage s is backward Euler of γh from the pseudo
        // previous state ψ_s (the entries' state slots, derivative slots 0),
        // ψ_s = y0 + a_{s+1,0}·h·ẏ0 + Σ_{j<s} (a_{s+1,j+1}/γ)·(Y_j − ψ_j).
        // ẏ0 is the committed derivative slot: the companion current / the
        // inductor's terminal voltage of the last solve, KCL-consistent at x
        // (an evaluation, no solve). x_g = stage 1 (c = 1/2), x_1 = stage 5.
        // One ESDIRK step of hh from (t, x, the committed history) under m:
        // the five stages, the last into `out` (stiffly accurate). Leaves the
        // history as committed; ed_hist keeps the last stage's ψ (the commit's
        // base) and ed_d the increments (the estimate). A singular factor
        // throws (the caller decides); false = a stage's Newton failed.
        auto ed_stages = [&](const SwitchStateMask& m, Real hh, Vector& out,
                             bool left_limit_last) -> bool {
            using E = step::Esdirk43;
            const Real fdt = Real{2} * E::gamma * hh;   // the factor of hh/2
            history.snapshot_into(hist_snap);
            const Size ne = hist_snap.size();
            ed_y0.resize(ne);
            ed_hd0.resize(ne);
            ed_psi.resize(ne);
            for (auto& d : ed_d) d.resize(ne);
            for (Size i = 0; i < ne; ++i) {
                const auto& e = hist_snap[i];
                if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                    ed_y0[i] = e.v_prev;
                    ed_hd0[i] = hh * e.i_prev / e.C_or_L;
                } else {
                    const Real vp = partner[i] == Size(-1) ? Real{0}
                                                           : entries[partner[i]].v_prev;
                    ed_y0[i] = e.i_prev;
                    ed_hd0[i] = hh * inductor_didt(i, e.v_prev, vp, e.i_prev);
                }
            }
            ed_hist = hist_snap;
            Size nq = 0;
            if (ed_sf) {   // the stateful q rows: start, and a rollback point
                hs.snapshot_into(ed_hs_snap);
                nq = hs.stage_rows();
                ed_sq0.resize(nq);
                ed_shd0.resize(nq);
                ed_spsi.resize(nq);
                ed_sdpsi.resize(nq);
                for (auto& d : ed_sd) d.resize(nq);
                hs.stage_start(hh, ed_sq0.data(), ed_shd0.data());
            }
            bool ok = true;
            try {
                for (int s = 0; s < E::n_stages && ok; ++s) {
                    const auto si = static_cast<std::size_t>(s);
                    for (Size r = 0; r < nq; ++r) {   // ψ − q0 from increments
                        Real dp = E::explicit_weight(s) * ed_shd0[r];
                        for (int j = 0; j < s; ++j) {
                            dp += E::weight(s, j) * ed_sd[static_cast<std::size_t>(j)][r];
                        }
                        ed_sdpsi[r] = dp;
                        ed_spsi[r] = ed_sq0[r] + dp;
                    }
                    if (nq > 0) hs.stage_base(ed_spsi.data(), ed_sdpsi.data());
                    for (Size i = 0; i < ne; ++i) {
                        Real psi = ed_y0[i] + E::explicit_weight(s) * ed_hd0[i];
                        for (int j = 0; j < s; ++j) {
                            psi += E::weight(s, j) * ed_d[static_cast<std::size_t>(j)][i];
                        }
                        ed_psi[i] = psi;
                        auto& e = ed_hist[i];
                        if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                            e.v_prev = psi;
                            e.i_prev = Real{0};
                        } else {
                            e.i_prev = psi;
                            e.v_prev = Real{0};
                        }
                    }
                    history.restore(ed_hist);
                    history.compute_b_extra(fdt, b_stage);
                    const step::StageSpec spec = E::stage(hh, s);
                    // the last stage on a source jump reads its LEFT limit (as
                    // the TR-BDF2 stage 2 does)
                    accumulate_sources(
                        s == E::n_stages - 1 && left_limit_last
                            ? t + hh - std::min(Real{0.5} * hh,
                                  std::max(Real{1e-9} * hh,
                                           Real{512} * std::numeric_limits<Real>::epsilon()
                                               * (std::abs(t) + hh)))
                            : t + spec.t_off,
                        b_src);
                    b_stage += b_src;
                    Vector& ys = s == E::n_stages - 1 ? out : ed_y[si];
                    ys = s == 0 ? x : ed_y[si - 1];   // warm start: the previous stage
                    step_ctx = spec.ctx();
                    step_ctx.t = t + spec.t_off;   // ctx->t (external devices)
                    ok = solve_dispatch(m, fdt, b_stage, ys, /*trap=*/false);
                    ++st.n_solves;
                    if (!ok) break;
                    if (sens.on()) [[unlikely]] {
                        if (s == 0) sens.begin_step(t, x);
                        sens_stage(s, step::psi_esdirk43(s, hh), m, fdt, ys,
                                   t + spec.t_off);
                    }
                    if (nq > 0) hs.stage_increment(ys, ed_spsi.data(), ed_sd[si].data());
                    for (Size i = 0; i < ne; ++i) {
                        const auto& e = ed_hist[i];
                        ed_d[si][i] = (e.kind == pwl::DevicePool::StoredKind::Capacitor
                                           ? entry_v(e, ys)
                                           : ys[e.inductor_branch_var_id])
                                      - ed_psi[i];
                    }
                }
            } catch (...) {
                history.restore(hist_snap);
                if (ed_sf) { hs.restore(ed_hs_snap); hs.stage_clear(); }
                throw;
            }
            history.restore(hist_snap);
            if (ed_sf) {   // no stage leaves a trace; the commit re-applies ψ5
                std::swap(ed_spsi5, ed_spsi);   // (no copy: the next step resizes)
                std::swap(ed_sdpsi5, ed_sdpsi);
                hs.restore(ed_hs_snap);
                hs.stage_clear();
            }
            ed_tag_t = ok ? t : std::numeric_limits<Real>::quiet_NaN();
            ed_tag_h = hh;
            ed_tag_out = &out;
            return ok;
        };
        // Commit the stateful kinds at the end of a step of hh: backward
        // Euler of h_e from the last stage's base (ed_spsi5), the stage's own
        // derivative. ESDIRK: h_e = γ·hh after ed_stages; the forced SDIRK
        // step: h_e = gs·hh after ed_sdirk_base.
        auto ed_hs_commit = [&](const Vector& x1, Real h_e, Real hh) {
            hs.stage_base(ed_spsi5.data(), ed_sdpsi5.data());
            hs.stage_commit(x1, h_e, hh);
            hs.stage_clear();
        };
        // The forced SDIRK(2,2) step's stage-2 base for the q rows: the
        // linear entries' pseudo previous state, ψ = q0 + r·(q(x_g) − q0)
        // (each kind's own extrapolate_previous moves λ_old but not the
        // increment form's i_L_old). Set on hs; the caller restores.
        auto ed_sdirk_base = [&](const Vector& xg, Real r) {
            const Size nq = hs.stage_rows();
            ed_sq0.resize(nq);
            ed_shd0.resize(nq);
            ed_spsi5.resize(nq);
            ed_sdpsi5.resize(nq);
            hs.stage_start(h, ed_sq0.data(), ed_shd0.data());
            hs.stage_increment(xg, ed_sq0.data(), ed_sdpsi5.data());
            for (Size i = 0; i < nq; ++i) {
                ed_sdpsi5[i] *= r;
                ed_spsi5[i] = ed_sq0[i] + ed_sdpsi5[i];
            }
            hs.stage_base(ed_spsi5.data(), ed_sdpsi5.data());
        };
        // The capacitor current a BE commit of stage s of the step hh that
        // ed_stages just took would store: the stage's own derivative
        // C·d_s/(γ·hh), KCL-consistent at that stage's state. Inductor slots
        // are readings of the state (0 here, unused).
        auto ed_slots = [&](int s, Real hh, std::vector<Real>& out) {
            out.resize(entries.size());
            for (Size i = 0; i < entries.size(); ++i) {
                out[i] = entries[i].kind == pwl::DevicePool::StoredKind::Capacitor
                    ? entries[i].C_or_L * ed_d[static_cast<std::size_t>(s)][i]
                          / (step::Esdirk43::gamma * hh)
                    : Real{0};
            }
        };
        // take, ESDIRK: one step of h; x_g = stage 1 (c = 1/2) for the
        // crossing detector, x_1 = stage 5.
        auto ed_take = [&]() -> step::Verdict {
            if (landed_on_bp && t + h < bp_t - h_min) landed_on_bp = false;
            // the heat owed, as a power over h; its right limit in the
            // capacitors' slots (the explicit stage reads them)
            if (lt) lt->advance(h, history, true);
            hg = Real{2} * step::Esdirk43::gamma * h;
            h_pt = Real{0.5} * h;
            bool ok = true;
            try {
                ok = ed_stages(mask_step, h, x_1, landed_on_bp);
            } catch (const std::runtime_error& e) {
                if (!is_singular_error(e) || nl_effective) throw;
                if (t + h >= t_stop && h <= Real{64} * h_min) {
                    return step::Verdict::End;   // a final sliver ends the run
                }
                const bool landing = h < h_ctrl * (Real{1} - Real{1e-12});
                if (landing || Real{4} * h > std::min(h_max, t_stop - t)) {
                    throw std::runtime_error(std::format(
                        "run_transient_trbdf2: at t = {:.9g} the step matrix is "
                        "numerically singular at h = {} s (integrator "
                        "'esdirk43'), and a longer step is not possible here: {}",
                        t, h, e.what()));
                }
                ++st.n_solves;
                ++st.n_reject;
                ++st.n_conditioning_rejects;
                h_cond = Real{4} * h;
                h_cond_by_mode[mode_start] = h_cond;
                st.h_conditioning_floor = std::max(st.h_conditioning_floor, h_cond);
                h = h_cond;
                return step::Verdict::Reject;
            }
            if (!ok) {
                ++st.n_reject;
                ++st.n_newton_retries;
                if (h <= h_min * Real{1.0001}) {
                    throw std::runtime_error(
                        "run_transient_trbdf2: Newton failed at t = "
                        + std::format("{:.9g}", t) + " with h already at h_min (integrator "
                          "'esdirk43') — " + newton_last_error.str(graph, pool)
                        + describe_implausible_state(graph, pool, x, kAbortStateFactor));
                }
                newton_below_floor = h <= h_lo * Real{1.0001};
                h = std::max(h * Real{0.25}, h_min);
                return step::Verdict::Reject;
            }
            x_g = ed_y[0];
            return step::Verdict::Accept;
        };
        // In-kernel losses of an ESDIRK step (or landing) just solved by
        // ed_stages: the conduction power on its quadrature, b1 on the
        // start, b2..b5 on Y1..Y4, b6 on x1 = Y5 (order 4, as the states).
        auto ed_loss_accept = [&](Real t0, Real t1, const Vector& x1,
                                  const SwitchStateMask& m) {
            using E = step::Esdirk43;
            lt->accept_step<4>(t0, t1, x1, m, {&ed_y[0], &ed_y[1], &ed_y[2], &ed_y[3]},
                               {E::b(1), E::b(2), E::b(3), E::b(4)}, E::b(0), E::b(5));
        };
        // The loop body, cut IN PLACE into the step's phases (slice 3b of
        // refactor-unified-transient-stepper, DECISIONS 15): each phase is ONE
        // lambda that the step skeleton calls (the only driver, DECISIONS 20).
        // One call of the phases is one ATTEMPT: a rejected attempt (the old
        // loop's `continue`) is not rolled back, the next attempt starts at the
        // cancellation poll and re-runs begin and clamp.
        auto tb_live = [&]() PULSIM_STEP_PHASE {
            return t < queue.next_of(events::Kind::EndOfRun) - h_min
                   && steps < opts.max_steps;
        };
        auto tb_poll = [&]() PULSIM_STEP_PHASE {
            return !(poll_fn && !poll_fn());
        };
        // The outer loop (14.1 slice S1, DECISIONS 29): a segment ends at an
        // attempt after which a tick or a monitor is due (implied by each of
        // fire_due_ticks' and fire_due_monitors' guards, which stay); the
        // next attempt's begin takes the instant.
        bool seg_instant = false;
        auto seg_arm = [&]() PULSIM_STEP_PHASE { seg_instant = true; };
        auto seg_at_instant = [&]() PULSIM_STEP_PHASE {
            return t >= queue.next_of_any(events::kind_bit(events::Kind::ControlTick)
                                          | events::kind_bit(events::Kind::Monitor))
                            - h_min;
        };
        // begin: the attempt count, the grind refusal, ticks and monitors, the
        // gates at the step start, the controller's caps, the step-boundary settle
        auto tb_begin = [&]() PULSIM_STEP_PHASE {
            ++steps;
            // the commutation energies booked since the last step, as impulses at t; x_edge
            // too when it is the state at t (the interpolation test's chord starts there: an
            // unkicked one read each edge's T_j jump as a bend, 192 -> 320 rejects on the RL
            // chopper, one jump stand-down per edge)
            // and the row stored at t (T_j's peak is the impulse's right limit: with the
            // thermal currents out of the interpolation test below the stored max read
            // 32.4589 K on the RL chopper, dsed 32.4739)
            if (lt) {
                // (the edge's stored sample, at t + dtp: the restart is from t; a recorder
                // that took that sample takes it again. A row an accepted step stored is
                // left: the recorders took it as that step's end.)
                const bool row_at_t = lt->kick_pending() && !result.times.empty()
                                      && result.times.back() >= t
                                      && result.times.back() == event_sample_t;
                Vector row;
                if (row_at_t) row = result.states.back();
                lt->kick(x, history, x_edge_t == t ? &x_edge : nullptr, row_at_t ? &row : nullptr);
                if (row_at_t) {
                    result.states.pop_back();
                    result.states.push_back(row);
                    if (gate_sample_t == event_sample_t) {
                        hooks->sample(event_sample_t, nullptr, nullptr);
                        hooks->sample(event_sample_t, &row, &gates_decided);
                    }
                }
            }
            step_forced_accept = false;
            has_forced_trace_row = false;
            // A grind is refused early, by name: 200,000 accepted steps that
            // advance less than 1e-4 of the span (the example flyback sat
            // at 5e-14 s on its clamp node's L*g_off mode for 10 M steps).
            if (st.n_accept >= grind_n0 + kGrindSteps) {
                if (t - grind_t0 < Real{1e-4} * span) {
                    throw std::runtime_error(std::format(
                        "run_transient_trbdf2: the controller is grinding: "
                        "{} accepted steps advanced only {:.3g} s, to t = {:.9g} "
                        "(mean step {:.3g} s) — an unresolved fast mode",
                        kGrindSteps, t - grind_t0, t,
                        (t - grind_t0) / static_cast<Real>(kGrindSteps)));
                }
                grind_n0 = st.n_accept;
                grind_t0 = t;
            }

            // ---- controller tick: fire AT the scheduled instant,
            //      before this step's mask is sampled ----
            // The outer loop's instant (step::run_segments, seg_at_instant)
            if (seg_instant) {
                seg_instant = false;
                fire_due_ticks();
                fire_due_monitors();
            }

            // Shortly after the chatter guard gave up, the LTE may not
            // walk h below h_chatter: under all-OFF bridge bits a 1 mH
            // line and g_off make a 1 ps mode whose kink the LTE reads
            // as error at any h, and h sat at h_min until max_steps.
            // The gates as the step starts (one switch_fn call), and
            // the step cap the narrowest pulse seen so far implies.
            sw_now = switch_fn(t + Real{0.5} * h_min);
            mode_start = has_diodes
                ? sw_now.overlay(diodes.current_diode_mask(),
                                 diodes.diode_owned_bits())
                : sw_now;
            if (!h_cond_by_mode.empty()) {
                const auto it = h_cond_by_mode.find(mode_start);
                h_cond = it == h_cond_by_mode.end() ? Real{0} : it->second;
            }
            h_lo = std::max(
                (t - chatter_exhaust_t <= Real{1e3} * h_chatter)
                    ? h_chatter : h_min,
                h_cond);
            t_stop = queue.next_of(events::Kind::EndOfRun);
            // The proposal the end of the run cut short is what a resume
            // continues from (the snapshot's controller block).
            end_cut_h = t_stop - t < h ? h : Real{0};
            Real h_floor = h_lo;
            if (newton_below_floor) [[unlikely]] {   // cleared here only: no store per step
                h_floor = std::max(h_min, h_cond);
                newton_below_floor = false;
            }
            h = std::clamp(h, std::min(h_floor, t_stop - t), std::min(h_max, t_stop - t));
            gate.learn_period(sw_now, t);
            if (has_ticks && !(opts.h_max > Real{0})) {
                h = std::min(h, std::max(gate.period_cap(), h_lo));
            }
            if (learn_gates) {
                gate.learn_toggles(sw_now, t);
                const Real cap = gate.pulse_cap(t);
                if (std::isfinite(cap)) {
                    h = std::min(h, std::max({cap, h_min, h_cond}));
                }
            }
            // The step the controller and the caps chose; a landing below
            // shortens it (see the conditioning floor at stage 1).
            h_ctrl = h;
            if (has_diodes && gates_differ(sw_now, gates_decided)) {
                // An edge at this step boundary that no step landed
                // (see gates_decided): settle the diodes under the
                // gates the step will use, as a landed edge does.
                const std::vector<bool> bits0 = diodes.snapshot_on_bits();
                bool settled = false;
                Size flips = 0;
                run_cascade(t, t + Real{0.5} * h_min, h_probe_floor, h_probe_floor,
                            "a gate edge at a step boundary,", true,
                            gates_decided, settled, flips);
                if (mode_site(t, t + Real{0.5} * h_min, bits0, settled, h,
                              gates_decided, flips)) {
                    x_sig = x_trial;
                }
                restart_after_gate_event(settled,
                                         t + Real{0.5} * h_min,
                                         h_probe_floor,
                                         /*commit=*/false);
                ++st.n_gate_boundary_settles;
            }
        };
        // clamp: the landings (tick, source breakpoint, gate edge) and the
        // no-final-sliver rule; returns the step
        auto tb_clamp = [&]() PULSIM_STEP_PHASE {
            // ONE landing rule for ticks, source corners and gate edges: an
            // instant at or before t + h + h_min/2 ends the step, and the
            // commit puts t exactly on it (t_land). A step ending within
            // h_min/2 short of it would not land it: the corner's search
            // skips it (next_breakpoint_after looks past t + h_min/2) and
            // the step read the snapped source's RIGHT limit (ll12, ll10);
            // an edge at t_end was never counted (release D3).
            t_land = std::numeric_limits<Real>::quiet_NaN();
            // The h_min/2 slack only on the first landing and never past
            // t_end: a later one only shortens the step (a tick is not fired
            // late, the last step does not overshoot t_end).
            bool landed_any = false;
            auto lands = [&](Real at) {
                const Real lim = landed_any
                    ? t + h : std::min(t + h + Real{0.5} * h_min, t_stop);
                if (!(at > t && at <= lim)) return false;
                landed_any = true;
                h = std::max(at - t, h_min);
                t_land = at - t < h_min ? std::numeric_limits<Real>::quiet_NaN() : at;
                return true;
            };
            // The next instant that ends the step only: a control tick or an
            // output sample to land on (8.2), whichever is first. Merged into
            // one value so a run without output samples pays one flag test
            // (a second `lands` site here cost +0.26 % per step on every run).
            Real t_next_tick = queue.next_of(events::Kind::ControlTick);
            if (has_out_samples) [[unlikely]] t_next_tick = next_out_sample(t, t_next_tick);
            lands(t_next_tick);
            // ---- source-breakpoint landing ----
            landed_on_bp = false;
            bp_t = Real{0};
            h_pre_bp = h;
            if (!corners.empty() || has_iwave) {
                bp_t = next_breakpoint_after(t);
                landed_on_bp = lands(bp_t);
                // A corner AT t_end that rounds past it (3 periods of 10 us: 3.0000000000000004e-5)
                // is not landed, and the last row read its RIGHT limit: psfb's gate source
                // booked a 10 V ramp over the last step (avg v(g1) 4.92375 for 4.92). The run
                // ends on the pre-event side (the no-final-sliver rule): read the left limit.
                if (!landed_on_bp && t + h >= t_stop && bp_t <= t_stop + Real{0.5} * h_min) {
                    landed_on_bp = true;
                    bp_t = t_stop;
                }
            }
            // D18 (2): the estimate does not see a line (its port source is
            // the interpolant of committed samples), so what the run resolved
            // at one end is landed a delay later at the other: a committed
            // sample where the wave's slope changes by more than stepping over
            // it with h_max could interpolate within the
            // tolerance (a reflection, a curved transient). The source stays
            // continuous there: no restart (restarting at every kink cost
            // accuracy and rejects; the corner + tau landings above restart).
            if (lines) {
                const Real lk = lines->next_kink_after(t, h_max, opts.rtol, opts.atol);
                if (lk <= t + h) {
                    h = std::max(lk - t, h_min);
                    if (landed_on_bp && t + h < bp_t - h_min) landed_on_bp = false;
                }
            }

            // ---- gate-edge landing ----
            landed_on_edge = false;
            // A resumed run whose first step reads other gates than its x
            // was solved under, from a snapshot that committed no edge,
            // starts AT that edge: land it with an h_min step, as an edge
            // one ulp after t_start is (the zero-time settle alone left
            // the pre-edge derivatives in the history: 3.2e-4 V off the
            // uninterrupted run on a buck, an opaque gate resumed at its
            // turn-off, and the edge uncounted).
            // On every attempt of the first step (a rejected one retries).
            if (edge_at_resume) {
                if (t == opts.t_start) {
                    landed_on_edge = gates_differ(sw_now, initial_mask);
                    if (landed_on_edge) h = h_min;
                } else {
                    edge_at_resume = false;
                }
            }
            // The oracle is asked again only when its edge is passed or
            // a tick invalidated it; a located edge is dropped when passed.
            if (lands(queue.next_after(edge_src, t))) landed_on_edge = true;
            // True when every switch_fn sample over (t, t + h] equals
            // sw_now, so the step's gate mask IS sw_now (the midpoint
            // was one of the samples).
            gates_flat = false;
            if (!landed_on_edge) {
                // Sampling and bisection: SampledGate::locate.
                Real hi = t + h;
                const bool edge_found =
                    gate.locate(switch_fn, sw_now, t, h, hi);
                gates_flat = !edge_found;
                if (edge_found) {
                    if (!lands(hi)) h = std::max(hi - t, h_min);
                    landed_on_edge = true;
                    queue.locate(edge_src, hi);
                }
            }

            // ---- no final sliver ----
            // An edge within 64 h_min of the run's end is left to the next
            // run (its first step reads the gates at t_start + h_min/2 and
            // settles there): landing it left a 9.3e-15 s last step whose
            // slots were round-off / h, and steady_state found no orbit. The
            // step runs to t_end under the pre-edge gates. Not with a
            // stateful device history: the next run's step-boundary settle
            // does not commit its probe, and a buck's Coss resumed that way
            // read i(D1) 474x off the continuous run (the landed edge's
            // committed probe, flagged post_edge_derivatives, resumes right).
            // Nor past a source corner or a controller tick inside the gap.
            if (landed_on_edge && !hs.any() && t + h < t_stop
                && t_stop - (t + h) <= Real{64} * h_min
                && (!landed_on_bp || bp_t >= t_stop)
                && !(t_next_tick > t && t_next_tick < t_stop - h_min)
                && (!lines || t_stop - t <= h_max)) {   // D18: never past tau
                if (sens.on()) [[unlikely]] sens.edge_past_end(t + h, sw_now, switch_fn(t_stop));
                h = t_stop - t;
                t_land = std::numeric_limits<Real>::quiet_NaN();
                landed_on_edge = false;
                gates_flat = true;
            }
            return h;
        };
        // take: the step mask, the re-initialisation decision, the two stages
        // (kE: integrator='esdirk43'; one instantiation per integrator,
        // selected once per run in run_twin, no per-step branch)
        Vector cont_s2_psi;
        auto tb_take = [&]<bool kE = false>() PULSIM_STEP_PHASE {
            // names read only under kE, captured by reference outside it (MSVC)
            (void)ed_take; (void)ed_forced; (void)ed_sf; (void)ed_sdirk_base; (void)ed_hs_snap;
            (void)edge_slots_t; (void)edge_slots_m;

            // Step mask: sampled at the midpoint — piecewise-
            // constant gates are constant over (t, t+h) by the
            // clamp above, so the midpoint is unambiguous. When the
            // samples above were all equal it was one of them.
            mask_step =
                gates_flat ? sw_now : switch_fn(t + Real{0.5} * h);
            if (has_diodes) {
                mask_step = diodes.combine(mask_step);
            }
            settle_mode(mask_step);
            // D4: does this step enter a dependent mode? Then it is the
            // SDIRK re-initialisation; whether it was impulsive is decided
            // on the committed state (the record, gated entries only). A
            // diode-only entry is consistent (the ideal DCM buck's turn-off
            // at i = 0) but its trapezoidal stage still read the pre-event
            // derivative slot of the now-algebraic inductor current and was
            // rejected down to h_min: 5 steps below 1e-12 s per period.
            reinit_new.clear();
            if (structure.active()) {
                reinit_new = reinit.entering(structure, mask_step, false);
            }
            reinit_step = !reinit_new.empty();
            // ---- stage 1: TR over γh (or SDIRK stage 1, BE over γ_s h) ----
            const step::StageSpec stage0 = step::TrBdf2::stage(h, 0);
            hg = stage0.factor_dt;   // gamma * h
            sdirk = (sdirk_left > 0 && restart_ok()) || reinit_step
                               || reinit_left > 0;
            // Where x_g sits in time (the crossing detector reads it).
            h_pt = sdirk ? gs * h : hg;
            if constexpr (kE) {
                // The explicit first stage reads the derivative slots, and the
                // embedded estimate is nearly blind to them (b0 − b̂0 = 0.003
                // against b0 = 0.158): slots of another mode (a diode landing
                // commits under the pre-commutation mask) would pass as an
                // O(h) error. Such a step, and every restart, is the shared
                // SDIRK(2,2) step (backward-Euler stages, no slot read): its
                // commit leaves slots consistent with this mode (item (v)).
                ed_forced = !sdirk;
                // (or the slots a gate edge re-solved under this mode at t)
                if (!sdirk && (mask_step == x_mask
                               || (edge_slots_t == t && mask_step == edge_slots_m))) {
                    return ed_take();
                }
                if (!sdirk) {
                    sdirk = true;
                    h_pt = gs * h;
                }
            }
            if (sdirk) {
                history.snapshot_into(hist_snap);
                hist_s1 = hist_snap;
                zero_derivatives(hist_s1);
                history.restore(hist_s1);
            }
            // the heat owed, as a power over h; a TR-BDF2 attempt also puts its
            // right limit in the capacitors' slots (a restart's stages read none)
            if (lt) lt->advance(h, history, !sdirk);
            history.compute_b_extra(hg, b_stage);
            accumulate_sources(t + h_pt, b_src);
            b_stage += b_src;
            // Newton warm start; the first step after a gate edge starts from
            // the edge's probe (x is the pre-edge solve: from it a vcswitch
            // forward converter's Newton failed down to h_min, ll13)
            x_g = x_edge_t == t ? x_edge : x;
            step_ctx = stage0.ctx();
            step_ctx.t = t + h_pt;
            if (sdirk && ed_sf) {   // the q rows: BE of gs·h, the linear entries' rule
                hs.snapshot_into(ed_hs_snap);
                step_ctx = {gs * h, pwl::TrBdf2Stage::BackwardEuler, t + h_pt};
            }
            // A step below the matrix's conditioning floor: 2C/h against
            // a node held only by g_off (a capacitor between two OFF
            // diodes) leaves a pivot below eps, and the factorization
            // refuses it. Smaller steps cannot resolve that node, so the
            // floor is learned (h_cond, x4 per retry) and the controller
            // stops there (accepts at it are forced, counted), instead of
            // aborting where it chased an L*g_off mode at a tight atol.
            bool stage_singular = false;
            bool stage_ok = false;
            try {
                stage_ok = solve_dispatch(mask_step, hg, b_stage, x_g, /*trap=*/false);
            } catch (const std::runtime_error& e) {
                if (!is_singular_error(e) || nl_effective) throw;
                // A final sliver (an edge landed a few h_min before t_end)
                // ends the run here, as the loop already does within h_min.
                if (t + h >= t_stop && h <= Real{64} * h_min) {
                    // the SDIRK stage swapped in derivative-free history:
                    // the run's final snapshot must hold the real one
                    if (sdirk) history.restore(hist_snap);
                    return step::Verdict::End;   // a final sliver ends the run
                }
                const bool landing = h < h_ctrl * (Real{1} - Real{1e-12});
                if (landing || Real{4} * h > std::min(h_max, t_stop - t)) {
                    throw std::runtime_error(std::format(
                        "run_transient_trbdf2: at t = {:.9g} the step matrix is "
                        "numerically singular at h = {} s{}, and a longer step "
                        "is not possible here: {} A node held only by OFF "
                        "conductances has 2C/h far above g_off/eps at short "
                        "steps; give it a DC path (a resistor) or raise g_off.",
                        t, h, landing ? " (a step landing on an event)" : "",
                        e.what()));
                }
                stage_singular = true;
            }
            ++st.n_solves;
            if (stage_ok && cm_g1) [[unlikely]] island_cm(x_g, mask_step, hg);   // before stage 2 reads it
            if (sens.on() && stage_ok) [[unlikely]] {
                sens.begin_step(t, x);
                sens_stage(0, sdirk ? step::psi_backward_euler_on(hg)
                                    : step::psi_trapezoidal(hg), mask_step, hg, x_g,
                           t + h_pt);
            }

            // A gate edge before the breakpoint shortened the step.
            if (landed_on_bp && t + h < bp_t - h_min) {
                landed_on_bp = false;
            }
            // ---- stage 2: BDF2 over the remainder, SAME factor ----
            if (sdirk) {
                // BE from x_n + ((1-gs)/gs)(X_1 - x_n), derivative slots 0.
                const Real r = (Real{1} - gs) / gs;
                hist_s2 = hist_s1;
                for (auto& e : hist_s2) {
                    if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                        e.v_prev += r * (entry_v(e, x_g) - e.v_prev);
                    } else {
                        e.i_prev += r * (x_g[e.inductor_branch_var_id]
                                         - e.i_prev);
                    }
                }
                history.restore(hist_s2);
                history.compute_b_extra(hg, b_stage);
                history.restore(hist_snap);
            } else {
                history.compute_b_extra_trbdf2_stage2(h, x_g, b_stage);
            }
            // A step landed on a source jump reads its LEFT limit; the
            // jump applies from the next step.
            accumulate_sources(
                landed_on_bp
                    ? t + h - std::min(Real{0.5} * h,
                          std::max(Real{1e-9} * h,
                                   Real{512} * std::numeric_limits<Real>::epsilon()
                                       * (std::abs(t) + h)))
                    : t + h,
                b_src);
            b_stage += b_src;
            if (stage_ok) {
                // Each device's state AT THE STAGE POINT feeds the
                // BDF2 history term. `h` is the FULL step there, while
                // the matrix is still the one factored at gamma*h — the
                // identity c1/h == 2/(gamma*h) is what allows that.
                try {   // the continuous states' re-solve at the stage point
                    if (sdirk && ed_sf) {
                        step_ctx = {gs * h, pwl::TrBdf2Stage::BackwardEuler, t + h_pt};
                        ed_sdirk_base(x_g, (Real{1} - gs) / gs);
                        step_ctx.t = t + h;
                    } else {
                        hs.capture_gamma(x_g);
                        step_ctx = step::TrBdf2::stage(h, 1).ctx();
                        step_ctx.t = t + h;
                    }
                } catch (const blockchain::ContinuousSolveError&) {
                    stage_ok = false;
                }
                x_1 = x_g;           // Newton warm start
                stage_ok = stage_ok &&
                    solve_dispatch(mask_step, hg, b_stage, x_1, /*trap=*/false);
                ++st.n_solves;
                // Both stages before the estimate, a diode's crossing and the commit read them
                // (x_g after stage 1 on a cm_g1 island). A raw x_g read by the crossing misplaced
                // a Dout turn-off: its right limit 1377 V, 1.4 mA in the ties.
                if (stage_ok && cm_u) [[unlikely]] {
                    island_cm(x_1, mask_step, hg);
                    if (!cm_g1) island_cm(x_g, mask_step, hg);
                }
                if (sens.on() && stage_ok) [[unlikely]] {
                    sens_stage(1, sdirk ? step::psi_sdirk_stage2(hg, (Real{1} - gs) / gs)
                                        : step::psi_bdf2_stage2(hg), mask_step, hg,
                               x_1, t + h);
                }
            }
            // the q rows' stage-2 increment q(x_1) − ψ for the estimate, read
            // under the stage's own last stamp; then no stage leaves a trace
            // (the commit re-applies ψ, and the rollback also drops the γ
            // capture, so trbdf2_increments cannot serve a restart step)
            if (sdirk && ed_sf && stage_ok) {
                q_d1.resize(hs.stage_rows());
                hs.stage_increment(x_1, ed_spsi5.data(), q_d1.data());
            }
            if (has_cont) cont_s2_psi = cont_rt.stage_psi;
            if (sdirk && ed_sf) { hs.restore(ed_hs_snap); hs.stage_clear(); }
            if (stage_singular) {
                ++st.n_reject;
                ++st.n_conditioning_rejects;
                h_cond = Real{4} * h;
                h_cond_by_mode[mode_start] = h_cond;
                st.h_conditioning_floor = std::max(st.h_conditioning_floor, h_cond);
                h = h_cond;
                return step::Verdict::Reject;
            }
            if (!stage_ok) {
                // Newton did not converge at this h. Shrink and
                // retake — the variable-step answer to a hard
                // nonlinear step.
                ++st.n_reject;
                ++st.n_newton_retries;
                if (h <= h_min * Real{1.0001}) {
                    throw std::runtime_error(
                        "run_transient_trbdf2: Newton failed at t = "
                        + std::format("{:.9g}", t)
                        + " with h already at h_min — "
                        + newton_last_error.str(graph, pool)
                        + " Newton did not converge even at the "
                          "smallest step; cross-check this circuit on "
                          "engine='pwl' with an explicit dt."
                        + describe_implausible_state(graph, pool, x, kAbortStateFactor));
                }
                newton_below_floor = h <= h_lo * Real{1.0001};
                // Newton lost inside the interpolation test's reject chain (a jump
                // chased to a step it cannot solve): the test stands down over the
                // first rejected step's span, which is retaken at its own size
                if (t >= ip_rej_t && t < ip_rej_t + ip_rej_h && t >= ip_off_end
                    && h < ip_rej_h) {
                    ip_off_end = ip_rej_t + ip_rej_h;
                    h = std::min(ip_rej_h, ip_off_end - t);
                    ++st.n_interp_standdowns_newton;
                    return step::Verdict::Reject;
                }
                // Lost at the end of a run of interpolation rejects that crept
                // into a fold, each inside the step before (a non-passive
                // smooth diode: 2.1e-8 s down to h_min in 16 rejects as t
                // approached 5.21 us, where its solution's slope has no bound):
                // the test stands down for the run's first step size, retaken.
                if (t >= ip_seq_t && t < ip_seq_t + ip_seq_hp && t >= ip_off_end
                    && h < ip_seq_h0) {
                    ip_off_end = t + ip_seq_h0;
                    h = ip_seq_h0;
                    ++st.n_interp_standdowns_newton;
                    return step::Verdict::Reject;
                }
                h = std::max(h * Real{0.25}, h_min);
                return step::Verdict::Reject;
            }
            return step::Verdict::Accept;
        };
        // error: the LTE and the controller's verdict (reject, forced accept)
        auto tb_error = [&]<bool kE = false>() PULSIM_STEP_PHASE {
            (void)ed_hd0; (void)ed_d; (void)ed_y0;   // captured outside kE (MSVC)
            (void)ed_sf; (void)ed_sq0; (void)ed_shd0; (void)ed_sd; (void)ed_spsi5;

            ip_acc_r = Real{0};
            // ---- LTE over the differential variables ----
            Real err_sq = Real{0};
            Real q_sq = Real{0};   // the stateful q rows' share, kept for the floor
            Size n_q = 0;
            Real q_wmax = Real{-1};   // the largest q-row ratio (trace_forced)
            Size q_who = 0;
            Size n_err = 0;
            est_v.assign(entries.size(), Real{0});
            est_sc.assign(entries.size(), Real{1});
            if (nomf && nomf->capped) [[unlikely]] nomf->refresh(x, &x_1, t, &est_at, &entries);   // a cap binds
            for (Size i = 0; i < entries.size(); ++i) {
                const auto& e = entries[i];
                const Real vg1 = entry_v(e, x_g);
                const Real v11 = entry_v(e, x_1);
                Real f_n, f_g, f_1, y_old, y_new;
                if (sdirk) {
                    // Embedded first-order estimate h(1-gs)(k1 - k2)
                    // (design D3), exponent -1/2 below.
                    const auto& e1 = hist_s1[i];
                    const auto& e2 = hist_s2[i];
                    Real k1, k2;
                    if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                        k1 = (Real{2} / hg) * (vg1 - e1.v_prev);
                        k2 = (Real{2} / hg) * (v11 - e2.v_prev);
                        y_old = e.v_prev;
                        y_new = v11;
                    } else {
                        const Real vp_g = partner[i] == Size(-1) ? Real{0}
                            : entry_v(entries[partner[i]], x_g);
                        const Real vp_1 = partner[i] == Size(-1) ? Real{0}
                            : entry_v(entries[partner[i]], x_1);
                        k1 = inductor_didt(i, vg1, vp_g, Real{0});
                        k2 = inductor_didt(i, v11, vp_1, Real{0});
                        y_old = e.i_prev;
                        y_new = x_1[e.inductor_branch_var_id];
                    }
                    const Real sc = est_at[i] + opts.rtol
                        * std::max(std::abs(y_old), std::abs(y_new));
                    est_v[i] = step::Sdirk22::lte(h, gs, k1, k2);
                    est_sc[i] = sc;
                    // The re-initialisation step: a dependent state jumps
                    // (flux / charge conserved by the BE stages at any h),
                    // so its k1 - k2 is the jump over gs*h, not an error.
                    for (const auto* dp : reinit_new) {
                        if (std::find(dp->states.begin(), dp->states.end(),
                                      e.branch_id) != dp->states.end()) {
                            est_v[i] = Real{0};
                        }
                    }
                    continue;
                }
                if constexpr (kE) {
                    // ESDIRK4(3): the embedded difference h·Σ(b − b̂)·ẏ_i
                    // (O(h^4)), filtered below on the stage factor.
                    using E = step::Esdirk43;
                    Real ee = E::err_explicit_weight() * ed_hd0[i];
                    for (int j = 0; j < E::n_stages; ++j) {
                        ee += E::err_weight(j) * ed_d[static_cast<std::size_t>(j)][i];
                    }
                    est_v[i] = ee;
                    est_sc[i] = est_at[i] + opts.rtol
                        * std::max(std::abs(ed_y0[i]),
                                   std::abs(e.kind == pwl::DevicePool::StoredKind::Capacitor
                                                ? v11 : x_1[e.inductor_branch_var_id]));
                    continue;
                }
                if (e.kind
                    == pwl::DevicePool::StoredKind::Capacitor) {
                    const Real C = e.C_or_L;
                    const Real i_g =
                        (Real{2} * C / hg) * (vg1 - e.v_prev)
                        - e.i_prev;
                    const Real i_1 =
                        (C / h)
                        * (c1 * v11 + c2 * vg1 + c3 * e.v_prev);
                    f_n = e.i_prev / C;
                    f_g = i_g / C;
                    f_1 = i_1 / C;
                    y_old = e.v_prev;
                    y_new = v11;
                } else {
                    const Real vp_n =
                        partner[i] == Size(-1)
                            ? Real{0}
                            : entries[partner[i]].v_prev;
                    const Real vp_g =
                        partner[i] == Size(-1)
                            ? Real{0}
                            : entry_v(entries[partner[i]], x_g);
                    const Real vp_1 =
                        partner[i] == Size(-1)
                            ? Real{0}
                            : entry_v(entries[partner[i]], x_1);
                    f_n = inductor_didt(i, e.v_prev, vp_n, e.i_prev);
                    f_g = inductor_didt(i, vg1, vp_g, Real{0});
                    f_1 = inductor_didt(i, v11, vp_1, Real{0});
                    y_old = e.i_prev;
                    y_new = x_1[e.inductor_branch_var_id];
                }
                // The integrator's estimate (step::TrBdf2::lte, Bank et al.).
                const Real lte = step::TrBdf2::lte(h, f_n, f_g, f_1);
                const Real sc =
                    est_at[i]
                    + opts.rtol
                          * std::max(std::abs(y_old),
                                     std::abs(y_new));
                est_v[i] = lte;
                est_sc[i] = sc;
            }
            // Hosea-Shampine filter: W^-1 est with W the stage matrix (the
            // (mask, gamma*h) factor both stages used). A stiff mode the
            // L-stable stages damp is not error; raw, the estimate reads a
            // 1e-13 s L*g_off mode as error at any h. Linear circuits
            // only (a Newton circuit's factor is not kept).
            // Also inside the window after the chatter guard gave up: there
            // the raw estimate reads the L*g_off mode as error at any h (see
            // h_lo), and every step sat at h_chatter as a forced accept.
            // ESDIRK: always (its embedded R̂(−∞) = −3/20 reads a damped
            // stiff mode as error).
            // and the SDIRK step it forces after a mode change: raw, its
            // first-order estimate reads the damped jump as error at any h
            // (the reject cascade of the turn-off restart, above)
            if (((kE && (!sdirk || ed_forced) && !(ip_e_gate || ip_e_live))
                 || opts.filter_error_estimate
                 || (sdirk && sdirk_event && !reinit_step)
                 || t - chatter_exhaust_t <= Real{1e3} * h_chatter)
                && !nl_effective
                && !entries.empty()) {
                filter_estimate(mask_step, hg, est_v);
                ++st.n_filtered_estimates;
            }
            for (Size i = 0; i < entries.size(); ++i) {
                const Real w = est_v[i] / est_sc[i];
                err_sq += w * w;
                ++n_err;
            }
            // The stateful kinds' q rows join the norm on both integrators
            // (update-trbdf2-error-control DECISIONS 10): a circuit whose
            // dynamics live only there (a Lauritzen recovery, an IGBT tail)
            // had no estimate and sat at its ceiling at any rtol. Per row the
            // integrator's own estimate of q, scale atol·s + rtol·max(|q_n|,
            // |q_1|) with s the device's capacitance / inductance / time
            // constant (`q_scales`), so a row that stays 0 keeps a finite
            // scale. On an SDIRK restart step the rows take the entries'
            // embedded first-order estimate h(1-gs)(k1 - k2) on q, k1 = (ψ5 −
            // q_n)/(r gs h), k2 = (q(x_1) − ψ5)/(gs h), r = (1-gs)/gs (without
            // it a restart left a saturable inductor's flux uncontrolled: the
            // boost example's i_L error 3.4x). That step reads no derivative
            // slot, so its estimate also holds at the run's first step.
            bool xc_inc_failed = false;   // the continuous states' re-solve at t + h
            // The run's first TR-BDF2 step (q_live false: no q row in its estimate) re-solves the
            // continuous states at t + h before the accept too: a failure first seen in the
            // commit threw out of it with the circuit's history already committed.
            if constexpr (!kE) {
                if (has_cont && !q_live && !sdirk) {
                    q_dg.resize(hs.stage_rows());
                    q_d1.resize(hs.stage_rows());
                    try {
                        hs.trbdf2_increments(x_1, q_dg.data(), q_d1.data());
                    } catch (const blockchain::ContinuousSolveError&) {
                        xc_inc_failed = true;
                    }
                }
            }
            if (q_rows && (q_live || sdirk)) {
                const Size nq = hs.stage_rows();
                if (q_atol.size() != nq) {
                    q_atol.resize(nq);
                    hs.q_scales(q_atol.data());
                }
                if (!kE && !sdirk) {
                    q_n.resize(nq);
                    q_fn.resize(nq);
                    q_dg.resize(nq);
                    q_d1.resize(nq);
                    hs.stage_start(Real{1}, q_n.data(), q_fn.data());
                    try {
                        hs.trbdf2_increments(x_1, q_dg.data(), q_d1.data());
                    } catch (const blockchain::ContinuousSolveError&) {
                        xc_inc_failed = true;
                    }
                }
                for (Size r = 0; r < nq; ++r) {
                    if (q_atol[r] < Real{0}) continue;   // an external row with no q entry
                    Real ee, q0, q1;
                    if (sdirk) {
                        ee = step::Sdirk22::lte_q(ed_sdpsi5[r], q_d1[r], gs);
                        q0 = ed_sq0[r];
                        q1 = ed_spsi5[r] + q_d1[r];
                    } else if constexpr (kE) {
                        using E = step::Esdirk43;
                        ee = E::err_explicit_weight() * ed_shd0[r];
                        for (int j = 0; j < E::n_stages; ++j) {
                            ee += E::err_weight(j) * ed_sd[static_cast<std::size_t>(j)][r];
                        }
                        q0 = ed_sq0[r];
                        q1 = ed_spsi5[r] + ed_sd[E::n_stages - 1][r];
                    } else {
                        // the derivatives the stage rules imply: trapezoidal
                        // q_g = q_n + γh/2 (f_n + f_g), BDF2 f_1 = (c1 q_1 +
                        // c2 q_g + c3 q_n)/h with c1 + c2 + c3 = 0
                        const Real f_n = q_fn[r];
                        const Real f_g = Real{2} * q_dg[r] / hg - f_n;
                        const Real f_1 = (c1 * q_d1[r] + c2 * q_dg[r]) / h;
                        ee = step::TrBdf2::lte(h, f_n, f_g, f_1);
                        q0 = q_n[r];
                        q1 = q0 + q_d1[r];
                    }
                    const Real sc = opts.atol * q_atol[r]
                                    + opts.rtol * std::max(std::abs(q0), std::abs(q1))
                                    + std::numeric_limits<Real>::min();
                    const Real w = ee / sc;
                    q_sq += w * w;
                    ++n_q;
                    if (std::abs(w) > q_wmax) {
                        q_wmax = std::abs(w);
                        q_who = r;
                    }
                }
            }
            // The q rows as their own RMS, joined by max: they can tighten the
            // step, never loosen it (one RMS over both diluted the entries'
            // error: a saturable LC took larger steps and got 6 % worse).
            // Without q rows (n_q = 0) this is the entries' RMS, bit for bit.
            {
                const Real e_ent = n_err > 0 ? err_sq / static_cast<Real>(n_err) : Real{0};
                const Real e_q = n_q > 0 ? q_sq / static_cast<Real>(n_q) : Real{0};
                err = std::sqrt(e_q > e_ent || std::isnan(e_q) ? e_q : e_ent);
            }
            // Roundoff floor of the estimate. A node tied to the rest of
            // the circuit only through OFF conductances (a SEPIC with its
            // switch and diode both off: sw and mid held by 2 x 1e-6 S)
            // has a voltage error eps*(2C/h)*V/g_off from the elimination,
            // and the estimate reads it through v_L/L as h*dv/L: constant
            // in h (1e-10 A measured), so a scale of 1.5e-11 A (atol 1e-12,
            // rtol 1e-8 at 1.4 mA) rejected every h down to h_min, where
            // the noise turned an OFF diode 5 V forward and the run ground
            // to max_steps. Only for a step about to be rejected: the
            // floor (eps * J^-1 (|J||x| + |b|) through each entry's
            // estimate) joins the scale, and the step is accepted when the
            // estimate is within it. Steps that pass are unchanged.
            // ONE floor for both integrators (add-high-order-stiff-integrator
            // DECISIONS 17): ESDIRK steps always (their estimate had none);
            // TR-BDF2 as before unless opts.roundoff_floor = 1. With 1 the
            // noise right-hand side carries alternating signs: |J||x| + |b|
            // all positive through J^-1 cancels where the elimination's
            // round-off does not (PSFB defect (2), update-trbdf2-post-event-
            // restart DECISIONS 21).
            // the solve's round-off per unknown: eps * J^-1 (|J||x| + |b|)
            // (noise_y; the interpolation test below reads it too)
            auto fill_noise_y = [&] {
                const Vector* nbc = nullptr;
                const sparse::Matrix* nJ =
                    cache.resident_event_matrix(mask_step, hg, &nbc);
                if (nJ == nullptr) {
                    seg_asm.assemble(graph, pool, mask_step, hg, noise_J,
                                     noise_bc);
                    nJ = &noise_J;
                    nbc = &noise_bc;
                }
                noise_r = nJ->cwiseAbs() * x_1.cwiseAbs();
                noise_r += nbc->cwiseAbs() + b_stage.cwiseAbs();
                noise_rhs = -noise_r;
                if (kE || opts.roundoff_floor == 1) {
                    for (Index k = 1; k < noise_rhs.size(); k += 2) noise_rhs[k] = -noise_rhs[k];
                }
                cache.solve_at(mask_step, hg, noise_rhs, noise_y);   // factor-reuse
                noise_rhs.setZero(static_cast<Index>(state_size));
                cache.solve_at(mask_step, hg, noise_rhs, noise_y0);   // factor-reuse
                noise_y = (noise_y - noise_y0).cwiseAbs()
                          * std::numeric_limits<Real>::epsilon();
            };
            if (err > Real{1} && !nl_effective && !sdirk
                && !entries.empty()) {
                fill_noise_y();
                const Real kc = (Real{4} / hg) / (gamma * (Real{1} - gamma))
                    + (std::abs(c1) + std::abs(c2) + std::abs(c3))
                          / (h * (Real{1} - gamma));
                const Real kl = Real{1} / gamma
                    + Real{1} / (gamma * (Real{1} - gamma))
                    + Real{1} / (Real{1} - gamma);
                Real e2 = Real{0};
                // ESDIRK: est = Σ e_j·(Y_j − ψ_j) + e_0·h·ẏ0, each term a
                // state difference: its noise is Σ|e_j|·δy (+|e_0|/γ·δy
                // through the committed slot)
                using E = step::Esdirk43;
                const Real ce = [] {
                    Real c = std::abs(E::err_explicit_weight()) / E::gamma;
                    for (int j = 0; j < E::n_stages; ++j) c += std::abs(E::err_weight(j));
                    return c;
                }();
                for (Size i = 0; i < entries.size(); ++i) {
                    const auto& e = entries[i];
                    const Real dv =
                        stamping::read_node_voltage(noise_y, e.from)
                        + stamping::read_node_voltage(noise_y, e.to);
                    if constexpr (kE) {
                        const Real dy = e.kind == pwl::DevicePool::StoredKind::Capacitor
                            ? dv : noise_y[e.inductor_branch_var_id];
                        const Real w = est_v[i] / (est_sc[i] + ce * dy);
                        e2 += w * w;
                        continue;
                    }
                    Real df;
                    if (e.kind == pwl::DevicePool::StoredKind::Capacitor) {
                        df = kc * dv;
                    } else if (partner[i] == Size(-1)) {
                        df = kl * dv / e.C_or_L;
                    } else {
                        const auto& ep = entries[partner[i]];
                        const Real dvp =
                            stamping::read_node_voltage(noise_y, ep.from)
                            + stamping::read_node_voltage(noise_y, ep.to);
                        const Real det = std::abs(e.C_or_L * ep.C_or_L
                            - partner_M[i] * partner_M[i]);
                        df = det > Real{1e-12} * e.C_or_L * ep.C_or_L
                            ? kl * (ep.C_or_L * dv + std::abs(partner_M[i]) * dvp) / det
                            : kl * dv / e.C_or_L;
                    }
                    const Real w = est_v[i]
                        / (est_sc[i] + std::abs(Real{2} * clte * h) * df);
                    e2 += w * w;
                }
                // the q rows keep their share without a floor: the floor
                // never accepts a step on a stateful kind's error (today
                // unreachable: a stateful kind sets nl_effective; kept so a
                // future relaxation of that guard cannot drop them)
                const Real e_ent = e2 / static_cast<Real>(entries.size());
                const Real e_q = n_q > 0 ? q_sq / static_cast<Real>(n_q) : Real{0};
                const Real err_n = std::sqrt(e_q > e_ent || std::isnan(e_q) ? e_q : e_ent);
                if (err_n <= Real{1}) {
                    // Not clamped to 1 (keep h): measured, the SEPIC at
                    // rtol 1e-8 then took 662,366 steps instead of
                    // 27,529 — h could never grow off the floor again.
                    err = err_n;
                    ++st.n_roundoff_floor_accepts;
                }
            }

            if (!std::isfinite(err)
                || !x_1.allFinite() || xc_inc_failed) {
                h = std::max(h * Real{0.1}, h_min);
                ++st.n_reject;
                if (sdirk && sdirk_event && !reinit_step) {
                    drop_superseded_event_sample(t);
                    sdirk_event = false;   // as an LTE reject below
                    sdirk_left = 0;
                }
                if (h <= h_min * Real{1.0001}) {
                    throw std::runtime_error(
                        "run_transient_trbdf2: " + std::string(xc_inc_failed
                            ? "the Newton solve of the continuous control states failed"
                            : "non-finite step")
                        + " at t = " + std::format("{:.9g}", t)
                        + " with h already at h_min" + (xc_inc_failed ? ""
                            : " — the circuit is singular under this mask"));
                }
                return step::Verdict::Reject;
            }

            // A gate-edge restart forced at h_lo whose own Newton solve ended at
            // the floating-point floor (a roundoff accept): the edge started a mode double
            // precision cannot track (a saturable L1 + L2 cut-set opened by a
            // 1 nS switch: tau ~2e-13 s, the node at 1.9e9 V, one ulp 2.4e-7 V
            // above the absolute dx tolerance). Its estimate is the jump,
            // h-independent (2.77e8 from 2.8e-7 s down to 2.8e-11 s); chasing
            // it at h_lo took ~450 forced accepts, every solve a roundoff
            // accept: 131 in a row, NewtonRoundoffBudgetExceeded. The restart
            // is retaken ONCE as the L-stable SDIRK step across the impulse,
            // at the smallest h whose estimate still read the jump alone
            // (within 10 % of the first: h >> tau, the stages damp the mode to
            // ~tau/h of the jump), and accepted there, counted as a forced
            // accept. A mode Newton converges on is resolved as before (a
            // C_oss / channel loop at 400 V: jumping it dropped 1.7 % of the
            // conduction energy, its dissipation is in those steps).
            // Measured: the cut-set runs at trbdf2 rtol 1e-8 / 1e-9 and esdirk43
            // (i(200.1 us) - 0.908907 = +4.615e-4, 2.1.0 +4.615e-4), 1 forced accept.
            // shortcut: a loss port does not book this impulse's dissipation
            // (as at any forced accept), and the sampled loss over-reads it
            // (the post-edge probe sample at 1.9e9 V starts the jump step's
            // line: 4.0e-2 J for 8.2e-4 J, strict xfail in the d3 tests);
            // upgrade by routing the jump's energy as the reinit record does.
            // Bounded (d3 tests): it fires at g_off <= 1e-8 on that cut-set
            // (node >= 1.8e8 V), not at g_off >= 1e-7 (tau >= 5e-11 s,
            // resolved, its energy within 2e-3).
            if (err > Real{1} && sdirk && sdirk_gate && x_edge_t == t && !reinit_step) {
                if (edge_h0_t != t) {
                    edge_h0_t = t;
                    edge_err0 = err;
                    edge_h0 = edge_hf = h;
                } else if (err >= Real{0.9} * edge_err0) {
                    edge_h0 = std::min(edge_h0, h);   // still the jump alone
                }
                if (edge_jump_t == t) {
                    // a repeat (see the commit) is taken at the jump's own h once: the
                    // controller's shorter one damps the rest less (4.83 tau/h)
                    if (h < edge_h0 && edge_rejump_t != t && edge_rejump_armed_t == t) {
                        edge_rejump_t = t;
                        h = edge_h0;
                        ++st.n_reject;
                        return step::Verdict::Reject;
                    }
                    step_forced_accept = true;
                    return step::Verdict::Accept;
                }
                // Jump only a mode double precision cannot resolve: some node
                // of the h_lo solve sits where the float spacing exceeds
                // Newton's absolute dx tolerance, so no iterate there can
                // converge (only a roundoff accept ends it) and no smaller h
                // exists to resolve the mode. Every node's spacing within
                // tol_dx: the solve can converge, the mode is resolvable, the
                // forced accepts at h_lo step through it. Measured at the
                // would-be jump: the cut-sets' nodes 1.8e8..1.9e9 V (spacing
                // 3.0e-8..2.4e-7 V); a 1 nF C_oss turn-on's <= 48 V (7.1e-15
                // V). Jumped, that C_oss turn-on took one 77 ps step to
                // v_S = -2.68 V (truth +3 mV): -65 % of the edge's energy at
                // rtol 1e-8, the run's channel energy -2.1 %. The floor is
                // Newton's own fixed-point allowance, 4 eps |x| per entry
                // (nonlinear_solve.hpp): above tol_dx no iterate converges.
                // shortcut: node rows only (a C_oss turn-on's solve has a
                // 4.8e11 non-node row, so all rows would jump it again), and
                // the largest node anywhere, not the edge's own; upgrade when
                // a mode unresolvable only in a branch row, or a resolvable
                // edge beside an unrelated > 1.1e6 V node, is met (the h_lo
                // solve being a round-off accept never guarded that: such a
                // node ends its solve by one, or by a chance convergence).
                auto unresolvable = [&] {
                    const Real v = x_1.head(graph.num_nodes()).cwiseAbs().maxCoeff();
                    return Real{4} * std::numeric_limits<Real>::epsilon() * v
                           > opts.tol_newton_dx;
                };
                // (Not gated on the h_lo solve being a round-off accept: past that
                // spacing an iterate that converges does so by chance, as on 1 of 24
                // refusing cut-set draws, whose TR-BDF2 steps then chased the 1.9e9 V
                // node at h_lo, each a round-off accept, into the budget.)
                if (h <= h_lo * Real{1.0001}
                    && edge_h0 < edge_hf && edge_h0 > Real{16} * h && unresolvable()) {
                    edge_jump_t = t;
                    edge_jumps_left = 3;
                    h = edge_h0;
                    ++st.n_reject;
                    return step::Verdict::Reject;
                }
            }
            // The chatter floor (h_lo = h_chatter after a give-up) exists to
            // step over the stiff L*g_off artifact the filtered estimate
            // damps. A floor step whose FILTERED estimate is still above 1
            // may carry real error: a forward converter's 2.2e-11 s
            // magnetizing decay stepped over in one 1 ns step left D_rec held
            // OFF and V_o 2-100 % off. Reject it, close the window and let
            // the step shrink to h_min under the ordinary (outside the
            // window: raw) estimate. Also ESDIRK. That decay is resolved after 3-9
            // such rejects per edge (measured, rtol 1e-3..1e-7). Where
            // shrinking resolves nothing (the phase-shift full bridge's
            // femtosecond g_off modes: err 1e5 at h_min against 4-1300 at
            // the floor) the rejects repeat without end and the run grinds:
            // past kFloorRejects within one window the floor is kept for
            // the rest of the run (a resumed run keeps it: the snapshot).
            if (!floor_reject_off && err > Real{1} && !nl_effective
                && h <= h_lo * Real{1.0001}
                && h_lo > std::max(h_min, h_cond) * Real{1.0001}) {
                if (lte_ctrl.take_floor_reject(t, Real{1e3} * h_chatter, kFloorRejects)) {
                    ++st.n_floor_rejects;
                    chatter_exhaust_t = opts.t_start - span;
                    h_lo = std::max(h_min, h_cond);
                }
            }
            // A floor step the landing stretched to an edge within h_min/2 past it (the LLC's
            // gate edge 1.29e-15 s past a 5e-15 s floor step: 6.29e-15 s, err 142) is the
            // floor: a reject's retake is stretched to the same step, and the run ground to
            // max_steps on 7 of 21 ulp draws. Not on a turn-off restart's L-stable step: its
            // reject retakes the step as TR-BDF2, which can pass.
            const bool land_floor = h > h_ctrl && h_ctrl <= h_lo * Real{1.0001}
                                    && !std::isnan(t_land) && !(sdirk && sdirk_event && !reinit_step);
            if (err > Real{1} && (h <= h_lo * Real{1.0001} || land_floor)) {
                // Cannot shrink further: accept, but CONFESS —
                // silence here would be an unbounded-error hole.
                step_forced_accept = true;
                if (opts.trace_forced) {   // which unknown forced it
                    Real wmax = q_wmax;
                    Real who = -Real{1} - static_cast<Real>(q_who);
                    for (Size i = 0; i < entries.size(); ++i) {
                        const Real w = std::abs(est_v[i] / est_sc[i]);
                        if (w > wmax) {
                            wmax = w;
                            who = static_cast<Real>(entries[i].branch_id);
                        }
                    }
                    forced_trace_row = {t, h, err, who, wmax};
                    has_forced_trace_row = true;
                }
            }
            // Stage-point interpolation test (update-trbdf2-commutation-
            // resolution): the trapezoidal stage x_g at t + gamma*h must lie
            // within interp_tol*S + atol of the chord between the step's ends,
            // on every unknown. The LTE above sees only the reactive states; a
            // commutation at a capacitance-free switch node bends only node
            // voltages and branch currents (an IGBT leg's turn-on read +281 %).
            // ESDIRK43's x_g is its stage at c = 1/2. Exempt before, it took one step of
            // 3500 tau across a flyback's L/R_off spike: avg v(sw) read 184.85 V for 24 V.
            Real ip_r = Real{0};
            const Real ip_c = kE ? Real{0.5} : gamma;
            {
                // Below ip_h_floor a step is the edge's own resolution (a
                // Shockley buck's diode turn-on chased to 5e-14 s otherwise).
                // The run's first step starts from the initial state, whose
                // algebraic unknowns need not be consistent (a source node at
                // 0 V read 5 V at every h): no step resolves that.
                const Real ip_tol = opts.interp_tol;
                // ESDIRK43 has no floor there: its steps crossed a 10 ps L/R_off spike at
                // 0.48 tau under a 2e-10 s floor.
                // Nor inside a pulse source's ramp (its corners are landed, so a step lies in
                // one ramp or none): an IGBT leg's 100 ns turn-on was crossed by one 79 ns
                // step, v(sw) 0 -> 398 V, the edge's energy +544 % (the estimate does not
                // see a capacitance-free switch node; rtol 1e-6 gave the same rows).
                const auto in_ramp = [&] {
                    const Real tm = t + Real{0.5} * h;
                    for (const auto& r : ramps) {
                        if (tm < r[0]) continue;
                        const Real u = r[1] > Real{0} ? std::fmod(tm - r[0], r[1]) : tm - r[0];
                        if (u < r[2] || (u > r[3] && u < r[4])) return true;
                    }
                    return false;
                };
                const bool ip_kE_on = !kE || ip_e_live || ip_e_gate || in_ramp();
                if (ip_tol > Real{0} && !sdirk && h > h_lo * Real{1.0001} && ip_kE_on
                    && (kE || h > ip_h_floor) && t != opts.t_start) {
                    const Vector& x0 = x_edge_t == t ? x_edge : x;
                    const Index nn = static_cast<Index>(graph.num_nodes());
                    const Index ns = x_1.size();
                    auto amax = [&](const Vector& v, Index a, Index b) {
                        return b > a ? v.segment(a, b - a).cwiseAbs().maxCoeff() : Real{0};
                    };
                    // The scale is per group (ip_grp): the largest |value| the
                    // node voltages, or the branch currents, of one connected
                    // part reached. With one per kind a 1.2 V buck beside an
                    // independent 400 V rail read its turn-off +3.9 % (test off
                    // -0.4 %), and thermal nodes shared the electrical scale.
                    // Per unknown chased a floating bridge's common-mode
                    // round-off (1e-3 V on a 1 MOhm node, made 0.24 V) and
                    // cost 1.47-1.74x the steps on an RLC ladder whose far
                    // currents are small. A transmission line's ports and a
                    // transformer's windings join their parts (a line's far
                    // end alone took 2.3x the steps before its front). Floored
                    // at 1e-3 of the kind's, for a part that has not moved.
                    const Real s_v = std::max({amax(x0, 0, nn), amax(x_1, 0, nn), ip_sv});
                    const Real s_i = std::max({amax(x0, nn, ns), amax(x_1, nn, ns), ip_si});
                    // a Newton stage holds only to its tolerance: not a bend
                    const Real fl = opts.atol
                        + (nl_effective ? Real{10} * opts.tol_newton_dx : Real{0});
                    // declared nominals (N12): the atol part is each unknown's own
                    const Real* fl_u = nomf ? nomf->u.data() : nullptr;
                    ip_gs.setZero();
                    for (Index j = 0; j < ns; ++j) {
                        const Index g = ip_grp[static_cast<std::size_t>(j)];
                        if (g >= 0) {
                            ip_gs[g] = std::max({ip_gs[g], std::abs(x0[j]), std::abs(x_1[j]),
                                                 ip_sx.size() == ns ? ip_sx[j] : Real{0}});
                        }
                    }
                    // A source-set node is skipped (ip_pin), and each part may bend
                    // twice as much, relative to its scale, as its sources' nodes
                    // do: a 50 kHz sine behind 1 MOhm drove its source current
                    // through the test at 1.6x the rows. 0 under DC sources.
                    ip_sr.setZero();
                    for (Index j = 0; j < nn; ++j) {
                        if (!ip_pin[static_cast<std::size_t>(j)]) continue;
                        const Index g = ip_grp[static_cast<std::size_t>(j)];
                        if (g < 0 || !(ip_gs[g] > Real{0})) continue;
                        const Real d = std::abs(x_g[j] - (x0[j] + ip_c * (x_1[j] - x0[j])));
                        ip_sr[g] = std::max(ip_sr[g], d / ip_gs[g]);
                    }
                    // kNom: declared; the undeclared loop is the release line's (N9: cost)
                    auto ratio = [&]<bool kNom>(bool noise) {
                        Real m = Real{0};
                        for (Index j = 0; j < ns; ++j) {
                            if (j < nn && ip_pin[static_cast<std::size_t>(j)]) continue;
                            const Index g = ip_grp[static_cast<std::size_t>(j)];
                            if (j >= nn && g >= 0 && ip_heat[static_cast<std::size_t>(g % nn)]) continue;
                            const Real d = std::abs(x_g[j] - (x0[j] + ip_c * (x_1[j] - x0[j])));
                            const Real sk = j < nn ? s_v : s_i;
                            const Real sj = g >= 0 ? std::max(ip_gs[g], Real{1e-3} * sk) : sk;
                            const Real src = g >= 0 ? Real{2} * ip_sr[g % nn] * sj : Real{0};
                            Real r;
                            if constexpr (kNom) {
                                r = d / (ip_tol * sj + src + (fl - opts.atol + fl_u[j])
                                         + (noise ? Real{4} * noise_y[j] : Real{0}));
                            } else {
                                r = d / (ip_tol * sj + src + fl
                                         + (noise ? Real{4} * noise_y[j] : Real{0}));
                            }
                            m = std::max(m, r);
                        }
                        return m;
                    };
                    const auto ratio_of = [&](bool noise) {
                        return fl_u == nullptr ? ratio.template operator()<false>(noise)
                                               : ratio.template operator()<true>(noise);
                    };
                    ip_r = ratio_of(false);
                    // A deviation within the solve's round-off is no bend (a
                    // capacitor loop's switch current, 2e-11 A of noise at
                    // atol 1e-12, was chased to 5e-12 s and v drifted 8.5e-9 V).
                    // Linear steps only: a Newton step has its 10x tol_dx floor.
                    if (ip_r > Real{1} && !nl_effective) {
                        fill_noise_y();
                        ip_r = ratio_of(true);
                    }
                }
            }
            // A bend's deviation falls as h^2. One still above half its first
            // ratio after h shrank 100x (a bend would have fallen 1e4x), inside
            // the span of the step first rejected, is a jump: an
            // inconsistent start state (the 48 V buck's first step read 6.63 from
            // 1e-9 s to 4e-13 s) or an algebraic node that switches sides inside the
            // step (its MOSFET turning off with lambda = 0: v(sw) 45 V -> -0.7 V, 312
            // from 1e-9 s down to 5e-15 s while t crept on). No step resolves it: the
            // test stands down over that span.
            const bool ip_in_ep = t >= ip_rej_t && t < ip_rej_t + ip_rej_h;
            if (ip_r > Real{1} && ip_in_ep && h <= Real{1e-2} * ip_rej_h
                && ip_r > Real{0.5} * ip_rej_r) {
                if (ip_off_end < ip_rej_t + ip_rej_h) ++st.n_interp_standdowns_jump;
                ip_off_end = ip_rej_t + ip_rej_h;
            }
            if (t < ip_off_end) ip_r = Real{0};
            if (ip_r > Real{1} && !(err > Real{1})) {
                if (!ip_in_ep) { ip_rej_t = t; ip_rej_h = h; ip_rej_r = ip_r; }
                // the run of rejects this one belongs to (each inside the step
                // the one before rejected): its first step size, for the Newton
                // stand-down in tb_take
                if (!(t >= ip_seq_t && t < ip_seq_t + ip_seq_hp)) ip_seq_h0 = h;
                ip_seq_t = t; ip_seq_hp = h;
                // the deviation is O(h^2): exponent -1/2
                const Real ip_h = h * step::LteController::reject_factor(ip_r, Real{-0.5});
                if (ip_h <= h_lo * Real{1.0001}) {
                    // The chain reached the floor, where the test is exempt and
                    // the step would be taken at h_lo across what no step
                    // resolves (a diode turning on into a stiff loop: the source
                    // current jumps 0 -> 10 A, ratio 38.6 -> 5.5 at h_lo, and the
                    // floor step read -0.24 A, a spurious off/on pair): the test
                    // stands down over the chain's first step, retaken at its size.
                    ip_off_end = ip_rej_t + ip_rej_h;
                    h = std::min(ip_rej_h, ip_off_end - t);
                    ++st.n_reject;
                    ++st.n_interp_rejects;
                    ++st.n_interp_standdowns_floor;
                    return step::Verdict::Reject;
                }
                h = ip_h;
                ++st.n_reject;
                ++st.n_interp_rejects;
                return step::Verdict::Reject;
            }
            if (err > Real{1} && h > h_lo * Real{1.0001} && !land_floor) {
                // reject: elementary controller, order-3 exponent
                const Real fac = kE && !sdirk
                    ? step::LteController::reject_factor(err, step::Esdirk43::err_exponent)
                    : step::LteController::reject_factor(err, sdirk);
                h = std::max(h * fac, h_lo);
                ++st.n_reject;
                if (sdirk && sdirk_event && !reinit_step) {
                    // Its record claimed the jump instant: TR-BDF2 resolves
                    // it now, so the record goes.
                    drop_superseded_event_sample(t);
                    // The turn-off restart is one L-stable step over a mode
                    // its filtered estimate does not see; rejected, the mode
                    // is not stiff at this h (a flyback's coupled leakage
                    // at 1e-14 s took 100 forced accepts): TR-BDF2 steps.
                    sdirk_event = false;
                    sdirk_left = 0;
                }
                return step::Verdict::Reject;
            }
            ip_acc_r = ip_r;
            if constexpr (kE) {
                ip_e_live = (ip_e_live || ip_e_gate) && h <= ip_h_floor;
                ip_e_gate = false;
            }
            if (opts.interp_tol > Real{0}) {
                const Index nn = static_cast<Index>(graph.num_nodes());
                const Index ns = x_1.size();
                if (nn > 0) ip_sv = std::max(ip_sv, x_1.head(nn).cwiseAbs().maxCoeff());
                if (ns > nn) ip_si = std::max(ip_si, x_1.tail(ns - nn).cwiseAbs().maxCoeff());
                if (ip_sx.size() != ns) ip_sx = Vector::Zero(ns);
                ip_sx = ip_sx.cwiseMax(x_1.cwiseAbs());
            }
            return step::Verdict::Accept;
        };
        auto solve_xc_at = [&](const Vector& xm, Real dt_u, device::Formula f_u,
                               Real t_u, const Vector& base_xc) -> Vector {
            Vector xco = base_xc;
            if (has_cont) {
                std::vector<Real> cv;
                cont_rt.sg->solve_and_stamp(
                    xm, {t_u, f_u, dt_u}, base_xc, cont_rt.xdot_n, cont_rt.xc_gamma,
                    cont_chain->signals(), false, cont_rt.regions, cont_rt.cmp_states,
                    xco, cv, nullptr, nullptr);
            }
            return xco;
        };
        Real cont_last_fire_t = -std::numeric_limits<Real>::infinity();
        std::string cont_last_fire_name;

        // after_solve: diode crossings, the localisation and its landing (a
        // commutated step is committed here, at the landing)
        auto tb_after = [&]<bool kE = false>() PULSIM_STEP_PHASE {
            (void)ed_stages; (void)ed_slots; (void)ed_loss_accept; (void)ed_hist;   // captured outside kE (MSVC)
            (void)ed_land; (void)ed_ia; (void)ed_ib; (void)ed_it; (void)ed_thp; (void)ed_mean_of;
            (void)ed_row_sliver; (void)ed_mean_cut;

            // ---- diode crossing detection on the accepted step ----
            commutated = false;

            // ---- Continuous Comparator / PWA state-event localization ----
            if (has_cont && cont_rt.sg->has_events() && !reinit_step) {
                const auto& csg = *cont_rt.sg;
                const auto gdescs = csg.active_guards(cont_rt.regions, cont_rt.cmp_states);
                const bool has_slide = csg.has_sliding_pi(cont_rt.regions);
                const Real* xdot0_ptr = (has_slide && cont_rt.xdot_n.size() > 0)
                    ? cont_rt.xdot_n.data() : nullptr;
                const auto g0_c = csg.eval_guards(x, cont_rt.xc_n, cont_chain->signals(), t,
                                                  cont_rt.regions, cont_rt.cmp_states, xdot0_ptr);
                // a failed solve of the continuous states rejects the step
                bool xc_failed = false;
                auto xc_or_fail = [&](auto&& solve) -> Vector {
                    try { return solve(); }
                    catch (const blockchain::ContinuousSolveError&) { xc_failed = true; }
                    return cont_rt.xc_n;
                };
                const Vector xc_g_loc = (sdirk && ed_sf)
                    ? xc_or_fail([&] { return solve_xc_at(x_g, gs * h, device::Formula::BackwardEuler,
                                                          t + h_pt, cont_rt.xc_n); })
                    : cont_rt.xc_gamma;
                Vector xdot_g_loc;
                const Real* xdot_g_ptr = nullptr;
                if (has_slide && xc_g_loc.size() > 0) {
                    if (h_pt > Real{0} && cont_rt.xdot_n.size() == xc_g_loc.size()) {
                        xdot_g_loc = (Real{2} / h_pt) * (xc_g_loc - cont_rt.xc_n) - cont_rt.xdot_n;
                    } else {
                        xdot_g_loc = cont_rt.xdot_n;
                    }
                    xdot_g_ptr = xdot_g_loc.data();
                }
                const auto gg_c = csg.eval_guards(x_g, xc_g_loc, cont_chain->signals(), t + h_pt,
                                                  cont_rt.regions, cont_rt.cmp_states, xdot_g_ptr);
                const bool esdirk_stage = sdirk && ed_sf;
                const Vector xc_1_loc = xc_or_fail([&] { return solve_xc_at(
                    x_1, esdirk_stage ? gs * h : h,
                    esdirk_stage ? device::Formula::BackwardEuler : device::Formula::Bdf2Stage2,
                    t + h, esdirk_stage ? cont_s2_psi : cont_rt.xc_n); });
                if (xc_failed) {
                    h = std::max(Real{0.5} * h, h_min);
                    ++st.n_reject;
                    return step::Verdict::Reject;
                }
                Vector xdot_1_loc;
                const Real* xdot_1_ptr = nullptr;
                if (has_slide && xc_1_loc.size() > 0 && h > Real{0}) {
                    if (h_pt > Real{0} && h_pt < h && xc_g_loc.size() == xc_1_loc.size()
                        && cont_rt.xc_n.size() == xc_1_loc.size()) {
                        const Real r = h_pt / h;
                        const Real c0 = (Real{1} - r) / r;
                        const Real cg = -Real{1} / (r * (Real{1} - r));
                        const Real c1 = (Real{2} - r) / (Real{1} - r);
                        xdot_1_loc = (c0 * cont_rt.xc_n + cg * xc_g_loc + c1 * xc_1_loc) / h;
                    } else {
                        xdot_1_loc = cont_rt.xdot_n;
                    }
                    xdot_1_ptr = xdot_1_loc.data();
                }
                const auto g1_c = csg.eval_guards(x_1, xc_1_loc, cont_chain->signals(), t + h,
                                                  cont_rt.regions, cont_rt.cmp_states, xdot_1_ptr);
                Size j_win = Size(-1);
                Real t_est_win = opts.t_end + span;
                for (Size j = 0; j < gdescs.size(); ++j) {
                    if (gdescs[j].name == cont_last_fire_name && t == cont_last_fire_t
                        && std::abs(g0_c[j]) <= Real{1e-10}) {
                        continue;
                    }
                    const bool cross_g = g0_c[j] > Real{0} && gg_c[j] < Real{0};
                    const bool cross_1 = g0_c[j] > Real{0} && g1_c[j] < Real{0};
                    if (!cross_g && !cross_1) continue;
                    const Real tb_j = cross_g ? t + h_pt : t + h;
                    const Real sb_j = cross_g ? gg_c[j] : g1_c[j];
                    const Real est = (std::abs(sb_j - g0_c[j]) > Real{0})
                        ? (t - g0_c[j] * (tb_j - t) / (sb_j - g0_c[j]))
                        : tb_j;
                    if (est < t_est_win) {
                        t_est_win = est;
                        j_win = j;
                    }
                }
                if (j_win != Size(-1)) {
                    const Real ctrl_t_tol = std::max(h_min, Real{1e-12} * span);
                    const bool use_g = g0_c[j_win] > Real{0} && gg_c[j_win] < Real{0};
                    const Real tb0 = use_g ? t + h_pt : t + h;
                    const Real sb0 = use_g ? gg_c[j_win] : g1_c[j_win];
                    events::Bracket br{t, g0_c[j_win], tb0, sb0, g0_c[j_win], sb0, 0};
                    (void)events::illinois(br, 48,
                        [&](Real t_loc, const events::Bracket& b) {
                            return t_loc - t <= h_min || (b.tb - b.ta) <= ctrl_t_tol;
                        },
                        [&](Real t_loc, Real& sm) {
                            const Real dts = t_loc - t;
                            bool trial_ok = true;
                            try {
                                trial_ok = trap_solve(mask_step, t, dts, x_trial);
                            } catch (const std::runtime_error& e) {
                                if (!is_singular_error(e)) throw;
                                trial_ok = false;
                            }
                            if (!trial_ok || !x_trial.allFinite()) return false;
                            Vector xc_tr;
                            try {
                                xc_tr = solve_xc_at(x_trial, dts, device::Formula::Trapezoidal,
                                                    t_loc, cont_rt.xc_n);
                            } catch (const blockchain::ContinuousSolveError&) {
                                return false;
                            }
                            Vector xdot_tr;
                            const Real* xdot_tr_ptr = nullptr;
                            if (has_slide && xc_tr.size() > 0 && dts > Real{0} && cont_rt.xdot_n.size() == xc_tr.size()) {
                                xdot_tr = (Real{2} / dts) * (xc_tr - cont_rt.xc_n) - cont_rt.xdot_n;
                                xdot_tr_ptr = xdot_tr.data();
                            }
                            sm = csg.eval_guards(x_trial, xc_tr, cont_chain->signals(), t_loc,
                                                 cont_rt.regions, cont_rt.cmp_states, xdot_tr_ptr)[j_win];
                            return true;
                        },
                        [&](events::BracketEnd) {},
                        [&](const events::Bracket& b) {
                            return (b.tb - b.ta) <= ctrl_t_tol;
                        });
                    Real dt_land = (br.sb_raw != br.sa_raw)
                        ? (br.ta - t - br.sa_raw * (br.tb - br.ta) / (br.sb_raw - br.sa_raw))
                        : (br.tb - t);
                    dt_land = std::clamp(dt_land, std::max(Real{0}, br.ta - t),
                                         std::max(h_min, br.tb - t));
                    if (dt_land <= h_min && t < opts.t_end) {
                        dt_land = std::min(std::max(br.tb - t, h_min), opts.t_end - t);
                    }
                    const Real t_hook0 = t;
                    const Vector x_pre_land = x;
                    bool diode_first = false;
                    if (dt_land > Real{0}) {
                        x_trial = x;
                        bool land_ok = trap_solve(mask_step, t, dt_land, x_trial);
                        if (!land_ok || !x_trial.allFinite()) {
                            h = std::max(Real{0.5} * dt_land, h_min);
                            ++st.n_reject;
                            return step::Verdict::Reject;
                        }
                        // A diode that changes side inside [t, t + dt_land]
                        // commutates first: committing the landing here
                        // skipped its check and held it ON at -5e-4 A
                        // (sw at 1.9e8 V). Retake the step to the landing,
                        // then let the diode detection below locate it.
                        if (has_diodes) {
                            bool pn_ready = false;
                            for (Size d = 0; d < diodes.entries().size() && !diode_first; ++d) {
                                const Real s0 = detail_trbdf2::crossing_signal(diodes, d, x_sig);
                                const Real sl = detail_trbdf2::crossing_signal(diodes, d, x_trial);
                                if ((s0 > Real{0}) == (sl > Real{0})
                                    || std::abs(sl) <= detail_trbdf2::held_tolerance(diodes, d, x_trial)) {
                                    continue;
                                }
                                if (!nl_effective) {
                                    if (!pn_ready) { predicate_noise(x_trial, mask_step, hg); pn_ready = true; }
                                    if (std::abs(sl) <= pn_bound[d]) continue;
                                }
                                diode_first = true;
                            }
                        }
                        if (diode_first) {
                            // Shrink to the landing, then halve, until the diode
                            // detection sees the turn-off alone; at h_min commit the
                            // landing as before (no fall-through: the trap solves
                            // above have set the device step to dt_land).
                            const Real h_new = std::max(
                                h > dt_land * (Real{1} + Real{1e-9}) ? dt_land : Real{0.5} * dt_land,
                                h_min);
                            if (h_new < h) {
                                h = h_new;
                                ++st.n_reject;
                                return step::Verdict::Reject;
                            }
                            diode_first = false;
                        }
                    }
                    if (!diode_first) {
                    if (dt_land > Real{0}) {
                        history.update_from_state(x_trial, dt_land);
                        step_ctx.t = t + dt_land;
                        step_ctx.h = dt_land;
                        step_ctx.stage = pwl::TrBdf2Stage::Trapezoidal;
                        hs.commit(x_trial, dt_land, pwl::TrBdf2Stage::Trapezoidal);
                        x = x_trial;
                        if (cm_on) [[unlikely]] island_cm(x, mask_step, dt_land);
                        x_sig = x;
                        t += dt_land;
                        drop_superseded_event_sample(t);
                        push_time(t, "ctrl-landing");
                        result.states.push_back(x);
                        result.event_iteration_count.push_back(0);
                        result.record_switch_state(mask_step);
                        device_state_once(t, x);
                        if (hooks) hooks->accepted(t_hook0, t, x, mask_step);
                        if (lt) lt->accept_step(t_hook0, t, x, mask_step, nullptr, 0.5, 0, 0.5);
                        if (structure.active()) reinit.note(mask_step);
                    }
                    std::vector<Real> dyp_dt(csg.n_probes(), Real{0});
                    if (!dyp_dt.empty()) {
                        const Vector& x_ref = (dt_land > Real{0}) ? x : x_1;
                        const Vector& x_base = (dt_land > Real{0}) ? x_pre_land : x;
                        const Real dt_ref = (dt_land > Real{0}) ? dt_land : h;
                        if (dt_ref > Real{0}) {
                            for (Size pj = 0; pj < csg.n_probes(); ++pj) {
                                const Index idx = csg.probes[pj].mna_idx;
                                if (idx >= 0 && idx < x_ref.size() && idx < x_base.size()) {
                                    dyp_dt[pj] = (x_ref[idx] - x_base[idx]) / dt_ref;
                                }
                            }
                        }
                    }
                    const auto& gd_win = gdescs[j_win];
                    csg.apply_guard_transition(
                        gd_win, x, cont_rt.xc_n, cont_chain->signals(), t,
                        cont_rt.regions, cont_rt.cmp_states,
                        dyp_dt.empty() ? nullptr : dyp_dt.data(), &cont_rt.xdot_n);
                    const int skip_pwa = (gd_win.kind == blockchain::ContinuousSubgraph::GuardDescriptor::Kind::Pwa)
                        ? gd_win.owner_idx : -1;
                    csg.settle_modes(
                        x, cont_rt.xc_n, cont_chain->signals(), t,
                        cont_rt.regions, cont_rt.cmp_states,
                        /*settle_comparators=*/false, Real{1e-12}, skip_pwa);
                    cont_rt.refresh_derivatives(x, cont_chain->signals(), t, false);
                    cont_chain->sync_continuous_signals(t, cont_rt.cont_vals, /*record=*/true);
                    SwitchStateMask new_gates = mask_at(t);
                    if (!(new_gates == mask_step)) {
                        gates_decided = new_gates;
                        x_mask = new_gates;
                        x_mask_known = true;
                        if (has_diodes) {
                            (void)events::settle(opts.max_event_iterations, [&](Size) {
                                gates_decided = mask_at(t);   // the bits the last round decided
                                require_probe(probe_solve(gates_decided, t, h_probe_floor, x_trial),
                                              "a continuous comparator event,", t);
                                const bool f2 = decide_diodes(x_trial, gates_decided, last_probe_dt);
                                x_sig = x_trial;
                                return f2 ? events::Round::Flipped : events::Round::Settled;
                            });
                            x_mask = gates_decided;
                        }
                        sdirk_event = true;
                        sdirk_left = std::max(sdirk_left, n_sdirk_diode > 0 ? n_sdirk_diode : Size{1});
                        ++st.n_gate_events;
                        last_edge_t = t;
                    } else {
                        x_mask = mask_step;
                        x_mask_known = true;
                        sdirk_left = std::max<Size>(sdirk_left, 1);
                    }
                    cont_last_fire_t = t;
                    cont_last_fire_name = gdescs[j_win].name;
                    ++st.n_accept;
                    commutated = true;
                    return step::Verdict::Accept;
                    }   // !diode_first
                }
            }
            // shortcut: no crossing is located inside the re-initialisation
            // step (its landing would be a trapezoidal sub-step across the
            // impulse); a diode left on its forbidden side is re-decided at
            // the start of the next step (the held-diode path). Upgrade by
            // landing with an SDIRK sub-step.
            // So a re-initialisation step must not overrun a crossing: an
            // ideal rectifier diode turned on at 24.38 us took a 1 us reinit
            // step past its 25.01 us turn-off and ended at -7 A, then turned
            // off there (V_out 0.066 V low for the rest of the run, at every
            // rtol). A diode on its forbidden side at the step's end: retake
            // it shorter, until it ends before the crossing or h is h_lo.
            // Only a side change inside the step (allowed at x_sig), past the
            // detector's own bounds: shrinking cures nothing else.
            if (has_diodes && reinit_step && h > h_lo * Real{1.0001}) {
                bool overrun = false;
                if (!nl_effective) predicate_noise(x_1, mask_step, hg);
                for (Size d = 0; d < diodes.entries().size() && !overrun; ++d) {
                    const Real s1 =
                        detail_trbdf2::crossing_signal(diodes, d, x_1);
                    overrun = detail_trbdf2::forbidden(diodes, d, s1)
                        && !detail_trbdf2::forbidden(diodes, d,
                               detail_trbdf2::crossing_signal(diodes, d, x_sig))
                        && std::abs(s1)
                               > detail_trbdf2::held_tolerance(diodes, d, x_1)
                        && (nl_effective || std::abs(s1) > pn_bound[d]);
                }
                if (overrun) {
                    h = std::max(h * Real{0.1}, h_lo);
                    ++st.n_reject;
                    return step::Verdict::Reject;
                }
            }
            if (has_diodes && !reinit_step) {
                Real t_star = opts.t_end + span;   // earliest
                Size cross_idx = Size(-1);
                bool held_found = false;
                Real hid_th = Real{1};   // earliest jumped forward window's peak, in units of h
                if (t != hw_t1) { hw_t0 = hw_t1; hw_s0.swap(hw_s1); hw_t1 = t; }
                hw_s1.resize(diodes.entries().size());
                // The step's own round-off bound on each diode's signal
                // (as decide_diodes): with a bus floating on a 1 MΩ tie
                // the common mode carries ~1e-4 V of noise even at a
                // 1 µs step (2C/h = 940 S), and V_th = 0 diodes to ground
                // riding a zero crossing were decided by it (9 of 20
                // fuzzed runs ground to max_steps without this gate).
                // A crossing counts when the far side is outside the
                // bound, or the near side is (read on the committed x):
                // the diode then ends within noise of its threshold after
                // a clear swing. A gate on the far side alone held a V_th = 0.7 turn-on
                // (swing from reverse bias to 0.0485 V past threshold,
                // bound ~0.05 V: a 1 mΩ bridge input held by g_off) and
                // re-decided it one step (60 µs) late, unlocalised, into
                // a 493 A spike. Taken once per step, only when some
                // signal changes side.
                std::vector<Real> nb1;
                bool nb_ready = false;
                auto noise_at = [&](Size d) -> Real {
                    if (!nb_ready) {
                        if (nl_effective) {
                            nb1.assign(diodes.entries().size(), Real{0});
                        } else {
                            predicate_noise(x_1, mask_step, hg);
                            nb1 = pn_bound;
                        }
                        nb_ready = true;
                    }
                    return nb1[d];
                };
                // The pre-crossing side is clear when the committed state
                // at t (a full step, not a tiny probe whose common mode
                // may be round-off) agrees with s0 in sign and is outside
                // the bound.
                auto near_side_clear = [&](Size d, Real s0) {
                    const Real sx =
                        detail_trbdf2::crossing_signal(diodes, d, x);
                    return (sx > Real{0}) == (s0 > Real{0})
                           && std::abs(sx) > noise_at(d);
                };
                // A diode that turns ON across a capacitor that stays in a loop with it (10 pF
                // across a flyback's secondary, 1 mOhm ON: tau 10 fs) dumps that capacitor: the
                // dump decays monotonically (exactly and by backward Euler), but the trapezoidal
                // stage (R -> -1) and the step's end (R down to -0.21) flip its sign, and against
                // a 0.87 A winding current that read as a turn-off, located 20 fs after the turn-on;
                // OFF, the winding recharged the 10 pF to V_th in 8 ps and the diode chattered
                // every ~10 ps until max_steps (dsed holds it ON). Such a diode (turned on within
                // the last 16 samples) is held ON while the backward-Euler step over h from the
                // same start keeps it ON clear of its tolerance (linear circuits; one extra solve,
                // taken only then). Not on ESDIRK43: there the forward converter's reset-winding
                // chatter is a different path (chatter breaks) and the hold made it grind sooner.
                Vector x_tw;
                int tw = 0;   // 0 not solved, 1 solved, -1 failed
                auto dump_holds = [&](Size d, Real s0, Real sg, Real s1) {
                    if constexpr (kE) return false;   // TR-BDF2's stages only (measured there)
                    const auto& e = diodes.entries()[d];
                    if (nl_effective || hs.any() || !e.is_on
                        || !(detail_trbdf2::forbidden(diodes, d, s0)
                             || detail_trbdf2::forbidden(diodes, d, sg)
                             || detail_trbdf2::forbidden(diodes, d, s1))) {
                        return false;
                    }
                    const auto& ev = result.commutation_events;
                    const auto& ts = result.times;
                    if (ts.size() < 2) return false;
                    const Real t_recent = ts[ts.size() > 16 ? ts.size() - 16 : 0];
                    bool recent = false;
                    // From the stamped-mask record when there is one: an event records only the
                    // diode that triggered it, so of two bridge diodes turned on together one had
                    // no event, was not held, and its dump-ringing turn-off took the other with it
                    // (a capped bridge lost its whole half-cycle conduction on 22 of 61 ulp draws).
                    const Size nb = result.switch_state_stride;
                    const bool rec = result.has_switch_states && nb > 0
                                     && result.switch_state_bits.size() == ts.size() * nb;
                    for (Size k = ts.size() > 16 ? ts.size() - 16 : 0; rec && k < ts.size(); ++k) {
                        if (!((result.switch_state_bits[k * nb + e.switch_idx / 8]
                               >> (e.switch_idx % 8)) & 1u)) {
                            recent = true;
                            break;
                        }
                    }
                    for (std::size_t k = ev.size();
                         !rec && k-- > 0 && ev[k].t_estimated >= t_recent;) {
                        if (ev[k].branch_id == e.branch_id) {
                            recent = ev[k].new_state;
                            break;
                        }
                    }
                    if (!recent) return false;
                    // Only a turn-on that closes a loop of capacitors, voltage sources and ON
                    // switching elements (a dump): a full-bridge LLC's rectifier diode turns on
                    // in series with a winding (no dump), and holding it moved that run's output
                    // 102.360 -> 102.314 V, away from rtol 1e-6's 102.357 V.
                    cap_loop(mask_step);
                    if (!cl_on[d]) return false;
                    // A signal falling through the step about linearly (s0 > sg > s1, at most half
                    // way from the chord to a drop completed by the stage) is the current's own
                    // zero: a light-load bridge pair's recharge ending at the source peak was held
                    // 3.6 us past it by a step that straddled the peak (its backward-Euler slope
                    // still forward) and v_C read 0.11 mV low at R 1e6. Measured share of the drop
                    // by the stage (s0 - sg) / (s0 - s1): that zero 0.58 at g 0.586 (linear); a dump
                    // 0.89 .. 0.95 (10 pF flyback, 370 pF capped bridge: decayed before the stage).
                    if (s0 > sg && sg > s1
                        && s0 - sg <= Real{0.5} * (Real{1} + h_pt / h) * (s0 - s1)) {
                        return false;
                    }
                    if (tw == 0) tw = be_probe_step(mask_step, t, h, x_tw) ? 1 : -1;
                    if (tw < 0) return false;
                    const Real sw = detail_trbdf2::crossing_signal(diodes, d, x_tw);
                    return !detail_trbdf2::forbidden(diodes, d, sw)
                        && std::abs(sw) > detail_trbdf2::held_tolerance(diodes, d, x_tw);
                };
                // An OFF partner e of OFF diode d in series across a floating island (d's anode on
                // it, e's cathode, the other ends outside, or the reverse) with the pair's sum
                // reverse at t and forward past both tolerances at t + h (pair_e below, located
                // on that sum). Islands found once per step, only when asked.
                std::vector<events::Island> isl_pf;
                bool isl_pf_ready = false;
                // the forward pair's sums and their band (island_pair_forward); late_d[d]: d's crossing
                // is a pair_late one, located on the sum's exit from that band
                Real pl_s0 = Real{0}, pl_sg = Real{0}, pl_s1 = Real{0}, pl_band = Real{0};
                std::vector<char> late_d;
                // late: the sum may start forward inside its round-off band (sum of both tolerances):
                // at dt = 0.3 us (R 1e5) a step ended with the sum at +7.2e-7 V against a band of
                // 2.0e-6 V, so it was not past the band there and not reverse at the next start, and
                // every negative half-cycle's recharge was missed (4 of 8)
                auto island_pair_forward = [&](Size d, bool late) -> bool {
                    if (nl_effective || opts.mode_selection == 2) return false;
                    if (!isl_pf_ready) {
                        isl_pf = events::find_islands(graph, pool, mask_step, Real{1e-6});
                        isl_pf_ready = true;
                    }
                    if (isl_pf.empty()) return false;
                    auto in_isl = [&](Index n) -> int {
                        for (std::size_t k = 0; k < isl_pf.size(); ++k)
                            if (n >= 0 && isl_pf[k].in[static_cast<std::size_t>(n)]) return int(k) + 1;
                        return 0;
                    };
                    const auto& ents = diodes.entries();
                    const int ia = in_isl(ents[d].from), ik = in_isl(ents[d].to);
                    if ((ia == 0) == (ik == 0)) return false;
                    const int id = ia != 0 ? ia : ik;
                    for (Size e = 0; e < ents.size(); ++e) {
                        if (e == d || ents[e].is_on) continue;
                        const int ea = in_isl(ents[e].from), ek = in_isl(ents[e].to);
                        if (!(ia != 0 ? (ea == 0 && ek == id) : (ek == 0 && ea == id))) continue;
                        const Real s0p = detail_trbdf2::crossing_signal(diodes, d, x_sig)
                                       + detail_trbdf2::crossing_signal(diodes, e, x_sig);
                        const Real s1p = detail_trbdf2::crossing_signal(diodes, d, x_1)
                                       + detail_trbdf2::crossing_signal(diodes, e, x_1);
                        const Real band = detail_trbdf2::held_tolerance(diodes, d, x_1)
                                        + detail_trbdf2::held_tolerance(diodes, e, x_1);
                        if (s0p <= (late ? band : Real{0}) && s1p > band) {
                            pl_band = band;
                            pl_s0 = s0p;
                            pl_s1 = s1p;
                            pl_sg = detail_trbdf2::crossing_signal(diodes, d, x_g)
                                  + detail_trbdf2::crossing_signal(diodes, e, x_g);
                            return true;
                        }
                    }
                    return false;
                };
                for (Size d = 0; d < diodes.entries().size(); ++d) {
                    // s0 from the state the bits were DECIDED on (see
                    // x_sig above), not from the committed x.
                    const Real s0 = detail_trbdf2::crossing_signal(
                        diodes, d, x_sig);
                    const Real sg = detail_trbdf2::crossing_signal(
                        diodes, d, x_g);
                    const Real s1 = detail_trbdf2::crossing_signal(
                        diodes, d, x_1);
                    hw_s1[d] = s0;
                    if (dump_holds(d, s0, sg, s1)) continue;
                    // A crossing exists if the signal changes sign
                    // anywhere among (t, t+γh, t+h) and leaves the
                    // noise floor: an ON bridge diode
                    // carrying g_off-scale leakage (-1.6e-7 A) was
                    // re-landed on every step of a floating-rail
                    // bridge, 318k steps for 40 ms.
                    const Real tol_d = detail_trbdf2::held_tolerance(
                        diodes, d, x_1);
                    // a diode in the edge's layer (see edge_layer)
                    // (only a step that ends inside it: a longer one is tested)
                    if (t + h <= edge_layer_t1 && edge_layer[d] != 0
                        && (edge_layer[d] == 2) == diodes.entries()[d].is_on) {
                        continue;
                    }
                    // An OFF diode of a series pair across a floating island (a bridge's diagonal
                    // onto C) that ends the step forward past its round-off tolerance, with the
                    // pair's sum forward too: each diode reads half the pair's overdrive plus the
                    // island's common mode, under the step's noise bound (1.2 / 2.1 mV against
                    // 2.5 mV at R 3e5; 10 mF / 1e4 ended a step +6 mV forward and took no
                    // recharge). The sum is free of the common mode: the crossing is located on it.
                    // Also when d alone read forward first, inside its noise bound (pair_late):
                    // the bound grows as h shrinks (2C/h in |J||x|), the island's common mode
                    // does not move, so at small steps d crosses alone with the sum still reverse
                    // and the sum crosses steps later with d's own s0 already forward. Measured at
                    // dt = 1 us, 1 mF / 1e6: D1 +0.21 mV at its own crossing (sum -1.37 mV), the
                    // sum's crossing 5 us later with D1 at +1.44 mV, D4 at -1.58 mV throughout;
                    // neither was taken and the pair stayed OFF 5.6 mV forward: 0 of 8 recharges.
                    // (Where d's end is past its bound the old paths re-decided at t on d's own
                    // reading; pair_late lands on the sum there too: 1e5 at dt 10 us, turn-on
                    // 14.957099 -> 14.957090 ms, dsed 14.955354; review 2026-12-28.)
                    const bool pair_late = !diodes.entries()[d].is_on && !(s0 < Real{0})
                        && s1 > tol_d && island_pair_forward(d, true) && s0 <= noise_at(d);
                    const bool pair_cross = pair_late || (!diodes.entries()[d].is_on
                        && s0 < Real{0} && s1 > tol_d && island_pair_forward(d, false));
                    const bool crossed = pair_cross || (
                        ((s0 > Real{0}) != (s1 > Real{0})
                         || (s0 > Real{0}) != (sg > Real{0}))
                        && std::max({std::abs(s0), std::abs(sg),
                                     std::abs(s1)}) > tol_d
                        && (std::max(
                                (s0 > Real{0}) != (s1 > Real{0})
                                    ? std::abs(s1) : Real{0},
                                (s0 > Real{0}) != (sg > Real{0})
                                    ? std::abs(sg) : Real{0})
                                > noise_at(d)
                            || near_side_clear(d, s0))
                        // 'lcp': a start on the forbidden side within its own noise that
                        // ends the step on the allowed side is not an event. The site's LCP
                        // keeps the bits (the reading is round-off), the retake at the same
                        // t reads the same signals, and the chatter guard gave up: a V_f =
                        // 0.7 bridge's OFF diode 1.6e-5 s after its pair's turn-off read
                        // +3.5e-6 V against a noise bound of 3.8e-4 V (mask_cycles 1 on 1 of
                        // 17 ulp draws of C; every Linux / Windows CI job). The default
                        // settle is left as it was (its 19 chatter breaks per run there
                        // are its pair turn-ons, outside this test).
                        && !(opts.mode_selection == 2
                             && detail_trbdf2::forbidden(diodes, d, s0)
                             && !detail_trbdf2::forbidden(diodes, d, sg)
                             && !detail_trbdf2::forbidden(diodes, d, s1)
                             && std::abs(s0) <= noise_at(d))
                        // ESDIRK43: the stage-only crossing its re-step ruled out (below)
                        && !(kE && t == ed_nox_t && h == ed_nox_h && d < ed_nox.size()
                             && ed_nox[d] != 0 && (s0 > Real{0}) == (s1 > Real{0})));
                    // A diode on its forbidden side at the step's START, clear of noise on
                    // the committed state, is held at t whatever its end reads: a sign
                    // change back to the allowed side is not a crossing to locate (located,
                    // its zero lands where the diode turns back and the commutation it owed
                    // at t is lost). A V_f = 0.7 bridge at R = 1e5: a pair forward by
                    // +3.6 / +4.0 mV at a step start (the cascades before it held each
                    // diode on its own common-mode reading), past the peak at the step's
                    // end, was located at its turn-back and never turned on: 5 of 10
                    // recharges, v_C 9.9 mV low (docs/known-limitations.md, the rest).
                    // (The default settle only: 'lcp' poses its site on the probe and keeps
                    // the bits there, mask_cycles 1-5 on the bridges of test_mode_trbdf2.)
                    if (crossed && !pair_late && opts.mode_selection != 2
                        && !diodes.entries()[d].is_on
                        && detail_trbdf2::forbidden(diodes, d, s0)
                        && std::abs(s0) > tol_d && near_side_clear(d, s0)
                        && !(t == land_noise_t && d < held_ruled_out.size()
                             && held_ruled_out[d])
                        && [&] {   // another OFF diode forward too: the island's common mode
                               // reads with opposite signs on a series pair, so one forward
                               // diode alone (+2 mV .. +0.23 V just after a pair's turn-off)
                               // is that error; held, it stayed ON alone 0.8 ms and the next
                               // recharge came 34 us late and ended 1 mV short
                               const auto& ents = diodes.entries();
                               for (Size e = 0; e < ents.size(); ++e) {
                                   if (e == d || ents[e].is_on) continue;
                                   const Real se0 = detail_trbdf2::crossing_signal(diodes, e, x_sig);
                                   if (detail_trbdf2::forbidden(diodes, e, se0)
                                       && std::abs(se0) > detail_trbdf2::held_tolerance(diodes, e, x_sig)
                                       && std::abs(se0) > noise_at(e)) return true;
                               }
                               return false;
                           }()) {
                        held_found = true;
                        if (t < t_star) {
                            t_star = t;
                            cross_idx = d;
                        }
                        continue;
                    }
                    // An OFF diode reverse at t and t + h whose signal's parabola through t,
                    // t + h_pt and t + h peaks forward inside the step: the step jumped a forward
                    // window, or saw it at its stage only (a light-load bridge's recharge near the
                    // source peak, 52 us wide at R 3e5 / 1 mF, stepped at 100 us: 8 of 10 taken).
                    // (not over ESDIRK43's stage-only crossing: its own re-step handles those, and a
                    // retake there moved an active-clamp forward's D_fw duty away from dsed and broke
                    // the bridge's charge balance by 17 % on one ulp draw)
                    if (const Real g = h_pt / h; !(kE && crossed) && !diodes.entries()[d].is_on
                        && s0 < Real{0} && s1 < Real{0} && g > Real{0} && g < Real{1}
                        // necessary for a forward peak, no division: the parabola rises above
                        // its chord by at most (sg's excess) / (4 g (1 - g)), and the chord stays
                        // below max(s0, s1); ordinary OFF diodes fail it here
                        && (sg - s0) - g * (s1 - s0)
                               > Real{4} * g * (Real{1} - g) * std::min(-s0, -s1)) {
                        const Real qa = ((sg - s0) - g * (s1 - s0)) / (g * (g - Real{1}));
                        const Real qb = (s1 - s0) - qa;
                        const Real th = -qb / (Real{2} * qa);
                        // The parabola must also reproduce the previous step's start (at least g h
                        // back) to within the window's height plus a quarter of the signal: three
                        // points of a fast mode's decay fit one too (a DCM buck's switch node,
                        // -22.6 / -5.35 / -5.39 V over 1.1 us, read a 2 V peak after a 34 ns step:
                        // the OFF-switch twin moved); a bridge diode's own reading carries the
                        // island's common mode, which missed the fit by up to 9 mV under a 6 mV peak.
                        const Real pk = s0 - qb * qb / (Real{4} * qa);
                        const Real tp = (hw_t0 - t) / h;
                        if (qa < Real{0} && th > Real{0} && th < hid_th && pk > tol_d
                            && hw_t0 < t && tp <= -g && d < hw_s0.size()
                            && std::abs(s0 + tp * (qb + qa * tp) - hw_s0[d])
                                   <= pk + Real{0.25} * std::max({std::abs(s0), std::abs(s1),
                                                                  std::abs(hw_s0[d])})) {
                            hid_th = th;
                        }
                    }
                    if (!crossed) {
                        // No sign change, but the diode may sit on the
                        // FORBIDDEN side from the start of the step to
                        // its end (a cascade that did not settle, or
                        // a chatter guard that gave up): a sign test
                        // can never see that, and it stayed so for the
                        // rest of a half-cycle — measured as a bridge
                        // diode held OFF while forward-biased by 45 V.
                        // Re-decide the bits here, at t, unless the
                        // violation is numerical noise (a V_th = 0
                        // diode riding its zero-current boundary).
                        // (not one the cascade at this t already ruled out: see there)
                        if (detail_trbdf2::forbidden(diodes, d, s0)
                            && detail_trbdf2::forbidden(diodes, d, s1)
                            && std::max(std::abs(s0), std::abs(s1))
                                   > tol_d
                            && std::abs(s1) > noise_at(d)
                            && !(t == land_noise_t && d < held_ruled_out.size()
                                 && held_ruled_out[d])) {
                            held_found = true;
                            if (t < t_star) {
                                t_star = t;
                                cross_idx = d;
                            }
                        }
                        continue;
                    }
                    // Linear first estimate against the earlier of
                    // the two sub-intervals that crosses.
                    Real ta = t, sa = s0, tb = t + h, sb = s1;
                    if (pair_late) {   // on the pair's sum past its band (d's own is forward at both ends)
                        if (late_d.size() != diodes.entries().size())
                            late_d.assign(diodes.entries().size(), 0);
                        late_d[d] = 1;
                        sa = pl_s0 - pl_band;
                        sb = pl_s1 - pl_band;
                        if (pl_sg > pl_band) {
                            tb = t + h_pt;
                            sb = pl_sg - pl_band;
                        }
                    } else if ((s0 > Real{0}) != (sg > Real{0})) {
                        tb = t + h_pt;
                        sb = sg;
                    }
                    const Real est =
                        (std::abs(sb - sa) > Real{0})
                            ? ta - sa * (tb - ta) / (sb - sa)
                            : tb;
                    if (est < t_star) {
                        t_star = est;
                        cross_idx = d;
                    }
                }
                // A jumped forward window (see the scan): retake the step to end at its peak,
                // where the diode reads forward and the crossing is located as any other. Once
                // per t: a parabola that overshot the retake reads its end reverse and moves on.
                // (also over a crossing seen at the stage only, both ends reverse: located on one
                // bridge diode's own zero there, the pair's sum read +0.41 mV and stayed OFF)
                if ((cross_idx == Size(-1)
                     || (!held_found && !diodes.entries()[cross_idx].is_on
                         && detail_trbdf2::crossing_signal(diodes, cross_idx, x_1) < Real{0}))
                    && hid_th < Real{1} && t != hidden_window_t && hid_th * h > h_lo ) {
                    hidden_window_t = t;
                    ++st.n_hidden_windows;
                    ++st.n_reject;
                    h = hid_th * h;
                    return step::Verdict::Reject;
                }
                if (cross_idx != Size(-1)) {
                    // Conditioning floor for localization solves:
                    // a trap at dt below this has g_eq = 2C/dt in
                    // the 1e20 range and poisons whatever it
                    // touches (the existing engine's
                    // substep_min_dt exists for the same reason).
                    const Real dt_floor =
                        std::max(h_min, h * Real{1e-4});
                    // A turn-off whose zero is within that floor while the diode still
                    // conducts at x past the spike bound: flipped here, at t, its right limit
                    // drove the current left through g_off (the single-tie DCM flyback: 5.4e-6 A,
                    // 1.3e-10 s before its zero, a 5374 V row). Located instead (the floor
                    // landing after the Illinois search below). Linear circuits, as that landing;
                    // TR-BDF2 only: on ESDIRK43 the row at t stays the flip's (its floating
                    // island's common mode is corrected there; located, the two-tie flyback's
                    // landing row read sec_gnd 14.7 V off dsed on 12 of 16 ulp draws).
                    const bool floor_turn_off = [&] {
                        if constexpr (kE) return false;
                        const auto& ce = diodes.entries()[cross_idx];
                        if (!ce.is_on || !(ce.g_off > Real{0}) || nl_effective) return false;
                        const Real sx = detail_trbdf2::crossing_signal(diodes, cross_idx, x);
                        const Real spike = sx * ce.g_on / ce.g_off;
                        return sx > Real{0}
                            && spike > atol_v(ce.from, ce.to) + opts.rtol * x.cwiseAbs().maxCoeff()
                            && !(sx <= noise_at(cross_idx)
                                 && spike <= x.head(graph.num_nodes()).cwiseAbs().maxCoeff());
                    }();
                    if (t_star - t < dt_floor && !floor_turn_off) {
                        if (sens.on()) [[unlikely]] {
                            // carried as an event at t from the committed
                            // state, this was 3.6e-4 off a Radau truth on a
                            // sine-fed rectifier at rtol 1e-10 (7.6e-5 at
                            // 1e-12): refused until that bias is traced
                            sens.refuse_step(t, "met by a diode crossing within the "
                                             "conditioning floor of its start (flipped "
                                             "by probes at t, not landed)");
                        }
                        // Chatter-safe path: the crossing is
                        // within tolerance of the point we are
                        // already AT — flip the bits HERE with a
                        // zero-time cascade (probe solves only,
                        // nothing committed) instead of committing
                        // a femtosecond-scale trap step. Found at
                        // rtol=1e-6 on the flyback: the DCM-
                        // boundary ring produced 130 extra events
                        // whose fs-scale landings corrupted the
                        // charge bookkeeping by 60 mV.
                        if (t == chatter_t) {
                            ++chatter_n;
                        } else {
                            chatter_t = t;
                            chatter_n = 1;
                        }
                        if (held_found && t != held_redecide_t) {
                            held_redecide_t = t;
                            ++st.n_held_diode_redecided;
                        }
                        if (chatter_n <= Size{3}) {
                            // The cascade decides at t; the crossing is up
                            // to dt_floor later. When the probe at t still
                            // reads the pre-crossing side (a turn-off whose
                            // current is +2e-7 A at t and zero 2.4e-13 s
                            // later), decide on a probe dt_floor long, the
                            // post-crossing side, as a landing does. If that
                            // changes no bit either, nothing commutated here:
                            // no event is recorded (an OFF diode cannot "turn
                            // off"). The SEPIC re-took such a step three
                            // times, then guessed the bits from its end.
                            const std::vector<bool> bits0 =
                                diodes.snapshot_on_bits();
                            const Vector x_sig0 = x_sig;
                            // 'lcp': the instant's gates, as the step-boundary site's
                            const Real t_sel_g = opts.mode_selection == 2 ? t + Real{0.5} * h_min : t;
                            bool settled = false;
                            Size flips = 0;
                            for (const Real h_first : {h_probe_floor, dt_floor}) {
                                // 'lcp': no round flips, so only the dt_floor
                                // probe (the one the site is posed on) is read
                                if (opts.mode_selection == 2 && h_first != dt_floor) continue;
                                Size flips_iter = 0;
                                run_cascade(t, t_sel_g, h_first, h_probe_floor,
                                            "a diode event,", true,
                                            gates_decided, settled, flips_iter);
                                flips += flips_iter;
                                if (diodes.snapshot_on_bits() != bits0) {
                                    break;
                                }
                            }
                            if (mode_site(t, t_sel_g, bits0, settled, h,
                                          gates_decided, flips)) {
                                x_sig = x_trial;
                            }
                            if (diodes.snapshot_on_bits() != bits0) {
                                result.commutation_events.push_back(
                                    {t,
                                     diodes.entries()[cross_idx]
                                         .branch_id,
                                     diodes.entries()[cross_idx]
                                         .is_on});
                                ++st.n_diode_events;
                                project_diode_entry(gates_decided);
                                record_right_limit(gates_decided, x_sig, true);
                                sdirk_event = sdirk_off_lin
                                    && turned_off(bits0);
                                sdirk_left = n_sdirk_diode;
                                record_post_event();
                                restart_size_after_diode_event(cross_idx);
                                commutated = true;
                            } else {
                                // Nothing flipped: no event, no restart.
                                // Retake the step at the same h; the
                                // chatter guard below bounds the retries.
                                // The bits did not change, so neither does
                                // the state they were decided on: x_sig as
                                // before these probes (a probe of a
                                // g_off-held node is round-off). That is x
                                // unless an earlier cascade at this t (a
                                // gate edge) decided the bits on its probe;
                                // x itself was solved under the bits before
                                // that cascade (see x_sig above).
                                x_sig = x_sig0;
                                // A held diode whose forbidden start the landing at this t
                                // held inside ITS round-off bound (a short step's, wider
                                // than this step's), and that the cascade here does not
                                // flip either, is not a commutation at t: the step is
                                // retaken with it ruled out, so a crossing later in the
                                // step is located. A V_f = 0.7 floating bridge's series
                                // pair: the ESDIRK43 landing on D1's own zero put the
                                // island's g_off common mode 0.019 V off (D1 +2.9e-3 V, D4
                                // -1.6e-2 V; landing bound above both, this step's
                                // 4.1e-4 V); the guard gave up and decided both ON from the
                                // step's end, 1.6e-6 s before the pair's crossing, then
                                // OFF 2e-9 s later and ON again 5e-6 s after that.
                                const Real sc0 = detail_trbdf2::crossing_signal(diodes, cross_idx, x_sig);
                                // The two diodes of a series pair across the island read its
                                // common-mode error with opposite signs, so their sum is free
                                // of it: ruled out only with a partner that turns forward
                                // inside this step and whose sum with the held reading is on
                                // the reverse side past this step's bound, and whose far side
                                // is past the landing's bound, so its crossing can be located
                                // and decided (1.24 V there against 0.11 V; at a 1 mV pair
                                // overdrive 2.4e-5 V against 8.1e-5 V: left to the guard, which
                                // turns the pair on from the step's end).
                                ruled_at_event.resize(diodes.entries().size(), Size(-1));
                                const bool pair_reverse = [&] {
                                    const auto& ents = diodes.entries();
                                    if (ents[cross_idx].is_on) return false;
                                    for (Size e = 0; e < ents.size(); ++e) {
                                        if (e == cross_idx || ents[e].is_on) continue;
                                        const Real se0 = detail_trbdf2::crossing_signal(diodes, e, x_sig);
                                        const Real se1 = detail_trbdf2::crossing_signal(diodes, e, x_1);
                                        if (!detail_trbdf2::forbidden(diodes, e, se0)
                                            && detail_trbdf2::forbidden(diodes, e, se1)
                                            && e < land_noise.size() && std::abs(se1) > land_noise[e]
                                            && sc0 + se0 < -noise_at(cross_idx)) {
                                            return true;
                                        }
                                    }
                                    return false;
                                }();
                                // Once per diode between two commutations: a second landing
                                // that holds it again is left to the guard.
                                if (held_found && t == land_noise_t && cross_idx < land_noise.size()
                                    && ruled_at_event[cross_idx] != st.n_diode_events && pair_reverse
                                    && std::abs(sc0) <= land_noise[cross_idx]
                                    && std::abs(detail_trbdf2::crossing_signal(diodes, cross_idx, x))
                                           <= land_noise[cross_idx]) {
                                    held_ruled_out.resize(diodes.entries().size(), false);
                                    held_ruled_out[cross_idx] = true;
                                    ruled_at_event[cross_idx] = st.n_diode_events;
                                    --chatter_n;   // a retake with less to decide, not a retry
                                }
                                // (Accepting it instead moved the SEPIC's
                                // V_out by 7.5e-5 V; localising it inside
                                // the step landed a V_th = 0 bridge diode
                                // riding its boundary every 1.6e-12 s.)
                                commutated = true;
                            }
                        }
                        else {
                            // Guard exhausted. Take a SHORT step with
                            // the bits as they are, not the h the
                            // controller had: the bits are a guess
                            // here, and the step they are guessed for
                            // is how long the guess integrates. A
                            // V_th = 0 bridge diode ping-ponging at a
                            // zero-current turn-on was carried OFF over
                            // a full 100 µs step and turned on 1.93 V
                            // forward-biased (18.9 A into 0.1 ohm,
                            // against a 7.9 A peak on the fixed
                            // engine). The retry at the same t finds
                            // the guard still exhausted and accepts
                            // (once per t: shrinking again on every
                            // retry would walk h down to h_min).
                            // Decide once from the END of the step,
                            // as the fixed-step engine does. The
                            // probes pin the line inductor's current
                            // at its g_off-scale -1e-7 A, so a bridge
                            // diode forward-biased by 47 V probed
                            // OFF again at every t (all-OFF bits, a
                            // 1 ps L*g_off mode, h stuck at h_min);
                            // the step's own end state, h of real
                            // time later, turns it ON for good.
                            chatter_exhaust_t = t;
                            if (chatter_x1_t != t) {
                                chatter_x1_t = t;
                                ++st.n_chatter_breaks;   // once per t
                                // trbdf2's mask cycle: the mode re-decided 3x at one t
                                if (mode_ports) ++mode_rep.mask_cycles;
                                (void)noise_at(0);   // fills nb1
                                if (diodes.update_from_state(x_1, nb1)) {
                                    // The next step's signals start at t: a
                                    // probe there under the bits just taken,
                                    // not x_1, h later (reviewer on #18).
                                    const SwitchStateMask m_br = mask_at(t);
                                    x_trial = x;
                                    bool p_ok = false;
                                    try {
                                        p_ok = probe_solve(m_br, t, h_probe_floor,
                                                           x_trial);
                                    } catch (const std::runtime_error& e) {
                                        if (!is_singular_error(e)) throw;
                                    }
                                    // A probe reading a diode on the side its
                                    // new bit forbids (the -1e-7 A g_off-pinned
                                    // inductor above) would re-arm the guard: x_1.
                                    bool p_fits = p_ok && x_trial.allFinite();
                                    for (Size d = 0; p_fits && d < diodes.entries().size(); ++d) {
                                        const Real sp = detail_trbdf2::crossing_signal(
                                            diodes, d, x_trial);
                                        p_fits = !detail_trbdf2::forbidden(diodes, d, sp)
                                            || std::abs(sp) <= detail_trbdf2::held_tolerance(
                                                   diodes, d, x_trial);
                                    }
                                    x_sig = p_fits ? x_trial : x_1;
                                    // the bits changed at t: its right limit, from that probe
                                    // (no commutation record: the guard located nothing), only
                                    // where the step starts from it: a probe reading a diode on
                                    // its forbidden side (the step then starts from x_1) recorded
                                    // 1.2e11 V beside a continuing row at -3.5 kV; no row there
                                    if (p_fits && opts.edge_limits) {
                                        record_right_limit(m_br, x_trial, false);
                                    } else if (p_ok && opts.edge_limits) {
                                        ++result.n_right_limit_fallbacks;
                                    }
                                    return step::Verdict::Reject;
                                }
                            }
                            if (chatter_short_t != t) {
                                chatter_short_t = t;
                                h = std::max(h * Real{1e-2}, h_min);
                                ++st.n_reject;
                                return step::Verdict::Reject;
                            }
                        }
                        // Guard exhausted: fall through and ACCEPT
                        // the step with the bits as they are — the
                        // boundary rider stays put for this step
                        // and time moves forward.
                    } else {
                    // ---- Illinois localization on trial TRAP
                    //      solves from the COMMITTED state at t ----
                    // A turn-on of an OFF diode whose only return is an OFF series
                    // partner through a floating island (a bridge's diagonal pair onto
                    // C): each one's signal carries the island's g_off-set common mode
                    // with opposite signs, their sum is free of it. Located on its own
                    // signal, a V_f = 0.7 bridge at R = 1e5 landed where D3 read
                    // +1e-7 V and D2 -1.8e-4 V (the pair short of its zero), held both
                    // within noise, and the next 90 us step crossed the whole 90 us
                    // forward window: 7 of 10 recharges. Located on the sum and turned
                    // on as a pair at the landing (default settle, linear circuits).
                    const bool cross_late = cross_idx < late_d.size() && late_d[cross_idx] != 0;
                    Real loc_band = Real{0};
                    const Size pair_e = [&]() -> Size {
                        const auto ents = diodes.entries();
                        const auto& dc = ents[cross_idx];
                        if (dc.is_on || nl_effective || opts.mode_selection == 2) return Size(-1);
                        const auto isl = events::find_islands(graph, pool, mask_step, Real{1e-6});
                        if (isl.empty()) return Size(-1);
                        auto in_isl = [&](Index n) -> int {   // island id + 1, 0 outside
                            for (std::size_t k = 0; k < isl.size(); ++k)
                                if (n >= 0 && isl[k].in[static_cast<std::size_t>(n)]) return int(k) + 1;
                            return 0;
                        };
                        const int ia = in_isl(dc.from), ik = in_isl(dc.to);
                        if ((ia == 0) == (ik == 0)) return Size(-1);   // exactly one end on an island
                        const int id = ia != 0 ? ia : ik;
                        auto sum_at = [&](Size e, const Vector& xs) {
                            return detail_trbdf2::crossing_signal(diodes, cross_idx, xs)
                                 + detail_trbdf2::crossing_signal(diodes, e, xs);
                        };
                        Size best = Size(-1);
                        Real best_s = Real{0};
                        for (Size e = 0; e < ents.size(); ++e) {
                            const auto& de = ents[e];
                            if (e == cross_idx || de.is_on) continue;
                            // d's anode on the island: e's cathode on it (and the reverse), the other ends outside
                            const int ea = in_isl(de.from), ek = in_isl(de.to);
                            if (!(ia != 0 ? (ea == 0 && ek == id) : (ek == 0 && ea == id))) continue;
                            const Real s0p = sum_at(e, x_sig);
                            const Real sfp = std::max(sum_at(e, x_g), sum_at(e, x_1));
                            // the sum's noise is the round-off of forming it from node voltages
                            // (held_tolerance's 1e-8 of them): noise_at adds the island's
                            // common mode, which cancels in the sum (a 1.4 mV overdrive read
                            // under its 1.5 mV and the recharge was missed)
                            const Real band = detail_trbdf2::held_tolerance(diodes, cross_idx, x_1)
                                            + detail_trbdf2::held_tolerance(diodes, e, x_1);
                            if (!(s0p <= (cross_late ? band : Real{0})) || !(sfp > band))
                                continue;
                            if (best == Size(-1) || sfp > best_s) {
                                best = e;
                                best_s = sfp;
                                if (cross_late) loc_band = band;
                            }
                        }
                        return best;
                    }();
                    auto loc_signal = [&](const Vector& xs) {
                        const Real sd = detail_trbdf2::crossing_signal(diodes, cross_idx, xs);
                        return pair_e == Size(-1)
                            ? sd : sd + detail_trbdf2::crossing_signal(diodes, pair_e, xs) - loc_band;
                    };
                    Real ta = t;
                    Real sa = loc_signal(x_sig);
                    Real tb = t + h;
                    Real sb = loc_signal(x_1);
                    {
                        const Real sg = loc_signal(x_g);
                        if ((sa > Real{0}) != (sg > Real{0})) {
                            tb = t + h_pt;
                            sb = sg;
                        }
                    }
                    // A turn-off landed past its current zero leaves the
                    // overshoot current in the inductor with only g_off to
                    // go through: v = i/g_off. The time bracket alone
                    // (1e-4 h) let a DCM buck land 7.8 uA past the zero,
                    // and the run then recorded the L*g_off mode it
                    // excited (sw at 3854 V for 4e-13 s, a 24 V circuit).
                    // Bracket a turn-off until that voltage is within the
                    // run's voltage tolerance, or the bracket is h_min.
                    const auto& ce = diodes.entries()[cross_idx];
                    const bool turn_off = ce.is_on && ce.g_off > Real{0};
                    const Real v_tol =
                        atol_v(ce.from, ce.to) + opts.rtol * x.cwiseAbs().maxCoeff();
                    // Round-off floor: a signal within the solve's own noise
                    // cannot be bracketed further (it walked to h_min).
                    // The noise acceptance is capped by the spike it lets
                    // through: never above the circuit's own range max|x|.
                    const Real v_range = x.head(graph.num_nodes()).cwiseAbs().maxCoeff();
                    auto spike_ok = [&](Real s_post) {
                        const Real spike = std::abs(s_post) * ce.g_on / ce.g_off;
                        return !turn_off || spike <= v_tol
                            || (std::abs(s_post) <= noise_at(cross_idx)
                                && spike <= v_range);
                    };
                    // A turn-on landed past its threshold starts with the
                    // overshoot s across g_on: g_on*s on top of the circuit's
                    // current (a 400 pF LLC mid node at 5.6e9 V/s, landed
                    // 1.4 ps late by the 1e-4 h bracket of a 39 ns ESDIRK43
                    // step: 7.6 mV, a 7.6 A row where dsed reads 2.23 A).
                    // Bracket a turn-on until g_on*s is within the current
                    // tolerance atol + rtol*max|i| of the run's currents.
                    const Real i_tol = atol_i(ce.from, ce.to) + opts.rtol
                        * (x.size() > static_cast<Eigen::Index>(graph.num_nodes())
                               ? x.tail(x.size() - static_cast<Eigen::Index>(graph.num_nodes()))
                                     .cwiseAbs().maxCoeff()
                               : Real{0});
                    auto on_spike_ok = [&](Real s_post) {
                        return ce.is_on || !(ce.g_on > Real{0}) || !std::isfinite(ce.g_on)
                            || std::abs(s_post) * ce.g_on <= i_tol
                            || std::abs(s_post) <= noise_at(cross_idx);
                    };
                    Real sb_raw = sb;   // the unhalved signal at tb
                    Real sa_raw = sa;
                    // The STATE at ta = t is the committed x (the trials and
                    // the history start there), not x_sig, which may be a
                    // probe or a chatter-guard step end 40 us later: an
                    // interpolated landing from it put 5 mV on a 470 uF
                    // capacitor in 0.8 ps (-6.6 MA in its slot, the bus
                    // then -20 V in one step, a floating bridge +1.76 V).
                    Vector x_ta = x;
                    Vector x_tb = tb < t + h ? x_g : x_1;
                    if constexpr (kE) {
                        if (!sdirk) {   // the slots of x (committed) and of x_tb (its stage)
                            ed_ia.resize(entries.size());
                            for (Size i = 0; i < entries.size(); ++i) ed_ia[i] = entries[i].i_prev;
                            ed_slots(tb < t + h ? 0 : step::Esdirk43::n_stages - 1, h, ed_ib);
                        }
                    }
                    events::Bracket br{ta, sa, tb, sb, sa_raw, sb_raw, 0};
                    bool floor_stop = false;   // the secant fell inside the floor
                    auto loc_skip = [&](Real t_loc, const events::Bracket& b) {
                        if (t_loc - t <= dt_floor) {
                            floor_stop = true;
                            return true;
                        }
                        return (b.tb - b.ta) <= h_min;
                    };
                    auto loc_trial = [&](Real t_loc, Real& sm) {
                        (void)ed_stages; (void)ed_slots; (void)ed_it; (void)sdirk;   // captured outside kE (MSVC)
                        const Real dts = t_loc - t;
                        bool trial_ok = true;
                        try {
                            // A failed Newton trial leaves x_trial at
                            // its warm start: never read it.
                            // ESDIRK: the trial is a re-step of the
                            // method itself (a trapezoidal trial over an
                            // ESDIRK-sized bracket set the event 100x off)
                            if constexpr (kE) {
                                trial_ok = sdirk ? trap_solve(mask_step, t, dts, x_trial)
                                                 : ed_stages(mask_step, dts, x_trial, false);
                            } else {
                            trial_ok = trap_solve(mask_step, t, dts,
                                                  x_trial);
                            }
                        } catch (const std::runtime_error& e) {
                            // A singular trial (see probe_solve) is
                            // ill-conditioned like a non-finite one.
                            if (!is_singular_error(e)) throw;
                            trial_ok = false;
                        }
                        if (!trial_ok || !x_trial.allFinite()) {
                            // Ill-conditioned trial (tiny-dt trap
                            // on a near-singular mask): abandon
                            // refinement, land on the bracket end.
                            return false;
                        }
                        sm = loc_signal(x_trial);
                        if constexpr (kE) {
                            if (!sdirk) ed_slots(step::Esdirk43::n_stages - 1, dts, ed_it);
                        }
                        return true;
                    };
                    bool b_moved = false;   // x_tb is still the step's own stage state
                    auto loc_moved = [&](events::BracketEnd e) {
                            if (e == events::BracketEnd::B) b_moved = true;
                            (e == events::BracketEnd::A ? x_ta : x_tb) = x_trial;
                            (void)ed_ia; (void)ed_ib; (void)ed_it; (void)sdirk;   // captured outside kE (MSVC)
                            // the slots of the end that moved: its trial's stage 5
                            if constexpr (kE) {
                                if (!sdirk) (e == events::BracketEnd::A ? ed_ia : ed_ib) = ed_it;
                            }
                    };
                    auto loc_done = [&](const events::Bracket& b) {
                            return (b.tb - b.ta) < std::max(h_min,
                                                             Real{1e-4} * h)
                                && spike_ok(b.sb_raw) && on_spike_ok(b.sb_raw);
                    };
                    // ESDIRK43's x_g (stage c = 1/2) is a trapezoid of h/2, R = (1+z/4)/(1-z/4):
                    // across a mode faster than h/4 it reads the decay past its end value (a bridge
                    // pair's recharge after its turn-on, tau 2 ns, h 14 ns: the stage read the pair's
                    // current below zero while both step ends carried +0.9 mA; located there, the
                    // pair turned off at once and v_C missed the recharge, the average 2.6 % low
                    // against dsed). A crossing seen at that stage only is re-stepped to the stage's
                    // instant; a re-step on the start's side is no crossing: the step is retaken
                    // as it was without it (once per t). Retaken at half length instead, a gate
                    // edge's femtosecond mode (a PSFB secondary on a 1 MOhm tie) read the same at
                    // every half and walked h to a singular factorization.
                    // An end that crossed too keeps its crossing: the bracket runs from the
                    // re-step to the end (a half-wave's load edge: the stage read the decay
                    // below zero, the bracket collapsed onto it and the diode turned off 2.3 us
                    // early, then 1.2 us late at its real zero after the re-turn-on).
                    // A turn-off only: the overshoot is a conducting diode's decay. On OFF diodes
                    // (boost_pfc_open_loop's floating bridge, 44 per run) it moved the bridge's
                    // duties by 1.6e-5 in mixed directions against dsed (4e-8 per ulp).
                    if constexpr (kE) {
                        const bool end_kept = (loc_signal(x_1) > Real{0}) == (sa > Real{0});
                        if (!sdirk && ce.is_on && tb < t + h && (t != ed_nox_t || !end_kept)) {
                            Real sm = 0;
                            std::vector<Real> ed_end;   // x_1's slots, before the re-step overwrites the stages
                            if (!end_kept) ed_slots(step::Esdirk43::n_stages - 1, h, ed_end);
                            const bool ruled_out = loc_trial(tb, sm) && (sm > Real{0}) == (sa > Real{0});
                            if (ruled_out && !end_kept) {
                                br.ta = tb;
                                br.sa = br.sa_raw = sm;
                                loc_moved(events::BracketEnd::A);
                                br.tb = t + h;
                                br.sb = br.sb_raw = loc_signal(x_1);
                                x_tb = x_1;
                                ed_ib = std::move(ed_end);
                            } else if (ruled_out) {
                                ++st.n_reject;
                                ed_nox_t = t;
                                ed_nox_h = h;
                                // and every other diode the re-step rules out the same way (a
                                // bridge pair's partner: located on it, the recharge was lost)
                                ed_nox.assign(diodes.entries().size(), 0);
                                ed_nox[cross_idx] = 1;
                                for (Size d = 0; d < ed_nox.size(); ++d) {
                                    auto pos = [&](const Vector& xs) {
                                        return detail_trbdf2::crossing_signal(diodes, d, xs) > Real{0};
                                    };
                                    const bool p0 = pos(x_sig);
                                    if (p0 == pos(x_1) && p0 != pos(x_g) && p0 == pos(x_trial)) {
                                        ed_nox[d] = 1;
                                    }
                                }
                                // a transient faster than the step, as the restart chain of
                                // note_on_peak expects: without this the turn-off band kept the
                                // edge's 6.6 A peak (a 1.5e-6 A leakage band for a 5e-7 A load)
                                // and a real turn-off 10 us later came 158 us late
                                peak_probe = true;
                                return step::Verdict::Reject;
                            }
                        }
                    }
                    (void)events::illinois(br, 40, loc_skip, loc_trial, loc_moved, loc_done);
                    // A turn-off whose zero lies inside the conditioning floor of the step's
                    // start, bracketed only by an end far past it: the secant fell below the
                    // floor and the step landed on that end, past the zero by the current's
                    // slope times the bracket. The DCM flyback tied from sec_pos and vout: the
                    // end 2.65e-9 s past t, the zero 1.2e-10 s, Dout turned off carrying
                    // -1.0e-4 A, which its ties read as 101 V for some 1e-11 s (dsed's peak
                    // 15.7 V). One trial at 1.5 floors: crossed, the bracket is at its floor
                    // and lands on the secant root below (interp_land); not crossed, the
                    // search goes on from there.
                    if (floor_stop && turn_off && br.ta == t && !spike_ok(br.sb_raw)
                        && br.tb - t > Real{2} * dt_floor) {
                        const Real t_f = t + Real{1.5} * dt_floor;
                        Real sm = 0;
                        if (loc_trial(t_f, sm)) {
                            if ((sm > Real{0}) == (br.sa > Real{0})) {
                                br.ta = t_f;
                                br.sa = br.sa_raw = sm;
                                br.side = -1;
                                loc_moved(events::BracketEnd::A);
                                (void)events::illinois(br, 40, loc_skip, loc_trial, loc_moved,
                                                       loc_done);
                            } else {
                                br.tb = t_f;
                                br.sb = br.sb_raw = sm;
                                br.side = +1;
                                loc_moved(events::BracketEnd::B);
                            }
                        }
                    }
                    // ESDIRK43: a turn-on whose secant fell inside the floor (1e-4 h) and that
                    // the floor end reads far past its threshold is retaken one floor long, so
                    // the next floor is 1e4 x finer. Landed at the floor, its left-limit row
                    // was the pre-event mode relaxed for the whole floor: boost_pfc_open_loop's
                    // floating bridge read ac_n -7.11 V 3.125 ns after a gate edge (a 31 us
                    // step), dsed's D4 crossing is 15 ps after it and its rows stay near 0 V.
                    if constexpr (kE) {
                        if (floor_stop && !turn_off && !on_spike_ok(br.sb_raw)
                            && dt_floor > Real{64} * h_min) {
                            ++st.n_reject;
                            h = dt_floor;
                            return step::Verdict::Reject;
                        }
                    }
                    ta = br.ta;
                    tb = br.tb;
                    sb_raw = br.sb_raw;
                    // Land the step at t* = tb (the post-crossing
                    // side, so decide_next_state sees the crossed
                    // signal), commit the trap sub-step there.
                    Real dt_land =
                        std::max(tb - t, dt_floor);
                    // A turn-off still past spike_ok when the bracket hit
                    // its conditioning floor (the zero 0.6 ps after t on
                    // a DCM buck, bracket 8 ps: -9e-7 A left, sw at 446 V)
                    // lands on the secant root of the two bracketing
                    // states: a trap solve there would carry eps*2C/dt of
                    // noise, the size of the error. Linear circuits only.
                    // shortcut: the capacitor current is the bracket's
                    // (i_C = 2C/dt (v - v_n) - i_n of an interpolated v),
                    // exact to O(bracket * di_C/dt).
                    // Both signals are read on the two states the line runs
                    // between: sa_raw starts as x_sig's, which after a
                    // cascade or a chatter break is not x_ta (reviewer on #18).
                    sa_raw = detail_trbdf2::crossing_signal(
                        diodes, cross_idx, x_ta);
                    const bool interp_floor = turn_off && !nl_effective
                        && !spike_ok(sb_raw) && sa_raw != sb_raw
                        && (sa_raw > Real{0}) != (sb_raw > Real{0})
                        // only a bracket at its floor: an abandoned or
                        // exhausted refinement still lands with a solve
                        && tb - ta <= Real{2} * dt_floor;
                    // An SDIRK step's B end is its SDIRK stage while the trials are
                    // trapezoidal: a sign change between the two at one instant is the
                    // methods' gap, not a zero (a light-load bridge, h 15x the RC of its
                    // conduction: the trapezoid +0.16 A, the SDIRK -0.06 A; interpolated,
                    // its history carried 0.18 A into the OFF step, v_C 0.5 mV high and
                    // the diode charge lost; landed on the trapezoid, v_C 0.6 mV low).
                    // Retake shorter, where the two agree; at the floor, land on the
                    // trapezoidal end with a solve.
                    const bool methods_gap = kE && sdirk && !b_moved && interp_floor;
                    if (methods_gap && h > Real{64} * h_min) {
                        ++st.n_reject;
                        h = std::max(Real{0.5} * h, h_min);
                        return step::Verdict::Reject;
                    }
                    const bool interp_land = interp_floor && !methods_gap;
                    if (methods_gap) dt_land = std::max(ta - t, dt_floor);
                    bool land_ok = true;
                    bool interp_mean = false;   // an ESDIRK interpolated landing's mean is in ed_mean
                    (void)interp_mean;
                    if constexpr (kE) ed_land = false;
                    if (interp_land) {
                        const Real th = sa_raw / (sa_raw - sb_raw);
                        const Real t_lin = ta + th * (tb - ta);
                        // Post-crossing side by a hair, as the solve lands.
                        // Not below the probes' learned conditioning floor
                        // (a singular solve there), never past the bracket.
                        dt_land = std::min(tb - t, std::max({t_lin - t,
                            h_probe_floor, h_probe_learned}));
                        // The state where the landing is recorded: a floor
                        // that moved the time past t_lin moves the state
                        // along the bracket with it (it was stored at t_lin).
                        const Real thp = std::min(Real{1}, std::max(
                            th * (Real{1} + Real{1e-6}),
                            (t + dt_land - ta) / (tb - ta)));
                        x_trial = x_ta + thp * (x_tb - x_ta);
                        if constexpr (kE) ed_thp = thp;
                        if (dt_land > t_lin - t) ++st.n_interp_floor_landings;
                        if constexpr (kE) {
                            // its interval mean: one more ESDIRK solve over dt_land, for its
                            // stages only (the state stays the bracket's). Without it the
                            // row line from ~0 A to ~0 A dropped a conduction shorter than the
                            // step (light-load bridge: diode charge 0.031 uC for 52.6 uC)
                            if (!sdirk && ed_row_sliver(t, dt_land,
                                                        static_cast<Size>(x_trial.size())) >= Real{0}) {
                                Vector x_m = x_trial;
                                try {
                                    interp_mean = ed_stages(mask_step, dt_land, x_m, false)
                                        && x_m.allFinite() && ed_mean_of(x_m);
                                } catch (const std::runtime_error& e) {
                                    if (!is_singular_error(e)) throw;
                                }
                            }
                        }
                    } else if constexpr (kE) {
                        ed_land = !sdirk;
                        land_ok = ed_land ? ed_stages(mask_step, dt_land, x_trial, false)
                                          : trap_solve(mask_step, t, dt_land, x_trial);
                    } else {
                        land_ok = trap_solve(mask_step, t, dt_land, x_trial);
                    }
                    if (!land_ok) {
                        // Newton failed on the landing sub-step: x_trial
                        // is its warm start, not a state. Reject and
                        // retake shorter (it was committed before).
                        ++st.n_reject;
                        ++st.n_newton_retries;
                        if (h <= h_min * Real{1.0001}) {
                            throw std::runtime_error(
                                "run_transient_trbdf2: Newton failed on "
                                "the diode-event landing at t = "
                                + std::format("{:.9g}", t + dt_land)
                                + " with h already at h_min — "
                                + newton_last_error.str(graph, pool)
                                + describe_implausible_state(graph, pool, x, kAbortStateFactor));
                        }
                        h = std::max(Real{0.5} * dt_land, h_min);
                        return step::Verdict::Reject;
                    }
                    if (!x_trial.allFinite()) {
                        throw std::runtime_error(
                            "run_transient_trbdf2: event landing at "
                            "t = " + std::format("{:.9g}", t + dt_land)
                            + " produced a non-finite state — the "
                              "pre-commutation mask is singular at "
                              "this step size");
                    }
                    if constexpr (kE) {
                        if (ed_land) {   // the ESDIRK landing: its BE commit
                            history.restore(ed_hist);
                            history.update_from_state_backward_euler(
                                x_trial, step::Esdirk43::gamma * dt_land);
                        } else {
                            history.update_from_state(x_trial, dt_land);
                            if (interp_land && !sdirk) {
                                // the interpolated state between two ESDIRK
                                // states: its capacitor current is the same
                                // interpolation of theirs (KCL is linear under
                                // one mask); the trapezoidal reconstruction
                                // over dt_land missed KCL by ~1e-5 of the node
                                history.snapshot_into(hist_snap);
                                for (Size i = 0; i < hist_snap.size(); ++i) {
                                    if (hist_snap[i].kind == pwl::DevicePool::StoredKind::Capacitor) {
                                        hist_snap[i].i_prev = ed_ia[i] + ed_thp * (ed_ib[i] - ed_ia[i]);
                                    }
                                }
                                history.restore(hist_snap);
                            }
                        }
                    } else {
                    history.update_from_state(x_trial, dt_land);
                    }
                    if (sens.on()) [[unlikely]] {   // group 6: the landing's stage
                        if ((kE && ed_land) || (kE && interp_land && !sdirk)) {
                            sens.refuse_step(t + dt_land, "an interpolated or ESDIRK "
                                             "diode landing (no trapezoidal stage)");
                        }
                        sens.begin_step(t, x);
                        if (interp_land) {   // no solve: carried on a resident factor
                            Real f_dt = Real{0};
                            const auto* f = cache.any_resident_factor(mask_step, f_dt);
                            if (f == nullptr) {
                                sens.refuse_step(t + dt_land, "an interpolated diode "
                                                 "landing with no factor of its mode");
                            }
                            // the bracket's A end is a trapezoidal solve from (t, x) over ta - t
                            // (loc_trial): carried by its own stage (on a factor at ta - t, the
                            // resident one or a standalone one: the cache is left as it is), then
                            // only the sub-floor rest by the explicit carry, whose O(dt²) over the
                            // whole 1.09 us landing read dc/dRL 1.55e-6 off at rtol 1e-9 (a sine
                            // rectifier's turn-off, 21 of 61 round-off draws, all CI off macOS)
                            if (ta > t) {
                                std::unique_ptr<sparse::DirectSolver> own;
                                const sparse::DirectSolver* fa = f_dt == ta - t ? f
                                    : (own = cache.standalone_factor(mask_step, ta - t)).get();
                                if (fa != nullptr) {
                                    sens.stage(0, step::psi_trapezoidal(ta - t), mask_step, x_ta,
                                               ta, *fa, nullptr);
                                    sens.commit(ta, false);
                                }
                            }
                            sens.carry(t + dt_land, mask_step, x_trial, *f, Real{2} / f_dt);
                        } else {
                            sens_stage(0, step::psi_trapezoidal(dt_land), mask_step, dt_land,
                                       x_trial, t + dt_land);
                            sens.commit(t + dt_land);
                        }
                    }
                    // The stateful devices land here too. Only the
                    // linear companion history was committed at an
                    // event landing, so the Coss, Lauritzen, IGBT
                    // tail, PMSM and flux devices integrated the
                    // NEXT step from their pre-landing state with a
                    // stale V_old — found by an adversarial read
                    // while the hysteretic core was being wired in.
                    // (the landing is a single trapezoidal step)
                    if (kE && ed_land && ed_sf) {   // the ESDIRK landing's stages
                        ed_hs_commit(x_trial, step::Esdirk43::gamma * dt_land, dt_land);
                    } else {
                    hs.commit(x_trial, dt_land,
                              pwl::TrBdf2Stage::Trapezoidal);
                    }
                    // wave 27: an ESDIRK landing's mean, as the commit's (its stages are ed_y)
                    bool land_mean = false;
                    Real land_mean_t0 = t;
                    if constexpr (kE) {
                        const Size nr = result.times.size();
                        const Real s_row = ed_row_sliver(t, dt_land, static_cast<Size>(x_trial.size()));
                        if (ed_land && ed_tag_t == t && ed_tag_h == dt_land && ed_tag_out == &x_trial
                            && s_row >= Real{0}) {
                            land_mean = ed_mean_of(x_trial);
                            ed_mean_cut(s_row, dt_land);
                            land_mean_t0 = result.times[nr - 1];
                        } else if (interp_mean && s_row >= Real{0}) {
                            land_mean = true;
                            ed_mean_cut(s_row, dt_land);
                            land_mean_t0 = result.times[nr - 1];
                        }
                    }
                    x = x_trial;
                    if (cm_on) [[unlikely]] island_cm(x, mask_step, dt_land);
                    x_sig = x;
                    const Real t_hook0 = t;
                    t += dt_land;
                    drop_superseded_event_sample(t);
                    const std::vector<bool> bits_land =
                        diodes.snapshot_on_bits();
                    const Size be_held0 = n_be_held;
                    bool flipped = false;
                    if (pair_e != Size(-1)) {   // located on the pair's sum: both turn on here
                        std::vector<bool> b2 = bits_land;
                        b2[cross_idx] = b2[pair_e] = true;
                        diodes.restore_on_bits(b2);
                        flipped = true;
                    } else try {
                        flipped = decide_diodes(x, mask_step, dt_land);
                    } catch (const std::runtime_error& e) {
                        // An interpolated landing solved nothing at dt_land:
                        // its noise bound may need a singular factor. Take
                        // it at the bracket end's step instead, a longer
                        // (better conditioned) companion.
                        const Real dt_tb = tb - (t - dt_land);   // t moved
                        if (!is_singular_error(e) || dt_tb <= dt_land) throw;
                        flipped = decide_diodes(x, mask_step, dt_tb);
                    }
                    // The step was cut at cross_idx's located zero. When the
                    // round-off bound held every flip here with cross_idx
                    // past its zero (post-crossing side) by any amount, the
                    // landing decides as the next step would at this same t:
                    // probes h_probe_floor, then dt_floor long (the chatter-
                    // safe path's). The bound held a DCM buck's turn-off ON
                    // at -1.4e-24 A (an interpolated landing is past the root
                    // by 1e-6 of the bracket); the next step re-found it on
                    // its forbidden side and flipped it by probes at the same
                    // t, a path sensitivities refuse — which of the two ran
                    // was decided by round-off (libm). Forcing cross_idx's
                    // bit alone left a bridge partner ON at zero current.
                    bool land_probed = false;   // the probes refactor mask_step's entry
                    Size land_flips = 0;   // 'lcp': added at the landing's site (none when it flips back)
                    if (opts.mode_selection == 2) {
                        // 'lcp': the landing marks the event instant only; the
                        // site poses the LCP from bits_land (no flip by sign).
                        const auto& ce_l = diodes.entries()[cross_idx];
                        flipped = flipped
                            || models::SwitchedDiode::decide(
                                   ce_l.is_on, ce_l.law_voltage(x, ce_l.is_on), ce_l.params())
                                != ce_l.is_on;
                        diodes.restore_on_bits(bits_land);
                        land_probed = flipped;   // the cascade probes mask_step's bits
                    } else if (!flipped && !nl_effective) {
                        const auto& ce_l = diodes.entries()[cross_idx];
                        if (models::SwitchedDiode::decide(
                                ce_l.is_on, ce_l.law_voltage(x, ce_l.is_on), ce_l.params())
                            != ce_l.is_on) {
                            land_probed = true;
                            for (const Real h_first : {h_probe_floor, dt_floor}) {
                                land_flips += flips_of(events::settle(opts.max_event_iterations, [&](Size it2) {
                                    gates_decided = mask_at(t);
                                    require_probe(
                                        probe_solve(gates_decided, t,
                                                    it2 == 0 ? h_first : h_probe_floor,
                                                    x_trial),
                                        "a diode event landing,", t);
                                    const bool f2 = cascade_flip(x_trial, gates_decided, t);
                                    x_sig = x_trial;
                                    return f2 ? events::Round::Flipped : events::Round::Settled;
                                }));
                                if (diodes.snapshot_on_bits() != bits_land) break;
                            }
                            flipped = diodes.snapshot_on_bits() != bits_land;
                            if (!flipped) x_sig = x;
                        }
                    }
                    // Zero-time cascade at t (fixed point over the
                    // remaining diodes, tiny-dt trap pins state).
                    if (flipped) {
                        // 'lcp': the instant's gates, as the step-boundary site's
                        const Real t_sel_g = opts.mode_selection == 2 ? t + Real{0.5} * h_min : t;
                        // 'lcp': probed at the instant's resolution, as the diode
                        // event's site (a crossing within dt_floor of t is carried
                        // as at t): a landing short of its crossing by less read
                        // the old mode and the next step found the crossing again
                        // at the same t (stepper DECISIONS 39)
                        const Real h_zero = std::max(
                            std::max(h_probe_floor, dt_land * Real{1e-6}),
                            opts.mode_selection == 2 ? std::max(h_min, h * Real{1e-4}) : Real{0});
                        bool settled = false;
                        Size flips_land = 0;
                        run_cascade(t, t_sel_g, h_zero, h_zero,
                                    "a diode event landing,", true,
                                    gates_decided, settled, flips_land);
                        if (mode_site(t, t_sel_g, bits_land, settled, h,
                                      gates_decided, flips_land + land_flips)) {
                            x_sig = x_trial;
                        }
                    }
                    // A cascade that undid the landing's flip decided
                    // on a probe at h_zero, which for a node held only
                    // by g_off is roundoff (a floating V_th = 0 bridge:
                    // D1 read -212 V there, +0.06 V in the landed x).
                    // Starting the next step from that probe re-found
                    // the same "crossing" every 4e-11 s, 1e7 times.
                    // Nothing commutated: no event; the next step
                    // starts from the landed x, where a diode on its
                    // forbidden side is re-decided at t under the
                    // chatter guard.
                    const bool net_flip =
                        diodes.snapshot_on_bits() != bits_land;
                    if (sens.on() && net_flip) [[unlikely]] {
                        const auto& de = diodes.entries()[cross_idx];
                        if (nl_effective) {
                            sens.refuse_newton_event(t, graph.branch_name(de.branch_id));
                            sens.refuse_step(t, "a diode event of a Newton solve");
                        }
                        // the landing's own factor, or any of its mode (an
                        // interpolated landing solved nothing; a probed one's
                        // entry was refactored at a probe's dt). ẋ⁻ is the
                        // bordered solve's, independent of the factor's dt
                        // when a = 2/that dt (G·y = ḃ, C/2·y = q̇⁻).
                        Real sens_fac_dt = dt_land;
                        const auto* sens_fac = (interp_land || land_probed)
                            ? cache.any_resident_factor(mask_step, sens_fac_dt)
                            : &cache.resident_factor(mask_step, dt_land);
                        if (sens_fac == nullptr) {
                            sens.refuse_step(t, "an interpolated diode landing with no "
                                             "factor of its mode");
                        }
                        sens.state_event(t, graph.branch_name(de.branch_id), de.from, de.to,
                                         (bits_land[cross_idx] && de.var >= 0) ? de.var
                                                                              : Index{-1},
                                         mask_step, *sens_fac, Real{2} / sens_fac_dt,
                                         [&](Real ts, Vector& out) {
                                             accumulate_sources(ts, out);
                                         });
                    }
                    if (!net_flip) {
                        x_sig = x;
                        if (!nl_effective && !interp_land && proposes_flip(x)) {
                            try {   // the bound the landing's decision used (dt_land)
                                predicate_noise(x, mask_step, dt_land);
                                land_noise = pn_bound;
                                land_noise_t = t;
                                held_ruled_out.assign(diodes.entries().size(), false);
                            } catch (const std::runtime_error& e) {
                                if (!is_singular_error(e)) throw;
                            }
                        }
                    } else {
                        result.commutation_events.push_back(
                            {t,
                             diodes.entries()[cross_idx].branch_id,
                             diodes.entries()[cross_idx].is_on});
                        if (lt) lt->event(t, x, mask_step, x_trial, gates_decided);
                    }
                    newton_at_start = false;   // a committed step
                    // a post-event record ahead of this landing goes
                    drop_superseded_event_sample(t);
                    push_time(t, "diode-landing");
                    result.states.push_back(x);
                    result.event_iteration_count.push_back(0);
                    if (land_mean && result.times.size() >= 2
                        && result.times[result.times.size() - 2] == land_mean_t0) {
                        result.interval_mean_t0.push_back(land_mean_t0);
                        result.interval_mean_t1.push_back(t);
                        result.interval_mean_states.insert(result.interval_mean_states.end(),
                                                           ed_mean.data(), ed_mean.data() + ed_mean.size());
                    }
                    // The landing is a REAL trap solve over dt_land
                    // under the PRE-commutation mask (mask_step); the
                    // bits flip only after it. It is not an
                    // interpolation, and the record says which mask
                    // produced it — so g·v at this sample is the
                    // current the solver carried, with no phantom
                    // g_on·(v − V_f) from the post-flip bits.
                    result.record_switch_state(mask_step);
                    if (net_flip) {
                        project_diode_entry(gates_decided);
                        const bool rl_solved = record_right_limit(gates_decided, x_sig, true);
                        // A flip the twin held leaves the probe's reflected reading in x_sig (that
                        // body diode forward by 0.78 V): the next step's crossing test starts there
                        // and located a 'turn-on' 0.29 us later, landed by a trapezoid at 40.14 V.
                        // Its signals start from the right limit instead.
                        const Size wr = static_cast<Size>(x.size());
                        if (rl_solved && n_be_held != be_held0 && result.right_limit_states.size() >= wr) {
                            x_sig = Eigen::Map<const Vector>(
                                result.right_limit_states.data() + result.right_limit_states.size() - wr,
                                static_cast<Index>(wr));
                        } else if (n_be_held != be_held0 && x_sig.size() == be_held_xp.size() && x_sig == be_held_xp) {
                            // No right limit (its projection refused: llc_fb's floating secondary
                            // after R2/R3's zero-current turn-off): the held probe's reflection
                            // (R1/R4 forward by 87 V where dsed reads -9.7 V) made the next step
                            // locate their turn-on 2.4 ps later, then a 3-state cycle for 0.57 us
                            // (247 000 events). The twin that held the flip reads that instant.
                            x_sig = be_held_x;
                        }
                        // probes R2: the landing (under the step's mask) and the right limit just
                        // recorded where it differs from the cascade's settled probe past the
                        // tolerance (a DCM turn-off's 3e-13 s leak mode: the probe read v(sw) up to
                        // 24.0019 V on a 24 V rail, the in-loop window average 0.75 % low), with its
                        // capacitor currents (the probe's companion at held states broke KCL by 3.9 A).
                        // Elsewhere the probe, which is that instant to round-off.
                        if (hooks != nullptr && hooks->has_event()) {
                            const Size w = static_cast<Size>(x.size());
                            const Vector& xp_row = ev_row(x_trial, gates_decided, last_probe_dt);
                            bool rl_row = rl_solved && result.right_limit_states.size() >= w
                                          && rl_cap.size() == entries.size();
                            const Real* xr = rl_row ? result.right_limit_states.data()
                                                          + result.right_limit_states.size() - w
                                                    : nullptr;
                            if (rl_row) {
                                rl_row = false;
                                for (Size i = 0; i < w && !rl_row; ++i) {
                                    const Real a = xr[i], c = xp_row[static_cast<Index>(i)];
                                    rl_row = !(std::abs(a - c)
                                               <= atol_k(static_cast<Index>(i)) + opts.rtol * std::max(std::abs(a), std::abs(c)));
                                }
                            }
                            if (rl_row) {
                                hooks->event(t, x, mask_step, Eigen::Map<const Vector>(xr, static_cast<Index>(w)),
                                             gates_decided, rl_cap.data());
                            } else {
                                hooks->event(t, x, mask_step, xp_row, gates_decided);
                            }
                        }
                    }
                    device_state_once(t, x);   // #31: the landing committed them
                    if (hooks) hooks->accepted(t_hook0, t, x, mask_step);
                    // the landing is a trapezoidal sub-step
                    if (lt) {
                        if constexpr (kE) {
                            if (ed_land) ed_loss_accept(t_hook0, t, x, mask_step);
                            else lt->accept_step(t_hook0, t, x, mask_step, nullptr, 0.5, 0, 0.5);
                        } else {
                            lt->accept_step(t_hook0, t, x, mask_step, nullptr, 0.5, 0, 0.5);
                        }
                    }
                    if (structure.active()) reinit.note(mask_step);
                    x_mask = mask_step;
                    x_mask_known = true;
                    gates_decided = mask_step;
                    if (net_flip) {
                        ++st.n_diode_events;
                        sdirk_event = sdirk_off_lin
                            && turned_off(bits_land);
                        sdirk_left = n_sdirk_diode;
                        record_post_event();
                        restart_size_after_diode_event(cross_idx);
                    }
                    ++st.n_accept;
                    // One-step method: no history to rebuild.
                    // KEEP the controller's h (see the gate-memory
                    // note at the top of the loop).
                    //
                    // If this landing CONSUMED an edge-clamped step
                    // (the crossing sat within tolerance of the
                    // gate edge), the gate bookkeeping must still
                    // happen or the edge goes uncounted and the
                    // parity memory desyncs for the rest of the
                    // run.
                    if (landed_on_edge
                        && t >= queue.pending(edge_src) - h_min) {
                        ++st.n_gate_events;
                        last_edge_t = t;
                    }
                    commutated = true;
                    }
                }
            }
            return step::Verdict::Accept;
        };
        // commit: the accepted step (history, state, record, proposal, post-edge restart)
        auto tb_commit = [&]<bool kE = false>() PULSIM_STEP_PHASE {
            (void)ed_hist; (void)ed_loss_accept;   // captured outside kE (MSVC)
            (void)ed_tag_t; (void)ed_tag_h; (void)ed_tag_out; (void)ed_mean; (void)ed_mean_of; (void)ed_row_sliver; (void)ed_mean_cut;

            if (!commutated) {
                // ---- accept ----
                if (sdirk) {
                    // Stage-2 base, derivative 0: update_from_state then
                    // stores k2 = f(t + h, x_1), the derivative the next
                    // TR-BDF2 step needs.
                    history.restore(hist_s2);
                    history.update_from_state(x_1, hg);
                    if (sdirk_left > 0) --sdirk_left;
                    if (sdirk_left == 0) sdirk_event = sdirk_gate = false;
                    if (reinit_step) {
                        reinit_left = kReinitSteps - 1;
                        ++st.n_reinit_steps;
                    } else if (reinit_left > 0) {
                        --reinit_left;
                        ++st.n_reinit_steps;
                    }
                    ++st.n_sdirk_steps;
                } else if constexpr (kE) {
                    // the last stage's base, derivative 0: the BE commit then
                    // stores the stage's own derivative (Y5 − ψ5)/(γh), KCL-
                    // consistent at x_1 (stiffly accurate: x_1 = Y5)
                    history.restore(ed_hist);
                    history.update_from_state_backward_euler(
                        x_1, step::Esdirk43::gamma * h);
                } else {
                    history.commit_trbdf2(x_1, h, x_g);
                }
                // Committed under the rule the stage actually used,
                // so the derivative each history carries into the
                // next step is the one the method produced (the
                // hysteretic law integrates from the same base the
                // converged BDF2 residual used, (H_γ, M_γ)).
                if ((kE || sdirk) && ed_sf) {   // the q rows under the rule their stages used
                    ed_hs_commit(x_1, (sdirk ? gs : step::Esdirk43::gamma) * h, h);
                } else {
                hs.commit(x_1, h, pwl::TrBdf2Stage::Bdf2Stage2);
                }
                q_live = true;
                if (structure.active()) x_pre = x;
                const Real t_pre = t;
                // the jump step runs from the pre-edge solve x at the edge:
                // its record replaces the edge's probe sample and right limit
                // (their 1.9e9 V would start the step's line, 4.0e-2 J for
                // the 8.2e-4 J the record books)
                auto jump_rec = edge_jump_t == t
                    ? edge_jump_record(x, x_1, t, h, mask_step) : std::nullopt;
                if (jump_rec) {
                    drop_superseded_event_sample(t);
                    const Size k = result.times.size() - 1;
                    if (!result.right_limit_index.empty() && result.right_limit_index.back() == k) {
                        result.right_limit_index.pop_back();
                        pop_right_limit_origin();
                        result.right_limit_states.resize(result.right_limit_states.size() - x.size());
                        result.right_limit_switch_bits.resize(result.right_limit_switch_bits.size()
                                                              - graph.num_switches());
                    }
                }
                bool ed_mean_ok = false;
                Real ed_mean_t0 = t;
                if constexpr (kE) {
                    // The step's mean on its own quadrature (ed_loss_accept's weights:
                    // b over x0, Y1..Y4, x1; a restart step SDIRK(2,2)'s (1 - gs, gs) at
                    // (gs h, h)): O(h^4) per step where the chord is O(h^2), and
                    // C·Δv = ∫i_C, L·Δi = ∫v_L hold on it as the method integrates them.
                    // Kept for the line from the last stored row only when that row
                    // starts this step: at t, or a probe row a sliver after it
                    // (ed_row_sliver; a post-edge probe's sliver is cut out). x0 is
                    // that row (its right limit where one is stored): the record's state
                    // there, consistent in the step's mode where x may not be (a gate
                    // edge's pre-edge solve; the run's first step from the zero vector)
                    const Size nr = result.times.size();
                    const Real s_row = ed_row_sliver(t, h, static_cast<Size>(x.size()));
                    const bool row_at = s_row >= Real{0};
                    if (row_at && !sdirk && ed_tag_t == t && ed_tag_h == h && ed_tag_out == &x_1) {
                        ed_mean_ok = ed_mean_of(x_1);
                    } else if (sdirk && row_at) {   // no weight on the start
                        ed_mean = (Real{1} - gs) * x_g + gs * x_1;
                        ed_mean_ok = true;
                    }
                    if (ed_mean_ok) {
                        ed_mean_cut(s_row, h);
                        ed_mean_t0 = result.times[nr - 1];
                    }
                }
                x = x_1;
                if (cm_on && !cm_u) [[unlikely]] island_cm(x, mask_step, hg);   // cm_u: at its solve
                x_sig = x;
                // a landed step ends ON its instant (h was set from it)
                t = h == t_land - t ? t_land : t + h;
                if (has_cont) {
                    cont_chain->sync_continuous_signals(t, cont_rt.cont_vals, /*record=*/true);
                }
                if (sens.on()) [[unlikely]] sens.commit(t);
                newton_at_start = false;
                // the slots are this step's own, not a refresh-only probe's;
                // a sliver step after a landed edge keeps the flag (its
                // slots still carry the edge's derivatives, see above)
                if (h > Real{64} * h_min)
                    slots_only_t = std::numeric_limits<Real>::quiet_NaN();
                drop_superseded_event_sample(t);
                push_time(t, "step");
                result.states.push_back(x);
                result.event_iteration_count.push_back(0);
                if (ed_mean_ok) {
                    result.interval_mean_t0.push_back(ed_mean_t0);
                    result.interval_mean_t1.push_back(t);
                    result.interval_mean_states.insert(result.interval_mean_states.end(),
                                                       ed_mean.data(), ed_mean.data() + ed_mean.size());
                }
                // Both TR-BDF2 stages solved under mask_step.
                result.record_switch_state(mask_step);
                device_state_once(t, x);   // #31: before a restart in this commit moves t
                if (hooks) hooks->accepted(t_pre, t, x, mask_step);
                if (lt) {
                    // the stage weights: SDIRK(2,2) b = (1 - gs, gs) at
                    // (gs h, h); TR-BDF2 b = (w, w, d) at (0, γh, h)
                    const Real w = Real{0.5} / (Real{2} - gamma);
                    if (sdirk) {
                        lt->accept_step(t_pre, t, x, mask_step, &x_g, 0, Real{1} - gs, gs);
                    } else if constexpr (kE) {
                        ed_loss_accept(t_pre, t, x, mask_step);
                    } else {
                        lt->accept_step(t_pre, t, x, mask_step, &x_g, w, w, Real{1} - Real{2} * w);
                    }
                }
                const std::size_t n_rec0 = result.reinit_records.size();
                if (structure.active()) {
                    // an entry project_loop_entry recorded at this step's start
                    if (loop_entry_t == t_pre) reinit.note(loop_entry_m);
                    // D4 record (pwl/reinit.hpp, the fixed engine's code):
                    // the explicit projection from the step's start state.
                    reinit.record(structure, mask_step, x_pre, x, t_pre,
                                  static_cast<long>(result.times.size()) - 1,
                                  opts.on_impulse_error, "trbdf2", result, true, false,
                                  t - t_pre);
                    if (lt) lt->impulses(result.reinit_records);
                }
                // a D4 record on this step already holds its E(start) - E(end)
                if (jump_rec && result.reinit_records.size() == n_rec0) {
                    jump_rec->sample = static_cast<long>(result.times.size()) - 1;
                    result.reinit_records.push_back(std::move(*jump_rec));
                    if (lt) lt->impulses(result.reinit_records);
                }
                // The jump step damps the mode by SDIRK(2,2)'s |R(-h/tau)| ~ 4.83 tau/h, not
                // to zero: at 2.76e-10 s on the saturable cut-set its end still read 6.2e5 V
                // (1.5e7 V on the next trials), past what Newton resolves (4 eps |v| >
                // tol_dx), and TR-BDF2 chased the rest at ~1e-14 s steps, every solve a
                // round-off accept: 131 in a row on 23 of 24 refusing draws at rtol 1e-8..
                // 1e-10 (NewtonRoundoffBudgetExceeded), Newton failing at h_min on the
                // others. While the committed state is still out of that range, the next
                // step is one more forced L-stable step at the jump's h (the rest times the
                // same factor again), at most three.
                if (edge_jump_t == t_pre && edge_jumps_left > 0
                    && Real{4} * std::numeric_limits<Real>::epsilon()
                               * x.head(graph.num_nodes()).cwiseAbs().maxCoeff()
                           > opts.tol_newton_dx) {
                    --edge_jumps_left;
                    sdirk_left = std::max(sdirk_left, Size{1});
                    sdirk_gate = true;
                    x_edge = x;
                    x_edge_t = edge_h0_t = edge_jump_t = edge_rejump_armed_t = t;
                }
                x_mask = mask_step;
                x_mask_known = true;
                gates_decided = mask_step;
                ++st.n_accept;
                if (step_forced_accept) [[unlikely]] {
                    ++st.n_forced_accepts;
                    if (has_forced_trace_row) {
                        st.forced_trace.push_back(forced_trace_row);
                    }
                }
                if (post_event_pending) {
                    st.h_post_event_min = st.h_post_event_min > Real{0}
                        ? std::min(st.h_post_event_min, h) : h;
                    post_event_pending = false;
                }
            }
        };
        // The end-of-landing instant (task 14.1, DECISIONS 31): the outer loop
        // runs it after every accepted attempt's commit, before on_step — the
        // program point where it ended tb_commit. The post-edge memory, the
        // gate edge's tick / settle / committed restart, the next proposal and
        // the source breakpoint's restart; a diode landing (after_solve
        // committed it) has none.
        auto tb_instant = [&]<bool kE = false>() PULSIM_STEP_PHASE {
            if (!commutated) {
                if (pending_gate_slot >= 0
                    && (landed_on_edge || !opts.refresh_after_event)) {
                    // The h that survived right after this gate
                    // corner — next cycle's same-parity edge
                    // restarts here instead of shrinking through
                    // rejects. Only a CONTROLLER-chosen h is worth
                    // remembering: an edge-clamped step's h is the
                    // accidental distance to the next edge. (With the
                    // refresh, the controller's PROPOSAL is stored
                    // instead, below.)
                    if (!landed_on_edge) {
                        h_mem_gate[pending_gate_slot] = h;
                    }
                    pending_gate_slot = -1;
                }
                if (landed_on_edge) {
                    ++st.n_gate_events;
                    last_edge_t = t;
                    // A tick due at the edge fires first (with x at t, as it
                    // would at the next step's start): its duty sets the
                    // post-edge mask, and the edge probe can then be
                    // committed. A closed loop's period start is a tick, and
                    // the commit's tick guard below recorded no post-edge
                    // sample at 199 of 199 rising edges (V(sw) ramped across
                    // the first post-edge step: ll14 / ll15).
                    fire_due_ticks();
                    // The rise is at the tick, here; the next step starts
                    // h_probe later (the committed probe), off the tick.
                    if (has_ticks) {
                        gate.learn_period(
                            switch_fn(t + Real{0.5} * h_min), t);
                    }
                    // Zero-time diode cascade AT the edge, BEFORE
                    // any real step under the new mask. Without
                    // this, a gate opening an inductor's only path
                    // integrates one no-path step (GV-scale node
                    // voltages), and the event landing then COMMITS
                    // that garbage into the companion history —
                    // measured on the buck as ~9 A of flux vanishing
                    // per commutation (v_out 19.3 V instead of 24).
                    // The probes pin (v, i) via a tiny-dt trap and
                    // ask which diodes conduct under the post-edge
                    // mask; nothing is committed.
                    // A stateful kind: from the step the controller chose, not
                    // the landing's remainder (case A, esdirk43 rtol 1e-8: a
                    // 22 ps remainder gave a 22 as probe, still inside the
                    // 30 as where the conducting Dl's forbidden side is
                    // ambiguous; it decided Dl ON, then chattered).
                    const Real h_probe = std::max(
                        h_probe_floor, (hs.any() ? std::max(h, h_ctrl) : h) * Real{1e-6});
                    bool settled = false;
                    if (has_diodes) {
                        const std::vector<bool> bits0 = diodes.snapshot_on_bits();
                        Size flips = 0;
                        run_cascade(t, t + h_probe, h_probe, h_probe,
                                    "a gate edge,", true,
                                    gates_decided, settled, flips);
                        if (mode_site(t, t + h_probe, bits0, settled, h,
                                      gates_decided, flips)) {
                            x_sig = x_trial;
                        }
                    }
                    restart_after_gate_event(settled, t + h_probe,
                                             h_probe, /*commit=*/true);
                    // Post-edge restart: use the h remembered for
                    // this edge PARITY (rising/falling alternate);
                    // first cycle keeps the controller's h.
                    const int slot =
                        static_cast<int>((st.n_gate_events + lte_ctrl.gate_parity) & 1U);
                    if (h_mem_gate[slot] > Real{0}) {
                        h = h_mem_gate[slot];
                    }
                    pending_gate_slot = slot;
                } else {
                    Real fac = kE && !sdirk
                        ? step::LteController::accept_factor(err, step::Esdirk43::err_exponent)
                        : step::LteController::accept_factor(err, sdirk);
                    // the interpolation test's ratio bounds the growth too (O(h^2)):
                    // without it every bend took grow-reject cycles
                    if (ip_acc_r > Real{0})
                        fac = std::min(fac, step::LteController::accept_factor(ip_acc_r, Real{-0.5}));
                    const Real h_done = h;
                    h = h * fac;
                    if (sdirk && diode_slot != Size(-1)) {
                        h_mem_diode[diode_slot] = std::min(h, h_max);
                    }
                    if (landed_on_bp && !landed_on_edge) {
                        // Landed on a source jump or corner: restart as
                        // after a gate edge (commit a probe under the
                        // post-jump source) and do not let the clamped
                        // remainder set the next step.
                        ++st.n_source_breakpoints;
                        h = std::max(h, h_pre_bp);
                        fire_due_ticks();   // as at a gate edge
                        if (has_ticks) {
                            gate.learn_period(
                                switch_fn(t + Real{0.5} * h_min), t);
                        }
                        const Real hp =
                            std::max(h_probe_floor, h_done * Real{1e-6});
                        // The diodes decided under the post-jump source, as at a gate
                        // edge: a PWM source driving an IGBT's gate (row 38) turned Q1
                        // off here, and the committed probe kept D1 OFF: sw at
                        // -i_L/g_off = -3.7e6 V, a share h/(h + L*g_off) of i_L lost
                        // per turn-off, V(out) 5.71 V where pwl reads 14.85 V.
                        bool settled = false;
                        if (has_diodes) {
                            const std::vector<bool> bits0 = diodes.snapshot_on_bits();
                            Size flips = 0;
                            run_cascade(t, t + hp, hp, hp, "a source breakpoint,", false,
                                        gates_decided, settled, flips);
                            // A probe whose Newton failed under the held bits (the IGBT's
                            // gate reads v(sw), which D1 OFF leaves at -i_L/g_off: Newton
                            // two-cycles between cut off and fully on, 19 of 61 fuzz draws;
                            // its last iterate does not tell which side): each OFF diode
                            // turned on alone, kept when the cascade from there converges
                            // and settles with it still ON.
                            const Vector x_sig_bp = x_sig;
                            for (Size d = 0; !last_probe_ok && d < diodes.entries().size(); ++d) {
                                if (bits0[d]) continue;
                                std::vector<bool> try_bits = bits0;
                                try_bits[d] = true;
                                diodes.restore_on_bits(try_bits);
                                run_cascade(t, t + hp, hp, hp, "a source breakpoint,", false,
                                            gates_decided, settled, flips);
                                if (!(last_probe_ok && settled && diodes.entries()[d].is_on)) {
                                    diodes.restore_on_bits(bits0);
                                    x_sig = x_sig_bp;
                                    last_probe_ok = false;
                                    settled = false;
                                }
                            }
                            if (mode_site(t, t + hp, bits0, settled, h, gates_decided, flips)) {
                                x_sig = x_trial;
                            }
                            const auto& es = diodes.entries();
                            for (Size d = 0; d < es.size(); ++d) {
                                if (es[d].is_on == bits0[d]) continue;
                                result.commutation_events.push_back({t, es[d].branch_id, es[d].is_on});
                                ++st.n_diode_events;
                            }
                        }
                        if (settled) ++st.n_refresh_probes;   // the cascade's last probe refreshes
                        restart_after_gate_event(settled, t + hp, hp,
                                                 /*commit=*/true);
                    } else if (pending_gate_slot >= 0 && !reinit_step) {
                        // Not from the re-init step: its estimate skips the
                        // dependent states, so its proposal (5x when all
                        // states are dependent) would ratchet the post-edge
                        // h up every period (review M1). Step 2 sets it.
                        // Post-edge memory = the controller's proposal
                        // after the first accepted post-edge step: with
                        // a refreshed derivative it is the right
                        // restart for the same corner next period, and
                        // it can grow as well as shrink (storing the
                        // accepted h could only ratchet down).
                        h_mem_gate[pending_gate_slot] = std::min(h, h_max);
                        pending_gate_slot = -1;
                    }
                }
                if (sdirk) {
                    diode_slot = Size(-1);
                }
            }
        };
        // A start settle that changed the mode row 0 records: row 0's right limit (as pwl's).
        // Not over a start reinit's own row-0 limit (a capacitor loop: the settle's state there
        // carries the charge-sharing impulse, 2e12 A, which the reinit row resolves).
        if (opts.edge_limits && start_rl_x.size() > 0 && resume_from == nullptr
            && result.right_limit_index.empty()
            && !(start_rl_mask == (row0s.redecided ? row0s.mask : initial_mask))) {
            (void)record_right_limit(start_rl_mask, start_rl_x, false);
        }
        // The driver: the step skeleton (`step::run<TrBdf2>`). It is
        // forced inline into this function, unlike the fixed engine's
        // (DECISIONS 16): out of line, every engine local a phase touches was
        // reached through the driver's closure and the phase's closure (a
        // pointer reloaded after each opaque call, +0.3-1 % per step); inline,
        // no closure escapes and the locals are this frame's again.
        // Hooks the driver calls (as slice 3a's): probes R1
        // (`StepHooks::step`: this engine's start state is the committed
        // state at the step start, a right limit: the post-event restart
        // committed it) and the device interface's #31 (`device_state` after
        // the histories' commit). on_step runs after either commit (the
        // ordinary accept or a localised landing) and after an attempt that
        // after_solve ended without one (a zero-time cascade, a retake at
        // the same h): t did not move then, and no hook fires. The start
        // state is copied only with a listener.
        auto run_twin = [&]() PULSIM_STEP_PHASE {
            const bool hook_step = hooks != nullptr && hooks->has_step();
            // probes 0b.10: between a step hook and the next attempt's begin
            // nothing moves x or the mask, so the next step is contiguous for
            // the step sink unless an attempt in between fired no hook (a
            // zero-time cascade, a retake at the same t); the start is copied
            // only for `on_step` functions or a non-contiguous step.
            const bool hook_fns = hooks != nullptr && hooks->has_step_fns();
            bool hook_contig = false;
            Vector x_start;
            SwitchStateMask mask_start;
            Real t_start = Real{0};
            peak_mask = x_mask;
            auto tw_begin = [&]() PULSIM_STEP_PHASE {
                t_start = t;
                if (hook_fns || (hook_step && !hook_contig)) {
                    x_start = x;
                    mask_start = x_mask;
                }
                tb_begin();
            };
            auto tw_on_step = [&]() PULSIM_STEP_PHASE {
                if (has_diodes && t != peak_t && t != peak_probe_t) {   // events::held_tolerance's scale
                    diodes.note_on_peak(x, x_mask != peak_mask || peak_probe);
                    peak_mask = x_mask;
                    peak_probe = false;
                }
                if (hooks == nullptr) return;
                if (t == t_start) {
                    hook_contig = false;
                    return;
                }
                device_state_once(t, x);
                if (hook_step) {
                    hooks->step(t_start, x_start, mask_start, t, x, x_mask, hook_contig);
                    hook_contig = true;
                }
            };
            step::BodyClock clock{tb_live, lte_ctrl, t, opts.t_end};
            if (esdirk) {
                // integrator='esdirk43': the same phases; take / error /
                // commit instantiated for the method (chosen once per run)
                auto ed_take_p = [&]() PULSIM_STEP_PHASE {
                    return tb_take.template operator()<true>();
                };
                auto ed_after_p = [&]() PULSIM_STEP_PHASE {
                    return tb_after.template operator()<true>();
                };
                auto ed_error_p = [&]() PULSIM_STEP_PHASE {
                    return tb_error.template operator()<true>();
                };
                auto ed_commit_p = [&]() PULSIM_STEP_PHASE {
                    tb_commit.template operator()<true>();
                };
                auto ed_instant_p = [&]() PULSIM_STEP_PHASE {
                    tb_instant.template operator()<true>();
                };
                auto ebody = step::phase_body(tb_poll, tw_begin, tb_clamp, ed_take_p,
                                              ed_error_p, ed_after_p, ed_commit_p, tw_on_step);
                (void)step::run_segments<step::Esdirk43>(clock, ebody, seg_at_instant,
                                                         seg_arm, ed_instant_p);
                return;
            }
            auto body = step::phase_body(tb_poll, tw_begin, tb_clamp, tb_take, tb_error,
                                         tb_after, tb_commit, tw_on_step);
            (void)step::run_segments<step::TrBdf2>(clock, body, seg_at_instant, seg_arm,
                                                   tb_instant);
        };
        run_twin();
        if (sens.on()) sens.finish(t, x);
        if (hooks != nullptr) hooks->flush_steps();   // the step sink's batched steps
        // A run stopped by should_continue right after an event: the
        // record ends on the committed state, as the snapshot does.
        drop_superseded_event_sample(-std::numeric_limits<Real>::infinity());
        if (rows_live) send_rows(result.times.size());
        fire_due_monitors();   // instants inside the last step
        if (steps >= opts.max_steps) {
            throw std::runtime_error(
                "run_transient_trbdf2: max_steps ("
                + std::to_string(opts.max_steps)
                + ") exhausted at t = " + std::format("{:.9g}", t)
                + " of " + std::format("{:.9g}", opts.t_end)
                + " — the controller is grinding; check for an "
                  "unresolved fast mode or raise max_steps");
        }
        if (std::isfinite(gate.gate_pulse_min())) {
            st.gate_pulse_min = gate.gate_pulse_min();
        }
        st.gate_sample_spacing_max = gate.gate_spacing_max();
        st.probe_floor_used = h_probe_learned;
        st.n_noise_held_decisions = n_noise_held;
        st.n_probe_noise_retakes = n_probe_noise_retakes;
        st.n_probe_newton_retries = n_probe_newton_retries;
        st.n_newton_start_retries = n_newton_start_retries;
        st.n_probe_refine_applied = n_refine_applied;
        st.n_probe_refine_rejected = n_refine_rejected;
        result.mode_structure_checks = structure.checks_run();
        result.ideal_loop_releases = n_loop_releases;
        result.mode_report = std::move(mode_rep);
        record_factor_traffic();
    } catch (const SimulationAborted&) {
        st.n_probe_newton_retries = n_probe_newton_retries;
        throw;
    } catch (const pwl::NewtonRoundoffBudgetExceeded& e) {
        st.n_probe_newton_retries = n_probe_newton_retries;
        result.newton_roundoff_accepts = ro_accepts;
        result.newton_roundoff_omega_max = ro_omega_max;
        result.newton_roundoff_row = ro_row;
        if (rows_live) send_rows(result.times.size());   // the stream ends on .partial's rows
        throw SimulationAborted(e.what(), std::move(result), t,
                                /*roundoff_budget=*/true);
    } catch (const std::runtime_error& e) {
        st.n_probe_newton_retries = n_probe_newton_retries;
        result.newton_roundoff_accepts = ro_accepts;
        result.newton_roundoff_omega_max = ro_omega_max;
        result.newton_roundoff_row = ro_row;
        if (rows_live) send_rows(result.times.size());   // the stream ends on .partial's rows
        throw SimulationAborted(e.what(), std::move(result), t);
    }
    result.newton_roundoff_accepts = ro_accepts;
    result.newton_roundoff_omega_max = ro_omega_max;
    result.newton_roundoff_row = ro_row;

    // The complete state at the end, so either engine can continue
    // from it (this used to be left EMPTY, with `valid = false`, and
    // a fixed-engine resume from it silently started at zero).
    result.final_snapshot.t = t;
    result.final_snapshot.x = x;
    result.final_snapshot.mask = diodes.num_diodes() > 0
        ? diodes.snapshot_mode_bits() : std::vector<bool>{};
    result.final_snapshot.diode_band = diodes.save_band();
    // The mask x was solved under (the record's last row): diode_on
    // may already be post-edge (see initial_mask above).
    result.final_snapshot.stamped_mask =
        x_mask_known ? mask_bits(x_mask) : std::vector<bool>{};
    if (lt) lt->retract(history);   // the snapshot holds committed slots (DECISIONS 17)
    hs.save(history, result.final_snapshot);
    if (has_cont) {
        cont_rt.serialize(result.final_snapshot.continuous_control_state);
        cont_chain->continuous_state() = cont_rt;
        cont_chain->sync_continuous_signals(t, cont_rt.cont_vals, false);
    }
    result.final_snapshot.post_edge_derivatives =
        slots_only_t >= t - h_min;   // NaN: never
    if (result.final_snapshot.post_edge_derivatives && pre_edge_t == t) {   // x unmoved since
        result.final_snapshot.pre_edge_dev_state = std::move(pre_edge_state);
    }
    if (has_ticks) {   // the tick sources are ids 0..n-1
        for (std::uint32_t j = 0; j < t_ctrl.size(); ++j) {
            result.final_snapshot.tick_origin.push_back(queue.grid_origin(j));
            result.final_snapshot.tick_next_k.push_back(queue.next_k(j));
        }
    }
    // A resume continues the edge parity and the uncut proposal.
    lte_ctrl.gate_parity = (st.n_gate_events + lte_ctrl.gate_parity) & 1U;
    if (end_cut_h > Real{0}) h = std::max(h, end_cut_h);
    result.final_snapshot.controller = lte_ctrl.save();
    result.final_snapshot.valid = true;
    if (lt) result.final_snapshot.loss_state = lt->save();
    if (lines) {
        result.final_snapshot.line_state = lines->save();
        st.n_line_bound_steps = lines->n_at_bound();
    }
    result.newton = newton_ws.take_counters();
    // add-variable-nominal-and-units (review of N7, M1): a declared nominal still above its
    // cap at the end was never used as declared; say which (simulate() warns with the note).
    if (nomf && nomf->capped) result.newton.nominal_cap_note = nomf->cap_note(x, graph, pool);
    if (sens.on()) result.sensitivity = sens.take_trace();
    result.gate_mask_fn = nullptr;   // it reads this frame's diode state
    if (lt) lt->write(result, t);   // an edge landed at t: the next run's
    return result;
}

}  // namespace pulsim::solver

