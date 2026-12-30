#pragma once

// =============================================================================
// Pulsim — Layer 5: run_transient (fixed-dt time-stepping loop)
// =============================================================================
//
// `pulsim-v2-solver-and-events` Phase 2.
//
// The V0 entry point. Wraps Layer 4's `cache.solve(mask, b_extra,
// x)` in a fixed-dt time-stepping loop with:
//   * User-supplied `switch_fn(t) → SwitchStateMask` for the
//     switch schedule (decouples event detection from this layer
//     — V1 will supply auto-event-driven schedules).
//   * Optional `b_extra_fn(t) → Vector` for time-varying
//     source RHS (e.g., sinusoidal sources).
//   * `Vector::Zero(state_size)` initial state (V0 has no
//     caps/inductors so no carryover state between steps).
//   * Output recording every step (no down-sampling in V0).
//
// THE per-step hot path is:
//
//     mask  = switch_fn(t)
//     b_ex  = b_extra_fn ? b_extra_fn(t) : zero_buffer
//     cache.solve(mask, b_ex, x)        ← Layer 4's PLECS-style call
//     result.push((t, x))
//
// That `cache.solve` line is ~µs (one map probe + one O(nnz)
// triangular solve on a cached factor). 1000 steps = ~ms total.
// THE architecture that beats PSIM/PLECS.

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/row_names.hpp"
#include "pulsim/pwl/dc_assemble.hpp"
#include "pulsim/pwl/consistent_row.hpp"
#include "pulsim/pwl/dc_operating_point.hpp"
#include "pulsim/pwl/preflight.hpp"
#include "pulsim/pwl/dc_strategy.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/pwl/history_state.hpp"
#include "pulsim/pwl/nonlinear_refresh_saturable_inductor.hpp"
#include "pulsim/pwl/igbt_tail_history.hpp"
#include "pulsim/pwl/device_refresh.hpp"
#include "pulsim/pwl/stateful_histories.hpp"
#include "pulsim/pwl/lauritzen_diode_history.hpp"
#include "pulsim/pwl/pmsm_mna_history.hpp"
#include "pulsim/pwl/nonlinear_capacitor_history.hpp"
#include "pulsim/pwl/nonlinear_refresh_igbt_tail.hpp"
#include "pulsim/pwl/nonlinear_refresh_lauritzen_diode.hpp"
#include "pulsim/pwl/nonlinear_refresh_pmsm_mna.hpp"
#include "pulsim/pwl/nonlinear_refresh_mosfet_level1.hpp"
#include "pulsim/pwl/nonlinear_refresh_nonlinear_capacitor.hpp"
#include "pulsim/pwl/nonlinear_solve.hpp"
#include "pulsim/pwl/saturable_inductor_history.hpp"
#include "pulsim/solver/jump_series.hpp"
#include "pulsim/solver/loss_tracker.hpp"
#include "pulsim/blockchain/chain.hpp"
#include "pulsim/dsed/exact_lti.hpp"
#include "pulsim/events/event_queue.hpp"
#include "pulsim/events/locate.hpp"
#include "pulsim/events/mode_set.hpp"
#include "pulsim/events/step_hooks.hpp"
#include "pulsim/solver/options.hpp"
#include "pulsim/solver/result.hpp"
#include "pulsim/solver/step/controllers.hpp"
#include "pulsim/solver/step/island_cm.hpp"
#include "pulsim/solver/step/integrators.hpp"
#include "pulsim/solver/step/policies.hpp"
#include "pulsim/solver/step/outer_loop.hpp"
#include "pulsim/solver/step/stepper.hpp"
#include "pulsim/solver/step/stepper_core.hpp"
#include "pulsim/solver/step/sensitivity.hpp"
#include "pulsim/solver/step/source_accumulator.hpp"
#include "pulsim/solver/unsupported.hpp"
#include "pulsim/sources/pulse_b_extra.hpp"
#include "pulsim/sources/current_waveform_b_extra.hpp"
#include "pulsim/sources/pwm_b_extra.hpp"
#include "pulsim/sources/source_jumps.hpp"
#include "pulsim/sources/sine_b_extra.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"
#include "pulsim/pwl/branch_structure.hpp"
#include "pulsim/pwl/reinit.hpp"
#include "pulsim/pwl/mode_ports.hpp"
#include "pulsim/pwl/transmission_line_history.hpp"

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <format>
#include <functional>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace pulsim::solver {

// -----------------------------------------------------------------------------
// combine_masks — overlay diode bits on top of the user mask.
//
// Returns a new mask where every bit i = (diode_owned.get(i) ?
// diode.get(i) : user.get(i)). Used by Layer 5 V2 to merge the
// user's switch_fn output with the diode auto-state.
// -----------------------------------------------------------------------------
[[nodiscard]] inline topology::SwitchStateMask combine_masks(
    const topology::SwitchStateMask& user,
    const topology::SwitchStateMask& diode,
    const topology::SwitchStateMask& diode_owned) {
    // user, diode, diode_owned must all be the same width. Word-wise
    // since Phase 1 (dynamic mask width — no 64-switch assumption).
    return user.overlay(diode, diode_owned);
}

// -----------------------------------------------------------------------------
// seed_held_machine_capacitors — the DC point holds each machine's speed
// and angle node (add-mna-native-machines D19), where the capacitor is
// NOT at rest: C·dθ/dt = C·ω0, J·dω/dt = net torque. Its companion
// current is the KCL residual the hold replaced: the linear DC rows
// (no hold) plus the machine's mechanical injection from the refresh,
// i_C(leaving n) = −r[n]. A node with other than one capacitor to
// ground keeps i_C = 0.
// -----------------------------------------------------------------------------
inline void seed_held_machine_capacitors(
    const topology::Graph& graph, const pwl::DevicePool& pool,
    const topology::SwitchStateMask& mask, Real t, const Vector& x,
    const pwl::PmsmMnaHistory& pmsm, pwl::HistoryState& history) {
    std::vector<Index> nodes;
    for (const auto& m : pool.pmsm_mna_machines()) {
        nodes.push_back(m.omega_node);
        nodes.push_back(m.theta_node);
    }
    for (const auto& m : pool.induction_machines()) nodes.push_back(m.omega_node);
    if (nodes.empty()) return;
    sparse::Matrix J;
    Vector r;
    pwl::dc_assemble(graph, pool, mask, J, r, t, Real{0}, Real{1},
                     /*hold_mechanics=*/false);
    r += J * x;
    sparse::Matrix J_nl(J.rows(), J.cols());
    Vector f_nl = Vector::Zero(J.rows());
    (void)pwl::refresh_pmsm_mna(x, J_nl, f_nl, pmsm, Real{1});
    r += f_nl;   // only the mechanical rows are read
    for (const Index n : nodes) {
        if (!stamping::node_is_active(n)) continue;
        Index cap = -1;
        int n_caps = 0;
        for (Index br = 0; br < graph.num_branches(); ++br) {
            const auto& e = graph.branch(br);
            if ((e.from != n && e.to != n) || !pool.is_registered(br) ||
                pool.kind_of(br) != pwl::DevicePool::StoredKind::Capacitor) {
                continue;
            }
            ++n_caps;
            if (!stamping::node_is_active(e.from == n ? e.to : e.from)) cap = br;
        }
        if (n_caps != 1 || cap < 0) continue;
        const Real i_leaving = -r[n];
        history.set_capacitor_current(
            cap, graph.branch(cap).from == n ? i_leaving : -i_leaving);
    }
}

// -----------------------------------------------------------------------------
// interp_commutation_time — linear-interpolated zero crossing
// of the watched signal between t_prev and t_curr.
//
// Watched signal:
//   v_diode − V_on for BOTH directions, V_on = SwitchedDiode::
//   turn_on_voltage (= V_th at V_f = 0). Exact both ways when
//   V_th ≤ V_f (both events at v = V_f); with V_th > V_f the ON → OFF
//   time is biased by the band (pre-existing, see trbdf2's
//   crossing_signal for the per-direction form).
//
// If the two endpoints have the same sign (no real zero
// crossing), returns t_curr (the dt-grid time — the V0
// fallback).
// -----------------------------------------------------------------------------
[[nodiscard]] constexpr Real interp_commutation_time(
    Real t_prev, Real t_curr,
    Real s_prev, Real s_curr) noexcept {
    // Same sign → no crossing in the interval; clamp.
    if (s_prev * s_curr > Real{0}) {
        return t_curr;
    }
    const Real denom = s_prev - s_curr;
    // Hand-rolled absolute value — std::abs(double) is not
    // constexpr until C++26, so use a branchless ternary that
    // works in constant evaluation.
    const Real abs_denom = denom < Real{0} ? -denom : denom;
    if (abs_denom < std::numeric_limits<Real>::min()) {
        return t_curr;
    }
    const Real frac = s_prev / denom;   // ∈ [0, 1] when signs differ
    const Real t_star = t_prev + (t_curr - t_prev) * frac;
    if (t_star < t_prev) return t_prev;
    if (t_star > t_curr) return t_curr;
    return t_star;
}

// -----------------------------------------------------------------------------
// branch_form_event_time — where a branch-form diode's flip over a step that
// starts at no gate edge is booked (F-Z-14): the conductance form's chord of
// s = v_d − V_on (node voltages, valid in both states) when it changes sign, so
// both forms book one instant; NaN (no event) for an OFF → ON flip from a step
// start already at or above V_on — the start's assumed bits, conducting from
// t_prev⁺, where the conductance form books none either; else the step end.
// shortcut: an ideal ON diode (R_on = 0) reads s ≡ V_f − V_on, no chord: its
// natural turn-off stays at the step end (at most one step late).
// -----------------------------------------------------------------------------
[[nodiscard]] constexpr Real branch_form_event_time(
    bool on_prev, Real t_prev, Real t_curr, Real s_prev, Real s_curr) noexcept {
    if (s_prev * s_curr < Real{0}) {
        return interp_commutation_time(t_prev, t_curr, s_prev, s_curr);
    }
    if (!on_prev && s_prev >= Real{0}) return std::numeric_limits<Real>::quiet_NaN();
    return t_curr;
}

// -----------------------------------------------------------------------------
// Callback type aliases.
//
// `std::function` is the V0 dispatch mechanism. A V1 follow-up
// may templatise on the callback types to remove the indirection
// (small-buffer optimisation handles most simple lambdas, but
// not all). For now, the per-step overhead is negligible vs the
// triangular solve cost.
// -----------------------------------------------------------------------------
using SwitchScheduleFn =
    std::function<topology::SwitchStateMask(Real)>;

using BExtraFn = std::function<Vector(Real)>;

/// State-aware observer invoked at the START of every step,
/// BEFORE `switch_fn(t)` and `b_extra_fn(t)` are evaluated.
/// Receives `(t_k, x_{k-1})` — the time of the upcoming solve
/// and the most recently computed state vector. Side-effect
/// only: the observer typically mutates Python-side controller
/// state (e.g. a PIController) that the user's
/// `switch_fn` / `b_extra_fn` then reads to close the loop.
///
/// For sample 0 (the initial condition), the observer is
/// called with `x_prev = x` (the IC itself — either zero or
/// the DC operating point depending on `start_from_dc_op`),
/// so a discrete-time PI controller can prime its filter at
/// the correct initial output.
using StepObserverFn =
    std::function<void(Real, const Vector&)>;

/// Cancellation callback — invoked at the start of every step.
/// Returning `false` causes `run_transient` to break the loop and
/// return whatever it has accumulated so far (so the partial trace
/// is still useful — e.g. for a live scope that the user stopped).
/// Returning `true` (or having no callback at all) continues the
/// simulation as normal.
using ShouldContinueFn = std::function<bool()>;

// -----------------------------------------------------------------------------
// run_transient — the V0 transient simulation entry point.
//
// Preconditions (each throws std::invalid_argument on violation):
//   * opts.valid()                       — finite, dt > 0, t_end > t_start
//   * state_size > 0                     — state vector must have entries
//   * static_cast<bool>(switch_fn)       — schedule callback required
//
// Postcondition: result.num_steps() == opts.expected_sample_count()
//                result.times[j]   == opts.t_start
//                                      + j * opts.store_every * opts.dt
//                result.states[j]  is the solution at result.times[j]
//                (with the default store_every == 1 these reduce to
//                 the v1.x form: one sample per step at k·dt. An
//                 early `should_continue` stop yields fewer samples.)
//
// Lifetime: borrows `cache`, `opts`, `switch_fn`, `b_extra_fn`.
// Returns by value (NRVO + move).
// -----------------------------------------------------------------------------
inline SimulationResult run_transient(
    const pwl::PwlStateSpaceCache& cache,
    Size state_size,
    const SimulationOptions& opts,
    const SwitchScheduleFn& switch_fn,
    const BExtraFn& b_extra_fn_user = {},
    const StepObserverFn& step_observer = {}) {
    const BExtraFn b_extra_fn = step::size_checked_b_extra(b_extra_fn_user, state_size);

    // ---- Input validation -------------------------------------------------
    if (!opts.valid()) {
        throw std::invalid_argument(
            "run_transient: SimulationOptions are not valid "
            "(check t_start < t_end, dt > 0, store_every >= 1, "
            "all finite)");
    }
    if (state_size == 0) {
        throw std::invalid_argument(
            "run_transient: state_size must be > 0");
    }
    if (!switch_fn) {
        throw std::invalid_argument(
            "run_transient: switch_fn callback is required "
            "(default-constructed std::function is not callable)");
    }

    // ---- Pre-allocate output + working buffers ----------------------------
    const Size n_steps = opts.expected_step_count();
    SimulationResult result;
    // v2.0 Phase 1: state size up front → the contiguous sample
    // buffer is allocated ONCE for the whole run, sized by the
    // DECIMATED sample count (opts.store_every).
    result.reserve(opts.expected_sample_count(),
                    static_cast<Index>(state_size));

    Vector x = Vector::Zero(state_size);

    // Zero buffer reused when no b_extra_fn is supplied. Avoids
    // per-step allocation of a fresh zero vector.
    const Vector zero_b_extra = Vector::Zero(state_size);

    // ---- The hot loop ----------------------------------------------------
    //
    // Use an integer step counter and recompute t = t_start + k·dt
    // each iteration. Accumulating `t += dt` over thousands of
    // steps drifts by several ULP — fine for most uses, but bad
    // for PWM where a period-boundary drift causes spurious
    // switching.
    for (Size k = 0; k < n_steps; ++k) {
        const Real t = opts.t_start + static_cast<Real>(k) * opts.dt;

        // State-aware observer fires first so user-side
        // controllers can update before `switch_fn(t)` reads
        // the new duty / mask.
        if (step_observer) {
            step_observer(t, x);
        }

        const auto mask = switch_fn(t);

        if (b_extra_fn) {
            const Vector b_extra = b_extra_fn(t);
            cache.solve(mask, b_extra, x);   // solve-exempt: V0 overload (task 11.1)
        } else {
            cache.solve(mask, zero_b_extra, x);   // solve-exempt: V0 overload (task 11.1)
        }

        // Record the sample. `x` is copied into the result so the
        // next iteration can mutate the working `x` without
        // disturbing the recorded sample. `store_every` decimates
        // on a STRICTLY UNIFORM grid (steps 0, m, 2m, …) so the
        // recorded trace keeps a constant spacing of m·dt.
        if (k % opts.store_every == 0) {
            if (!result.has_switch_states) {
                // No graph here; the mask itself carries the width.
                result.begin_switch_state_record(
                    mask.size(), opts.expected_sample_count());
            }
            result.times.push_back(t);
            result.states.push_back(x);
            // No diodes on this overload: the stamped mask is the
            // one switch_fn returned for this solve.
            result.record_switch_state(mask);
        }
    }

    return result;
}

// -----------------------------------------------------------------------------
// V1 overload — history-aware transient with Capacitor / Inductor
// support.
//
// Differences vs the V0 overload above:
//   * Takes `const Graph&` + `const DevicePool&` instead of an
//     explicit `state_size` — state size is derived from
//     `pool.state_size(graph)`.
//   * Constructs an internal `HistoryState` and updates it after
//     each cache.solve.
//   * Validates `cache.dt() == opts.dt`. A mismatched cache would
//     silently produce wrong numbers — the throw catches it
//     up-front.
//   * For circuits with no Capacitor/Inductor, the behaviour is
//     bit-identical to the V0 overload (HistoryState has zero
//     entries, compute_b_extra returns the zero vector).
// -----------------------------------------------------------------------------
inline SimulationResult run_transient(
    const pwl::PwlStateSpaceCache& cache_in,
    const topology::Graph& graph,
    const pwl::DevicePool& pool_in,
    const SimulationOptions& opts,
    const SwitchScheduleFn& switch_fn_user,
    const BExtraFn& b_extra_fn_user = {},
    bool start_from_dc_op = false,
    const pwl::NonlinearRefreshFn& nl_refresh = {},
    const StepObserverFn& step_observer_in = {},
    const Vector* initial_state = nullptr,
    const ShouldContinueFn& should_continue = {},
    /// v2.0 Phase 4 — resume EXACTLY from a previous run's
    /// `final_snapshot`. Unlike `initial_state`, which restores x
    /// and INVENTS the companion history from it, this restores
    /// the history and the solver-owned diode bits too.
    const SolverSnapshot* resume_from = nullptr,
    /// add-discontinuity-restart-rule — the instants at which
    /// `b_extra_fn` jumps, declared by the caller: the first jump
    /// strictly after t, +inf when none. Only read with
    /// `discontinuity_restart`; an undeclared callback jump is not
    /// restarted (and is not detected).
    const std::function<Real(Real)>& b_extra_next_jump = {},
    /// add-fixed-step-event-splitting — the schedule's analytic gate
    /// edges (`SwitchSchedule::next_edge_after`): the first edge
    /// strictly after t, +inf when none. Empty: the gate edges of an
    /// opaque switch_fn are not located (start-of-step sampling).
    const std::function<Real(Real)>& next_edge_fn = {},
    /// add-unified-event-queue group 5 — control ticks scheduled by the
    /// kernel's event queue: tick k of source j is delivered at the first
    /// grid point t_n >= t_start + offset_j + k*T_j (to 1e-9*dt), for the
    /// instants < t_end - 1e-9*dt, after `ticks->before` and before
    /// `step_observer` at that step.
    const events::TickPlan* ticks = nullptr,
    /// Accepted-step / commutation listeners (events/step_hooks.hpp).
    events::StepHooks* hooks = nullptr,
    /// Compiled control graph with Continuous-rate blocks (optional).
    blockchain::BlockChain* cont_chain = nullptr) {
    blockchain::begin_run_epoch();
    const blockchain::RunTickScope tick_scope(opts.control_tick_state, opts.t_end);

    // ---- Input validation ---------------------------------------------
    if (!opts.valid()) {
        throw std::invalid_argument(
            "run_transient: SimulationOptions are not valid "
            "(check t_start < t_end, dt > 0, store_every >= 1, "
            "all finite)");
    }
    if (opts.enable_substep_state_correction && !opts.discontinuity_restart) {
        // The event split ends every step that contains an event with
        // the restart rule's SDIRK window; without the rule there is no
        // window to end it with.
        throw UnsupportedError(
            "pwl", "enable_substep_state_correction", "", "",
            "run_transient: enable_substep_state_correction=True requires "
            "discontinuity_restart=True (the event split ends every step "
            "that contains an event with the restart rule's SDIRK "
            "window); set both, or neither");
    }
    if (!(opts.split_snap >= Real{1e-12} && opts.split_snap <= Real{0.25})) {
        throw std::invalid_argument(
            "run_transient: split_snap must be in [1e-12, 0.25] (a "
            "fraction of dt)");
    }
    if (!switch_fn_user) {
        throw std::invalid_argument(
            "run_transient: switch_fn callback is required");
    }
    // Every mask the caller hands in has the circuit's width (a short
    // one silently dropped bits, e.g. a branch-form diode's).
    const SwitchScheduleFn switch_fn =
        [&switch_fn_user, n_sw = static_cast<Size>(graph.num_switches())](
            Real t_q) {
            auto m = switch_fn_user(t_q);
            topology::require_mask_width(m, n_sw);
            return m;
        };
    // The cache's dt must match opts.dt. If the user built the
    // cache for a different dt, the trap companion's g_eq is wrong
    // and the solution silently drifts. Catch up-front.
    //
    // Tolerance: 0 (exact match required). The user controls both
    // values, so they can synchronise them precisely.
    if (cache_in.dt() > Real{0} && cache_in.dt() != opts.dt) {
        throw std::invalid_argument(
            "run_transient: cache.dt() does not match opts.dt; "
            "rebuild the cache with the same dt the simulation "
            "will use");
    }
    const Size state_size = pool_in.state_size(graph);
    const BExtraFn b_extra_fn = step::size_checked_b_extra(b_extra_fn_user, state_size);
    if (state_size == 0) {
        throw std::invalid_argument(
            "run_transient: pool.state_size(graph) is 0");
    }

    // add-in-kernel-event-losses 4.1: when any loss port requests online
    // electrical feedback, own a private pool + cache copy for the run so
    // parametric refactors never mutate the caller's CircuitBuilder or cache.
    // When no port enables electrical_feedback (the default), zero copies
    // occur and cache / pool bind directly to the caller's references.
    bool has_electrical_feedback = false;
    for (const auto& dl : pool_in.device_losses()) {
        if (dl.electrical_feedback) {
            has_electrical_feedback = true;
            break;
        }
    }
    std::optional<pwl::DevicePool> fb_pool;
    std::optional<pwl::PwlStateSpaceCache> fb_cache;
    if (has_electrical_feedback) {
        fb_pool.emplace(pool_in);
        fb_cache.emplace(graph, *fb_pool);
        fb_cache->build_lazy(cache_in.dt());
    }
    const pwl::PwlStateSpaceCache& cache = fb_cache ? *fb_cache : cache_in;
    const pwl::DevicePool& pool = fb_pool ? *fb_pool : pool_in;

    // ---- Pre-allocate ---------------------------------------------------
    const Size n_steps = opts.expected_step_count();
    SimulationResult result;
    // v2.0 Phase 1: state size up front → the contiguous sample
    // buffer is allocated ONCE for the whole run, sized by the
    // DECIMATED sample count (opts.store_every).
    result.reserve(opts.expected_sample_count(),
                    static_cast<Index>(state_size));

    // ---- add-unified-event-queue group 5: control ticks on the queue --
    // The ticks run at the start of a step, before the caller's observer,
    // wherever the observer runs (the priming call at t_start included).
    // The rule of the scheduler this replaces (_control_plan.py
    // FixedStepTicks): integer k, due when t >= t_k - 1e-9*dt, instants
    // t_k < t_end - 1e-9*dt, one tick per source per step.
    events::EventQueue tick_queue;
    const Real tick_tol = Real{1e-9} * opts.dt;
    const bool has_ticks = ticks != nullptr && !ticks->rates.empty();
    if (has_ticks) {
        if (!ticks->fn) {
            throw std::invalid_argument(
                "run_transient: a TickPlan with rates needs fn");
        }
        for (const auto& r : ticks->rates) {
            tick_queue.add_periodic(events::Kind::ControlTick, r);
        }
        // t0_tol = the take tolerance: a tick a previous run left out at
        // its t_end (within tick_tol of it) is a resumed run's first.
        // A closed_end rate's instant at t_end fires at the last observer
        // call (labelled t_end, as every tick: the state there is x_{n-1}).
        tick_queue.start(opts.t_start, opts.t_end - tick_tol, tick_tol,
                         opts.t_end + tick_tol);
        result.control_tick_counts.assign(ticks->rates.size(), 0);
    }
    // design D11 2. (a): a plan whose ticks are all control-graph groups
    // keeps the plain driver, the queue read at every observer call, where
    // the graph ticked itself before (the segmented one cost +1.1..1.8 % per
    // step on a closed-loop buck, add-unified-event-queue 4.2.1)
    const bool seg_ticks = has_ticks && ticks->marks_from != 0;
    // stepper 14.1 S4: the ticks are the outer loop's instant; false only
    // between a segment's first begin and its end (step::run_segments).
    bool tick_armed = true;
    const StepObserverFn step_observer = !has_ticks ? StepObserverFn{} :
        StepObserverFn([&](Real t, const Vector& xs) {
            // the queue only reads t: taking before `before` moves nothing
            const auto due = tick_armed
                ? tick_queue.take_due(t, tick_tol,
                                      events::kind_bit(events::Kind::ControlTick))
                : std::span<const events::TimeEvent>{};
            // design D11: a graph group's tick only marks it, before `before`
            // (which may hold the graph); the Python sources after it
            auto fire = [&](bool marks) {
                for (const auto& ev : due) {
                    if ((ev.source >= ticks->marks_from) != marks) continue;
                    ++result.control_tick_counts[ev.source];
                    result.control_tick_jitter_max =
                        std::max(result.control_tick_jitter_max, t - ev.t);
                    ticks->fn(ev.source, events::TickInfo{ev.t, ev.ordinal}, t,
                              xs);
                }
            };
            fire(true);
            if (ticks->before) ticks->before(t, xs);
            fire(false);
            if (step_observer_in) step_observer_in(t, xs);
        });
    result.begin_switch_state_record(
        static_cast<Size>(graph.num_switches()),
        opts.expected_sample_count());

    Vector x = Vector::Zero(state_size);
    pwl::HistoryState history{graph, pool};
    history.reset();   // explicit (constructor already zeroes)
    // Initial-state injection (Phase B.1): if the caller supplies a
    // non-null `initial_state` vector, copy it into `x` and seed the
    // trapezoidal history from it. This lets the adaptive driver
    // chain consecutive `simulate()` segments without restarting at
    // zero. The seeded values must be self-consistent — typically
    // the last state from the previous segment.
    if (initial_state != nullptr) {
        if (static_cast<Size>(initial_state->size()) != state_size) {
            throw std::invalid_argument(
                "run_transient: initial_state size mismatch");
        }
        x = *initial_state;
        history.seed_from_dc_op(x);
    }

    // V17: saturable inductors carry their own (i_L, V_L)_old
    // history, since they need it in the Newton refresh (not
    // just as a pre-computed b_extra). Initialise to zero.
    if (resume_from != nullptr && !resume_from->valid) {
        // Refuse by name: a nullptr here used to start the run
        // from zero with no signal.
        throw std::invalid_argument(
            "run_transient(resume_from=...): the snapshot is not "
            "valid — it came from a run that produced none (an "
            "aborted run, or a SolverSnapshot() built by hand and "
            "never populated). Resuming from it would start from "
            "zero without saying so.");
    }
    const SolverSnapshot* resume_snap = resume_from;
    if (resume_snap != nullptr) {
        if (resume_from->x.size() != static_cast<Index>(state_size)) {
            throw std::invalid_argument(
                "run_transient(resume_from=...): the snapshot's "
                "state vector has " +
                std::to_string(resume_from->x.size()) +
                " entries but this circuit has " +
                std::to_string(state_size)
                + " — it belongs to a different circuit.");
        }
        if (resume_from->post_edge_derivatives) {
            throw std::invalid_argument(std::format(
                "run_transient(resume_from=...): the snapshot was taken "
                "by a variable-step run that ended exactly on a gate edge "
                "(t = {}): its x is the pre-edge solve but its device "
                "derivatives are already the post-edge ones, and a "
                "fixed-step run started from that pair rings and fails at "
                "the next edge. Resume it with engine='trbdf2', or end "
                "the first run off the edge.", resume_from->t));
        }
        x = resume_from->x;   // device state: hs.load below
    }
    // The time grid: t_k = t_origin + (k_off + k)·dt. A resume from a
    // fixed-step snapshot taken with this dt continues ITS grid, so the
    // resumed sample times (and the gate edges they meet) are the
    // continuous run's to the bit; restarting the grid at t_split moved
    // them by ~1e-20 s and an edge then landed a rounding apart.
    Real t_origin = opts.t_start;
    Size k_off = 0;
    if (resume_snap != nullptr && std::isfinite(resume_snap->grid_origin)
        && resume_snap->grid_dt == opts.dt && resume_snap->t == opts.t_start
        // consistency only, to a few ulps: the check and the loop's
        // t_k may round differently (FMA contraction); the loop's
        // expression is the same in both runs, so t_k is exact anyway
        && std::abs(resume_snap->grid_origin
                    + static_cast<Real>(resume_snap->grid_step) * opts.dt
                    - opts.t_start)
               <= Real{8} * std::numeric_limits<Real>::epsilon()
                      * (std::abs(resume_snap->grid_origin)
                         + static_cast<Real>(resume_snap->grid_step)
                               * opts.dt)) {
        t_origin = resume_snap->grid_origin;
        k_off = resume_snap->grid_step;
    }
    // The grid point k of this run: t_origin + (k_off + k)·dt.
    const step::FixedClock fixed_grid{t_origin, opts.dt};
    // add-unified-event-queue 10.1 (stepper 14.1 S7): a decimated run takes
    // its rows from an OutputSample source, sample j at this run's step
    // j·store_every (as `k % store_every == 0` did); a run storing every
    // step has no source and takes nothing. The instants are grid points,
    // neighbours dt apart: a dt/2 tolerance is exact against `j·(m·dt)`
    // round-off. A sample moves no other source and no state.
    const bool decimated = opts.store_every > 1;
    result.store_every = opts.store_every;
    events::EventQueue sample_queue;
    if (decimated) {
        sample_queue.add_periodic(events::Kind::OutputSample,
                                  events::Rate{static_cast<Real>(opts.store_every) * opts.dt},
                                  /*lands=*/false);
        sample_queue.start(fixed_grid.at(k_off), std::numeric_limits<Real>::infinity());
    }
    auto take_sample = [&](Real t) {
        return !decimated
            || !sample_queue.take_due(t, Real{0.5} * opts.dt,
                                      events::kind_bit(events::Kind::OutputSample)).empty();
    };

    // The five stateful-device histories (Coss, Lauritzen, PMSM, IGBT
    // tail, saturable inductor), one object: every operation below visits
    // all five (add-unified-device-interface step 1). Seeded from
    // `initial_state` so the first Newton refresh does not see zeros;
    // resume WINS over a builder-IC seed: the snapshot is the state.
    pwl::StatefulHistories hs;
    hs.get<pwl::ExternalDeviceHistory>().set_start_time(opts.t_start);   // ctx->t of init
    hs.init(graph, pool);
    hs.set_path(opts.device_path, graph, pool, "run_transient");
    blockchain::ContinuousRuntimeState cont_rt;
    if (cont_chain) cont_chain->compile();
    const bool has_cont = cont_chain != nullptr && cont_chain->has_continuous();
    if (has_cont) {
        if (cont_chain->continuous_subgraph().has_comparators()) {
            const auto& cmp = cont_chain->continuous_subgraph().cmps.front();
            throw UnsupportedError(
                "pwl", "continuous_comparator", cmp.name, "Comparator",
                "run_transient: continuous Comparator gate '" + cmp.name
                + "' requires state-event location; use engine='trbdf2' or 'dsed'.");
        }
        cont_rt.init(&cont_chain->continuous_subgraph());
        hs.bind_continuous(&cont_rt, &cont_chain->signals(), /*inline_pwa=*/true, opts.t_start);
        if (resume_snap != nullptr && !resume_snap->continuous_control_state.empty()) {
            cont_rt.deserialize(resume_snap->continuous_control_state);
        } else if (resume_snap != nullptr) {
            cont_rt = cont_chain->continuous_state();
        }
    }
    if (initial_state != nullptr) hs.seed_from_dc_op(x);
    if (resume_snap != nullptr) {
        hs.load(*resume_snap, history, "run_transient");
        if (hooks != nullptr && hooks->has_device_state()) hooks->device_state_at_start(opts.t_start, x, hs);
    }
    if (has_cont && resume_snap == nullptr && initial_state == nullptr) {
        cont_rt.refresh_derivatives(x, cont_chain->signals(), opts.t_start, true);
    }
    if (has_cont) {
        cont_chain->sync_continuous_signals(opts.t_start, cont_rt.cont_vals, /*record=*/true);
    }

    // The step every stateful stamp of the next solve integrates over:
    // set at the one point every solve passes through
    // (run_event_iteration), including the dt-retry sub-steps, the
    // commutation split and the SDIRK stages of discontinuity_restart
    // (BackwardEuler over the γ·h each stage advances).
    pwl::StepCtx step_ctx{opts.dt, pwl::TrBdf2Stage::Trapezoidal, opts.t_start};

    // The Newton refresh is built by the kernel (add-unified-device-
    // interface step 2): the static stamps (with no callback from the
    // caller, Newton devices get the standard ones instead of being
    // simulated as open circuits: 10.000 V on a clamp that reads 0.594 V),
    // then every stateful history, all reading `step_ctx`, which
    // run_event_iteration sets before every solve. `nl_refresh` is a
    // deprecated override of the static stamps only.
    const pwl::NonlinearRefreshFn nl_static =
        pwl::static_device_refresh(pool, nl_refresh, opts.device_path);
    const pwl::NonlinearRefreshFn nl_refresh_effective =
        pwl::build_device_refresh(nl_static, hs, step_ctx,
                                  /*sat_increment_form=*/false);

    pwl::DiodeEventState diodes{graph, pool};
    diodes.reset();
    if (resume_snap != nullptr && !resume_snap->mask.empty()) {
        // The solver-owned conduction bits the snapshot promised to
        // carry (size-checked by name inside).
        diodes.restore_on_bits(resume_snap->mask);
    }
    const auto diode_owned = diodes.diode_owned_bits();
    // the diode-owned bits a gate does not drive (H3: a gated device's bit
    // flipping at its gate edge is a gate event, not a diode flip)
    auto diode_owned_ungated = diode_owned;
    for (const auto& d : diodes.entries()) {
        if (d.gate != models::SwitchedDiode::Gate::None) diode_owned_ungated.set(d.switch_idx, false);
    }
    const bool has_diodes = diodes.num_diodes() > 0;
    // the commanded gate per sample (2.2); cleared before the result leaves
    if (diodes.num_gated() > 0) {
        result.gate_mask_fn = [&diodes] { return diodes.gate_mask(); };
    }
    // Ideal (R_on = 0) branch-form diodes sit exactly at V_on while ON, so
    // the voltage-crossing record below never sees them turn off; their
    // commutations are read from the stamped state, step start to step end.
    std::vector<char> commut_on_prev;
    bool has_ideal_diode = false;
    for (const auto& e : diodes.entries())
        has_ideal_diode = has_ideal_diode || pool.is_branch_form(e.branch_id);

    // add-branch-form-ideal-switch D3: the per-mode structural pass, run
    // once per mode before its first solve (inactive, and free, without
    // an ideal branch-form element).
    pwl::BranchStructureChecker structure{graph, pool, "pwl"};
    // Ideal diodes turned OFF this step because they closed a stiff loop.
    std::vector<Index> loop_released;
    std::string loop_last;   // the loops of the last release, in loop order
    std::vector<bool> loop_bits;
    // Returns true when it turned loop-closing ideal diodes OFF: the
    // caller re-forms the mask and checks again.
    auto check_mode = [&](const topology::SwitchStateMask& m, bool dynamic,
                          Real at_t) -> bool {
        const auto& ms = structure.check(m, dynamic);
        result.mode_structure_checks = structure.checks_run();
        if (!ms.loop_diodes.empty()) {
            // A diode across a loop of sources and closed ideal elements
            // conducts an undefined current; OFF is its only consistent
            // state when the loop reverse-biases it (the turn-on edge of
            // a CCM buck: switch ON while the freewheeling diode still
            // conducts). If the diode law turns it back ON within the
            // same step the loop forward-biases it: refuse.
            Index b = ms.loop_diodes.front();
            std::string loop = ms.loop_texts.front();
            bool again = false;
            for (std::size_t m = 0; m < ms.loop_diodes.size(); ++m) {
                const Index d = ms.loop_diodes[m];
                if (std::find(loop_released.begin(), loop_released.end(), d) !=
                    loop_released.end()) {
                    b = d;
                    loop = ms.loop_texts[m];
                    again = true;
                    break;
                }
            }
            if (!dynamic || again) {
                throw UnsupportedError(
                    "pwl", "ideal_voltage_loop",
                    std::string(graph.branch_name(b)), "Diode",
                    std::format(
                        "engine 'pwl': at t = {} the ideal diode '{}' (R_on = "
                        "0) closes a loop of voltage sources and closed ideal "
                        "elements in mode {} (loop: {}){}: its current is undefined. "
                        "Give it R_on > 0.",
                        at_t, graph.branch_name(b), m.to_string(), loop,
                        again ? ", and the loop forward-biases it (turned OFF,"
                                " it turned back ON)" : ""));
            }
            diodes.snapshot_on_bits_into(loop_bits);
            const auto ents = diodes.entries();
            loop_last.clear();
            for (std::size_t m = 0; m < ms.loop_texts.size(); ++m)
                loop_last += (m ? "; " : "") + ms.loop_texts[m];
            for (const Index d : ms.loop_diodes) {
                loop_released.push_back(d);
                for (Size q = 0; q < ents.size(); ++q) {
                    if (ents[q].branch_id == d) loop_bits[q] = false;
                }
            }
            diodes.restore_on_bits(loop_bits);
            ++result.ideal_loop_releases;
            return true;
        }
        return false;
    };
    // D4: the SDIRK x3 restart realises the projection onto a dependent
    // mode; without the rule the trapezoid rings (+-397 V). Decided on the
    // COMMITTED mode: an event-iteration iterate may pass through one
    // (CCM buck: switch off, diode not yet on; review M6).
    // `in_dependent_mode` and the record live in pwl/reinit.hpp (shared
    // with engine='trbdf2').
    auto in_dependent_mode = [&](const pwl::DependentStructure& d,
                                 const Vector& xs) {
        return pwl::in_dependent_mode(graph, pool, d, xs);
    };
    auto refuse_dependent = [&](const pwl::ModeStructure& ms,
                                const topology::SwitchStateMask& m, Real at_t) {
        if (opts.discontinuity_restart) return;
        const auto it = std::find_if(
            ms.dependent.begin(), ms.dependent.end(),
            [&](const pwl::DependentStructure& d) { return in_dependent_mode(d, x); });
        if (it == ms.dependent.end()) return;
        const auto& d = *it;
        const Index el = d.elements.front();
        std::string states;
        for (Index b : d.states) {
            if (!states.empty()) states += ", ";
            states += graph.branch_name(b);
        }
        throw UnsupportedError(
            "pwl", "dependent_states", std::string(graph.branch_name(el)),
            std::string(pwl::stored_kind_name(pool.kind_of(el))),
            std::format(
                "engine 'pwl': at t = {} the mode {} makes {} dependent "
                "(a {} through the ideal element '{}'): its re-initialisation "
                "is the SDIRK x3 restart, so pass discontinuity_restart=True, "
                "or give '{}' {} > 0.",
                at_t, m.to_string(),
                states,
                d.kind == pwl::DependentStructure::Kind::CutSet
                    ? "cut-set of inductors" : "loop of capacitors",
                graph.branch_name(el), graph.branch_name(el),
                d.kind == pwl::DependentStructure::Kind::CutSet ? "g_off"
                                                                : "R_on"));
    };
    // D4 records: the last committed mask and each branch's mask bit.
    pwl::ReinitTracker reinit{graph, pool, structure.active()};

    // ---- DC operating-point pre-charge (Layer 5 V3) ------------------
    //
    // When the user requests `start_from_dc_op = true`, compute
    // the DC steady-state at t_start's switch configuration,
    // iterate diode consistency at the DC system, and seed
    // HistoryState + DiodeEventState from the DC solution.
    // Sample 0 becomes the DC state vector instead of zero.
    // The mask stamped for sample 0 (`SimulationResult::
    // switch_state_bits`). A DC operating point was SOLVED under
    // `dc.mask`; a zero IC is consistent with every mask (v = 0, so
    // i = g·v = 0 either way) and records the mask the run starts
    // with; a `resume_from` state records the snapshot's
    // `stamped_mask`; a state seeded from `initial_state` (or a
    // snapshot without that mask) was solved by no mask this run
    // knows and is flagged unsolved.
    topology::SwitchStateMask initial_mask(
        static_cast<std::size_t>(graph.num_switches()));
    bool initial_mask_known = false;
    if (start_from_dc_op) {
        // v2.0 Phase 2 (B.2): one shared implementation of "the DC
        // operating point" (pwl/dc_operating_point.hpp) — nonlinear
        // devices stamped, PWL diode states iterated to consistency,
        // and the DC cascade walked when the direct solve fails.
        //
        // Adversarial-review finding P0-R2 still governs which
        // refresh goes in: the RAW static-device chain (diodes /
        // MOSFET / IGBT), NOT nl_refresh_effective. The saturable-
        // inductor wrapper stamps trap-companion physics (a
        // 2·L_eff/dt series resistance), which is time-step dependent
        // and meaningless at DC.
        pwl::DCOperatingPointOptions dc_opts;
        dc_opts.t_eval = opts.t_start;
        dc_opts.max_event_iterations =
            opts.max_event_iterations > 0 ? opts.max_event_iterations
                                           : Size{16};
        dc_opts.max_newton_iters   = opts.max_newton_iterations;
        dc_opts.tol_dx             = opts.tol_newton_dx;
        dc_opts.tol_res            = opts.tol_newton_res;
        dc_opts.enable_line_search = opts.enable_newton_line_search;
        dc_opts.enable_lm          = opts.enable_newton_lm;

        // The DC mode is the one the DC diode iteration converges to; the
        // start mask (diodes OFF) can be a false floating island (review
        // L2). On a failed solve the start mask's check names the cause.
        const auto dc_start_mask = has_diodes
            ? diodes.combine(switch_fn(opts.t_start))
            : switch_fn(opts.t_start);
        // The DC refresh (device DECISIONS #56): the static chain has no
        // DC stamp for a Lauritzen diode (it solved it open); the caller's
        // override keeps winning.
        const pwl::NonlinearRefreshFn& dc_refresh =
            (nl_refresh || pool.lauritzen_diode_branches().empty())
                ? nl_static
                : pwl::dc_device_refresh(pool, true, opts.device_path);
        auto dc = [&] {
            try {
                return pwl::compute_dc_operating_point(
                    graph, pool, switch_fn(opts.t_start), dc_refresh,
                    dc_opts, has_diodes ? &diodes : nullptr,
                    "run_transient(start_from_dc_op)", "pwl");
            } catch (const std::runtime_error&) {
                if (structure.active()) {
                    (void)check_mode(dc_start_mask, false, opts.t_start);
                }
                throw;
            }
        }();
        if (structure.active()) (void)check_mode(dc.mask, false, opts.t_start);
        x = std::move(dc.x);
        // the linear companions, then every stateful kind on its DC curve:
        // PMSM λ, i, θ at the held point (D19), external charges, Lauritzen
        // q_M, IGBT tail Q, nonlinear-capacitor q, saturable flux (empty
        // kinds: no-op)
        step::seed(history, hs, x);
        seed_held_machine_capacitors(graph, pool, dc.mask, opts.t_start, x,
                                     hs.get<pwl::PmsmMnaHistory>(), history);
        initial_mask = dc.mask;
        initial_mask_known = true;
    }
    // A resume's x IS the previous run's last solve; the snapshot
    // carries the mask it was stamped under (not diode_on +
    // switch_fn(t_start), which at a gate edge is the post-edge
    // circuit). Without one (hand-built / older snapshot) the row is
    // flagged unsolved below.
    if (!initial_mask_known && resume_snap != nullptr &&
        snapshot_stamped_mask(*resume_snap,
                              static_cast<Size>(graph.num_switches()),
                              initial_mask)) {
        initial_mask_known = true;
    }

    Vector b_extra(static_cast<Index>(state_size));

    // ---- v2.0 Phase 1: per-step workspace, allocated ONCE ----------------
    // (audit finding `per-step-heap-allocations`). Every buffer below was
    // previously constructed fresh inside the step loop — 6-10 allocator
    // round-trips per step. Hoisted here, per-step use is assignment /
    // clear() into retained capacity: on the LINEAR trapezoidal path the
    // steady-state loop performs zero heap allocations outside sample
    // recording. (The Newton nonlinear-refresh solve and the deliberately
    // uncached BDF1 comparison path still allocate per call — out of the
    // Phase-1 zero-alloc scope.)
    Vector x_prev;                                  // pre-step state snapshot
    pwl::PwlSegment retry_seg;                      // off-nominal-dt companion
    pwl::NewtonWorkspace newton_ws;   // one Newton analysis per pattern per run
    newton_ws.deep_backtrack = true;  // buck_igbt's step 2-cycle at 7.8e-6 s (nonlinear_solve.hpp)
    // add-variable-nominal-and-units 5.2: declared nominals widen each unknown's Newton step
    // test to tol_dx * max(1, nu_k) (NewtonWorkspace::dx_scale); the DC point keeps its own
    // absolute test. Out of line: it runs once.
    [&]() PULSIM_STEP_DRIVER {
        if (opts.nominal.nu.size() == state_size) {
            newton_ws.dx_scale = Eigen::Map<const Vector>(opts.nominal.nu.data(),
                static_cast<Index>(state_size)).cwiseMax(Real{1});
            // no kinds given (a raw caller): one kind, the whole iterate
            newton_ws.dx_kind.assign(state_size, 0);
            if (opts.nominal.kind.size() == state_size) {
                newton_ws.dx_kind.assign(opts.nominal.kind.begin(), opts.nominal.kind.end());
            }
            const std::size_t n_kinds = std::size_t{1} + *std::ranges::max_element(newton_ws.dx_kind);
            newton_ws.dx_kind_now.assign(n_kinds, Real{0});
            newton_ws.dx_kind_peak.assign(n_kinds, Real{0});
            // the weak conductance of each row, 1e-6 * rho / nu (tasks 4.2): the island test
            newton_ws.dx_weak_g = Vector::Constant(static_cast<Index>(state_size), Real{1e-6});
            if (opts.nominal.rho.size() == state_size) {
                for (Size k = 0; k < state_size; ++k) {
                    newton_ws.dx_weak_g[static_cast<Index>(k)] *= opts.nominal.rho[k] / opts.nominal.nu[k];
                }
            }
        }
    }();
    const sparse::Matrix* sens_J_lin = nullptr;   // the last Newton solve's J_lin
    // add-parameter-sensitivities group 5: the stage recurrence (step/
    // sensitivity.hpp); off (no params) it is one test per step.
    step::StageSensitivity sens{graph, pool, opts.sensitivities, "pwl",
                                opts.tol_newton_dx};
    if (sens.on() && (resume_from != nullptr || start_from_dc_op)) {
        throw UnsupportedError("pwl", "sensitivities", "", "",
            resume_from != nullptr
                ? "sensitivities with resume_from: the sensitivity state is not "
                  "part of a snapshot; run from the start."
                : "sensitivities with start_from_dc_op: the DC point depends on "
                  "the parameters and its derivative is not carried; start "
                  "from a parameter-free state.");
    }
    std::vector<Real> history_snap;                 // rollback: (v_prev, i_prev) pairs
    // Phase 4 C.1 — the Coss rolls back with everything else. The
    // saturable inductor cannot, which is the second reason it
    // refuses a variable step; this device was given the
    // capability up front rather than as a follow-up.
    pwl::StatefulHistories::Snapshot hs_snap;   // V3 rollback point
    std::vector<bool> diodes_snap;                  // V3 diode-bit snapshot
    std::vector<bool> last_solved_bits;             // breach re-sync bits
    // Restart stage-1 state, kept for the stage-2 fallback (see
    // run_restart): x1, its diode bits and the histories at x0.
    Vector rs_x1, rs_x2;
    Vector kink_xb, kink_xc;   // a kink piece's backward-Euler re-take and its mode-corrected end
    std::vector<Real> kink_hw;
    bool kink_moved = false;   // the last run_restart's end row was mode-corrected (the lines' charge)
    Vector kink_q;   // that piece's state quadrature per unit time, ∫x/h (the lines' start)
    Real rs_t1 = 0;   // rs_x1's time (t_from + γh)
    // F-Z-11: the uncut restart (sub)step, kept while its other flips are located
    Vector rk_x, rk_b;
    std::vector<Real> rk_h;
    pwl::StatefulHistories::Snapshot rk_hs;
    std::vector<bool> rk_bits, rk_lsb;
    Vector edge_xl;   // the edge's mode decision: a linearized solve (decide_edge_mode)
    std::vector<bool> edge_bits;   // the diode bits after its stage
    std::vector<bool> rs_bits, rs_bits2, rs_bits_be, rs_solved2;
    std::vector<bool> rs_bits0;   // the diode bits at stage 1's start
    std::vector<bool> rs_bits_band;   // the settle's bits with the noise-band holds
    Vector band_x0;   // a restart piece's start: its cut
    Size band_k = static_cast<Size>(-1);   // the step (k_reached) whose restart piece set band_x0
    // The diode bits after stage 1 of a restart that starts at the step
    // start: a branch-form flip already there was forced at t_prev.
    std::vector<bool> rs_bits_first;
    bool rs_first_valid = false;
    std::vector<Real> rs_hist;
    pwl::StatefulHistories::Snapshot rs_hs;
    // Consistent initialisation at a restart (release group A, F-5-1/F-3-3):
    // stage 1 (x1), the histories at x0, the stage's b_extra and the history
    // parts of it; the impulse records owed by the attempt (written in the
    // record phase); and the event's right limit x0+ at event_rl_t (NaN: none
    // this step), for the event-sample storage to read.
    Vector ip_x1, ip_b, ip_h0, ip_h1, ip_x2, ip_x3f, ip_x2m, ip_s2, ip_s3;
    std::vector<Real> ip_hist, ip_d, ip_r, ip_nc, ip_sl;
    // an ideal element's jump J (consistent_start), for the record of its fast part
    // J − J_i at the step's commit (the tracker's mode)
    struct IdealJump {
        Real t = 0;
        std::vector<Real> j;
        std::vector<char> move;
    };
    std::vector<IdealJump> ideal_pending;
    // the jump's vector series (consistent_start): the reading's x3, the later
    // stages and their sources; the start mode's probe (ip_y1, ip_bits1, ip_m1)
    Vector ip_x3m, ip_xk, ip_sk, ip_y1, ip_y2, ip_w, ip_c, ip_g, ip_c_ok;
    std::vector<Vector> ip_xs;   // the series' stages 4, 5, …
    DenseMatrix ip_Dw;
    std::vector<Real> ip_m1, ip_f0, ip_s0, ip_s0v;
    std::vector<Size> ip_js;
    std::vector<bool> ip_bits1;
    // An ideal element's jump (the tracker records it): stage 1 from x0+ for
    // the step's lines only (ln_pre), the run keeps its own stage 1.
    Vector ln_x1;
    std::vector<Real> ln_v0;
    std::vector<bool> ln_bits;
    bool ln_pre = false;
    pwl::StatefulHistories::Snapshot ip_hs;
    // the restart probe's last stage end, and the affine kinds' charges rebuilt from it with
    // that solve's coefficients (Lauritzen q_M, then the IGBT tails' Q)
    Vector ip_last;
    bool ip_last_ok = false;
    std::vector<Real> ip_q;
    std::vector<solver::ReinitRecord> impulse_pending;
    Vector event_rl_x;
    // F-SB-1 (event_right_limit): the probe's verdict for the right limit
    // (a jump; an ideal element's), the moved histories (ip_hist stays at
    // x0), and
    // the right-limit solve's scratch.
    bool ip_jump = false, ip_struct = false, ip_moved = false;
    bool ip_kink = false;   // consistent_start skipped the probe at a located V_f = 0 flip (F-Z-16)
    bool ip_ev = false;     // the restart's interval starts at a time event (run_restart's ev)
    // the nonlinear capacitors consistent_start carried: (k, v0, q0) at x0
    std::vector<std::tuple<Size, Real, Real>> rl_nc0, rl_sl0;
    std::vector<Real> ip_hist_p, rl_hist, rl_hw, rl_hcur;
    Vector rl_x1, rl_b0, rl_b, rl_bs, rl_h, rl_xa, rl_xb, rl_rr, rl_dx;
    std::vector<Real> rl_ncq, rl_slq;
    std::vector<Size> rl_pin;
    std::vector<std::pair<Size, Real>> rl_dep_x;
    std::vector<Index> rl_dep;
    // event_right_limit's inductor cut-sets (mark_cuts): unpinned entries, and its scratch
    std::vector<char> rl_cut;
    std::vector<Index> rl_ent, rl_uf, rl_ka, rl_kb;
    std::vector<Index> rl_uf0, rl_sw;   // the mode-independent joins (roots), the Switch branches
    std::vector<char> rl_swl;           // per rl_sw entry: its OFF state leaks (g_off > 0)
    std::vector<Real> rl_swg;           // per rl_sw entry: its OFF conductance
    bool rl_opaque = false;
    bool rl_nokcl = false;   // a held set no conductance touches misses KCL: the row is none
    Real rl_gmax = 0;   // the largest resistor / VCCS / gyrator conductance (mark_cuts, once)
    topology::SwitchStateMask rl_mk;   // the mode mark_cuts last read (rl_mk_ok: still valid)
    bool rl_mk_ok = false;
    // mark_cuts per mode met: the inductors (entry, its from / to set's root) with an end in
    // a set of two or more inductor ends other than ground's (the mode's candidates)
    struct RlModeSets {
        topology::SwitchStateMask mask;
        Index rg = 0;   // ground's set
        std::vector<std::array<Index, 3>> mem;
        std::vector<char> leak;   // per root: an OFF switch / diode with g_off > 0 touches it
        std::vector<Real> gl;     // per root: the OFF conductances that touch it, summed
    };
    std::vector<RlModeSets> rl_modes;
    RlModeSets rl_md;   // (a mode past the table's 64)
    std::vector<Real> rl_cs, rl_cm, rl_cb;
    std::vector<char> rl_l1;   // per inductor entry: held in a one-inductor leak set (leak1)
    std::vector<int> rl_cn;
    Index rl_nset = 0;
    bool rl_rich = false;   // event_right_limit's row may be 2·x(ε) − x(2ε) (pinned_rich)
    bool rl_rich_x = false;   // refined() took that extrapolation
    std::vector<Real> rl_c2, rl_cr;   // capacitor currents: the 2ε solve's, the extrapolated row's
    Vector rl_x2, rl_x4;
    std::vector<bool> rl_bits, rl_lsb, rl_abits, rl_ebits;
    // a LOCATED diode crossing (split_step): its time, the post-event bits,
    // whether only V_f = 0 diodes flip (vf0) and nothing else coincides
    // (pure), and whether it was landed on the step end b (at_b). One
    // object: the per-step closures capture one reference.
    struct RlLoc {
        Real t = std::numeric_limits<Real>::quiet_NaN();
        bool vf0 = false, pure = false, at_b = false, off = false;
        bool moved = false;   // move_to_crossing moved it (split only): not a fallback
        // taken at a step end farther than the snap from its crossing (piece_min): its
        // leftover current, if not moved, reads through 1/g_off at the right limit
        bool late = false;
        Real lo = 0;          // the leftover current move_to_crossing took off the diode
        std::vector<bool> bits, pre;   // pre: the bits before the located flips
    } rl_loc, rl_loc0;        // rl_loc0: restart_lined's copy (a discarded cut restores it)
    bool rl_unpub = false;    // event_right_limit's row is not published (RlLoc::late)
    // the (sub)step that starts where a located flip's piece ended (run_restart's B):
    // that flip's bits, for the kink test there too
    Real kink_next_t = std::numeric_limits<Real>::quiet_NaN();
    Size kink_gen = 0;   // counts writes of kink_bits (a discarded cut's restore checks it)
    std::vector<bool> kink_bits, kink_pre;
    // the interval (a, b] that starts ON rl_loc's located crossing: 'lcp' keeps
    // its located flips there (keep_located_crossing)
    Real loc_keep_a = std::numeric_limits<Real>::quiet_NaN(), loc_keep_b = loc_keep_a;
    Size cu_try = 0;          // the unmoved counters at a split step's start (dt retry)
    Real cut_try = 0;
    // The states a located V_f = 0 turn-off moves to its crossing
    // (move_to_crossing): the uncoupled linear inductors the turn-off pins
    // (slope v_L/L; a capacitor's rate is continuous there). A coupled winding's di/dt is L⁻¹v over the coupling, a
    // nonlinear C's or a saturable core's is its own law: such a circuit
    // moves none (a partial move breaks the states' consistency) and keeps
    // the locator's leftover, the pre-fix behaviour (|i| <= its slope·snap·dt).
    const bool rl_movable = !nl_refresh_effective && history.transformer_couplings().empty();
    // A diode turn-off located inside a restart step's stage 2 (run_restart:
    // the step is cut there, restart_lined): armed by restart_lined only;
    // t (NaN: none), the post-event bits, and restart_lined's entry state.
    struct RsCut {
        bool arm = false, vf0 = false;   // vf0: only V_f = 0, ungated diodes flip
        bool off = false;                // a turn-off among the cut's flips
        bool piece1 = false;             // run_restart is the cut's first piece
        bool rest = false;               // run_restart is the cut's second piece (from the crossing)
        bool track = false;              // piece 1's stage 2: record every solved mask's moves
        std::vector<bool> moved;         // bits any solved mask moved off stage 1's (track)
        Size n_tracked = 0;              // the solves it saw
        bool kink = false;               // the cut ends a ramp (consistent_start), not a diode's
        Size kink_k = 0;                 // that ramp's history entry
        Real kink_r = 0;                 // and its starting rate ẋ(0+)
        Real kink_s = 0;                 // and the value it comes to rest at
        Real t = std::numeric_limits<Real>::quiet_NaN();
        std::vector<bool> bits, b0, lsb0, pre, live, on;   // pre: the bits before the cut's flips; live, on: scratch
        Vector x0, x_end;
        std::vector<Real> h0;
        pwl::StatefulHistories::Snapshot hs0;
    } rs_cut;
    // A diode sign a restart step cannot judge (substep_judge): armed by restart_lined's
    // top-level pass only (never inside its own sub-steps: one level), the reading
    // that sizes the sub-steps (substep_run)
    struct RsSub {
        bool arm = false, in = false, want = false;
        bool cap = false;   // the next substep_run takes 2^max_dt_halvings pieces (gate ramp)
        bool prod = false;   // inrush_judge's: pieces of z_s <= 0.05 (a product's line, not a sign)
        Real prod_end = -1;   // the end of the last step inrush_judge sub-stepped (its tail continues)
        Real f0 = 0;          // that inrush's largest amplitude (the scale of its state error)
        Real e_acc = 0;       // and the energy (integral of s^2) its sub-stepped steps carried
        bool inner = false;   // a piece after substep_run's first: it starts at no event
        Real z = 0;     // the fast mode's z = λh over the whole (sub)step
        Real f = 0;     // its amplitude on the judged diode's crossing signal
        Real tol = 0;   // that signal's noise band (events::held_tolerance)
    } rs_sub;
    // inrush_judge is on by default (round 64a-10: no reading moves away from dsed, two move
    // toward it; +1.0 % instructions at worst on the references it does not touch; no cell of
    // the device x h/tau energy matrix worse). PULSIM_INRUSH_SUBSTEP=0 in the environment is
    // the off switch (any other value: on).
    struct InrushOpt {
        bool on = true;
        Real state = Real{1e-4}, prod = Real{1e-3}, zmin = Real{-0.2};
    } inrush_opt;
    if (const char* e = std::getenv("PULSIM_INRUSH_SUBSTEP")) inrush_opt.on = !(e[0] == '0' && e[1] == 0);
    // event_right_limit's pin (Anderson): buffers sized once per run
    Vector rlp_u, rlp_r, rlp_g, rlp_r0, rlp_g0, rlp_sc, rlp_rs, rlp_gam, rlp_ua;
    std::array<Real, 24> rl_rn{};   // the right limit's scaled residual per pass (its stall test)
    DenseMatrix rlp_dr, rlp_dg;
    pwl::StatefulHistories::Snapshot rl_hs;
    // The OFF state's leakage conductance in total (conductance-form
    // switches and diodes): the restart rule's current resolution
    // (`consistent_start`).
    const Real g_leak = [&] {
        Real g = 0;
        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
            if (!pool.is_registered(bi)) continue;
            if (pool.kind_of(bi) == pwl::DevicePool::StoredKind::Switch) {
                g += pool.switch_g_off(bi);
            }
        }
        for (const auto& d : diodes.entries()) g += d.g_off;
        return g;
    }();
    // ...and per device (its nodes and g_off), with each node's galvanic island (joined by
    // every branch, not through ground): the voltages a device's leak can see
    struct LeakBranch { Index from, to; Real g; };
    const std::vector<LeakBranch> leak_br = [&] {
        std::vector<LeakBranch> v;
        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
            if (!pool.is_registered(bi)) continue;
            if (pool.kind_of(bi) == pwl::DevicePool::StoredKind::Switch) {
                v.push_back({graph.branch(bi).from, graph.branch(bi).to, pool.switch_g_off(bi)});
            }
        }
        for (const auto& d : diodes.entries()) v.push_back({d.from, d.to, d.g_off});
        return v;
    }();
    const std::vector<Index> leak_island = [&] {
        std::vector<Index> up(static_cast<Size>(graph.num_nodes()));
        std::iota(up.begin(), up.end(), Index{0});
        auto find = [&](Index a) {   // path halving: same roots, near-linear on long chains
            while (up[static_cast<Size>(a)] != a)
                a = up[static_cast<Size>(a)] = up[static_cast<Size>(up[static_cast<Size>(a)])];
            return a;
        };
        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
            const auto& br = graph.branch(bi);
            if (stamping::node_is_active(br.from) && stamping::node_is_active(br.to)) {
                up[static_cast<Size>(find(br.from))] = find(br.to);
            }
        }
        for (Index n = 0; n < graph.num_nodes(); ++n) up[static_cast<Size>(n)] = find(n);
        return up;
    }();
    std::vector<Real> leak_vmax;
    // F-Z-11: that resolution on the far side of a gyrator (a winding's
    // magnetic network): a port-1 current floor i is a port-2 MMF floor i/g,
    // per node of port 2's island (ground excluded). Without it a permeance
    // read a leakage-level flux as a jump its equivalent inductor did not.
    const std::vector<Real> gyr_floor = [&] {
        std::vector<Real> f(static_cast<Size>(graph.num_nodes()), Real{0});
        std::vector<Index> todo;
        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
            if (!pool.is_registered(bi) ||
                pool.kind_of(bi) != pwl::DevicePool::StoredKind::Gyrator) continue;
            const Real g = std::abs(pool.gyrator_params(bi).g);
            if (!(g > Real{0})) continue;
            const Real s = Real{1} / g;
            const auto& br = graph.branch(bi);
            todo.assign({br.from, br.to});
            while (!todo.empty()) {
                const Index n = todo.back();
                todo.pop_back();
                if (n < 0 || n >= graph.num_nodes() || f[static_cast<Size>(n)] >= s) continue;
                f[static_cast<Size>(n)] = s;
                for (const Index b : graph.branches_of(n)) {
                    todo.push_back(graph.branch(b).from);
                    todo.push_back(graph.branch(b).to);
                }
            }
        }
        return f;
    }();
    Real event_rl_t = std::numeric_limits<Real>::quiet_NaN();
    // probes 3.1: the post side the fixed default path's right limit reads
    // the sources on (a jump inside its step; NaN: event_right_limit's own)
    Real rl_src_at = std::numeric_limits<Real>::quiet_NaN();
    std::vector<Real> rlf_hist, rlf_c;
    std::vector<bool> rlf_bits;
    Vector rlf_x;
    topology::SwitchStateMask rlf_m;
    std::vector<CommutationEvent> step_events;      // per-step event scratch
    std::vector<bool> post_event_bits;              // event-split scratch
    std::vector<bool> decided_bits;                 // the split's decided mode
    // add-fixed-step-event-splitting workspace: the step's first solve
    // (pre-event bits) and its mask, the located gate/source events,
    // the diode events located in the step.
    Vector x_first;
    Vector loc_xt;   // the split locator's trial at a refined instant
    topology::SwitchStateMask mask_first(
        static_cast<std::size_t>(graph.num_switches()));
    constexpr Size kMaxStepEvents = 8;
    std::array<Real, kMaxStepEvents> ev_t{};
    // The gate sample of the interval that starts at ev_t[i]: the LAST
    // event of a cluster merged within `snap` (review M1).
    std::array<Real, kMaxStepEvents> ev_s{};
    // F-T-2: the oracle's answer is the first edge strictly after s, or +inf; NaN, -inf and
    // an instant at or before s are refused by name, as trbdf2 and dsed refuse them
    auto next_edge = [&](Real s) PULSIM_STEP_DRIVER -> Real {
        return events::require_after(s, next_edge_fn(s), events::Kind::GateEdge);
    };
    // the split with pulse ramps: the step's hard events (gate edges, jumps); a cluster of
    // ramp corners only is not a time event, its interval starts from a continuous state
    std::array<Real, kMaxStepEvents> ev_h{};
    Size n_ev_h = 0;
    std::vector<CommutationEvent> split_events;
    split_events.reserve(8);
    std::vector<Real> cross_scratch;
    std::vector<Index> island;          // the split's floating islands
    std::vector<char> off_branch;
    std::vector<Index> partner;         // locate_islands: a lone turn-on's partner -> that diode
    Index lone_j = -1;                  // that diode
    int float_islands = -1;             // floating islands with every diode OFF (-1: not counted yet)
    std::vector<Real> kcl_i, kcl_g;     // lone_island_kcl: per island root, its OFF diodes' current and g_off
    Vector be_user;                     // the last b_extra_fn value (lone_island_kcl's injected current)
    Vector kcl_b;                       // lone_island_kcl: the node rows' injected currents
    std::vector<Index> island_kcl;      // solve_island_kcl: its own islands (`island` is the locator's)
    std::vector<bool> kcl_bits;         // and the bits it builds them from
    // the last two gate edges a step's scan passed (the leak1 row's resolved scale; the scan runs
    // ahead of the step's events, so an event before the last edge reads the one before it)
    Real last_edge_t = opts.t_start, prev_edge_t = opts.t_start;
    auto note_edge = [&](Real e) { if (e > last_edge_t) { prev_edge_t = last_edge_t; last_edge_t = e; } };
    Real edge_from = std::numeric_limits<Real>::infinity();   // oracle memo:
    Real edge_next = -std::numeric_limits<Real>::infinity();  // first edge after edge_from
    // The mask of the LAST solve that produced x — recorded with
    // each stored sample (SimulationResult::switch_state_bits).
    topology::SwitchStateMask stamped_mask(
        static_cast<std::size_t>(graph.num_switches()));
    // Whether `stamped_mask` is the mask x was solved under (false
    // only while x is still a seeded, unsolved sample 0) — what
    // final_snapshot.stamped_mask carries.
    bool stamped_known = false;
    // add-pwl-igbt-and-thyristor: the stamped mask at the step start,
    // so a gated device's commutation record follows its stamped state.
    topology::SwitchStateMask gated_prev_stamp = stamped_mask;
    // F-Z-14: the same for a branch-form diode's flip — whether the step
    // starts at a gate edge (its gate bits changed; the diode bits ignored)
    topology::SwitchStateMask ideal_prev_stamp = stamped_mask;
    bool ideal_prev_known = false;   // an unknown start stamp is no edge
    auto gate_edge_since = [&](const topology::SwitchStateMask& prev) {
        if (!ideal_prev_known) return false;
        const auto d = diodes.current_diode_mask();
        return !(combine_masks(stamped_mask, d, diode_owned) ==
                 combine_masks(prev, d, diode_owned));
    };
    // the conductance form's watched signal v_d − V_on
    auto branch_form_s = [](const pwl::DiodeEventState::DiodeEntry& e, const Vector& xs) {
        return e.law_voltage(xs, false) - models::SwitchedDiode::turn_on_voltage(e.params());
    };

    // Event-iteration cap. 0 disables iteration entirely
    // (matching Layer 5 V2 behaviour for regression testing).
    const Size max_iters = opts.max_event_iterations;

    // ---- add-complementarity-mode-selection on pwl (tasks 4.2, 4b.3, 6.3)
    // Every decision site (a step, a restart stage, a split sub-step, a
    // static step) can pose the LCP of its own diode k-port
    // (pwl/mode_ports.hpp): beside the settle ('shadow'), instead of it
    // ('lcp'), or after a settle that ended in a mode violating a diode's
    // law (the default guard). Not posed: Newton runs and branch-form
    // diodes ('shadow' / 'lcp' are refused there), max_event_iterations = 0.
    if (opts.mode_selection < 0 || opts.mode_selection > 2) {
        throw std::invalid_argument(
            "run_transient: mode_selection must be 0 (settle), 1 (shadow) or 2 (lcp)");
    }
    if (opts.mode_selection != 0 && !has_diodes) {
        throw UnsupportedError(
            "pwl", "mode_selection", "", "",
            "engine 'pwl': mode_selection decides PWL diodes and this circuit has "
            "none: nothing to select. Drop mode_selection.");
    }
    std::optional<pwl::PwlModePorts> mode_ports;
    events::ModeSelector mode_selector;
    events::PassivityClass mode_passivity;
    std::vector<std::string> mode_diode_names, mode_device_names;
    Vector mode_x0, mode_xj, mode_u, mode_xs;
    DenseMatrix mode_Z;
    std::vector<bool> mode_bits0, mode_bits;
    std::vector<char> mode_prev_on, mode_coords, mode_settled;
    // add-pwl-igbt-and-thyristor: the mode LCP and judge_mode know no gate
    // (they would turn a gate-off IGBT on), so gated circuits keep the settle.
    const bool has_gated = diodes.num_gated() > 0;
    if (opts.mode_selection != 0 && has_gated) {
        std::string gated_name;
        for (const auto& e : diodes.entries()) {
            if (e.gate != models::SwitchedDiode::Gate::None) {
                gated_name = std::string(graph.branch_name(e.branch_id));
                break;
            }
        }
        throw UnsupportedError(
            "pwl", "mode_selection", gated_name, "Diode",
            std::format("engine 'pwl': mode_selection with the gated device '{}' "
                        "(IGBT with reverse blocking, GTO, thyristor or TRIAC): the "
                        "complementarity port knows no gate. Drop mode_selection.",
                        gated_name));
    }
    if (has_diodes && (opts.mode_selection != 0 || (opts.mode_guard && !has_gated))) {
        mode_ports.emplace(cache, graph, pool, diodes);
        // A branch-form diode is a port of its own R_on (an ideal one is
        // posed OFF: task 6.1). The default guard stays off on such circuits:
        // it would change the numbers of a run that asked for nothing.
        const bool bf = !mode_ports->branch_form_diode().empty() && opts.mode_selection == 0;
        const char* mname = opts.mode_selection == 1 ? "shadow" : "lcp";
        if (opts.mode_selection != 0 && nl_refresh_effective) {
            throw UnsupportedError(
                "pwl", "mode_selection", "", "",
                std::format("engine 'pwl': mode_selection='{}' with a Newton device "
                            "in the circuit: the diode port model is linear, a Newton "
                            "device's stamp moves with its operating point. Drop "
                            "mode_selection.", mname));
        }
        if (opts.mode_selection != 0 && max_iters == 0) {
            throw UnsupportedError(
                "pwl", "mode_selection", "", "",
                std::format("engine 'pwl': mode_selection='{}' with "
                            "max_event_iterations=0: the diode modes are frozen, "
                            "nothing is decided. Drop mode_selection or allow event "
                            "iterations.", mname));
        }
        if (bf || nl_refresh_effective || max_iters == 0) {
            mode_ports.reset();
        } else {
            mode_passivity = pwl::passivity_of(graph, pool);
            mode_selector.passive = mode_passivity.passive();
            mode_selector.gauge_release = opts.mode_selection == 2;
            for (const auto& e : diodes.entries()) {
                mode_diode_names.push_back(pwl::branch_label(graph, e.branch_id));
                mode_device_names.emplace_back(graph.branch_name(e.branch_id));
            }
        }
    }
    result.mode_report.mode = mode_ports ? opts.mode_selection : 0;
    result.mode_report.passivity = mode_passivity.name();
    result.mode_report.passivity_device = mode_passivity.device;
    result.mode_report.passivity_kind = mode_passivity.kind;
    result.mode_guard.enabled =
        mode_ports.has_value() && opts.mode_guard && opts.mode_selection != 2;

    auto mode_mask_of = [&](const std::vector<char>& on) {
        topology::SwitchStateMask m(static_cast<std::size_t>(graph.num_switches()));
        const auto& es = diodes.entries();
        for (std::size_t j = 0; j < es.size(); ++j)
            if (on[j]) m.set(es[j].switch_idx, true);
        return m;
    };
    auto mode_str = [](const auto& on) {
        std::string s;
        for (const auto c : on) s += c ? '1' : '0';
        return s;
    };
    auto mode_kind = [&](Real for_dt, bool be) -> const char* {
        return for_dt <= Real{0} ? "static"
             : be ? "restart" : for_dt == opts.dt ? "step" : "substep";
    };
    auto mode_count_site = [](ModeReport& r, std::string_view kind) {
        if (kind == "step") ++r.sites_step;
        else if (kind == "restart") ++r.sites_restart;
        else if (kind == "substep") ++r.sites_substep;
        else ++r.sites_static;
    };
    auto mode_note = [](ModeReport& r, const events::ModeSelection& s) {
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
    };
    auto mode_failed = [](const events::ModeSelection& s) {
        return s.status != events::LcpStatus::Solution &&
               s.status != events::LcpStatus::Trivial;
    };
    // The site's start: x0 and the diode bits its first solve uses.
    auto mode_begin = [&]() {
        mode_x0 = x;
        diodes.snapshot_on_bits_into(mode_bits0);
    };
    // The LCP of the site J(gates + start bits, for_dt)·s = −(b_c + bx);
    // be: a restart stage (γ·h on the factor of 2γh); for_dt = 0: static.
    auto mode_select = [&](const topology::SwitchStateMask& gates, Real for_dt,
                           bool be, const Vector& bx, const Vector* x_site = nullptr) {
        const auto& es = diodes.entries();
        mode_prev_on.assign(es.size(), 0);
        for (std::size_t j = 0; j < es.size(); ++j) mode_prev_on[j] = mode_bits0[j] ? 1 : 0;
        const Real h_site = for_dt <= Real{0} ? Real{1} : be ? for_dt * Real{0.5} : for_dt;
        // Every pass, the selector's tie widenings included, is posed on the
        // site's own step (DECISIONS F2): the next site is one step away, and
        // a 100·h / 1e4·h backward-Euler look-ahead with the sources frozen
        // decided a floating bridge's ties on a trajectory that never happens.
        // pwl::select_site is the engine-neutral driver (trbdf2 hook: not yet).
        return pwl::select_site(
            mode_selector, *mode_ports, cache, diodes,
            [&](const std::vector<char>& on) {
                return combine_masks(gates, mode_mask_of(on), diode_owned);
            },
            mode_prev_on, mode_x0, for_dt, h_site, bx, mode_Z, mode_u, mode_xj, mode_coords,
            x_site);
    };
    // The quiet-site test of 'lcp' (DECISIONS #40): every diode's crossing
    // signal on the start solve `xs` clear of zero by kQuietBand of the
    // circuit scale (10× the selector's tie tolerance, with its σ·C_max/h
    // term): the LCP reads the same signals from the same solve.
    topology::SwitchStateMask mode_last_gates;
    bool mode_gates_known = false;
    Vector mode_xq, mode_xc;
    std::unordered_map<topology::SwitchStateMask, std::vector<bool>> mode_answers;
    // a hysteresis port (V_th > V_f) turns ON only past V_th on the START solve,
    // which a cached answer's own solve does not show: no answer cache then
    const bool mode_hysteresis = mode_ports.has_value() &&
        std::any_of(mode_ports->ports().begin(), mode_ports->ports().end(),
                    [](const events::DiodePort& p) { return p.V_th > p.V_f; });
    auto mode_quiet = [&](const std::vector<bool>& bits, const topology::SwitchStateMask& m,
                          Real for_dt, Real h, const Vector& bx, const Vector& xs) {
        constexpr Real kQuietBand = Real{1e-8};
        const Vector* xq = &xs;
        if (mode_ports->has_islands(m)) {
            mode_xq = xs;
            mode_ports->correct(m, for_dt, bx, mode_xq);
            xq = &mode_xq;
        }
        const auto sc = mode_ports->scale(mode_x0);
        const Real band_v = kQuietBand * sc.vscale;
        const Real band_i = kQuietBand * sc.iscale + band_v * sc.c_max / h;
        const auto& es = diodes.entries();
        for (std::size_t j = 0; j < es.size(); ++j) {
            const auto p = es[j].params();
            const bool on = bits[j];
            const Real v = es[j].law_voltage(*xq, on);
            if (on ? !(models::SwitchedDiode::branch_current(true, v, p) > band_i)
                   : !(v - models::SwitchedDiode::turn_on_voltage(p) < -band_v)) {
                return false;
            }
        }
        return true;
    };
    // 'lcp': the LCP decides the site; one solve under its mode. Returns
    // whether the mode changed from the start bits (DECISIONS #40). The start
    // mode is solved first (`x_start`: given by the caller, or solved here).
    //   * quiet site — any site whose start solve gives every diode's
    //     crossing signal (ON: the current; OFF: the gap to V_on) clear of
    //     zero by kQuietBand of the circuit scale, after the floating
    //     islands' KCL: the LCP's q is that start mode, nonnegative, so Lemke
    //     returns it with no pivot and the start solve is the step. With an
    //     ideal diode ON (posed open: Lemke pivots) only on a passive circuit,
    //     whose LCP has one solution.
    //   * cached site — the LCP's last answer from the same start mask, clear
    //     of the band on its own solve: kept on a passive circuit without
    //     ideal or hysteresis ports (one solution, and nothing held).
    //   * the LCP reads the port voltages from that solve (no ideal diode ON
    //     at the start: the LCP poses those cut out, another system) and,
    //     when it keeps the start mode, the start solve is the step.
    // Not on a static site whose nominal segment is not the cache's static
    // factor (other bits than solve_at's).
    // The interval after a located diode crossing (the split's, a cut's second
    // piece) starts ON that crossing, known only to the signal's noise band:
    // the located diode carries that time error's leftover (-2.7e-10 A on a
    // branch-form diode turned ON with five bridges, -2.6e-8 A with ten: its
    // partner's g_off·v_bus included), which
    // the LCP read as real and reverted; the next site flipped it back, and
    // the restart's ever shorter sub-steps (1e-13 s, below the OFF legs'
    // L·g_off = 0.2 ps pole) read microamps of history as kilovolts: five
    // paralleled bridges ended 1.35 V (dt 1e-7) / 3.06 V (5e-8) off, not
    // converging. As the settle (events::held_tolerance) and the exact
    // engine (keep_located_crossing_): when every port where the selection
    // departs from the start mode is a located flip reverted inside its band
    // on the start solve, the start mode stands. Returns whether it did.
    // The site at the interval's end, when it keeps, extends it once by 1.5 dt
    // (shortcut: one more grid step, not until the signal leaves the band; a
    // grazing turn-on slower than that at a finer dt is reverted as before): near a grazing
    // turn-on (v_D tangent to 0) the real current grows as (dv_D/dt)·τ²/(2L) and
    // outgrows the leftover only τ = sqrt(2L|i_left|/(dv_D/dt)) after the crossing,
    // more than one step at a fine dt (five bridges, dt 2.5e-8: -7.8e-8 A still at
    // 1.3 dt; the next step's LCP reverted it and the restart fell to 2.5e-14 s,
    // the bus 0.318 V off).
    auto keep_located_crossing = [&](std::vector<char>& on, const Vector& xs) PULSIM_STEP_DRIVER {
        const Size nd = diodes.entries().size();
        if (rl_loc.bits.size() != nd || rl_loc.pre.size() != nd || mode_bits0.size() != nd) return false;
        // an ON diode's band: also the run's current resolution, the total OFF
        // leakage at the circuit's voltage (consistent_start's): its partner's
        // g_off·v_bus flows through it (1.85e-7 A per OFF diode at 185 V)
        diodes.restore_on_bits(mode_bits0);   // the signals and bands of the start mode
        const Real band_i = g_leak * mode_ports->scale(mode_x0).vscale;
        bool departs = false;
        for (Size j = 0; j < nd; ++j) {
            if ((on[j] != 0) == mode_bits0[j]) continue;
            departs = true;
            const auto& e = diodes.entries()[j];
            const Real band = std::max(events::held_tolerance(diodes, j, xs),
                                       !e.is_on ? Real{0} : e.var >= 0 ? band_i
                                       : e.g_on > Real{0} ? band_i / e.g_on : Real{0});
            if (rl_loc.bits[j] == rl_loc.pre[j] || mode_bits0[j] != rl_loc.bits[j] ||
                !(std::abs(events::crossing_signal(diodes, j, xs)) <= band)) {
                return false;
            }
        }
        if (!departs) return false;
        for (Size j = 0; j < nd; ++j) on[j] = mode_bits0[j] ? 1 : 0;
        return true;
    };
    auto mode_lcp_site = [&](Real at_t, const char* kind,
                             const topology::SwitchStateMask& gates, Real for_dt,
                             bool be, const Vector& bx, auto&& solve,
                             const Vector* x_start = nullptr) {
        auto& r = result.mode_report;
        mode_count_site(r, kind);
        const auto start_mask = combine_masks(gates, diodes.current_diode_mask(), diode_owned);
        const bool same_gates = mode_gates_known && gates == mode_last_gates;
        mode_last_gates = gates;
        mode_gates_known = true;
        bool ideal_on = false;
        for (std::size_t j = 0; j < mode_bits0.size(); ++j)
            ideal_on = ideal_on || (mode_bits0[j] && mode_ports->ideal(j));
        // An ideal diode ON at a gate edge may close a loop with the new
        // gates (the CCM turn-on): its start mask is singular, and the LCP
        // poses it cut out anyway. With the previous site's gates the start
        // mask is the mask that site solved.
        if ((for_dt <= Real{0} && cache.dt() != Real{0}) || (ideal_on && !same_gates)) {
            x_start = nullptr;
        } else if (!x_start) {
            solve(start_mask, mode_xs);
            x_start = &mode_xs;
        }
        const Real h_site = for_dt <= Real{0} ? Real{1} : be ? for_dt * Real{0.5} : for_dt;
        // (a) the start mode, clear of the band: the LCP's answer
        if (x_start && (!ideal_on || mode_selector.passive) &&
            mode_quiet(mode_bits0, start_mask, for_dt, h_site, bx, *x_start)) {
            x = *x_start;
            // the step stores what the LCP decided on: the islands' KCL imposed
            // (F-2-3: a rounded common mode read a decided-OFF diode forward-biased)
            mode_ports->correct(start_mask, for_dt, bx, x);
            stamped_mask = start_mask;
            stamped_known = true;
            last_solved_bits = mode_bits0;
            ++r.quiet_sites;
            return false;
        }
        // (b) the LCP's last answer from this start mask (the active-set cache),
        // clear of the band on its own solve: the LCP's answer
        if (x_start && mode_selector.passive && !structure.active() && !mode_hysteresis) {
            const auto it = mode_answers.find(start_mask);
            if (it != mode_answers.end() && it->second != mode_bits0) {
                diodes.restore_on_bits(it->second);
                const auto cmask = combine_masks(gates, diodes.current_diode_mask(), diode_owned);
                solve(cmask, mode_xc);
                if (mode_quiet(it->second, cmask, for_dt, h_site, bx, mode_xc)) {
                    x = mode_xc;
                    mode_ports->correct(cmask, for_dt, bx, x);
                    mode_bits = it->second;
                    stamped_mask = cmask;
                    stamped_known = true;
                    last_solved_bits = mode_bits;
                    ++r.cached_sites;
                    return true;
                }
                diodes.restore_on_bits(mode_bits0);
            }
        }
        if (ideal_on) x_start = nullptr;
        auto sel = mode_select(gates, for_dt, be, bx, x_start);
        mode_note(r, sel);
        if (at_t > loc_keep_a && at_t <= loc_keep_b && x_start && !mode_failed(sel) &&
            keep_located_crossing(sel.on, *x_start)) {
            ++r.crossings_kept;
            // kept at the interval's end: the next grid site (at most a step on)
            // is judged again, once (the half step: grid times are t_start + k·dt,
            // not at_t + dt to the ulp; the site after that lies past it)
            if (at_t >= loc_keep_b) loc_keep_b = at_t + Real{1.5} * opts.dt;
        }
        r.port_solves = mode_ports->solves();
        r.port_matrices = mode_ports->port_builds();
        if (mode_failed(sel) && mode_Z.rows() == static_cast<Index>(mode_diode_names.size())) {
            // An ideal port shorted by a loop (Z_jj = 0) that the loop
            // forward-biases: refused by the name the settle's release uses.
            // (the selector's own short test: |Z_jj|·iscale <= tol_w)
            const auto sc = mode_ports->scale(mode_x0);
            const Real tol_w = mode_selector.tol * sc.vscale;
            for (std::size_t j = 0; j < mode_diode_names.size(); ++j) {
                const auto jj = static_cast<Index>(j);
                if (!mode_ports->ideal(j) || std::abs(mode_Z(jj, jj)) * sc.iscale > tol_w ||
                    !(mode_u[jj] - mode_ports->ports()[j].V_f > tol_w)) {
                    continue;
                }
                // name the loop: the posed mask with this diode closed
                std::string loop = mode_diode_names[j];
                if (structure.active()) {
                    std::vector<char> on_j = mode_coords;
                    on_j[j] = 1;
                    const auto& ms = structure.check(
                        combine_masks(gates, mode_mask_of(on_j), diode_owned), for_dt > Real{0});
                    const Index bj = diodes.entries()[j].branch_id;
                    for (std::size_t m = 0; m < ms.loop_diodes.size(); ++m)
                        if (ms.loop_diodes[m] == bj) loop = ms.loop_texts[m];
                }
                throw UnsupportedError(
                    "pwl", "ideal_voltage_loop", mode_device_names[j], "Diode",
                    std::format("engine 'pwl': at t = {} the ideal diode {} (R_on = 0) "
                                "closes a loop of voltage sources and closed ideal "
                                "elements (loop: {}) that forward-biases it by {} V "
                                "(mode_selection='lcp': no consistent mode): its "
                                "current is undefined. Give it R_on > 0.",
                                at_t, mode_diode_names[j], loop,
                                mode_u[jj] - mode_ports->ports()[j].V_f));
            }
            // No single port shorted: a loop through several ideal ports (each
            // posed open, none with Z_jj = 0) leaves the LCP a secondary ray.
            // Close every ideal port the posed network does not reverse-bias;
            // a loop among them is the refusal, named as the settle names it.
            if (structure.active() && sel.status == events::LcpStatus::SecondaryRay) {
                const auto sc = mode_ports->scale(mode_x0);
                const Real tol_w = mode_selector.tol * sc.vscale;
                const std::vector<char> on_f =
                    mode_selector.closure_candidate(mode_ports->ports(), mode_coords, tol_w);
                const auto& ms = structure.check(
                    combine_masks(gates, mode_mask_of(on_f), diode_owned), for_dt > Real{0});
                if (!ms.loop_diodes.empty()) {
                    const auto name = std::string(graph.branch_name(ms.loop_diodes.front()));
                    throw UnsupportedError(
                        "pwl", "ideal_voltage_loop", name, "Diode",
                        std::format("engine 'pwl': at t = {} the ideal diode {} (R_on = 0) "
                                    "closes a loop of voltage sources and closed ideal "
                                    "elements (loop: {}) that no mode of its diodes can "
                                    "carry (mode_selection='lcp': no consistent mode): its "
                                    "current is undefined. Give it R_on > 0.",
                                    at_t, name, ms.loop_texts.front()));
                }
            }
        }
        events::raise_if_refused(sel, "pwl", at_t, mode_diode_names, mode_passivity,
                                 &mode_device_names);
        mode_bits.assign(sel.on.begin(), sel.on.end());
        diodes.restore_on_bits(mode_bits);
        const auto mask = combine_masks(gates, diodes.current_diode_mask(), diode_owned);
        if (structure.active()) {
            // The LCP releases an ideal diode a loop reverse-biases (Z_jj = 0,
            // q_j > 0) and finds no mode when the loop forward-biases it, so a
            // loop diode left ON here is a defect, not a mode to release.
            const auto& ms = structure.check(mask, for_dt > Real{0});
            result.mode_structure_checks = structure.checks_run();
            if (!ms.loop_diodes.empty()) {
                throw UnsupportedError(
                    "pwl", "ideal_voltage_loop",
                    std::string(graph.branch_name(ms.loop_diodes.front())), "Diode",
                    std::format("engine 'pwl': at t = {} mode_selection='lcp' left the "
                                "ideal diode '{}' ON in a loop of voltage sources and "
                                "closed ideal elements (mode {}, loop: {}): its current "
                                "is undefined. Give it R_on > 0.",
                                at_t, graph.branch_name(ms.loop_diodes.front()),
                                mask.to_string(), ms.loop_texts.front()));
            }
        }
        if (x_start && mask == start_mask) {
            x = *x_start;                  // the start mode kept: its solve is the step
        } else {
            solve(mask, x);
        }
        mode_ports->correct(mask, for_dt, bx, x);
        stamped_mask = mask;
        stamped_known = true;
        last_solved_bits = mode_bits;
        if (x_start) {
            if (mode_answers.size() >= 256) mode_answers.clear();
            mode_answers[start_mask] = mode_bits;
        }
        if (mode_ports->judge_resolved(diodes, sel.on, mask, for_dt, bx, x,
                                       mode_ports->scale(mode_x0), mode_selector.tol) != 1) {
            ++r.inconsistent;
        }
        return mode_bits != mode_bits0;
    };
    // 'shadow': the LCP beside a finished settle; a different mode is
    // recorded with both candidates judged on the site's own solve.
    auto mode_shadow_site = [&](Real at_t, const char* kind,
                                const topology::SwitchStateMask& gates, Real for_dt,
                                bool be, const Vector& bx, Size rounds, bool cycle) {
        auto& r = result.mode_report;
        // No solve at this site: no settled mode to compare.
        if (last_solved_bits.size() != diodes.entries().size()) return;
        mode_count_site(r, kind);
        r.settle_rounds_total += rounds;
        if (cycle) ++r.mask_cycles;
        try {
            const auto sel = mode_select(gates, for_dt, be, bx);
            mode_note(r, sel);
            if (mode_failed(sel)) {
                ++r.errors;
                r.last_error = std::string(events::to_string(sel.status));
            } else {
                mode_settled.assign(last_solved_bits.begin(), last_solved_bits.end());
                if (sel.on != mode_settled) {
                    ModeDisagreement d;
                    d.t = at_t;
                    d.site = kind;
                    d.settle_mode = mode_str(mode_settled);
                    d.lcp_mode = mode_str(sel.on);
                    d.previous_mode = mode_str(mode_prev_on);
                    d.settle_rounds = rounds;
                    d.pivots = sel.pivots_total;
                    d.status = events::to_string(sel.status);
                    const auto sc = mode_ports->scale(mode_x0);
                    d.settle_consistent = pwl::judge_mode(
                        diodes, mode_settled, x, sc, mode_selector.tol, &d.settle_violation);
                    cache.solve_at(combine_masks(gates, mode_mask_of(sel.on), diode_owned),   // factor-reuse
                                   for_dt, bx, mode_xj);
                    d.lcp_consistent = pwl::judge_mode(
                        diodes, sel.on, mode_xj, sc, mode_selector.tol, &d.lcp_violation);
                    r.disagreements.push_back(std::move(d));
                }
            }
        } catch (const std::exception& e) {
            ++r.errors;
            r.last_error = e.what();
        }
        r.port_solves = mode_ports->solves();
        r.port_matrices = mode_ports->port_builds();
    };
    // The default guard: the settled mode judged on its own solve; one that
    // violates a diode's law is replaced by the LCP's when that one is
    // consistent. Returns true when it repaired.
    auto mode_guard_site = [&](Real at_t, const topology::SwitchStateMask& gates,
                               Real for_dt, bool be, const Vector& bx, auto&& solve) {
        auto& g = result.mode_guard;
        if (last_solved_bits.size() != diodes.entries().size()) return false;   // no solve
        mode_settled.assign(last_solved_bits.begin(), last_solved_bits.end());
        const auto sc = mode_ports->scale(mode_x0);
        Real viol = 0;
        int vj = -1;
        if (pwl::judge_mode(diodes, mode_settled, x, sc, mode_selector.tol, &viol, &vj) == 1)
            return false;
        events::ModeSelection sel;
        try {
            sel = mode_select(gates, for_dt, be, bx);
        } catch (const std::exception& e) {
            ++g.failed;
            g.lcp.last_error = e.what();
            return false;
        }
        mode_note(g.lcp, sel);
        g.lcp.port_solves = mode_ports->solves();
        g.lcp.port_matrices = mode_ports->port_builds();
        if (mode_failed(sel)) { ++g.failed; return false; }
        if (sel.on == mode_settled) { ++g.confirmed; return false; }
        const auto mask = combine_masks(gates, mode_mask_of(sel.on), diode_owned);
        solve(mask, mode_xj);
        if (pwl::judge_mode(diodes, sel.on, mode_xj, sc, mode_selector.tol) != 1) {
            ++g.failed;
            return false;
        }
        x = mode_xj;
        mode_bits.assign(sel.on.begin(), sel.on.end());
        diodes.restore_on_bits(mode_bits);
        last_solved_bits = mode_bits;
        stamped_mask = mask;
        stamped_known = true;
        ++g.repairs;
        g.repair_times.push_back(at_t);
        g.repair_diodes.push_back(vj >= 0 ? mode_diode_names[static_cast<std::size_t>(vj)]
                                          : std::string{});
        g.repair_violations.push_back(viol);
        return true;
    };

    // Built-in time-varying source detection + reusable b_extra buffers
    // (audit #6/#16), shared by BOTH the dynamic and static paths below. The
    // PWM/sine/pulse helpers otherwise allocate + zero a state-size vector AND
    // scan every branch on every step; detect ONCE which kinds the circuit
    // contains, then reuse buffers and skip absent kinds in the hot loops.
    // The (branch, row) lists and the per-row adds live in
    // step::SourceAccumulator (refactor-unified-transient-stepper group 1),
    // shared with the TR-BDF2 engine and the DSED adapter; this engine keeps
    // its own association with the history and b_extra_fn (DECISIONS 7, 21).
    step::SourceAccumulator src_acc{pool, graph};
    // add-controlled-source-set: sine / pulse / table current sources
    // (node rows, two per source: kept on the dense helper).
    const bool has_iwave = src_acc.has_current_waveforms();
    Vector be_iwave;
    const bool has_pwm = src_acc.has_pwm();
    const bool has_pulse = src_acc.has_pulse();
    // `src_t`: PWM/pulse sample time; `sine_t`: the sine's; `lb`: a
    // jumping source at `src_t` reads value_at(src_t − lb) (as the dense
    // passes did).
    auto add_source_rows = [&](Vector& b, Real src_t, Real sine_t,
                               Real lb) {
        src_acc.add_voltage_rows(pool, b, src_t, sine_t, lb);
    };

    // Is a smaller step even capable of helping? Reachability to
    // ground is a property of the GRAPH, not of dt, so a circuit
    // with a galvanically isolated subnet is singular at every step
    // size. Retrying one would burn the whole ladder and then bury
    // the named diagnostic Phase 1 built for exactly that failure
    // under a "could not be taken, even split into 64 sub-steps"
    // wrapper — which is the dead-rung defect Phase 2 B.2 removed
    // from the DC cascade, reintroduced here. Decide once, before
    // the loop, and let those circuits fail fast and legibly.
    //
    // A SATURABLE INDUCTOR used to disqualify the retry outright,
    // for two reasons that are both gone now.
    //
    // The first was that its stamp divided by `refresh_dt` while
    // that was pinned at opts.dt for the whole run, so a sub-step
    // would have assembled every capacitor and plain inductor at
    // 2C/sub_dt while the saturable one still used 2L/opts.dt — 64x
    // out at the bottom of the ladder — and committed the mixed-dt
    // answer as good. The Coss work (Phase 4 C.1) made `refresh_dt`
    // the ACTUAL step of every solve on every path, which fixed this
    // device too as a side effect; the refusal simply outlived it.
    //
    // The second was that `SaturableInductorHistory` had no
    // snapshot/restore, so a sub-step that advanced the flux and a
    // deeper halving that rolled back would leave the history at a
    // mid-step value with nothing able to undo it. It has both now,
    // and `sat_snap` is taken and restored alongside the other four.
    const bool dt_retry_can_help =
        opts.max_dt_halvings > 0 &&
        pwl::detail::components_without_ground(
            graph, [](const topology::Branch&) { return true; })
            .empty();

    // ---- update-fixed-step-loop-bookkeeping ----
    // The step's rollback snapshots are read only by the dt-retry ladder,
    // the restart rule's re-take and the split; without any of them they
    // are not taken (`rollback_snapshots` counts the ones that are).
    const bool may_roll_back = dt_retry_can_help ||
        opts.discontinuity_restart || opts.enable_substep_state_correction;
    // Event-iteration cycle scratch, hoisted (reset per iteration).
    events::MaskCycle<64> masks_seen;
    // `switch_fn` once per distinct solve time within an outer step:
    // the observer runs before the first read, so a schedule that is a
    // function of t and of observer-written state sees the same masks.
    constexpr Size kGateMemo = 16;
    std::array<Real, kGateMemo> gate_memo_t{};
    std::array<topology::SwitchStateMask, kGateMemo> gate_memo_m{};
    Size gate_memo_n = 0;
    auto gate_at = [&](Real tq) -> const topology::SwitchStateMask& {
        for (Size q = 0; q < gate_memo_n; ++q) {
            if (gate_memo_t[q] == tq) return gate_memo_m[q];
        }
        ++result.switch_fn_calls;
        const Size slot = gate_memo_n < kGateMemo ? gate_memo_n++
                                                  : kGateMemo - 1;
        gate_memo_t[slot] = tq;
        gate_memo_m[slot] = switch_fn(tq);
        return gate_memo_m[slot];
    };
    // Last nominal-dt segment, valid while the cache generation holds
    // (a lazy insert/eviction or a parametric refactor bumps it). A hit
    // still writes the LRU tick, so eviction order is unchanged.
    // The MNA-native machines' flux rows exist only in the Newton
    // refresh: their linear part is singular, so the cache cannot
    // factorise it and every nominal step failed into a dt/2 retry.
    // They take the assembled (unfactorised) carrier at every dt.
    const bool newton_only_rows = !pool.pmsm_mna_machines().empty() ||
                                  !pool.induction_machines().empty();
    topology::SwitchStateMask seg_memo_mask;
    const pwl::PwlSegment* seg_memo = nullptr;
    std::uint64_t seg_memo_gen = 0;
    auto nominal_segment =
        [&](const topology::SwitchStateMask& m) -> const pwl::PwlSegment& {
        if (seg_memo != nullptr && seg_memo_gen == cache.generation() &&
            seg_memo_mask == m) {
            cache.touch_segment(*seg_memo);
            return *seg_memo;
        }
        ++result.segment_searches;
        const auto& seg = cache.lookup(m);
        seg_memo = &seg;
        seg_memo_mask = m;
        seg_memo_gen = cache.generation();
        return seg;
    };

    // v2.0 Phase 2: one accumulator for the step's right-hand side,
    // used by the nominal step, by both halves of the sub-step
    // commutation correction, and by the dt-retry path. It was
    // duplicated three times before; the order of the terms is what
    // makes results bit-identical (trap history, then the user's
    // b_extra_fn, then only the built-in source kinds this circuit
    // actually contains), so having one copy of it is also the only
    // way to keep that promise honest.
    // add-discontinuity-restart-rule. With the rule a step that ENDS
    // on a source jump reads the source's left limit (the jump applies
    // from the next step, which restarts): value_at(t - left_by), far
    // above the pwm_phase snap and far below a plateau. 0 = off.
    const bool restart_rule = opts.discontinuity_restart;
    // Release group B: a rule run keeps event limits (a stored sample at a
    // jump is its left limit; the dynamic path adds its restart lines)
    // (every step stored: a decimated run keeps none rather than some)
    if (restart_rule && opts.store_every == 1) {
        result.has_event_limits = true;
        result.event_limit_width = static_cast<Size>(x.size());
        result.event_limit_switches = graph.num_switches();
    }
    const Real left_by = restart_rule ? opts.dt * Real{1e-3} : Real{0};
    // b_extra_fn's declared jumps (restart rule only), memoised: the
    // answer for `bj_from` stays valid until t passes `bj_next`.
    const bool has_b_jumps = restart_rule && static_cast<bool>(b_extra_next_jump);
    Real bj_from = std::numeric_limits<Real>::infinity();
    Real bj_next = -std::numeric_limits<Real>::infinity();
    auto b_jump_after = [&](Real t_q) {
        if (!(bj_from <= t_q && t_q < bj_next)) {
            bj_from = t_q;
            bj_next = b_extra_next_jump(t_q);
        }
        return bj_next;
    };
    // The time b_extra_fn is read at for a solve at `at_t`: its left
    // limit when a declared jump falls in (at_t - left_by, at_t].
    auto b_read_t = [&](Real at_t) {
        return has_b_jumps && b_jump_after(at_t - left_by) <= at_t
            ? at_t - left_by : at_t;
    };
    // add-fixed-step-event-splitting (validated above to imply the rule).
    const bool split = opts.enable_substep_state_correction;
    // Events this close to a step boundary are taken at it (design D4).
    const Real snap = opts.dt * opts.split_snap;
    // The shortest piece an event (a located diode crossing, a gate edge, a source
    // jump) may leave. A piece of h starts with a backward-Euler stage of γh: a
    // capacitor stamps C/(γh), and over a short piece every capacitor and source
    // ties its nodes, every inductor is open. An island so tied that has no tie to
    // ground (a floating bus) is held only through its weak links (resistors, OFF
    // switches and diodes): eliminating the C/(γh) entries leaves its common-mode
    // pivot g_hold (the island's driving-point conductance to ground) with an
    // absolute round-off of eps·C/(γh), a relative one of r = eps·C/(γh·g_hold),
    // and the common mode is off by r·v. Five paralleled bridges (2 mF bus, 1 MΩ to
    // ground, g_hold = 1e-6 S): r = 5.8 at γh = 7.6e-14 s, the start solve moved
    // the bus 3.4e5 V and every OFF diode turned on. A piece needs r <= 1/kPieceR,
    // h >= kPieceR·eps·C/(γ·g_hold) over the floating islands (C: an island's
    // largest); an event closer to a step end is taken at it. No floating island: 0.
    // Worst case for g_hold: switches and diodes OFF. A device this does not model
    // counts as a tie (its island is then held: the run as before). Only islands a
    // diode touches count: the common mode is algebraic (no state holds it), so its
    // round-off in one piece is gone at the next solve unless a diode reads it and
    // flips; an idle island (a 0.01 F / 1 GΩ one next to a pulsed rectifier) would
    // otherwise move every event by its 7.6e-7 s (2.13 V off, review 2026-12-01).
    const Real piece_min = [&]() PULSIM_STEP_DRIVER -> Real {
        using K = pwl::DevicePool::StoredKind;
        // no capacitor between two non-ground nodes: no floating island (and no allocation:
        // test_zero_alloc counts this run's one-off news)
        bool cand = false;
        for (const auto& e : history.entries()) cand = cand || (e.kind == K::Capacitor && e.from >= 0 && e.to >= 0);
        if (!cand) return Real{0};
        const Index nn = graph.num_nodes();
        std::vector<Index> up(static_cast<Size>(nn) + 1);   // union-find, slot nn = ground
        for (Index v = 0; v <= nn; ++v) up[static_cast<Size>(v)] = v;
        auto find = [&](Index v) {
            v = v >= 0 && v < nn ? v : nn;
            while (up[static_cast<Size>(v)] != v) v = up[static_cast<Size>(v)] = up[static_cast<Size>(up[static_cast<Size>(v)])];
            return v;
        };
        struct Link { Index a, b; Real g; };
        std::vector<Link> weak;
        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
            const auto& br = graph.branch(bi);
            const K k = pool.is_registered(bi) ? pool.kind_of(bi) : K::VoltageSource;
            if (k == K::Inductor || k == K::SaturableInductor || k == K::CurrentSource || k == K::Diode) continue;
            if (k == K::Resistor) {
                weak.push_back({br.from, br.to, pool.resistor_params(bi).G});
            } else if (k == K::Switch) {
                weak.push_back({br.from, br.to, pool.switch_g_off(bi)});
            } else {
                up[static_cast<Size>(find(br.from))] = find(br.to);
            }
        }
        for (const auto& d : diodes.entries()) weak.push_back({d.from, d.to, d.g_off});
        const Index g0 = find(nn);
        std::vector<char> read(static_cast<Size>(nn) + 1, 0);   // islands a diode touches
        for (const auto& d : diodes.entries()) read[static_cast<Size>(find(d.from))] = read[static_cast<Size>(find(d.to))] = 1;
        // the floating islands' largest capacitor
        std::vector<Real> cmax(static_cast<Size>(nn) + 1, Real{0});
        bool any = false;
        for (const auto& e : history.entries()) {
            if (e.kind != K::Capacitor) continue;
            const Index r = find(e.from);
            if (r == g0 || !read[static_cast<Size>(r)]) continue;
            cmax[static_cast<Size>(r)] = std::max(cmax[static_cast<Size>(r)], e.C_or_L);
            any = true;
        }
        if (!any) return Real{0};
        // the weak network between islands; only islands it joins to ground are held
        std::vector<Index> id(static_cast<Size>(nn) + 1, -1);
        std::vector<std::vector<Index>> adj(static_cast<Size>(nn) + 1);
        for (auto& l : weak) {
            l.a = find(l.a);
            l.b = find(l.b);
            if (l.a == l.b || !(l.g > Real{0})) continue;
            adj[static_cast<Size>(l.a)].push_back(l.b);
            adj[static_cast<Size>(l.b)].push_back(l.a);
        }
        Index k = 0;
        std::vector<Index> todo{g0};
        id[static_cast<Size>(g0)] = nn;   // reached, not an unknown
        while (!todo.empty()) {
            const Index r = todo.back();
            todo.pop_back();
            for (const Index s : adj[static_cast<Size>(r)]) {
                if (id[static_cast<Size>(s)] != -1) continue;
                id[static_cast<Size>(s)] = k++;
                todo.push_back(s);
            }
        }
        if (k == 0) return Real{0};
        // the islands' Laplacian with ground eliminated (SPD on the reached set)
        std::vector<Eigen::Triplet<Real>> tr;
        for (const auto& l : weak) {
            if (l.a == l.b || !(l.g > Real{0})) continue;
            const Index ia = id[static_cast<Size>(l.a)], ib = id[static_cast<Size>(l.b)];
            if (ia == -1) continue;   // a component ground does not reach
            if (ia != nn) tr.emplace_back(ia, ia, l.g);
            if (ib != nn) tr.emplace_back(ib, ib, l.g);
            if (ia != nn && ib != nn) {
                tr.emplace_back(ia, ib, -l.g);
                tr.emplace_back(ib, ia, -l.g);
            }
        }
        Eigen::SparseMatrix<Real> lap(k, k);
        lap.setFromTriplets(tr.begin(), tr.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<Real>> ldlt(lap);
        if (ldlt.info() != Eigen::Success) return Real{0};
        Real worst = 0;   // max over held floating islands of C / g_hold
        Vector e1 = Vector::Zero(k);
        for (Index r = 0; r < nn; ++r) {
            const Index i = id[static_cast<Size>(r)];
            if (!(cmax[static_cast<Size>(r)] > Real{0}) || i < 0 || i == nn) continue;
            e1.setZero();
            e1[i] = Real{1};
            const Real v = ldlt.solve(e1)[i];   // 1 / g_hold
            if (v > Real{0} && std::isfinite(v)) worst = std::max(worst, cmax[static_cast<Size>(r)] * v);
        }
        // r <= 1 %: measured (DECISIONS); at r = 0.09 ten bridges' sub-steps swung the common
        // mode 88 V in one step, at 1e-3 a 0.1 F rectifier's crossings snapped to its split-off reading
        constexpr Real kPieceR = 100;
        const Real m = kPieceR * std::numeric_limits<Real>::epsilon() * worst / step::RestartPolicy::kGamma;
        if (split || restart_rule) result.split_piece_min_dt = m / opts.dt;
        return m;
    }();
    const Real snap_piece = std::max(snap, piece_min);
    // A floating island no diode touches sets no piece minimum (above), so a short piece's
    // C/(γh) stamps lose its common mode at assembly (2 mF held by 2 µS, a 3 ps piece: the
    // stored sample 2.0 V off). The common mode is algebraic: summed over an island, its
    // capacitor and tie stamps cancel exactly and what is left, Σ crossing currents = 0,
    // holds at any h in any integrator when no current is injected into a node row (cm_on
    // refuses b_extra_fn and loss ports). After each piece of a cut step island_cm solves
    // that sum for the islands' uniform shifts α (L·α = R, L the Laplacian of the weak links:
    // one exact Newton step, the links being linear) and removes them. Only a weak component
    // (islands joined by resistors, ground excluded) that holds a floating capacitor, reaches
    // ground and has on it only ties (capacitors, voltage sources), resistors and inductors that
    // sit inside an island or bring an untied node into it, in a run whose devices all have their two ends as
    // their only nodes (no gate, sense or control node). Such an inductor shifts with the
    // island (its node's resistors must stay in it); 028303ff read an inductor's current as a
    // crossing current and shifted its ends apart, which moved the current that carries the
    // stage's error (a winding from p to ground read 0.979 V where the uncorrected run read
    // −0.723 V), so an inductor to ground or between two tied islands still disables it.
    step::IslandCommonMode cm;
    const bool cm_on = [&]() PULSIM_STEP_DRIVER -> bool {
        // a current injected into a node row (b_extra_fn; a loss port's heat into a thermal
        // node) is not in the resistors' sum: the shift would remove the common mode it
        // sets (review: 10 uA into p read 50 V for 55 V on every cut step)
        if (!split) return false;
        // such a run, and an island the rule refuses, keeps the lost common mode: noted
        return cm.setup(graph, pool, history, diodes,
                        b_extra_fn ? "a b_extra_fn" : !pool.device_losses().empty() ? "device losses" : nullptr,
                        &result.floating_island_notes);
    }();
    // the islands' summed KCL at x, then their shifts (see step/island_cm.hpp)
    auto island_cm = [&]() PULSIM_STEP_DRIVER { cm.apply(x, pool); };
    // the restart rule's gate sample without the split (F-SB-2): just past
    // mid-step back from its end, so an edge inside the step takes effect at
    // the nearer boundary (a tie at mid-step: the end). 0.5 + 1e-4, not 0.51:
    // 0.51 sent an edge at 0.49-0.5 h to the farther point (RL error -6.13e-3
    // at 0.495 h vs +5.95e-3 at 0.49 h, dt 2 us); 1e-4 h stays far above a
    // closure's 1e-9-of-a-period band. The step end (t - dt/100) dropped
    // every pulse narrower than a step that starts on the grid (the
    // closed-loop boost's 5 % duty floor: 0 % applied, 0.216 against trbdf2)
    constexpr Real gate_back = Real{0.5001};
    // A source jump snapped to the step end (t - snap <= tau < t): the
    // solve AT `src_end_at` reads the built-in sources at `src_end_read`
    // (= tau, so value_at(tau - left_by) is the pre-jump level). NaN
    // compares unequal to every time: off.
    Real src_end_at = std::numeric_limits<Real>::quiet_NaN();
    Real src_end_read = Real{0};
    // add-in-kernel-event-losses: the loss ports (none: no tracker, and
    // nothing below changes a bit of the run).
    std::optional<LossTracker> loss_tracker;
    if (!pool.device_losses().empty()) loss_tracker.emplace(graph, pool, "pwl");
    // the carried heat power only a restart stage reads (rule off: the state stays as it was)
    if (loss_tracker) loss_tracker->keep_carry(restart_rule);
    // a Newton device's loss port: the lines carry its stage powers (StepLines::p_start)
    const bool lt_newton = loss_tracker && loss_tracker->has_newton();
    // a static Newton law in the run: the lines keep each stage-combination start's c and X1
    const bool q_stage = static_cast<bool>(nl_static);
    LossTracker* const lt = loss_tracker ? &*loss_tracker : nullptr;
    // add-realistic-passives D18: the Bergeron lines' committed past (none:
    // no object, nothing below reads or writes it).
    std::optional<pwl::LineHistory> line_history;
    if (!pool.line_pairs().empty()) {
        line_history.emplace(graph, pool);
        const auto& lname = line_history->tau_min_name();
        if (!(cache.dt() > Real{0})) {
            throw UnsupportedError("pwl", "static_path", lname, "TransmissionLine",
                "run_transient: the transmission line '" + lname + "' needs the "
                "dynamic path (a cache built with dt > 0, as simulate() builds it).");
        }
        if (opts.dt > line_history->tau_min()) {
            throw UnsupportedError("pwl", "dt", lname, "TransmissionLine", std::format(
                "run_transient: dt = {} s is longer than the delay {} s of the "
                "transmission line '{}': its far-end wave would be read from the "
                "future. Use dt <= delay (a divisor of it is exact).",
                opts.dt, line_history->tau_min(), lname));
        }
        if (resume_snap != nullptr) {
            line_history->restore(resume_snap->line_state, "run_transient",
                                  opts.t_start - resume_snap->t);
        } else {
            // a DC point or a given state (seeded as one, as the companions
            // are): its waves; the zero start: the line at rest
            line_history->start(opts.t_start, x,
                                start_from_dc_op || initial_state != nullptr);
        }
    }
    pwl::LineHistory* const lines = line_history ? &*line_history : nullptr;
    // island_cm's correction on event_right_limit's row (its own islands: a switch or diode inside
    // an island is in it there, the row's mode is fixed; set up at the first row, -1 until then).
    // Its ε solve holds an island's common mode by the resistors alone against C/ε entries
    // (the tutorial flyback's Cout: 1.6e12 S beside its 1 GOhm tie), so it returned round-off
    // there (sec_gnd read 2.7e12 V on the cut rows). The row's injected b (b_extra_fn, heat)
    // is in the sum. shortcut: no transmission lines (their ports are not graph edges).
    step::IslandCommonMode cm_rl;
    int cm_rl_on = -1;
    std::vector<char> cm_rl_unheld;
    auto cm_rl_init = [&]() PULSIM_STEP_DRIVER {
        if (cm_rl_on < 0) {
            cm_rl_on = lines == nullptr && cm_rl.setup(graph, pool, history, diodes, nullptr, nullptr, true, true);
        }
        return cm_rl_on > 0;
    };
    auto rl_island_cm = [&](Vector& row, const Vector& inj, topology::SwitchStateMask& m) PULSIM_STEP_DRIVER {
        if (!cm_rl_init()) return;
        // a winding-only node's weight needs its inductor's current held: mark_cuts_new
        // leaves a balanced inductor set unpinned (rl_cut), then that island is not shifted
        cm_rl_unheld.assign(cm_rl.u_ind.size(), 0);
        for (Size i = 0; i < cm_rl.u_ind.size(); ++i) {
            const auto bi = static_cast<Size>(cm_rl.u_ind[i]);
            const Index k = bi < rl_ent.size() ? rl_ent[bi] : Index{-1};
            cm_rl_unheld[i] = k >= 0 && static_cast<Size>(k) < rl_cut.size() && rl_cut[static_cast<Size>(k)];
        }
        cm_rl.apply(row, pool, &inj, &m, &cm_rl_unheld, &m);
    };
    // b_extra_fn declared linear between the grid instants (opts.b_extra_linear): the current
    // step's ends lin_t0 / lin_t1 and the values read there (lin_b0 is the previous step's end
    // read; lin_r0 / lin_r1 the times they were read at, NaN: none)
    Real lin_t0 = std::numeric_limits<Real>::quiet_NaN(), lin_t1 = lin_t0, lin_r0 = lin_t0, lin_r1 = lin_t0;
    Vector lin_b0, lin_b1;
    if (opts.b_extra_linear && b_extra_next_jump) {
        throw UnsupportedError("pwl", "b_extra_fn", "", "",
            "run_transient: a b_extra_fn declared linear between steps "
            "(interpolate_between_steps) cannot also declare jumps (next_jump_after).");
    }
    // the user's injection, kept for lone_island_kcl (out of line: the default path has none)
    auto add_user_b = [&](Real at_t) PULSIM_STEP_DRIVER {
        if (opts.b_extra_linear) [[unlikely]] {
            // inside the step (a restart stage, a split piece, a sub-step): the line between
            // its end values, not a call (the run's first step, a resumed run's too: calls)
            if (lin_r0 == lin_t0 && at_t >= lin_t0 && at_t < lin_t1) {
                if (!(lin_r1 == lin_t1)) {
                    lin_b1 = b_extra_fn(lin_t1);
                    lin_r1 = lin_t1;
                }
                be_user = lin_b0 + ((at_t - lin_t0) / (lin_t1 - lin_t0)) * (lin_b1 - lin_b0);
            } else {
                be_user = b_extra_fn(at_t);
                if (at_t == lin_t1) {
                    lin_b1 = be_user;
                    lin_r1 = at_t;
                }
            }
        } else {
            be_user = b_extra_fn(b_read_t(at_t));
        }
        b_extra += be_user;
    };
    // `backward_euler`: a restart stage (no stored derivative), the
    // BE-like solve of size for_dt/2 on the factor of for_dt.
    auto accumulate_b_extra = [&](Real at_t, Real for_dt,
                                  bool backward_euler = false) {
        const Real src_t = at_t == src_end_at ? src_end_read : at_t;
        if (backward_euler) {
            history.compute_b_extra_backward_euler(for_dt * Real{0.5},
                                                   b_extra);
        } else {
            history.compute_b_extra(for_dt, b_extra);
        }
        if (b_extra_fn) add_user_b(at_t);
        add_source_rows(b_extra, src_t, at_t, left_by);
        if (has_iwave) {
            // src_t: a pulse current jump snapped to the step end reads
            // its left limit, as the voltage sources do. shortcut: a sine
            // current is then read at tau (< 0.01 dt early), upgrade if
            // the helper ever takes two times.
            sources::compute_current_waveform_b_extra(pool, graph, src_t,
                                                      be_iwave, left_by);
            b_extra += be_iwave;
        }
        if (lt) lt->inject(b_extra, backward_euler);   // heat owed for this stage
        if (lines) lines->inject(b_extra, at_t);   // the waves tau ago (D18)
    };

    // v2.0 Phase 2: a run that dies part-way keeps what it computed.
    // The step loops below can throw from a dozen places; whichever
    // one it is, the samples already recorded are worth more than the
    // stack they would otherwise unwind with. `t_reached` tracks the
    // step being attempted so the exception can say where it stopped.
    Real t_reached = opts.t_start;
    Size k_reached = 0;   // grid index of t_reached (snapshot)
    try {

    if (cache.dt() > Real{0}) {
        // ----------- DYNAMIC PATH ---------------------------------------
        //
        // Trap rule semantics: at the start of iteration k, `x` is the
        // state at time t_k. cache.solve advances it to x at t_{k+1}.
        // To make recorded `(t, x)` pairs match the physical state at
        // that time, we record the IC at t = t_start as sample 0, then
        // each subsequent solve produces the sample at t = t_start +
        // k·dt for k = 1..N-1.
        // Sample 0: zero IC (V0/V1/V2.1 default) OR DC OP (V3
        // when start_from_dc_op=true; x was overwritten above).
        (void)take_sample(fixed_grid.at(k_off));   // sample 0 is this row
        result.times.push_back(opts.t_start);
        result.states.push_back(x);
        result.event_iteration_count.push_back(0);
        if (initial_mask_known) {
            result.record_switch_state(initial_mask);
            stamped_mask = initial_mask;
            stamped_known = true;
        } else {
            // Unsolved = a seeded state whose stamp this run does not
            // know: `initial_state` (it carries no bits; the state may
            // have been solved with a diode ON that this row records
            // OFF), or a snapshot without `stamped_mask`. A zero IC
            // is consistent with every mask.
            const bool seeded =
                initial_state != nullptr || resume_snap != nullptr;
            stamped_mask = has_diodes
                    ? diodes.combine(switch_fn(opts.t_start))
                    : switch_fn(opts.t_start);
            stamped_known = !seeded;
            result.record_switch_state(stamped_mask,
                                       /*solved=*/!seeded);
        }
        // The stored row 0: the start's algebraic part solved under the
        // mask just recorded (pwl/consistent_row.hpp); x stays the
        // integration's start. A resume / DC point is its own solve.
        Vector row0;      // empty: row 0 is x (read by the hooks' first sample)
        Vector start_x;   // the start vector when row 0 is solved (the right limit's test)
        // the mode row 0 is solved under when it re-decides a diode of the
        // recorded one (the recorded bits follow it; the run starts as before)
        topology::SwitchStateMask row0_mask = stamped_mask;
        bool row0_redecided = false;
        Vector row0_cap_b;               // per branch: a capacitor's current at the solved row
        std::vector<Real> row0_cap;      // the same per history entry (StepRunView::row0_cap)
        topology::SwitchStateMask given_mask;   // the start vector's mode, when re-decided
        if (resume_snap == nullptr && !start_from_dc_op) {
            [&]() PULSIM_STEP_DRIVER {
                row0 = pwl::consistent_start_row(graph, pool, stamped_mask, opts.t_start,
                                                 x, static_cast<bool>(b_extra_fn), &row0_mask,
                                                 nl_refresh ? nullptr : &nl_static,   // a caller's override: not called an extra time
                                                 &result.start_row_newton_failed, &row0_cap_b);
                start_x = x;
                result.states.pop_back();
                result.states.push_back(row0);
                row0_redecided = !(row0_mask == stamped_mask);
                if (hooks && row0_cap_b.size() > 0) {   // read by the hooks' readers only
                    for (const auto& e : history.entries()) {
                        const Real ic = row0_cap_b[e.branch_id];
                        row0_cap.push_back(std::isnan(ic) ? e.i_prev : ic);
                    }
                }
                if (row0_redecided) {
                    given_mask = stamped_mask;
                    result.restamp_last_switch_state(row0_mask);
                }
            }();
        }

        // Prime the observer with the initial condition so a
        // discrete-time PI / sampler / lookup-table sees the
        // true starting state at t_start.
        if (step_observer || step_observer_in) {
            (has_ticks ? step_observer : step_observer_in)(opts.t_start, x);
        }
        if (lt) {
            if (resume_from != nullptr && !resume_from->loss_state.empty()) {
                lt->restore(resume_from->loss_state);   // the heat in flight too
                if (fb_pool && fb_cache) {
                    const auto changed = lt->replay_feedback_state(*fb_pool, diodes);
                    if (!changed.empty()) {
                        (void)fb_cache->refactor_branches(changed);
                        if (mode_ports) mode_ports->refresh_after_feedback(diodes);
                        mode_answers.clear();
                    }
                }
            } else {
                // the solved row: its switch reads v = 0 where the start
                // vector put the source across an ON switch (4e5 A at 1 mΩ)
                // (a row solved under a re-decided diode mode starts it in that
                // mode, as the stored row 0 and its recorded bits read)
                lt->begin(row0.size() > 0 ? row0 : x,
                          row0_redecided ? row0_mask : stamped_mask,
                          /*t_ref_ready=*/start_from_dc_op || initial_state != nullptr);
            }
        }

        if (hooks) {
            hooks->start(x, stamped_mask, {&history, &hs, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                                           row0.size() > 0 ? &row0 : nullptr,
                                           row0_redecided ? &row0_mask : nullptr,
                                           row0_cap.empty() ? nullptr : row0_cap.data()});
        }
        if (sens.on()) {
            sens.refuse_setup(lt != nullptr, static_cast<bool>(nl_refresh),
                              opts.enable_newton_lm);
            sens.start(opts.t_start, x);
            if (stamped_known) sens.start_mode(stamped_mask);   // seeded: decided at step 1
        }

        // ---- discontinuity restart (add-discontinuity-restart-rule) --
        // The next step restarts: the first step of a run that does
        // not start consistent (zero state, builder ICs,
        // initial_state=); a resume carries its own flag; a DC
        // operating point is consistent (i_C = 0, v_L = 0 exactly), and
        // its first step restarts only on a mask change or a jump.
        // Steps of the SDIRK restart still owed: a discontinuity's
        // step and the next two (kRestartSteps). A run that does not
        // start consistent owes them from its first step; a resume
        // carries its own count.
        constexpr Size kRestartSteps = step::RestartPolicy::kSteps;
        constexpr Real kGamma = step::RestartPolicy::kGamma;
        Size restart_left =
            !restart_rule ? Size{0}
            : resume_snap != nullptr ? resume_snap->restart_steps_left
            : start_from_dc_op ? Size{0} : kRestartSteps;
        const bool has_jump_sources = restart_rule && (has_pwm || has_pulse || has_iwave);
        // the split lands a pulse ramp's corners too (source_jumps.hpp, for_each_family<true>)
        // shortcut: not with a Newton law: the ramp-piece / decay sub-steps miss a fast mode it
        // carries, the ramp is one stiff piece (IGBT cut: 2.99 J record + 1.51 J FWD + 0.5 J
        // unbooked vs 4.93 J FWD truth); a loss port alone cannot close it (DECISIONS, Newton)
        // except a run whose Newton devices are level-1 MOSFETs / IGBTs (no tail) and whose
        // every ramped pulse source drives their gates (directly or through resistors): the
        // gate creates the fast mode inside the ramp, which no probe at its start reads, so
        // those pieces sub-step at the cap (gate_ramp_at) and the decay after the ramp's end
        // is read on the inductor's current (DECISIONS, Newton ramp)
        const std::vector<Index> gate_ramps = [&]() PULSIM_STEP_DRIVER {
            std::vector<Index> out;
            // below 64 pieces a ramp's pieces left up to 3.1 J of a 5 J cut booked nowhere
            // (max_dt_halvings 2-5, DECISIONS, Newton ramp): there the exclusion stays
            constexpr Size kMinHalvings = 6;
            if (!(split && has_pulse && nl_refresh_effective) || static_cast<bool>(nl_refresh) ||
                opts.max_dt_halvings < kMinHalvings) {
                return out;
            }
            using SK = pwl::DevicePool::StoredKind;
            std::vector<char> gate(static_cast<Size>(graph.num_nodes()), 0);
            for (Index b = 0; b < graph.num_branches(); ++b) {
                const auto& br = graph.branch(b);
                if (!pool.is_registered(br.id)) {
                    if (br.kind == topology::BranchKind::Nonlinear) return out;
                    continue;
                }
                const auto k = pool.kind_of(br.id);
                Index g = -1;
                if (k == SK::MosfetLevel1) g = pool.mosfet_level1_gate_node(br.id);
                else if (k == SK::IgbtLevel1 && !pool.igbt_has_tail(br.id)) g = pool.igbt_level1_gate_node(br.id);
                else if (k == SK::ShockleyDiode) {}   // ungated: its fast mode is the gate-created one
                else if (br.kind == topology::BranchKind::Nonlinear || k == SK::SaturableInductor ||
                         k == SK::NonlinearCapacitor || k == SK::LauritzenDiode || k == SK::IgbtLevel1 ||
                         k == SK::ExternalDevice || k == SK::PmsmMna || k == SK::InductionMachineMna) {
                    return out;   // another Newton kind: the exclusion stays whole
                }
                if (stamping::node_is_active(g)) gate[static_cast<Size>(g)] = 1;
            }
            // the gates' resistor-connected nodes
            for (bool grew = true; grew;) {
                grew = false;
                for (Index b = 0; b < graph.num_branches(); ++b) {
                    const auto& br = graph.branch(b);
                    if (!pool.is_registered(br.id) || pool.kind_of(br.id) != SK::Resistor) continue;
                    if (!stamping::node_is_active(br.from) || !stamping::node_is_active(br.to)) continue;
                    auto& gf = gate[static_cast<Size>(br.from)];
                    auto& gt = gate[static_cast<Size>(br.to)];
                    if (gf != gt) {
                        gf = gt = 1;
                        grew = true;
                    }
                }
            }
            for (Index b = 0; b < graph.num_branches(); ++b) {
                const auto& br = graph.branch(b);
                if (br.kind != topology::BranchKind::Source || pool.kind_of(b) != SK::PulseVoltageSource) continue;
                const auto& p = pool.pulse_voltage_source_params(b);
                if (!(p.rise_time > Real{0} || p.fall_time > Real{0})) continue;
                const auto at = [&](Index n) { return stamping::node_is_active(n) && gate[static_cast<Size>(n)]; };
                if (!at(br.from) && !at(br.to)) return std::vector<Index>{};   // a ramp elsewhere
                out.push_back(b);
            }
            for (Index b = 0; b < graph.num_branches(); ++b) {   // a ramped current source
                if (graph.branch(b).kind == topology::BranchKind::Source &&
                    pool.kind_of(b) == SK::PulseCurrentSource) {
                    const auto& p = pool.pulse_current_source_params(b).w;
                    if (p.rise_time > Real{0} || p.fall_time > Real{0}) return std::vector<Index>{};
                }
            }
            return out;
        }();
        const bool has_ramps = split && has_pulse && (!nl_refresh_effective || !gate_ramps.empty()) &&
                               sources::has_ramp_corners(pool, graph);
        const bool nl_gate = has_ramps && nl_refresh_effective;   // gate_ramps non-empty
        // t inside a gate source's ramp (corner = false: a ramp's start up to its end) or at one
        // of its corners (corner = true), within snap
        // a pulse's own snap band in time (pulse value_at / pwm_phase): past ~7e7 steps or with a
        // long period it exceeds `snap`, and a corner inside it is reached at t (row 36)
        auto pulse_snap = [](const auto& p, Real t, Real sn) noexcept {
            return std::max(sn, pwm_phase::kSnapUlps * std::numeric_limits<Real>::epsilon() *
                                    std::max(p.period, std::abs(t) + std::abs(p.t_start)));
        };
        auto gate_ramp_at = [&](Real t, Real sn0, bool corner) PULSIM_STEP_DRIVER -> bool {
            for (const Index b : gate_ramps) {
                const auto& p = pool.pulse_voltage_source_params(b);
                const Real fall_at = p.rise_time + p.pulse_width;
                const Real sn = pulse_snap(p, t, sn0);
                Real u = t - p.t_start;
                if (u < -sn) continue;   // before its start: v_initial, no ramp
                if (p.period > Real{0}) {
                    u -= std::floor((u + sn) / p.period) * p.period;
                }
                const Real r0[2] = {Real{0}, fall_at}, r1[2] = {p.rise_time, fall_at + p.fall_time};
                for (int j = 0; j < 2; ++j) {
                    if (!(r1[j] > r0[j])) continue;
                    if (corner ? (std::abs(u - r0[j]) <= sn || std::abs(u - r1[j]) <= sn)
                               : (u >= r0[j] - sn && u < r1[j] - sn)) return true;
                }
            }
            return false;
        };
        // update-3.0-follow-ups 5: the cap resolves ONE gate sweep (a ramp from on to off) in
        // n_max sub-steps, the count the 5 J cut needed (DECISIONS, Newton ramp). A ramp spread
        // over several pieces is already cut by them: a piece gets the cap's share of the ramp
        // it covers, ceil(n_max * overlap / ramp), at least 2 (the armed path, which locates a
        // diode crossing inside it; 1 piece unarmed lost every cut: boost V_out 19.672 V).
        // IGBT boost (2 us ramps, dt 100 ns): 64 -> 4 per piece, V_out 19.7511 -> 19.7493 V
        // against 19.751 V (trbdf2 rtol 1e-7), restart_substeps 5.04 M -> 0.24 M.
        // IGBT runs only: a level-1 MOSFET's channel turns over a narrow band of the sweep, so a
        // share under the cap misses it (hard-switched leg, 100 V 10 A, dt 10 ns, mid-step ramp,
        // vs trbdf2 rtol 1e-8: E_off +3.4 % at k = 2 steps, +5.1 % at 16, +18 % at 64; full cap
        // +0.8 % / -0.07 % / -0.07 %).
        // At least 8 per piece, the full cap where a piece covers half the ramp or more: with 2
        // per piece an IGBT leg (same set-up) read E_off / E_on +2.6 / +3.5 % at k = 64 (kappa
        // 100: +4.1 / +14 %; V_T 12: +2.9 / +4.4 %), full cap -0.02 / -0.5 %. With this rule
        // every edge of the three IGBTs at k = 2, 4, 16, 64 is within 1 % of trbdf2 or no
        // further off than the full cap (kappa 100, k = 16: E_on +1.01 % against -1.11 %).
        const bool gate_share_ok = [&] {
            for (Index b = 0; b < graph.num_branches(); ++b) {
                const auto& br = graph.branch(b);
                if (!pool.is_registered(br.id)) continue;
                const auto kd = pool.kind_of(br.id);
                if (kd == pwl::DevicePool::StoredKind::MosfetLevel1) return false;
                // a steeper IGBT channel turns over like the MOSFET: kappa 100 at the share read
                // E_on +2.15 % (k = 8), -1.70 % (k = 4, half-step start) against -1.23 / -1.49 %
                // at the full cap; floors 16..32 and a quarter-ramp full cap still missed. kappa
                // 10 and 15 (boost example) meet it at k = 2..128, mid- and half-step starts;
                // kappa 30 ties the full cap at k = 3 (wave 35)
                if (kd == pwl::DevicePool::StoredKind::IgbtLevel1 &&
                    pool.igbt_level1_params(br.id).kappa > Real{15}) return false;
            }
            return true;
        }();
        auto gate_ramp_pieces = [&](Real t, Real h, Real n_max) PULSIM_STEP_DRIVER -> Real {
            if (!gate_share_ok) return n_max;
            Real n = Real{8};
            for (const Index b : gate_ramps) {
                const auto& p = pool.pulse_voltage_source_params(b);
                Real u = t - p.t_start;
                if (p.period > Real{0}) u -= std::floor((u + pulse_snap(p, t, snap)) / p.period) * p.period;
                const Real fall_at = p.rise_time + p.pulse_width;
                const Real r0[2] = {Real{0}, fall_at}, r1[2] = {p.rise_time, fall_at + p.fall_time};
                for (int j = 0; j < 2; ++j) {
                    if (!(r1[j] > r0[j])) continue;
                    const Real ov = std::min(u + h, r1[j]) - std::max(u, r0[j]);
                    const Real share = ov >= Real{0.5} * (r1[j] - r0[j]) ? Real{1} : ov / (r1[j] - r0[j]);
                    if (ov > Real{0}) n = std::max(n, std::ceil(n_max * share));
                }
            }
            return std::min(n, n_max);
        };
        // add-unified-event-queue 7.1: the built-in sources' jumps (and, under the split, a pulse
        // ramp's corners) are time sources of the run's queue, as on trbdf2; every instant below
        // is the queue's. Its cached answer is reused only where it is the oracle's: a query
        // ahead of the last one and more than the families' snap band (pwm_phase, kSnapUlps;
        // doubled) before the cached instant, which a query inside that band reads as reached
        // (review: diagnostics and right-limit rows moved at a grid-snapped PWM edge). Any
        // other query asks the oracle again.
        events::EventQueue jump_queue;
        constexpr std::uint32_t jump_src = 0, corner_src = 1;
        Real jq_last[2] = {std::numeric_limits<Real>::infinity(), std::numeric_limits<Real>::infinity()};
        Real jq_band = 0;   // band at t = 0 (|offset| + period, worst family); grows with |t|
        const Real jq_band_t = Real{2} * pwm_phase::kSnapUlps * std::numeric_limits<Real>::epsilon();
        [&]() PULSIM_STEP_DRIVER {   // per run, out of line
            if (!(has_pwm || has_pulse || has_iwave)) return;
            for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
                if (graph.branch(b_id).kind != topology::BranchKind::Source) continue;
                sources::detail::for_each_family<true>(pool, b_id, [&](Real off, Real T, Real, bool) {
                    jq_band = std::max(jq_band, jq_band_t * (std::abs(off) + T));
                });
            }
            jump_queue.add_function(events::Kind::SourceBreakpoint, [&pool, &graph](Real t) {
                return sources::next_source_jump_after(pool, graph, t);
            });
            jump_queue.add_function(events::Kind::SourceBreakpoint, [&pool, &graph](Real t) {
                return sources::next_source_jump_after<true>(pool, graph, t);
            });
            jump_queue.start(opts.t_start, opts.t_end);
        }();
        auto jump_after = [&](std::uint32_t id, Real t) {
            if (!(t >= jq_last[id]) ||
                !(jump_queue.pending(id) - t > jq_band + jq_band_t * std::abs(t))) {
                jump_queue.invalidate(id);
            }
            jq_last[id] = t;
            return jump_queue.next_after(id, t);
        };
        // Both SDIRK stages solve on the trapezoidal factor of 2γ·dt: a
        // second FIXED step, kept by the cache's event table (one entry
        // per mask, the segment byte budget, the regime's shared
        // symbolic analysis, in-place refactor; a parameter refactor
        // drops it). The 8-entry LRU this table replaced refactored on
        // every restart step of a VSI (3172 builds in 3157).
        const Real restart_dt = Real{2} * (kGamma * opts.dt);
        Size restart_factorizations = 0;

        pwl::NewtonRoundoffAcceptance newton_roundoff_run;
        newton_roundoff_run.enabled = true;
        // the ladder's third walk only (below); nodes found on first use
        pwl::NewtonTieRetry newton_tie_retry;
        bool newton_tie_known = false;
        newton_roundoff_run.max_consecutive = opts.newton_roundoff_budget;

        // ---- add-fixed-step-resolution-diagnostics (read-only) ----
        // Truncation: e = (h/12)|f_{k+1} − 2f_k + f_{k−1}| per linear
        // C/L (f = i/C, v/L from the committed companion), over the
        // variable's running peak; valid only on three plain steps under
        // one stamped mask. Ringing: per state entry, runs of
        // sign-alternating differences above max(1 % of the local
        // magnitude, 1e-9 of the peak); a run of >= 4 is recorded once.
        const bool diag = opts.resolution_diagnostics;
        auto& rd = result.resolution;
        rd.enabled = diag;
        // Two buffers for the whole workspace (the zero-alloc budget):
        // per C/L f_k, f_{k−1}, peak |y|, 1/C or 1/L; per state entry
        // Δ_{k−1}, peak |x|, run start, run max |Δ|; run length, record.
        Size rd_run = 0;
        topology::SwitchStateMask rd_prev_mask;
        Real rd_since_store = 0;
        std::vector<Real> rd_buf;
        std::vector<Size> rd_ibuf;
        Real *rd_f1 = nullptr, *rd_f2 = nullptr, *rd_peak = nullptr,
             *rd_inv = nullptr, *rd_dprev = nullptr, *rd_xpeak = nullptr,
             *rd_t0 = nullptr, *rd_dmax = nullptr;
        Size *rd_cnt = nullptr, *rd_open = nullptr;
        Size rd_steps = 0, rd_unest = 0;
        Real rd_kind_peak[2] = {Real{0}, Real{0}};   // capacitors, inductors
        constexpr Size kRdNone = std::numeric_limits<Size>::max();
        if (diag) {
            const auto& ents = history.entries();
            const Size nh = ents.size();
            const auto n = static_cast<Size>(x.size());
            rd_buf.assign(4 * nh + 4 * n, Real{0});
            rd_ibuf.assign(2 * n, Size{0});
            rd_f1 = rd_buf.data();
            rd_f2 = rd_f1 + nh;
            rd_peak = rd_f2 + nh;
            rd_inv = rd_peak + nh;
            rd_dprev = rd_inv + nh;
            rd_xpeak = rd_dprev + n;
            rd_t0 = rd_xpeak + n;
            rd_dmax = rd_t0 + n;
            rd_cnt = rd_ibuf.data();
            rd_open = rd_cnt + n;
            std::fill(rd_open, rd_open + n, kRdNone);
            for (Size j = 0; j < nh; ++j) {
                rd_inv[j] = Real{1} / ents[j].C_or_L;
            }
            rd.n_branches_covered = nh;
            rd.lte.reserve(result.times.capacity());
        }

        // ---- refactor-unified-transient-stepper slice 3a (DECISIONS 13) --
        // The step is five phases (begin, take, after_solve, commit,
        // record), each ONE lambda that the step skeleton calls
        // (`step::run<Trapezoidal>(FixedController, IndexPhaseBody)`; the
        // only driver since the legacy loop's deletion, DECISIONS 19).
        // The step's locals that cross phases live here, (re)set at the
        // program point where the loop body declared them. The step's
        // times are re-read into a const local at the top of each phase:
        // a hoisted, mutable `t` is reloaded after every opaque call (the
        // commutation-record loop runs per diode), a const local is not.
        Real t_step = Real{0};
        Real t_prev_step = Real{0};
        Real gate_t = Real{0};
        Size n_ev = 0;
        bool ev_overflow = false;
        bool capture_first = false;
        Real gate_t0 = Real{0};
        // F-Z-1: the split instant a step's last mode change was taken at and
        // the state there (its left limit), for the dependent-mode record.
        // NaN: none this step (the record reads t_prev and x_prev).
        Real mode_ev_t = std::numeric_limits<Real>::quiet_NaN();
        Vector mode_ev_x, mode_ev_x_scratch;
        topology::SwitchStateMask mask_pre;
        Size iters = 0;
        bool flipped = false;
        bool mask_cycle = false;
        Real committed_dt = opts.dt;
        bool step_retried = false;
        bool edge_restart_step = false;
        bool restart = false;
        bool committed_be = false;
        // The last restart trigger (written only when one fires) and how far
        // its event can lie from the step start (a built-in source / b_extra
        // jump inside a step without the split): δt_loc of the impulse
        // probe (consistent_start) at a TIME event.
        Real rs_trig_t = std::numeric_limits<Real>::quiet_NaN();
        Real rs_trig_loc = 0;
        // the trigger is an event (F-SB-1): not an unknown start's stamp
        bool rs_trig_ev = false;
        // F-Z-3: the split's last event piece [rs_piece_a, t] probes only the
        // modes faster than γ·(t − rs_piece_a); the grid step at anchor_t
        // probes the rest as a time event at its start (δt_loc = 0)
        Real rs_piece_a = 0;
        Real anchor_t = split && resume_snap != nullptr && resume_snap->restart_anchor_at_end
                            ? opts.t_start
                            : std::numeric_limits<Real>::quiet_NaN();
        // ... and only diode bits changed there (no gate edge, no source
        // jump): a crossing landed on that grid point stays a continuity
        // point (event_right_limit)
        bool rs_trig_dio = false;
        Real be_commit_h = kGamma * opts.dt;
        // Release group B: the lines of the step under the restart rule
        // (StepLines): stage 1 of the last restart (sub)step and how its
        // stage 2 was taken; `q_ok` false: the step is not representable
        // (the dt-retry ladder, more events than lines).
        // Allocated under the rule only: the default loop sees one null
        // pointer (instructions per step, DECISIONS 14/16/18).
        const auto lines_box = restart_rule ? std::make_unique<StepLines>() : nullptr;
        StepLines* const L = lines_box.get();
        // The step hooks, called in the shared phases (slice 3c,
        // DECISIONS 17): probes R1 (`StepHooks::step`, the step's start
        // state and mask), R2 (`on_event`, the stamps on each side of a
        // commutation) and the device interface's #31 (`device_state` after
        // the commit). The start mask is copied only with a listener, at
        // the end of the previous step's record (one test per step without
        // one); a seeded start's guessed stamp is no R2 left side.
        const bool hook_step = hooks != nullptr && hooks->has_step();
        const bool hook_event = hooks != nullptr && hooks->has_event();
        const bool hook_mask = hook_step || hook_event;
        // probes 3.1: right limits on the default path (right_limit_feed)
        const bool hook_rl = hook_event && hooks->has_right_limit() && !restart_rule &&
                             !nl_refresh_effective && !b_extra_fn && lt == nullptr &&
                             lines == nullptr;
        // probes 0b.10: run-invariant flags, not the listener lists, per
        // step; each step starts from the previous one's committed end
        // (x_prev = x, mask_start = its stamp), so every step but the first
        // is contiguous for the step sink (it skips its own jump test).
        const bool hook_ds = hooks != nullptr && hooks->has_device_state();
        const bool hook_acc = hooks != nullptr && !hooks->empty();
        bool hook_contig = false;
        topology::SwitchStateMask mask_start;
        bool mask_start_known = false;
        if (hook_mask) {
            mask_start = stamped_mask;
            mask_start_known = stamped_known;
        }
        auto commit_backward_euler = [&](Real h_e) {
            step::commit(history, hs, x, h_e, pwl::TrBdf2Stage::BackwardEuler);
        };
        // add-parameter-sensitivities group 6: the calls into the recurrence
        // (solver/step/sensitivity.hpp) from the event and restart paths; the
        // jump itself lives there. `sens_inline`: this step was opened (its
        // gate change at t_prev taken) by its first call into the recurrence;
        // reset by the step's closing block. Nothing runs per step when the
        // sensitivities are off.
        bool sens_inline = false;
        topology::SwitchStateMask sens_gate;
        bool sens_gate_known = false;
        auto sens_stage = [&](int s, const step::StagePsi& psi, Real at_t, Real for_dt) {
            if (nl_refresh_effective) {
                sens.stage(s, psi, stamped_mask, x, at_t,
                           sens.newton_factor(newton_ws, at_t), sens_J_lin);
            } else {
                sens.stage(s, psi, stamped_mask, x, at_t,
                           cache.resident_factor(stamped_mask, for_dt), nullptr);
            }
        };
        auto sens_gate_event = [&](Real at, Real g_t, bool located) {
            if (!sens_gate_known) {   // an edge inside the first step counts too
                sens_gate = gate_at(opts.t_start);
                sens_gate_known = true;
            }
            const topology::SwitchStateMask g = gate_at(g_t);
            if (!(g == sens_gate)) sens.time_event(at, sens_gate, g, located);
            sens_gate = g;
        };
        // the step's gate change at its start (gate_t0 = the gate time the
        // step started with), before any stage of the step
        auto sens_open = [&]() {
            if (sens_inline) return;
            sens_inline = true;
            // located only by the schedule's oracle: an opaque switch_fn's
            // edge is sampled at a grid point (a staircase in a duty)
            sens_gate_event(t_prev_step, gate_t0,
                            split && !ev_overflow && static_cast<bool>(next_edge_fn));
        };
        auto sens_begin = [&](Real t_from, const Vector& x0) {
            sens_open();
            sens.begin_step(t_from, x0);
        };
        // the located diode crossings (split_events) at tau; the pre-event
        // mode's factor is the first solve's (mask_first at for_dt)
        auto sens_diode_events = [&](Real tau, Real for_dt) {
            const auto ents = diodes.entries();
            auto src = [&](Real ts, Vector& out) {
                add_source_rows(out, ts, ts, Real{0});
                if (has_iwave) {
                    sources::compute_current_waveform_b_extra(pool, graph, ts, be_iwave,
                                                              Real{0});
                    out += be_iwave;
                }
            };
            for (const auto& ev : split_events) {
                for (const auto& e : ents) {
                    if (e.branch_id != ev.branch_id) continue;
                    if (nl_refresh_effective) {
                        sens.refuse_newton_event(tau, graph.branch_name(e.branch_id));
                        sens.refuse_step(tau, "a diode event of a Newton solve");
                    }
                    sens.state_event(tau, graph.branch_name(e.branch_id), e.from, e.to,
                                     (!ev.new_state && e.var >= 0) ? e.var : Index{-1},
                                     mask_first, cache.resident_factor(mask_first, for_dt),
                                     Real{2} / for_dt, src);
                }
            }
        };
        // split_step is a closure built on every split step, with the
        // sensitivities on or off: each by-reference capture is a load and a
        // store per step, so the event paths reach the recurrence through
        // this ONE reference (the group-6 cost gate, DECISIONS 16).
        const struct {
            bool on;
            step::StageSensitivity& s;
            decltype(sens_begin)& begin;
            decltype(sens_stage)& stage;
            decltype(sens_gate_event)& gate_event;
            decltype(sens_diode_events)& diode_events;
        } sx{sens.on(), sens, sens_begin, sens_stage, sens_gate_event, sens_diode_events};
        // The mode of a LOCATED event (restart stage 1 at a gate edge, a
        // scheduled or located event at t_from) is decided before the
        // stage's Newton solve: the diode set consistent with the
        // pre-event state x0 in the new switch configuration, read on the
        // stage's linearization at x0 (one Newton iteration from x0, kept
        // nowhere), re-decided until no diode flips. Newton started in the
        // step-start bits must never be what discovers the commutation:
        // with an inductor cut it drives a node to kilovolts and stalls on
        // the round-off there (release finding F-3-7: mid_a −1.26e4 V,
        // abort). A linear stage IS its linearization: its event
        // iteration's solves are that decision (one memoryless solve per
        // mask, none kept from a stale mask), and 'lcp' decides at its
        // site first. Returns the flips (rule-on path only; out of line, built
        // once per run: a per-step closure cost the default path +1 %).
        auto decide_edge_mode = [&](Real at_t, Real for_dt) PULSIM_STEP_DRIVER -> Size {
            if (!nl_refresh_effective || !has_diodes) return 0;
            step_ctx = step::BackwardEuler::on_factor(for_dt).ctx();   // as the stage
            step_ctx.t = at_t;
            const auto gates_e = gate_at(gate_t);
            Size flips = 0;
            while (flips < max_iters) {
                const auto m = diodes.combine(gates_e);
                const pwl::PwlSegment* seg_e = &retry_seg;
                if (for_dt == opts.dt && !newton_only_rows) {
                    seg_e = &nominal_segment(m);
                } else {
                    pwl::assemble_segment(graph, pool, m, for_dt, retry_seg.J,
                                          retry_seg.b_constant);
                    sparse::compress_in_place(retry_seg.J);
                    retry_seg.state_size = state_size;
                }
                edge_xl = x;
                try {   // one iteration: it throws "not converged", edge_xl kept
                    pwl::solve_with_newton_in_place(*seg_e, nl_refresh_effective, graph,
                                                    pool, edge_xl, b_extra, 1,
                                                    opts.tol_newton_dx, opts.tol_newton_res);
                } catch (const std::runtime_error&) {
                }
                if (!edge_xl.allFinite() || !events::redecide(diodes, edge_xl)) break;
                ++flips;
            }
            return flips;
        };

        // Consistent initialisation (release group A, F-5-1 / F-3-3): an
        // SDIRK step may only start from a consistent state. Stage 1 (BE of
        // γh from x0) relaxes every mode faster than γh; when x0 is
        // inconsistent with the new mode (an inductor's path cut) its
        // increment x1 − x0 is O(1), not O(h), and x0* reverses it: stage 2
        // solves from −√2·x0 (100 A -> −141 A) and a device that conducts
        // there keeps it.
        //
        // The probe: x2 and x3, two more BE stages of γh from x1 (stage 1's
        // bits, same factor, discarded). Per state (capacitor voltage,
        // inductor current) the differences Δk = xk − x(k−1) give
        //   d  = Δ1 − Δ2   (x0+ = x0 + d = 2·x1 − x2: the stages' line
        //                   extrapolated back to the event),
        //   d' = Δ2 − Δ3   (the same estimate one stage later).
        // A linear mode of rate λ (a = 1/(1 + |λ|γh)) holding a jump J gives
        // d = −J(1 − a)², Δ2 = −J·a(1 − a), d' = a·d; a smooth trajectory
        // (x0 on the new mode's slow manifold, the stages O(γh·ẋ)) gives
        // d ≈ d' ≈ −(γh)²ẍ. ONE rule, in both readings of the sources (frozen
        // at t1, moved; see below): the event is impulsive when some state has
        //   |d| > max(|Δ2|/γ, (1 + 1/γ)·|d'|) + 1e-8·(1 + |x0| + |x1|)
        //                                      [+ G_off·(1 + V_max)].
        // For one mode each term is the same threshold, a < γ/(1 + γ), i.e.
        // τ < γ²h ≈ 0.09·h: a mode the grid does not resolve. On a smooth
        // trajectory |Δ2|/γ ≈ h·|ẋ| covers an inflection (d, d' = O(h³)) and
        // (1 + 1/γ)|d'| ≈ 4.4·|d| an extremum (Δ2 ≈ 0). Neither reads the rate
        // before the event: an 8 A cut of 1 µH at 100 V, dt 0.1 µs, is a jump
        // although h·V/L = 10 A (reviewer A1, third session).
        // The event-time allowance δt_loc·|ẋ(0−)|: d is measured from the
        // step start, so a kink of the state at an instant θ inside the
        // probe (a diode turning an inductor off at zero current) gives
        // |d| ≤ θ·|ẋ(0−)|, ẋ(0−) the state's rate before the event (history
        // slot i/C, v/L; L⁻¹v for coupled windings; the law's L(i), C(v)).
        // δt_loc is how far the event can be from the step start: 0 at a
        // TIME event (a gate edge, a source jump at its scheduled instant,
        // the first step) — any jump above noise is a jump there; the split's
        // resolution `snap` at a located diode crossing; the probe window γh
        // when the event is not located (a window step, a stage-1 diode flip:
        // a crossing the previous solve had not reached lies inside it).
        // ONE number per restart, chosen by the caller (`loc`); a stage-1
        // flip widens it to γh for every state of that step (shortcut: a
        // real jump below γh·|ẋ(0−)| at a gate edge whose stage 1 also
        // flips a diode is integrated, not recorded).
        // The tolerance: 1e-8 relative with a one-unit floor is the event
        // services' noise level (`events::held_tolerance`; it holds the Newton
        // tolerance 1e-9 and the round-off). For an inductor current, plus the
        // leakage scale the same tolerance gives a conductance-form OFF
        // element: G_off (every switch's and diode's g_off) times the node
        // voltages — a current the OFF elements' leakage can carry (a buck's
        // 2.4e-8 A settling at a zero start) is the model's own noise. Then
        // the jump J = κ·d is recorded (½·JᵀM·J, κ = 1/(1 − a)²: the whole
        // jump, see below), the histories move to x0 + J and stage 1 is solved again
        // from there; else nothing of the probe is kept (the restart is the
        // plain one, bit for bit).
        // Built once per run, out of line: a closure built per step (in the
        // step body) cost the default path 62-77 instructions per step.
        auto consistent_start = [&](auto& run_event_iteration, Real t_from, Real h_s,
                                    Real dt_eq, Real loc, Size& iters_1,
                                    bool& breach_1) PULSIM_STEP_DRIVER -> bool {
            const pwl::StepCtx step_ctx_keep = step_ctx;
            struct StepCtxGuard {
                pwl::StepCtx& dst;
                pwl::StepCtx saved;
                ~StepCtxGuard() { dst = saved; }
            } step_ctx_guard{step_ctx, step_ctx_keep};
            const auto& ents = history.entries();
            ip_jump = false;
            ip_moved = false;
            ip_kink = false;
            rl_nc0.clear();
            rl_dep_x.clear();
            rl_sl0.clear();
            // a sub-step piece after the first starts inside the sub-stepped span, where
            // nothing jumps (a piece cut at a located crossing in it still probes): its
            // probe solves (3.9 a piece on mos_l1, 59 % of the run's Newton solves) found
            // nothing on 6300 of 6300 pieces, and every run measured is bit for bit the
            // same without them (update-3.0-follow-ups 13.10)
            if (rs_sub.in && rs_sub.inner && !ip_ev) return false;
            if (ents.empty() &&
                hs.get<pwl::SaturableInductorHistory>().entries().empty() &&
                hs.get<pwl::NonlinearCapacitorHistory>().entries().empty()) {
                return false;
            }
            // F-Z-16: a located crossing where only V_f = 0 diodes flip (their laws
            // meet at v = i = 0, event_right_limit's continuity point) and stage 1
            // kept those bits: x(t_e) is consistent in the new mode, nothing can
            // jump. What the probe would read is that mode's own fast transient (a
            // 1 mΩ diode clamping a 0.2 nF junction: i_L·R_on·C = 2.4e-13 C, 10×
            // the snap allowance), a kink, integrated by the restart.
            // (the split's only: the rule alone's turn-off cut stays as it was)
            if (split && has_diodes && t_from == rl_loc.t && rl_loc.pure && iters_1 == 1 && !breach_1 &&
                !(rl_loc.at_b && rs_trig_t == t_from && !rs_trig_dio)) {
                diodes.snapshot_on_bits_into(ip_bits1);
                if (ip_bits1 == rl_loc.bits) {
                    ip_kink = true;
                    return false;
                }
            }
            // the run's first step from a row 0 that re-decided a diode: the
            // step starts in the given vector's mode, so a stage 1 that keeps
            // it ends where the start's consistent mode no longer holds (a
            // freewheel that stops at 0.25·h: row 0 has D ON, stage 1 D OFF
            // throughout): an unlocated flip, as a stage-1 one
            const bool at_row0 = t_from == opts.t_start && row0_redecided;
            // a stage-1 diode flip (iters_1 > 1: the event iteration changed
            // the bits; breach_1 alone is an unsettled iteration)
            const Real dt_loc = (iters_1 > 1 || breach_1 || at_row0) ? std::max(loc, h_s) : loc;
            // The nodes of the diodes row 0 re-decided: an inductor (a
            // saturable core) at one takes row 0's v_L as its rate before the
            // event below (the slots hold the seed's 0: no trajectory before
            // t_start). Every other state keeps the slots: row 0 holds the
            // capacitors, so their current there can be a fast mode's (two
            // capacitors across a 1 mΩ ON switch: 8000 A, which hid a 24 µJ dump).
            // A v_L above what the sources, the held capacitors and the
            // resistors' drops can impose (Σ|v| of each, 2x + 1 V; a 100 Ω load
            // carrying the inductor's 1 A is 100 V of it) is a node held only by g_off (1e9 V: an
            // inductor whose other path is an OFF switch, a real cut) and keeps
            // the slot too; the resistors count only for a current that stopped
            // in stage 1 (v_l0).
            std::vector<char> r0_nodes;
            Real r0_vsrc = Real{0}, r0_vres = Real{0};
            if (at_row0) {
                r0_nodes.assign(static_cast<Size>(graph.num_nodes()), char{0});
                Size sw = 0;
                for (Index b = 0; b < graph.num_branches(); ++b) {
                    const auto& br = graph.branch(b);
                    if (pool.is_registered(b)) {
                        using SKr = pwl::DevicePool::StoredKind;
                        switch (pool.kind_of(b)) {
                        case SKr::VoltageSource: case SKr::PWMVoltageSource: case SKr::SineVoltageSource:
                        case SKr::PulseVoltageSource: case SKr::Capacitor:
                            r0_vsrc += std::abs(stamping::read_node_voltage(row0, br.from) -
                                                stamping::read_node_voltage(row0, br.to));
                            break;
                        case SKr::Resistor:
                            r0_vres += std::abs(stamping::read_node_voltage(row0, br.from) -
                                                stamping::read_node_voltage(row0, br.to));
                            break;
                        default: break;
                        }
                    }
                    if (br.kind != topology::BranchKind::Switch) continue;
                    const Size k = sw++;
                    if (!pool.is_registered(b) || pool.kind_of(b) != pwl::DevicePool::StoredKind::Diode ||
                        row0_mask.get(k) == given_mask.get(k)) {
                        continue;
                    }
                    for (const Index n : {br.from, br.to}) {
                        if (stamping::node_is_active(n)) r0_nodes[static_cast<Size>(n)] = 1;
                    }
                }
            }
            auto r0_rate = [&](Index f, Index t) {
                const auto at = [&](Index n) { return stamping::node_is_active(n) && r0_nodes[static_cast<Size>(n)]; };
                return at_row0 && (at(f) || at(t));
            };
            ip_x1 = x;
            ip_b = b_extra;
            step::snapshot_into(history, hs, ip_hist, ip_hs);
            ip_last_ok = false;
            const Size iters_s = iters;
            const bool flipped_s = flipped;
            const bool cycle_s = mask_cycle;
            const auto stamped_s = stamped_mask;
            // ip_h0: the history part of b_extra at x0 (swapped for x0+'s
            // below, if impulsive).
            history.compute_b_extra_backward_euler(h_s, ip_h0);
            // Two readings of the built-in sources over the probe: frozen at
            // t1, and moved with the stages (t2 = t + 2γh, t3 = t + 3γh). A
            // jump is the state's, so it must show in both: a fast mode
            // TRACKING its forcing extrapolates to x0 + γh·ẋ with the sources
            // frozen (a rectifier's capacitor from rest: 43 V), and a device
            // whose region the moving source changes inside the probe makes
            // a kink with them moved (a MOSFET gate ramp crossing V_th: 1.9e-4
            // V on 1 µF); each is the other reading's x0. A source's own jump
            // inside the probe is read at its left limit (else the probe reads
            // it as the event's: 0.96 mJ on a rectifier from a 1 V pulse's
            // edge at 0.4·dt); a second one leaves the frozen reading only. A
            // b_extra_fn keeps its t1 value (called once per solve time;
            // shortcut: a fast mode it alone forces reads its tracking as a
            // jump in both readings, upgrade if a controller ever drives one).
            const Real t1 = t_from + h_s, t2 = t1 + h_s, t3 = t2 + h_s;
            const Real src1 = t1 == src_end_at ? src_end_read : t1;
            auto src_move = [&](Vector& out, Real at_t) {   // sources(at_t) − sources(t1)
                Real at = at_t;
                if (has_jump_sources && sources::source_jump_in(pool, graph, t1, at_t)) {
                    // (source_jump_in counts [t1, at_t))
                    // asked of the oracle (t1 lies inside a step the queue has passed)
                    jq_last[jump_src] = std::numeric_limits<Real>::infinity();
                    at = jump_after(jump_src, t1);
                    if (!(at < at_t) || jump_after(jump_src, at) <= at_t) {
                        return false;
                    }
                }
                out.setZero(ip_b.size());
                add_source_rows(out, at, at_t, left_by);
                ip_h1.setZero(ip_b.size());
                add_source_rows(ip_h1, src1, t1, left_by);
                out -= ip_h1;
                if (has_iwave) {
                    // shortcut: past a jump in (t1, at_t] the current waveforms
                    // are read at its left limit, not at at_t; upgrade if a
                    // fast mode tracks one.
                    sources::compute_current_waveform_b_extra(pool, graph, at,
                                                              be_iwave, left_by);
                    out += be_iwave;
                    sources::compute_current_waveform_b_extra(pool, graph, src1,
                                                              be_iwave, left_by);
                    out -= be_iwave;
                }
                return true;
            };
            const bool moved = src_move(ip_s2, t2) && src_move(ip_s3, t3) &&
                               ip_s3.lpNorm<Eigen::Infinity>() > Real{0};
            bool solved = true;
            // One more BE stage of γh, from y (the histories at y), the
            // sources shifted by *s (nullptr: frozen); x: its start, its end.
            auto stage_from = [&](const Vector& y, const Vector* s, Real at) {
                // Release finding F-Y-8: an affine kind rebuilds its previous charge from y as
                // q = k0 + k1 q(y); after the restore k0 is the first stage's, so a y from a
                // later stage got the wrong charge (built-in vs external Lauritzen twin 8.86e-9
                // of scale). When y is the last solve's end, its charge is rebuilt here with
                // that solve's coefficients and only that charge is carried over the restore
                // (fc630fb5 carried every kind's whole state: reverted, snapshot resume 4.47e-9).
                auto& lau = hs.get<pwl::LauritzenDiodeHistory>().mutable_entries();
                auto& tail = hs.get<pwl::IgbtTailHistory>().mutable_entries();
                const bool from_last = ip_last_ok && (!lau.empty() || !tail.empty())
                    && y.size() == ip_last.size() && y == ip_last;
                if (from_last) {
                    hs.get<pwl::LauritzenDiodeHistory>().extrapolate_previous(y, Real{1});
                    hs.get<pwl::IgbtTailHistory>().extrapolate_previous(y, Real{1});
                    ip_q.clear();
                    for (const auto& e : lau) ip_q.push_back(e.q_m_prev);
                    for (const auto& e : tail) ip_q.push_back(e.q_prev);
                }
                step::restore(history, hs, ip_hist, ip_hs);
                history.extrapolate_previous(y, Real{1});
                hs.extrapolate_previous(y, Real{1});
                if (from_last) {
                    Size q = 0;
                    for (auto& e : lau) e.q_m_prev = ip_q[q++];
                    for (auto& e : tail) e.q_prev = ip_q[q++];
                }
                history.compute_b_extra_backward_euler(h_s, ip_h1);
                b_extra = ip_b - ip_h0 + ip_h1;
                if (s != nullptr) b_extra += *s;
                ip_last_ok = false;
                if (!solved) return;
                try {
                    run_event_iteration(at, dt_eq, true, true);
                    if (!lau.empty() || !tail.empty()) {
                        ip_last = x;
                        ip_last_ok = true;
                    }
                } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                    throw;
                } catch (const std::runtime_error&) {
                    solved = false;   // no probe: the plain restart
                }
            };
            stage_from(ip_x1, nullptr, t1);
            ip_x2 = x;   // the frozen reading: x2, x3
            stage_from(ip_x2, nullptr, t1);
            ip_x3f = x;
            if (moved) {
                x = ip_x1;
                stage_from(ip_x1, &ip_s2, t2);
                ip_x2m = x;
                stage_from(ip_x2m, &ip_s3, t3);   // x: the moved reading's x3
            } else {
                ip_x2m = ip_x2;
            }
            step::restore(history, hs, ip_hist, ip_hs);
            event_rl_x = Real{2} * ip_x1 - ip_x2m;
            ip_x3m = x;   // the reading's x3 (the series' later stages reuse x)
            // Per state (C or L): the jump x0+ − x0, the rule's bound;
            // energy ½ΔᵀMΔ with the transformers' mutuals.
            auto state = [&](const pwl::HistoryEntry& e, const Vector& v) {
                return e.kind == pwl::DevicePool::StoredKind::Capacitor
                    ? stamping::read_node_voltage(v, e.from) -
                          stamping::read_node_voltage(v, e.to)
                    : v[e.inductor_branch_var_id];
            };
            auto is_cap = [](const pwl::HistoryEntry& e) {
                return e.kind == pwl::DevicePool::StoredKind::Capacitor;
            };
            // the switching / Newton devices at a state's terminals are PWL diodes only, and
            // there is one (the diode-only sub-step rule below)
            auto diodes_only_at = [&](Index nf, Index nt) {
                bool any = false;
                for (Index b = 0; b < graph.num_branches(); ++b) {
                    const auto& br = graph.branch(b);
                    if (br.kind != topology::BranchKind::Switch && br.kind != topology::BranchKind::Nonlinear) continue;
                    const bool at = (stamping::node_is_active(nf) && (br.from == nf || br.to == nf)) ||
                                    (stamping::node_is_active(nt) && (br.from == nt || br.to == nt));
                    if (!at) continue;
                    if (!(pool.is_registered(b) && pool.kind_of(b) == pwl::DevicePool::StoredKind::Diode)) return false;
                    any = true;
                }
                return any;
            };
            const Size ne = ents.size();
            const auto& sats = hs.get<pwl::SaturableInductorHistory>().entries();
            const auto& ncs = hs.get<pwl::NonlinearCapacitorHistory>().entries();
            const Size nn = ncs.size();
            ip_d.resize(2 * ne);
            ip_nc.assign(3 * ncs.size(), Real{0});
            // the OFF leakage's hold: each device's g_off times the largest node voltage of
            // its galvanic island, before and after the event (at most the former g_leak·(1 +
            // v_max), v_max the circuit's largest node voltage there, which let
            // an unconnected 100 V rail turn a 5e-5 A cut into g_off = 1e-6 S, 6.2e-13 J,
            // into "no jump", and its right-limit row read 47.3 V for 50 V)
            leak_vmax.assign(leak_island.size(), Real{0});
            for (Index n = 0; n < graph.num_nodes(); ++n) {
                Real& m = leak_vmax[static_cast<Size>(leak_island[static_cast<Size>(n)])];
                m = std::max({m, std::abs(ip_x1[n]), std::abs(x[n])});
            }
            const auto island_v = [&](Index n) {
                return stamping::node_is_active(n)
                    ? leak_vmax[static_cast<Size>(leak_island[static_cast<Size>(n)])] : Real{0};
            };
            Real tol_i = 0;
            for (const auto& lb : leak_br) {
                tol_i += lb.g * (Real{1} + std::max(island_v(lb.from), island_v(lb.to)));
            }
            // ẋ(0−) per state, from the history slots at x0 (restored above;
            // row 0's v_L at a re-decided diode, r0_rate): (v_L, the bound it
            // passed). The resistors' drops count only for a current that
            // STOPPED in stage 1 (|i1| <= 2·tol_i + 1e-8·(1 + |i0|), tol_i an OFF
            // leakage's hold): a resistor's drop of the current itself would pass
            // any bound, and a decay that does not reach zero (L/R << dt: 1 A
            // into 1 kΩ leaves 0.1 A, 0.5 µJ in the resistor) is a fast mode, a
            // jump. (Read at the later stages as well, the test hid the 1 MΩ
            // case again under the split.)
            // ...or one the split's first piece brings to rest: that piece ends where
            // the probe read this current's ramp to stop (rs_cut.kink), which the piece's
            // own stage 1 (γ of the piece) never reaches (1 A freewheeling into 100 V +
            // 1 kΩ, τ 1 ns: a false 0.605 µJ jump at t = 0)
            // (k: the history entry; a saturable core passes ne, never the kink's)
            auto v_l0 = [&](Index f, Index t, Real i0, Real i1, Size k) -> std::optional<std::pair<Real, Real>> {
                if (!r0_rate(f, t)) return std::nullopt;
                const Real thr = Real{2} * tol_i + Real{1e-8} * (Real{1} + std::abs(i0));
                const bool stopped = std::abs(i1) <= thr || (rs_cut.piece1 && rs_cut.kink && rs_cut.kink_k == k &&
                                                             std::abs(rs_cut.kink_s) <= thr);
                const Real v = stamping::read_node_voltage(row0, f) - stamping::read_node_voltage(row0, t);
                const Real cap = Real{2} * (r0_vsrc + (stopped ? r0_vres : Real{0})) + Real{1};
                if (std::abs(v) > cap) return std::nullopt;
                return std::pair{v, cap};
            };
            ip_r.resize(ne);
            for (Size k = 0; k < ne; ++k) {
                const auto& e = ents[k];
                ip_r[k] = (is_cap(e) ? e.i_prev
                                     : v_l0(e.from, e.to, e.i_prev, state(e, ip_x1), k)
                                           .value_or(std::pair{e.v_prev, Real{0}}).first) /
                          e.C_or_L;
            }
            for (const auto& tc : history.transformer_couplings()) {
                const Real m =
                    models::TwoWindingTransformer::mutual_inductance(tc.params);
                const auto& ep = ents[tc.p_entry_idx];
                const auto& es = ents[tc.s_entry_idx];
                const Real det = ep.C_or_L * es.C_or_L - m * m;
                if (!(det > Real{0})) {   // k = 1: keep v/L (the slots': row 0 holds no induced voltage)
                    ip_r[tc.p_entry_idx] = ep.v_prev / ep.C_or_L;
                    ip_r[tc.s_entry_idx] = es.v_prev / es.C_or_L;
                    continue;
                }
                ip_r[tc.p_entry_idx] = (es.C_or_L * ep.v_prev - m * es.v_prev) / det;
                ip_r[tc.s_entry_idx] = (ep.C_or_L * es.v_prev - m * ep.v_prev) / det;
            }
            // the floor of one linear state: a current's tol_i, a capacitor's
            // tol_i/g beside a gyrator (gyr_floor), else none
            // (a nonlinear capacitor's: v_floor(e) times C(v1))
            // shortcut: every capacitor on a gyrator's port-2 island gets it, also
            // an electrical one beside a gyrator used as an impedance inverter;
            // narrow to flux nodes if the solver ever learns node domains
            auto v_floor = [&](const auto& e) {
                const auto at = [&](Index n) {
                    return n >= 0 ? gyr_floor[static_cast<Size>(n)] : Real{0};
                };
                return tol_i * std::max(at(e.from), at(e.to));
            };
            auto floor_of = [&](const pwl::HistoryEntry& e) {
                return is_cap(e) ? v_floor(e) : tol_i;
            };
            // One reading of one state (s0 = x0, s1..s3 the stages): the jump
            // d = (s1 − s0) − (s2 − s1) against the rate after the event and
            // the next difference d' = (s2 − s1) − (s3 − s2) (see above).
            auto jumps = [&](Real s0, Real s1, Real s2, Real s3, Real tol) {
                return std::abs(Real{2} * s1 - s2 - s0) >
                       std::max(std::abs(s2 - s1) / kGamma,
                                (Real{1} + Real{1} / kGamma) *
                                    std::abs(Real{2} * s2 - s1 - s3)) + tol;
            };
            // A saturable core's current and a nonlinear capacitor's charge
            // are states too, under the same rule (ẋ(0−) from the law).
            auto law_jumps = [&](Real s0, Real s1, auto&& st, Real tol) {
                return solved && jumps(s0, s1, st(ip_x2m), st(ip_x3m), tol) &&
                       jumps(s0, s1, st(ip_x2), st(ip_x3f), tol);
            };
            auto ncv = [&](const pwl::NonlinearCapacitorHistory::Entry& e, const Vector& y) {
                return stamping::read_node_voltage(y, e.from) -
                       stamping::read_node_voltage(y, e.to);
            };
            auto ncq = [&](const pwl::NonlinearCapacitorHistory::Entry& e, const Vector& y) {
                return models::NonlinearCapacitor::charge(e.params, ncv(e, y));
            };
            // A saturable core (atan, table, hysteretic) in FLUX, the quantity
            // an event conserves (the twin of the charge above): in current, a
            // core leaving saturation at a constant voltage (Δi 10 A, then
            // 0.01 A) reads as a jump. ip_sl per device: (i0+, λ0+, flag).
            const Size nsat = sats.size();
            ip_sl.assign(3 * nsat, Real{0});
            auto slam = [&](const pwl::SaturableInductorHistory::Entry& e, const Vector& y) {
                return pwl::SaturableInductorHistory::flux_and_inductance(e, y[e.branch_var_id]).first;
            };
            // the stages' noise in flux: the current's floor times L(i1)
            auto snoise = [&](const pwl::SaturableInductorHistory::Entry& e, const Vector& y1) {
                const Real i1 = y1[e.branch_var_id];
                return std::abs(pwl::SaturableInductorHistory::flux_and_inductance(e, i1).second) *
                       (Real{1e-8} * (Real{1} + std::abs(e.i_L_old) + std::abs(i1)) + tol_i);
            };
            // The event-time allowance of state k: δt_loc·|ẋ(0−)|, or the
            // motion over one stage of the mode the event started in (ip_m1,
            // below) when stage 1 turned a diode: 0 until measured.
            ip_m1.assign(ne + nn + sats.size(), Real{0});
            auto allow = [&](Real r0, Size k) {
                return std::max(dt_loc * std::abs(r0), ip_m1[k]);
            };
            // The rule's test per state (linear entries: ip_d[2k + 1]; nonlinear
            // capacitors in CHARGE: ip_nc[3k + 2]).
            auto detect = [&]() {
                bool any = false;
                for (Size k = 0; k < ne; ++k) {
                    const auto& e = ents[k];
                    const Real s0 = is_cap(e) ? e.v_prev : e.i_prev;
                    const Real s1 = state(e, ip_x1);
                    const Real tol = Real{1e-8} * (Real{1} + std::abs(s0) + std::abs(s1)) +
                                     floor_of(e) + allow(ip_r[k], k);
                    const bool jk = jumps(s0, s1, state(e, ip_x2m), state(e, ip_x3m), tol) &&
                                    jumps(s0, s1, state(e, ip_x2), state(e, ip_x3f), tol);
                    ip_d[2 * k + 1] = jk ? Real{1} : Real{0};
                    any = any || jk;
                }
                // A nonlinear capacitor (F-S-6): tested in CHARGE, the quantity
                // the event conserves (in voltage a smooth constant-current
                // charge through a law whose C changes 100x reads as a jump);
                // the noise floor is the voltage one times C(v1), the allowance
                // δt_loc·|i(0−)|.
                for (Size k = 0; k < nn; ++k) {
                    const auto& e = ncs[k];
                    const Real v1 = ncv(e, ip_x1);
                    const Real tol = models::NonlinearCapacitor::capacitance(e.params, v1) *
                                         (Real{1e-8} * (Real{1} + std::abs(e.v_prev) + std::abs(v1)) +
                                          v_floor(e)) +
                                     allow(e.i_prev, ne + k);
                    const bool jk = law_jumps(e.q_prev, ncq(e, ip_x1),
                                              [&](const Vector& y) { return ncq(e, y); }, tol);
                    ip_nc[3 * k + 2] = jk ? Real{1} : Real{0};
                    any = any || jk;
                }
                // a saturable core: in flux, the allowance δt_loc·|v_L(0−)|
                for (Size k = 0; k < nsat; ++k) {
                    const auto& e = sats[k];
                    // row 0's v_L is the core's rate at i0; a current that stops
                    // leaves saturation and its flux rate grows up to L(0)/L(i0) times it
                    const auto r0v = v_l0(e.from, e.to, e.i_L_old, ip_x1[e.branch_var_id], ne);
                    const Real v0 = r0v ? std::abs(r0v->first) : std::abs(e.V_L_old);
                    Real ks = Real{1};
                    if (r0v) {
                        const Real l0 = models::SaturableInductor::inductance(Real{0}, e.params);
                        const Real li = models::SaturableInductor::inductance(e.i_L_old, e.params);
                        if (li > Real{0} && std::isfinite(l0) && l0 > li) ks = l0 / li;
                    }
                    const Real vk = ks > Real{1} ? std::max(v0, std::min(ks * v0, r0v->second)) : v0;
                    const Real tol = snoise(e, ip_x1) + allow(vk, ne + nn + k);
                    const bool jk = law_jumps(e.lambda_old, slam(e, ip_x1),
                                              [&](const Vector& y) { return slam(e, y); }, tol);
                    ip_sl[3 * k + 2] = jk ? Real{1} : Real{0};
                    any = any || jk;
                }
                return any;
            };
            bool jumped = detect();
            // A diode stage 1 turned (its bits differ from the event start's):
            // a state that moved at a finite rate after the event and stopped
            // when that diode turned, at θ inside stage 1, makes |d| ≤ θ·|ẋ(0+)|
            // with ẋ(0+) the rate in the mode the event STARTED in — the gate
            // mask after the event with the diode bits before stage 1 (a current
            // source moving a node 0.7 V in 80 ps until a diode clamps it: a
            // state event the step does not locate, not a jump; ẋ(0−) = 0 there,
            // the switch held the node). That rate is the start mode's own probe
            // after its fast modes: three single stages from x0 in it, Δ2 = γh·ẋ where its own
            // test finds no jump.
            // A real jump is a fast mode of the start mode and leaves Δ2 at the
            // slow rate (a capacitor dumped through a switch whose stage 1 also
            // turns a diode is still recorded). Measured only when the test
            // fired (impulsive candidates); a failed solve keeps the old bound.
            if (jumped && solved && has_diodes &&
                rs_bits0.size() == diodes.entries().size()) {
                diodes.snapshot_on_bits_into(ip_bits1);
                if (ip_bits1 != rs_bits0) {
                    const auto stamped_1 = stamped_mask;
                    const bool cycle_1 = mask_cycle;
                    diodes.restore_on_bits(rs_bits0);
                    step::restore(history, hs, ip_hist, ip_hs);
                    b_extra = ip_b;
                    x = ip_x1;
                    bool m1_ok = true, y3_ok = false;
                    try {
                        run_event_iteration(t1, dt_eq, true, true);
                    } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                        throw;
                    } catch (const std::runtime_error&) {
                        m1_ok = false;
                    }
                    if (m1_ok) {
                        ip_y1 = x;
                        stage_from(ip_y1, nullptr, t1);
                        m1_ok = solved;
                        ip_y2 = x;
                        if (m1_ok) stage_from(ip_y2, nullptr, t1);   // x: y3
                        y3_ok = m1_ok && solved;   // may leave the law's range: below
                        if (!y3_ok) x = ip_y2;
                        solved = true;
                    }
                    step::restore(history, hs, ip_hist, ip_hs);   // x0's histories: s0 below
                    if (m1_ok) {
                        // per state, over one stage of the start mode: a smooth move
                        // (no jump of that mode by the rule's d-test, |Δ1 − Δ2| ≤ |Δ2|/γ
                        // + noise) is bounded by |Δ2|. A jump of that mode (Δk = s +
                        // f·ρ^(k−1): one fast mode of factor ρ, tail f, slow motion s)
                        // only by its slow rate, Aitken's s = (Δ1Δ3 − Δ2²)/(Δ1 + Δ3 −
                        // 2Δ2), held to ≤ |Δ2|: |Δ2| there holds the fast tail
                        // c·ρ(1 − ρ), and at ρ ≈ 0.18..0.23 it hid a real 4.93 µJ share
                        // (review). (Not the full d'-test: the start mode's later
                        // stages leave the state's range — a 14 V stage of the clamp's
                        // ramp reaches a junction law's floor at stage 3, whose
                        // Newton solve then fails: no third stage, no Aitken.)
                        auto m1 = [&](Real s0, Real a1, Real a2, Real a3, Real noise) {
                            const Real d1 = a1 - s0, d2 = a2 - a1, d3 = a3 - a2;
                            if (!(std::abs(d1 - d2) > std::abs(d2) / kGamma + noise)) return std::abs(d2);
                            if (!y3_ok) return Real{0};   // a jump of the start mode, no s
                            const Real den = d1 + d3 - Real{2} * d2;
                            const Real sl = std::abs(den) > Real{1e-12} * (std::abs(d1) + std::abs(d2) + std::abs(d3))
                                ? (d1 * d3 - d2 * d2) / den
                                : d3;
                            return std::min(std::abs(sl), std::abs(d2));
                        };
                        for (Size k = 0; k < ne; ++k) {
                            const auto& e = ents[k];
                            const Real s0 = is_cap(e) ? e.v_prev : e.i_prev;
                            const Real a1 = state(e, ip_y1);
                            ip_m1[k] = m1(s0, a1, state(e, ip_y2), state(e, x),
                                          Real{1e-8} * (Real{1} + std::abs(s0) + std::abs(a1)) +
                                              floor_of(e));
                        }
                        for (Size k = 0; k < nn; ++k) {
                            const auto& e = ncs[k];
                            const Real v1 = ncv(e, ip_y1);
                            ip_m1[ne + k] = m1(e.q_prev, ncq(e, ip_y1), ncq(e, ip_y2), ncq(e, x),
                                               models::NonlinearCapacitor::capacitance(e.params, v1) *
                                                   (Real{1e-8} * (Real{1} + std::abs(e.v_prev) + std::abs(v1)) +
                                                    v_floor(e)));
                        }
                        for (Size k = 0; k < nsat; ++k) {
                            const auto& e = sats[k];
                            ip_m1[ne + nn + k] = m1(e.lambda_old, slam(e, ip_y1), slam(e, ip_y2),
                                                    slam(e, x), snoise(e, ip_y1));
                        }
                    }
                    diodes.restore_on_bits(ip_bits1);
                    step::restore(history, hs, ip_hist, ip_hs);
                    stamped_mask = stamped_1;
                    mask_cycle = cycle_1;
                    if (m1_ok) {
                        // A state over the old bound but within the start mode's
                        // motion MOVED (flag 2): it is carried to x0 + J like a
                        // jump — else stage 2's pseudo-state carries the move
                        // (−0.7107 V for the clamp's −0.71) — but recorded by
                        // nobody (the source did the work; no loss, no right
                        // limit at t_from: the state is continuous there).
                        ip_f0.resize(ne + nn + nsat);
                        for (Size k = 0; k < ne; ++k) ip_f0[k] = ip_d[2 * k + 1];
                        for (Size k = 0; k < nn; ++k) ip_f0[ne + k] = ip_nc[3 * k + 2];
                        for (Size k = 0; k < nsat; ++k) ip_f0[ne + nn + k] = ip_sl[3 * k + 2];
                        jumped = detect();
                        for (Size k = 0; k < nsat; ++k) {
                            if (ip_f0[ne + nn + k] != Real{0} && ip_sl[3 * k + 2] == Real{0}) {
                                ip_sl[3 * k + 2] = Real{2};
                            }
                        }
                        for (Size k = 0; k < ne; ++k) {
                            if (ip_f0[k] != Real{0} && ip_d[2 * k + 1] == Real{0}) ip_d[2 * k + 1] = Real{2};
                        }
                        for (Size k = 0; k < nn; ++k) {
                            if (ip_f0[ne + k] != Real{0} && ip_nc[3 * k + 2] == Real{0}) {
                                ip_nc[3 * k + 2] = Real{2};
                            }
                        }
                    }
                }
            }
            // A RAMP, not a jump (the split's, armed by restart_lined): a state
            // that leaves the event at a finite rate r = ẋ(0+) and comes to rest
            // at θ inside the probe (a Newton freewheel diode's current reaching
            // zero 84 ns after a gate edge, γh = 73 ns) gives Δ1 = rγh,
            // Δ2 = r(θ − γh), Δ3 = 0 and the test above fires for θ < 1.185γh: the
            // current would be discarded as an impulse (½·i·θ of charge lost), and
            // integrated across instead SDIRK's x0* reverses it (V(sw) −33 V).
            // It is cut at θ (restart_lined: piece A on the slope, piece B from
            // rest). r is read by one backward-Euler stage of ε = 1e-3·γh from x0
            // (the start's own slope; a fast mode of τ gives r = A/(τ + ε)), and
            // θ = |s3 − s0|/|r| with s3 at rest (|Δ3| ≤ 1e-2·|s3 − s0|).
            // Threshold θ ≥ γ²h + ε, from the test itself: one mode of τ, ρ =
            // τ/(τ + γh), Δk = Aρ^(k−1)(1 − ρ), fires iff ρ < γ/(1 + γ) ⇔ τ < γ²h,
            // and then θ = (τ + ε)(1 − ρ³) < γ²h + ε: every fast mode the test
            // flags stays an impulse (a switch cut, τ = L/R_off = 5 ps, reads
            // θ ≈ ε). A ramp shorter than γ²h is, to the probe, such a mode: it
            // stays an impulse too, its error the rule's own for a mode of τ < γ²h,
            // the state's integral displaced by ≤ ½|Δs|·γ²h (ll15's start-up
            // edges: ≤ 0.64 nC each). Linear entries only, every flagged one a
            // ramp; a saturable core or nonlinear capacitor flagged keeps the
            // impulse. shortcut: a slope that does not end at rest (|Δ3| large)
            // stays an impulse; upgrade with a two-slope θ if one matters.
            // (a stage 1 that turned a PWL diode keeps the impulse: piece B would
            // start from the pre-event bits, rs_cut.bits below)
            if (split && solved && rs_cut.arm && std::isnan(rs_cut.t) &&
                (!has_diodes || (diodes.snapshot_on_bits_into(ip_bits1), ip_bits1 == rs_bits0))) {
                bool all = jumped;   // (not jumped: the late ramp end below)
                for (Size k = 0; k < nn; ++k) all = all && ip_nc[3 * k + 2] == Real{0};
                for (Size k = 0; k < nsat; ++k) all = all && ip_sl[3 * k + 2] == Real{0};
                for (Size k = 0; k < ne; ++k) all = all && ip_d[2 * k + 1] != Real{2};
                Real th = std::numeric_limits<Real>::infinity(), tr = 0, ts = 0;
                Size tk = ne;
                if (all) {
                    const Real eps = Real{1e-3} * h_s;
                    const Vector x_k = x, b_k = b_extra;
                    const Size it_k = iters;
                    const bool fl_k = flipped, cy_k = mask_cycle;
                    const auto st_k = stamped_mask;
                    step::restore(history, hs, ip_hist, ip_hs);
                    x = ip_x1;
                    // stage 1's b_extra with its history part for ε (the sources and
                    // a b_extra_fn keep their t1 reading: one user call per solve
                    // time, as stage_from). So the sources, b_extra and a line's
                    // history are frozen at stage 1's time t1 = t_from + h_s, one stage
                    // length (not ε) from the probe's own time: the rate r is off by
                    // O(u̇·h_s/u) relative for a time-varying forcing u (zero for a
                    // constant one); ip_x3f, which tot reads, is frozen the same way,
                    // so θ = tot/r keeps one convention
                    Vector hb_e;
                    history.compute_b_extra_backward_euler(eps, hb_e);
                    b_extra = ip_b - ip_h0 + hb_e;
                    // the run's Newton round-off budget and counters are not the
                    // probe's (a tiny-ε solve, as event_right_limit's)
                    const auto nr_s = newton_roundoff_run;
                    const auto nr_n = result.newton_roundoff_accepts;
                    const auto nr_w = result.newton_roundoff_omega_max;
                    const auto nr_r = result.newton_roundoff_row;
                    try {
                        run_event_iteration(t_from + eps, Real{2} * eps, true, true);
                    } catch (const std::runtime_error&) {
                        all = false;   // (a budget too: the probe's, not the run's)
                    }
                    newton_roundoff_run = nr_s;
                    result.newton_roundoff_accepts = nr_n;
                    result.newton_roundoff_omega_max = nr_w;
                    result.newton_roundoff_row = nr_r;
                    for (Size k = 0; all && k < ne; ++k) {
                        if (ip_d[2 * k + 1] == Real{0}) continue;
                        const auto& e = ents[k];
                        const Real s0 = is_cap(e) ? e.v_prev : e.i_prev;
                        const Real r = (state(e, x) - s0) / eps;
                        const Real tot = state(e, ip_x3f) - s0;
                        const Real tk_ = r != Real{0} ? tot / r : Real{-1};
                        all = tk_ >= kGamma * h_s + eps && tk_ < Real{2} * h_s &&
                              std::abs(state(e, ip_x3f) - state(e, ip_x2)) <= Real{1e-2} * std::abs(tot);
                        if (all && tk_ < th) {
                            th = tk_;
                            tr = r;
                            tk = k;
                            ts = state(e, ip_x3f);
                        }
                    }
                    step::restore(history, hs, ip_hist, ip_hs);
                    x = x_k;
                    b_extra = b_k;
                    iters = it_k;
                    flipped = fl_k;
                    mask_cycle = cy_k;
                    stamped_mask = st_k;
                }
                // A ramp that ends after 1.185γh: the test does not fire there (with Δ3 = 0
                // its d' term (1 + 1/γ)|Δ2| passes |Δ1 − Δ2| at θ = 1.185γh) and SDIRK
                // integrated across the end (+17 % charge at θ = 2.46γh). Stage 1 lies on
                // the slope (BE is exact on a ramp: no ε solve) and the state rests at
                // s0 + rθ, θ = (s3 − s0)/r. Read in both readings, as the test is (a
                // capacitor tracking a sine rests in the frozen one only): θ ≤ 2γh: |Δ3| ≤
                // 1e-2·|s3 − s0|, r = Δ1/γh; 2γh < θ < 3γh: Δ3 short of Δ2 by more than
                // (1 + 1/γ)|Δ1 − Δ2| (the test mirrored: a mode gives |Δ2 − Δ3| =
                // ρ|Δ1 − Δ2|, a constant curvature equal ones), r the mean of Δ1, Δ2 (a
                // diode's log-law drop slows the slope's end: Δ1 = Δ2 + 1.2 %). Then one
                // more frozen stage from s3 must read the rest (|Δ4| ≤ 1e-2·|s3 − s0|): an
                // extremum also reads Δ = (2, 1, 0)·c (an LC's peak) and reverses there.
                // That solve is paid only on these shapes.
                // shortcut: a ramp ending after 3γh (0.88·h) is not read (integrated
                // across: +6.5 % of its charge at 0.88·h, +2.1 % at 0.95·h); nor are
                // nonlinear capacitors and saturable cores. Upgrade with stages past 3γh
                // on every steady ramp if one matters (solves on every restart piece).
                // Also when the test fired but read no ramp end above (its flag on a
                // capacitor the ramp feeds: the cap's rate reverses at θ ≈ 2γh, |Δ1 − Δ2|
                // passing |Δ2|/γ by 0.4 %; a −50 % charge impulse at h = 1.5 µs), on the
                // unflagged states only (a flagged one's decay after its jump reads as a
                // ramp to rest).
                if (!(all && tk < ne)) {
                    bool have4 = false, ok4 = false;
                    Vector x4;   // the fourth stage's solution (assigned on the shapes only)
                    // one reading's shape: 0 none, 1 at rest by stage 3, 2 the stage-3 kink
                    auto shape = [&](Real s0, Real s1, Real s2, Real s3, Real tol) {
                        const Real d1 = s1 - s0, d2 = s2 - s1, d3 = s3 - s2, tot = s3 - s0;
                        if (!(std::abs(tot) > Real{100} * tol && std::abs(d1) > tol && d1 * d2 >= Real{0} &&
                              d1 * d3 >= Real{0} && std::abs(d2) <= std::abs(d1))) {
                            return 0;
                        }
                        if (std::abs(d3) <= Real{1e-2} * std::abs(tot)) return 1;
                        return std::abs(d2 - d3) > (Real{1} + Real{1} / kGamma) * std::abs(d1 - d2) + tol ? 2 : 0;
                    };
                    for (Size k = 0; k < ne; ++k) {
                        if (ip_d[2 * k + 1] != Real{0}) continue;   // (a flagged state: its jump's decay)
                        const auto& e = ents[k];
                        const Real s0 = is_cap(e) ? e.v_prev : e.i_prev;
                        const Real s1 = state(e, ip_x1), s3 = state(e, ip_x3f);
                        const Real d1 = s1 - s0, d2 = state(e, ip_x2) - s1;
                        const Real tot = s3 - s0;
                        const Real tol = Real{1e-8} * (Real{1} + std::abs(s0) + std::abs(s1)) + floor_of(e);
                        // both readings, as the test's: a state tracking a moving source
                        // rests in the frozen one only (a rectifier's capacitor at a sine)
                        const int sh = shape(s0, s1, state(e, ip_x2), s3, tol);
                        if (sh == 0 || shape(s0, s1, state(e, ip_x2m), state(e, ip_x3m), tol) != sh) continue;
                        const bool rest3 = sh == 1;
                        if (!have4) {   // the fourth stage, from x3 (the probe's frozen reading)
                            have4 = true;
                            const Vector x_k = x, b_k = b_extra;   // (as the ε solve: this shape only)
                            const Size it_k = iters;
                            const bool fl_k = flipped, cy_k = mask_cycle, sv = solved;
                            const auto st_k = stamped_mask;
                            const auto nr_s = newton_roundoff_run;
                            const auto nr_n = result.newton_roundoff_accepts;
                            const auto nr_w = result.newton_roundoff_omega_max;
                            const auto nr_r = result.newton_roundoff_row;
                            try {   // (a round-off budget too: the probe's, not the run's)
                                stage_from(ip_x3f, nullptr, t1);
                                ok4 = solved;
                            } catch (const std::runtime_error&) {
                                ok4 = false;
                            }
                            if (ok4) x4 = x;
                            solved = sv;
                            newton_roundoff_run = nr_s;
                            result.newton_roundoff_accepts = nr_n;
                            result.newton_roundoff_omega_max = nr_w;
                            result.newton_roundoff_row = nr_r;
                            step::restore(history, hs, ip_hist, ip_hs);
                            if (has_diodes) diodes.restore_on_bits(ip_bits1);
                            x = x_k;
                            b_extra = b_k;
                            iters = it_k;
                            flipped = fl_k;
                            mask_cycle = cy_k;
                            stamped_mask = st_k;
                        }
                        if (!(ok4 && std::abs(state(e, x4) - s3) <= Real{1e-2} * std::abs(tot))) continue;
                        const Real r = rest3 ? d1 / h_s : (d1 + d2) / (Real{2} * h_s);   // the slope's mean rate
                        const Real tk_ = tot / r;
                        if (tk_ < th) {
                            th = tk_;
                            tr = r;
                            tk = k;
                            ts = s3;
                        }
                    }
                    all = true;
                }
                if (all && tk < ne) {
                    // the uncut pass goes on as before (an impulse); restart_lined
                    // discards it and cuts at t_from + θ
                    rs_cut.t = t_from + th;
                    rs_cut.kink = true;
                    rs_cut.kink_k = tk;
                    rs_cut.kink_r = tr;
                    rs_cut.kink_s = ts;
                    rs_cut.pre = rs_bits0;
                    rs_cut.bits = rs_bits0;   // no diode flips at a ramp's end
                    rs_cut.off = false;
                    rs_cut.vf0 = false;
                }
            }
            // jumped: a recorded jump (flag 1); moving: any state carried
            bool moving = jumped;
            for (Size k = 0; k < ne; ++k) moving = moving || ip_d[2 * k + 1] != Real{0};
            for (Size k = 0; k < nn; ++k) moving = moving || ip_nc[3 * k + 2] != Real{0};
            for (Size k = 0; k < nsat; ++k) moving = moving || ip_sl[3 * k + 2] != Real{0};
            auto refuse_jump = [&](Index br, Real dp, const char* kind, const char* unit,
                                   const char* why) {
                const std::string name(graph.branch_name(br));
                throw UnsupportedError(
                    "pwl", "impulse", name, kind,
                    std::format("discontinuity_restart: at t = {} the event "
                                "moves {} '{}' by {:.6g} {} in an instant; {}; "
                                "run this circuit without discontinuity_restart.",
                                t_from, kind, name, dp, unit, why));
            };
            // A saturable core's jump is carried in FLUX (λ0+ = λ0 + J_λ, i0+ from
            // the law's inverse): the stateless laws. The hysteretic law's λ(i)
            // depends on its (H, M) path and has no inverse here: refused by name.
            for (Size k = 0; k < nsat; ++k) {
                const auto& e = sats[k];
                if (ip_sl[3 * k + 2] != Real{0} && e.params.ja) {
                    refuse_jump(e.branch_id,
                                Real{2} * ip_x1[e.branch_var_id] - ip_x2m[e.branch_var_id] - e.i_L_old,
                                "saturable_inductor", "A",
                                "the consistent restart carries a saturable core's jump in "
                                "flux on the atan, table and gapped-core laws, not on the "
                                "hysteretic (Jiles-Atherton) law");
                }
            }
            // A jumping state's whole jump, one mode at a time: J = d/(1 − a)²,
            // a = d'/d (moved reading; < γ/(1 + γ) by the rule): per mode
            // d = −J(1 − a)², d' = a·d. With d alone the a(2 − a)·J left in x0+
            // came back reversed through stage 2's pseudo-state (0.955 A of a
            // 100 A IGBT cut held by its FWD, a = 0.0034: τ = L·g_off = 1 ps at
            // dt 1 ns). Other states keep d (O(h²) on a smooth trajectory). A
            // nonlinear capacitor's in charge: q0+ = q0 + J_q (the stages are
            // charge-form solves of the law). Two or more jumping states: the
            // vector series below replaces these.
            ip_js.clear();
            for (Size k = 0; k < ne; ++k) {
                const auto& e = ents[k];
                const Real s0 = is_cap(e) ? e.v_prev : e.i_prev;
                const Real s1 = state(e, ip_x1), s2 = state(e, ip_x2m);
                const Real dp = Real{2} * s1 - s2 - s0;
                Real jd = dp;
                if (ip_d[2 * k + 1] != Real{0}) {
                    const Real a = std::clamp((Real{2} * s2 - s1 - state(e, ip_x3m)) / dp, Real{0},
                                              kGamma / (Real{1} + kGamma));
                    jd = dp / ((Real{1} - a) * (Real{1} - a));
                    ip_js.push_back(k);
                }
                ip_d[2 * k] = jd;
            }
            for (Size k = 0; k < nn; ++k) {
                if (ip_nc[3 * k + 2] == Real{0}) continue;
                const auto& e = ncs[k];
                const Real q1 = ncq(e, ip_x1), q2 = ncq(e, ip_x2m);
                const Real dq = Real{2} * q1 - q2 - e.q_prev;
                const Real a = dq != Real{0}
                    ? std::clamp((Real{2} * q2 - q1 - ncq(e, ip_x3m)) / dq, Real{0},
                                 kGamma / (Real{1} + kGamma))
                    : Real{0};
                ip_nc[3 * k + 1] = e.q_prev + dq / ((Real{1} - a) * (Real{1} - a));
                ip_js.push_back(ne + k);
            }
            for (Size k = 0; k < nsat; ++k) {
                if (ip_sl[3 * k + 2] == Real{0}) continue;
                const auto& e = sats[k];
                const Real l1 = slam(e, ip_x1), l2 = slam(e, ip_x2m);
                const Real dl = Real{2} * l1 - l2 - e.lambda_old;
                const Real a = dl != Real{0}
                    ? std::clamp((Real{2} * l2 - l1 - slam(e, ip_x3m)) / dl, Real{0},
                                 kGamma / (Real{1} + kGamma))
                    : Real{0};
                ip_sl[3 * k + 1] = e.lambda_old + dl / ((Real{1} - a) * (Real{1} - a));
                ip_js.push_back(ne + nn + k);
            }
            // A mode with structural dependent states (ideal elements) keeps
            // the SDIRK x3 projection and the tracker's record (one service
            // owns an ideal element's re-initialisation; both would record
            // the same jump twice).
            const bool structural = structure.active() &&
                                    !structure.check(stamped_mask, true).dependent.empty();
            // The whole jump as a VECTOR (derivation in solver/jump_series.hpp and
            // fixes/jump-conservation.md): the stages' second differences D_k
            // (D1 = d, D2 = d') are a Krylov sequence of the stage map, J = [D1 …
            // Dm]·(I − H)⁻²·e1. The per-state a is that series for one mode per
            // state; two modes of different a in one floating island (C1 –1 mΩ–
            // C2 –R2– C3) took a different multiple per state and left the
            // island's charge off by 3.4 %. J lies in span{D_k} with ONE
            // coefficient vector for every state, so each charge (flux) the stages
            // conserve J conserves to rounding — over ALL states: a state of the
            // island the test does not flag (a mode the grid resolves) takes the
            // same combination (ladders of five or more capacitors lost 8 % of
            // their charge when only the flagged states did — review). A Ritz value
            // outside the rule's fast range (ρ > γ/(1 + γ): a mode the grid
            // integrates, slow content) keeps factor 1, as the rule's d keeps a
            // state that does not jump. m modes take m + 2 stages: m grows while
            // the fit of D_{m+1} is above the stages' noise (the rule's floor),
            // to m = 6. Fallbacks, in order (each conserves less): the fit over the
            // flagged states only (more than six modes over all states); the
            // per-state a (a stage failed, a source jump inside the extra stages,
            // or more than six modes among the flagged states). shortcut: those
            // fallbacks do not conserve an island's charge that involves states
            // outside the fit; upgrade if a circuit shows them (more than six
            // distinct modes at one event).
            ip_xs.clear();
            bool stages_ok = true;
            // x0 per entry, read now: each extra stage moves the histories
            ip_s0.resize(ne + nn + nsat);
            for (Size k = 0; k < ne; ++k) ip_s0[k] = is_cap(ents[k]) ? ents[k].v_prev : ents[k].i_prev;
            for (Size k = 0; k < nn; ++k) ip_s0[ne + k] = ncs[k].q_prev;
            for (Size k = 0; k < nsat; ++k) ip_s0[ne + nn + k] = sats[k].lambda_old;
            ip_s0v.resize(nn);
            for (Size k = 0; k < nn; ++k) ip_s0v[k] = ncs[k].v_prev;
            // the stage values of entry k (k < ne: linear; then the nonlinear
            // capacitors' charges; then the saturable cores' fluxes) at stage j
            // (0 = x0, 1..3 the probe, 4.. ip_xs)
            auto sval = [&](Size k, Index j) -> Real {
                if (j == 0) return ip_s0[k];
                const Vector& y = j == 1 ? ip_x1 : j == 2 ? ip_x2m : j == 3 ? ip_x3m
                                                                       : ip_xs[static_cast<Size>(j - 4)];
                return k < ne ? state(ents[k], y)
                       : k < ne + nn ? ncq(ncs[k - ne], y) : slam(sats[k - ne - nn], y);
            };
            auto stage_to = [&](Index j) {   // stages up to j exist (ip_xs)
                while (stages_ok && 3 + static_cast<Index>(ip_xs.size()) < j) {
                    const Index have = 3 + static_cast<Index>(ip_xs.size());
                    const Vector& prev = have == 3 ? ip_x3m : ip_xs.back();
                    const Real tk = t1 + static_cast<Real>(have) * h_s;
                    if (moved && !src_move(ip_sk, tk)) {
                        stages_ok = false;
                        break;
                    }
                    ip_xk = prev;
                    x = ip_xk;
                    stage_from(ip_xk, moved ? &ip_sk : nullptr, moved ? tk : t1);
                    if (!solved) {
                        solved = true;
                        stages_ok = false;
                        break;
                    }
                    ip_xs.push_back(x);
                }
                return stages_ok;
            };
            // the series over the entries in ip_js; writes J into ip_d / ip_nc
            auto series = [&](bool all) -> bool {
                const Size ns = ip_js.size();
                const auto nsi = static_cast<Index>(ns);
                ip_w.resize(nsi);
                // thr2: the stages' noise with the rule's floors (the fit's
                // acceptance); thr2r: a linear state's relative part alone (the
                // fit's growth). F-R-4: the floor tol_i = g_leak·(1 + v_max) reads
                // v_max off stage 1's impulse voltage (6.5 kV for a forward
                // converter's cut, tol_i 19.5 mA), so m = 1 passed it and the
                // magnetizing mode (ρ = 0.013) of a two-winding cut stayed out of
                // J: 8 mA in the secondary, D_rect held off for a step (first order).
                // The stages are one mode's linear map (single solves), so the
                // Krylov fit keeps growing while D_{m+1} is above their rounding.
                // It stops once the span is invariant: the slow content adds one
                // Ritz value ρ ≈ 1 (held at factor 1) and the residual drops to
                // rounding (forward cut: ρ 3.4e-4, 0.013, 0.99997, m = 3; the
                // half bridge's: 1.3e-3, 1.0000, m = 2).
                Real thr2 = 0, thr2r = 0;
                for (Size i = 0; i < ns; ++i) {
                    const Size k = ip_js[i];
                    Real w = 0, noise = 0;
                    if (k < ne) {
                        const auto& e = ents[k];
                        w = std::sqrt(e.C_or_L);
                        noise = Real{1e-8} * (Real{1} + std::abs(sval(k, 0)) + std::abs(sval(k, 1))) +
                                floor_of(e);
                    } else if (k < ne + nn) {
                        const auto& e = ncs[k - ne];
                        const Real v1 = ncv(e, ip_x1);
                        const Real c1 = models::NonlinearCapacitor::capacitance(e.params, v1);
                        w = Real{1} / std::sqrt(c1);
                        noise = c1 * (Real{1e-8} * (Real{1} + std::abs(ip_s0v[k - ne]) + std::abs(v1)) +
                                      v_floor(e));
                    } else {   // a flux: energy weight 1/√L(i1)
                        const auto& e = sats[k - ne - nn];
                        const Real l1 = std::abs(pwl::SaturableInductorHistory::flux_and_inductance(
                            e, ip_x1[e.branch_var_id]).second);
                        w = Real{1} / std::sqrt(l1);
                        noise = snoise(e, ip_x1);
                    }
                    ip_w[static_cast<Index>(i)] = w;
                    thr2 += (w * noise) * (w * noise);
                    // (the relative part: the floor's terms dropped)
                    Real nr = Real{1e-8} * (Real{1} + std::abs(sval(k, 0)) + std::abs(sval(k, 1)));
                    if (k >= ne && k < ne + nn) {
                        const auto& e = ncs[k - ne];
                        const Real v1 = ncv(e, ip_x1);
                        nr = models::NonlinearCapacitor::capacitance(e.params, v1) * Real{1e-8} *
                             (Real{1} + std::abs(ip_s0v[k - ne]) + std::abs(v1));
                    } else if (k >= ne + nn) {
                        const auto& e = sats[k - ne - nn];
                        const Real i1 = ip_x1[e.branch_var_id];
                        nr = std::abs(pwl::SaturableInductorHistory::flux_and_inductance(e, i1).second) *
                             Real{1e-8} * (Real{1} + std::abs(e.i_L_old) + std::abs(i1));
                    }
                    thr2r += (w * nr) * (w * nr);
                }
                auto second = [&](Index j, Vector& out) {   // D_{j+1}, unweighted
                    out.resize(nsi);
                    for (Size i = 0; i < ns; ++i) {
                        const Size k = ip_js[i];
                        out[static_cast<Index>(i)] =
                            Real{2} * sval(k, j + 1) - sval(k, j) - sval(k, j + 2);
                    }
                };
                const Index mmax = std::min<Index>(nsi, 6);
                Index m = 1, m_ok = 0;   // m_ok: the last fit within thr2
                Real r2 = 0;
                for (;; ++m) {
                    if (!stage_to(m + 2)) {
                        if (m_ok == 0) return false;
                        m = m_ok;   // a later stage failed: the fit the floors accepted
                        ip_c = ip_c_ok;
                        r2 = 0;
                        break;
                    }
                    ip_Dw.resize(nsi, m + 1);
                    for (Index j = 0; j <= m; ++j) {
                        second(j, ip_sk);
                        ip_Dw.col(j) = ip_sk.cwiseProduct(ip_w);
                    }
                    r2 = solver::jump_series_fit(ip_Dw, m, ip_c);
                    if (!(r2 > thr2r) || m == mmax) break;
                    if (!(r2 > thr2)) {
                        m_ok = m;
                        ip_c_ok = ip_c;
                    }
                }
                if (r2 > thr2 && m_ok > 0) {   // (D_{m+1}'s residual is not monotone in m)
                    m = m_ok;
                    ip_c = ip_c_ok;
                    r2 = 0;
                }
                if (r2 > thr2 && nsi > mmax) return false;
                if (!solver::jump_series_coeffs(ip_c, kGamma / (Real{1} + kGamma), ip_g)) return false;
                Vector jv = Vector::Zero(nsi);
                for (Index j = 0; j < m; ++j) {
                    second(j, ip_sk);
                    jv += ip_g[j] * ip_sk;
                }
                if (!jv.allFinite()) return false;
                for (Size i = 0; i < ns; ++i) {
                    const Size k = ip_js[i];
                    const Real ji = jv[static_cast<Index>(i)];
                    if (k < ne) {
                        ip_d[2 * k] = ji;
                    } else if (k < ne + nn) {
                        ip_nc[3 * (k - ne) + 1] = ip_s0[k] + ji;
                        // carried by the series without the rule's flag: moved, unrecorded
                        if (all && ip_nc[3 * (k - ne) + 2] == Real{0}) ip_nc[3 * (k - ne) + 2] = Real{3};
                    } else {
                        const Size q = k - ne - nn;
                        ip_sl[3 * q + 1] = ip_s0[k] + ji;
                        if (all && ip_sl[3 * q + 2] == Real{0}) ip_sl[3 * q + 2] = Real{3};
                    }
                }
                return true;
            };
            if (solved && moving && ne + nn + nsat >= 2) {
                ip_f0.assign(ip_js.begin(), ip_js.end());   // the flagged entries
                ip_js.clear();   // every state but a hysteretic core (no inverse: not carried)
                for (Size k = 0; k < ne + nn + nsat; ++k) {
                    if (k < ne + nn || !sats[k - ne - nn].params.ja) ip_js.push_back(k);
                }
                if (!series(true) && ip_f0.size() >= 2) {
                    ip_js.resize(ip_f0.size());
                    for (Size i = 0; i < ip_f0.size(); ++i) ip_js[i] = static_cast<Size>(ip_f0[i]);
                    (void)series(false);
                }
                step::restore(history, hs, ip_hist, ip_hs);
            }
            Real e_jump = 0;
            Size dom = 0;
            Real dom_e = -1;
            for (Size k = 0; k < ne; ++k) {
                const Real jd = ip_d[2 * k];
                const Real ek = Real{0.5} * ents[k].C_or_L * jd * jd;
                if (ip_d[2 * k + 1] == Real{2}) continue;   // a move: no loss
                e_jump += ek;
                if (ip_d[2 * k + 1] == Real{1} && ek > dom_e) {
                    dom_e = ek;
                    dom = k;
                }
            }
            for (const auto& tc : history.transformer_couplings()) {
                const Real m =
                    models::TwoWindingTransformer::mutual_inductance(tc.params);
                if (ip_d[2 * tc.p_entry_idx + 1] == Real{2} || ip_d[2 * tc.s_entry_idx + 1] == Real{2}) continue;
                e_jump += m * ip_d[2 * tc.p_entry_idx] * ip_d[2 * tc.s_entry_idx];
            }
            // A nonlinear capacitor that jumps: v0+ = Q⁻¹(q0+), its energy from
            // the law (jump_energy: ∫(Q − Q(v0)) dv), never ½·C·ΔV² with a
            // frozen C. ip_nc per device: (v0+, q0+, jumped).
            bool nc_jumped = false;
            for (Size k = 0; k < nn; ++k) {
                if (ip_nc[3 * k + 2] == Real{0}) continue;
                const auto& e = ncs[k];
                const Real qp = ip_nc[3 * k + 1];
                const Real vp = models::NonlinearCapacitor::voltage_of_charge(e.params, qp, ncv(e, ip_x1));
                if (!std::isfinite(vp)) {
                    refuse_jump(e.branch_id, Real{2} * ncv(e, ip_x1) - ncv(e, ip_x2m) - e.v_prev,
                                "nonlinear_capacitor", "V",
                                "the charge after it lies outside the law's range");
                }
                ip_nc[3 * k] = vp;
                nc_jumped = true;
                if (ip_nc[3 * k + 2] == Real{2}) continue;   // a move: no loss
                // (flag 3, carried by the series: part of J like an unflagged
                // linear state — its energy is the record's too)
                const Real ek = models::NonlinearCapacitor::jump_energy(e.params, e.v_prev, vp);
                e_jump += ek;
                if (ip_nc[3 * k + 2] == Real{1} && ek > dom_e) {
                    dom_e = ek;
                    dom = ne + k;   // ≥ ne: a nonlinear capacitor
                }
            }
            // A saturable core that jumps: i0+ = λ⁻¹(λ0+), its energy from the law
            // (∫(λ − λ(i0)) di). ip_sl per device: (i0+, λ0+, flag).
            bool sl_jumped = false;
            for (Size k = 0; k < nsat; ++k) {
                if (ip_sl[3 * k + 2] == Real{0}) continue;
                const auto& e = sats[k];
                const Real ip = models::SaturableInductor::current_of_flux(
                    e.params, ip_sl[3 * k + 1], ip_x1[e.branch_var_id]);
                if (!std::isfinite(ip)) {
                    refuse_jump(e.branch_id,
                                Real{2} * ip_x1[e.branch_var_id] - ip_x2m[e.branch_var_id] - e.i_L_old,
                                "saturable_inductor", "A",
                                "the restart's estimate of the core's flux after it lies "
                                "past the law's flux limit (the atan law with L_residual = 0 "
                                "saturates at (pi/2)*L_0*I_sat; a table at its flat end), so "
                                "no current carries that flux; give the core L_residual > 0 "
                                "(or extend the table), add a snubber or damping across the "
                                "fast loop the core collapses into, or take a smaller dt");
                }
                ip_sl[3 * k] = ip;
                sl_jumped = true;
                if (ip_sl[3 * k + 2] == Real{2}) continue;   // a move: no loss
                // (flag 3: in saturation a flux move under the allowance is a
                // large current move — 49 % of a clamp's loss was missing, review)
                const Real ek = models::SaturableInductor::jump_energy(e.params, e.i_L_old, ip);
                e_jump += ek;
                if (ip_sl[3 * k + 2] == Real{1} && ek > dom_e) {
                    dom_e = ek;
                    dom = ne + nn + k;   // ≥ ne + nn: a saturable core
                }
            }
            if (structural && sl_jumped) {
                for (Size k = 0; k < nsat; ++k) {
                    if (ip_sl[3 * k + 2] != Real{0}) {
                        refuse_jump(sats[k].branch_id, ip_sl[3 * k] - sats[k].i_L_old,
                                    "saturable_inductor", "A",
                                    "an ideal element's re-initialisation carries "
                                    "linear capacitors and inductors only");
                    }
                }
            }
            if (structural && nc_jumped) {   // the tracker re-initialises linear states only
                for (Size k = 0; k < ncs.size(); ++k) {
                    if (ip_nc[3 * k + 2] != Real{0}) {
                        refuse_jump(ncs[k].branch_id, ip_nc[3 * k] - ncs[k].v_prev,
                                    "nonlinear_capacitor", "V",
                                    "an ideal element's re-initialisation carries "
                                    "linear capacitors and inductors only");
                    }
                }
            }
            // An ideal element's jump is impulsive too (item A): its J is the
            // constraint's share J_i AND the collapse J_f of any fast mode it
            // excites (C1 -S- C2 beside 1 mΩ, τ 1 ps), both modes of the stage
            // map (the share is ρ = 0). Stage 1 from x0 left J_f to the SDIRK
            // pair: R(z) ≈ (1 − c)/z of the collapse in the step's sample
            // (+0.97 % of i at dt 0.5 µs). The tracker
            // still records J_i (from the state vectors); J_f is not recorded.
            const bool impulsive = solved && moving;
            // An ideal share whose states the rule does not flag (each one's d
            // is under its slow motion: C1 -S- C2 beside an LC at a split's
            // half step) is still an ideal jump: its constraint sum K·x jumps
            // (the same test on K·x). Else the right limit pinned every state
            // to x0, which the constraint cannot meet (diverged, no row), and
            // stage 2's pseudo-state carried c·J of the share (item C).
            bool share = false;
            if (structural && solved && !jumped) {
                for (const auto& ds : structure.check(stamped_mask, true).dependent) {
                    Real k0 = 0, k1 = 0, k2 = 0, k3 = 0, kf2 = 0, kf3 = 0, sc = 0;
                    for (Size j = 0; j < ds.states.size(); ++j) {
                        for (Size k = 0; k < ne; ++k) {
                            if (ents[k].branch_id != ds.states[j]) continue;
                            const auto& e = ents[k];
                            const Real s = static_cast<Real>(ds.signs[j]);
                            const Real a0 = is_cap(e) ? e.v_prev : e.i_prev, a1 = state(e, ip_x1);
                            k0 += s * a0; k1 += s * a1;
                            k2 += s * state(e, ip_x2m); k3 += s * state(e, ip_x3m);
                            kf2 += s * state(e, ip_x2); kf3 += s * state(e, ip_x3f);
                            sc += Real{1e-8} * (Real{1} + std::abs(a0) + std::abs(a1)) +
                                  floor_of(e) + allow(ip_r[k], k);
                        }
                    }
                    share = share || (jumps(k0, k1, k2, k3, sc) && jumps(k0, k1, kf2, kf3, sc));
                }
            }
            ip_jump = solved && (jumped || share);   // the right limit adds J (event_right_limit)
            ip_moved = solved && (moving || share);  // the right limit starts from x0
            ip_struct = structural;
            if (!impulsive && solved && moving && L) [[unlikely]] {
                // the lines' stage 1 from x0+ (a window integral is the
                // regular part; the jump is the tracker's record); the run's
                // histories, bits and solution are put back below
                const std::vector<Real> at_x0 = ip_hist;
                for (Size k = 0; k < ne; ++k) ip_hist[2 * k + (is_cap(ents[k]) ? 0 : 1)] += ip_d[2 * k];
                history.restore(ip_hist);
                ln_v0.resize(ne);
                for (Size k = 0; k < ne; ++k) ln_v0[k] = ents[k].v_prev;
                if (has_diodes) diodes.snapshot_on_bits_into(ln_bits);
                history.compute_b_extra_backward_euler(h_s, ip_h1);
                b_extra = ip_b - ip_h0 + ip_h1;
                x = ip_x1;
                bool ln_ok = true;
                try {   // a lines-only solve never fails the run's step
                    run_event_iteration(t_from + h_s, dt_eq, true, true);
                } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                    throw;
                } catch (const std::runtime_error&) {
                    ln_ok = false;
                }
                ln_x1 = x;
                ln_pre = ln_ok && stamped_mask == stamped_s;   // same mode: else the run's own
                ip_hist = at_x0;
                history.restore(ip_hist);
                if (has_diodes) diodes.restore_on_bits(ln_bits);
            }
            if (!impulsive) {
                if (has_ramps && rs_sub.arm && solved && !ip_ev && !(t_from == rl_loc.t) &&
                    sources::source_jump_near<true>(pool, graph, t_from, snap_piece)) [[unlikely]] {
                    // A piece a pulse ramp's corner starts (no time event): a fast mode tracking
                    // the ramp builds its lag s·τ up over τ, which the probe reads as no jump
                    // for z = −h/τ above −1/γ² (and decides no diode sign), so one SDIRK piece
                    // carried it (E_cond −2.6 % at z = −3, a 1 V sample off at a ramp ending on
                    // the grid). Sub-stepped like the decay after a jump, sized from the probe's
                    // frozen reading of the mode: a = Δ2/Δ1 = 1/(1 + γh/τ), its motion Δ1/(1 − a).
                    for (Size k = 0; k < ne; ++k) {
                        const auto& e = ents[k];
                        if (!is_cap(e) || !diodes_only_at(e.from, e.to)) continue;
                        const Real s1 = state(e, ip_x1);
                        const Real d1 = s1 - e.v_prev, d2 = state(e, ip_x2) - s1;
                        const Real a = d1 != Real{0} ? d2 / d1 : Real{0};
                        if (!(a > Real{0} && a < Real{1})) continue;
                        const Real z = -(Real{1} / a - Real{1}) / kGamma;
                        const Real f = d1 / (Real{1} - a);
                        const Real tol = Real{1e-8} * (Real{1} + std::abs(e.v_prev) + std::abs(s1)) + floor_of(e);
                        if (z < rs_sub.z && std::abs(f) > tol) {
                            rs_sub.want = true;
                            rs_sub.z = z;
                            rs_sub.f = f;
                            rs_sub.tol = tol;
                        }
                    }
                }
                x = ip_x1;
                b_extra = ip_b;
                iters = iters_s;
                flipped = flipped_s;
                mask_cycle = cycle_s;
                stamped_mask = stamped_s;
                return false;
            }
            // An ideal element's jump: the tracker records the constraint's
            // share J_i at the step's commit, in the mode the step ends in; the
            // collapse J − J_i of a fast mode the jump excites is recorded there
            // too (ideal_pending), against that same mode. Moves alone (flag 2)
            // are no jump: nothing to book (review: a spurious record)
            if (structural && ip_jump) {
                IdealJump& ij = ideal_pending.emplace_back();
                ij.t = t_from;
                ij.j.resize(ne);
                ij.move.resize(ne);
                for (Size k = 0; k < ne; ++k) {
                    ij.j[k] = ip_d[2 * k];
                    ij.move[k] = ip_d[2 * k + 1] == Real{2};
                }
            }
            // The record (every non-structural device kind). dW =
            // ½·JᵀM·J > 0 by the test above (M is positive semidefinite).
            // Only a jump (flag 1) is recorded; moves alone record nothing.
            if (jumped && !structural) {   // (structural: the tracker's record)
                const bool sl = dom >= ne + nn;    // the dominant state: a saturable core
                const bool nl = dom >= ne && !sl;  // a nonlinear capacitor
                const Index d_from = sl ? sats[dom - ne - nn].from : nl ? ncs[dom - ne].from : ents[dom].from;
                const Index d_to = sl ? sats[dom - ne - nn].to : nl ? ncs[dom - ne].to : ents[dom].to;
                const bool cut = sl || (!nl && ents[dom].kind != pwl::DevicePool::StoredKind::Capacitor);
                solver::ReinitRecord rec;
                rec.t = t_from;
                rec.kind = cut ? "cut_set" : "capacitor_loop";
                for (Size k = 0; k < ne; ++k) {
                    if (ip_d[2 * k + 1] == Real{1}) {   // the rule
                        rec.states.emplace_back(graph.branch_name(ents[k].branch_id));
                    }
                }
                for (Size k = 0; k < ncs.size(); ++k) {
                    if (ip_nc[3 * k + 2] == Real{1}) {
                        rec.states.emplace_back(graph.branch_name(ncs[k].branch_id));
                    }
                }
                for (Size k = 0; k < nsat; ++k) {
                    if (ip_sl[3 * k + 2] == Real{1}) {
                        rec.states.emplace_back(graph.branch_name(sats[k].branch_id));
                    }
                }
                // the flux (V·s) or charge (C) moved on the dominant state
                rec.lambda = sl ? ip_sl[3 * (dom - ne - nn) + 1] - sats[dom - ne - nn].lambda_old
                             : nl ? ip_nc[3 * (dom - ne) + 1] - ncs[dom - ne].q_prev
                                  : ents[dom].C_or_L * ip_d[2 * dom];
                for (const auto& tc : history.transformer_couplings()) {
                    if (dom >= ne) break;
                    const Real m =
                        models::TwoWindingTransformer::mutual_inductance(tc.params);
                    if (tc.p_entry_idx == dom) {
                        rec.lambda += m * ip_d[2 * tc.s_entry_idx];
                    }
                    if (tc.s_entry_idx == dom) {
                        rec.lambda += m * ip_d[2 * tc.p_entry_idx];
                    }
                }
                rec.dW = e_jump;
                // The devices that opened: the switching / nonlinear
                // elements at the dominant state's terminals.
                Index dev0 = kInvalidIndex;
                std::vector<Index> rec_b;   // their branches
                for (Index b = 0; b < graph.num_branches(); ++b) {
                    const auto& br = graph.branch(b);
                    if (br.kind != topology::BranchKind::Switch &&
                        br.kind != topology::BranchKind::Nonlinear) {
                        continue;
                    }
                    auto touches = [&](Index n) {
                        return stamping::node_is_active(n) &&
                               (br.from == n || br.to == n);
                    };
                    if (!touches(d_from) && !touches(d_to)) continue;
                    if (dev0 == kInvalidIndex) dev0 = b;
                    rec.devices.emplace_back(graph.branch_name(b));
                    rec_b.push_back(b);
                }
                // A capacitor loop's impulse is a charge through the elements that conduct
                // after the event (stage 1's mask: an OFF switch or diode carries none, the
                // gate that opened Q1 before D1's turn-on of a snubbed boost listed Q1 and
                // booked D1's ½·Cs·0.7² to it). Each keeps the charge KCL puts through it
                // (from -> to) by KCL (pwl::loop_charges: alone at a terminal, then peeled
                // along a chain); NaN where undecided (two in parallel, a source).
                if (!cut) {   // (no device at all: a source edge, whose source is listed below)
                    // the charge the capacitors' jumps take out of node n (C·Δv from -> to)
                    auto cap_out = [&](Index n) {
                        Real q = 0;
                        for (Size k = 0; k < ne; ++k) {
                            if (!is_cap(ents[k])) continue;
                            const Real dq = ents[k].C_or_L * ip_d[2 * k];
                            if (ents[k].from == n) q += dq;
                            if (ents[k].to == n) q -= dq;
                        }
                        for (Size k = 0; k < nn; ++k) {
                            if (ip_nc[3 * k + 2] == Real{0}) continue;
                            const Real dq = ip_nc[3 * k + 1] - ncs[k].q_prev;
                            if (ncs[k].from == n) q += dq;
                            if (ncs[k].to == n) q -= dq;
                        }
                        return q;
                    };
                    const auto imp = pwl::loop_impulsive(graph, pool, stamped_s);
                    const auto q_kcl = pwl::loop_charges(graph, pool, stamped_s, cap_out);
                    std::vector<std::string> on_dev;
                    Index on0 = kInvalidIndex;
                    for (Size q = 0; q < rec_b.size(); ++q) {
                        const Index b = rec_b[q];
                        if (!imp[static_cast<Size>(b)]) continue;
                        if (on0 == kInvalidIndex) on0 = b;
                        on_dev.push_back(rec.devices[q]);
                        rec.charges.push_back(q_kcl[static_cast<Size>(b)]);
                    }
                    if (on_dev.empty()) {
                        rec.charges.clear();
                    } else {
                        rec.devices = std::move(on_dev);
                        dev0 = on0;
                    }
                    pwl::list_source_charges(&rec, &rec + 1, graph, pool, q_kcl);
                    pwl::drop_loop_bystanders(rec, graph, pool, cap_out);
                    pwl::list_loop_shares(rec, graph, pool, q_kcl, stamped_s, cap_out);
                }
                rec.cause = rec.devices.empty() ? std::string{} : rec.devices.front();
                if (cut) {   // the jump's volt-seconds at every node (res.avg of v(node) adds them)
                    std::vector<Real> fl(static_cast<Size>(graph.num_branches()),
                                         std::numeric_limits<Real>::quiet_NaN());
                    for (Size k = 0; k < ne; ++k)
                        if (!is_cap(ents[k])) fl[static_cast<Size>(ents[k].branch_id)] = ents[k].C_or_L * ip_d[2 * k];
                    for (const auto& tc : history.transformer_couplings()) {
                        const Real m = models::TwoWindingTransformer::mutual_inductance(tc.params);
                        fl[static_cast<Size>(ents[tc.p_entry_idx].branch_id)] += m * ip_d[2 * tc.s_entry_idx];
                        fl[static_cast<Size>(ents[tc.s_entry_idx].branch_id)] += m * ip_d[2 * tc.p_entry_idx];
                    }
                    for (Size k = 0; k < nsat; ++k)
                        fl[static_cast<Size>(sats[k].branch_id)] =
                            ip_sl[3 * k + 2] == Real{0} ? Real{0} : ip_sl[3 * k + 1] - sats[k].lambda_old;
                    pwl::set_node_areas(rec, graph, pool, stamped_s, [&](Index b) { return fl[static_cast<Size>(b)]; });
                }
                // A capacitor charged through PWL diodes only (no switch, no Newton
                // device at its terminals): the jump is a conduction faster than the
                // probe's window γ²h, not an instant the model owns (a gate closing a
                // switch onto a charged capacitor keeps its impulse). With the split the
                // step is re-taken as sub-steps (restart_lined discards this pass and its
                // record): a piece of h/n reads τ > γ²h/n as no jump, and a turn-off is
                // located in its piece. Sized from the probe's own mode: a = Δ2/Δ1 =
                // 1/(1 + γh/τ) on the dominant capacitor, z = −h/τ, amplitude J, the
                // state's noise band. (A τ below γ²h/n leaves the impulse in the first
                // piece: the τ → 0 limit, its error O(τ·ln τ).)
                // (and not at a time event: a gate edge at the step start or inside it
                // closing anywhere in the loop, C1 -M- D - C2, keeps the impulse whichever
                // side the diode sits, review; nor a located crossing: a turn-on at
                // V_th > V_f shares charge across the law's own step, an instant of the model)
                // (also an inductor cut at a gate ramp's corner of a Newton MOSFET / IGBT: the
                // decay after the ramp's end, carried by its off-state conductances, so the
                // jump is no instant of the model; read on the current, without the current
                // floor tol_i = g_leak·(1 + v_max): it IS the carried current there, 773 A
                // against an 84 A jump in the IGBT cut — DECISIONS, Newton ramp)
                bool sub = false, sub_want = false;
                const bool gate_dec = nl_gate && cut && !nl && dom < ne && !is_cap(ents[dom]) && gate_ramp_at(t_from, snap, true);
                if (rs_sub.arm && (!cut || gate_dec) && !nl && !rec.devices.empty() && !ip_ev && !(t_from == rl_loc.t)) {
                    sub = gate_dec || diodes_only_at(d_from, d_to);
                }
                if (sub) [[unlikely]] {
                    const auto& e = ents[dom];
                    const Real s0 = is_cap(e) ? e.v_prev : e.i_prev;
                    const Real d1 = state(e, ip_x1) - s0, d2 = state(e, ip_x2) - state(e, ip_x1);
                    const Real a = d1 != Real{0} ? d2 / d1 : Real{0};
                    // a ≤ 0: no mode the probe resolves, |z| = ∞ (the piece cap decides)
                    const Real z = a > Real{0} ? -(Real{1} / a - Real{1}) / kGamma : -Real{1e12};
                    const Real tol = Real{1e-8} * (Real{1} + std::abs(s0) + std::abs(state(e, ip_x1))) +
                                     (gate_dec ? Real{0} : floor_of(e));
                    if (z < rs_sub.z && std::abs(ip_d[2 * dom]) > tol) {
                        rs_sub.want = sub_want = true;
                        rs_sub.z = z;
                        rs_sub.f = ip_d[2 * dom];
                        rs_sub.tol = tol;
                    }
                }
                if (opts.on_impulse_error && !sub_want) {
                    std::string sts;
                    for (const auto& s : rec.states) sts += (sts.empty() ? "" : ", ") + s;
                    throw UnsupportedError(
                        "pwl", "impulse", rec.cause,
                        dev0 != kInvalidIndex && pool.is_registered(dev0)
                            ? std::string(pwl::stored_kind_name(pool.kind_of(dev0)))
                            : std::string{},
                        std::format(
                            "on_impulse='error': at t = {} '{}' makes {} "
                            "dependent ({}); re-initialising them moves "
                            "{:.6g} {} and removes {:.6g} J.",
                            t_from, rec.cause, sts,
                            cut ? "an inductor cut-set" : "a capacitor loop",
                            rec.lambda, cut ? "V*s" : "C", rec.dW));
                }
                impulse_pending.push_back(std::move(rec));
                event_rl_t = t_from;
            }
            // The C / L histories at x0+. The stateful device histories
            // (hs: junction / tail charges, flux of a saturable core or a
            // machine) stay at x0, restored above: they are continuous
            // through the event (only the C / L states are probed), and
            // their laws read x0+'s algebraic entries, which carry the
            // extrapolated impulse (F-5-1: -6.8e8 V).
            // (event_rl_x keeps the stages' line 2·x1 − x2; the states take
            // x0 + J from the snapshot at x0)
            // (ip_hist stays at x0: the right limit's states, event_right_limit)
            ip_hist_p = ip_hist;
            for (Size k = 0; k < ne; ++k) ip_hist_p[2 * k + (is_cap(ents[k]) ? 0 : 1)] += ip_d[2 * k];
            history.restore(ip_hist_p);
            // a nonlinear capacitor that jumped starts from its (v0+, q0+)
            auto& ncm = hs.get<pwl::NonlinearCapacitorHistory>().mutable_entries();
            for (Size k = 0; k < ncm.size(); ++k) {
                if (ip_nc[3 * k + 2] != Real{0}) {
                    rl_nc0.emplace_back(k, ncm[k].v_prev, ncm[k].q_prev);   // the row's x0
                    ncm[k].v_prev = ip_nc[3 * k];
                    ncm[k].q_prev = ip_nc[3 * k + 1];
                }
            }
            // a saturable core that jumped starts from its (λ0+, i0+)
            auto& slm = hs.get<pwl::SaturableInductorHistory>().mutable_entries();
            for (Size k = 0; k < slm.size(); ++k) {
                if (ip_sl[3 * k + 2] != Real{0}) {
                    rl_sl0.emplace_back(k, slm[k].lambda_old, slm[k].i_L_old);   // the row's x0
                    slm[k].lambda_old = ip_sl[3 * k + 1];
                    slm[k].i_L_old = ip_sl[3 * k];
                }
            }
            history.compute_b_extra_backward_euler(h_s, ip_h1);
            b_extra = ip_b - ip_h0 + ip_h1;
            x = ip_x1;   // the solve's start (Newton): the relaxed stage
            // rs_bits0 stays the bits at x0: the stage-2 guard's undo of a
            // turn-off of a diode conducting at the interval start (the
            // flyback's secondary) still applies.
            // Stage 1 again, from x0+: its mode decided there. (Here, not in
            // run_restart: one call site fewer in the step body.)
            run_event_iteration(t_from + h_s, dt_eq, true);
            iters_1 += iters - 1;
            if (flipped && has_diodes && !last_solved_bits.empty()) {
                diodes.restore_on_bits(last_solved_bits);
            }
            breach_1 = breach_1 || flipped;
            return true;
        };
        // F-SB-1: an event's RIGHT LIMIT as a state value, x(t_e+), for the
        // result (right_limit_*, inner_events), NOT the lines' quadrature
        // start. The minimal construction:
        //  - STATES (C voltages, L currents): x0, continuous; x0 + J where an
        //    ideal element's constraint moves them (the probe's structural
        //    jump). No solve decides them.
        //  - every other unknown: ONE consistent solve in the mode the step
        //    used (stage 1's: the restart's decision), re-solved in the diode
        //    mode that holds at t_e+ where stage 1's does not (F1; never
        //    settled: no row), with the states pinned to those values. It is
        //    a backward-Euler solve of a fixed ε_run = 1e-3·γ·dt (one factor
        //    per mode, cached: an event in a mode seen before is solves only)
        //    whose histories are corrected until its states land on the
        //    targets (history −= state − target): each pass cuts the states'
        //    motion by ε/τ, so the unknowns are the ε → 0 limit to (ε/τ)^k.
        //    A mode with τ ≲ ε (unresolved), an ideal constraint the targets
        //    meet only to the probe's tolerance, or a mode that is not
        //    consistent at t_e+ (a diode it holds ON carries reverse current,
        //    one it holds OFF is forward-biased) is NOT certified: a pin that
        //    does not converge, a mode that never settles, or a solve that
        //    throws (ll13's ε-mode Newton at S_main's turn-offs) stores no
        //    row and is counted (n_right_limit_fallbacks): a due row is
        //    either stored or counted.
        //  - an ideal element's jump (ip_struct): the constraint current
        //    after the jump is c/ε-polluted by the probe's tolerance; three
        //    solves at ε, 2ε, 4ε (ε = 5e-4·γh) and −2x1 + 5x2 − 2x4 remove
        //    the 1/ε and ε terms (O(ε²) left). Rare: its own factors.
        //  - a conductance-form impulse the record reports (ip_jump, not
        //    structural): ε = 1e-9·γh, below its ps mode: the model's own
        //    right limit (i_L continuous, v = i_L/g_off, F-5-10).
        //  - a LOCATED crossing where only V_f = 0 diodes flip and nothing
        //    else happens: the laws meet there (i = 0, v = 0), nothing jumps:
        //    the right limit is the left (returns 2, no solve). A V_f > 0
        //    crossing (v_D jumps by V_f; the residual current goes through
        //    1/g_off) is solved and counted.
        // Returns 0: no row; 1: `out` holds the row; 2: the row is the left.
        // Called with stage 1 solved (x, its b_extra, its bits); everything
        // it touches is put back. Out of line, once per run.
        auto event_right_limit = [&](auto& rei, Real t_from, Real h_s, Real loc, bool ev,
                                     Vector& out, topology::SwitchStateMask& m_out,
                                     std::vector<Real>& c_out)
                                     PULSIM_STEP_DRIVER -> int {
            const pwl::StepCtx step_ctx_keep = step_ctx;
            struct StepCtxGuard {
                pwl::StepCtx& dst;
                pwl::StepCtx saved;
                ~StepCtxGuard() { dst = saved; }
            } step_ctx_guard{step_ctx, step_ctx_keep};
            const bool at_loc = t_from == rl_loc.t;
            rl_unpub = false;
            rl_rich = false;
            rl_rich_x = false;
            // F-Z-10: the run's start (not a resume seam) is re-initialised:
            // row 0 is the user's state, x(0+) is published only when the
            // re-initialisation moved it beyond the noise band (below)
            const bool at_start = !(ev || ip_jump || at_loc) && t_from == opts.t_start &&
                                  resume_snap == nullptr && !result.states.empty();
            // an inner split that is no event (a source's ramp corner) still gets its
            // right limit: a reported instant with a NaN after-state left the reader
            // nothing (a capacitor's current across the ramped source jumps there). Not with
            // a Newton law: a solve per corner, the mos_l1 chopper's gate ramp 19 003 -> 30 678
            // Newton solves (its ratchet is 4.5x the restart-off count)
            const bool corner = t_from != t_prev_step && !nl_refresh_effective;
            if (!(ev || ip_jump || at_loc || at_start || corner)) return 0;
            // a corner alone: the sources are continuous there, read at t_e itself (the
            // ε solve's t_e + ε put a 1 ns ramp's start 2.9 V up the ramp)
            const bool corner_only = !(ev || ip_jump || at_loc || at_start);
            rl_loc.t = std::numeric_limits<Real>::quiet_NaN();   // consumed (no stale time)
            m_out = stamped_mask;
            bool count = false;
            bool pure_loc = false;   // a continuity point solved (split): its fallback is the left
            bool back_on = false;    // the row's mode turned a located turn-off back ON
            if (at_loc && has_diodes) {
                diodes.snapshot_on_bits_into(rl_bits);
                // pure: V_f = 0 flips only, stage 1 kept exactly the located
                // bits (no other diode moved), no trigger at a crossing on b
                // (at b the next step's trigger must be the flip alone)
                // A continuity point is still solved in the decided mode: the
                // left value read under the new law is off by g_on·v_D(left)
                // (the location's residual: 2.06 mA on the rectifier, KCL
                // broken at the row), the solve reads both laws and KCL
                const bool pure = rl_loc.pure &&
                    !(rl_loc.at_b && rs_trig_t == t_from && !rs_trig_dio) &&
                    rl_bits == rl_loc.bits;
                // shortcut: the rule without the split keeps the left value (its
                // outputs are frozen); it can carry the same g_on·v_D(left) residue
                if (pure && !split) return 2;
                pure_loc = pure;
                // not a continuity point, solved in the decided mode. A
                // turn-off is counted: the locator's residual current goes
                // through 1/g_off (a V_f > 0 turn-off, R2, or one beside a
                // gate edge, R1); a turn-on at V_th > 0 is read as solved
                // A crossing move_to_crossing moved: its diode's own inductor has no
                // leftover for 1/g_off to read, not counted here (an inductor it left
                // in its snap band is counted unmoved instead)
                count = rl_loc.off && !pure && !rl_loc.moved;
            }
            rl_x1 = x;
            rl_b0 = b_extra;
            const Size iters_s = iters;
            const bool flipped_s = flipped;
            const bool cycle_s = mask_cycle;
            const auto stamped_s = stamped_mask;
            // a linear mode: the solves are the cached factor's alone (no
            // event machinery runs, nothing else to put back)
            const bool lin = !nl_refresh_effective;
            // stage 1's bits: the caller's rs_bits (taken just before this call)
            bool bits_moved = !lin;   // a nonlinear mode's solves run the settle
            if (!lin) {
                rl_lsb = last_solved_bits;
                hs.snapshot_into(rl_hs);
                // a nonlinear capacitor the probe carried is continuous at
                // t_from: x0's (v, q), put back with rl_hs below. Not an ideal
                // element's state (the structural path refuses those), so a
                // recorded jump (flag 1) is a fast mode that collapses AFTER
                // t_e+: the record reports it, the regular part starts at
                // x0 + J (_result_views.step_start_states), the row is x0
                auto& ncm = hs.get<pwl::NonlinearCapacitorHistory>().mutable_entries();
                for (const auto& [k, v0, q0] : rl_nc0) {
                    ncm[k].v_prev = v0;
                    ncm[k].q_prev = q0;
                }
                auto& slm = hs.get<pwl::SaturableInductorHistory>().mutable_entries();
                for (const auto& [k, l0, i0] : rl_sl0) {   // a saturable core likewise
                    slm[k].lambda_old = l0;
                    slm[k].i_L_old = i0;
                }
            }
            history.snapshot_into(rl_hcur);
            // the run's Newton round-off budget and its counters are not the
            // right limit's (a tiny-ε Newton solve stagnates at round-off)
            const auto nr_s = newton_roundoff_run;
            // the right limit (opt-in rule, new on this line) judges a fixed
            // point at its own scale, as it did when it came in (ll13: 12
            // fallbacks, 19 without); the run's steps keep 2.1.0's test
            // (nr_s puts the flag back with the budget)
            newton_roundoff_run.judge_own_scale = true;
            const auto nr_n = result.newton_roundoff_accepts;
            const auto nr_w = result.newton_roundoff_omega_max;
            const auto nr_r = result.newton_roundoff_row;
            // stage 1's b_extra less its history and source parts (a
            // b_extra_fn keeps its t1 value, as in consistent_start)
            const Real t1 = t_from + h_s;
            const Real src1 = t1 == src_end_at ? src_end_read : t1;
            // a linear stage-1 b_extra with no b_extra_fn / heat / line part is
            // its history and sources alone: that remainder is zero (cost, item 1)
            if (b_extra_fn || lt || lines || !lin) {
                history.compute_b_extra_backward_euler(h_s, rl_h);
                rl_b = rl_b0 - rl_h;
                rl_h.setZero(rl_b.size());
                add_source_rows(rl_h, src1, t1, left_by);
                rl_b -= rl_h;
                if (has_iwave) {
                    sources::compute_current_waveform_b_extra(pool, graph, src1, be_iwave,
                                                              left_by);
                    rl_b -= be_iwave;
                }
            } else {
                rl_b.setZero(rl_b0.size());
            }
            const auto& ents = history.entries();
            // A node set that only inductors / windings and OFF switches / diodes
            // feed in the row's mode (a PSFB's pri_pos between L_leak and the
            // primary; the secondary in series with L_out through two ON rectifier
            // diodes): pinning every current there fixes its KCL twice and leaves
            // its voltage to the g_off leak (pri_pos read -47 V and -7e4 V for the
            // exact engine's 0 V and 100.2 V). Those inductors are not pinned:
            // their ε step from x0 sets the voltages by the derivative of that KCL
            // (Σ ±di/dt = 0, each di/dt its winding's own law, couplings included),
            // as the exact engine's row; their published currents are x0's
            // (refined), the row's other currents keep their ε step (x0 + ε·di/dt:
            // 4e-4 A in the LLC's source at 1.57 ms; holding them at x0 there
            // hands the voltages back to the leak). The g_off leak's own change (g_off·Δv) is a current step,
            // not a slope: each set's histories are moved until Σ ±(i − u) = 0.
            // Only a set of two or more whose currents already meet its KCL (to
            // 1e-6, a leak): a current forced into g_off keeps its i/g_off.
            rl_mk_ok = false;   // (rl_hist is the event's from here on)
            auto mark_cuts_new = [&]() PULSIM_STEP_DRIVER {   // (out of line: once per event)
                rl_mk = stamped_mask;
                rl_mk_ok = true;
                rl_nokcl = false;
                const Size nb = static_cast<Size>(graph.num_branches());
                const Index gnd = graph.num_nodes();
                auto root = [&](Index a) {
                    a = a < 0 ? gnd : a;
                    while (rl_uf[static_cast<Size>(a)] != a) a = rl_uf[static_cast<Size>(a)];
                    return a;
                };
                // once per run: the joins no mode changes (every branch but the inductors
                // and the switches), as roots, and the Switch branches in bit order (the
                // pool's lookups per branch and event were most of the line's cost)
                if (rl_uf0.empty()) {   // (and branch -> inductor entry)
                    rl_ent.assign(nb, -1);
                    for (Size k = 0; k < ents.size(); ++k) {
                        if (ents[k].kind == pwl::DevicePool::StoredKind::Inductor) {
                            rl_ent[static_cast<Size>(ents[k].branch_id)] = static_cast<Index>(k);
                        }
                    }
                    rl_uf.resize(static_cast<Size>(gnd) + 1);
                    std::iota(rl_uf.begin(), rl_uf.end(), Index{0});
                    rl_sw.clear();
                    rl_swl.clear();
                    rl_swg.clear();
                    rl_opaque = false;   // a device whose node references the graph does not list
                    for (Size b = 0; b < nb; ++b) {
                        const auto& br = graph.branch(static_cast<Index>(b));
                        if (br.kind == topology::BranchKind::Switch) {
                            rl_sw.push_back(static_cast<Index>(b));   // (its bit: assemble's order)
                            // its OFF conductance (a kind not listed: assumed to leak, by an
                            // unknown amount: NaN keeps its sets out of held()'s leak1)
                            Real goff = 1;
                            bool known = false;
                            if (pool.is_registered(static_cast<Index>(b)) &&
                                pool.kind_of(static_cast<Index>(b)) == pwl::DevicePool::StoredKind::Switch) {
                                goff = pool.switch_g_off(static_cast<Index>(b));
                                known = true;
                            }
                            for (const auto& d : diodes.entries()) {
                                if (d.branch_id == static_cast<Index>(b)) { goff = d.g_off; known = true; }
                            }
                            rl_swl.push_back(goff > Real{0} ? 1 : 0);
                            rl_swg.push_back(known ? goff : std::numeric_limits<Real>::quiet_NaN());
                        } else if (rl_ent[b] < 0) {
                            rl_uf[static_cast<Size>(root(br.from))] = root(br.to);
                        }
                        if (!pool.is_registered(static_cast<Index>(b))) continue;
                        // current into nodes without a graph edge (dc_assemble's list): an
                        // ideal transformer's primary, a gyrator's port 1 join their nodes;
                        // a machine's or an external law's references: no set at all
                        using SK = pwl::DevicePool::StoredKind;
                        const SK kb = pool.kind_of(static_cast<Index>(b));
                        if (kb == SK::IdealTransformer || kb == SK::Gyrator) {
                            const auto [p1, q1] = kb == SK::Gyrator
                                ? pool.control_nodes(static_cast<Index>(b))
                                : pool.ideal_transformer_primary_nodes(static_cast<Index>(b));
                            rl_uf[static_cast<Size>(root(p1))] = root(q1);
                        }
                        rl_opaque = rl_opaque || kb == SK::PmsmMna || kb == SK::InductionMachineMna ||
                                    kb == SK::ExternalDevice;
                        const Index bi = static_cast<Index>(b);
                        const Real g = kb == SK::Resistor ? pool.resistor_params(bi).G
                                       : kb == SK::VCCS ? pool.vccs_params(bi).gm
                                       : kb == SK::Gyrator ? pool.gyrator_params(bi).g : Real{0};
                        rl_gmax = std::max(rl_gmax, std::abs(g));
                    }
                    for (Index a = 0; a <= gnd; ++a) rl_uf[static_cast<Size>(a)] = root(a);
                    rl_uf0 = rl_uf;
                }
                if (rl_nset > 0 || rl_cut.size() != ents.size()) {   // (no set: already clear)
                    rl_cut.assign(ents.size(), 0);
                    rl_ka.assign(ents.size(), -1);   // its held set on the from / to side
                    rl_kb.assign(ents.size(), -1);
                    rl_nset = 0;
                }
                if (rl_opaque) return;
                // the mode's candidates, from its sets once per mode (a mode with none
                // has no held set whatever the currents)
                const RlModeSets* ms = nullptr;
                for (const auto& md : rl_modes) {
                    if (md.mask == stamped_mask) { ms = &md; break; }
                }
                if (!ms) {
                    rl_uf = rl_uf0;   // then the mode's ON switches
                    for (Size si = 0; si < rl_sw.size(); ++si) {
                        if (!stamped_mask.get(si)) continue;
                        const auto& br = graph.branch(rl_sw[si]);
                        rl_uf[static_cast<Size>(root(br.from))] = root(br.to);
                    }
                    const Index rg = root(gnd);
                    rl_cn.assign(rl_uf.size(), 0);
                    for (Size k = 0; k < ents.size(); ++k) {
                        if (ents[k].kind != pwl::DevicePool::StoredKind::Inductor) continue;
                        const Index ra = root(ents[k].from), rb = root(ents[k].to);
                        if (ra == rb) continue;
                        ++rl_cn[static_cast<Size>(ra)]; ++rl_cn[static_cast<Size>(rb)];
                    }
                    rl_md.mask = stamped_mask;
                    rl_md.rg = rg;
                    rl_md.mem.clear();
                    rl_md.leak.assign(rl_uf.size(), 0);
                    rl_md.gl.assign(rl_uf.size(), Real{0});
                    for (Size si = 0; si < rl_sw.size(); ++si) {
                        if (stamped_mask.get(si) || !rl_swl[si]) continue;
                        const auto& br = graph.branch(rl_sw[si]);
                        for (const Index nd : {br.from, br.to}) {
                            rl_md.leak[static_cast<Size>(root(nd))] = 1;
                            rl_md.gl[static_cast<Size>(root(nd))] += rl_swg[si];
                        }
                    }
                    // a one-inductor set a leak touches is a candidate too (a DCM diode's
                    // turn-off: L into two OFF leaks); held() takes it only at a leak current
                    // (an uncoupled one: a winding's flux moves its partners, as rl_jump's rule)
                    auto cand = [&](Index r, bool single) {
                        const auto u = static_cast<Size>(r);
                        return r != rg && (rl_cn[u] >= 2 || (single && rl_cn[u] == 1 && rl_md.leak[u]));
                    };
                    for (Size k = 0; k < ents.size(); ++k) {
                        if (ents[k].kind != pwl::DevicePool::StoredKind::Inductor) continue;
                        const Index ra = root(ents[k].from), rb = root(ents[k].to);
                        bool single = true;
                        for (const auto& tc : history.transformer_couplings())
                            single = single && tc.p_entry_idx != k && tc.s_entry_idx != k;
                        if (ra != rb && (cand(ra, single) || cand(rb, single))) {
                            rl_md.mem.push_back({static_cast<Index>(k), ra, rb});
                        }
                    }
                    if (rl_modes.size() < 64) {
                        rl_modes.push_back(rl_md);
                        ms = &rl_modes.back();
                    } else {
                        ms = &rl_md;
                    }
                }
                if (ms->mem.empty()) return;
                // the candidates' sums: every inductor with an end in a candidate set is
                // listed (in entry order), so those sets' sums, maxima and counts are whole
                auto sums = [&]() {
                    rl_cs.assign(rl_uf0.size(), Real{0});   // per set: Σ currents out, largest, count
                    rl_cm.assign(rl_uf0.size(), Real{0});
                    rl_cn.assign(rl_uf0.size(), 0);
                    for (const auto& [k, ra, rb] : ms->mem) {
                        const Real i = rl_hist[2 * static_cast<Size>(k) + 1];   // (slot)
                        const auto a = static_cast<Size>(ra), c = static_cast<Size>(rb);
                        rl_cs[a] += i; rl_cs[c] -= i;
                        // an ideal element's dependent state (rl_dep) jumps: its sets
                        // are not held (NaN fails the test), as before
                        if (std::find(rl_dep.begin(), rl_dep.end(), ents[static_cast<Size>(k)].branch_id) != rl_dep.end()) {
                            rl_cs[a] = rl_cs[c] = std::numeric_limits<Real>::quiet_NaN();
                        }
                        rl_cm[a] = std::max(rl_cm[a], std::abs(i));
                        rl_cm[c] = std::max(rl_cm[c], std::abs(i));
                        ++rl_cn[a]; ++rl_cn[c];
                    }
                };
                sums();
                const Index rg = ms->rg;
                // A set no conductance touches (no OFF switch / diode with g_off > 0)
                // whose currents miss KCL by more than 1e-9 of its OWN largest current
                // (not the circuit's: a 2 kA choke elsewhere let a 1 uA mismatch through
                // and the row read V(n) = 1.7e7 V) has no row at x0's currents: they jump
                // at the instant, flux kept. Each such set takes a flux step Φ (a voltage
                // impulse); a member L from set a to set b moves by (Φa − Φb)/L, and every
                // such set meets KCL after: (A L⁻¹ Aᵀ) Φ = −Σ. The histories (rl_hist,
                // the row's own copy) carry the shared currents, as the branch form's row
                // reads them (L1 = L2: each takes half). A member with a coupled winding,
                // or a system the solve does not meet: no row (rl_nokcl), as for a
                // diverged pin. update-3.0-follow-ups 13.13.
                auto open_set = [&](Size s) {
                    return static_cast<Index>(s) != rg && rl_cn[s] >= 2 && !std::isnan(rl_cs[s]) && !ms->leak[s];
                };
                bool rl_jump = false;
                for (const auto& [k, ra, rb] : ms->mem) {
                    for (const Index r : {ra, rb}) {
                        const auto s = static_cast<Size>(r);
                        rl_jump = rl_jump || (open_set(s) && !(std::abs(rl_cs[s]) <= Real{1e-9} * rl_cm[s]));
                    }
                }
                if (rl_jump) [[unlikely]] {
                    std::vector<Index> sx(rl_uf0.size(), -1);
                    Index ns = 0;
                    for (const auto& [k, ra, rb] : ms->mem) {
                        for (const Index r : {ra, rb}) {
                            const auto s = static_cast<Size>(r);
                            if (open_set(s) && sx[s] < 0) sx[s] = ns++;
                        }
                    }
                    DenseMatrix kk = DenseMatrix::Zero(ns, ns);
                    Vector bv = Vector::Zero(ns);
                    Real cmax = 0;
                    for (Size s = 0; s < sx.size(); ++s) {
                        if (sx[s] < 0) continue;
                        bv[sx[s]] = -rl_cs[s];
                        cmax = std::max(cmax, rl_cm[s]);
                    }
                    bool solvable = true;
                    for (const auto& [k, ra, rb] : ms->mem) {
                        const Index ia = sx[static_cast<Size>(ra)], ib = sx[static_cast<Size>(rb)];
                        if (ia < 0 && ib < 0) continue;
                        for (const auto& tc : history.transformer_couplings()) {
                            solvable = solvable && tc.p_entry_idx != static_cast<Size>(k) &&
                                       tc.s_entry_idx != static_cast<Size>(k);
                        }
                        const Real lk = ents[static_cast<Size>(k)].C_or_L;
                        if (!(lk > Real{0})) { solvable = false; continue; }
                        const Real y = Real{1} / lk;
                        if (ia >= 0) kk(ia, ia) += y;
                        if (ib >= 0) kk(ib, ib) += y;
                        if (ia >= 0 && ib >= 0) { kk(ia, ib) -= y; kk(ib, ia) -= y; }
                    }
                    Vector phi;
                    if (solvable) {
                        phi = kk.colPivHouseholderQr().solve(bv);
                        solvable = phi.allFinite() && (kk * phi - bv).cwiseAbs().maxCoeff() <= Real{1e-12} * cmax;
                    }
                    if (solvable) {
                        for (const auto& [k, ra, rb] : ms->mem) {
                            const Index ia = sx[static_cast<Size>(ra)], ib = sx[static_cast<Size>(rb)];
                            if (ia < 0 && ib < 0) continue;
                            const Real d = (ia >= 0 ? phi[ia] : Real{0}) - (ib >= 0 ? phi[ib] : Real{0});
                            rl_hist[2 * static_cast<Size>(k) + 1] += d / ents[static_cast<Size>(k)].C_or_L;
                        }
                        sums();
                    } else {
                        rl_nokcl = true;
                    }
                }
                Real rl_vmax = 0;   // the node voltages' scale: a leak current is at most Σg_off·that
                for (Index i = 0; i < graph.num_nodes() && i < x.size(); ++i) rl_vmax = std::max(rl_vmax, std::abs(x[i]));
                // the run's resolved time scale at t_from, as the exact engine's (dsed
                // resolved_scale_: the time between the surrounding time events)
                Real rl_tn = next_edge_fn ? next_edge_fn(t_from) : opts.t_end;
                if (!(rl_tn <= opts.t_end)) rl_tn = opts.t_end;
                const Real rl_tres = rl_tn - (last_edge_t <= t_from ? last_edge_t : std::min(prev_edge_t, t_from));
                rl_l1.assign(ents.size(), 0);
                for (const auto& [kk, ra, rb] : ms->mem) {
                    const auto k = static_cast<Size>(kk);
                    const auto a = static_cast<Size>(ra), c = static_cast<Size>(rb);
                    bool l1k = false;
                    auto held = [&](Index r, Size s) -> Index {
                        // held: its currents meet KCL to 1e-6 of its own, or no conductance
                        // touches it at all (no OFF switch / diode with g_off > 0: a pin has
                        // nothing to put a mismatch through, its voltage is only the
                        // derivative's; a PSFB's pri_pos between L_leak and the primary at a
                        // zero-current turn-off, 2e-7 A meeting KCL to 2.2e-8 A, read
                        // 3.1e10 V pinned). A set a g_off touches keeps its mismatch's
                        // i/g_off, whatever flows elsewhere (a 2 kA choke on its own loop
                        // held a 5e-5 A mismatch into g_off = 1e-6: 0.261 V for 50 V).
                        // update-3.0-follow-ups 13.13. (An unleaking set's currents
                        // were shared above to meet its KCL.)
                        // A single inductor into OFF leaks only carries a leak current at the
                        // left limit (|i| <= 2·Σg_off·v_max: the factor 2 covers the leaks'
                        // voltages, each at most v_max, on both sides): its 3e-13 s mode ends at
                        // v = the far end's (Σ di/dt = 0), as the exact engine's row. A real
                        // current forced into g_off (|i| >> that) keeps its i/g_off.
                        // Only a mode that is a jump at the run's resolution, by the exact
                        // engine's rule (dsed exact_settle_length: tau = L·Σg_off below
                        // kParasiticFraction of rl_tres); a slower one (g_off 1e-7 S: 1e-11 s
                        // against 5e-12 s) keeps its held current, as dsed's row and 3.1.0's.
                        const bool leak1 = rl_cn[s] == 1 && ms->leak[s]
                                           && std::abs(rl_cs[s]) <= Real{2} * ms->gl[s] * rl_vmax
                                           && ents[k].C_or_L * ms->gl[s] < dsed::kParasiticFraction * rl_tres;
                        const bool cand = r != rg && (rl_cn[s] >= 2 || leak1) && !std::isnan(rl_cs[s]);
                        const bool kcl = std::abs(rl_cs[s]) <= Real{1e-6} * rl_cm[s];
                        l1k = l1k || (cand && leak1);
                        return cand && (kcl || !ms->leak[s] || leak1) ? r : Index{-1};
                    };
                    rl_ka[k] = held(ra, a);
                    rl_kb[k] = held(rb, c);
                    rl_l1[k] = l1k ? 1 : 0;
                    // the other side neither held nor ground's: a current forced
                    // into g_off there (an LLC's L_leak, the bridge OFF) keeps its
                    // pin (its i/g_off) and its ε slope still counts in the set
                    const bool forced = (ra != rg && rl_ka[k] < 0) || (rb != rg && rl_kb[k] < 0);
                    rl_cut[k] = !forced && (rl_ka[k] >= 0 || rl_kb[k] >= 0);
                }
                // a held set's root -> its index (rl_cm reused), with its unpinned
                // member count (rl_cs); a set of pinned members only is no set
                std::fill(rl_cn.begin(), rl_cn.end(), 0);
                for (Size k = 0; k < ents.size(); ++k) {
                    for (const Index sd : {rl_ka[k], rl_kb[k]}) {
                        if (sd >= 0 && rl_cut[k]) ++rl_cn[static_cast<Size>(sd)];
                    }
                }
                std::fill(rl_cm.begin(), rl_cm.end(), Real{-1});
                rl_nset = 0;
                for (Size k = 0; k < ents.size(); ++k) {
                    for (Index* sd : {&rl_ka[k], &rl_kb[k]}) {
                        if (*sd < 0) continue;
                        const auto r = static_cast<Size>(*sd);
                        if (rl_cn[r] == 0) { *sd = -1; continue; }
                        Real& ix = rl_cm[r];
                        if (ix < 0) {
                            ix = static_cast<Real>(rl_nset);
                            rl_cs[static_cast<Size>(rl_nset++)] = static_cast<Real>(rl_cn[r]);
                        }
                        *sd = static_cast<Index>(ix);
                    }
                }
            };
            auto mark_cuts = [&]() {
                if (!(rl_mk_ok && stamped_mask == rl_mk)) mark_cuts_new();   // (this mode's: kept)
            };
            auto slot0 = [&](Size k) {
                return 2 * k + (history.entries()[k].kind == pwl::DevicePool::StoredKind::Capacitor ? 0 : 1);
            };
            // a conductance-form jump whose mode the row's own ε cannot resolve (the row
            // after a commutation it forces, below)
            bool rl_after = lin && ip_jump && !ip_struct && ip_moved;
            bool rl_any = false;   // (a jump flagged on a linear entry, not a nonlinear one's alone)
            for (Size k = 0; rl_after && k < history.entries().size(); ++k) {
                if (ip_d[2 * k + 1] != Real{1}) continue;
                const auto& en = history.entries()[k];
                // a current cut (a cut_set's inductors) only: a capacitor's conductance-form
                // share keeps the model's own t_e+ (Ca continuous into a 1 mΩ closing)
                if (en.kind != pwl::DevicePool::StoredKind::Inductor) {
                    rl_after = false;
                    break;
                }
                rl_any = true;
                // the probe's backward-Euler stages of γh: a = Δ2/Δ1 = 1/(1 + γh/τ), so
                // τ = γh·a/(1 − a) (a ≤ 0: no mode the probe resolves, τ → 0)
                const auto st = [&](const Vector& v) { return v[en.inductor_branch_var_id]; };
                const Real d1 = st(ip_x1) - ip_hist[slot0(k)], d2 = st(ip_x2) - st(ip_x1);
                const Real a = d1 != Real{0} ? d2 / d1 : Real{0};
                const Real tau = a > Real{0} ? (a < Real{1} ? h_s * a / (Real{1} - a) : std::numeric_limits<Real>::infinity())
                                             : Real{0};
                rl_after = tau < Real{1e-3} * kGamma * opts.dt;
            }
            rl_after = rl_after && rl_any;
            // the probe carried states (x0 + d): the right limit starts from
            // x0 plus an ideal element's recorded jumps (flag 1); a move
            // (flag 2) is continuous at t_from, and a conductance-form jump
            // keeps the model's own right limit (states at x0)
            if (ip_moved) {
                // every state from x0: a fast mode behind a resistor is
                // continuous (H1); an ideal element's dependent states are left
                // to its constraint, whose ε solve carries the jump's charge /
                // flux exactly (from x0 + J of the probe's FLAGGED states only, a
                // dependent state it did not flag — C1 of C1 -S- C2 || R — was
                // shared twice: 9.977 V for 9.524 V)
                rl_hist = ip_hist;
                rl_dep.clear();
                if (ip_jump && ip_struct) {
                    for (const auto& ds : structure.check(stamped_mask, true).dependent) {
                        rl_dep.insert(rl_dep.end(), ds.states.begin(), ds.states.end());
                    }
                }
                history.restore(rl_hist);
            } else {
                rl_hist = rl_hcur;   // the histories are at x0
            }
            const bool elim = ip_jump && ip_struct;
            const Real eps = elim ? Real{5e-4} * h_s
                             : ip_jump ? Real{1e-9} * h_s
                                                    : Real{1e-3} * kGamma * opts.dt;
            // D6: the sources on the post side of the event's last edge,
            // t_from + loc (a split cluster's ev_s); without the split a
            // source edge inside the step is not landed (loc = 0)
            const Real t_src = !std::isnan(rl_src_at) ? rl_src_at
                               : t_from + (ev && split && !at_loc ? loc : Real{0});
            Real e_src = -1;   // the ε rl_bs holds the sources of
            Real e_last = 0;   // the last solve's ε (refined)
            auto solve_eps = [&](Real e, Real es) {   // es: the sources' offset from t_src
                if (es != e_src) {   // the post side of an edge at t_src (lb = 0)
                    rl_bs = rl_b;
                    add_source_rows(rl_bs, t_src + es, t_src + es, Real{0});
                    if (has_iwave) {
                        sources::compute_current_waveform_b_extra(pool, graph, t_src + es,
                                                                  be_iwave, Real{0});
                        rl_bs += be_iwave;
                    }
                    e_src = es;
                }
                history.compute_b_extra_backward_euler(e, rl_h);
                b_extra = rl_bs + rl_h;
                if (lin) {
                    cache.solve_at(stamped_mask, Real{2} * e, b_extra, x);   // solve-exempt: restart-line re-solve (DECISIONS 22)
                } else {
                    x = rl_x1;
                    rei(t_from + e, Real{2} * e, true, true);
                }
                e_last = e;
            };
            // F-Z-4: the published row, one step of iterative refinement on the
            // last ε solve's factor. L/ε (1e7 Ω for 1 mH) beside 1e5 Ω rows: the
            // LU's backward error left 4.6e-11 A in a divider node's KCL; one
            // step makes it componentwise (Skeel). Once per row, linear mode.
            // The correction solve is skipped when r already meets that bound,
            // |r_i| <= n·eps·(|J|·|x|)_i (the KCL tests allow 4x that).
            auto refine = [&]() -> bool {   // true: corrected (rl_dx holds the correction)
                const Vector* bc = nullptr;
                const sparse::DirectSolver* f = nullptr;
                const auto* J = lin ? cache.resident_event_matrix(stamped_mask, Real{2} * e_last,
                                                                  &bc, &f)
                                    : nullptr;
                if (J && f) {
                    rl_rr = -(*bc + b_extra);
                    rl_dx.setZero(x.size());   // (|J|·|x|) until the solve overwrites it
                    for (Eigen::Index c = 0; c < J->outerSize(); ++c) {
                        for (sparse::Matrix::InnerIterator it(*J, c); it; ++it) {
                            const Real a = it.value() * x[it.col()];
                            rl_rr[it.row()] -= a;
                            rl_dx[it.row()] += std::abs(a);
                        }
                    }
                    const Real tol = static_cast<Real>(J->rows())
                                     * std::numeric_limits<Real>::epsilon();
                    if ((rl_rr.array().abs() > tol * rl_dx.array()).any()) {
                        f->solve(rl_rr, rl_dx);   // factor-reuse
                        x += rl_dx;
                        return true;
                    }
                }
                return false;
            };
            auto refined = [&]() -> const Vector& {
                refine();
                rl_rich_x = false;
                if (rl_rich) {   // (pinned_rich) x(h) = x0 + a·h + b·h²: d1 = aε + 3bε², d2 = 2aε +
                    // 12bε², so 2x(ε) − x(2ε) is off by 2bε² = |d2 − 2·d1|/3; taken where
                    // that is under a tenth of d1 (the plain row's own O(ε) error); a mode
                    // near ε breaks the expansion (the LLC's 4.6 us row: 1.3e-3 V away)
                    for (Size k = 0; k < ents.size(); ++k) {   // the cut currents (x0's below): out
                        if (!rl_cut[k]) continue;                // of the test (linear in h, d1 alone)
                        const Index v = ents[k].inductor_branch_var_id;
                        rl_x2[v] = rl_x4[v] = x[v];
                    }
                    const Real e2 = ((rl_x4 - rl_x2) - Real{2} * (rl_x2 - x)).cwiseAbs().maxCoeff();
                    rl_rich_x = e2 <= Real{0.3} * (rl_x2 - x).cwiseAbs().maxCoeff();
                    if (rl_rich_x) {
                        // the capacitors' currents likewise, 2·i(ε) − i(2ε), each solve's
                        // companion on its own histories (c_out)
                        rl_cr.assign(ents.size(), Real{0});
                        for (Size k = 0; k < ents.size() && k < rl_c2.size(); ++k) {
                            const auto& en = ents[k];
                            if (en.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                            rl_cr[k] = Real{2} * models::Capacitor::g_eq(Real{2} * e_last,
                                                                         models::Capacitor::Params{en.C_or_L}) *
                                           (stamping::read_node_voltage(x, en.from) -
                                            stamping::read_node_voltage(x, en.to) - en.v_prev) -
                                       rl_c2[k];
                        }
                        x = Real{2} * x - rl_x2;
                    }
                }
                for (Size k = 0; rl_nset > 0 && k < ents.size(); ++k) {   // the unpinned currents: x0's
                    // a leak1 member keeps the ε solve's own current: the set's shifted
                    // history, the leak at the new voltages (x0's broke the row's KCL by
                    // i_left - i_leak: 3.1e-7 A on the half-wave RL)
                    if (rl_cut[k] && !rl_l1[k]) x[ents[k].inductor_branch_var_id] = rl_hist[2 * k + 1];   // (slot)
                }
                return x;
            };
            // a state's value in x (C: node difference; L: its branch)
            auto state_of = [&](Size k) -> Real {
                const auto& e = ents[k];
                return e.kind == pwl::DevicePool::StoredKind::Capacitor
                           ? stamping::read_node_voltage(x, e.from) -
                                 stamping::read_node_voltage(x, e.to)
                           : x[e.inductor_branch_var_id];
            };
            auto slot = [&](Size k) {
                return 2 * k + (ents[k].kind == pwl::DevicePool::StoredKind::Capacitor ? 0 : 1);
            };
            int ok = 1;
            // no row: no diode mode holds at t_e+ (F1), or the row's solve did
            // not converge (a diverged pin is no state; counted, not published)
            bool unheld = false;
            const Size rf_s = restart_factorizations;
            struct AuxEvents {   // the run's event factors stay put, on any exit
                const decltype(cache)& c;
                explicit AuxEvents(const decltype(cache)& cc) : c(cc) { c.swap_aux_events(); }
                ~AuxEvents() { c.swap_aux_events(); }
            };
            std::optional<AuxEvents> aux_events(std::in_place, cache);
            try {
                // nonlinear capacitors: pinned in charge like the C / L
                // histories (their q_prev is the BE companion's base)
                auto* ncw = lin ? nullptr
                                : &hs.get<pwl::NonlinearCapacitorHistory>().mutable_entries();
                const Size n_nc = ncw ? ncw->size() : 0;
                auto nc_q = [&](Size k) {
                    const auto& e = (*ncw)[k];
                    return models::NonlinearCapacitor::charge(
                        e.params, stamping::read_node_voltage(x, e.from) -
                                      stamping::read_node_voltage(x, e.to));
                };
                rl_ncq.resize(n_nc);
                for (Size k = 0; k < n_nc; ++k) rl_ncq[k] = (*ncw)[k].q_prev;
                // saturable cores: pinned in flux (λ_old is the BE row's base)
                auto* slw = lin ? nullptr
                                : &hs.get<pwl::SaturableInductorHistory>().mutable_entries();
                const Size n_sl = slw ? slw->size() : 0;
                auto sl_lam = [&](Size k) {
                    const auto& e = (*slw)[k];
                    return pwl::SaturableInductorHistory::flux_and_inductance(e, x[e.branch_var_id]).first;
                };
                rl_slq.resize(n_sl);
                for (Size k = 0; k < n_sl; ++k) rl_slq[k] = (*slw)[k].lambda_old;
                auto is_dep = [&](Size k) {
                    return std::find(rl_dep.begin(), rl_dep.end(), ents[k].branch_id) != rl_dep.end();
                };
                // One ε solve with every state pinned to its target (an ideal
                // element's dependent states excepted while rl_dep names them:
                // the constraint sets them). The pin is the history that makes
                // the backward-Euler state land on the target — the states act
                // as sources, the other unknowns are the consistent-
                // initialisation solve. The history correction u ← u − r(u)
                // (r = state − target) contracts by (ε/τ)/(1 + ε/τ) per mode:
                // slow for a mode faster than ε (a cut into g_off = 1e-12:
                // τ = 1e-18 s; a 1 mΩ RC), so it is Anderson-accelerated (the
                // map is affine in a linear mode: exact after one difference
                // per fast mode). Returns whether every pinned state met its
                // target.
                auto pinned = [&](Real e, bool predict = false, Real es = Real{-1}) -> bool {
                    rl_hw = rl_hist;
                    if (!predict) history.restore(rl_hw);   // (predict restores its own)
                    for (Size k = 0; k < n_nc; ++k) (*ncw)[k].q_prev = rl_ncq[k];
                    for (Size k = 0; k < n_sl; ++k) (*slw)[k].lambda_old = rl_slq[k];
                    mark_cuts();   // the mode stamped now (hold_mode may have re-decided it)
                    if (rl_nokcl) return false;
                    rl_pin.clear();
                    for (Size k = 0; k < ents.size(); ++k) {
                        if (!is_dep(k) && !rl_cut[k]) rl_pin.push_back(k);
                    }
                    const Size n_pin = rl_pin.size();
                    const Size n_ps = n_pin + n_nc + n_sl;   // then one shift per held set (mark_cuts)
                    const auto m = static_cast<Index>(n_ps) + rl_nset;
                    Real s_c = 0, s_l = 0, s_q = 0, s_f = 0;   // the states' scale, per kind
                    for (Size k = 0; k < ents.size(); ++k) {
                        Real& sk = ents[k].kind == pwl::DevicePool::StoredKind::Capacitor ? s_c : s_l;
                        sk = std::max(sk, std::abs(rl_hist[slot(k)]));
                    }
                    for (Size k = 0; k < n_nc; ++k) s_q = std::max(s_q, std::abs(rl_ncq[k]));
                    for (Size k = 0; k < n_sl; ++k) s_f = std::max(s_f, std::abs(rl_slq[k]));
                    constexpr Index kDepth = 6;
                    constexpr Size kPasses = 24;
                    static_assert(kPasses <= std::tuple_size_v<decltype(rl_rn)>);
                    // run-scope buffers: no allocation per event once sized
                    Vector& u = rlp_u; Vector& r = rlp_r; Vector& g = rlp_g;
                    Vector& r0 = rlp_r0; Vector& g0 = rlp_g0; Vector& sc = rlp_sc;
                    DenseMatrix& dr = rlp_dr; DenseMatrix& dg = rlp_dg;
                    u.resize(m); r.resize(m); g.resize(m); r0.resize(m); g0.resize(m); sc.resize(m);
                    dr.resize(m, kDepth); dg.resize(m, kDepth);
                    Index nh = 0;
                    auto target = [&](Index i) -> Real {
                        const auto q = static_cast<Size>(i);
                        return q < n_pin ? rl_hist[slot(rl_pin[q])]
                               : q < n_pin + n_nc ? rl_ncq[q - n_pin]
                               : q < n_ps ? rl_slq[q - n_pin - n_nc] : Real{0};
                    };
                    for (Index i = 0; i < m; ++i) u[i] = target(i);
                    // the first pin predicted from stage 1's slope (states continuous
                    // at t_from): u = target − ε·(x1 − x0)/γh; a slow state then lands
                    // within the tolerance in the first solve (one solve per
                    // event, not two — the restart line's cost, item 1)
                    if (predict) {   // (an unpinned rl_cut current too: its drift only)
                        for (Size k = 0; k < ents.size(); ++k) {
                            if (is_dep(k)) continue;
                            const auto& en = ents[k];
                            const Real s1 = en.kind == pwl::DevicePool::StoredKind::Capacitor
                                ? stamping::read_node_voltage(rl_x1, en.from) - stamping::read_node_voltage(rl_x1, en.to)
                                : rl_x1[en.inductor_branch_var_id];
                            rl_hw[slot(k)] -= e * (s1 - rl_hist[slot(k)]) / h_s;
                        }
                        for (Size q = 0; q < n_pin; ++q) u[static_cast<Index>(q)] = rl_hw[slot(rl_pin[q])];
                        history.restore(rl_hw);
                    }
                    rl_cb.resize(ents.size());   // a cut current's history before its set's shifts
                    for (Size k = 0; rl_nset > 0 && k < ents.size(); ++k) rl_cb[k] = rl_hw[2 * k + 1];
                    bool conv = m == 0;
                    for (Size pass = 0; pass < kPasses; ++pass) {
                        solve_eps(e, es < Real{0} ? (corner_only ? Real{0} : e) : es);
                        if (m == 0) break;
                        // a set's Σ ±(i − u) is ε/L·v beside L/ε rows: the LU's backward
                        // error (≈1e-8 A on the PSFB's k = 0.99 windings) is its floor
                        const bool fe = rl_nset > 0 && refine();
                        if (pass == 0) {
                            for (Size k = 0; k < ents.size(); ++k) {
                                Real& sk = ents[k].kind == pwl::DevicePool::StoredKind::Capacitor ? s_c : s_l;
                                sk = std::max(sk, std::abs(state_of(k)));
                            }
                            for (Size k = 0; k < n_nc; ++k) s_q = std::max(s_q, std::abs(nc_q(k)));
                            for (Size k = 0; k < n_sl; ++k) s_f = std::max(s_f, std::abs(sl_lam(k)));
                            for (Size q = 0; q < n_pin; ++q) {
                                sc[static_cast<Index>(q)] =
                                    ents[rl_pin[q]].kind == pwl::DevicePool::StoredKind::Capacitor ? s_c : s_l;
                            }
                            for (Size k = 0; k < n_nc; ++k) sc[static_cast<Index>(n_pin + k)] = s_q;
                            for (Size k = 0; k < n_sl; ++k) sc[static_cast<Index>(n_pin + n_nc + k)] = s_f;
                            // a set's row is in amps: ∂r/∂v ≥ ε/L_max over its members (L⁻¹'s
                            // quadratic form on ±1, |M| ≤ L_max), so its voltage is within
                            // 1e-9·s_l·L_max/ε, not 1e-9 of the row's voltages; that bound
                            // sits at a few ulps of the currents (PSFB, 10 ns: 16 ulps let 112
                            // of 339 set solves converge, 10 rows published instead of 78)
                            for (Index c = 0; c < rl_nset; ++c) sc[static_cast<Index>(n_ps) + c] = s_l;
                        }
                        for (Size q = 0; q < n_pin; ++q) {
                            r[static_cast<Index>(q)] = state_of(rl_pin[q]) - rl_hist[slot(rl_pin[q])];
                        }
                        for (Size k = 0; k < n_nc; ++k) r[static_cast<Index>(n_pin + k)] = nc_q(k) - rl_ncq[k];
                        for (Size k = 0; k < n_sl; ++k) {
                            r[static_cast<Index>(n_pin + n_nc + k)] = sl_lam(k) - rl_slq[k];
                        }
                        // a held set: −Σ ±(i − u) over its members, the ε step's g_off·Δv
                        // (its shift raises Σ ±u: the plain correction u − r adds it)
                        for (Index c = 0; c < rl_nset; ++c) r[static_cast<Index>(n_ps) + c] = Real{0};
                        for (Size k = 0; rl_nset > 0 && k < ents.size(); ++k) {   // (a pinned member: its slope)
                            if (rl_ka[k] < 0 && rl_kb[k] < 0) continue;
                            const Real d = x[ents[k].inductor_branch_var_id] - rl_hw[2 * k + 1];
                            if (rl_ka[k] >= 0) r[static_cast<Index>(n_ps) + rl_ka[k]] -= d;
                            if (rl_kb[k] >= 0) r[static_cast<Index>(n_ps) + rl_kb[k]] += d;
                        }
                        // A residual inside the solve's own error in that state is converged: the
                        // refinement's correction δ (one step on the same factor) measures the
                        // forward error of the solve it corrects, and no pass can resolve a state
                        // below it. A floating island held by 1 MOhm ties beside C/ε = 7e7 S rows
                        // has a condition ~1e13: δ = 0.1-0.6 V on its nodes, 3e-12..1.7e-11 A on a
                        // 3.2e-5 A winding through ε/L, so its pin (1e-9 of 1e-4 A) never passed
                        // and the edge row was dropped on 11 of 40 value draws. Sets: Σ|δ| over
                        // their members. Only where the set path refines (rl_nset > 0), and once
                        // the passes have stalled (above): before, δ can be the iteration's own
                        // error. Not the pins-only path: a chain of 1 GOhm-tied windings whose
                        // pins sat within such a δ was 2 V off on 19 of 61 value draws.
                        auto fwd_err = [&](Index i) -> Real {
                            if (!fe) return Real{0};
                            const auto q = static_cast<Size>(i);
                            if (q < n_pin) {
                                const auto& en = ents[rl_pin[q]];
                                return std::abs(en.kind == pwl::DevicePool::StoredKind::Capacitor
                                    ? stamping::read_node_voltage(rl_dx, en.from) - stamping::read_node_voltage(rl_dx, en.to)
                                    : rl_dx[en.inductor_branch_var_id]);
                            }
                            if (q < n_ps) return Real{0};
                            const Index c = i - static_cast<Index>(n_ps);
                            Real d = 0;
                            for (Size k = 0; k < ents.size(); ++k) {
                                if (rl_ka[k] == c || rl_kb[k] == c) d += std::abs(rl_dx[ents[k].inductor_branch_var_id]);
                            }
                            return d;
                        };
                        // the passes have stalled: the scaled residual gained less than 2x over
                        // the last kDepth passes (an iteration still converging is not at its floor)
                        Real rn = 0;
                        for (Index i = 0; i < m; ++i) rn = std::max(rn, std::abs(r[i]) / (sc[i] > Real{0} ? sc[i] : Real{1}));
                        rl_rn[pass] = rn;
                        bool stalled = false;
                        if (pass >= static_cast<Size>(kDepth)) {
                            Real old = std::numeric_limits<Real>::infinity(), now = rn;
                            for (Size q = 0; q + static_cast<Size>(kDepth) <= pass; ++q) old = std::min(old, rl_rn[q]);
                            for (Size q = pass + 1 - static_cast<Size>(kDepth); q < pass; ++q) now = std::min(now, rl_rn[q]);
                            stalled = std::isfinite(now) && !(now < Real{0.5} * old);
                        }
                        // a capacitor pin's scale is the capacitors' largest state, which a
                        // start from rest leaves at round-off (Cout at -1.9e-9 V on a flyback's
                        // first turn-off, the row stalled at 7e-11 V on the post-collapse solve):
                        // once stalled, 1e-9 of the row's largest node voltage, the precision
                        // the solve holds any voltage to
                        Real v_sc = 0;
                        if (stalled) {
                            for (Index nd = 0; nd < graph.num_nodes(); ++nd) {
                                v_sc = std::max(v_sc, std::abs(stamping::read_node_voltage(x, nd)));
                            }
                        }
                        auto cap_pin = [&](Index i) {
                            const auto q = static_cast<Size>(i);
                            return q < n_pin && ents[rl_pin[q]].kind == pwl::DevicePool::StoredKind::Capacitor;
                        };
                        conv = true;
                        for (Index i = 0; i < m; ++i) {
                            conv = conv && (std::abs(r[i]) <= Real{1e-9} * sc[i] ||
                                            (stalled && std::abs(r[i]) <= fwd_err(i)) ||
                                            (stalled && cap_pin(i) && std::abs(r[i]) <= Real{1e-9} * v_sc));   // NaN fails
                        }
                        if (conv) break;
                        g = u - r;   // the plain correction
                        if (pass > 0) {
                            const Index c = nh < kDepth ? nh : static_cast<Index>((pass - 1) % static_cast<Size>(kDepth));   // ring
                            for (Index i = 0; i < m; ++i) {
                                dr(i, c) = (r[i] - r0[i]) / (sc[i] > Real{0} ? sc[i] : Real{1});
                            }
                            dg.col(c) = g - g0;
                            if (nh < kDepth) ++nh;
                        }
                        r0 = r;
                        g0 = g;
                        u = g;
                        if (nh > 0) {
                            Vector& rs = rlp_rs;
                            rs.resize(m);
                            for (Index i = 0; i < m; ++i) rs[i] = r[i] / (sc[i] > Real{0} ? sc[i] : Real{1});
                            if (nh == 1) {   // one difference: the least-squares scalar, no QR
                                const Real dd = dr.col(0).squaredNorm();
                                const Real gm = dd > Real{0} ? dr.col(0).dot(rs) / dd : Real{0};
                                rlp_ua = g - gm * dg.col(0);
                            } else {
                                rlp_gam = dr.leftCols(nh).colPivHouseholderQr().solve(rs);
                                rlp_rs.noalias() = dg.leftCols(nh) * rlp_gam;   // (rs is spent)
                                rlp_ua = g - rlp_rs;
                            }
                            if (rlp_ua.allFinite()) u = rlp_ua;
                        }
                        for (Size k = 0; rl_nset > 0 && k < ents.size(); ++k) {   // a set's shift, shared by its members
                            if (!rl_cut[k]) continue;
                            Real hk = rl_cb[k];   // (rl_cs: a set's member count)
                            if (rl_ka[k] >= 0) hk += u[static_cast<Index>(n_ps) + rl_ka[k]] / rl_cs[static_cast<Size>(rl_ka[k])];
                            if (rl_kb[k] >= 0) hk -= u[static_cast<Index>(n_ps) + rl_kb[k]] / rl_cs[static_cast<Size>(rl_kb[k])];
                            rl_hw[2 * k + 1] = hk;
                        }
                        for (Size q = 0; q < n_pin; ++q) rl_hw[slot(rl_pin[q])] = u[static_cast<Index>(q)];
                        for (Size k = 0; k < n_nc; ++k) (*ncw)[k].q_prev = u[static_cast<Index>(n_pin + k)];
                        for (Size k = 0; k < n_sl; ++k) {
                            (*slw)[k].lambda_old = u[static_cast<Index>(n_pin + n_nc + k)];
                        }
                        history.restore(rl_hw);
                    }
                    return conv;
                };
                // Richardson over ε when a held set is cut (mark_cuts): its members' published
                // currents are x0's while the row's other unknowns read them at ε (x0 + ε·di/dt,
                // the drop across a series resistor: inductor_chain_step's n1 1.7e-5 V off of 5 V);
                // 2·x(ε) − x(2ε) at the same source instant cancels that O(ε) term (refined
                // takes it only where x(4ε) shows the expansion holds)
                auto pinned_rich_sets = [&](Real e, bool predict) PULSIM_STEP_DRIVER -> bool {
                    // the ε row's Newton round-off budget is the one it had without the
                    // extra solves (a Newton device: their accepts would count against its run)
                    const auto nr_e = newton_roundoff_run;
                    // The plain ε row first; the extrapolation only where its O(ε) error can
                    // matter. That error is the cut members' ε increment δ = |i(ε) − i_left|
                    // read by the other unknowns: through a conductance G it moves a node by
                    // δ/G, i.e. δ/(G·vscale) of the row's voltages. With
                    // iscale = max(largest branch current, vscale·G_max) (the mode
                    // selection's current scale, but from the row's own voltages, no 1 V
                    // floor: a locked rotor's 2.65e-4 V row read 1.5e-3 of itself off with
                    // it), δ/iscale is that error through the strongest conductance; below
                    // 1e-6 (the band a pinned reading is held to) the ε row stands. The inductor chain: δ 1.7e-7 A against
                    // 5 V·0.01 S, 3.4e-6 (its measured error), extrapolated; the VSI's
                    // star: δ about 2e-6 A against 60 A, skipped. A conductance weaker than
                    // G_max in series with a member reads G_max/G more than the estimate.
                    bool c = pinned(e, predict);
                    if (!c) return c;
                    Real dl = 0, vs = 0, is = Real{1e-300};
                    for (Size k = 0; k < ents.size(); ++k) {
                        if (rl_cut[k]) {
                            dl = std::max(dl, std::abs(x[ents[k].inductor_branch_var_id] - rl_hist[2 * k + 1]));
                        }
                    }
                    const Index nn = graph.num_nodes();
                    for (Index i = 0; i < x.size(); ++i) {
                        Real& sk = i < nn ? vs : is;
                        sk = std::max(sk, std::abs(x[i]));
                    }
                    if (!(dl > Real{1e-6} * std::max(is, vs * rl_gmax))) return c;
                    bool c2 = false;
                    struct RichTable {   // the 4ε / 2ε factors' own table, on any exit
                        const decltype(cache)& c;
                        int k;
                        RichTable(const decltype(cache)& cc, int kk) : c(cc), k(kk) { c.swap_aux_rich(k); }
                        ~RichTable() { c.swap_aux_rich(k); }
                    };
                    try {   // 4ε, then 2ε (a factor singular there, or a refused mode: the ε row alone)
                        {
                            const RichTable t4(cache, 0);
                            c2 = pinned(Real{4} * e, predict, e);
                            if (c2) {
                                refine();
                                rl_x4 = x;
                            }
                        }
                        if (c2) {
                            const RichTable t2(cache, 1);
                            c2 = pinned(Real{2} * e, predict, e);
                            if (c2) {
                                refine();
                                rl_x2 = x;
                                // its capacitor currents (its own histories in place), for c_out
                                rl_c2.assign(ents.size(), Real{0});
                                for (Size k = 0; k < ents.size(); ++k) {
                                    if (ents[k].kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                                    rl_c2[k] = models::Capacitor::g_eq(Real{2} * e_last,
                                                                       models::Capacitor::Params{ents[k].C_or_L}) *
                                               (stamping::read_node_voltage(x, ents[k].from) -
                                                stamping::read_node_voltage(x, ents[k].to) - ents[k].v_prev);
                                }
                            }
                        }
                    } catch (const std::runtime_error&) {
                        c2 = false;
                    } catch (const std::invalid_argument&) {
                        c2 = false;
                    }
                    newton_roundoff_run = nr_e;
                    c = pinned(e, predict);   // the row's state is the ε solve's again
                    rl_rich = c && c2 && rl_nset > 0;
                    return c;
                };
                auto pinned_rich = [&](Real e, bool predict) -> bool {
                    rl_rich = false;
                    mark_cuts();
                    return rl_nset == 0 ? pinned(e, predict) : pinned_rich_sets(e, predict);
                };
                // F1: the row's mode must hold at t_e+. Stage 1's decision is
                // the step's, not the instant's (a freewheel diode stage 1
                // holds ON is reverse-biased at t_e+ while a node capacitor
                // still holds the voltage, or after an ideal element's jump
                // lifts its node): while a diode sits on the side its rule
                // leaves, beyond the noise band (a V_th = 0 diode riding its
                // boundary at round-off is held), re-decide on the row and
                // re-solve at ε in that mode. A mode that never settles is not
                // published (the ledger would book from it). `again` re-solves
                // the row in the current mode and returns its convergence.
                // `imp` (an ideal jump): the jump's own solve, whose 1/ε currents
                // show the impulse's direction through each diode — an ideal
                // freewheel diode ON at t_e− that the jump drives backwards
                // reads its regular forward current after the jump (review:
                // row 0 V with D ON for the 9.52 V share).
                auto hold_mode = [&](auto&& again, bool& conv, const Vector* imp) {
                    if (!has_diodes) return;   // (the bits go back to rs_bits on exit)
                    for (int round = 0;; ++round) {
                        // an unconverged pin is no state to re-decide from (it is
                        // counted already; review: a diverged Anderson row beside
                        // a current source flipped D on garbage)
                        if (!conv) return;
                        const Size nd = diodes.entries().size();
                        // A diode a pure located crossing turned off and moved (split)
                        // stays OFF while its OFF current g_off·v_D is within 1e-8 of the
                        // leftover the move took off it: the move's last bits through
                        // 1/g_off (buck_dcm at split_snap 0.01: 1.75e-12 A of 7e-4 A, the
                        // leakage path's own g_off·i/g_on, 1.75 uV against a 1e-8 V band)
                        // put the row back ON, a turn-off whose row read the ON law
                        auto held_off = [&](Size j, Real sg) {
                            const auto& dj = diodes.entries()[j];
                            return pure_loc && rl_loc.off && rl_loc.moved && !dj.is_on &&
                                   j < rl_loc.pre.size() && rl_loc.pre[j] && !rl_loc.bits[j] &&
                                   std::abs(dj.params().g_off * sg) <= Real{1e-8} * rl_loc.lo;
                        };
                        auto flips = [&](const Vector& y) {
                            for (Size j = 0; j < nd; ++j) {
                                const Real sg = events::crossing_signal(diodes, j, y);
                                if (events::forbidden(diodes, j, sg) && !held_off(j, sg) &&
                                    std::abs(sg) > events::held_tolerance(diodes, j, y)) {
                                    return true;
                                }
                            }
                            return false;
                        };
                        const Vector* at = imp && flips(*imp) ? imp : flips(x) ? &x : nullptr;
                        if (!at) return;
                        if (round == 4) break;
                        (void)events::redecide(diodes, *at);
                        bits_moved = true;
                        // a located turn-off the re-decision put back ON is a crossing
                        // the row did not take: counted below (restart_crossings_unmoved)
                        for (Size j = 0; pure_loc && rl_loc.off && j < nd && j < rl_loc.pre.size(); ++j) {
                            back_on = back_on || (rl_loc.pre[j] && !rl_loc.bits[j] &&
                                                  diodes.entries()[j].is_on);
                        }
                        // the stamped mask's diode bits only: combine() would
                        // re-read a gated device's gate from a stamped bit
                        if (lin) {
                            stamped_mask = stamped_s.overlay(diodes.current_diode_mask(),
                                                             diode_owned);
                            // the structural pass the settle runs on a new mode
                            // (rei's own path runs it): an ideal diode the
                            // re-decision closed into a loop has no row
                            if (structure.active() &&
                                !structure.check(stamped_mask, true).loop_diodes.empty()) {
                                break;
                            }
                        }
                        conv = again();
                        m_out = stamped_mask;
                    }
                    unheld = true;
                };
                if (elim) {
                    // An ideal element's jump, in two consistent solves (the
                    // three-ε extrapolation left O((ε/τ)²): 4.5 % of the charge
                    // beside a 1 mΩ RC): (1) the dependent states after the
                    // jump, from a solve at an ε below every leak (the
                    // constraint shares the charge / flux of x0 exactly; the
                    // other states pinned); (2) every state pinned, the
                    // dependent ones at those values, at the regular ε: the
                    // algebraic unknowns of t_e+ without the jump's 1/ε
                    // current (equal corrections keep the loop's rates equal).
                    // Both solves are the mode's (a diode ON at 1 mΩ beside the
                    // loop drains it during (1)): a re-decided mode redoes both
                    // from x0 (rare: an ideal jump; the copies are its own).
                    const auto dep0 = rl_dep;
                    const auto hist0 = rl_hist;
                    const Size dx0 = rl_dep_x.size();
                    auto elim_solve = [&]() -> bool {
                        rl_dep = dep0;
                        rl_hist = hist0;
                        rl_dep_x.resize(dx0);
                        rl_mk_ok = false;   // (mark_cuts reads rl_hist and rl_dep)
                        bool c = pinned(Real{1e-9} * h_s);
                        rl_xa = x;   // the jump's solve (hold_mode reads its impulse)
                        for (Size k = 0; k < ents.size(); ++k) {
                            if (!is_dep(k)) continue;
                            rl_hist[slot(k)] = state_of(k);
                            if (c) rl_dep_x.emplace_back(slot(k), rl_hist[slot(k)]);   // for stage 2
                        }
                        // a winding coupled to a dependent state keeps its flux, not its current
                        // (13.32: L3 of L2-L3, k = 0.5, read 0 A for flux continuity's -0.5·Δi2)
                        for (const auto& tc : history.transformer_couplings()) {
                            const Real mm = models::TwoWindingTransformer::mutual_inductance(tc.params);
                            for (const auto& [k, q] : {std::pair{tc.p_entry_idx, tc.s_entry_idx},
                                                       std::pair{tc.s_entry_idx, tc.p_entry_idx}})
                                if (!is_dep(k) && is_dep(q))
                                    rl_hist[slot(k)] -= mm / ents[k].C_or_L * (rl_hist[slot(q)] - hist0[slot(q)]);
                        }
                        rl_dep.clear();
                        rl_mk_ok = false;
                        c = pinned(Real{1e-3} * kGamma * opts.dt) && c;
                        out = refined();
                        return c;
                    };
                    bool conv = elim_solve();
                    hold_mode(elim_solve, conv, &rl_xa);
                    unheld = unheld || !conv;
                } else {
                    auto row_at = [&](Real e, bool predict) {
                        bool conv = pinned_rich(e, predict);
                        out = refined();
                        // stage 1's slope is the old mode's: no prediction
                        hold_mode([&] { const bool c = pinned_rich(e, false); out = refined(); return c; }, conv, nullptr);
                        return conv;
                    };
                    bool conv = row_at(eps, !ip_jump && !ip_moved);
                    unheld = unheld || !conv;
                    // A conductance-form cut the record books on a mode faster than the
                    // row's own regular ε (rl_after) whose collapse forces a commutation (a
                    // turn-off that cuts a leakage inductance: the leakage current the
                    // collapse moves to the secondary turns its diode on): the row is the
                    // state after that commutation, as dsed's, which locates the diode's
                    // turn-on 1e-14 s after the edge and publishes the row after it. It
                    // starts from x0 + J (the regular part's start) with the jumped states
                    // unpinned, at the regular ε: J carries the collapse, the ε damps what J
                    // misses of the mode (τ = L·g_off, 1e-14 s on the flyback, against ε =
                    // 5.9e-11 s) instead of a pin putting it through 1/g_off. The model's
                    // own t_e+ was the flyback's v(sw_pri) = i·R_off (2.4e8..1.7e9 V) with
                    // the output diode still OFF (−22.8 V), dsed 33.85 V with it ON. The
                    // commutation is a plain diode OFF at t_e− (the step's start bits) that
                    // the row after the collapse has ON; not read against t_e+'s mode: the
                    // held secondary current leaves that diode on its boundary at t_e+, ON
                    // or OFF by round-off (and the row unconverged on 176 of 200 edges with
                    // two ties). A diode the edge turns off (a located turn-off) is not one. A collapse that
                    // commutes nothing but books an inductor cut publishes the row after it too (the
                    // record and the row then describe one instant, as dsed's do; its t_e+ read
                    // v_sw = i_L/g_off). Linear modes.
                    if (rl_after && has_diodes && rs_bits0.size() == diodes.entries().size()) [[unlikely]] {
                        bits_moved = true;
                        diodes.snapshot_on_bits_into(rl_ebits);
                        const Vector out_t = out;   // (copies: a rare edge)
                        const auto m_t = m_out, s_t = stamped_mask;
                        const auto hist_t = rl_hist;
                        const auto dep_t = rl_dep;
                        const Real e_t = e_last;
                        const bool unheld_t = unheld, back_t = back_on, rich_t = rl_rich_x;
                        const auto cr_t = rl_cr;
                        const auto cut_t = rl_cut;
                        const auto ka_t = rl_ka, kb_t = rl_kb;
                        const Index nset_t = rl_nset;
                        std::vector<Real> live_t;   // the history t_e+'s last solve read (c_out reads it)
                        history.snapshot_into(live_t);
                        for (Size k = 0; k < ents.size(); ++k) {
                            if (ip_d[2 * k + 1] != Real{1}) continue;
                            rl_hist[slot0(k)] += ip_d[2 * k];
                            rl_dep.push_back(ents[k].branch_id);
                        }
                        history.restore(rl_hist);
                        rl_mk_ok = false;
                        unheld = false;
                        bool c2 = false;
                        try {   // a failed attempt leaves t_e+ standing, not the row lost
                            c2 = row_at(Real{1e-3} * kGamma * opts.dt, false);
                        } catch (const std::runtime_error&) {
                        } catch (const std::invalid_argument&) {
                        }
                        diodes.snapshot_on_bits_into(rl_abits);
                        bool turned_on = false;   // a plain diode OFF at t_e− the collapse turns ON
                        for (Size j = 0; j < rl_abits.size(); ++j) {
                            turned_on = turned_on || (rl_abits[j] && !rs_bits0[j] &&
                                                      diodes.entries()[j].gate == models::SwitchedDiode::Gate::None);
                        }
                        // the row must be the state stage 1 (backward Euler of γh = 0.29 dt from
                        // the collapse) moved away from only by the slow dynamics: on 13 flyback,
                        // buck and tied-secondary variants the largest node deviates by
                        // 8e-6..4.6e-3 of the row's largest node voltage; a push-pull whose four
                        // windings' collapse J does not resolve read 20.08 / 35.88 V for 24 / 24
                        // (dsed and stage 1), 0.34 of it. A step that resolves the slow dynamics
                        // moves no node by a few % of the scale over 0.29 dt: bound 3e-2
                        // (or no commutation but a booked cut: the row after the collapse is the
                        // record's instant, v(n) = 12 V where t_e+ read i_L/g_off = 2.36e8 V on an
                        // RL into a MOSFET without body diode, dsed 12 V)
                        bool cut_booked = false;
                        for (Size k = 0; k < ents.size(); ++k)
                            cut_booked = cut_booked || (ip_d[2 * k + 1] == Real{1} && ents[k].kind != pwl::DevicePool::StoredKind::Capacitor);
                        bool settled = c2 && !unheld && (turned_on || cut_booked);
                        if (settled) {
                            Real dev = 0, sc = 0;
                            for (Index nd = 0; nd < graph.num_nodes(); ++nd) {
                                const Real v = stamping::read_node_voltage(out, nd);
                                dev = std::max(dev, std::abs(stamping::read_node_voltage(rl_x1, nd) - v));
                                sc = std::max(sc, std::abs(v));
                            }
                            settled = dev <= Real{3e-2} * sc;   // NaN fails
                        }
                        if (!settled) {   // no commutation (or not resolved): t_e+ stands
                            diodes.restore_on_bits(rl_ebits);
                            out = out_t;
                            m_out = m_t;
                            stamped_mask = s_t;
                            rl_hist = hist_t;
                            history.restore(live_t);
                            e_last = e_t;
                            rl_rich_x = rich_t;
                            rl_cr = cr_t;
                            unheld = unheld_t;
                            back_on = back_t;
                            rl_cut = cut_t;
                            rl_ka = ka_t;
                            rl_kb = kb_t;
                            rl_nset = nset_t;
                        }
                        rl_dep = dep_t;   // (read by the next row's pins: the jumped states were this row's)
                        rl_mk_ok = false;
                    }
                }
            } catch (const std::runtime_error&) {
                ok = 0;   // no right limit recorded; the run goes on
                unheld = true;   // counted: a due row that is not stored is a fallback
            } catch (const std::invalid_argument&) {
                ok = 0;   // a refusal (UnsupportedError) of the ε mode
                unheld = true;
            }
            aux_events.reset();
            restart_factorizations = rf_s;
            if (ok && !out.allFinite()) unheld = true;   // no state: counted
            if (back_on && !unheld &&
                result.restart_crossings_unmoved++ == 0) result.restart_crossing_unmoved_t = t_from;
            // review: a continuity point whose solve fails keeps the left value
            // (the shortcut's row), neither dropped nor counted; with the shortcut's
            // mask (stamped before the solves): hold_mode may have re-decided m_out
            if (pure_loc && unheld) {
                unheld = false;
                ok = 2;
                m_out = stamped_s;
            }
            // a start row is due only when it differs from the start the
            // integration took (the stored row 0 is solved from it), unknown
            // when its solve failed: not counted as a fallback
            if (((ok && count) || unheld) && !at_start) {
                ++result.n_right_limit_fallbacks;
                // ... of which need no word on a decimated run: the row is stored, or the
                // instant is a re-initialisation with no switch change (a source closing
                // onto a capacitor: the jump is in its ReinitRecord, as at store_every 1)
                if (!unheld || (ip_jump && !ev && !at_loc)) ++result.n_right_limit_solved;
            }
            if (unheld) ok = 0;
            if (ok == 1 && cm_rl_on != 0) rl_island_cm(out, rl_b, m_out);   // (above: an island's common mode)
            // a turn-off taken late with its leftover kept: the solved row reads that current
            // through 1/g_off (a PSFB's -1.7e7 V), the next step starts from the states, not
            // from it; not published (the lines' copy only, L->rl_x still serves the step;
            // back_on: the row's mode turned it ON again, nothing reads through g_off;
            // ok == 2, its solve failed and the left value stands in: not that row either,
            // and counted as the failed solve it is, a due row not stored)
            rl_unpub = ok != 0 && at_loc && rl_loc.off && rl_loc.late && !rl_loc.moved && !back_on;
            if (rl_unpub) {
                ++result.n_right_limit_late;
                if (ok == 2) {
                    ++result.n_right_limit_fallbacks;
                    ++result.n_right_limit_late_failed;
                }
            }
            if (ok && at_start) {
                // the noise band of the jump test (consistent_start's
                // 1e-8·(1 + |a0| + |a1|)): above the pin's 1e-9 of scale
                Vector given;   // once, at the start
                if (start_x.size() == 0) given = result.states.front();
                const Vector& x0 = start_x.size() > 0 ? start_x : given;
                bool moved = false;
                for (Index i = 0; i < out.size() && !moved; ++i) {
                    moved = std::abs(out[i] - x0[i]) >
                            Real{1e-8} * (Real{1} + std::abs(out[i]) + std::abs(x0[i]));
                }
                if (!moved) ok = 0;
            }
            if (ok == 1) {
                // F-Z-13: the capacitors' currents at the row, the last ε
                // solve's backward-Euler companion (its histories still in
                // place): the post-jump network's KCL at t_e+
                c_out.assign(ents.size(), Real{0});
                for (Size k = 0; k < ents.size(); ++k) {
                    const auto& e = ents[k];
                    if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                    c_out[k] = models::Capacitor::g_eq(Real{2} * e_last,
                                                       models::Capacitor::Params{e.C_or_L}) *
                               (stamping::read_node_voltage(out, e.from) -
                                stamping::read_node_voltage(out, e.to) - e.v_prev);
                    // an extrapolated row's: 2·i(ε) − i(2ε), as its voltages (ε's companion
                    // alone read the row's 2.3e-13 V move through C/ε: KCL at the 10 ns
                    // DCM buck's `out` off by 3.8e-6 A)
                    if (rl_rich_x && k < rl_cr.size()) c_out[k] = rl_cr[k];
                }
                // the stateful devices' likewise (the restart lines' rows only)
                if (L && hook_step && hooks->wants_stateful_lines()) [[unlikely]] {
                    pwl::stateful_line_currents(hs, L->st_scratch, out, e_last, false, L->rl_s);
                }
            }
            history.restore(rl_hcur);
            if (!lin) {
                hs.restore(rl_hs);
                last_solved_bits = rl_lsb;
            }
            x = rl_x1;
            b_extra = rl_b0;
            iters = iters_s;
            flipped = flipped_s;
            mask_cycle = cycle_s;
            stamped_mask = stamped_s;
            if (has_diodes && bits_moved) diodes.restore_on_bits(rs_bits);
            newton_roundoff_run = nr_s;
            result.newton_roundoff_accepts = nr_n;
            result.newton_roundoff_omega_max = nr_w;
            result.newton_roundoff_row = nr_r;
            return ok;
        };
        // The cut's pre-event solve on a lone turn-on's island (locate_islands): the
        // island is bounded by OFF diodes alone, so its common mode is set by their
        // leakage KCL, which the solve leaves at round-off (the bridge's D1 read +1.68 mV,
        // D3 −1.68 mV, at a cut where their sum is 0: a stored OFF row past the 1 mV
        // post-run check). One exact step of that KCL (the OFF laws are linear) shifts
        // the island's nodes uniformly: no branch inside it sees the shift.
        // `on`: the bits the island was built from (split_step: the step start's; a restart
        // cut: its pre-side bits)
        auto lone_island_kcl = [&](const std::vector<bool>& on) PULSIM_STEP_DRIVER {
            const auto ents = diodes.entries();
            const Index nn = graph.num_nodes();
            auto root = [&](Index n) {
                n = n < 0 ? nn : n;
                while (island[n] != n) n = island[n];
                return n;
            };
            // every floating island (the lone diode's, and one another bridge left OFF:
            // its D1 read +9.9 mV at the first bridge's cut, a stored OFF row past the check)
            const Index g0 = root(nn);
            kcl_i.assign(static_cast<Size>(nn) + 1, Real{0});
            kcl_g.assign(static_cast<Size>(nn) + 1, Real{0});
            for (Size k = 0; k < ents.size(); ++k) {
                const Index f = root(ents[k].from), t = root(ents[k].to);
                if (on[k] || f == t) continue;
                const Real i = ents[k].g_off * ents[k].law_voltage(x, false);
                if (f != g0) {
                    kcl_i[static_cast<Size>(f)] += i;
                    kcl_g[static_cast<Size>(f)] += ents[k].g_off;
                }
                if (t != g0) {
                    kcl_i[static_cast<Size>(t)] -= i;
                    kcl_g[static_cast<Size>(t)] += ents[k].g_off;
                }
            }
            // a current injected into an island's node rows (b_extra_fn; a loss port's heat)
            // leaves it through its OFF diodes: their KCL's right-hand side (a node row's
            // +b draws its current out of the node: b_extra_fn's 10 mA at p reads as a
            // 10 mA current source from p to ground)
            if (b_extra_fn || lt) [[unlikely]] {
                kcl_b.setZero(static_cast<Index>(state_size));
                // shortcut: be_user is the LAST b_extra_fn call's value; at the split's kept
                // pre-event row (x = x_first, solved at the step end) a locator trial may have
                // read it up to a snap-piece earlier, so a time-varying current into the island
                // shifts that row by its change over the gap / Σ g_off (≈ 1 mV for 0.1 µA at
                // 50 Hz over a whole step). Upgrade: keep the value with x_first if it matters.
                if (be_user.size() == kcl_b.size()) kcl_b = be_user;   // (none before the first call)
                if (lt) lt->inject(kcl_b);
                for (Index n = 0; n < nn; ++n) {
                    const Index r = root(n);
                    if (r != g0) kcl_i[static_cast<Size>(r)] += kcl_b[n];
                }
            }
            for (Index n = 0; n < nn; ++n) {
                const Size r = static_cast<Size>(root(n));
                if (kcl_g[r] > Real{0} && static_cast<Index>(r) != g0) x[n] -= kcl_i[r] / kcl_g[r];
            }
        };
        // The floating islands (`island`, union-find; ground: slot nn) of the bits `on`:
        // the node sets joined by every branch but the OFF diodes.
        auto isl_find = [&](Index n) {
            n = n < 0 ? graph.num_nodes() : n;
            while (island[n] != n) n = island[n] = island[island[n]];
            return n;
        };
        auto island_of = [&](Size j) {
            const auto ents = diodes.entries();
            const Index g = isl_find(-1);
            const Index rf = isl_find(ents[j].from);
            const Index rt = isl_find(ents[j].to);
            return rf != g ? rf : (rt != g ? rt : kInvalidIndex);
        };
        auto build_islands = [&](const std::vector<bool>& on) PULSIM_STEP_DRIVER {
            const auto ents = diodes.entries();
            {
                const Index nn = graph.num_nodes();
                island.resize(static_cast<Size>(nn) + 1);
                for (Index n = 0; n <= nn; ++n) island[n] = n;
                if (float_islands < 0) {
                    // once per run: the floating islands with every diode OFF (a current
                    // injected into a node row, b_extra_fn or a loss port, is in their KCL
                    // step's sum: lone_island_kcl)
                    float_islands = 0;
                    {
                        off_branch.assign(static_cast<Size>(graph.num_branches()), 0);
                        for (const auto& e : ents) off_branch[e.branch_id] = 1;
                        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
                            if (!off_branch[bi]) island[isl_find(graph.branch(bi).from)] = isl_find(graph.branch(bi).to);
                        }
                        std::vector<Index> roots;   // once per run
                        for (const auto& e : ents) {
                            for (const Index r : {isl_find(e.from), isl_find(e.to)}) {
                                if (r != isl_find(-1) && std::find(roots.begin(), roots.end(), r) == roots.end()) roots.push_back(r);
                            }
                        }
                        float_islands = static_cast<int>(roots.size());
                        for (Index n = 0; n <= nn; ++n) island[n] = n;
                    }
                }
                off_branch.assign(static_cast<Size>(graph.num_branches()), 0);
                for (Size j = 0; j < ents.size(); ++j) {
                    if (!on[j]) off_branch[ents[j].branch_id] = 1;
                }
                for (Index bi = 0; bi < graph.num_branches(); ++bi) {
                    if (off_branch[bi]) continue;
                    const auto& br = graph.branch(bi);
                    island[isl_find(br.from)] = isl_find(br.to);
                }
            }
        };
        // Every solve of the split on a floating island: the island's common mode is set by
        // its OFF diodes' leakage alone, so the solve leaves it at round-off (C/h against
        // g_off: about 10 mV at dt = 1 us, 0.1 V at 0.1 us), and each diode's own voltage
        // with it. The settle decided a bridge pair's turn-on on one diode's voltage while
        // their sum was 1.120 V, not 2 V_th (a 0.28 V early cut). One step of that KCL
        // (lone_island_kcl; exact when the island's OFF diodes end on grounded nodes, each
        // island on its own sum otherwise) puts the common mode where the circuit sets it
        // before any diode reads it. Its own islands: `island` holds the locator's between calls.
        auto solve_island_kcl = [&]() PULSIM_STEP_DRIVER {
            std::swap(island, island_kcl);
            diodes.snapshot_on_bits_into(kcl_bits);
            build_islands(kcl_bits);
            if (float_islands > 0) lone_island_kcl(kcl_bits);
            std::swap(island, island_kcl);
        };
        // A lone decided turn-on on a floating island (an isolated bridge's D1 or D3,
        // whichever the round-off of the island's common mode picks): its own voltage, and
        // its partner's, carry that round-off (±1.7 mV at 325 V through Rs = 1 mΩ against
        // g_off) and its own chord collapsed onto the step start (the pair turned on a step
        // late). Its current comes back into the island through an OFF diode the decided
        // mode leaves OFF: the pair's sum (D1 + D3: v_ab − v_p) is the circuit's and crosses
        // cleanly, so the diode is located on the sum with the partner whose sum crosses
        // earliest (its chord from x0 at a to x1 at b). The partner keeps its decided bit
        // (the next piece decides it). `on`: the bits `island` was built from; `dec` (and
        // `also`): the decided mode(s). Sets partner, lone_j, cross_scratch[lone_j].
        auto lone_pair = [&](const std::vector<bool>& on, const std::vector<bool>& dec,
                             const std::vector<bool>* also, const Vector& x0, const Vector& x1,
                             Real a, Real b) PULSIM_STEP_DRIVER -> bool {
            const auto ents = diodes.entries();
            auto moved = [&](Size k) { return dec[k] != on[k] || (also && (*also)[k] != on[k]); };
            partner.assign(ents.size(), -1);
            lone_j = -1;
            bool found = false;
            using G = models::SwitchedDiode::Gate;
            for (Size j = 0; float_islands > 0 && j < ents.size(); ++j) {
                if (on[j] || !moved(j) || ents[j].gate != G::None) continue;
                const Index r = island_of(j);
                if (r == kInvalidIndex) continue;
                // one end on the island: a diode inside it (a clamp across a series
                // element) has its own voltage, the pair sum is not its crossing
                if ((isl_find(ents[j].from) == r) == (isl_find(ents[j].to) == r)) continue;
                bool lone = true;
                for (Size k = 0; k < ents.size(); ++k) {
                    lone = lone && (k == j || !moved(k) || island_of(k) != r);
                }
                if (!lone) continue;
                const auto& ej = ents[j];
                const bool out = isl_find(ej.from) == r;   // j's forward current leaves the island
                const Real sj0 = models::SwitchedDiode::crossing_signal(false, ej.law_voltage(x0, false), ej.params());
                const Real sj1 = models::SwitchedDiode::crossing_signal(false, ej.law_voltage(x1, false), ej.params());
                Size best = ents.size();
                Real t_best = b;
                for (Size k = 0; k < ents.size(); ++k) {
                    const auto& ek = ents[k];
                    // an OFF partner with exactly one end on the island, its forward
                    // current entering it where j's leaves (and the reverse); a gated
                    // device's signal is a sentinel while its gate is off, not a voltage
                    if (k == j || on[k] || moved(k) || ek.gate != G::None ||
                        isl_find(out ? ek.to : ek.from) != r || isl_find(out ? ek.from : ek.to) == r) continue;
                    const Real q0 = sj0 + models::SwitchedDiode::crossing_signal(false, ek.law_voltage(x0, false), ek.params());
                    const Real q1 = sj1 + models::SwitchedDiode::crossing_signal(false, ek.law_voltage(x1, false), ek.params());
                    if (!(q0 < Real{0} && q1 > Real{0})) continue;
                    const Real tk = interp_commutation_time(a, b, q0, q1);
                    if (best == ents.size() || tk < t_best) {
                        best = k;
                        t_best = tk;
                    }
                }
                if (best == ents.size()) continue;
                partner[best] = static_cast<Index>(j);
                cross_scratch[j] = t_best;
                lone_j = static_cast<Index>(j);
                found = true;
            }
            return found;
        };
        // a located lone (or grouped) turn-on flips from `from` to `to` (at a cut)
        auto lone_cut = [&](const std::vector<bool>& from, const std::vector<bool>& to) {
            for (Size k = 0; k < partner.size(); ++k) {
                const Index j = partner[k];
                if (j >= 0 && !from[static_cast<Size>(j)] && to[static_cast<Size>(j)]) return true;
            }
            return false;
        };
        // F-3-1's location of the decided mode's commutation (split_step);
        // built once per run, out of line (see consistent_start).
        auto locate_islands = [&](auto& run_event_iteration, Real a, Real b,
                                  Real h, Real& t_d) PULSIM_STEP_DRIVER {
            const auto ents = diodes.entries();
            diodes.snapshot_on_bits_into(decided_bits);
            build_islands(diodes_snap);
            {
                auto flips = [&](Size j) {
                    return cross_scratch[j] <= b &&
                           decided_bits[j] != diodes_snap[j];
                };
                // A flipped diode between two floating islands joins them
                // (an isolated bridge: D1 on the transformer side, D4 on the
                // output side conduct together).
                for (Size j = 0; j < ents.size(); ++j) {
                    if (!flips(j)) continue;
                    const Index g = isl_find(-1);
                    const Index rf = isl_find(ents[j].from);
                    const Index rt = isl_find(ents[j].to);
                    if (rf != g && rt != g) island[rf] = rt;
                }
                bool grouped = false;
                for (Size j = 0; j < ents.size(); ++j) {
                    const Index r = flips(j) ? island_of(j) : kInvalidIndex;
                    if (r == kInvalidIndex) continue;
                    Real s0 = 0, s1 = 0;
                    Size n_mode = 0;
                    int dir = 0;
                    bool mixed = false, first = true;
                    for (Size k = 0; k < ents.size(); ++k) {
                        if (!flips(k) || island_of(k) != r) continue;
                        first = first && k >= j;
                        const int d = decided_bits[k] ? 1 : -1;
                        mixed = mixed || (dir != 0 && d != dir);
                        dir = d;
                        const auto& e = ents[k];
                        const bool on = diodes_snap[k];
                        s0 += models::SwitchedDiode::crossing_signal(
                            on, e.law_voltage(x_prev, on), e.params());
                        s1 += models::SwitchedDiode::crossing_signal(
                            on, e.law_voltage(x_first, on), e.params());
                        ++n_mode;
                    }
                    if (!first || n_mode < 2 || mixed) continue;
                    // OFF -> ON stays off while s < 0; ON -> OFF
                    // stays on while s > 0.
                    // (`far` and `near` are macros in the Windows headers)
                    const bool no_cross = dir > 0 ? s0 >= Real{0} : s0 <= Real{0};
                    const Real t_g = no_cross ? a : interp_commutation_time(a, b, s0, s1);
                    for (Size k = 0; k < ents.size(); ++k) {
                        if (flips(k) && island_of(k) == r) cross_scratch[k] = t_g;
                    }
                    grouped = true;
                }
                // a lone turn-on on a floating island: located on its pair's sum (lone_pair)
                if (lone_pair(diodes_snap, decided_bits, nullptr, x_prev, x_first, a, b)) grouped = true;
                if (grouped) {
                    // the crossers the decided mode does not flip
                    // are not events of this step
                    t_d = b;
                    for (Size j = 0; j < ents.size(); ++j) {
                        if (cross_scratch[j] <= b && !flips(j)) {
                            cross_scratch[j] = b + h;
                        }
                        t_d = std::min(t_d, cross_scratch[j]);
                    }
                }
            }
            // F-SB-4: the estimate above is one chord of the crossing signal
            // between x_prev and the first solve. A signal curved over the
            // step (a sine source near its peak) puts that chord's root a
            // fraction of h off (diode_rectifier: +0.227 h). Refine the
            // earliest crossing with the one locator (events::illinois, as
            // TR-BDF2) on trapezoidal trial solves from the step start under
            // the start bits, to snap. The crossers that share the estimate
            // (one diode, or a floating island's group) share the signal.
            // Then every OTHER crosser is checked on a trial solve at the
            // refined instant: one whose signal changed sign there crossed
            // earlier (two independent diodes, one signal convex and one
            // concave: the chords order them wrongly) and is refined on [a,
            // t_new] in turn (at most once per diode). A give-up keeps the
            // chord and is counted (split_locator_giveups).
            Real hi = b;
            const Vector* x_hi = &x_first;
            for (Size round = 0; round <= ents.size(); ++round) {
                const Real t_g = t_d;
                if (!(t_g > a && t_g < hi)) return;
                int dir = 0;
                for (Size j = 0; j < ents.size(); ++j) {
                    if (cross_scratch[j] != t_g) continue;
                    const int d = diodes_snap[j] ? -1 : 1;
                    if (dir != 0 && d != dir) {   // mixed directions: keep the chord
                        ++result.split_locator_giveups;
                        return;
                    }
                    dir = d;
                }
                auto signal = [&](const Vector& xv) {
                    Real s = 0;
                    for (Size j = 0; j < ents.size(); ++j) {
                        if (cross_scratch[j] != t_g &&
                            !(partner[j] >= 0 && cross_scratch[static_cast<Size>(partner[j])] == t_g)) continue;
                        const bool on = diodes_snap[j];
                        s += models::SwitchedDiode::crossing_signal(
                            on, ents[j].law_voltage(xv, on), ents[j].params());
                    }
                    return s;
                };
                const Real s_a = signal(x_prev), s_b = signal(*x_hi);
                if (!(dir > 0 ? (s_a < Real{0} && s_b > Real{0})
                              : (s_a > Real{0} && s_b < Real{0}))) {
                    ++result.split_locator_giveups;
                    return;
                }
                events::Bracket br{a, s_a, hi, s_b, s_a, s_b, 0};
                // converged: the bracket, or two successive trial instants,
                // within snap
                auto narrow = [&](const events::Bracket& q) { return q.tb - q.ta <= snap; };
                // F-Z-2: stop on the signal. t_cur is taken when the root of
                // the bracket's raw chord is within snap of it (|s(t_cur)| <=
                // snap * the chord's slope: the time tolerance through the
                // signal), and the bracket's far end the same way before any
                // trial (a crossing on the grid point). Not its start: a piece
                // after a cut starts at s ~ 0 by design, and a signal that dips
                // and comes back crosses inside. A cut at the last trial's
                // instant solves at its dt: the factor the trial left is the
                // piece's.
                auto chord = [](const events::Bracket& q) {
                    return q.ta - q.sa_raw * (q.tb - q.ta) / (q.sb_raw - q.sa_raw);
                };
                // one trapezoidal trial from the step start under the start bits
                auto trial = [&](Real t_loc) {
                    x = x_prev;
                    step::restore(history, hs, history_snap, hs_snap);
                    diodes.restore_on_bits(diodes_snap);
                    try {
                        accumulate_b_extra(t_loc, t_loc - a);
                        run_event_iteration(t_loc, t_loc - a, false, true);
                    } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                        throw;
                    } catch (const std::runtime_error&) {
                        return false;
                    }
                    return x.allFinite();
                };
                Real t_cur = a, t_was = hi;
                bool failed = false;
                const Real c0 = chord(br);
                const bool at_end = hi - c0 <= snap;
                if (at_end) t_cur = hi;
                const int n_trials = at_end ? 0 : events::illinois(br, 40,
                    [&](Real, const events::Bracket& q) { return narrow(q); },
                    [&](Real t_loc, Real& sm) {
                        t_was = t_cur;
                        t_cur = t_loc;
                        if (!trial(t_loc)) {
                            failed = true;
                            return false;   // a failed trial ends the search: the bracket's chord
                        }
                        sm = signal(x);
                        return true;
                    },
                    [](events::BracketEnd) {},
                    [&](const events::Bracket& q) {
                        return narrow(q) || std::abs(t_cur - t_was) <= snap ||
                               q.sa_raw == Real{0} || q.sb_raw == Real{0} ||
                               std::abs(chord(q) - t_cur) <= snap;
                    });
                result.split_locator_trials += static_cast<Size>(n_trials);
                if (failed || (n_trials >= 40 && !narrow(br))) ++result.split_locator_giveups;
                // the root of the final bracket's unweighted chord, or the
                // last trial (or bracket end) within snap of it
                const Real t_new = at_end || (!failed && n_trials > 0 &&
                                              std::abs(chord(br) - t_cur) <= snap) ? t_cur
                    : br.sa_raw == Real{0} ? br.ta
                    : br.sb_raw == Real{0} ? br.tb
                    : std::clamp(br.ta - br.sa_raw * (br.tb - br.ta) / (br.sb_raw - br.sa_raw),
                                 br.ta, br.tb);
                t_d = b;
                bool others = false;
                for (Size j = 0; j < ents.size(); ++j) {
                    if (cross_scratch[j] == t_g) cross_scratch[j] = t_new;
                    others = others || (cross_scratch[j] > t_new && cross_scratch[j] <= b);
                    t_d = std::min(t_d, cross_scratch[j]);
                }
                if (!others || failed || !(t_new > a)) return;
                if (!trial(t_new)) {
                    ++result.split_locator_giveups;
                    return;
                }
                loc_xt = x;
                bool earlier = false;
                for (Size j = 0; j < ents.size(); ++j) {
                    if (!(cross_scratch[j] > t_new && cross_scratch[j] <= b)) continue;
                    const bool on = diodes_snap[j];
                    Real s0 = models::SwitchedDiode::crossing_signal(
                        on, ents[j].law_voltage(x_prev, on), ents[j].params());
                    Real s1 = models::SwitchedDiode::crossing_signal(
                        on, ents[j].law_voltage(loc_xt, on), ents[j].params());
                    for (Size k = 0; lone_j >= 0 && k < ents.size(); ++k) {   // a lone turn-on: its pair's sum
                        if (partner[k] != static_cast<Index>(j)) continue;
                        s0 += models::SwitchedDiode::crossing_signal(false, ents[k].law_voltage(x_prev, false), ents[k].params());
                        s1 += models::SwitchedDiode::crossing_signal(false, ents[k].law_voltage(loc_xt, false), ents[k].params());
                    }
                    if (on ? s1 <= Real{0} && s0 > Real{0} : s1 >= Real{0} && s0 < Real{0}) {
                        cross_scratch[j] = interp_commutation_time(a, t_new, s0, s1);
                        earlier = true;
                    }
                }
                if (!earlier) return;
                hi = t_new;
                x_hi = &loc_xt;
                t_d = b;
                for (Size j = 0; j < ents.size(); ++j) t_d = std::min(t_d, cross_scratch[j]);
            }
        };

        // User-cancellation check (Phase: live scope). Lets a
        // GUI / external watchdog stop the simulation early
        // while preserving the partial trace.
        auto step_cancelled = [&]() PULSIM_STEP_PHASE {
            return should_continue && !should_continue();
        };

        // The split with pulse ramps (has_ramps): the step's events with the ramps' corners
        // (a rate jump: a fast mode tracking the ramp ends with it; inside a piece SDIRK
        // integrated across it, defect C). A time is a jump when one lies within snap of it
        // (review: a jump 1 ulp after a corner is skipped by the corners' own sequence); the
        // hard ones go to ev_h. Out of line, reading plain values only (inline, its branches
        // cost +0.13 % per step on split runs without ramps).
        auto ramp_events = [&](Real ta, Real tb) PULSIM_STEP_DRIVER {
            n_ev_h = 0;
            for (Size q = 0; q < n_ev; ++q) ev_h[n_ev_h++] = ev_t[q];   // gate edges
            Real e = jump_after(corner_src, ta);
            for (Size q = 0; q < 4 * kMaxStepEvents && e < tb; ++q) {
                const bool hard = sources::source_jump_near(pool, graph, e, snap_piece);
                if (e >= tb - snap_piece) {
                    if (hard) {
                        src_end_at = tb;
                        src_end_read = e;
                    }
                } else if (e >= ta + snap_piece) {
                    if (n_ev < kMaxStepEvents) {
                        ev_t[n_ev++] = e;
                        if (hard) ev_h[n_ev_h++] = e;
                    } else if (hard) {
                        ev_overflow = true;
                    }   // shortcut: a corner past the slots is not landed (as before corners), rare
                }
                e = jump_after(corner_src, e);
            }
            ev_overflow = ev_overflow || (e < tb - snap_piece && sources::source_jump_in(pool, graph, e, tb - snap_piece));
        };
        // merged cluster q holds ramp corners only (no hard event of the step)
        auto ramp_corners_only = [&](Size q) PULSIM_STEP_DRIVER -> bool {
            for (Size j = 0; j < n_ev_h; ++j) {
                if (ev_h[j] >= ev_t[q] && ev_h[j] <= ev_s[q]) return false;
            }
            return true;
        };

        // The restart rule's noise-band hold, called by the settle after a redecide
        // that flipped; out of line and built once per run (as a closure inside the
        // settle it cost 0.4-0.7 % instructions per step with the rule off). The bits
        // before redecide are last_solved_bits (snapshotted after the solve); only an
        // ON diode that redecide turned OFF can be held, judged in that state.
        auto band_hold = [&]() PULSIM_STEP_DRIVER -> bool {
            diodes.snapshot_on_bits_into(rs_bits_band);
            diodes.restore_on_bits(last_solved_bits);
            const bool on_cut = rs_cut.piece1 || rs_cut.rest;
            // the solved interval's start: this step's restart piece's cut, else the step
            // start (x_prev, constant through the step; one step_begin per k)
            const Vector& ref = band_k == k_reached ? band_x0 : x_prev;
            const auto ents = diodes.entries();
            for (Size q = 0; q < ents.size(); ++q) {
                const auto& e = ents[q];
                if (e.is_on && !rs_bits_band[q] && e.var >= 0 &&
                    std::abs(events::crossing_signal(diodes, q, x)) <=
                        events::held_tolerance(diodes, q, x) &&
                    (on_cut || (static_cast<Size>(e.var) < ref.size() &&
                                std::abs(ref[e.var]) <= events::held_tolerance(diodes, q, ref))))
                    rs_bits_band[q] = true;
            }
            diodes.restore_on_bits(rs_bits_band);
            return !(rs_bits_band == last_solved_bits);
        };
        // The restart rule's settle hit a mask cycle: false when every diode that flipped
        // after the last solve did so on EXACTLY zero (OFF at v = V_on, ON at i = 0), a tie
        // the solved mode satisfies: an idle bridge rectifier at 0 V cycled ON/OFF on 200 of
        // 200 steps and warned, its waveforms the rule-off run's to 2.4e-20 V. A step whose
        // only breach is such ties is handled as before (the last solve's bits) but not
        // reported; cycle_real_t is the step time of the last real cycle, stored by the
        // helper itself: the rule test and the store at the call site cost ~0.1 % per step.
        Real cycle_real_t = std::numeric_limits<Real>::quiet_NaN();
        auto note_real_cycle = [&]() PULSIM_STEP_DRIVER {
            if (!restart_rule) return;
            const auto ents = diodes.entries();
            for (Size q = 0; q < ents.size() && q < last_solved_bits.size(); ++q) {
                const auto& e = ents[q];
                const bool on = last_solved_bits[q];
                if (e.is_on != on &&
                    models::SwitchedDiode::crossing_signal(on, e.law_voltage(x, on), e.params()) !=
                        Real{0}) {
                    cycle_real_t = t_step;
                    return;
                }
            }
        };
        auto step_begin = [&](Size k) PULSIM_STEP_PHASE {
            const Real t = t_step = fixed_grid.at(k_off + k);
            t_reached = t;
            k_reached = k;
            const Real t_prev = t_prev_step = fixed_grid.at(k_off + k - 1);
            if (opts.b_extra_linear) [[unlikely]] {   // the last step's end read starts this one
                if (lin_r1 == t_prev) {
                    std::swap(lin_b0, lin_b1);
                    lin_r0 = t_prev;
                }
                lin_t0 = t_prev;
                lin_t1 = t;
            }
            // The heat the previous step queued, as this step's power.
            if (lt) lt->advance(opts.dt);

            // Snapshot the state at t_prev for sub-step
            // commutation timing (Layer 5 V2.2) and state
            // correction (Layer 5 V3). Assignment into the hoisted
            // buffer — no per-step allocation.
            x_prev = x;
            if (has_ideal_diode) {
                const auto& es0 = diodes.entries();
                commut_on_prev.resize(es0.size());
                for (std::size_t j = 0; j < es0.size(); ++j) commut_on_prev[j] = es0[j].is_on;
            }

            // State-aware observer fires BEFORE `switch_fn(t)`
            // so the user can update a Python-side PI / sampler /
            // comparator with `x_prev` and have `switch_fn(t)`
            // read the new duty / mask. Under the restart rule the
            // gate is sampled at the step START (design D4); the
            // observer keeps its (t_k, x_{k-1}) label, whose move to
            // t_{k-1} belongs to fix-control-tick-semantics.
            // Restart rule without the split: the gate 0.5001 h before the
            // step end (gate_back), so an edge inside the step takes effect
            // at the nearer step boundary (a tie at mid-step: the end) and an edge on a grid point t_prev
            // is exact (F-SB-2). Not an ulp from t: a closure's own tolerance
            // band (1e-9 of a period) must not read an edge at t as already
            // there. The split samples t_prev and places the step's edges itself.
            gate_t = !restart_rule ? t : split ? t_prev : t - gate_back * (t - t_prev);
            if (step_observer || step_observer_in) {
                (has_ticks ? step_observer : step_observer_in)(t, x_prev);
                // An observer (or a control tick) may mutate the
                // schedule: its oracle answer is stale (review M3).
                edge_from = std::numeric_limits<Real>::infinity();
                edge_next = -std::numeric_limits<Real>::infinity();
                // ... and so may its declared b_extra_fn jumps (review L6).
                bj_from = std::numeric_limits<Real>::infinity();
                bj_next = -std::numeric_limits<Real>::infinity();
                gate_memo_n = 0;
            }
            if (!split) {
                gate_memo_n = 0;
            } else {   // F-Z-2: the last step's end is this step's start (one read, not two)
                Size keep = 0;
                for (Size q = 0; q < gate_memo_n; ++q) {
                    if (gate_memo_t[q] == t_prev) {
                        if (q != 0) {
                            gate_memo_t[0] = t_prev;
                            gate_memo_m[0] = gate_memo_m[q];
                        }
                        keep = 1;
                        break;
                    }
                }
                gate_memo_n = keep;
            }
            // ---- add-fixed-step-event-splitting: the step's events ----
            // Gate edges from the schedule's oracle and built-in source
            // jumps inside [t_prev + snap_piece, t - snap_piece), in time order. One
            // before that is taken at t_prev (the gate is sampled at it;
            // a source jump triggers the restart below), one after it at
            // t (the next step's; a source jump is read at its left
            // limit by this step's last solve).
            n_ev = 0;
            mode_ev_t = std::numeric_limits<Real>::quiet_NaN();
            ev_overflow = false;
            capture_first = false;   // keep the first solve (diode split)
            if (split) {
                src_end_at = std::numeric_limits<Real>::quiet_NaN();
                auto push_ev = [&](Real e) {
                    if (n_ev < kMaxStepEvents) {
                        ev_t[n_ev++] = e;
                    } else {
                        ev_overflow = true;
                    }
                };
                if (next_edge_fn) {
                    // The oracle's answer stays valid until the step
                    // passes it (an SPWM oracle bisects on every call).
                    if (!(edge_from <= t_prev && t_prev < edge_next)) {
                        edge_from = t_prev;
                        edge_next = next_edge(t_prev);
                    }
                    // A state that disagrees with its reported edges is read as 3.1.0 read
                    // it: at the edges and the step's samples. Three attempts to recover a
                    // lagging state's flip (round-off up to a gap) each read some schedule
                    // worse than this (review 2026-12-16c: duty -0.395 for a shared instant).
                    Real e = edge_next;
                    if (e < t) {
                        topology::SwitchStateMask gate_mask = gate_at(t_prev);
                        for (Size q = 0; q < 4 * kMaxStepEvents && e < t; ++q) {
                            if (e < t - snap_piece) {
                                // A no-op edge (same mask both sides) is
                                // not an event.
                                const auto& m = gate_at(e);
                                if (!(m == gate_mask)) {
                                    ++result.n_gate_events;
                                    if (e < t_prev + snap_piece) {
                                        gate_t = e;
                                    } else {
                                        push_ev(e);
                                    }
                                    gate_mask = m;
                                }
                            } else {
                                // taken by the sample at t (no gate read
                                // here: it would be a counted switch_fn call)
                                ++result.n_gate_events;
                            }
                            edge_from = e;
                            note_edge(e);
                            e = next_edge(e);
                            edge_next = e;
                        }
                        ev_overflow = ev_overflow || e < t - snap_piece;
                    }
                    // an edge exactly on the grid point t: the next step's
                    // oracle query (strictly after t) skips it
                    if (edge_next == t) { ++result.n_gate_events; note_edge(t); }
                } else {
                    // An opaque switch_fn (F-SB-2): each change between the
                    // step's samples t_prev and t is bisected to snap and
                    // split at like an oracle edge (post side). A pulse that
                    // opens and closes between two samples is not seen.
                    Real lo = t_prev;
                    topology::SwitchStateMask g_lo = gate_at(t_prev);
                    const topology::SwitchStateMask g_end = gate_at(t);
                    for (Size q = 0; !(g_lo == g_end); ++q) {
                        if (q == kMaxStepEvents) {
                            ++result.unlocated_gate_steps;
                            ev_overflow = true;
                            break;
                        }
                        Real hi = t;
                        // capped: below an ulp of t the midpoint stops moving
                        for (int it = 0; it < 64 && hi - lo > snap; ++it) {
                            const Real mid = Real{0.5} * (lo + hi);
                            if (mid <= lo || mid >= hi) break;
                            ++result.switch_fn_calls;
                            if (switch_fn(mid) == g_lo) {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        if (hi >= t - snap_piece) break;   // taken at t
                        ++result.n_gate_events_bisected;
                        if (hi < t_prev + snap_piece) {
                            gate_t = hi;
                        } else {
                            push_ev(hi);
                        }
                        g_lo = gate_at(hi);
                        lo = hi;
                    }
                }
                if (has_jump_sources) {
                  if (has_ramps) [[unlikely]] {
                    ramp_events(t_prev, t);
                  } else {
                    Real e = jump_after(jump_src, t_prev);
                    for (Size q = 0; q < 4 * kMaxStepEvents && e < t; ++q) {
                        if (e >= t - snap_piece) {
                            src_end_at = t;
                            src_end_read = e;
                        } else if (e >= t_prev + snap_piece) {
                            push_ev(e);
                        }
                        e = jump_after(jump_src, e);
                    }
                    ev_overflow = ev_overflow || e < t - snap_piece;
                  }
                }
                if (has_b_jumps) {
                    // Declared b_extra_fn jumps (review M4): the same
                    // window; one within snap_piece of t is taken at t and
                    // restarts the next step.
                    Real e = b_jump_after(t_prev);
                    for (Size q = 0; q < 4 * kMaxStepEvents && e < t - snap_piece; ++q) {
                        if (e >= t_prev + snap_piece) {
                            const Size n0 = n_ev;
                            push_ev(e);
                            if (has_ramps && n_ev > n0) [[unlikely]] ev_h[n_ev_h++] = e;
                        }
                        e = b_jump_after(e);
                    }
                    ev_overflow = ev_overflow || e < t - snap_piece;
                }
                std::sort(ev_t.begin(), ev_t.begin() + n_ev);
                // Events closer than `snap_piece` merge into the earlier one,
                // which samples the gate at the cluster's last event (a
                // dead-time pair < snap_piece apart lands both edges). The
                // unresolved count is of every step event merged here:
                // gate edges, source and declared b_extra_fn jumps alike.
                Size m = 0;
                for (Size q = 0; q < n_ev; ++q) {
                    if (m == 0 || ev_t[q] - ev_t[m - 1] >= snap_piece) {
                        ev_t[m] = ev_s[m] = ev_t[q];
                        ++m;
                    } else {
                        ev_s[m - 1] = ev_t[q];
                        ++result.n_gate_events_unresolved;
                    }
                }
                n_ev = m;
            }
            gate_t0 = gate_t;
            // V3 snapshots — taken regardless of whether
            // correction fires (cheap; vectors are small per
            // dynamic-branch). Restored only if a commutation
            // event is detected AND
            // enable_substep_state_correction is true.
            if (may_roll_back) {
                ++result.rollback_snapshots;
                step::snapshot_into(history, hs, history_snap, hs_snap);
                if (has_diodes) {
                    diodes.snapshot_on_bits_into(diodes_snap);
                } else {
                    diodes_snap.clear();
                }
            }
            // Pre-event mask: what mask we'd use BEFORE any
            // diode flip during this step. Captured before
            // event iteration runs.
            mask_pre = gate_at(gate_t);
            if (ev_overflow) {
                ++result.split_event_overflows;
            }
            if (has_diodes) {
                mask_pre = diodes.combine(mask_pre);
            }
        };  // step_begin

        // A turn-off that stage 2 of a restart step (t_from, h) makes and the
        // backward-Euler re-take confirms: its instant on SDIRK trial steps
        // of tau from the step start under stage 1's bits (the method the
        // cut's first piece takes), bracketed by stage 1's own state at γh
        // (it conducts there) and the trial at h. Kept, SDIRK's stage 2
        // starts the new mode from x0* = x0 + c·(x1 − x0), stage 1's slope
        // extrapolated past the event (a 1 nH boost: v_out 51.34 V for
        // 42.11 V). Returns NaN: no cut (a turn-on in stage 2, no sign
        // change, a failed trial, an instant within snap of an end).
        // Leaves x / histories / bits as the last trial: the caller puts
        // them back. Out of line, once per run.
        // F-Z-11 (the split on): any crossing, turn-on (on the voltage) or
        // turn-off (on the current), from the pre-side bits `pre` to the
        // decided `post`; from_start: a flip of stage 1 itself, bracketed by
        // the (sub)step's start state (rs_cut.x0) instead of stage 1's.
        // also: a second decided mode (stage 2's bits, from_start) whose flips
        // are bracketed with stage 1's
        auto restart_cut_at = [&](auto& rei, Real t_from, Real h, bool from_start = false,
                                  const std::vector<bool>* also = nullptr)
                                  PULSIM_STEP_DRIVER -> Real {
            constexpr Real nan = std::numeric_limits<Real>::quiet_NaN();
            constexpr Real c = (Real{1} - kGamma) / kGamma;
            const auto ents = diodes.entries();
            const Real t2 = t_from + h;
            const Real t1 = from_start ? t_from : t_from + kGamma * h;
            const std::vector<bool>& pre = from_start ? rs_bits0 : rs_bits;
            const std::vector<bool>& post = from_start ? rs_bits : rs_bits2;
            const Vector& x_a = from_start ? rs_cut.x0 : rs_x1;
            for (Size q = 0; !split && q < ents.size(); ++q) {
                if (rs_bits[q] != rs_bits2[q] && !rs_bits[q]) return nan;   // a turn-on
            }
            auto trial = [&](Real tau) {
                step::restore(history, hs, rs_hist, rs_hs);
                diodes.restore_on_bits(pre);
                x = rs_x1;
                const Real ts = kGamma * tau;
                try {
                    accumulate_b_extra(t_from + ts, Real{2} * ts, true);
                    rei(t_from + ts, Real{2} * ts, true, true);
                    history.extrapolate_previous(x, c);
                    hs.extrapolate_previous(x, c);
                    accumulate_b_extra(t_from + tau, Real{2} * ts, true);
                    rei(t_from + tau, Real{2} * ts, true, true);
                } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                    throw;
                } catch (const std::runtime_error&) {
                    return false;
                }
                return x.allFinite();
            };
            if (!trial(h)) return nan;
            rs_cut.x_end = x;
            // > 0 while diode j stays in its pre-side state (an OFF diode's
            // crossing signal is negative while it stays off)
            auto sig = [&](Size j, const Vector& xv) {
                const bool on = pre[j];
                const Real s = models::SwitchedDiode::crossing_signal(
                    on, ents[j].law_voltage(xv, on), ents[j].params());
                return on ? s : -s;
            };
            // the earliest chord, and the diodes that cross with it (a bridge's
            // pair) share one signal: ON stays on while s > 0
            cross_scratch.assign(ents.size(), t2 + h);
            Real t_c = t2;
            for (Size j = 0; j < ents.size(); ++j) {
                const bool moved = pre[j] != post[j] || (also && pre[j] != (*also)[j]);
                if (!(moved && (split || pre[j]))) continue;
                const Real s1 = sig(j, x_a), s2 = sig(j, rs_cut.x_end);
                if (!(s1 > Real{0} && s2 < Real{0})) continue;
                cross_scratch[j] = interp_commutation_time(t1, t2, s1, s2);
                t_c = std::min(t_c, cross_scratch[j]);
            }
            // a turn-on on a floating island, as split_step's: a lone one (lone_pair) located
            // on its pair's sum, two or more (a bridge's D1 in stage 1, D3 in stage 2) on
            // theirs (locate_islands' grouping, without its own-crossing condition: their own
            // voltages carry the island's common-mode round-off, +1.24e-2 / -1.24e-2 V on the
            // trials); the cut row takes the islands' KCL step (restart_lined)
            if (split) {
                lone_j = -1;
                bool turn_on = false;
                for (Size j = 0; j < ents.size(); ++j) turn_on = turn_on || (!pre[j] && (post[j] || (also && (*also)[j])));
                if (turn_on && float_islands != 0) {
                    build_islands(pre);
                    bool located = lone_pair(pre, post, also, x_a, rs_cut.x_end, t1, t2);
                    auto moved = [&](Size k) { return pre[k] != post[k] || (also && pre[k] != (*also)[k]); };
                    for (Size j = 0; float_islands > 0 && j < ents.size(); ++j) {
                        if (pre[j] || !moved(j)) continue;
                        const Index r = island_of(j);
                        if (r == kInvalidIndex) continue;
                        Real q0 = 0, q1 = 0;
                        Size n_g = 0;
                        bool ok = true;
                        for (Size k = 0; k < ents.size(); ++k) {
                            if (!moved(k) || island_of(k) != r) continue;
                            // all turn-ons, ungated, each with one end on the island (lone_pair's)
                            ok = ok && k >= j && !pre[k] && ents[k].gate == models::SwitchedDiode::Gate::None &&
                                 (isl_find(ents[k].from) == r) != (isl_find(ents[k].to) == r);
                            q0 += models::SwitchedDiode::crossing_signal(false, ents[k].law_voltage(x_a, false), ents[k].params());
                            q1 += models::SwitchedDiode::crossing_signal(false, ents[k].law_voltage(rs_cut.x_end, false), ents[k].params());
                            ++n_g;
                        }
                        if (!ok || n_g < 2 || !(q0 < Real{0} && q1 > Real{0})) continue;
                        const Real t_g = interp_commutation_time(t1, t2, q0, q1);
                        for (Size k = 0; k < ents.size(); ++k) {
                            if (!moved(k) || island_of(k) != r) continue;
                            cross_scratch[k] = t_g;
                            if (k != j) partner[k] = static_cast<Index>(j);   // (for lone_cut)
                        }
                        lone_j = static_cast<Index>(j);
                        located = true;
                    }
                    if (located) {
                        t_c = t2;
                        for (Size j = 0; j < ents.size(); ++j) t_c = std::min(t_c, cross_scratch[j]);
                    }
                }
            }
            // 'lcp': a bridge pair crosses at one instant, and the selector's mode
            // turns off one diode of it or both, decided at round-off (F-Z-20 under
            // mode_selection='auto': the cut located D2 alone or D2 and D3, and piece
            // 1 then kept D3's flip or forced it: 1.53e-5 V over a last-bit sweep).
            // A conducting diode the mode left ON whose own chord falls within the
            // snap of a moved one's crosses with it: located too. The settle's
            // turns both off, unchanged.
            for (Size j = 0; opts.mode_selection == 2 && t_c < t2 && j < ents.size(); ++j) {
                if (!pre[j] || pre[j] != post[j] || (also && pre[j] != (*also)[j])) continue;
                const Real s1 = sig(j, x_a), s2 = sig(j, rs_cut.x_end);
                if (!(s1 > Real{0} && s2 < Real{0})) continue;
                const Real tj = interp_commutation_time(t1, t2, s1, s2);
                if (std::abs(tj - t_c) < snap) cross_scratch[j] = tj;
            }
            if (!(t_c < t2)) return nan;
            auto signal = [&](const Vector& xv) {
                Real s = 0;
                for (Size j = 0; j < ents.size(); ++j) {
                    if (cross_scratch[j] - t_c < snap ||
                        (lone_j >= 0 && partner[j] >= 0 && cross_scratch[static_cast<Size>(partner[j])] - t_c < snap))
                        s += sig(j, xv);
                }
                return s;
            };
            const Real s_a = signal(x_a), s_b = signal(rs_cut.x_end);
            events::Bracket br{t1, s_a, t2, s_b, s_a, s_b, 0};
            auto narrow = [&](const events::Bracket& q) { return q.tb - q.ta <= snap; };
            Real t_cur = t1, t_was = t2;
            bool failed = false;
            // F-Z-2: stop on the signal, as locate_islands (no end shortcut:
            // t2 is refused below, and near t1 a curved signal may cross
            // inside). The split's only: the rule alone reaches this cut too,
            // unchanged.
            auto chord = [](const events::Bracket& q) {
                return q.ta - q.sa_raw * (q.tb - q.ta) / (q.sb_raw - q.sa_raw);
            };
            auto run_illinois = [&]() { return events::illinois(br, 40,
                [&](Real, const events::Bracket& q) { return narrow(q); },
                [&](Real t_loc, Real& sm) {
                    t_was = t_cur;
                    t_cur = t_loc;
                    if (!trial(t_loc - t_from)) {
                        failed = true;
                        return false;
                    }
                    sm = signal(x);
                    return true;
                },
                [](events::BracketEnd) {},
                [&](const events::Bracket& q) {
                    return narrow(q) || std::abs(t_cur - t_was) <= snap ||
                           q.sa_raw == Real{0} || q.sb_raw == Real{0} ||
                           (split && std::abs(chord(q) - t_cur) <= snap);
                }); };
            int n_trials = run_illinois();
            // F-Z-17: t1's sign is stage 1's backward-Euler state, not the trial's.
            // A bracket that never left t1 may have its trial crossing before t1
            // (the snubbed DCM boost: v_D 0.65 V at stage 1, 0.70-0.75 V on the
            // trial just past t1, the cut's left limit OFF above V_th): re-bracket
            // on the trial's own value at t1, from the (sub)step start.
            if (split && !from_start && !failed && n_trials > 0 && br.ta == t1) {
                ++n_trials;
                if (!trial(t1 - t_from)) {
                    failed = true;
                } else if (const Real s_t1 = signal(x); !(s_t1 > Real{0})) {
                    const Real s_0 = signal(rs_cut.x0);
                    if (!(s_0 > Real{0})) {
                        result.split_locator_trials += static_cast<Size>(n_trials);
                        return nan;   // no sign change on the trial's own curve: uncut
                    }
                    br = events::Bracket{t_from, s_0, t1, s_t1, s_0, s_t1, 0};
                    t_cur = t_from;
                    t_was = t1;
                    n_trials += run_illinois();
                }
            }
            result.split_locator_trials += static_cast<Size>(n_trials);
            if (failed) {
                ++result.split_locator_giveups;
                return nan;
            }
            const Real t_new = split && n_trials > 0 && std::abs(chord(br) - t_cur) <= snap ? t_cur
                : br.sa_raw == Real{0} ? br.ta
                : br.sb_raw == Real{0} ? br.tb
                : std::clamp(br.ta - br.sa_raw * (br.tb - br.ta) / (br.sb_raw - br.sa_raw),
                             br.ta, br.tb);
            if (!(t_new - t_from >= snap_piece && t2 - t_new >= snap_piece)) return nan;
            rs_cut.pre = pre;
            rs_cut.bits = pre;
            rs_cut.vf0 = true;
            rs_cut.off = false;
            for (Size j = 0; j < ents.size(); ++j) {
                if (!(cross_scratch[j] - t_c < snap)) continue;
                rs_cut.bits[j] = !pre[j];
                rs_cut.off = rs_cut.off || pre[j];
                // a turn-on at V_th > 0 jumps by (g_on − g_off)·V_th (split_step's rule)
                rs_cut.vf0 = rs_cut.vf0 && ents[j].V_f == Real{0} &&
                             ents[j].gate == models::SwitchedDiode::Gate::None &&
                             (pre[j] || ents[j].V_th == Real{0});
            }
            return t_new;
        };

        // run_restart and restart_lined are built once per run, not per step:
        // step_take passes its run_event_iteration (as consistent_start takes it).
        // One Alexander SDIRK(2,2) step of h from t_from (γ = 1 −
        // 1/√2, L-stable, order 2). Both stages are backward-Euler-
        // like solves of size γh — conductance C/(γh), i.e. the
        // trapezoidal factor at 2γh — the second from the pseudo
        // previous state x0* = x0 + ((1 − γ)/γ)(x1 − x0). EACH stage
        // has its own diode event iteration (not atomic: a gate that
        // opens an inductor's path is damped in stage 1 before any
        // diode is asked to conduct). Stage times t_from + γh and
        // t_from + h, the sources read once at each. The commit after
        // stage 2 is the caller's (deferred past the freeze guard):
        // commit_backward_euler(γh) from x0* refreshes the derivative
        // slots with stage 2's own (x2 − x0*)/(γh).
        //
        // Stage-2 fallback: x0* carries stage 1's slope, which belongs
        // to stage 1's diode mode. If stage 2's event iteration changes
        // the mode, the new mode's solve starts from that slope: a
        // rectifier at dt/τ = 10 then turns its diode off on stage 2's
        // overshoot (25 V for a 20.7 V phase) and the OFF solve returns
        // x0* itself, 37.2 V on a 24 V source. Such a stage 2 is re-tried
        // as a backward-Euler step of (1 − γ)h from x1, the last
        // physical state. If backward Euler keeps stage 1's mode, the
        // flip was the SDIRK overshoot and the BE step is kept
        // (`be_commit_h` tells the commit which step that was); else
        // the mode change is real and the SDIRK stage 2 is restored bit
        // for bit (a BE remainder there cost DCM buck 8× in accuracy).
        //
        // loc: δt_loc of the event at t_from (consistent_start)
        // B: a located flip's backward-Euler stage 2 (x_b) is kept over SDIRK's (x_s) only
        // if its local error is the smaller one in the stored-energy norm ½eᵀMe (the
        // capacitors, inductors and transformer mutuals: one norm across volts and
        // amperes). Model: the stages carry slow content w = h·ẋ plus one fast mode f of
        // z = λh, read from the flipped diode's ratio r = d2/d1 = (1 + √2)/(1 + u),
        // u = −γz (exact for one mode). Per state x1 − x0 = γw + (a − 1)f and
        // x_s − x1 = (1 − γ)w + (R − a)f give f = D/det, D = γ(x_s − x1) − (1 − γ)(x1 − x0);
        // SDIRK's error is (R − e^z)f, backward Euler's (R_b − e^z)f minus its slow
        // difference (x_s − x_b) − (R − R_b)f. A smooth piece (no fast mode) gives
        // D = γ(½ − γ)h²ẍ and x_s − x_b = −(γ² − γ + ½)h²ẍ, both along ẍ: SDIRK's error
        // is s·h²ẍ with |s| ≤ 0.047 over 0 < r < √2, backward Euler's (0.293 + s)·h²ẍ,
        // so it is never kept there (that needs s < −0.146). The model is checked on the
        // backward-Euler stage, a reading it did not use: one real mode predicts
        // x_s − x_b = (R − R_b)f + δ per state, δ = −(γ² − γ + ½)h²ẍ the smooth part, so
        // its residual δ must be smaller than x_s − x_b itself (the no-mode prediction's
        // residual) in the same norm. An under-resolved oscillation (a complex pair) can
        // pass the ratio test and read e_b < e_s, but its real-mode fit misses x_b: an LC
        // ring after a DCM turn-off (ζ = 0.3, ωh 8–10) kept states up to 1.7× SDIRK's
        // local error without this check. Two real modes on one piece can still pass
        // it (a slower mode inflates x_s − x_b), so the residual is also taken as the
        // misfit of every estimate: the state kept (x_b: its error) must beat SDIRK's
        // with ‖δ‖ against it on both sides, e_b + 2‖δ‖ < e_s. NumPy
        // sweeps of the stages (160k random passive M x' = (−G + S)x + b, one stiff node
        // or not; an LC ring at every phase, ζ ≤ 0.3, ωh ≤ 20) keep no worse state.
        // Kept, the state is the backward-Euler stage x_b, a solve: every stored row holds
        // the circuit's equations with the capacitor currents the commit books. (A mix of
        // the stages, SDIRK's slow content with backward Euler's fast mode, read about as
        // close to the exact engine, its exact-scoreboard cells −33 %..+4.5 % of this one's,
        // and broke KCL on its rows by 4.2e-4 of the capacitor's current there.) shortcut: nonlinear capacitors and saturable
        // inductors are not in the norm; add them if one ever carries such a mode.
        auto kink_keep_be = [&](Real r) PULSIM_STEP_DRIVER -> bool {
            const Real u = (Real{1} + std::sqrt(Real{2})) / r - Real{1};
            const Real a = Real{1} / (Real{1} + u);
            const Real R = (Real{1} - std::sqrt(Real{2}) * u) * a * a;
            const Real Rb = a / (Real{1} + (Real{1} + std::sqrt(Real{2})) * u);   // (1 − γ)/γ = 1 + √2
            const Real ez = std::exp(-u / kGamma);
            const Real det = kGamma * (R - a) - (Real{1} - kGamma) * (a - Real{1});
            const auto& es = history.entries();
            // per state: SDIRK's error, backward Euler's, the one-mode model's residual on the
            // backward-Euler reading, that reading's distance from SDIRK's
            ip_d.resize(4 * es.size());
            for (Size k = 0; k < es.size(); ++k) {
                const auto& e = es[k];
                auto st = [&](const Vector& v) {
                    return e.kind == pwl::DevicePool::StoredKind::Capacitor
                        ? stamping::read_node_voltage(v, e.from) - stamping::read_node_voltage(v, e.to)
                        : v[e.inductor_branch_var_id];
                };
                const Real s0 = st(band_x0), s1 = st(rs_x1), ss = st(rs_x2), sb = st(x);
                const Real f = (kGamma * (ss - s1) - (Real{1} - kGamma) * (s1 - s0)) / det;
                const Real sd = (ss - sb) - (R - Rb) * f;
                ip_d[4 * k] = (R - ez) * f;
                ip_d[4 * k + 1] = (Rb - ez) * f - sd;
                ip_d[4 * k + 2] = sd;
                ip_d[4 * k + 3] = ss - sb;
            }
            Real n[4] = {0, 0, 0, 0};   // the four in the energy norm
            for (int j = 0; j < 4; ++j) {
                for (Size k = 0; k < es.size(); ++k) n[j] += es[k].C_or_L * ip_d[4 * k + j] * ip_d[4 * k + j];
                for (const auto& tc : history.transformer_couplings()) {
                    n[j] += Real{2} * models::TwoWindingTransformer::mutual_inductance(tc.params) *
                            ip_d[4 * tc.p_entry_idx + j] * ip_d[4 * tc.s_entry_idx + j];
                }
            }
            // the model must explain the backward-Euler reading (an independent one) better
            // than no fast mode does: one real mode leaves only the smooth O(h²ẍ) residual
            if (!(n[1] < n[0] && n[2] < n[3])) return false;
            // each estimate is off by up to the model's misfit ‖δ‖: the state kept must beat
            // SDIRK with the misfit against it on both sides
            return std::sqrt(n[1]) + Real{2} * std::sqrt(n[2]) < std::sqrt(n[0]);
        };
        // 13.1: the end state of a kink piece (either stage kept) still carries the integrator's
        // amplification error on the fast mode, (R − e^z)·f or (R_b − e^z)·f: the DCM buck's
        // 22.7 V mode stored 24.66 V on its 24 V bus (SDIRK, z just below −(1 + √2)) and lagged
        // 2.64 V (backward Euler). Both stages are solves at t_from + h in one mode from one
        // model, x_s − x_b = (R − R_b)f + κ·h²ẍ (kink_keep_be's), so x_s + k·(x_s − x_b),
        // k = (e^z − R)/(R − R_b), takes the mode's exact decay. Being a combination of two
        // solves at the same instant and sources, it closes the circuit's equations with the
        // same combination of their capacitor currents, which is what the row books (each
        // capacitor's base is moved so the pending backward-Euler commit of h_e returns it):
        // KCL holds on the row to round-off. The slow content moves by k·κ·h²ẍ, the order of
        // backward Euler's own slow error (|k| < 1.1 where it is taken). Taken only where the
        // one-mode model explains the backward-Euler reading it did not use (the misfit below
        // a tenth of the predicted difference, stored-energy norm) and no diode is left on its
        // forbidden side. shortcut: linear storage only (no Newton device, no stateful
        // history), not on an island the cut rows shift, not with sensitivities on.
        auto kink_correct = [&](Real r, Real h_s, Real h_b, bool keep_be) PULSIM_STEP_DRIVER {
            const Vector& x_b = kink_xb;
            const Real u = (Real{1} + std::sqrt(Real{2})) / r - Real{1};
            const Real a1 = Real{1} / (Real{1} + u);
            const Real R = (Real{1} - std::sqrt(Real{2}) * u) * a1 * a1;
            const Real Rb = a1 / (Real{1} + (Real{1} + std::sqrt(Real{2})) * u);
            const Real ez = std::exp(-u / kGamma);
            const Real det = kGamma * (R - a1) - (Real{1} - kGamma) * (a1 - Real{1});
            const auto& es = history.entries();
            Real n_mis = 0, n_fit = 0;   // ‖x_s − x_b − (R − R_b)f‖², ‖(R − R_b)f‖²
            ip_d.resize(2 * es.size());
            auto st = [&](const pwl::HistoryEntry& e, const Vector& v) {
                return e.kind == pwl::DevicePool::StoredKind::Capacitor
                    ? stamping::read_node_voltage(v, e.from) - stamping::read_node_voltage(v, e.to)
                    : v[e.inductor_branch_var_id];
            };
            for (Size k = 0; k < es.size(); ++k) {
                const Real s1 = st(es[k], rs_x1), ss = st(es[k], rs_x2);
                const Real f = (kGamma * (ss - s1) - (Real{1} - kGamma) * (s1 - st(es[k], band_x0))) / det;
                ip_d[2 * k] = (ss - st(es[k], x_b)) - (R - Rb) * f;
                ip_d[2 * k + 1] = (R - Rb) * f;
            }
            for (int j = 0; j < 2; ++j) {
                Real& n = j == 0 ? n_mis : n_fit;
                for (Size k = 0; k < es.size(); ++k) n += es[k].C_or_L * ip_d[2 * k + j] * ip_d[2 * k + j];
                for (const auto& tc : history.transformer_couplings()) {
                    n += Real{2} * models::TwoWindingTransformer::mutual_inductance(tc.params) *
                         ip_d[2 * tc.p_entry_idx + j] * ip_d[2 * tc.s_entry_idx + j];
                }
            }
            if (!(n_fit > Real{0} && n_mis < Real{0.01} * n_fit)) return;
            const Real k_m = (ez - R) / (R - Rb);
            kink_xc = rs_x2 + k_m * (rs_x2 - x_b);
            if (!kink_xc.allFinite()) return;
            for (Size q = 0; q < rs_bits.size(); ++q) {
                const Real s = events::crossing_signal(diodes, q, kink_xc);
                if (events::forbidden(diodes, q, s) && std::abs(s) > events::held_tolerance(diodes, q, kink_xc)) return;
            }
            // the capacitor currents: i_s = (C/h_s)(v_s − v0*) (stage 2 from x0* = x0 + c(x1 − x0),
            // the histories at x0 in rs_hist), i_b = (C/h_b)(v_b − v1); the row's is i_s + k(i_s − i_b)
            constexpr Real c = (Real{1} - kGamma) / kGamma;
            const Real h_e = keep_be ? h_b : h_s;
            history.snapshot_into(kink_hw);
            for (Size k = 0; k < es.size(); ++k) {
                const auto& e = es[k];
                if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                const Real v0 = rs_hist[2 * k], v1 = st(e, rs_x1);
                const Real i_s = (e.C_or_L / h_s) * (st(e, rs_x2) - (v0 + c * (v1 - v0)));
                const Real i_b = (e.C_or_L / h_b) * (st(e, x_b) - v1);
                kink_hw[2 * k] = st(e, kink_xc) - (h_e / e.C_or_L) * (i_s + k_m * (i_s - i_b));
            }
            history.restore(kink_hw);
            // the row is (1 + k)·SDIRK's end − k·the re-take's, so its integral is the same
            // combination of theirs: SDIRK's h((1 − γ)x1 + γx_s), the re-take's h(γx1 + (1 − γ)x_b)
            // (an inductor's L·Δi to its v_L, as the capacitors' C·Δv to their i_C above)
            kink_q = ((Real{1} + k_m) * (Real{1} - kGamma) - k_m * kGamma) * rs_x1 +
                     ((Real{1} + k_m) * kGamma) * rs_x2 - (k_m * (Real{1} - kGamma)) * x_b;
            x.swap(kink_xc);
            kink_moved = true;
        };
        // A: a turn-off the (sub)step cannot judge. SDIRK's stage 2 turned a diode off
        // and the backward-Euler re-take kept it on (on_to_off, keep_be): the flip is
        // read as SDIRK's overshoot and backward Euler is kept. That is right only if
        // backward Euler's own error does not decide the sign it keeps. Readings of the
        // diode's crossing signal s in stage 1's mode: s0 (x0, or its right limit x(t_from+)
        // where the start is an event: an inconsistent start's algebraic states jump), s1
        // (stage 1), s_s (SDIRK's
        // stage 2 held in that mode, restart_cut_at's trial at h) and s_b (the re-take).
        // One fast mode f of z = λh, u = −γz, on slow content w = h·ṡ (linear over the
        // step): s1 − s0 = γw + (a − 1)f, s_s − s1 = (1 − γ)w + (R − a)f, s_s − s_b =
        // (R − R_b)f (kink_keep_be's model). D = γ(s_s − s1) − (1 − γ)(s1 − s0) = det·f
        // has no w, so ρ = (s_s − s_b)/D = (R − R_b)/det(u) depends on u alone: it rises
        // monotonically from −(γ² − γ + ½)/(γ(½ − γ)) = −4.83 (u → 0: a smooth signal,
        // D and s_s − s_b both O(h²s̈)) to 0 (u → ∞), and is inverted by bisection; then
        // f = D/det and backward Euler's fast error on s is E_b = (R_b − e^z)f, its margin
        // m = s_b − E_b. The kept state judged the sign, and hands the next step a state
        // whose own error does not decide its next sign, only if m keeps its sign with
        // that error counted on both sides (m ± E_b, B's two-sided rule): |E_b| < |m|.
        // Else (the start-up: E_b = 0.656 V on m = −0.038 V; at dt/2 the first step keeps
        // 1.83 V of which 1.72 V is error, which put the turn-off 0.26·dt late in the
        // step after) the (sub)step is sub-stepped (substep_run). Only for a mode SDIRK overshoots, z < −(1 + √2) (R(z) < 0,
        // u > 1/√2, the kink test's boundary): the only way SDIRK can flip a diode
        // backward Euler keeps by more than their O(h²s̈) difference. A smooth signal
        // reads u → 0, never there (its third-order terms move ρ by O(h·s⃛/s̈)). Leaves
        // every state as the re-take left it.
        // t_cut (not NaN): the re-take flipped too, and restart_cut_at located the turn-off
        // at θ = (t_cut − t_from)/h on single SDIRK trials of zθ. With one mode the signal
        // is s0 + wθ + f(e^{zθ} − 1) and the trial's s0 + wθ + f(R(zθ) − 1): off by
        // δs = f(R(zθ) − e^{zθ}), which moves the crossing by h·δs/(w + f·z·e^{zθ})
        // (θ = 0.26 at z = −5, the rectifier at dt/2: c₃h·θ³z² = 0.018·h early). The
        // readings are the same, with s_s the locator's own trial at h (rs_cut.x_end) and
        // s_b a backward-Euler re-take held in stage 1's mode (one extra solve); sub-stepped
        // when that move exceeds the snap and δs the signal's noise band. The caller puts
        // the state back (the SDIRK stage 2, as after any located cut).
        auto substep_judge = [&](auto& rei, Real t_from, Real h, Real t_cut) PULSIM_STEP_DRIVER {
            constexpr Real c = (Real{1} - kGamma) / kGamma;
            const bool cut = !std::isnan(t_cut);
            const Real dt_eq = Real{2} * kGamma * h;
            const auto stamped_k = stamped_mask;
            const Size iters_k = iters;
            const bool flipped_k = flipped, cycle_k = mask_cycle;
            if (!cut) {
                rk_x = x;   // the re-take as solved (rs_bits = stage 1's bits: kept)
                rk_b = b_extra;
                step::snapshot_into(history, hs, rk_h, rk_hs);
                rk_lsb = last_solved_bits;
            }
            step::restore(history, hs, rs_hist, rs_hs);
            diodes.restore_on_bits(rs_bits);
            x = rs_x1;
            if (!cut) {
                step_ctx = step::BackwardEuler::on_factor(dt_eq).ctx();
                step_ctx.t = t_from + kGamma * h;
                history.extrapolate_previous(x, c);
                hs.extrapolate_previous(x, c);
            }
            bool ok = true;
            try {
                if (cut) {   // backward Euler of (1 − γ)h from stage 1, held in its mode
                    commit_backward_euler(kGamma * h);
                    accumulate_b_extra(t_from + h, Real{2} * (h - kGamma * h), true);
                    rei(t_from + h, Real{2} * (h - kGamma * h), true, true);
                } else {
                    accumulate_b_extra(t_from + h, dt_eq, true);
                    rei(t_from + h, dt_eq, true, true);
                }
            } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                throw;
            } catch (const std::runtime_error&) {
                ok = false;
            }
            auto rho_of = [](Real u, Real& Rb, Real& det) {
                // GCC rejects the enclosing function's constexpr local in a captureless lambda.
                constexpr Real kGamma = step::RestartPolicy::kGamma;
                const Real a = Real{1} / (Real{1} + u);
                const Real R = (Real{1} - std::sqrt(Real{2}) * u) * a * a;
                Rb = a / (Real{1} + (Real{1} + std::sqrt(Real{2})) * u);
                det = kGamma * (R - a) - (Real{1} - kGamma) * (a - Real{1});
                return (R - Rb) / det;
            };
            Real Rb = 0, det = 0;
            const Real rho_stiff = rho_of(Real{1} / std::sqrt(Real{2}), Rb, det);
            // x0's right limit where the start is an event (an inconsistent start: the
            // algebraic states jump, the model reads the motion from x(t_from+))
            const Vector& x0r = L && L->rl_ok && !L->rl_left && L->rl_x.size() == x.size() ? L->rl_x : band_x0;
            // without it, x0 must be in stage 1's mode: a window step whose stage 1 flipped a
            // diode reads that flip's algebraic jump in s1 − s0 as a fast mode (review)
            const bool x0_ok = (L && L->rl_ok && L->rl_x.size() == x.size()) || rs_bits == rs_bits0;
            const Vector& x_s = cut ? rs_cut.x_end : x;   // SDIRK's stage 2, held
            const Vector& x_b = cut ? x : rk_x;           // backward Euler's, held
            for (Size q = 0; ok && x0_ok && x.allFinite() && x_s.size() == x.size() && q < rs_bits.size(); ++q) {
                if (rs_bits[q] == rs_bits2[q]) continue;
                if (cut && rs_cut.bits[q] == rs_cut.pre[q]) continue;   // θ is the located group's
                const Real s0 = events::crossing_signal(diodes, q, x0r);
                const Real s1 = events::crossing_signal(diodes, q, rs_x1);
                const Real ss = events::crossing_signal(diodes, q, x_s);
                const Real sb = events::crossing_signal(diodes, q, x_b);
                const Real D = kGamma * (ss - s1) - (Real{1} - kGamma) * (s1 - s0);
                const Real rho = (ss - sb) / D;
                if (!(rho > rho_stiff && rho < Real{0})) continue;
                Real lo = Real{1} / std::sqrt(Real{2}), hi = Real{1e12};
                for (int it = 0; it < 100 && hi > lo * (Real{1} + Real{1e-12}); ++it) {
                    const Real m = std::sqrt(lo * hi);
                    (rho_of(m, Rb, det) < rho ? lo : hi) = m;
                }
                const Real u = std::sqrt(lo * hi);
                rho_of(u, Rb, det);
                const Real z = -u / kGamma, f = D / det;
                const Real tol = events::held_tolerance(diodes, q, x_b);
                // a mode inside the signal's noise band is no mode (and has nothing to follow)
                if (!(std::abs(f) > tol) || !(z < rs_sub.z)) continue;
                if (cut) {
                    const Real zt = z * (t_cut - t_from) / h, ezt = std::exp(zt);
                    const Real rt = (Real{1} + (Real{1} - Real{2} * kGamma) * zt) /
                                    ((Real{1} - kGamma * zt) * (Real{1} - kGamma * zt));
                    const Real ds = f * (rt - ezt);
                    const Real w = (s1 - s0 - (Real{1} / (Real{1} + u) - Real{1}) * f) / kGamma;
                    if (!(std::abs(ds) > tol && h * std::abs(ds) > snap * std::abs(w + f * z * ezt))) continue;
                } else {
                    const Real e_b = (Rb - std::exp(z)) * f;
                    if (std::abs(e_b) < std::abs(sb - e_b)) continue;
                }
                rs_sub.want = true;
                rs_sub.z = z;
                rs_sub.f = f;
                rs_sub.tol = tol;
            }
            if (cut) return;
            x = rk_x;
            b_extra = rk_b;
            step::restore(history, hs, rk_h, rk_hs);
            last_solved_bits = rk_lsb;
            stamped_mask = stamped_k;
            iters = iters_k;
            flipped = flipped_k;
            mask_cycle = cycle_k;
        };
        // An inrush (a diode conducting through the whole restart step on one fast mode: a
        // rectifier into an uncharged capacitor, a bank closed onto another, at dt >~ tau/4):
        // no sign is in question, so nothing above sub-steps it, yet the step damps the mode
        // by its own R(z), not e^z (a three-phase rectifier's bus 2.95 V off after two steps
        // at dt = 2 tau), and a product over the step (i^2, v*i) read on one line misses the
        // mode (the step's energy +1.4 / +5.3 / +18 / +53 % at dt = tau/4 ... 2 tau).
        // The mode is read from the three stages as the kink test does (d2/d1 =
        // (1 + sqrt2)/(1 + u), z = -u/gamma). The step is sub-stepped (substep_run,
        // rs_sub.prod sizing) while the mode still matters: its state error
        // |e^z - R(z)|*|f| exceeds `state` of the inrush's largest amplitude, or the line's
        // integral of s^2 is off the mode's by more than `prod` of what the inrush has
        // carried so far. The step after a sub-stepped one is a restart step again and is
        // judged as its continuation: an inrush lasts several steps, and every step left
        // alone integrates what remains with R(z) (sub-stepping the first step only left
        // the bus 2.95 V off; the gap shrinks e^z per step).
        // shortcut: the pieces re-step the whole circuit, so the judge is silent when a
        // second galvanic block holds a switch or diode (two independent rectifiers: the
        // other's located turn-off moved 2.6e-10 s); confine the pieces to the block (put
        // the other blocks' full-step solution back) to lift it.
        const bool inrush_one_block = [&]() PULSIM_STEP_DRIVER {
            Index isl = -1;
            for (const auto& lb : leak_br) {
                const Index n = stamping::node_is_active(lb.from) ? lb.from : lb.to;
                if (!stamping::node_is_active(n)) continue;
                const Index r = leak_island[static_cast<Size>(n)];
                if (isl >= 0 && r != isl) return false;
                isl = r;
            }
            return true;
        }();
        // the gated conductance-form switches, each with its mask bit (assemble's order)
        struct InrushSw { Size bit; Index from, to; };
        const std::vector<InrushSw> inrush_sw = [&]() PULSIM_STEP_DRIVER {
            std::vector<InrushSw> v;
            Size bit = 0;
            for (Index b = 0; b < graph.num_branches(); ++b) {
                const auto& br = graph.branch(b);
                if (br.kind != topology::BranchKind::Switch) continue;
                if (inrush_opt.on && pool.is_registered(b) && pool.kind_of(b) == pwl::DevicePool::StoredKind::Switch &&
                    !pool.is_branch_form(b))
                    v.push_back({bit, br.from, br.to});
                ++bit;
            }
            return v;
        }();
        auto inrush_judge = [&](bool be, Real h, bool ev) PULSIM_STEP_DRIVER {
            const Vector& x0r = L && L->rl_ok && !L->rl_left && L->rl_x.size() == x.size() ? L->rl_x : band_x0;
            if (x0r.size() != x.size() || rs_x1.size() != x.size()) return;
            // the shortest piece that still resolves an island held only through inductors: at
            // piece width w the common mode needs currents to w^2/(LC) relative (3-phase with
            // 50 uH line inductors: pieces of 1.4 ps swung a 97 V bus to -600 ... +1590 V);
            // 100 eps of margin, as piece_min. No inductor: 0.
            Real lmax = 0, cmax = 0;
            for (const auto& e : history.entries()) {
                using K = pwl::DevicePool::StoredKind;
                if (e.kind == K::Capacitor) cmax = std::max(cmax, e.C_or_L);
                else if (e.kind == K::Inductor) lmax = std::max(lmax, e.C_or_L);
            }
            const Real w_min = std::sqrt(Real{100} * std::numeric_limits<Real>::epsilon() * lmax * cmax / kGamma);
            // the step continues the inrush the step before sub-stepped
            const bool chain = std::abs(rs_piece_a - rs_sub.prod_end) <= Real{1e-9} * h;
            if (!chain) rs_sub.f0 = rs_sub.e_acc = Real{0};
            // one conducting device's signal at the step's three stages (diode: its crossing
            // signal; a closed switch: its voltage, which has no sign to keep)
            auto judge1 = [&](bool diode, Real s0, Real s1, Real s2, Real tol) {
                const Real d1 = s1 - s0, d2 = s2 - s1;
                Real z = 0, f = 0, si = 0;
                do {
                    if (!(d1 * d2 > Real{0} && std::abs(d2) < (Real{1} + std::sqrt(Real{2})) * std::abs(d1))) break;
                    // stage 2 as SDIRK: d2/d1 = (1 + sqrt2)/(1 + u); as the backward-Euler re-take
                    // from x1 (be): (1 + sqrt2)/(1 + (1 + sqrt2)u)
                    const Real u = be ? ((Real{1} + std::sqrt(Real{2})) * d1 / d2 - Real{1}) / (Real{1} + std::sqrt(Real{2}))
                                      : (Real{1} + std::sqrt(Real{2})) * d1 / d2 - Real{1};
                    z = -u / kGamma;
                    if (!(z <= inrush_opt.zmin) || !(z < rs_sub.z)) break;   // a mode slower than the step: the line
                    f = d1 / (Real{1} / (Real{1} + u) - Real{1});
                    if (!(std::abs(f) > tol)) break;
                    si = s0 - f;
                    // an inrush decays from its start (a turn-on rising from zero is the circuit's motion)
                    if (!(f * s0 > Real{0} && std::abs(s2) < std::abs(s0))) break;
                    // the diode conducts at the step end (a turn-off decays to zero current: the
                    // L*g_off mode, not an inrush). Its asymptote is not asked to conduct: a
                    // rectifier's bus then read +1.5 V at 2 dt for +0.001 V without that guard.
                    if (diode && !(s2 > tol)) break;
                    if (h / (Real{10} * std::abs(z)) < w_min) break;
                    // the step as taken: SDIRK's R(z), or stage 1 and a backward-Euler stage 2
                    const Real gz = kGamma * z;
                    const Real R = be ? Real{1} / ((Real{1} - gz) * (Real{1} - (z - gz)))
                                      : (Real{1} + z - Real{2} * gz) / ((Real{1} - gz) * (Real{1} - gz));
                    const Real f0 = std::max(rs_sub.f0, std::abs(f));
                    const Real E = si * si + Real{2} * si * f * std::expm1(z) / z + f * f * std::expm1(Real{2} * z) / (Real{2} * z);
                    const Real ln = (s0 * s0 + s0 * s2 + s2 * s2) / Real{3};
                    if (!(std::abs(std::exp(z) - R) * std::abs(f) > inrush_opt.state * f0) &&
                        !(std::abs(ln - E) * h > inrush_opt.prod * std::max(E * h, rs_sub.e_acc)))
                        break;
                    rs_sub.want = rs_sub.prod = true;
                    rs_sub.prod_end = rs_piece_a + h;
                    rs_sub.f0 = f0;
                    rs_sub.e_acc += E * h;
                    rs_sub.z = z;
                    rs_sub.f = f;
                    rs_sub.tol = std::abs(f) * std::exp(Real{-5});   // e^-10 of the mode's energy left
                    // the next step is a restart step too: judged as this one's continuation
                    restart_left = std::max(restart_left, Size{1});
                } while (false);
            };
            // stage 1's conducting diodes (an event start may have turned one on: x0r is its
            // right limit, and a conductance-form signal is v_D-based in either mode)
            for (Size q = 0; q < rs_bits.size(); ++q) {
                if (!rs_bits[q]) continue;
                // a true inrush: the step starts at an event, this diode turned on in it, or it
                // continues one (a window step that starts off the exact state, left by an
                // unjudged step before, relaxes that error: following it moved three-phase
                // readings away from the exact engine)
                if (!ev && rs_bits0[q] && !chain) continue;
                judge1(true, events::crossing_signal(diodes, q, x0r), events::crossing_signal(diodes, q, rs_x1),
                       events::crossing_signal(diodes, q, x), events::held_tolerance(diodes, q, x));
            }
            // and the closed switches (a bank switched onto another through a resistor, no
            // diode in the loop: the step books 0.283 J of the 0.25 J that was lost).
            // shortcut: measured 2026-12-30, this does NOT fire on that bank (booked / lost
            // stays 1.134, the same rows with the judge off); kept as the place to cure it,
            // docs/known-limitations.md has the numbers.
            if (ev || chain) {
                for (const auto& sw : inrush_sw) {
                    if (!stamped_mask.get(sw.bit)) continue;
                    const auto v = [&](const Vector& y) {
                        return stamping::read_node_voltage(y, sw.from) - stamping::read_node_voltage(y, sw.to);
                    };
                    const Real s2 = v(x);
                    judge1(false, v(x0r), v(rs_x1), s2,
                           Real{1e-8} * (Real{1} + std::abs(stamping::read_node_voltage(x, sw.from)) +
                                         std::abs(stamping::read_node_voltage(x, sw.to))));
                }
            }
        };
        auto run_restart = [&](auto& run_event_iteration, Real t_from, Real h, Real loc, bool ev) {
            const Real h_s = kGamma * h;
            const Real dt_eq = Real{2} * h_s;
            be_commit_h = h_s;
            ln_pre = false;
            if (sx.on) [[unlikely]] sx.begin(t_from, x);
            accumulate_b_extra(t_from + h_s, dt_eq, true);
            if (has_diodes) {   // a piece starts at its cut
                band_x0 = x;
                band_k = k_reached;
            } else if (!inrush_sw.empty()) {
                band_x0 = x;   // inrush_judge's start state (a closed switch, no diode in the run)
            }
            if (has_diodes) diodes.snapshot_on_bits_into(rs_bits0);
            const Size edge_flips = loc < h_s ? decide_edge_mode(t_from + h_s, dt_eq) : 0;
            run_event_iteration(t_from + h_s, dt_eq, true);
            // stage 1 as solved (the mode decide_edge_mode and the settle left),
            // before the probe's solves replace a Newton stage's factor
            if (sx.on) [[unlikely]] {
                sx.stage(0, step::psi_backward_euler_on(dt_eq), t_from + h_s, dt_eq);
            }
            Size iters_1 = iters;
            if (edge_flips > 0) {
                // the decision's flips are the stage's own (the impulse probe's
                // widening, the window), unless the settle ended on the entry
                // bits: a linearization's flip the converged state undid
                diodes.snapshot_on_bits_into(edge_bits);
                iters_1 = !flipped && edge_bits == rs_bits0 ? Size{1} : iters_1 + edge_flips;
            }
            bool breach_1 = flipped;
            if (breach_1 && has_diodes && !last_solved_bits.empty()) {
                diodes.restore_on_bits(last_solved_bits);
            }
            ip_ev = ev;
            const bool impulsive =
                consistent_start(run_event_iteration, t_from, h_s, dt_eq, loc, iters_1, breach_1);
            // a piece too short for its flip's mode (z > −(1 + √2) on it: the kink test
            // reads it as resolved) leaves that mode unsettled for the (sub)step after it,
            // which SDIRK overshoots (the DCM buck at dt = 2 ns: −8.0 V of V(sw) left at
            // the piece's end, R(−21.3) = −0.149 stored 24.47 V on a 24 V buck): that
            // step runs the same test on the same flip's signals, under the piece's own
            // start conditions (no event at its start, stage 1 in the located bits: else a
            // jump or another flip reads as the mode)
            const bool kink_c = !ip_kink && !impulsive && !ev && iters_1 == 1 && !breach_1 &&
                                std::abs(t_from - kink_next_t) <=   // (a + (b − a) need not be b)
                                    Real{16} * std::numeric_limits<Real>::epsilon() * std::abs(kink_next_t) &&
                                rs_bits0 == kink_bits;
            const bool kink = ip_kink || kink_c;
            const auto& kink_b = kink_c ? kink_bits : rl_loc.bits;
            const auto& kink_p = kink_c ? kink_pre : rl_loc.pre;
            if (impulsive && sx.on) [[unlikely]] {
                // the histories moved to x0 + J (the jump's vector series, from
                // the probe's stages) and stage 1 was solved again from there:
                // dJ/dp is not carried
                sx.s.refuse_step(t_from, "restarted from a state its event moved (an "
                                 "impulsive event: the jump of the capacitor "
                                 "voltages / inductor currents read from the "
                                 "restart's probe has no derivative here)");
            }
            if (L) {                // stage 1, for the step's lines
                // an impulsive start moved the histories to x0+: the lines
                // start there (a window integral is the regular part; the
                // jump is the reinit record's)
                if (impulsive && L->v0.size() == history.entries().size()) {
                    const auto& es = history.entries();
                    for (Size k = 0; k < es.size(); ++k) L->v0[k] = es[k].v_prev;
                }
                if (ln_pre && L->v0.size() == ln_v0.size()) L->v0 = ln_v0;
                L->x1 = ln_pre ? ln_x1 : x;
                L->m1 = stamped_mask;
                L->be_kept = false;
                if (hook_step && hooks->wants_stateful_lines()) [[unlikely]] {
                    // stage 1's stateful currents (StepLines::s1): backward Euler of h_s
                    // from the (sub)step start's histories, as the stage solved
                    pwl::stateful_line_currents(hs, L->st_scratch, L->x1, h_s, true, L->s1);
                }
                if (has_diodes) diodes.snapshot_on_bits_into(rs_bits);   // (event_right_limit's too)
                // F-SB-1: the right limit, only where something happens
                // (the caller's event, a probed jump)
                const int rl = event_right_limit(run_event_iteration, t_from, h_s, loc,
                                                 ev, L->rl_x, L->rl_m, L->rl_c);
                L->rl_ok = rl != 0;
                L->rl_left = rl == 2;
            }
            // Item C: an ideal element's jump is taken by stage 1 from x0 (the
            // constraint shares the charge / flux), but stage 2's pseudo-state
            // x0* = x0 + c·(x1 − x0) then carries c·J of it: the stored sample
            // read a jump-current residue (i(V) = +3.83 A for −1 A). The
            // dependent states start stage 2 from x0+ (the row's solve).
            if (!impulsive && ip_struct && ip_jump && !rl_dep_x.empty()) {
                history.snapshot_into(rl_hw);
                for (const auto& [sl, v] : rl_dep_x) rl_hw[sl] = v;
                history.restore(rl_hw);
                if (sx.on) [[unlikely]] {
                    sx.s.refuse_step(t_from, "an ideal element's jump moved the dependent "
                                     "states' histories to x0+ before stage 2 (the "
                                     "row's solve): that move has no derivative here");
                }
            }
            if (!has_diodes && !inrush_sw.empty()) rs_x1 = x;   // inrush_judge's stage 1
            if (has_diodes) {
                rs_x1 = x;
                rs_t1 = t_from + h_s;
                if (!L) diodes.snapshot_on_bits_into(rs_bits);   // (with L: taken above)
                if (!rs_first_valid) {   // the attempt's first stage: from t_prev
                    rs_bits_first = rs_bits;   // (word copy; assign() walks bits)
                    rs_first_valid = true;
                }
                step::snapshot_into(history, hs, rs_hist, rs_hs);   // keeps the capacity
            }
            // F-Z-11: stage 1 changed the mode of a (sub)step that starts at no
            // event (a window step, the step after a sliver): a crossing inside
            // [t_from, t_from + h], located from the start state (the split's)
            const bool s1_flip = split && rs_cut.arm && has_diodes && iters_1 > 1 &&
                                 edge_flips == 0 && !ev && !(rs_trig_t == t_from) &&
                                 !(rs_bits == rs_bits0);
            const bool cycle_1 = mask_cycle;
            constexpr Real c = (Real{1} - kGamma) / kGamma;
            step_ctx = step::BackwardEuler::on_factor(dt_eq).ctx();
            step_ctx.t = t_from + h_s;
            history.extrapolate_previous(x, c);
            hs.extrapolate_previous(x, c);
            accumulate_b_extra(t_from + h, dt_eq, true);
            rs_cut.track = rs_cut.piece1 && has_diodes;
            if (rs_cut.track) {
                rs_cut.moved.assign(rs_bits.size(), false);
                rs_cut.n_tracked = 0;
            }
            try {
                run_event_iteration(t_from + h, dt_eq, true);
            } catch (...) {
                rs_cut.track = false;
                throw;
            }
            rs_cut.track = false;
            const Size iters_2 = iters;
            // A diode stage 1 conducts and stage 2 turns off, with no
            // diode turning on: the overshoot mechanism (`on_to_off`
            // also covers the undo below). A
            // turn-on in stage 2 (e.g. round-off at a zero start,
            // buck CCM at t = 0) keeps the SDIRK stage, unless it
            // undoes stage 1's turn-off of a diode that conducted at
            // the interval start: R(z) < 0 for z < -1/(1-2γ) flips the
            // sign of a stiff residual (a transformer cut by its
            // switch, g_off) and the flip forward-biases the diode
            // again. Kept, the flyback trapped 0.04-0.12 A in its
            // secondary at every switch-off (exact error 0.11, not
            // converging with dt).
            bool on_to_off = false;
            bool kept_be_2 = false;   // F-Z-11: the re-take kept stage 1's mode
            if (has_diodes && iters_2 > 1) {
                diodes.snapshot_on_bits_into(rs_bits2);
                for (Size q = 0; q < rs_bits.size(); ++q) {
                    if (!rs_bits[q] && rs_bits2[q] && !rs_bits0[q]) {
                        on_to_off = false;
                        break;
                    }
                    on_to_off = on_to_off || (rs_bits[q] != rs_bits2[q]);
                }
            }
            // Piece 1's stage-2 iteration is that crossing's round-off only if every
            // bit it moved is one the locator found crossing at the cut: every mask
            // it solved (rs_cut.moved, however many: the count of solves is itself
            // decided at round-off there, F-Z-20) and the end bits. Another bit
            // moved: a real flip inside the piece, taken as in any other stage 2
            // (the overshoot re-take below decides it).
            bool piece1_roundoff = false;
            if (rs_cut.piece1 && has_diodes && iters_2 > 1) {
                // the LCP's site (no solve the settle loop saw): its input and output
                // masks (stage 1's bits, the selected mode's) are the moves, whatever
                // its solve count (the settle tracks every solve: n_tracked == iters_2)
                const bool seen = rs_cut.n_tracked == iters_2;
                piece1_roundoff = (seen || rs_cut.n_tracked == 0) && last_solved_bits.size() == rs_bits.size();
                for (Size q = 0; piece1_roundoff && q < rs_bits.size(); ++q) {
                    const bool moved = rs_bits[q] != rs_bits2[q] || rs_bits[q] != last_solved_bits[q] ||
                                       (seen && rs_cut.moved[q]);
                    piece1_roundoff = !moved || rs_cut.bits[q] != rs_cut.pre[q];
                }
                if (!piece1_roundoff) ++result.restart_piece1_flips_kept;
            }
            // The second piece starts ON the located crossing (v_D = 0 = i_D there): a
            // located diode that its stage 1 turns back on inside the noise band
            // (`events::held_tolerance`, read in stage 1's mode at x1) and its stage 2
            // returns is that crossing's round-off, not an overshoot (F-Z-20: the
            // backward-Euler re-take then kept or refused it on another round-off tie,
            // 1.4e-7 V apart): the SDIRK stage 2, back in the piece's start mode, stands.
            // A re-conduction above the band is real: the re-take decides it as before.
            if (on_to_off && rs_cut.rest && rs_bits2 == rs_bits0 &&
                rs_cut.bits.size() == rs_bits.size()) [[unlikely]] {
                bool tie = true;
                for (Size q = 0; tie && q < rs_bits.size(); ++q) {
                    tie = rs_bits[q] == rs_bits0[q] || rs_cut.bits[q] != rs_cut.pre[q];
                }
                if (tie) {
                    diodes.restore_on_bits(rs_bits);   // stage 1's mode, for its signals
                    for (Size q = 0; tie && q < rs_bits.size(); ++q) {
                        if (rs_bits[q] == rs_bits0[q]) continue;
                        // a stage 1 that ended on a mask cycle solved x1 in the other mode:
                        // a conductance-form signal is v_D-based in either mode, a
                        // branch-form one (its current row) is not, so no tie there
                        tie = !(cycle_1 && diodes.entries()[q].var >= 0) &&
                              std::abs(events::crossing_signal(diodes, q, rs_x1)) <=
                                  events::held_tolerance(diodes, q, rs_x1);
                    }
                    diodes.restore_on_bits(rs_bits2);
                }
                if (tie) on_to_off = false;
            }
            if (piece1_roundoff) {
                // the first piece of a cut step ends AT the located turn-off:
                // its stage 2 stays in stage 1's mode (the locator's trial;
                // the flip is the next piece's start). Any iteration there is
                // that crossing's round-off (v_D = 0 at the piece's end): a
                // flip, or a flip and back (a cycle) — the latter, left as
                // solved, read as an unsettled piece and threw the located cut
                // away (half_bridge_transformer_dc: the uncut step left 15-35 %
                // of the secondary's off-state settling, +3.3e-6 V per kick)
                x = rs_x1;
                diodes.restore_on_bits(rs_bits);
                mask_cycle = cycle_1;   // the discarded flipping pass's cycle is not this solve's
                run_event_iteration(t_from + h, dt_eq, true, true);
                on_to_off = false;
            }
            // B (a stiff piece after a located flip): F-Z-16 integrates a located V_f = 0
            // flip's piece without the probe, but the flip can excite a mode the piece does
            // not resolve (the DCM buck's L·(g_off,S + g_off,D) = 0.094 ns on a 2.03 ns
            // rest: z = −h/τ = −21.6). SDIRK's R(z) = (1 + (1 − 2γ)z)/(1 − γz)² is negative
            // for z < −(1 + √2) (down to −0.207 at z ≈ −8.2): the mode overshoots its
            // equilibrium (V(sw) 26.48 V on a 24 V buck; 7 µA of i_L through 1/(2·g_off)).
            // Read on each flipped diode's crossing signal s from the stages (x0, x1, x2):
            // for one mode d2/d1 = (a − R)/(1 − a), a = 1/(1 − γz), which falls
            // monotonically from 1/γ − 1 = 1 + √2 (z → 0, a smooth signal) to √2 exactly
            // where R(z) = 0. So 0 < d2/d1 < √2 (d1 above the signal's noise) means that
            // signal is carried by a mode SDIRK overshoots: stage 2 is re-taken as backward
            // Euler from x1 (R = 1/((1 − γz)(1 − (1 − γ)z)) ∈ (0, 1): no overshoot of any
            // mode), kept only if it keeps the mode (else the SDIRK stage stands, as solved).
            // A first-order piece once per located flip: the global order stays 2.
            bool kink_be = false;
            Real kink_r = 0;   // that signal's d2/d1
            if (kink && !on_to_off && !piece1_roundoff && iters_2 == 1 && kink_b.size() == rs_bits.size() &&
                kink_p.size() == rs_bits.size()) [[unlikely]] {
                for (Size q = 0; !kink_be && q < rs_bits.size(); ++q) {
                    if (kink_b[q] == kink_p[q]) continue;
                    const Real s0 = events::crossing_signal(diodes, q, band_x0);
                    const Real d1 = events::crossing_signal(diodes, q, rs_x1) - s0;
                    const Real d2 = events::crossing_signal(diodes, q, x) - s0 - d1;
                    kink_be = std::abs(d1) > events::held_tolerance(diodes, q, rs_x1) && d2 * d1 > Real{0} &&
                              std::abs(d2) < std::sqrt(Real{2}) * std::abs(d1);
                    kink_r = d2 / d1;
                }
            }
            // kink_keep_be keeps a re-take only if backward Euler's mode error |R_b − e^z|·‖f‖ is
            // below SDIRK's |R − e^z|·‖f‖ (its misfit only adds): ‖f‖ cancels, so for z > −3.036
            // (d2/d1 > 1.278) the re-take is refused before it is solved. The carried step only:
            // a piece's refusal also decides its carry (the cl_boost_pi split paid 124 there)
            if (kink_be && kink_c) [[unlikely]] {
                const Real u = (Real{1} + std::sqrt(Real{2})) / kink_r - Real{1};
                const Real a = Real{1} / (Real{1} + u);
                const Real ez = std::exp(-u / kGamma);
                kink_be = std::abs(a / (Real{1} + (Real{1} + std::sqrt(Real{2})) * u) - ez) <
                          std::abs((Real{1} - std::sqrt(Real{2}) * u) * a * a - ez);
            }
            if (kink_be) diodes.snapshot_on_bits_into(rs_bits2);   // (stage 2 kept stage 1's bits)
            if (inrush_opt.on && inrush_one_block && rs_sub.arm && !on_to_off && !kink_be && !piece1_roundoff &&
                iters_2 == 1 && !impulsive && !ip_jump && !ln_pre && !sx.on) [[unlikely]] {
                inrush_judge(false, h, ev);
            }
            if (on_to_off || kink_be) {
                // Stage 2 changed the mode. Re-take it as backward
                // Euler from x1 under stage 1's bits; if that keeps
                // stage 1's mode, the change was SDIRK's own overshoot
                // (R(z) < 0 for h ≫ τ) and the backward-Euler step is
                // kept. If backward Euler changes the mode too, the
                // event is real and the SDIRK stage 2 stands: its
                // x0* is accurate when the slopes are continuous
                // (DCM turn-off: −2.4e-4 V at T/50 with backward
                // Euler kept, +2.9e-5 V without).
                ++result.stage2_retries;   // (a kink piece's re-take too: one per piece)
                // a kink piece's SDIRK stage 2, recorded while its factor is resident: the
                // re-take's record replaces it if backward Euler is kept (a stage taken again)
                if (kink_be && sx.on) [[unlikely]] {
                    sx.stage(1, step::psi_sdirk_stage2(dt_eq, c), t_from + h, dt_eq);
                }
                rs_x2 = x;
                const bool flipped_2 = flipped;
                const bool cycle_2 = mask_cycle;
                const auto stamped_2 = stamped_mask;
                rs_solved2 = last_solved_bits;
                auto histories_at_x0 = [&] {
                    step::restore(history, hs, rs_hist, rs_hs);
                };
                x = rs_x1;
                diodes.restore_on_bits(rs_bits);
                histories_at_x0();
                mask_cycle = cycle_1;
                const Real h_b = h - h_s;
                // A re-try that fails (Newton, a singular factor at
                // the new dt) falls back to the SDIRK stage 2, which
                // had already succeeded.
                bool keep_be = false, be_ok = true;
                try {
                    commit_backward_euler(h_s);      // stage 1, as taken
                    accumulate_b_extra(t_from + h, Real{2} * h_b, true);
                    run_event_iteration(t_from + h, Real{2} * h_b, true);
                    diodes.snapshot_on_bits_into(rs_bits_be);
                    keep_be = rs_bits_be == rs_bits;
                    if (kink_be && keep_be) keep_be = kink_keep_be(kink_r);
                } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                    throw;   // a run budget: never swallowed by a retry
                } catch (const std::runtime_error&) {
                    ++result.stage2_retry_failures;
                    be_ok = false;
                }
                // A: the re-take's keep may itself be its error (restart_lined sub-steps)
                if (on_to_off && keep_be && rs_sub.arm && !impulsive && !ip_jump && !ln_pre && !sx.on) [[unlikely]] {
                    substep_judge(run_event_iteration, t_from, h, std::numeric_limits<Real>::quiet_NaN());
                }
                // a real turn-off inside stage 2: located, the caller
                // (restart_lined) cuts the step there; the state below
                // is put back as before either way
                if (on_to_off && !keep_be && be_ok && rs_cut.arm && !impulsive && !ip_jump && !ln_pre &&
                    !sx.on && !s1_flip) {
                    rs_cut.t = restart_cut_at(run_event_iteration, t_from, h);
                    // A: located on trials that may not resolve the mode deciding it
                    if (rs_sub.arm && !std::isnan(rs_cut.t)) [[unlikely]] {
                        substep_judge(run_event_iteration, t_from, h, rs_cut.t);
                    }
                }
                kept_be_2 = keep_be;
                if (inrush_opt.on && inrush_one_block && keep_be && rs_sub.arm && !rs_sub.want && !kink_be && !impulsive &&
                    !ip_jump && !ln_pre && !sx.on) [[unlikely]] {
                    inrush_judge(true, h, ev);
                }
                if (keep_be) {
                    ++(on_to_off ? result.stage2_be_kept : result.restart_monotone_pieces);
                    if (L) L->be_kept = true;
                    be_commit_h = h_b;
                } else {
                    if (kink_be && be_ok) kink_xb = x;   // (the mode correction's reading)
                    // Back to the SDIRK stage 2, bit for bit: the
                    // histories at x0*, recomputed from x0 and x1.
                    histories_at_x0();
                    x = rs_x1;
                    step_ctx = step::BackwardEuler::on_factor(dt_eq).ctx();
                    step_ctx.t = t_from + h_s;
                    history.extrapolate_previous(x, c);
                    hs.extrapolate_previous(x, c);
                    x = rs_x2;
                    diodes.restore_on_bits(rs_bits2);
                    stamped_mask = stamped_2;
                    last_solved_bits = rs_solved2;
                    iters = iters_2;
                    flipped = flipped_2;
                    mask_cycle = cycle_2;
                }
                if (keep_be) iters += iters_2 - 1;
                if (sx.on) [[unlikely]] {
                    if (on_to_off && !keep_be) {
                        sx.s.refuse_step(t_from + h, "an SDIRK step whose second "
                                         "stage changed the diode mode (a "
                                         "commutation not located in time)");
                    }
                    if (!(kink_be && !keep_be)) {   // (a restored SDIRK stage 2: recorded above)
                        // stage 2 as taken: backward Euler of h_b from stage 1
                        step::StagePsi pb{Real{1} / h_b, Real{0}, Real{0}, 1, {}, {}};
                        pb.c_q[0] = Real{1};
                        sx.stage(1, pb, t_from + h, Real{2} * h_b);
                    }
                }
                // not with the sensitivities on: the move has no recorded derivative (the
                // recurrence would refuse the next step, taken from a state it did not produce).
                // Both solves in one mode: a flipped diode's current would not be booked
                if (kink_be && be_ok && rs_bits_be == rs_bits && !sx.on && !nl_refresh_effective && !hs.any() && !cm_rl_init()) [[unlikely]] {
                    if (keep_be) kink_xb = x;
                    kink_correct(kink_r, h_s, h_b, keep_be);
                }
            } else if (sx.on) [[unlikely]] {
                sx.stage(1, step::psi_sdirk_stage2(dt_eq, c), t_from + h, dt_eq);
            }
            // the step after the piece judges what the piece leaves of the mode (kink_c): all
            // of it when the piece was too short, or backward Euler's own lag when it was
            // re-taken (R_b(−5.3) = 0.083: 1.76 V left, overshot to +0.29 V by the next step).
            // Not after a refused re-take: the one-mode fit failed on that signal (two modes,
            // a ring), and its re-take there was refused 61 of 61 times (forward, half-bridge)
            if (ip_kink) [[unlikely]] {   // (a re-run of the piece rewrites it; a discarded cut puts it back)
                kink_next_t = kink_be && !kept_be_2 ? std::numeric_limits<Real>::quiet_NaN() : t_from + h;
                kink_bits = rl_loc.bits;
                ++kink_gen;
                kink_pre = rl_loc.pre;
            }
            // F-Z-11 (the split): every other flip of the (sub)step is located
            // too: stage 1's (above), or a stage-2 change that is not the
            // turn-off the re-take confirms (a turn-on). No cut: the uncut
            // (sub)step is put back as solved.
            const bool s2_flip = split && rs_cut.arm && has_diodes && !s1_flip && !on_to_off &&
                                 iters_2 > 1 && !(rs_bits2 == rs_bits);
            // A stage-1 flip at an event whose state motion the probe carried as a
            // move (flag 2, no jump: a switch-node capacitance charged at a finite
            // rate until the diode clamps it, 0.04-12 ns into a 50 ns step): the move is
            // in no integral and no record (C·Δv of it missing from ∫i_C, put on
            // ∫i_D). Located from the start state like s1_flip, the histories at x0.
            // The edge's mode decision flipping that diode (a nonlinear C_oss, a
            // saturable L) is the same move: uncut, the ramp's ∫v_sw·dt never reached
            // the inductor (−1 E_oss per turn-off in the run balance).
            const bool s1_move = split && rs_cut.arm && has_diodes && !s1_flip && impulsive &&
                                 !ip_jump && iters_1 > 1 && !(rs_bits == rs_bits0);
            if ((s1_flip || s2_flip || s1_move) && std::isnan(rs_cut.t) && (!impulsive || s1_move) &&
                !ip_jump && !ln_pre && !sx.on) {
                rk_x = x;
                rk_b = b_extra;
                step::snapshot_into(history, hs, rk_h, rk_hs);
                diodes.snapshot_on_bits_into(rk_bits);
                rk_lsb = last_solved_bits;
                const auto stamped_k = stamped_mask;
                const Size iters_k = iters;
                const bool flipped_k = flipped, cycle_k = mask_cycle;
                const bool s2_moved = iters_2 > 1 && !(rs_bits2 == rs_bits) && !kept_be_2;
                const bool s1 = s1_flip || s1_move;
                if (s1_move) {   // the trials start from x0, not from the moved x0 + J
                    step::restore(history, hs, rs_cut.h0, rs_cut.hs0);
                    step::snapshot_into(history, hs, rs_hist, rs_hs);
                }
                rs_cut.t = restart_cut_at(run_event_iteration, t_from, h, s1,
                                          s1 && s2_moved ? &rs_bits2 : nullptr);
                if (s1_flip && std::isnan(rs_cut.t) && s2_moved) {   // (s1_move: rs_hist is x0's now)
                    // none from the start: stage 2's own change, as without stage 1's
                    rs_cut.t = restart_cut_at(run_event_iteration, t_from, h);
                }
                {   // the uncut (sub)step as solved, cut or not (restart_lined reads
                    // its settle state before it re-takes the pieces)
                    x = rk_x;
                    b_extra = rk_b;
                    step::restore(history, hs, rk_h, rk_hs);
                    diodes.restore_on_bits(rk_bits);
                    last_solved_bits = rk_lsb;
                    stamped_mask = stamped_k;
                    iters = iters_k;
                    flipped = flipped_k;
                    mask_cycle = cycle_k;
                }
            }
            // A diode flip inside the step is a discontinuity of its
            // own: the window covers this step and the next two.
            if (iters_1 > 1 || iters_2 > 1) {
                restart_left = std::max(restart_left, kRestartSteps - 1);
            }
            iters += iters_1 - 1;
            flipped = flipped || breach_1;
        };
        // run_restart, and the step's line for it (StepLines): at the
        // step start, its right limit; inside the step, the event's left
        // limit (the sub-step that ended at a) and its right limit. The
        // start of the line is 2·w1·X1 + (1 − 2·w1)·X2, w1 the stage-1
        // weight (SDIRK 1 − γ; the backward-Euler re-take γ). A stage 2
        // in another mode than stage 1 (F-4-4) is the same quadrature as
        // two held pieces, each a solved state in its own mode: X1 over
        // w1·h, then X2 (an extra row at a + w1·h, not an event).
        // ev: the (sub)step starts at an event (a trigger at the step
        // start, a scheduled or located split event): its right limit is
        // recorded (F-SB-1); a window step's only after a probed jump.
        auto restart_lined_once = [&](auto& run_event_iteration, Real a, Real h, Real loc, bool ev) {
            rs_piece_a = a;
            const bool inner = a != t_prev_step;
            StepLines& lines = *L;   // restart steps exist under the rule only
            if (lines.owner != t_step) {   // the step's first: no per-step reset
                lines.clear();
                // a sub-stepped step's raised cap lasts that whole step (its first piece
                // comes here too: restart_lined's restore put the owner back)
                if (!rs_sub.in) lines.cap = StepLines::kMax;
                lines.ok = true;
                lines.owner = t_step;
            }
            const Size j = lines.n;
            // F-4-4: the capacitor currents at the line points, for an
            // in-loop recorder only (StepLines::c_*)
            const auto& es = history.entries();
            const bool caps = hook_step && !es.empty();
            const bool st = hook_step && hooks->wants_stateful_lines();   // (StepLines::s_*)
            auto v_cap = [](const Vector& xv, const pwl::HistoryEntry& e) {
                return stamping::read_node_voltage(xv, e.from) -
                       stamping::read_node_voltage(xv, e.to);
            };
            if (inner) {
                if (j < lines.cap) {
                    lines.t[j] = a;
                    lines.left[j] = x;
                    lines.m_left[j] = stamped_mask;
                    lines.right_ok[j] = false;
                    if (lt_newton) [[unlikely]] lines.p_right_ok[j] = false;
                    lines.qc_right[j] = std::numeric_limits<Real>::quiet_NaN();
                    lines.n = j + 1;
                    if (caps) {   // the sub-step that ended at a, committed
                        lines.c_left[j].resize(es.size());
                        for (Size k = 0; k < es.size(); ++k) {
                            lines.c_left[j][k] = lines.end_own ? lines.c_end[k] : es[k].i_prev;
                        }
                    }
                    if (st) [[unlikely]] {   // likewise: the committed histories at x
                        pwl::stateful_line_currents(hs, lines.st_scratch, x, Real{0}, false,
                                                    lines.s_left[j]);
                    }
                } else {
                    lines.ok = false;
                }
            }
            if (caps) {
                lines.v0.resize(es.size());
                for (Size k = 0; k < es.size(); ++k) lines.v0[k] = es[k].v_prev;
            }
            lines.m_a = stamped_mask;   // the mode the (sub)step starts in
            lines.end_own = false;
            const auto mode_in = stamped_mask;
            const bool split_in = split && inner;   // (the split off: the step start, as before)
            if (split_in) mode_ev_x_scratch = x;
            kink_moved = false;
            run_restart(run_event_iteration, a, h, loc, ev);
            if (split_in && !(stamped_mask == mode_in)) {   // a split event changed the mode
                mode_ev_t = a;
                std::swap(mode_ev_x, mode_ev_x_scratch);
            }
            if (inner && j >= lines.cap) return;
            if (inner) {   // the event's right limit (state value)
                lines.held[j] = lines.piece[j] = false;
                lines.rl_right_jump[j] = ip_jump;
                lines.rl_right_ok[j] = lines.rl_ok && !rl_unpub;
                lines.rl_left_right[j] = lines.rl_left;
                if (lines.rl_ok) {
                    if (lines.rl_left) {   // a continuity point: the left
                        lines.rl_right[j] = lines.left[j];
                    } else {
                        std::swap(lines.rl_right[j], lines.rl_x);
                        std::swap(lines.rl_c_right[j], lines.rl_c);
                        std::swap(lines.rl_s_right[j], lines.rl_s);
                    }
                    lines.rl_m_right[j] = lines.rl_m;
                }
            } else {
                lines.rl_start_ok = lines.rl_ok && !rl_unpub;
                lines.rl_start_jump = ip_jump;
                lines.rl_start_left = lines.rl_left;
                if (lines.rl_ok) {
                    std::swap(lines.rl_start, lines.rl_x);
                    std::swap(lines.rl_c_start, lines.rl_c);
                    std::swap(lines.rl_s_start, lines.rl_s);
                    lines.rl_m_start = lines.rl_m;
                }
            }
            // shortcut: after a kept backward-Euler stage 2 (w1 = γ) the
            // start lies between the stages: the quadrature's value, not
            // a state value (the result's right limit is rl_*, F-SB-1)
            const Real w1 = lines.be_kept ? kGamma : Real{1} - kGamma;
            // A device whose stage-1 state is neither side's (off -> on -> off) would
            // read as an on/off pair the loss tracker never books: such a step takes its
            // ends. Not a diode that stage 1 turned on at its round-off (no current through
            // it there: its ON signal within the ON band of events::held_tolerance): it is
            // booked in the sides' state, its stage values kept in the quadrature. The
            // ends missed a kept backward-Euler stage 2's first-order part (2.8e-11 C of a
            // bridge's Cf, its D4 flipping on the floating DC side's round-off)
            bool one_way = lines.m1.size() == lines.m_a.size() && lines.m1.size() == stamped_mask.size();
            for (Size bit = 0; one_way && bit < lines.m1.size(); ++bit) {
                const bool s1 = lines.m1.get(bit);
                if (s1 == lines.m_a.get(bit) || s1 == stamped_mask.get(bit)) continue;
                one_way = false;
                if (!s1) break;   // (off in stage 1 only: a real stop)
                for (const auto& e : diodes.entries()) {
                    if (e.switch_idx != bit) continue;
                    const Real va = stamping::read_node_voltage(lines.x1, e.from);
                    const Real vk = stamping::read_node_voltage(lines.x1, e.to);
                    const Real s = e.var >= 0 ? lines.x1[e.var] : va - vk - e.V_f;
                    const Real band = e.var >= 0
                        ? Real{1e-8} * (Real{1} + std::abs(e.V_f) + std::abs(lines.x1[e.var]))
                        : e.g_off / e.g_on * (Real{1} + std::abs(e.V_th) + std::abs(e.V_f) +
                                              std::abs(e.I_H) / e.g_on + std::abs(va - vk)) +
                              Real{64} * std::numeric_limits<Real>::epsilon() * (std::abs(va) + std::abs(vk));
                    one_way = e.g_on > Real{0} && std::abs(s) <= band;
                    break;
                }
                if (one_way) lines.m1.set(bit, false);
            }
            const bool mixed = !(lines.m1 == stamped_mask);
            const Real t_m = a + w1 * h;
            if (mixed && (!one_way || lines.n >= lines.cap ||
                          !(t_m > a && t_m < a + h))) {
                // shortcut: after an ideal element's jump (ln_pre) these
                // ends read the run's i_prev, which folds the jump in
                // (needs a mixed stage 2 too); upgrade with F-W-1's
                // lines-only stage 2
                return;   // the step's ends
            }
            Vector& dst = inner ? lines.right[j] : lines.x_start;
            if (mixed) {
                dst = lines.x1;
            } else if (kink_moved) [[unlikely]] {   // a mode-corrected end: its own integral
                dst = Real{2} * kink_q - x;
            } else {
                dst = (Real{2} * w1) * lines.x1 + (Real{1} - Real{2} * w1) * x;
            }
            // a Newton device's power there: the same combination of its stage powers
            if (lt_newton) [[unlikely]] {
                if (!mixed) {
                    loss_tracker->newton_powers(lines.x1, x, Real{2} * w1, inner ? lines.p_right[j] : lines.p_start);
                }
                if (inner) {
                    lines.p_right_ok[j] = !mixed;
                } else {
                    lines.p_start_ok = !mixed;
                }
            }
            if (q_stage) [[unlikely]] {   // (StepLines::qc_*: a Newton law reads its stage values)
                const bool comb = !mixed && !kink_moved;
                (inner ? lines.qc_right[j] : lines.qc_start) =
                    comb ? Real{2} * w1 : std::numeric_limits<Real>::quiet_NaN();
                if (comb) (inner ? lines.q1_right[j] : lines.q1_start) = lines.x1;
            }
            const auto& m_dst = mixed ? lines.m1 : stamped_mask;
            if (inner) {
                lines.m_right[j] = m_dst;
                lines.right_ok[j] = true;
            } else {
                lines.m_start = m_dst;
                lines.start = true;
            }
            const Size q = lines.n;   // the held pieces' row
            if (mixed) {
                lines.t[q] = t_m;
                lines.left[q] = lines.x1;
                lines.m_left[q] = lines.m1;
                lines.right[q] = x;
                if (kink_moved) [[unlikely]] {   // X1 over w1·h, then this point to the corrected end
                    lines.right[q] = (Real{2} / (Real{1} - w1)) * (kink_q - w1 * lines.x1) - x;
                }
                lines.m_right[q] = stamped_mask;
                lines.right_ok[q] = true;
                if (lt_newton) [[unlikely]] lines.p_right_ok[q] = false;
                lines.qc_right[q] = std::numeric_limits<Real>::quiet_NaN();
                lines.held[q] = true;   // quadrature only: no inner event
                lines.piece[q] = false;
                lines.n = q + 1;
            }
            if (caps) {
                // the stage currents as the solves enforced them: stage 1
                // backward Euler of γh from v0, stage 2 the commit's
                // (x2 − x0*)/(γh), or (x2 − x1)/h_b after a kept BE re-take
                // (the histories hold x0* / x1 until the commit)
                constexpr Real kC2 = (Real{1} - kGamma) / kGamma;
                std::vector<Real>& c = inner ? lines.c_right[j] : lines.c_start;
                c.resize(es.size());
                if (ln_pre) {   // the (sub)step's end: the lines' stage 2, not i_prev
                    lines.c_end.resize(es.size());
                    for (Size k = 0; k < es.size(); ++k) lines.c_end[k] = es[k].i_prev;
                    lines.end_own = true;
                }
                if (mixed) {
                    lines.c_left[q].resize(es.size());
                    lines.c_right[q].resize(es.size());
                }
                for (Size k = 0; k < es.size(); ++k) {
                    const auto& e = es[k];
                    if (e.kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                    const models::Capacitor::Params cp{e.C_or_L};
                    const Real i1 = models::Capacitor::g_eq(Real{2} * (kGamma * h), cp) *
                                    (v_cap(lines.x1, e) - lines.v0[k]);
                    // ln_pre: stage 2's start from the lines' stage 1 (x0+*)
                    const Real vb = !ln_pre ? e.v_prev
                        : lines.be_kept ? v_cap(lines.x1, e)
                        : lines.v0[k] + kC2 * (v_cap(lines.x1, e) - lines.v0[k]);
                    const Real i2 = models::Capacitor::g_eq(Real{2} * be_commit_h, cp) *
                                    (v_cap(x, e) - vb);
                    if (ln_pre) lines.c_end[k] = i2;
                    if (mixed) {
                        c[k] = lines.c_left[q][k] = i1;
                        lines.c_right[q][k] = i2;
                    } else {
                        c[k] = (Real{2} * w1) * i1 + (Real{1} - Real{2} * w1) * i2;
                    }
                    if (kink_moved) [[unlikely]] {
                        // a mode-corrected end (kink_correct): its current i2 keeps the row's
                        // KCL, not the stages' quadrature; the quadrature's free point takes
                        // the rest, so the trapezoid's charge is C·(v_c − v0) as the state's
                        const Real dq = e.C_or_L * (v_cap(x, e) - lines.v0[k]) / h;
                        if (mixed) {
                            lines.c_right[q][k] = Real{2} * (dq - w1 * i1) / (Real{1} - w1) - i2;
                        } else {
                            c[k] = Real{2} * dq - i2;
                        }
                    }
                }
            }
            if (st) [[unlikely]] {
                // the stateful devices' stage currents, combined as the capacitors':
                // stage 1's (s1, run_restart) and stage 2's, the commit's own
                // (backward Euler of be_commit_h from the histories' base, which
                // they hold until the commit; after an ideal element's jump the
                // run's base, not the lines' x0+*)
                pwl::stateful_line_currents(hs, lines.st_scratch, x, be_commit_h, false, lines.s2);
                std::vector<Real>& sv = inner ? lines.s_right[j] : lines.s_start;
                const Size ns = lines.s2.size();
                sv.resize(ns);
                if (mixed) {
                    lines.s_left[q].resize(ns);
                    lines.s_right[q].resize(ns);
                }
                for (Size k = 0; k < ns; ++k) {
                    const Real i1 = lines.s1[k], i2 = lines.s2[k];
                    if (mixed) {
                        sv[k] = lines.s_left[q][k] = i1;
                        lines.s_right[q][k] = i2;
                    } else {
                        sv[k] = (Real{2} * w1) * i1 + (Real{1} - Real{2} * w1) * i2;
                    }
                }
            }
        };
        // restart_lined_once, cut at a turn-off run_restart located inside
        // its stage 2 (restart_cut_at): back to the (sub)step start, the
        // piece up to the event in the old mode (not armed again), its
        // commit, the new mode's bits, and the rest restarted from the
        // event as a located one (split_step's sequence). The last piece's
        // commit stays the caller's.
        // shortcut: one cut per call (a second turn-off in the rest is
        // SDIRK's stage 2, as before); upgrade if two independent turn-offs
        // inside one step matter
        // A located V_f = 0 turn-off: the rest of the step starts AT the
        // crossing, not with the locator's leftover current (L·i/h of it:
        // 43.8 V on the 24 V DCM buck at split_snap = 0.01; through the OFF
        // law, i/g_off at the right limit). The committed slope v_L/L at the
        // event carries each pinned inductor's current by the τ (|τ| <= snap, the
        // locator's band) at which the ON signal's secant through xo, an
        // old-mode state dto away, is zero. The left row keeps x.
        // shortcut: one τ for the diode with the largest signal; a second
        // turn-off in its own inductive branch keeps its leftover; upgrade if
        // simultaneous series-inductor turn-offs show a residue
        // Every located crossing it does not move keeps its leftover, counted
        // (restart_crossings_unmoved, the first at restart_crossing_unmoved_t).
        auto move_to_crossing = [&](const Vector& x0, const Vector& xo, Real dto,
                                    const std::vector<bool>& pre, const std::vector<bool>& post,
                                    Real t_ev) -> bool {   // true: moved (no fallback, rl_loc.moved)
            auto kept = [&] {
                if (result.restart_crossings_unmoved++ == 0) result.restart_crossing_unmoved_t = t_ev;
                return false;
            };
            if (!rl_movable) return kept();
            const auto& de = diodes.entries();
            // x0 and xo are old-mode solves: each signal is read under its law in
            // the pre bits (the live mask may already hold the post bits)
            auto sig = [&](Size j, const Vector& y) {
                return models::SwitchedDiode::crossing_signal(pre[j], de[j].law_voltage(y, pre[j]),
                                                              de[j].params());
            };
            Size jw = de.size();
            Real sw = 0;
            for (Size j = 0; j < de.size(); ++j) {
                const Real sj = std::abs(sig(j, x0));
                if (pre[j] && !post[j] && sj >= sw) {   // (V_th is the turn-on's)
                    jw = j;
                    sw = sj;
                }
            }
            if (jw == de.size()) return kept();
            const Real s0 = sig(jw, x0);
            const Real tau = dto * s0 / (s0 - sig(jw, xo));
            if (!(std::abs(tau) <= snap)) return kept();   // NaN too
            const auto& he = history.entries();
            history.snapshot_into(rl_hw);
            // The move is the saltation jump τ·(ẏ⁻ − ẏ⁺), not τ·ẏ⁻: at a zero-current
            // turn-off both modes have the same algebraic solution, so every
            // capacitor current is continuous (ẏ⁺ = ẏ⁻ to O(τ)) and an inductor's
            // rate is too, except where the OFF diode pins its current (ẏ⁺ = 0
            // on the post mode's slow manifold). Moving the rest by τ·ẏ⁻ shifts
            // them in time by τ: the forward map's derivative then differs from
            // the sensitivities' by 4e-5 relative (RL with C load, split_snap
            // 1e-2; test_sensitivity_event_audit). A pinned inductor is one the
            // move takes to zero current (|i + Δ| <= |i|/2: the series branch's
            // leftover; an inductor carrying its own current is not).
            // shortcut: the pinned test reads the current's size, not the topology
            // (a series-chain / cutset test at the event); upgrade if one shows. Its
            // two limits: an unpinned inductor whose current is within its own |Δ|
            // (<= |v_L/L|·split_snap·dt) of zero is moved too, by at most that; and a
            // twin's pinned inductor that the other diode's τ does not take halfway
            // to zero keeps its leftover. Such an inductor (not moved, a nonzero
            // current inside its own snap band |v_L/L|·snap, where every located
            // leftover lies) is counted unmoved; an unrelated inductor that happens
            // to sit in that band is counted too (an over-count, never a miss).
            // none pinned (a resistive loop's turn-off) leaves no leftover: not counted
            // The located diode's leftover current at x0 (an ON V_f = 0 diode's
            // g_on·s; a branch-form one's i_s, its g_on is 1). A series inductor's
            // own move is that leftover to O(τ²) (the secant's curvature: 2.5e-10 A
            // of 2.6e-5 A on the half-wave RL at split_snap 0.01, which put the OFF
            // row 0.25 mV forward and the row back ON). When exactly one inductor
            // is pinned and its move agrees with the leftover (within half), it is
            // moved by the leftover itself: KCL then takes it off the diode exactly.
            // An inductor a leakage holds off zero (buck_dcm: S1's g_off holds L1 at
            // 2.4e-5 A while D1's leftover is 8.6e-8 A) fails the |i + Δ| test; when
            // none passes it, the inductor whose move is nearest the leftover (within
            // half) is the pinned one (it used to be neither moved nor counted).
            const Real i_lo = std::abs(de[jw].params().g_on * s0);
            rl_loc.lo = i_lo;
            auto d_of = [&](Size k) { return tau * (rl_hw[2 * k] / he[k].C_or_L); };
            auto at_zero = [&](Size k) {
                return std::abs(rl_hw[2 * k + 1] + d_of(k)) <= Real{0.5} * std::abs(rl_hw[2 * k + 1]);
            };
            auto agrees = [&](Size k) { return std::abs(std::abs(d_of(k)) - i_lo) <= Real{0.5} * i_lo; };
            Size n_pin = 0, k_pin = he.size(), k_lk = he.size();
            Real lk_err = Real{0.5} * i_lo;
            for (Size k = 0; k < he.size(); ++k) {
                if (he[k].kind == pwl::DevicePool::StoredKind::Capacitor) continue;
                if (at_zero(k)) {
                    ++n_pin;
                    k_pin = k;
                } else if (i_lo > Real{0} && std::abs(std::abs(d_of(k)) - i_lo) <= lk_err) {
                    lk_err = std::abs(std::abs(d_of(k)) - i_lo);
                    k_lk = k;
                }
            }
            if (n_pin == 0 && k_lk < he.size()) {
                n_pin = 1;
                k_pin = k_lk;
            }
            const bool exact = n_pin == 1 && agrees(k_pin);
            bool skipped = false;
            for (Size k = 0; k < he.size(); ++k) {
                if (he[k].kind == pwl::DevicePool::StoredKind::Capacitor) continue;
                const Real i = rl_hw[2 * k + 1];
                const Real rate = rl_hw[2 * k] / he[k].C_or_L;
                const Real d = tau * rate;
                if (k == k_pin && n_pin == 1) {
                    rl_hw[2 * k + 1] += exact ? std::copysign(i_lo, d) : d;
                } else if (n_pin > 1 && at_zero(k)) {
                    rl_hw[2 * k + 1] += d;
                } else if (i != Real{0} && std::abs(i) < std::abs(rate) * snap) {
                    skipped = true;
                }
            }
            history.restore(rl_hw);
            if (skipped) kept();   // the event's own diode is moved: still returns true
            return true;
        };
        // A (substep_judge): the (sub)step [a, a + h] again as sub-steps, each a piece of
        // restart_lined (armed: a crossing inside one is located and cut there, as in
        // split_step's pieces), committed in between. Sized from the reading: SDIRK's
        // error on the mode per sub-step of z_s is ln R(z_s) − z_s = c₃z_s³ + O(z_s⁴),
        // c₃ = ((1 − 2γ)³ + 2γ³)/3 = 0.0404 (order 2), so over a span Z = |z|·span/h the
        // mode's computed amplitude is off by c₃·Z·z_s² in the log; that moves the
        // crossing it decides by τ·c₃·Z·z_s² <= c₃·h·z_s², inside the split's snap for
        // z_s <= √(split_snap/c₃). The mode is followed while it can still matter: over
        // Z = min(|z|, ln(|f|/tol)) (below the signal's noise band after that), the
        // rest one piece. Bounded by the dt-retry ladder's own maximum, 2^max_dt_halvings
        // pieces per (sub)step (z_s grows to Z/(that − 1) where the snap would need
        // more); the extra pieces are counted in restart_substeps.
        auto substep_run = [&](auto& lined, auto& rei, Real a, Real h, Real loc, bool ev) PULSIM_STEP_DRIVER {
            constexpr Real g2 = Real{1} - Real{2} * kGamma;
            constexpr Real c3 = (g2 * g2 * g2 + Real{2} * kGamma * kGamma * kGamma) / Real{3};
            constexpr Size kMaxPieceHalvings = 10;
            // at most 2^10 pieces whatever max_dt_halvings asks (the retry ladder keeps its own
            // depth): past 1024 the pieces' lines (4 state rows each) were dropped and the step
            // booked its losses from its ends: a gate-ramp cut lost all 5 J at 11 halvings
            Real n_max = static_cast<Real>(step::HalvingLadder::n_sub(
                std::min(step::HalvingLadder::cap(opts.max_dt_halvings), kMaxPieceHalvings)));
            const bool cap = rs_sub.cap;   // uniform pieces: the piece's share of the cap
            if (cap) n_max = gate_ramp_pieces(a, h, n_max);
            rs_sub.cap = false;
            // a line's error on e^{z_s theta} squared is z_s^2/6 of it: 0.04 % at z_s = 0.05
            // (z_s = 0.1 left the three-phase inrush's p(Dah) 1.0 % high: the diode's current
            // falls faster than the judged mode as it turns off)
            const Real per_z = rs_sub.prod ? Real{20} : std::sqrt(c3 / opts.split_snap);
            rs_sub.prod = false;
            const Real Z = cap ? Real{1} : std::abs(rs_sub.z);
            const Real Ze = cap ? Real{1} : std::min(Z, std::log(std::abs(rs_sub.f) / rs_sub.tol));
            // the rest is one piece: none shorter than piece_min (else the pieces follow it too)
            const bool rest = Ze < Z && h - h * (Ze / Z) >= piece_min;
            const Real h_f = rest ? h * (Ze / Z) : h;   // the part the pieces follow
            // no piece shorter than piece_min (its backward-Euler stage loses the circuit's
            // current resolution, see piece_min): ten bridges at dt 2.5e-8 followed a 0.2 ps
            // mode with 63 pieces of 4.2e-14 s, and the bus blew up to 5e32 V
            const Real n_u = std::min(cap ? n_max
                                          : std::min(n_max - (rest ? Real{1} : Real{0}),
                                                     std::max(Real{1}, std::ceil(Ze * per_z))),
                                      piece_min > Real{0} ? std::floor(h_f / piece_min) : n_max);
            const Size n = n_u >= Real{1} ? static_cast<Size>(n_u) + (rest ? 1 : 0) : 0;
            if (!(Ze > Real{0}) || n < 2) {   // nothing to follow: the (sub)step as before (unarmed)
                rs_sub.in = true;
                try {
                    lined(lined, rei, a, h, loc, ev);
                } catch (...) {
                    rs_sub.in = false;
                    throw;
                }
                rs_sub.in = false;
                return;
            }
            const Real hu = h_f / n_u;
            // The pieces are the step's lines: each piece start a quadrature row (held), a
            // turn-off located in a piece its event row (left limit, right limit) as in any
            // cut step, so the loss tracker books each piece on its own line. A piece adds at
            // most four rows (its start, a cut, each side's mixed-stage held row): the store
            // grows to that for the rest of this step (reset at the next step's first line; a
            // later interval of the step adds its rows after the pieces').
            StepLines& lines = *L;
            {
                // on top of the rows already there: a second sub-stepped interval of the
                // same step must not lower the cap below them (review)
                const Size need = lines.n + StepLines::kMax + Size{4} * n;
                lines.grow(need);
                lines.cap = std::max(lines.cap, need);
            }
            rs_sub.in = true;
            Real ta = a;
            try {
                for (Size k = 0; k < n; ++k) {
                    const bool last = k + 1 == n;
                    const Real hk = last ? (a + h) - ta : hu;
                    const Size j0 = lines.n;
                    rs_sub.inner = k > 0;
                    lined(lined, rei, ta, hk, k == 0 ? loc : kGamma * hk, k == 0 && ev);
                    rs_sub.inner = false;
                    // a sub-step's start is quadrature only, no event row
                    if (k > 0 && j0 < lines.n && j0 < lines.cap && lines.t[j0] == ta)
                        lines.held[j0] = lines.piece[j0] = true;
                    if (!last) commit_backward_euler(be_commit_h);
                    ta += hk;
                }
            } catch (...) {
                rs_sub.in = false;
                throw;
            }
            rs_sub.in = false;
            result.restart_substeps += n - 1;
            if (cap) ++result.restart_gate_ramp_caps;
        };
        auto restart_lined = [&](auto& self, auto& run_event_iteration, Real a, Real h, Real loc, bool ev) -> void {
            // a piece inside a ramp of a Newton device's gate source: the fast mode the gate
            // creates inside it has a rate no probe at its start reads (z = −h/τ with τ going
            // from L·G_on to L·G_off over the ramp): sub-stepped at its share of the cap (gate_ramp_pieces), the fallback
            // when the rate cannot be read (substep_run); at the cap, a τ below γ²·h/n_max is
            // left to its piece (DECISIONS, Newton ramp: the residual measured)
            if (nl_gate && !rs_sub.in && opts.max_dt_halvings > 0 && gate_ramp_at(a, snap, false)) [[unlikely]] {
                rs_sub.cap = true;
                substep_run(self, run_event_iteration, a, h, loc, ev);
                return;
            }
            // the split also cuts at a ramp's end (consistent_start), diodes or not. A
            // ramp ends inside a piece only at a jump of a state's rate there: a device's
            // mode (a PWL diode, a Newton device's region), a b_extra_fn's step, or a
            // source's corner (a pulse / PWM edge's ramp end, a current waveform: only
            // jumps are landed, and a fast mode tracking the ramp ends with it). With none,
            // each piece is one LTI response under constant or smooth forcing (no ramp end):
            // the probe's solves (a factor at 2ε and back) are waste.
            rs_cut.arm = (has_diodes || (split && (nl_refresh_effective || b_extra_fn || has_pulse ||
                                                   has_pwm || has_iwave))) && !sx.on;
            rs_cut.kink = false;
            rs_cut.t = std::numeric_limits<Real>::quiet_NaN();
            lone_j = -1;   // set by this (sub)step's restart_cut_at only
            if (!rs_cut.arm) {
                restart_lined_once(run_event_iteration, a, h, loc, ev);
                return;
            }
            StepLines& lines = *L;
            rs_cut.x0 = x;
            step::snapshot_into(history, hs, rs_cut.h0, rs_cut.hs0);
            diodes.snapshot_on_bits_into(rs_cut.b0);
            rs_cut.lsb0 = last_solved_bits;
            const bool cycle0 = mask_cycle, known0 = stamped_known, flipped0 = flipped;
            const auto mask0 = stamped_mask;
            const Size ip0 = impulse_pending.size(), fb0 = result.n_right_limit_fallbacks;
            const Size lt0 = result.n_right_limit_late, ltf0 = result.n_right_limit_late_failed;
            const Size rls0 = result.n_right_limit_solved;
            const Size cu0 = result.restart_crossings_unmoved;
            const Real cut0 = result.restart_crossing_unmoved_t;
            const Size ij0 = ideal_pending.size();
            const Real erl0 = event_rl_t;
            const Real mev0 = mode_ev_t;
            Vector mevx0;
            if (!std::isnan(mev0)) mevx0 = mode_ev_x;
            const Real rlt0 = rl_loc.t;   // the rule alone: only its time is put back
            // the split: the whole record (the cut overwrites at_b / off / pure / bits /
            // moved; an uncut re-take judged at a against them counted a spurious
            // fallback and lost consistent_start's "nothing can jump" skip). The rule
            // alone writes those fields only here, read at td only: unchanged
            if (split) rl_loc0 = rl_loc;
            const Real knt0 = kink_next_t;
            const Size kg0 = kink_gen;
            const Real lka0 = loc_keep_a, lkb0 = loc_keep_b;   // a discarded cut's interval goes too
            const Real owner0 = lines.owner;
            const Size n0 = lines.n;
            const bool eo0 = lines.end_own, st0 = lines.start, ok0 = lines.ok;
            const bool rso0 = lines.rl_start_ok, rsj0 = lines.rl_start_jump;
            const Size bek0 = result.stage2_be_kept;
            rs_sub.want = rs_sub.prod = false;
            rs_sub.z = 0;
            rs_sub.arm = split && !rs_sub.in && opts.max_dt_halvings > 0;
            try {
                restart_lined_once(run_event_iteration, a, h, loc, ev);
            } catch (...) {
                rs_cut.arm = false;   // the dt-retry ladder calls run_restart unarmed
                rs_sub.arm = false;
                rs_sub.want = rs_sub.prod = false;
                throw;
            }
            rs_cut.arm = false;
            rs_sub.arm = false;
            if (std::isnan(rs_cut.t) && !rs_sub.want) return;
            const Real td = rs_cut.t;
            const auto post = rs_cut.bits;
            const bool vf0 = rs_cut.vf0;
            const bool unsettled_uncut = mask_cycle || flipped;
            // the counters keep the uncut pass's work (the pieces add theirs)
            const Size s2r = result.stage2_retries, s2k = result.stage2_be_kept,
                       s2f = result.stage2_retry_failures, s2m = result.restart_monotone_pieces,
                       p1k = result.restart_piece1_flips_kept;
            auto restore0 = [&]() {
                flipped = flipped0;
                x = rs_cut.x0;
                step::restore(history, hs, rs_cut.h0, rs_cut.hs0);
                diodes.restore_on_bits(rs_cut.b0);
                last_solved_bits = rs_cut.lsb0;
                mask_cycle = cycle0;
                stamped_known = known0;
                stamped_mask = mask0;
                impulse_pending.resize(ip0);
                ideal_pending.resize(ij0);
                result.n_right_limit_fallbacks = fb0;
                result.n_right_limit_late = lt0;
                result.n_right_limit_late_failed = ltf0;
                result.n_right_limit_solved = rls0;
                result.restart_crossings_unmoved = cu0;
                result.restart_crossing_unmoved_t = cut0;
                event_rl_t = erl0;
                mode_ev_t = mev0;
                if (!std::isnan(mev0)) mode_ev_x = mevx0;
                if (split) {
                    rl_loc = rl_loc0;
                    // the cut's piece rewrote the bits: that carry is lost, not misapplied
                    kink_next_t = kink_gen == kg0 ? knt0 : std::numeric_limits<Real>::quiet_NaN();
                } else {
                    rl_loc.t = rlt0;
                }
                loc_keep_a = lka0;
                loc_keep_b = lkb0;
                lines.owner = owner0;
                lines.n = n0;
                lines.end_own = eo0;
                lines.start = st0;
                lines.ok = ok0;
                lines.rl_start_ok = rso0;
                lines.rl_start_jump = rsj0;
            };
            restore0();
            if (rs_sub.want) [[unlikely]] {   // A: sub-stepped instead (no cut, no kept re-take)
                result.stage2_be_kept = bek0;
                substep_run(self, run_event_iteration, a, h, loc, ev);
                return;
            }
            rs_cut.piece1 = true;
            try {
                restart_lined_once(run_event_iteration, a, td - a, loc, ev);
            } catch (...) {
                rs_cut.piece1 = false;
                throw;
            }
            rs_cut.piece1 = false;
            const bool flipped_1 = flipped;
            // a located lone turn-on on a floating island (restart_cut_at): the cut row's
            // common mode, one exact step of the island's OFF-diode KCL (split_step's)
            if (split && lone_j >= 0 && lone_cut(rs_cut.pre, post)) [[unlikely]] lone_island_kcl(rs_cut.pre);
            commit_backward_euler(be_commit_h);
            // the split: the located bits flip at the cut (the locator's record,
            // rs_cut.pre -> post); every other diode keeps piece 1's bit (a real
            // flip inside it, restart_piece1_flips_kept, is the state's)
            auto post_run = post;
            bool moved_cut = false;
            if (split) {   // (the rule alone: unchanged)
                // the secant's second point: piece 1's own stage-1 state (rs_x1 at
                // rs_t1, in piece 1's mode, after the start's event) when it holds every
                // located turn-off ON. The piece's START state rs_cut.x0 is the left-limit
                // solve of the mode before that start's event (a gate edge, a split, an
                // at-a / at-b move): its "ON signal" of a diode the edge turned on is
                // g_off·v (branch form: 0.012 A/s for -8.6e3 A/s, a turn-off left
                // unmoved by 4.6e-8 s). The start state stays the fallback (the |τ| <=
                // snap check bounds it: counted unmoved, never moved beyond the snap)
                // A located turn-off piece 1 already solved OFF (its stage 2 decided it;
                // rs_cut.live) carries the OFF law's g_off·v at x: no leftover, and its
                // ON-law signal read there is no current (2.3e-6 V conductance). The move
                // reads only the located turn-offs still ON (rs_cut.on); with none there
                // is no move and no count, and the row re-decides without held_off
                // (rl_loc.moved false: rl_loc.lo would be an earlier crossing's).
                diodes.snapshot_on_bits_into(rs_cut.live);
                if (vf0 && rs_cut.off) {
                    rs_cut.on = rs_cut.pre;
                    bool own = a < rs_t1 && rs_t1 < td, any = false;
                    for (Size j = 0; j < post.size(); ++j) {
                        if (!rs_cut.pre[j] || post[j]) continue;
                        rs_cut.on[j] = rs_cut.live[j];
                        if (!rs_cut.live[j]) continue;
                        any = true;
                        own = own && rs_bits[j];
                    }
                    if (any) {
                        moved_cut = own ? move_to_crossing(x, rs_x1, rs_t1 - td, rs_cut.on, post, td)
                                        : move_to_crossing(x, rs_cut.x0, a - td, rs_cut.on, post, td);
                    }
                }
                for (Size j = 0; j < post_run.size(); ++j) {
                    if (post[j] == rs_cut.pre[j]) post_run[j] = rs_cut.live[j];
                }
            }
            diodes.restore_on_bits(post_run);
            // the event's right limit: a located turn-off (split_step's rl_loc)
            rl_loc.t = td;
            loc_keep_a = td;
            loc_keep_b = a + h;
            rl_loc.at_b = false;
            rl_loc.late = false;   // located inside the stage (restart_cut_at)
            rl_loc.off = rs_cut.off;
            rl_loc.vf0 = vf0;
            rl_loc.pure = vf0;
            rl_loc.bits = post_run;
            rl_loc.pre = rs_cut.pre;
            rl_loc.moved = moved_cut;
            // a ramp's end: θ's error (the log-law drop slows the last of a
            // diode's current: ll15 leaves ~1e-3 of it) is piece B's location
            // error, |s_A − s_rest|/|r|, held below what its probe resolves (γ²·h_B, the
            // threshold above): else piece B's probe judges the rest (as before)
            Real loc_b = snap;
            if (rs_cut.kink) {
                const auto& e = history.entries()[rs_cut.kink_k];
                const Real s_a = e.kind == pwl::DevicePool::StoredKind::Capacitor
                    ? stamping::read_node_voltage(x, e.from) - stamping::read_node_voltage(x, e.to)
                    : x[e.inductor_branch_var_id];
                const Real dl = std::abs((s_a - rs_cut.kink_s) / rs_cut.kink_r);
                if (dl < kGamma * kGamma * ((a + h) - td)) loc_b = std::max(snap, dl);
            }
            rs_cut.rest = true;
            try {
                restart_lined_once(run_event_iteration, td, (a + h) - td, loc_b, true);
            } catch (...) {
                rs_cut.rest = false;
                throw;
            }
            rs_cut.rest = false;
            flipped = flipped || flipped_1;
            const bool uncut = (mask_cycle || flipped) && !unsettled_uncut;
            if (!uncut) ++result.n_restart_cuts;   // counted once the cut is kept (a throw keeps none)
            if (!uncut && split) {   // the located flips, at the cut (split_step's records)
                const auto ents = diodes.entries();
                for (Size j = 0; j < ents.size(); ++j) {
                    if (post[j] == rs_cut.pre[j]) continue;
                    // only a net flip of the step that piece 2 kept: a cut back to the
                    // step-start mode (on in stage 1, located off) or a flip piece 2
                    // reverted would be an unpaired record (cl_boost_pi: 36 offs with
                    // no on) and a phantom sensitivity jump; the step end decides those
                    // shortcut: the short pulse inside the step goes unrecorded (as before
                    // F-Z-11); record both edges if a consumer needs it
                    if (post[j] == rs_cut.b0[j] || ents[j].is_on != post[j]) continue;
                    split_events.push_back(CommutationEvent{
                        .t_estimated = td, .branch_id = ents[j].branch_id, .new_state = post[j]});
                }
            }
            if (uncut) {
                // a piece left the diode mode unsettled where the whole step
                // settled (the three-phase rectifier's mask cycle at 2.55 ms):
                // the uncut step stands
                restore0();
                restart_lined_once(run_event_iteration, a, h, loc, ev);
                result.stage2_retries = s2r;   // the same pass again: counted once
                result.stage2_be_kept = s2k;
                result.stage2_retry_failures = s2f;
                result.restart_monotone_pieces = s2m;
                result.restart_piece1_flips_kept = p1k;   // a discarded cut's piece counts nothing
            }
        };

        auto step_take = [&]() PULSIM_STEP_PHASE {
            const Real t = t_step;
            const Real t_prev = t_prev_step;
            // Accumulate b_extra into the reused buffer (audit #6), in the
            // same left-to-right order as before so the result is
            // bit-identical: history, then the optional user fn, then only the
            // built-in source kinds the circuit contains. A null user fn and
            // absent source kinds contribute (and cost) nothing instead of
            // allocating + adding a zero vector every step. (Below, once
            // the step is known not to restart: a restart step evaluates
            // its sources at its own stage times only.)

            // 3. Event-iteration loop. Solve, update diode state,
            //    re-solve if any diode flipped. Stop when stable
            //    or max_iters hit.
            //
            // If `nl_refresh` was supplied, the inner solve uses
            // Newton (with the trap-companion `b_extra`); else
            // it's the cached linear solve.
            iters = 0;
            flipped = false;
            mask_cycle = false;
            // Full mask copies (Phase 1: masks can exceed 64 bits; a
            // copy is 2 inline words for <=128 switches — still no
            // heap in the loop).
            masks_seen.reset();

            // add-newton-roundoff-acceptance: a dynamic-path Newton
            // solve that exhausts its budget at row roundoff is
            // accepted and counted (DC and static paths: never).
            // One object for the run: its counters are the run budget.
            pwl::NewtonRoundoffAcceptance& newton_roundoff = newton_roundoff_run;
            auto note_roundoff = [&]() {
                if (!newton_roundoff.accepted) return;
                ++result.newton_roundoff_accepts;
                if (newton_roundoff.omega
                    >= result.newton_roundoff_omega_max) {
                    result.newton_roundoff_omega_max = newton_roundoff.omega;
                    result.newton_roundoff_row = newton_roundoff.row;
                }
            };

            // One step of `for_dt` ending at `at_t`: solve, let the
            // PWL diodes re-decide from the result, re-solve until
            // they agree. Factored out so the dt-retry path below can
            // run exactly the same iteration at a smaller step
            // (v2.0 Phase 2, B.4) — the nominal `for_dt == opts.dt`
            // call still takes the cached factorization and is
            // bit-identical to before.
            // `single`: one solve under the current bits, no re-decision
            // (sub-step 1 of a diode split, whose bits are the pre-event
            // ones by construction).
            // The linear solve of a site under `mask` (the loop's own branches).
            auto mode_solve = [&](const topology::SwitchStateMask& mask,
                                  Real for_dt, bool be, Vector& out) {
                if (restart_rule && (for_dt == restart_dt || be)) {
                    const auto m0 = cache.metrics();
                    cache.solve_at(mask, for_dt, b_extra, out);   // solve-point
                    const auto m1 = cache.metrics();
                    restart_factorizations += static_cast<Size>(
                        (m1.event_builds - m0.event_builds) +
                        (m1.event_refactors - m0.event_refactors));
                } else if (for_dt == opts.dt && for_dt == cache.dt()) {
                    cache.solve_segment(nominal_segment(mask), b_extra, out);   // solve-point
                } else {
                    cache.solve_at(mask, for_dt, b_extra, out);   // solve-point
                }
            };

            auto run_event_iteration = [&](Real at_t, Real for_dt,
                                           bool backward_euler = false,
                                           bool single = false) {
            // an earlier stage's cycle of this outer step: not this site's breach
            const bool cycle_in = mask_cycle;
            // Phase 4 C.1 — EVERY solve tells the nonlinear
            // refresh which step it is taking. This is the single
            // point all of them pass through, including the
            // dt-retry sub-steps and the commutation split, so a
            // Coss always stamps 2C(v)/h with the h actually being
            // used. (The saturable inductor reads the same
            // variable but was written when it never moved; it
            // still refuses a variable step for the OTHER reason,
            // no rollback of its flux.)
            // A restart stage advances for_dt/2 (= γh) on the factor of
            // for_dt (= 2γh); the devices are told the interval and the rule.
            step_ctx = backward_euler ? step::BackwardEuler::on_factor(for_dt).ctx()
                                      : step::Trapezoidal::stage(for_dt).ctx();
            step_ctx.t = at_t;   // the external devices' ctx->t
            iters = 0;
            flipped = false;
            // NOT reset: a mask cycle in ANY sub-step of a retry is a
            // breach of the whole outer step. Clearing it here would
            // let every sub-step but the last vanish from
            // `event_iteration_breaches` — and would let
            // `strict_event_iterations` be violated in silence, which
            // is the opposite of what that flag is for.
            masks_seen.reset();
            // Diode on-bits consistent with the most recent solve
            // (captured BEFORE update_from_state advances them) —
            // restored on breach so x and the diode state agree
            // (adversarial-review finding P0-R1).
            last_solved_bits.clear();
            loop_released.clear();
            // add-complementarity-mode-selection: every non-single linear
            // site is a decision site of the selector.
            const bool mode_site = mode_ports.has_value() && !single &&
                                   !nl_refresh_effective;
            if (mode_site) mode_begin();
            if (mode_site && opts.mode_selection == 2) {
                const topology::SwitchStateMask gates =
                    gate_at(restart_rule ? gate_t : at_t);
                auto solve = [&](const topology::SwitchStateMask& m, Vector& out) {
                    // the settle's structural pass before a mode's solve: a
                    // floating node / source loop is refused by its name, not
                    // as a singular factor (F-4-1: one classification)
                    if (structure.active()) {
                        (void)structure.check(m, for_dt > Real{0});
                        result.mode_structure_checks = structure.checks_run();
                    }
                    mode_solve(m, for_dt, backward_euler, out);
                };
                if (capture_first) {
                    // the diode split locates the old mode's crossing on its
                    // own solve, as the settle's first round gives it
                    mask_first = combine_masks(gates, diodes.current_diode_mask(),
                                               diode_owned);
                    solve(mask_first, x_first);
                }
                const bool changed = mode_lcp_site(
                    at_t, mode_kind(for_dt, backward_euler), gates, for_dt,
                    backward_euler, b_extra, solve, capture_first ? &x_first : nullptr);
                // A changed mode re-arms the restart exactly as a settle
                // flip does (callers read iters > 1).
                iters = changed ? 2 : 1;
                flipped = false;
                return;
            }
            // The settle loop stays a do-while here: events::settle (or a
            // counted variant) in this loop cost 1.0-1.8 % instructions per
            // step (add-unified-event-queue DECISIONS 15).
            do {
                auto mask = gate_at(restart_rule ? gate_t : at_t);
                if (has_diodes) {
                    mask = diodes.combine(mask);
                }
                bool released = false;
                while (structure.active() && check_mode(mask, true, at_t)) {
                    released = true;
                    mask = diodes.combine(gate_at(restart_rule ? gate_t : at_t));
                }
                // A release back onto a mask already solved this step is the
                // loop forward-biasing the diode: refuse rather than let the
                // cycle detector turn it into a breach (review H1).
                if (released && !nl_refresh_effective && masks_seen.seen(mask)) {
                    const Index d = loop_released.back();
                    throw UnsupportedError(
                        "pwl", "ideal_voltage_loop",
                        std::string(graph.branch_name(d)), "Diode",
                        std::format(
                            "engine 'pwl': at t = {} the ideal diode '{}' (R_on "
                            "= 0) closes a loop of voltage sources and closed "
                            "ideal elements (loop: {}) that forward-biases it "
                            "(turned OFF, it turned back ON): its current is "
                            "undefined. Give it R_on > 0.",
                            at_t, graph.branch_name(d), loop_last));
                }
                // Phase-0 fix #9: a repeated mask within one step's
                // event iteration is a CYCLE (mask A -> B -> A ...,
                // the un-hysteresed diode pair around a resonant
                // node) — but ONLY on the linear path, where
                // cache.solve is a deterministic, memoryless
                // function of the mask, making the repeat a proof
                // of non-convergence. The Newton path warm-starts
                // from the current x, so revisiting a mask from a
                // different iterate can legitimately converge
                // (adversarial-review finding P0-R3); there the
                // iteration budget alone bounds the cost.
                // A cycle of THIS call (`masks_seen` is reset per call):
                // `mask_cycle` stays set from an earlier stage or sub-step
                // of the outer step, and breaking on it skipped this
                // stage's solve (x stayed at the earlier stage's time,
                // committed as this one).
                if (!nl_refresh_effective && masks_seen.repeat(mask)) {
                    mask_cycle = true;
                    note_real_cycle();
                    break;
                }
                // The solve point of the event iteration (refactor-unified-
                // transient-stepper group 2, DECISIONS 22): x under `mask`.
                // Written out here, not as a dispatch lambda: the captured
                // closure cost ~1 % instructions per step (DECISIONS 22a).
                if (nl_refresh_effective) {
                    // Newton, warm-started from x, on the nominal segment or
                    // (off-nominal dt) a companion assembled for this step —
                    // no factorization is wasted: Newton refactorizes
                    // J_lin + J_nl every iteration, the segment only carries
                    // J and b.
                    const pwl::PwlSegment* nl_seg = &retry_seg;
                    if (for_dt == opts.dt && !newton_only_rows) {
                        nl_seg = &nominal_segment(mask);
                    } else {
                        pwl::assemble_segment(
                            graph, pool, mask, for_dt,
                            retry_seg.J, retry_seg.b_constant);
                        sparse::compress_in_place(retry_seg.J);
                        retry_seg.state_size = state_size;
                    }
                    sens_J_lin = &nl_seg->J;
                    x = pwl::solve_with_newton_b_extra(   // solve-point
                        *nl_seg, nl_refresh_effective, graph, pool,
                        /*x_init=*/x, b_extra,
                        opts.max_newton_iterations,
                        opts.tol_newton_dx,
                        opts.tol_newton_res,
                        opts.enable_newton_line_search,
                        opts.enable_newton_lm,
                        &newton_ws, &newton_roundoff);
                    note_roundoff();
                } else {
                    // `solve_at` delegates to `solve` bit-identically
                    // when the dt matches, so the nominal path costs
                    // nothing extra.
                    // Every restart stage counts, the split's sub-interval
                    // stages (dt_eq = 2γ·h_sub) included (review L8b).
                    if (restart_rule && (for_dt == restart_dt || backward_euler)) {
                        const auto m0 = cache.metrics();
                        cache.solve_at(mask, for_dt, b_extra, x);   // solve-point
                        const auto m1 = cache.metrics();
                        restart_factorizations += static_cast<Size>(
                            (m1.event_builds - m0.event_builds) +
                            (m1.event_refactors - m0.event_refactors));
                    } else if (for_dt == opts.dt && for_dt == cache.dt()) {
                        // == solve_at's delegation to solve(mask, …)
                        cache.solve_segment(nominal_segment(mask), b_extra, x);   // solve-point
                    } else {
                        cache.solve_at(mask, for_dt, b_extra, x);   // solve-point
                    }
                }
                // The mask x was just solved under — what the
                // stored sample records (a mask cycle breaks out
                // BEFORE re-solving, so this stays the last solve).
                stamped_mask = mask;
                stamped_known = true;
                if (split && float_islands != 0 && !nl_refresh_effective) [[unlikely]] solve_island_kcl();
                if (capture_first && iters == 0) {
                    x_first = x;
                    mask_first = mask;
                }
                if (has_diodes) {
                    diodes.snapshot_on_bits_into(last_solved_bits);
                    if (rs_cut.track) [[unlikely]] {
                        ++rs_cut.n_tracked;
                        for (Size q = 0; q < rs_bits.size(); ++q)
                            if (last_solved_bits[q] != rs_bits[q]) rs_cut.moved[q] = true;
                    }
                }
                // Under the rule, an ON branch-form diode whose current is inside the noise
                // band (held_tolerance) both here and at the start of the solved interval (the
                // step's, or a restart piece's at its cut) holds: the step moved
                // it by less than the band, so its sign is round-off, not a crossing (a
                // floating bridge rail held at ±1e-12 A decided extra cuts, mask cycles and
                // the BE re-take on that sign: 4.55e-5 V over a last-bit sweep). A current
                // that entered the band from outside it crossed with a slope the step
                // resolves (a sine zero on a grid point, 0.03 A one step earlier): not held.
                // Inside a cut's pieces piece 1 ends and piece 2 starts on the located
                // crossing, whose flips the cut books (its post bits): there every ON diode
                // in the band holds (the pair at -3e-11 A at piece 1's end, the rail
                // holder after it). shortcut: the band is held_tolerance's (about 1e-8 A),
                // so a crossing that moves less than that per step, or an unrelated zero
                // landing within it at a piece's solve or a dt-retry sub-step (the reference is
                // the step's start there), holds until it leaves the band; the reverse
                // current stays inside the band. Upgrade with the cut state as reference.
                flipped = !single && has_diodes && events::redecide(diodes, x);
                if (flipped && restart_rule) [[unlikely]] flipped = band_hold();
                ++iters;
            } while (flipped && iters < max_iters);
            if (mode_site) {
                const topology::SwitchStateMask gates =
                    gate_at(restart_rule ? gate_t : at_t);
                if (opts.mode_selection == 1) {
                    mode_shadow_site(at_t, mode_kind(for_dt, backward_euler), gates,
                                     for_dt, backward_euler, b_extra, iters, mask_cycle);
                }
                if (result.mode_guard.enabled) {
                    ++result.mode_guard.checks;
                    const bool breach = flipped || (mask_cycle && !cycle_in);
                    if (breach) ++result.mode_guard.settle_caps;
                    if (mask_cycle && !cycle_in) ++result.mode_guard.lcp.mask_cycles;
                    result.mode_guard.lcp.settle_rounds_total += iters;
                    if (breach &&
                        mode_guard_site(at_t, gates, for_dt, backward_euler, b_extra,
                                        [&](const topology::SwitchStateMask& m, Vector& out) {
                                            mode_solve(m, for_dt, backward_euler, out);
                                        })) {
                        flipped = false;
                        mask_cycle = cycle_in;   // an earlier stage's breach stays recorded
                    }
                }
            }
            };  // run_event_iteration

            // --- The nominal attempt, then local step reduction ---
            //
            // A failed step used to end the run and discard
            // everything computed before it. A smaller step is the
            // standard answer and a genuinely DIFFERENT problem: the
            // trapezoidal companion's 2C/dt grows as dt shrinks,
            // which both improves the Jacobian's diagonal dominance
            // and puts the previous state closer to the answer. (A
            // retry that re-ran the identical computation would be
            // the dead-rung defect Phase 2 B.2 removed from the DC
            // cascade — this one is not that.)
            // dt of the FINAL solve of this outer step, fed to the
            // deferred trap-history commit below. opts.dt on the
            // normal path; dt2 when sub-step correction splits the
            // step; the retry's sub_dt when a step had to be
            // re-taken. Also distinguishes the corrected path — no
            // separate flag is needed.
            committed_dt = opts.dt;
            step_retried = false;
            mask_cycle = false;    // per OUTER step, not per sub-step
            // a gated device's record compares with the last OUTER step's
            // stamp: restart stages and split sub-steps re-stamp in between
            if (diodes.num_gated() > 0) gated_prev_stamp = stamped_mask;
            if (has_ideal_diode) {
                ideal_prev_stamp = stamped_mask;
                ideal_prev_known = stamped_known;
            }

            // ---- discontinuity restart (add-discontinuity-restart-rule)
            // Triggers: an unknown previous stamp, a mask that differs
            // from the last committed one, a source jump in [t_prev, t),
            // a declared b_extra_fn jump. (The first step and diode
            // flips arm the window where they happen.)
            // Each trigger (re-)arms the window; a restart step consumes
            // one of it.
            // With the split a built-in source jump inside the step is an
            // event of its own; only one taken at t_prev (within snap
            // either side) restarts the step.
            // a gate edge at the step start (stamps its forced flips there):
            // the gate bits changed, the diode bits read as committed
            edge_restart_step =
                restart_rule && stamped_known && has_ideal_diode &&
                !(mask_pre == combine_masks(stamped_mask, diodes.current_diode_mask(),
                                            diode_owned));
            rs_first_valid = false;
            if (restart_rule &&
                (!stamped_known || !(mask_pre == stamped_mask) ||
                 (has_jump_sources &&
                  (split ? (has_ramps ? sources::source_jump_near<true>(pool, graph, t_prev, snap_piece)
                                      : sources::source_jump_near(pool, graph, t_prev, snap_piece))
                         : sources::source_jump_in(pool, graph, t_prev, t))) ||
                 (has_b_jumps &&
                  (split ? b_jump_after(t_prev - snap_piece) < t_prev + snap_piece
                         : b_jump_after(t_prev - left_by) < t - left_by)))) {
                restart_left = kRestartSteps;
                rs_trig_t = t_prev;
                // t = 0: a probed jump only; a resume seam is an event (D7)
                rs_trig_ev = stamped_known && (t_prev != opts.t_start || resume_snap != nullptr);
                // the split: a pulse ramp's corner alone is no time event (the state and the
                // sources are continuous there)
                if (has_ramps && rs_trig_ev && mask_pre == stamped_mask &&
                    !sources::source_jump_near(pool, graph, t_prev, snap_piece) &&
                    !(has_b_jumps && b_jump_after(t_prev - snap_piece) < t_prev + snap_piece)) {
                    rs_trig_ev = false;
                }
                rs_trig_dio = stamped_known && !has_jump_sources && !has_b_jumps &&
                              combine_masks(mask_pre, stamped_mask, diode_owned_ungated) == stamped_mask;
                // without the split a built-in source / b_extra jump inside
                // the step is solved from t_prev: δt_loc is its offset
                // (a stage reads it only up to t_prev + γh)
                rs_trig_loc = 0;
                if (!split) {
                    Real tj = t;
                    if (has_jump_sources) {
                        tj = std::min(tj, jump_after(jump_src, t_prev - left_by));
                    }
                    if (has_b_jumps) tj = std::min(tj, b_jump_after(t_prev - left_by));
                    if (tj < t) {
                        rs_trig_loc = std::clamp(tj - t_prev, Real{0}, kGamma * opts.dt);
                    }
                }
            }
            restart = restart_left > 0;
            if (restart) --restart_left;
            // The final solve of this step was a restart stage, so the
            // deferred commit below is a backward-Euler one (at γh).
            committed_be = false;
            be_commit_h = kGamma * opts.dt;   // set by run_restart
            if (lt) lt->trap_piece(Real{0});   // no trapezoidal piece yet
            // (A split step accumulates per sub-interval: no discarded
            // b_extra_fn call at (t, dt).)
            if (!restart && n_ev == 0) {
                accumulate_b_extra(t, opts.dt);
            }
            try {
                if (split) {
                    // a discarded attempt's unmoved crossings (counted under the split
                    // only) are rolled back with it below, as a discarded cut's are
                    cu_try = result.restart_crossings_unmoved;
                    cut_try = result.restart_crossing_unmoved_t;
                    // ---- add-fixed-step-event-splitting (design D1, D3, D4) ----
                    // The step as sub-intervals between the located events: the
                    // first one trapezoidal (or an SDIRK step when the step
                    // restarts), every later one an SDIRK step from its event. A
                    // diode crossing inside the first, trapezoidal interval is
                    // located from its first solve (pre-event bits) and split at
                    // too. Intermediate commits are inline; the last is the
                    // caller's (deferred past the freeze guard). Any split arms
                    // the window for the next two grid steps explicitly: their
                    // masks equal the post-event one, so no trigger would.
                    auto commit_trap = [&](Real h) {
                        step::commit(history, hs, x, h, pwl::TrBdf2Stage::Trapezoidal);
                    };
                    auto split_step = [&]() {
                        split_events.clear();
                        bool any_split = false;
                        bool breach = false;
                        Real a = t_prev;
                        for (Size i = 0; i <= n_ev; ++i) {
                            const bool last = i == n_ev;
                            const Real b = last ? t : ev_t[i];
                            // The whole step keeps opts.dt exactly (t - t_prev
                            // is not, in floating point): the nominal factor.
                            Real h = (i == 0 && last) ? opts.dt : b - a;
                            bool be = i == 0 ? restart : true;
                            bool move_at_b = false;   // a located turn-off within snap of b, not last
                            if (i > 0) {
                                gate_t = ev_s[i - 1];   // post side of the cluster's last edge
                                any_split = true;
                                if (sx.on) [[unlikely]] sx.gate_event(a, gate_t, !ev_overflow);
                            }
                            if (be) {
                                // a scheduled event (merged within snap) or the step's
                                // trigger: time events; a window step: not located
                                restart_lined(restart_lined, run_event_iteration, a, h,
                                            i > 0 ? ev_s[i - 1] - ev_t[i - 1]
                                            : rs_trig_t == t_prev ? rs_trig_loc
                                            : anchor_t == t_prev  ? Real{0}
                                                                  : kGamma * h,
                                            i > 0 ? !(has_ramps && ramp_corners_only(i - 1)) : (rs_trig_t == t_prev && rs_trig_ev));
                            } else {
                                if (i > 0 || h != opts.dt) {
                                    accumulate_b_extra(b, h);
                                }   // else: accumulated at (t, dt) above
                                if (sx.on) [[unlikely]] sx.begin(a, x);
                                capture_first = has_diodes;
                                run_event_iteration(b, h);
                                capture_first = false;
                                if (sx.on && iters == 1) [[unlikely]] {
                                    sx.stage(0, step::psi_trapezoidal(h), b, h);
                                }
                                if (iters > 1) {
                                    // D1: the crossing from x_prev and the first
                                    // solve, both under the step's start bits
                                    // (only interval 0 is trapezoidal: a == t_prev).
                                    Real t_d = b;
                                    const auto ents = diodes.entries();
                                    cross_scratch.assign(ents.size(), b + h);
                                    for (Size j = 0; j < ents.size(); ++j) {
                                        const auto& e = ents[j];
                                        const bool on = diodes_snap[j];
                                        const Real v1 = e.law_voltage(x_first, on);
                                        if (models::SwitchedDiode::decide(
                                                on, v1, e.params()) == on) {
                                            continue;
                                        }
                                        const Real v0 = e.law_voltage(x_prev, on);
                                        // Already on the far side at the start:
                                        // the crossing is at a (the rule alone).
                                        cross_scratch[j] =
                                            models::SwitchedDiode::decide(
                                                on, v0, e.params()) != on
                                            ? a
                                            : interp_commutation_time(
                                                  a, b,
                                                  models::SwitchedDiode::crossing_signal(
                                                      on, v0, e.params()),
                                                  models::SwitchedDiode::crossing_signal(
                                                      on, v1, e.params()));
                                        t_d = std::min(t_d, cross_scratch[j]);
                                    }
                                    // F-3-1: the event is the commutation of the
                                    // DECIDED post-event mode (the event iteration's
                                    // final bits). Diodes it flips that touch the same
                                    // FLOATING island — a node set joined by every
                                    // branch but the OFF diodes, with no path to
                                    // ground — share one signal, the sum of theirs:
                                    // the island's common-mode potential is set by the
                                    // OFF diodes' leakage alone, so each one's voltage
                                    // is a leakage ratio (one ulp of C moved the first
                                    // single crossing of a floating bridge by 1e-7 s)
                                    // while the sum around the conducting path is the
                                    // circuit's. Every other diode keeps its own
                                    // crossing.
                                    locate_islands(run_event_iteration, a, b, h, t_d);
                                    // Back to the step start, then: the crossing
                                    // at a (an SDIRK step, as the rule alone), at
                                    // b (keep the pre-event solve, flip there) or
                                    // inside (split).
                                    x = x_prev;
                                    step::restore(history, hs, history_snap, hs_snap);
                                    diodes.restore_on_bits(diodes_snap);
                                    mask_cycle = false;
                                    // Post-event bits: the diodes that cross
                                    // within snap of the first one flip.
                                    post_event_bits = diodes_snap;
                                    for (Size j = 0; j < ents.size(); ++j) {
                                        if (cross_scratch[j] <= b &&
                                            cross_scratch[j] - t_d < snap) {
                                            post_event_bits[j] = !diodes_snap[j];
                                            split_events.push_back(CommutationEvent{
                                                .t_estimated = cross_scratch[j],
                                                .branch_id = ents[j].branch_id,
                                                .new_state = post_event_bits[j]});
                                        }
                                    }
                                    // F-SB-1: a located crossing, for its right limit
                                    // (not one that lands on a scheduled event: !last).
                                    // A continuity point when only V_f = 0 diodes flip
                                    // (their ON and OFF laws meet at i = 0, v = 0) and
                                    // no trigger coincides: within snap of a, only at
                                    // the step start without a trigger there; at b,
                                    // checked by the next step (event_right_limit)
                                    // within snap_piece of both ends (a piece under 2·piece_min): the
                                    // nearer one (piece_min <= snap: a, as before)
                                    const bool at_a = t_d - a < snap_piece &&
                                                      (piece_min <= snap || t_d - a <= b - t_d);
                                    {
                                        auto& lc = rl_loc;
                                        lc.vf0 = true;
                                        lc.off = false;
                                        lc.moved = false;
                                        for (Size j = 0; j < ents.size(); ++j) {
                                            // a turn-on at v_D = V_th > 0 jumps by
                                            // (g_on − g_off)·V_th: not a meeting point
                                            if (post_event_bits[j] != diodes_snap[j] && !post_event_bits[j]) {
                                                lc.off = true;
                                            }
                                            // a gated latching device (H2/H3): its turn-off at
                                            // I_H and a gate-fired turn-on are no meeting point
                                            if (post_event_bits[j] != diodes_snap[j] &&
                                                (ents[j].V_f != Real{0} ||
                                                 ents[j].gate != models::SwitchedDiode::Gate::None ||
                                                 (post_event_bits[j] && ents[j].V_th != Real{0}))) {
                                                lc.vf0 = false;
                                            }
                                        }
                                        lc.bits = post_event_bits;
                                        lc.pre = diodes_snap;
                                        lc.at_b = !at_a && b - t_d < snap_piece;
                                        // late: taken at a step end (a = t_prev, or b) beyond snap; not at
                                        // a gate edge inside the step (that row is the edge's right limit)
                                        lc.late = at_a ? a == t_prev && t_d - a > snap : lc.at_b && b - t_d > snap;
                                        lc.t = at_a ? a
                                               : !lc.at_b ? t_d
                                               : last ? b
                                                      : std::numeric_limits<Real>::quiet_NaN();
                                        loc_keep_a = lc.t;
                                        loc_keep_b = b;
                                        lc.pure = lc.vf0 &&
                                                  (!at_a ||
                                                   (a == t_prev && !(rs_trig_t == t_prev && rs_trig_ev)));
                                    }
                                    if (at_a) {
                                        if (sx.on) [[unlikely]] sx.diode_events(a, h);
                                        split_events.clear();
                                        restart = true;
                                        be = true;
                                        restart_left = std::max(restart_left,
                                                                kRestartSteps - 1);
                                        // a located V_f = 0 turn-off within snap of a: the
                                        // histories at a move to it (the row reads them)
                                        if (split && rl_loc.pure && rl_loc.off) {
                                            rl_loc.moved = move_to_crossing(x, x_first, b - a, diodes_snap, post_event_bits, a);
                                        }
                                        restart_lined(restart_lined, run_event_iteration, a, h, snap_piece, true);   // crossing within snap_piece of a
                                    } else if (b - t_d < snap_piece) {
                                        x = x_first;
                                        // the kept pre-event row: its floating islands' common mode
                                        // is the solve's round-off (a bridge's D1 stored OFF 13.5 mV
                                        // above V_th, its pair's sum below 2·V_th): their OFF-diode KCL
                                        if (float_islands > 0) [[unlikely]] lone_island_kcl(diodes_snap);
                                        stamped_mask = mask_first;
                                        stamped_known = true;
                                        if (sx.on) [[unlikely]] {
                                            sx.stage(0, step::psi_trapezoidal(h), b, h);
                                            sx.diode_events(b, h);
                                        }
                                        diodes.restore_on_bits(post_event_bits);
                                        iters = 1;
                                        flipped = false;
                                        move_at_b = split && !last && rl_loc.pure && rl_loc.off;
                                        // The flip is at b: the window starts at
                                        // the next interval (this step's, or the
                                        // next grid step when b = t).
                                        restart_left = std::max(
                                            restart_left,
                                            last ? kRestartSteps : kRestartSteps - 1);
                                    } else {
                                        const Real h1 = t_d - a;
                                        accumulate_b_extra(t_d, h1);
                                        run_event_iteration(t_d, h1, false, true);
                                        if (sx.on) [[unlikely]] {
                                            sx.stage(0, step::psi_trapezoidal(h1), t_d, h1);
                                            sx.s.commit(t_d, false);
                                            sx.diode_events(t_d, h1);
                                        }
                                        if (cm_on) [[unlikely]] island_cm();   // the cut's first piece
                                        // the cut's pre-event row (stored as the event's left limit):
                                        // every floating island's common mode, not only a lone turn-on's
                                        if (float_islands > 0) [[unlikely]] lone_island_kcl(diodes_snap);
                                        commit_trap(h1);
                                        if (lt) lt->trap_piece(h1);   // [t_prev, t_d], restarts after
                                        // a located V_f = 0 turn-off (move_to_crossing)
                                        if (split && rl_loc.pure && rl_loc.off) {
                                            rl_loc.moved = move_to_crossing(x, x_first, b - t_d, diodes_snap, post_event_bits, t_d);
                                        }
                                        diodes.restore_on_bits(post_event_bits);
                                        h = b - t_d;
                                        restart_lined(restart_lined, run_event_iteration, t_d, h, snap, true);   // located to snap
                                        be = true;
                                        any_split = true;
                                    }
                                }
                            }
                            if (cm_on && (n_ev > 0 || any_split)) [[unlikely]] island_cm();   // a piece of a cut step
                            breach = breach || flipped;
                            if (!last && sx.on) [[unlikely]] sx.s.commit(b, false);
                            if (!last) {
                                if (be) {
                                    commit_backward_euler(be_commit_h);
                                } else {
                                    commit_trap(h);
                                    if (lt) lt->trap_piece(h);   // [t_prev, b], restarts after
                                }
                                // the committed histories at b move to the crossing (the
                                // next interval's restart at b starts from them; no row)
                                if (move_at_b) {
                                    move_to_crossing(x, x_prev, a - b, diodes_snap, post_event_bits, b);
                                }
                            } else {
                                committed_dt = h;
                                committed_be = be;
                            }
                            a = b;
                        }
                        if (any_split) {
                            ++result.n_split_steps;
                            // The event's step and the next two (the rule's window).
                            restart_left = std::max(restart_left, kRestartSteps - 1);
                        }
                        // F-Z-3: a last piece that starts at an event inside the
                        // step (s = t − rs_piece_a < dt) projected only the modes
                        // faster than γs (a 1 ps mode after a 1e-14 s piece rang
                        // ±2.25 A on). The next grid step is a restart whose probe
                        // reads what is left as a jump at its start (δt_loc = 0:
                        // the motion since the event is already in x; no jump
                        // found: the plain restart, bit for bit on a linear
                        // circuit -- with Newton devices δt_loc < h_s also runs
                        // decide_edge_mode, which a window step skips).
                        anchor_t = std::numeric_limits<Real>::quiet_NaN();
                        // Only below γ·dt (the restart's own stage 1): a longer piece's
                        // stage 1 already spans γ²·dt, and the probe would record the
                        // rest of a resolved collapse as a jump at t (a 50 ns junction
                        // capacitor after a 0.5·dt piece: a second right-limit row).
                        if (committed_be && rs_piece_a > t_prev && t - rs_piece_a < kGamma * opts.dt) {
                            anchor_t = t;
                            restart_left = std::max(restart_left, Size{1});
                        }
                        flipped = breach || ev_overflow;
                    };
                    split_step();
                } else {
                if (!restart) {
                    run_event_iteration(t, opts.dt);
                    if (restart_rule && iters > 1) {
                        // A diode flipped inside a trapezoidal step:
                        // that is a discontinuity too. Back to the step
                        // start, and re-take it as a restart step.
                        x = x_prev;
                        step::restore(history, hs, history_snap, hs_snap);
                        if (has_diodes) {
                            diodes.restore_on_bits(diodes_snap);
                        }
                        mask_cycle = false;
                        restart = true;
                        restart_left = std::max(restart_left,
                                                kRestartSteps - 1);
                    }
                }
                if (restart) {
                    restart_lined(restart_lined, run_event_iteration, t_prev, opts.dt,
                                rs_trig_t == t_prev ? rs_trig_loc : kGamma * opts.dt,
                                rs_trig_t == t_prev && rs_trig_ev);
                    committed_be = true;
                }
                }   // !split
            } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                throw;   // a run budget: never retried at a smaller dt
            } catch (const std::runtime_error& nominal_failed) {
                // NOTE the narrow catch. Everything the solver throws
                // is a runtime_error; a foreign exception is not.
                // `pybind11::error_already_set` derives from
                // std::exception but NOT from runtime_error, and its
                // constructor calls PyErr_Fetch, which CLEARS the
                // Python error indicator — so catching it here would
                // treat a KeyboardInterrupt raised inside the user's
                // switch_fn as a step-size problem, re-take the step
                // (this time with no pending signal, so it
                // succeeds), record a DtRetry that never happened,
                // and run to completion with Ctrl-C swallowed. A
                // deterministic callback error would instead be
                // re-invoked up to 126 times before surfacing
                // stripped of its type. Neither is a numerical
                // failure and neither is ours to retry.
                if (!dt_retry_can_help) {
                    throw;
                }
                std::string why = nominal_failed.what();
                bool why_singular = singular_in_flight();   // -> SingularError below
                if (split) {
                    result.restart_crossings_unmoved = cu_try;
                    result.restart_crossing_unmoved_t = cut_try;
                    rl_loc.moved = false;   // the histories' move is undone
                }
                if (lt) lt->trap_piece(Real{0});   // the ladder's sub-steps are all of one kind
                loc_keep_a = loc_keep_b = std::numeric_limits<Real>::quiet_NaN();   // its located interval
                // `Size{1} << h` is undefined for h >= 64 and
                // pointless long before that: 2^25 sub-steps of one
                // outer step is not a recovery, it is a hang. The
                // option is read/write from Python and unchecked by
                // SimulationOptions::valid(), so clamp at the point
                // of use.
                const Size halving_cap =
                    step::HalvingLadder::cap(opts.max_dt_halvings);
                // A Newton failure that survives the whole ladder walks it
                // once more with the failed solves retried in Newton's
                // direct form (nonlinear_solve.hpp): only a step that would
                // abort the run takes the second pass, so a run that
                // completed before is bit-identical. A third walk, as a
                // second one fails, retries those solves with an isolated
                // island's preflight tie stiffened (NewtonTieRetry), when
                // the circuit has one; its accepts are counted.
                for (int pass = 0; pass < 3 && !step_retried; ++pass) {
                if (pass >= 1 && why.find("solve_with_newton") == std::string::npos) break;
                if (pass == 2 && ![&]() PULSIM_STEP_DRIVER {
                        if (!newton_tie_known) {
                            newton_tie_retry.nodes = pwl::sole_auto_tie_nodes(graph, pool);
                            newton_tie_known = true;
                        }
                        return !newton_tie_retry.nodes.empty();
                    }()) {
                    break;
                }
                newton_roundoff_run.direct_form = pass >= 1;
                newton_roundoff_run.tie = pass == 2 ? &newton_tie_retry : nullptr;
                for (Size h = 1; h <= halving_cap; ++h) {
                    newton_tie_retry.pending = 0;
                    newton_tie_retry.pending_res = 0;
                    // Back to the state at t_prev. Note what is NOT
                    // restored: `sat_history`, which this step has
                    // not touched yet (it commits at the very end),
                    // and the cache, whose contents are a function of
                    // the circuit rather than of the run.
                    x = x_prev;
                    step::restore(history, hs, history_snap, hs_snap);
                    if (has_diodes) {
                        diodes.restore_on_bits(diodes_snap);
                    }
                    // shortcut: the retry ignores events inside the step
                    // (the gate keeps the step's own sample, 0.5001 h back, as the
                    // restart rule alone; a built-in source jump inside it
                    // is read where the sub-steps fall and not restarted);
                    // retries are rare.
                    gate_t = gate_t0;
                    capture_first = false;
                    // shortcut: a retried step keeps no lines (its ends
                    // only); retries are rare
                    if (L) {
                        L->clear();
                        L->ok = false;
                        L->owner = t_step;
                    }
                    split_events.clear();
                    mode_ev_t = std::numeric_limits<Real>::quiet_NaN();
                    rs_first_valid = false;
                    impulse_pending.clear();
                    ideal_pending.clear();
                    event_rl_t = std::numeric_limits<Real>::quiet_NaN();
                    kink_next_t = std::numeric_limits<Real>::quiet_NaN();   // (run unflagged: no carry)

                    const Size n_sub = step::HalvingLadder::n_sub(h);
                    const Real sub_dt = step::HalvingLadder::sub_dt(opts.dt, h);
                    bool all_ok = true;
                    for (Size j = 0; j < n_sub; ++j) {
                        const Real t_sub =
                            t_prev + static_cast<Real>(j + 1) * sub_dt;
                        // Every sub-step of a restart step is an SDIRK
                        // step of sub_dt (the factor of 2γ·sub_dt).
                        const bool sub_restart = restart;
                        if (!sub_restart) {
                            accumulate_b_extra(t_sub, sub_dt);
                        }
                        try {
                            if (sub_restart) {
                                run_restart(run_event_iteration, t_sub - sub_dt, sub_dt,
                                            j == 0 && rs_trig_t == t_prev
                                                ? std::min(rs_trig_loc, kGamma * sub_dt)
                                                : kGamma * sub_dt,
                                            false);
                            } else {
                                run_event_iteration(t_sub, sub_dt);
                            }
                        } catch (const pwl::NewtonRoundoffBudgetExceeded&) {
                            throw;   // a run budget: never retried at a smaller dt
                        } catch (const std::runtime_error& sub_failed) {
                            why = sub_failed.what();
                            why_singular = singular_in_flight();
                            all_ok = false;
                            break;
                        }
                        // shortcut: a flip inside a trapezoidal sub-step is
                        // not re-taken; the window restarts from the next
                        // outer step (retries are rare).
                        if (restart_rule && !sub_restart && iters > 1) {
                            restart_left = kRestartSteps;
                        }
                        // Commit each sub-step before the next one
                        // reads the history — `compute_b_extra(dt)`,
                        // the solve at `dt` and `update_from_state(
                        // x, dt)` must all share the same dt or the
                        // capacitor companion current is silently
                        // wrong.
                        //
                        // EXCEPT the last one, whose commit is
                        // deferred past the inductor freeze guard
                        // exactly as the nominal path defers its own,
                        // so a snapped-back i_L is what gets baked
                        // into the history rather than the raw solve.
                        //
                        // `sat_history` advances with the rest.
                        // Each sub-step's flux must be committed
                        // before the next one reads it, exactly like
                        // the trap history above — a saturable
                        // inductor integrated across n sub-steps from
                        // ONE stale flux would be integrating the
                        // whole outer step at sub_dt. A deeper
                        // halving rolls all of them back together
                        // from `sat_snap`.
                        if (j + 1 < n_sub && sub_restart) {
                            commit_backward_euler(be_commit_h);
                        } else if (j + 1 < n_sub) {
                            step::commit(history, hs, x, sub_dt, pwl::TrBdf2Stage::Trapezoidal);
                        } else {
                            committed_dt = sub_dt;
                            committed_be = sub_restart;
                        }
                    }
                    if (all_ok) {
                        step_retried = true;
                        result.dt_retries.push_back(
                            solver::DtRetry{t, h,
                                             nominal_failed.what()});
                        result.newton_tie_accepts += newton_tie_retry.pending;
                        result.newton_tie_residual_max = std::max(
                            result.newton_tie_residual_max, newton_tie_retry.pending_res);
                        break;
                    }
                }
                }
                newton_roundoff_run.direct_form = false;
                newton_roundoff_run.tie = nullptr;
                if (!step_retried) {
                    // A Newton failure that survived every halving on
                    // this engine is, in the one case characterised
                    // (test_newton_stall_and_mask_chatter.py), a nearly
                    // floating subnet whose potential the step cannot
                    // resolve, and it gets WORSE with a smaller dt: the
                    // PSFB reproducer aborts at 2 ns and runs at 5 ns
                    // and above. Say so, rather than let the user reach
                    // for a smaller dt.
                    const bool newton_failed =
                        why.find("solve_with_newton")
                        != std::string::npos;
                    std::string failure = std::format(
                        "run_transient: the step ending at t = {} "
                        "could not be taken, even split into {} "
                        "sub-steps of {:.3e} s (dt/{}). Last failure: "
                        "{}\nThis is no longer a step-size problem — "
                        "raise max_dt_halvings only if you believe "
                        "otherwise; more likely the circuit needs a "
                        "snubber, a softer device model, or a look at "
                        "the device the message above names.{}{}",
                        t, step::HalvingLadder::n_sub(halving_cap),
                        step::HalvingLadder::sub_dt(opts.dt, halving_cap),
                        step::HalvingLadder::n_sub(halving_cap), why,
                        newton_failed
                            ? "\nIf the node named above sits in a "
                              "nearly floating subnet (a transformer "
                              "secondary held to ground only by the "
                              "preflight's 1 GOhm tie and by OFF diodes) "
                              "and the circuit has a Newton device "
                              "(saturable or hysteretic magnetics, a "
                              "smooth junction), its potential is below "
                              "what this step resolves "
                              "(KNOWN_LIMITATIONS.md), and a smaller dt "
                              "makes it worse, not better. Measured "
                              "workarounds: a coarser dt (the PSFB "
                              "reproducer aborts at 2 ns and runs at "
                              "5 ns), or a resistor from the floating "
                              "output (its negative rail) to ground: as "
                              "the subnet's only path to ground it "
                              "carries no current in exact arithmetic."
                            : "",
                        newton_failed && !newton_tie_retry.nodes.empty()
                            ? "\nThe last walk of the ladder retried these "
                              "solves with the isolated island's preflight "
                              "tie stiffened to 1 kOhm, and they still failed. "
                              "If the node named above is in that island, the "
                              "part that does not resolve is held only by OFF "
                              "devices (their 1e-9 S against companion "
                              "conductances orders of magnitude larger), where "
                              "no tie is exact."
                            : "");
                    // a singular matrix stays typed through the retries
                    if (why_singular) throw SingularError(failure);
                    throw std::runtime_error(failure);
                }
            }
            if (sens.on()) [[unlikely]] {
                // the event and restart paths fed their stages where they
                // were solved (and opened the step); a plain step is one
                // trapezoidal stage of dt, opened here
                if (step_retried || flipped || mask_cycle || (split && ev_overflow)) {
                    sens.refuse_step(t, step_retried ? "retried at a smaller dt"
                                     : (split && ev_overflow) ? "split at more events "
                                       "than it locates"
                                     : "left with an unsettled diode mode (an "
                                       "event-iteration breach)");
                }
                if (!sens_inline) {
                    sens_begin(t_prev, x_prev);
                    sens_stage(0, step::psi_trapezoidal(opts.dt), t, opts.dt);
                }
                sens_inline = false;
            }
        };  // step_take

        auto step_after_solve = [&]() PULSIM_STEP_PHASE {
            const Real t = t_step;
            const Real t_prev = t_prev_step;
            const bool edge_restart = edge_restart_step;
            if (flipped || mask_cycle) {
                // only exact-zero ties cycled (note_real_cycle): handled as a breach, not reported
                // (a cycle breaks out with flipped set; a spent budget leaves iters at max_iters)
                const bool tie_only = restart_rule && mask_cycle && !(cycle_real_t == t) &&
                                      !(flipped && iters >= max_iters);
                if (opts.strict_event_iterations && !tie_only) {
                    // v2.0 Phase 1: name the diodes that were still
                    // flipping. "iteration hit a mask cycle at
                    // t=3.7e-3" tells a user nothing about WHICH pair
                    // is chattering; on a 200-diode rectifier bank
                    // that is the whole question.
                    std::string culprits;
                    if (has_diodes && !last_solved_bits.empty()) {
                        const auto& entries = diodes.entries();
                        for (Size i = 0; i < entries.size() &&
                                          i < last_solved_bits.size(); ++i) {
                            if (entries[i].is_on == last_solved_bits[i]) {
                                continue;   // stable across the last solve
                            }
                            if (!culprits.empty()) culprits += ", ";
                            culprits += pwl::branch_label(
                                graph, entries[i].branch_id);
                        }
                    }
                    throw std::runtime_error(std::format(
                        "run_transient: diode event iteration {} at "
                        "t = {} after {} solves "
                        "(strict_event_iterations=true){}; raise "
                        "max_event_iterations, reduce dt, or give the "
                        "offending device(s) a small hysteresis band",
                        mask_cycle ? "hit a mask cycle"
                                    : "exhausted its budget",
                        t, iters,
                        culprits.empty()
                            ? std::string{}
                            : std::format(" — still flipping: {}",
                                           culprits)));
                }
                // Accept the last consistent solve, flag the step,
                // keep going — losing the whole run was the greater
                // wrong (audit: event-iteration-throws-away-
                // simulation, CONFIRMED). Re-sync the diode bits to
                // the state x was actually solved under, so the
                // commutation records, trap history and the next
                // step all start from a CONSISTENT (x, diode) pair
                // (adversarial-review finding P0-R1).
                if (has_diodes && !last_solved_bits.empty()) {
                    diodes.restore_on_bits(last_solved_bits);
                }
                if (!tie_only)
                    result.event_iteration_breaches.push_back(
                        {.t = t, .iterations = iters,
                         .cycle_detected = mask_cycle});
            }

            // 4. Commutation records (Layer 5 V2.2). With the event
            //    split the diode crossings it located come first, at the
            //    located time; every other diode whose watched signal
            //    changed sign over the step gets the interpolation
            //    between x_prev and x. (The V3 sub-step correction that
            //    lived here solved Newton devices linearly and read the
            //    crossing from the post-flip state; the split replaced
            //    it: design D5.)
            step_events.clear();
            if (split) {
                step_events.assign(split_events.begin(), split_events.end());
            }
            if (has_diodes) {
                for (std::size_t j = 0; j < diodes.entries().size(); ++j) {
                    const auto& e = diodes.entries()[j];
                    if (split && std::any_of(
                            split_events.begin(), split_events.end(),
                            [&](const CommutationEvent& ev) {
                                return ev.branch_id == e.branch_id;
                            })) {
                        continue;
                    }
                    if (e.gate != models::SwitchedDiode::Gate::None) {
                        // A gate decides, not v - V_on: record the stamped
                        // state's change, effective from the step start.
                        const bool now = stamped_mask.get(e.switch_idx);
                        if (now != gated_prev_stamp.get(e.switch_idx)) {
                            step_events.push_back(CommutationEvent{
                                .t_estimated = t_prev,
                                .branch_id   = e.branch_id,
                                .new_state   = now,
                            });
                        }
                        continue;
                    }
                    if (has_ideal_diode && pool.is_branch_form(e.branch_id)) {
                        // A flip at a gate edge is booked at the edge (t_prev)
                        // when the restart's first stage made it, else at the
                        // step end; any other flip as the conductance form
                        // (branch_form_event_time).
                        const bool on_prev = static_cast<bool>(commut_on_prev[j]);
                        if (on_prev != e.is_on) {
                            Real t_ev = t;
                            if (gate_edge_since(ideal_prev_stamp)) {
                                if (edge_restart && rs_first_valid &&
                                    rs_bits_first[j] == e.is_on) {
                                    t_ev = t_prev;
                                }
                            } else {
                                t_ev = branch_form_event_time(
                                    on_prev, t_prev, t, branch_form_s(e, x_prev),
                                    branch_form_s(e, x));
                            }
                            if (!std::isnan(t_ev)) {
                                step_events.push_back(CommutationEvent{
                                    .t_estimated = t_ev,
                                    .branch_id = e.branch_id, .new_state = e.is_on});
                            }
                        }
                        continue;
                    }
                    const Real v_a_prev =
                        stamping::read_node_voltage(x_prev, e.from);
                    const Real v_k_prev =
                        stamping::read_node_voltage(x_prev, e.to);
                    const Real v_d_prev = v_a_prev - v_k_prev;
                    const Real v_a_curr =
                        stamping::read_node_voltage(x, e.from);
                    const Real v_k_curr =
                        stamping::read_node_voltage(x, e.to);
                    const Real v_d_curr = v_a_curr - v_k_curr;

                    const Real v_on =
                        models::SwitchedDiode::turn_on_voltage(e.params());
                    const Real s_prev = v_d_prev - v_on;
                    const Real s_curr = v_d_curr - v_on;
                    if (s_prev * s_curr >= Real{0}) continue;

                    const Real t_est = interp_commutation_time(
                        t_prev, t, s_prev, s_curr);
                    step_events.push_back(CommutationEvent{
                        .t_estimated = t_est,
                        .branch_id   = e.branch_id,
                        .new_state   = e.is_on,
                    });
                }
            }

            // Record diagnostic events from this step.
            for (const auto& ev : step_events) {
                result.commutation_events.push_back(ev);
            }
        };  // step_after_solve

        auto step_commit = [&]() PULSIM_STEP_PHASE {
            const Real t = t_step;
            const Real t_prev = t_prev_step;
            // 4b. Floating-inductor freeze guard (Layer 5 V5).
            //
            // When ``opts.inductor_freeze_di_max > 0``, walk every
            // tracked inductor and snap its branch current back to
            // the previous step's value whenever the per-step change
            // exceeds the configured bound. Catches the rare
            // near-singular MNA configurations where an inductor's
            // loop has no closed conduction path (rectifier in deep
            // DCM, series-blocking diode briefly open, etc.) and
            // the LU solve emits a kiloamp-scale unphysical jump.
            // See ``inductor_freeze_di_max`` in options.hpp.
            if (opts.inductor_freeze_di_max > Real{0} ||
                opts.inductor_abs_clamp > Real{0}) {
                for (const auto& e : history.entries()) {
                    if (e.kind != pwl::DevicePool::StoredKind::Inductor) {
                        continue;
                    }
                    // Baseline = this step's PRE-step current, read from
                    // x_prev rather than history.i_prev. Under sub-step
                    // correction, sub-step 1 already advanced history.i_prev
                    // to the mid-step value, so comparing against it would
                    // miss the jump (di ≈ 0). x_prev is the immutable
                    // start-of-step state across both sub-steps.
                    const Real i_prev_step =
                        x_prev[e.inductor_branch_var_id];
                    const Real i_solved = x[e.inductor_branch_var_id];
                    // Step-to-step jump guard (snap back to the pre-step
                    // current on an unphysical kilo-amp delta: rectifier in
                    // DCM), then the absolute clamp (the slow-drift form of
                    // the same failure): step::GuardPolicy.
                    const auto guard = step::GuardPolicy::apply(
                        i_prev_step, i_solved, opts.inductor_freeze_di_max,
                        opts.inductor_abs_clamp);
                    const Real i_new = guard.i;
                    const bool froze = guard.froze;
                    const bool clamped = guard.clamped;
                    // v2.0 Phase 2: a guard that fires REPLACES the
                    // solver's answer with a number the user
                    // configured. Say so. Silently reporting the
                    // limit as a current is how a 1 kW drive comes to
                    // show a line current peaking at exactly 100.000
                    // A — the clamp value — and nobody notices.
                    if (froze || clamped) {
                        InductorGuardAction* rec = nullptr;
                        for (auto& g : result.inductor_guard_actions) {
                            if (g.branch_id == e.branch_id) {
                                rec = &g;
                                break;
                            }
                        }
                        if (rec == nullptr) {
                            result.inductor_guard_actions.push_back(
                                InductorGuardAction{
                                    .branch_id = e.branch_id,
                                    .t_first = t});
                            rec = &result.inductor_guard_actions
                                       .back();
                        }
                        rec->freeze_count += froze ? Size{1} : Size{0};
                        rec->clamp_count  += clamped ? Size{1} : Size{0};
                        const Real a_solved =
                            i_solved < Real{0} ? -i_solved : i_solved;
                        rec->worst_solved =
                            std::max(rec->worst_solved, a_solved);
                        // The largest magnitude the user actually
                        // SEES for this device, not whatever the last
                        // firing happened to leave. Last-write was
                        // meaningless for the freeze guard, whose
                        // substituted value is the previous step's
                        // current and can be arbitrarily small.
                        const Real a_new =
                            i_new < Real{0} ? -i_new : i_new;
                        rec->reported_limit =
                            std::max(rec->reported_limit, a_new);
                    }
                    x[e.inductor_branch_var_id] = i_new;
                }
            }

            // 5. Commit history for the next step. Deferred until AFTER the
            //    freeze guard so a snapped-back i_L is the value baked into
            //    the trap history. `committed_dt` is opts.dt on the normal
            //    path and dt2 when sub-step correction split the step (whose
            //    sub-step 1 already committed the dt1 half above).
            if (committed_be) {
                commit_backward_euler(be_commit_h);
            } else {
            step::commit(history, hs, x, committed_dt, pwl::TrBdf2Stage::Trapezoidal);
            }
            // the split: a located V_f = 0 turn-off within snap of the step end (at
            // b = t, its row the next step's): the committed histories move to it
            if (split && rl_loc.at_b && rl_loc.t == t && rl_loc.pure && rl_loc.off) {
                rl_loc.moved = move_to_crossing(x, x_prev, t_prev - t, diodes_snap, rl_loc.bits, t);
            }
            if (restart) {
                ++result.n_restart_steps;
            }
            // add-in-kernel-event-losses: the step is accepted; read its
            // commutations and conduction energy (reading rule), then apply
            // online electrical feedback (4.1) if any junction moved past dT_refresh.
            if (lt) {
                lt->accept(t_prev, t, x, stamped_mask,
                           L && L->owner == t && L->ok ? L : nullptr, committed_be);
                if (fb_pool && fb_cache) {
                    const auto changed =
                        lt->refresh_electrical_feedback(t, *fb_pool, diodes);
                    if (!changed.empty()) {
                        (void)fb_cache->refactor_branches(changed);
                        if (mode_ports) mode_ports->refresh_after_feedback(diodes);
                        mode_answers.clear();
                    }
                }
            }
            if (lines) lines->commit(t, x);   // the one write of the line past (D18)
            if (sens.on()) [[unlikely]] sens.commit(t);
        };  // step_commit

        // An ideal element's jump J beside a fast mode it excites (C1 −S− C2,
        // 1 mΩ to C3: the share 2.381 nJ, then the collapse 23.23 nJ of the
        // 25.61): the tracker recorded the share J_i, the minimum-energy
        // projection onto the structures of the mode the step ends in; the rest
        // J_f = J − J_i is recorded here, dW = ½·J_fᵀM·J_f (J_iᵀM·J_f = 0: J_f
        // keeps every constraint of that mode). J_i jointly over all of them
        // (structures sharing a state constrain each other: an ideal clamp
        // diode across C2 as C1 −S− C2 closes). Nothing below 1e-6 of ½·JᵀM·J
        // (the series' J_i is exact to its fit: no fast mode).
        auto record_ideal_fast = [&](const IdealJump& ij, long sample, Size r0) {
            const auto& ents = history.entries();
            const Size ne = ents.size();
            if (ij.j.size() != ne) return;
            const auto& deps = structure.check(stamped_mask, true).dependent;
            const auto nd = static_cast<Index>(deps.size()), nk = static_cast<Index>(ne);
            DenseMatrix kk = DenseMatrix::Zero(nd, nk);
            Vector mi(nk), jv(nk);
            for (Size k = 0; k < ne; ++k) {
                mi[static_cast<Index>(k)] = Real{1} / ents[k].C_or_L;
                jv[static_cast<Index>(k)] = ij.j[k];
            }
            for (Index g = 0; g < nd; ++g) {
                const auto& d = deps[static_cast<Size>(g)];
                for (Size q = 0; q < d.states.size(); ++q) {
                    for (Size k = 0; k < ne; ++k) {
                        if (ents[k].branch_id == d.states[q]) {
                            kk(g, static_cast<Index>(k)) += static_cast<Real>(d.signs[q]);
                        }
                    }
                }
            }
            Vector jf = jv;
            if (nd > 0) {
                const DenseMatrix a = kk * mi.asDiagonal() * kk.transpose();
                const Vector lam = a.completeOrthogonalDecomposition().solve(kk * jv);
                jf -= mi.cwiseProduct(kk.transpose() * lam);
            }
            if (!jf.allFinite()) return;
            Real e_f = 0, e_all = 0, dom_e = -1;
            Size dom = 0;
            for (Size k = 0; k < ne; ++k) {
                if (ij.move[k]) continue;   // a move: no loss
                const auto kq = static_cast<Index>(k);
                const Real ek = Real{0.5} * ents[k].C_or_L * jf[kq] * jf[kq];
                e_f += ek;
                e_all += Real{0.5} * ents[k].C_or_L * jv[kq] * jv[kq];
                if (ek > dom_e) {
                    dom_e = ek;
                    dom = k;
                }
            }
            for (const auto& tc : history.transformer_couplings()) {
                if (ij.move[tc.p_entry_idx] || ij.move[tc.s_entry_idx]) continue;
                const Real m = models::TwoWindingTransformer::mutual_inductance(tc.params);
                e_f += m * jf[static_cast<Index>(tc.p_entry_idx)] * jf[static_cast<Index>(tc.s_entry_idx)];
                e_all += m * jv[static_cast<Index>(tc.p_entry_idx)] * jv[static_cast<Index>(tc.s_entry_idx)];
            }
            if (!(e_f > Real{1e-6} * e_all)) return;
            solver::ReinitRecord rec;
            rec.t = ij.t;
            rec.kind = ents[dom].kind == pwl::DevicePool::StoredKind::Capacitor ? "capacitor_loop"
                                                                                : "cut_set";
            for (Size k = 0; k < ne; ++k) {
                const auto kq = static_cast<Index>(k);
                if (!ij.move[k] && Real{0.5} * ents[k].C_or_L * jf[kq] * jf[kq] > Real{1e-6} * dom_e) {
                    rec.states.emplace_back(graph.branch_name(ents[k].branch_id));
                }
            }
            rec.lambda = ents[dom].C_or_L * jf[static_cast<Index>(dom)];
            rec.dW = e_f;
            for (const auto& d : deps) {   // the ideal elements whose jump excited it
                for (const Index el : d.elements) {
                    const std::string nm(graph.branch_name(el));
                    if (std::find(rec.devices.begin(), rec.devices.end(), nm) == rec.devices.end()) {
                        rec.devices.push_back(nm);
                    }
                }
            }
            // the cause: the tracker's (its record of this event, the last one at ij.t)
            for (auto it = result.reinit_records.rbegin(); it != result.reinit_records.rend(); ++it) {
                if (it->t == ij.t || it->t == t_prev_step) {
                    rec.cause = it->cause;
                    break;
                }
            }
            if (rec.cause.empty() && !rec.devices.empty()) rec.cause = rec.devices.front();
            rec.sample = sample;
            // The fast part's charges (the tracker's record holds the projected part's): a
            // capacitor a source charges through a switch is in no dependent structure (100 V
            // onto 1 uF through S beside a bare Cs across S), and V's 1e-4 C was booked nowhere
            if (rec.kind == "capacitor_loop") {
                const auto cap_f = [&](Index n) {
                    Real q = 0;
                    for (Size k = 0; k < ne; ++k) {
                        if (ents[k].kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                        const Real dq = ents[k].C_or_L * jf[static_cast<Index>(k)];
                        if (ents[k].from == n) q += dq;
                        if (ents[k].to == n) q -= dq;
                    }
                    return q;
                };
                const auto q_f = pwl::loop_charges(graph, pool, stamped_mask, cap_f);
                for (const auto& nm : rec.devices)
                    for (Index b = 0; b < graph.num_branches(); ++b)
                        if (graph.branch_name(b) == nm) rec.charges.push_back(q_f[static_cast<Size>(b)]);
                pwl::list_source_charges(&rec, &rec + 1, graph, pool, q_f);
                pwl::list_loop_shares(rec, graph, pool, q_f, stamped_mask, cap_f);
            }
            // A collapse through an ideal diode the step ends OFF in (two diodes into one
            // capacitor: D2 carries C3's 2 uC at the instant, then the step's mode opens it):
            // the instant's mode is the stamped one plus each OFF diode that alone can carry a
            // jumped node's charge forward. Such an event is one transfer, not a share and a
            // collapse: one record (the tracker's, if it wrote one at this commit) with the
            // charges of the whole jump J under that mode (impulse 3.4).
            topology::SwitchStateMask m_imp = stamped_mask;
            std::vector<Index> added;
            {
                auto cap_out = [&](Index n) {
                    Real q = 0;
                    for (Size k = 0; k < ne; ++k) {
                        if (ents[k].kind != pwl::DevicePool::StoredKind::Capacitor) continue;
                        const Real dq = ents[k].C_or_L * ij.j[k];
                        if (ents[k].from == n) q += dq;
                        if (ents[k].to == n) q -= dq;
                    }
                    return q;
                };
                const auto imp = pwl::loop_impulsive(graph, pool, stamped_mask);
                Real qs = 0;
                for (Size k = 0; k < ne; ++k) qs += std::abs(ents[k].C_or_L * ij.j[k]);
                Size ks = 0;
                for (Index b = 0; b < graph.num_branches(); ++b) {
                    const auto& br = graph.branch(b);
                    if (br.kind != topology::BranchKind::Switch) continue;
                    const Size s = ks++;
                    if (s >= m_imp.size() || m_imp.get(s) || !pool.is_registered(b) ||
                        pool.kind_of(b) != pwl::DevicePool::StoredKind::Diode)
                        continue;
                    for (const Index n : {br.from, br.to}) {
                        if (!stamping::node_is_active(n) || n >= graph.num_nodes()) continue;
                        bool held = false;   // an impulsive branch already at n
                        for (Index c = 0; c < graph.num_branches() && !held; ++c)
                            held = imp[static_cast<Size>(c)] && c != b &&
                                   (graph.branch(c).from == n || graph.branch(c).to == n);
                        const Real q = n == br.from ? -cap_out(n) : cap_out(n);   // anode -> cathode
                        if (!held && q > Real{1e-9} * qs) {
                            m_imp.set(s, true);
                            added.push_back(b);
                            break;
                        }
                    }
                }
                if (!added.empty()) {
                    const auto q_kcl = pwl::loop_charges(graph, pool, m_imp, cap_out);
                    solver::ReinitRecord* into = &rec;
                    for (Size r = r0; r < result.reinit_records.size(); ++r)
                        if (result.reinit_records[r].t == ij.t &&
                            result.reinit_records[r].kind == rec.kind) into = &result.reinit_records[r];
                    if (into != &rec) {
                        into->dW += rec.dW;
                        for (const auto& s : rec.states)
                            if (std::find(into->states.begin(), into->states.end(), s) == into->states.end())
                                into->states.push_back(s);
                    }
                    for (const Index b : added) {
                        const std::string nm(graph.branch_name(b));
                        if (std::find(into->devices.begin(), into->devices.end(), nm) == into->devices.end())
                            into->devices.push_back(nm);
                    }
                    into->charges.clear();
                    for (const auto& nm : into->devices)
                        for (Index b = 0; b < graph.num_branches(); ++b)
                            if (graph.branch_name(b) == nm) into->charges.push_back(q_kcl[static_cast<Size>(b)]);
                    pwl::list_source_charges(into, into + 1, graph, pool, q_kcl);
                    pwl::list_loop_shares(*into, graph, pool, q_kcl, m_imp, cap_out);
                    if (into != &rec) return;
                }
            }
            result.reinit_records.push_back(std::move(rec));
        };
        // Release group B: a step's lines into the result's event limits
        // (`before`: the stored sample the step starts at).
        auto record_lines = [&](Size before) {
            const StepLines& lines = *L;
            const Size nb = result.event_limit_switches;
            auto put_mask = [&](const topology::SwitchStateMask& m,
                                std::vector<std::uint8_t>& out) {
                for (Size b = 0; b < nb; ++b) out.push_back(m.get(b) ? 1 : 0);
            };
            auto put_x = [](const Vector& v, std::vector<Real>& out) {
                out.insert(out.end(), v.data(), v.data() + v.size());
            };
            // F-SB-1: state values at events only (rl_*); the lines' starts
            // (x_start, right[]) and the held-pieces rows are quadrature
            if (lines.rl_start_ok) {
                result.right_limit_index.push_back(before);
                if (lines.rl_start_left) {   // a continuity point: the stored left
                    const Size n0 = result.right_limit_states.size();
                    result.right_limit_states.resize(n0 + static_cast<Size>(x.size()));
                    for (Index i = 0; i < x.size(); ++i) {
                        result.right_limit_states[n0 + static_cast<Size>(i)] =
                            result.states[before][i];
                    }
                } else {
                    put_x(lines.rl_start, result.right_limit_states);
                }
                put_mask(lines.rl_m_start, result.right_limit_switch_bits);
            }
            // a sub-stepped interval's pieces are rows too (solved states at their
            // times; continuous there): the readers took one line over the whole
            // interval, so a product (i², v·i) of a snubber dump read 58 % low
            for (Size j = 0; j < lines.n; ++j) {
                if (lines.held[j] && !lines.piece[j]) continue;
                result.inner_event_after.push_back(before);
                result.inner_event_times.push_back(lines.t[j]);
                put_x(lines.left[j], result.inner_event_left);
                put_mask(lines.m_left[j], result.inner_event_left_bits);
                if (lines.piece[j] && !lines.rl_right_ok[j]) {
                    put_x(lines.left[j], result.inner_event_right);
                    put_mask(lines.m_left[j], result.inner_event_right_bits);
                } else if (lines.rl_right_ok[j]) {
                    put_x(lines.rl_right[j], result.inner_event_right);
                    put_mask(lines.rl_m_right[j], result.inner_event_right_bits);
                } else {
                    result.inner_event_right.insert(
                        result.inner_event_right.end(), lines.left[j].size(),
                        std::numeric_limits<Real>::quiet_NaN());
                    put_mask(lines.m_left[j], result.inner_event_right_bits);
                }
            }
            // the lines' starts, as feed_quadrature takes them (integrals only)
            auto put_q = [&](Real tq, const Vector& v, const topology::SwitchStateMask* m, bool h,
                             Real qc = std::numeric_limits<Real>::quiet_NaN(),
                             const Vector* q1 = nullptr) {
                if (q_stage) [[unlikely]] {   // (a solved start: NaN, its own state as X1)
                    result.quadrature_stage_c.push_back(q1 != nullptr ? qc : std::numeric_limits<Real>::quiet_NaN());
                    put_x(q1 != nullptr ? *q1 : v, result.quadrature_stage1);
                }
                result.quadrature_after.push_back(before);
                result.quadrature_times.push_back(tq);
                put_x(v, result.quadrature_states);
                if (m) {
                    put_mask(*m, result.quadrature_switch_bits);
                } else {   // the stored sample's recorded mask (byte-packed there)
                    const Size sw = result.switch_state_stride;
                    for (Size b = 0; b < nb; ++b) {
                        result.quadrature_switch_bits.push_back(
                            sw > 0 ? (result.switch_state_bits[before * sw + b / 8] >> (b % 8)) & 1 : 0);
                    }
                }
                result.quadrature_held.push_back(h ? 1 : 0);
            };
            // no quadrature start: the line starts at x_prev, the stored sample
            // (row 0's recorded bits are its re-decided mode; x_prev is the
            // start vector, in the given one)
            const bool c0 = lines.start && !std::isnan(lines.qc_start);
            put_q(result.times[before], lines.start ? lines.x_start : x_prev,
                  lines.start ? &lines.m_start
                              : before == 0 && row0_redecided ? &given_mask : nullptr,
                  false, lines.qc_start, c0 ? &lines.q1_start : nullptr);
            // a sub-step piece is a row (inner event above): not held for the readers,
            // unless a Newton law is in the run: the readers evaluate it AT a start, and a
            // piece's start is a stage combination (a Shockley freewheel diode read
            // 0.279 C for 1.1e-5 C); held, its row's line runs on solved states
            const bool piece_q = !nl_refresh_effective;
            for (Size j = 0; j < lines.n; ++j) {
                const bool r = lines.right_ok[j];
                const bool cj = r && !std::isnan(lines.qc_right[j]);
                put_q(lines.t[j], r ? lines.right[j] : lines.left[j],
                      r ? &lines.m_right[j] : &lines.m_left[j],
                      lines.held[j] && !(lines.piece[j] && piece_q), lines.qc_right[j],
                      cj ? &lines.q1_right[j] : nullptr);
            }
        };
        // F-4-4: a step taken on lines to the in-loop recorder line by line
        // (StepHooks::line), each point with its capacitor currents; the
        // `on_step` functions see the whole step.
        // F-Z-12: fed twice. The integral-type readings (FeedPart::Integrals)
        // take the step's lines as the method integrates them: quadrature
        // starts and the held-pieces row, so ∫i_C = C·Δv and the ledgers hold.
        // The sample-type readings (FeedPart::Samples) take the states only:
        // the right limits record_lines stores (rl_*) and no held row, the
        // rows the stored-array pass reads.
        auto cap = [](const std::vector<Real>& c) { return c.empty() ? nullptr : c.data(); };
        auto feed_quadrature = [&](Real t_prev, Real t) {
            const StepLines& lines = *L;
            Real ta = t_prev;
            const Vector* xa = lines.start ? &lines.x_start : &x_prev;
            const topology::SwitchStateMask* ma = lines.start ? &lines.m_start : &mask_start;
            const Real* ca = lines.start ? cap(lines.c_start) : nullptr;
            const Real* sa = lines.start ? cap(lines.s_start) : nullptr;
            // a stage-combination start: its c and X1 (StepRunView::q1_start)
            const bool qs = q_stage && lines.start && !std::isnan(lines.qc_start);
            const Vector* q1 = qs ? &lines.q1_start : nullptr;
            Real qc = lines.qc_start;
            for (Size j = 0; j < lines.n; ++j) {
                hooks->line_stage(q1, qc);
                hooks->line(ta, *xa, *ma, lines.t[j], lines.left[j], lines.m_left[j], ca,
                            cap(lines.c_left[j]), sa, cap(lines.s_left[j]));
                ta = lines.t[j];
                const bool r = lines.right_ok[j];
                xa = r ? &lines.right[j] : &lines.left[j];
                ma = r ? &lines.m_right[j] : &lines.m_left[j];
                ca = cap(r ? lines.c_right[j] : lines.c_left[j]);
                sa = cap(r ? lines.s_right[j] : lines.s_left[j]);
                q1 = q_stage && r && !std::isnan(lines.qc_right[j]) ? &lines.q1_right[j] : nullptr;
                qc = lines.qc_right[j];
            }
            hooks->line_stage(q1, qc);
            hooks->line(ta, *xa, *ma, t, x, stamped_mask, ca,
                        lines.end_own ? cap(lines.c_end) : nullptr, sa);
        };
        auto feed_states = [&](Real t_prev, Real t) {
            const StepLines& lines = *L;
            Real ta = t_prev;
            const bool s_rl = lines.rl_start_ok && !lines.rl_start_left;
            const Vector* xa = s_rl ? &lines.rl_start : &x_prev;
            const topology::SwitchStateMask* ma =
                lines.rl_start_ok ? &lines.rl_m_start : &mask_start;
            // F-Z-13: a row's capacitor currents are its state's: the right
            // limit's own (rl_c_*), the left's at a continuity point or with
            // no right limit, the committed i_prev at x_prev — never the
            // quadrature's (c_start / c_right: feed_quadrature's)
            const Real* ca = s_rl ? cap(lines.rl_c_start) : nullptr;
            const Real* sa = s_rl ? cap(lines.rl_s_start) : nullptr;
            for (Size j = 0; j < lines.n; ++j) {
                if (lines.held[j]) continue;   // pieces too: their left's currents are no event's
                hooks->line(ta, *xa, *ma, lines.t[j], lines.left[j], lines.m_left[j], ca,
                            cap(lines.c_left[j]), sa, cap(lines.s_left[j]));
                ta = lines.t[j];
                const bool r = lines.rl_right_ok[j];
                const bool own = r && !lines.rl_left_right[j];
                xa = r ? &lines.rl_right[j] : &lines.left[j];
                ma = r ? &lines.rl_m_right[j] : &lines.m_left[j];
                ca = cap(own ? lines.rl_c_right[j] : lines.c_left[j]);
                sa = cap(own ? lines.rl_s_right[j] : lines.s_left[j]);
            }
            hooks->line(ta, *xa, *ma, t, x, stamped_mask, ca,
                        lines.end_own ? cap(lines.c_end) : nullptr, sa);
        };
        auto feed_lines = [&](Real t_prev, Real t) {
            using P = events::FeedPart;
            hooks->step_fns(t_prev, x_prev, mask_start, t, x, stamped_mask);
            const bool parts = hooks->takes_parts();
            if (parts) hooks->part(P::Integrals);
            if (!L->empty()) {
                feed_quadrature(t_prev, t);
            } else {
                hooks->sink_step(t_prev, x_prev, mask_start, t, x, stamped_mask);
            }
            if (!parts) return;
            hooks->part(P::Samples);
            // as lines even with none stored (one line from the stored right
            // limit): the sink places the commutation on its jump row, the
            // run's first row on its start (review)
            feed_states(t_prev, t);
            hooks->part(P::All);
        };
        // probes 3.1: the right limit at a grid point where the stamp or a
        // built-in source changed (the default path: no restart rule), for a
        // listener that asks. The step [t_prev, t] ran under the new stamp
        // from x_prev, so the event is taken at t_prev: event_right_limit's
        // solve (states held at x_prev, the new stamp, the sources on the
        // post side of a jump inside the step) with its histories put at
        // x_prev and back. Linear modes with no b_extra_fn / loss / line part
        // only (hook_rl); everything it touches is restored. Out of line.
        auto right_limit_feed = [&](Real t_prev, Real t) PULSIM_STEP_DRIVER {
            if (!mask_start_known) return;
            // a jump the read at t sees and the one at t_prev did not; its
            // post side: its time (t when its snapped time rounds past t)
            const bool sj = (has_pwm || has_pulse || has_iwave) &&
                            sources::source_jump_entered(pool, graph, t_prev, t);
            const Real tj = sj ? std::min(t, jump_after(jump_src, t_prev)) : t;
            if (stamped_mask == mask_start && !sj) return;
            history.snapshot_into(rlf_hist);
            history.update_from_state_backward_euler(x_prev, t - t_prev);
            if (has_diodes) {
                rlf_bits = rs_bits;
                diodes.snapshot_on_bits_into(rs_bits);
            }
            rl_src_at = sj ? tj : std::numeric_limits<Real>::quiet_NaN();
            const Size nfb = result.n_right_limit_fallbacks;
            const Size nlt = result.n_right_limit_late, nltf = result.n_right_limit_late_failed;
            const Size nrls = result.n_right_limit_solved;
            auto no_rei = [](Real, Real, bool, bool) {};
            const int ok = event_right_limit(no_rei, t_prev, t - t_prev, Real{0}, true,
                                             rlf_x, rlf_m, rlf_c);
            result.n_right_limit_fallbacks = nfb;
            result.n_right_limit_late = nlt;
            result.n_right_limit_late_failed = nltf;
            result.n_right_limit_solved = nrls;
            rl_src_at = std::numeric_limits<Real>::quiet_NaN();
            history.restore(rlf_hist);
            if (has_diodes) rs_bits = rlf_bits;
            // a row only where the solve held the mode the step ran under (a
            // diode that hold_mode turned back at x_prev keeps its bracket)
            if (ok == 1 && rlf_m == stamped_mask) {
                hooks->right_limit(t_prev, x_prev, mask_start, rlf_x, rlf_m);
            }
        };
        auto step_record = [&](Size /*k*/) PULSIM_STEP_PHASE {
            const Real t = t_step;
            const Real t_prev = t_prev_step;
            if (diag) {
                const bool src_jump = (has_pwm || has_pulse || has_iwave) &&
                    jump_after(jump_src, t_prev) <= t;
                const bool plain = !restart && !step_retried && n_ev == 0 &&
                    committed_dt == opts.dt && !src_jump;
                rd_run = !plain ? 0
                    : (rd_run > 0 && stamped_mask == rd_prev_mask ? rd_run + 1
                                                                  : 1);
                rd_prev_mask = stamped_mask;
                ++rd_steps;
                if (rd_run < 3) {
                    ++rd_unest;
                }
                const auto& ents = history.entries();
                for (Size j = 0; j < ents.size(); ++j) {
                    const auto& e = ents[j];
                    const bool cap =
                        e.kind == pwl::DevicePool::StoredKind::Capacitor;
                    const Real f = (cap ? e.i_prev : e.v_prev) * rd_inv[j];
                    const Real y = std::abs(cap ? e.v_prev : e.i_prev);
                    rd_peak[j] = std::max(rd_peak[j], y);
                    Real& kpk = rd_kind_peak[cap ? 0 : 1];
                    kpk = std::max(kpk, y);
                    if (rd_run >= 3) {
                        // Normalised by the running peak, floored at 1e-3
                        // of the peak of its kind (volts / amps; review
                        // M5: a near-zero winding gave 1.3e5).
                        const Real den = std::max(rd_peak[j],
                                                  Real{1e-3} * kpk);
                        const Real e_abs = opts.dt / Real{12} *
                            std::abs(f - Real{2} * rd_f1[j] + rd_f2[j]);
                        if (e_abs > rd_since_store * den && den > Real{0}) {
                            const Real r = e_abs / den;
                            rd_since_store = r;
                            if (r > rd.lte_max) {
                                rd.lte_max = r;
                                rd.lte_branch = e.branch_id;
                                rd.lte_time = t;
                            }
                        }
                    }
                    rd_f2[j] = rd_f1[j];
                    rd_f1[j] = f;
                }
                const Real* xs = x.data();
                const Real* xps = x_prev.data();
                Real* dps = rd_dprev;
                Real* pks = rd_xpeak;
                const Size nx = static_cast<Size>(x.size());
                for (Size u = 0; u < nx; ++u) {
                    const Real d = xs[u] - xps[u];
                    const Real ax = std::abs(xs[u]);
                    pks[u] = ax > pks[u] ? ax : pks[u];
                    const Real d_last = dps[u];
                    dps[u] = d;
                    if (d * d_last < Real{0}) [[unlikely]] {
                        // Floor: 1e-3 of the entry's own peak (round-off
                        // alternation of a state near zero is not ringing).
                        const Real thr = std::max(
                            Real{0.01} * std::max(ax, std::abs(xps[u])),
                            Real{1e-3} * pks[u]);
                        if (std::abs(d) > thr) {
                            if (rd_cnt[u]++ == 0) {
                                rd_t0[u] = t;
                                rd_dmax[u] = 0;
                            }
                            rd_dmax[u] = std::max(rd_dmax[u], std::abs(d));
                            if (rd_cnt[u] >= 4) {
                                if (rd_open[u] == kRdNone) {
                                    rd_open[u] = rd.ringing.size();
                                    rd.ringing.push_back(
                                        {.var = static_cast<Index>(u)});
                                }
                                auto& rec = rd.ringing[rd_open[u]];
                                rec.t_start = rd_t0[u];
                                rec.length = rd_cnt[u];
                                rec.max_delta = rd_dmax[u];
                            }
                            continue;
                        }
                    }
                    if (rd_cnt[u] != 0) [[unlikely]] {
                        rd_cnt[u] = 0;
                        rd_open[u] = kRdNone;
                    }
                }
            }

            // 6. Record. event_iteration_count = iters - 1 (the
            //    first iteration always runs; the count is the
            //    number of EXTRA solves caused by diode flips).
            // Decimated recording (v2.0 Phase 1): uniform grid at
            // m·dt. Sample 0 (the IC, k = 0) is always recorded
            // above, keeping the parallel arrays aligned.
            if (hook_acc) hooks->accepted(t_prev, t, x, stamped_mask);
            const bool sampled = take_sample(t);
            if (has_cont) {
                cont_chain->sync_continuous_signals(t, cont_rt.cont_vals, sampled);
            }
            if (hook_ds) hooks->device_state(t, x, hs, sampled);   // #31: after the commit
            if (sampled) {
                result.times.push_back(t);
                result.states.push_back(x);
                result.event_iteration_count.push_back(iters - 1);
                result.record_switch_state(stamped_mask);
                // the step's lines (release group B), when its start is the
                // sample before this one
                if (L && L->owner == t && L->ok && (!L->empty() || L->rl_start_ok) &&
                    opts.store_every == 1 &&
                    result.times.size() >= 2) [[unlikely]] {
                    record_lines(result.times.size() - 2);
                }
                if (diag) {
                    rd.lte.push_back(rd_since_store);
                    rd_since_store = 0;
                }
            }
            // The restart's impulsive re-initialisations of this step
            // (consistent_start), on the committed attempt only.
            if (!impulse_pending.empty()) {
                for (auto& r : impulse_pending) {
                    r.sample = sampled
                                   ? static_cast<long>(result.times.size()) - 1 : -1L;
                    result.reinit_records.push_back(std::move(r));
                }
                impulse_pending.clear();
                event_rl_t = std::numeric_limits<Real>::quiet_NaN();   // read above
                if (lt) lt->impulses(result.reinit_records);   // booked to `cause`
            }
            // add-branch-form-ideal-switch D4 (task 5.1): a dependent mode
            // entered this step was re-initialised by the SDIRK x3 restart;
            // record the explicit projection from the state the mode was
            // entered from: with the event split, the left limit at the
            // split instant that changed the mode (F-Z-1), else the step start.
            if (structure.active()) {
                const bool at_ev = !std::isnan(mode_ev_t);
                const Real t_in = at_ev ? mode_ev_t : t_prev;
                const auto& now = structure.check(stamped_mask, true);
                refuse_dependent(now, stamped_mask, t_in);
                const Size r0 = result.reinit_records.size();
                reinit.record(structure, stamped_mask, at_ev ? mode_ev_x : x_prev, x, t_in,
                              sampled
                                  ? static_cast<long>(result.times.size()) - 1
                                  : -1L,
                              // charges only for a jump the restart took (ip_jump): under its
                              // 1e-8·(1 + |v|) floor the step's own samples carry the closure
                              // (a 1e-8 V C-S-C closure was booked twice, ratio 2.0)
                              opts.on_impulse_error, "pwl", result, true, ip_jump, t - t_in);
                for (const IdealJump& ij : ideal_pending) {
                    record_ideal_fast(ij, sampled
                                              ? static_cast<long>(result.times.size()) - 1 : -1L, r0);
                }
                ideal_pending.clear();
                if (lt) lt->impulses(result.reinit_records);
            }
            if (hook_mask) {
                if (hook_event && mask_start_known && !(stamped_mask == mask_start)) {
                    hooks->event(t_prev, x_prev, mask_start, x, stamped_mask);
                }
                if (hook_rl) right_limit_feed(t_prev, t);
                if (hook_step) {
                    const bool lined = L && L->owner == t && L->ok && hooks->takes_lines();
                    if (lined && (!L->empty() || L->rl_start_ok)) [[unlikely]] {
                        feed_lines(t_prev, t);
                    } else {
                        hooks->step(t_prev, x_prev, mask_start, t, x, stamped_mask, hook_contig);
                    }
                    hook_contig = true;
                }
                mask_start = stamped_mask;   // the next step's start
                mask_start_known = true;
            }
        };  // step_record

        // The driver, the step skeleton: the loop's own phases in the
        // skeleton's order and clock (the run's step k = 1 .. n_steps - 1;
        // the clock's k0 = k_off puts them on the run's grid). It is one
        // out-of-line function with the phases inlined into it
        // (DECISIONS 14). The body is built HERE, outside the driver, so
        // the driver reaches the phases through memory as the deleted loop
        // did: built inside it, its references were nine values live
        // across the loop that spilled (+0.8-1.4 % per step, DECISIONS 18).
        auto body = step::index_phase_body(step_cancelled, step_begin, step_take,
                                           step_after_solve, step_commit, step_record);
        auto run_twin = [&]() PULSIM_STEP_DRIVER {
            step::FixedController clock{.clock = {fixed_grid.t0, fixed_grid.dt, k_off},
                                        .k = 1,
                                        .n_steps = n_steps};
            (void)step::run<step::Trapezoidal>(clock, body);
        };
        // stepper 14.1 S4: with ticks the same phases run by segments; a
        // segment ends where the next step's begin has a tick due (take_due's
        // own test at that t), and that begin takes it. A run without ticks
        // keeps the driver above: the test costs it nothing.
        auto seg_begin = [&](Size k) PULSIM_STEP_PHASE {
            step_begin(k);
            tick_armed = false;
        };
        auto seg_body = step::index_phase_body(step_cancelled, seg_begin, step_take,
                                               step_after_solve, step_commit, step_record);
        auto run_twin_ticks = [&]() PULSIM_STEP_DRIVER {
            step::FixedController clock{.clock = {fixed_grid.t0, fixed_grid.dt, k_off},
                                        .k = 1,
                                        .n_steps = n_steps};
            auto at_instant = [&]() PULSIM_STEP_PHASE {
                return fixed_grid.at(k_off + clock.k)
                    >= tick_queue.next_of(events::Kind::ControlTick) - tick_tol;
            };
            auto arm = [&]() PULSIM_STEP_PHASE { tick_armed = true; };
            (void)step::run_segments<step::Trapezoidal>(clock, seg_body, at_instant, arm);
            tick_armed = true;
        };
        if (seg_ticks) {
            run_twin_ticks();
        } else {
            run_twin();
        }
        if (sens.on()) {
            // an edge AT the last grid point under the restart rule (gates
            // read at t_prev): no step follows to open it (sens_open)
            const topology::SwitchStateMask g_last = gate_at(gate_t);
            sens.edge_past_end(t_reached, g_last, gate_at(t_reached));
            sens.finish(t_reached, x);
        }
        if (hook_step) hooks->flush_steps();   // the step sink's batched steps
        if (diag && rd_steps > 0) {
            rd.unestimated_fraction =
                static_cast<Real>(rd_unest) / static_cast<Real>(rd_steps);
        }
        if (diag && rd.lte.size() < result.times.size()) {
            // The initial sample(s) carry no estimate.
            rd.lte.insert(rd.lte.begin(),
                          result.times.size() - rd.lte.size(), Real{0});
        }
        result.final_snapshot.restart_steps_left = restart_left;
        result.final_snapshot.restart_anchor_at_end = anchor_t == t_reached;
        result.n_restart_factorizations = restart_factorizations;
    } else {
        // ----------- STATIC PATH ----------------------------------------
        //
        // No dynamic devices → cache.solve gives the DC operating
        // point for the requested switch state. Diode iteration
        // still applies.
        if (sens.on()) {
            throw UnsupportedError("pwl", "sensitivities", "", "",
                "sensitivities: the circuit has no capacitor or inductor (the "
                "static path): there is no step to differentiate.");
        }
        if (lt) {
            throw UnsupportedError(
                "pwl", "device_losses", pool.device_losses().front().device, "",
                "device losses: the circuit has no capacitor or inductor, so "
                "it runs on the static path, which reads no commutations (a "
                "record-only port included); give it its dynamic devices or "
                "the thermal network.");
        }
        // ---- slice 3c (DECISIONS 17): the static path's step, cut in place
        // into four phases (begin, take, after_solve, record; nothing to
        // commit: no history) that the skeleton calls. The first solve
        // (k = 0) is the start sample, before the skeleton's steps, as the
        // dynamic path's IC sample; the skeleton runs k = 1 .. n_steps - 1
        // on the dynamic path's FixedController. The static path never
        // polled cancellation, and still does not (the poll is `true`).
        const Vector& b_extra_user = b_extra;
        Real st_t = Real{0};
        Real st_t_prev = Real{0};
        Real st_gate_t = Real{0};
        Size st_iters = 0;
        bool st_flipped = false;
        bool st_mask_cycle = false;
        auto st_begin = [&](Size k) PULSIM_STEP_PHASE {
            const Real t = fixed_grid.at(k_off + k);
            st_t = t;
            t_reached = t;
            k_reached = k;
            const Real t_prev = k > 0
                ? fixed_grid.at(k_off + k - 1)
                : opts.t_start;
            st_t_prev = t_prev;
            // Sub-step bisection snapshot (Layer 5 V2.2). At
            // k=0 we don't have a prev step; just use the
            // current x as a degenerate snapshot — the
            // sign-change check will exclude it from events.
            x_prev = x;
            if (has_ideal_diode) {
                const auto& es0 = diodes.entries();
                commut_on_prev.resize(es0.size());
                for (std::size_t j = 0; j < es0.size(); ++j) commut_on_prev[j] = es0[j].is_on;
            }

            // State-aware observer fires before switch_fn(t) so
            // discrete-time controllers can update.
            if (step_observer || step_observer_in) {
                (has_ticks ? step_observer : step_observer_in)(t, x_prev);
            }
            gate_memo_n = 0;

            // Accumulate into the reused buffer (audit #6/#16): optional user
            // fn, then present built-in source kinds. No trap history on the
            // static path. Same summation order → bit-identical; absent kinds
            // and a null user fn cost nothing. `b_extra_user` aliases the
            // buffer so the solves below are unchanged.
            // discontinuity_restart: the same sampling as the dynamic
            // path — sample k reads the gate 0.5001 dt before t and the jumping
            // sources at their left limit — so adding a capacitor does
            // not shift the recorded mask by one sample. (k = 0: t.)
            st_gate_t = restart_rule && k > 0 ? t - gate_back * opts.dt : t;   // as the dynamic path
            const Real src_left = k > 0 ? left_by : Real{0};
            b_extra.setZero();
            if (b_extra_fn) {
                b_extra += b_extra_fn(k > 0 ? b_read_t(t) : t);
            }
            add_source_rows(b_extra, t, t, src_left);
            if (has_iwave) {
                sources::compute_current_waveform_b_extra(pool, graph, t,
                                                          be_iwave, src_left);
                b_extra += be_iwave;
            }

        };
        auto st_take = [&]() PULSIM_STEP_PHASE {
            const Real t = st_t;
            step_ctx.t = t;   // the external devices' ctx->t (this path solves at t)
            const Real gate_t = st_gate_t;
            Size& iters = st_iters;
            bool& flipped = st_flipped;
            bool& mask_cycle = st_mask_cycle;
            iters = 0;
            flipped = false;
            mask_cycle = false;
            // Full mask copies (Phase 1: masks can exceed 64 bits; a
            // copy is 2 inline words for <=128 switches — still no
            // heap in the loop).
            masks_seen.reset();

            // One step of `for_dt` ending at `at_t`: solve, let the
            // PWL diodes re-decide from the result, re-solve until
            // they agree. Factored out so the dt-retry path below can
            // run exactly the same iteration at a smaller step
            // (v2.0 Phase 2, B.4) — the nominal `for_dt == opts.dt`
            // call still takes the cached factorization and is
            // bit-identical to before.
            // No dt-retry on this path, deliberately. With no
            // capacitors or inductors there is no companion term, so
            // dt does not enter the matrix at all and a smaller step
            // would re-run the byte-identical computation — the
            // dead-rung defect Phase 2 B.2 removed from the DC
            // cascade.
            // Diode on-bits consistent with the most recent solve
            // (captured BEFORE update_from_state advances them) —
            // restored on breach so x and the diode state agree
            // (adversarial-review finding P0-R1).
            last_solved_bits.clear();
            if (diodes.num_gated() > 0) gated_prev_stamp = stamped_mask;
            if (has_ideal_diode) {
                ideal_prev_stamp = stamped_mask;
                ideal_prev_known = stamped_known;
            }
            const bool mode_site_s = mode_ports.has_value() && !nl_refresh_effective;
            auto solve_s = [&](const topology::SwitchStateMask& m, Vector& out) {
                cache.solve_segment(nominal_segment(m), b_extra_user, out);   // solve-exempt: static path (DECISIONS 22)
            };
            if (mode_site_s) mode_begin();
            if (mode_site_s && opts.mode_selection == 2) {
                const topology::SwitchStateMask gates = gate_at(gate_t);
                (void)mode_lcp_site(t, "static", gates, Real{0}, false, b_extra_user, solve_s);
                iters = 1;
            } else
            do {
                auto mask = gate_at(gate_t);
                if (has_diodes) {
                    mask = diodes.combine(mask);
                }
                // Phase-0 fix #9: a repeated mask within one step's
                // event iteration is a CYCLE (mask A -> B -> A ...,
                // the un-hysteresed diode pair around a resonant
                // node) — but ONLY on the linear path, where
                // cache.solve is a deterministic, memoryless
                // function of the mask, making the repeat a proof
                // of non-convergence. The Newton path warm-starts
                // from the current x, so revisiting a mask from a
                // different iterate can legitimately converge
                // (adversarial-review finding P0-R3); there the
                // iteration budget alone bounds the cost.
                if (!nl_refresh_effective && masks_seen.repeat(mask)) {
                    mask_cycle = true;
                    break;
                }
                if (nl_refresh_effective) {
                    const auto& seg = nominal_segment(mask);
                    x = pwl::solve_with_newton_b_extra(   // solve-exempt: static path (DECISIONS 22)
                        seg, nl_refresh_effective, graph, pool,
                        /*x_init=*/x, b_extra_user,
                        opts.max_newton_iterations,
                        opts.tol_newton_dx,
                        opts.tol_newton_res,
                        opts.enable_newton_line_search,
                        opts.enable_newton_lm, &newton_ws);
                } else {
                    cache.solve_segment(nominal_segment(mask), b_extra_user, x);   // solve-exempt: static path (DECISIONS 22)
                }
                stamped_mask = mask;
                stamped_known = true;
                if (has_diodes) {
                    diodes.snapshot_on_bits_into(last_solved_bits);
                }
                flipped = has_diodes && events::redecide(diodes, x);
                ++iters;
            } while (flipped && iters < max_iters);
            if (mode_site_s && opts.mode_selection != 2) {
                const topology::SwitchStateMask gates = gate_at(gate_t);
                if (opts.mode_selection == 1) {
                    mode_shadow_site(t, "static", gates, Real{0}, false, b_extra_user,
                                     iters, mask_cycle);
                }
                if (result.mode_guard.enabled) {
                    ++result.mode_guard.checks;
                    if (flipped || mask_cycle) ++result.mode_guard.settle_caps;
                    if ((flipped || mask_cycle) &&
                        mode_guard_site(t, gates, Real{0}, false, b_extra_user, solve_s)) {
                        flipped = false;
                        mask_cycle = false;
                    }
                }
            }

            if (flipped || mask_cycle) {
                if (opts.strict_event_iterations) {
                    // Same naming as the dynamic path — the static
                    // path runs whenever the cache was built at
                    // dt = 0, and a user there deserves the same
                    // answer to "which device is chattering?"
                    // (adversarial-review finding F2: only the
                    // dynamic throw had been updated).
                    std::string culprits;
                    if (has_diodes && !last_solved_bits.empty()) {
                        const auto& entries = diodes.entries();
                        for (Size i = 0; i < entries.size() &&
                                          i < last_solved_bits.size(); ++i) {
                            if (entries[i].is_on == last_solved_bits[i]) {
                                continue;
                            }
                            if (!culprits.empty()) culprits += ", ";
                            culprits += pwl::branch_label(
                                graph, entries[i].branch_id);
                        }
                    }
                    throw std::runtime_error(std::format(
                        "run_transient: diode event iteration {} at "
                        "t = {} after {} solves "
                        "(strict_event_iterations=true){}; raise "
                        "max_event_iterations, reduce dt, or give the "
                        "offending device(s) a small hysteresis band",
                        mask_cycle ? "hit a mask cycle"
                                    : "exhausted its budget",
                        t, iters,
                        culprits.empty()
                            ? std::string{}
                            : std::format(" — still flipping: {}",
                                           culprits)));
                }
                // P0-R1: re-sync diode bits to the solved state.
                if (has_diodes && !last_solved_bits.empty()) {
                    diodes.restore_on_bits(last_solved_bits);
                }
                result.event_iteration_breaches.push_back(
                    {.t = t, .iterations = iters,
                     .cycle_detected = mask_cycle});
            }

        };
        auto st_after = [&](Size k) PULSIM_STEP_PHASE {
            const Real t = st_t;
            const Real t_prev = st_t_prev;
            // Sub-step bisection on the static path too.
            if (has_diodes && k > 0) {
                for (std::size_t j = 0; j < diodes.entries().size(); ++j) {
                    const auto& e = diodes.entries()[j];
                    if (e.gate != models::SwitchedDiode::Gate::None) {
                        const bool now = stamped_mask.get(e.switch_idx);
                        if (now != gated_prev_stamp.get(e.switch_idx)) {
                            result.commutation_events.push_back(
                                CommutationEvent{
                                    .t_estimated = t_prev,
                                    .branch_id   = e.branch_id,
                                    .new_state   = now,
                                });
                        }
                        continue;
                    }
                    if (has_ideal_diode && pool.is_branch_form(e.branch_id)) {
                        // a flip at a gate edge at the step end, any other as
                        // the conductance form (branch_form_event_time)
                        const bool on_prev = static_cast<bool>(commut_on_prev[j]);
                        if (on_prev != e.is_on) {
                            const Real t_ev = gate_edge_since(ideal_prev_stamp)
                                ? t
                                : branch_form_event_time(on_prev, t_prev, t,
                                                         branch_form_s(e, x_prev),
                                                         branch_form_s(e, x));
                            if (!std::isnan(t_ev)) {
                                result.commutation_events.push_back(CommutationEvent{
                                    .t_estimated = t_ev, .branch_id = e.branch_id,
                                    .new_state = e.is_on});
                            }
                        }
                        continue;
                    }
                    const Real v_a_prev =
                        stamping::read_node_voltage(x_prev, e.from);
                    const Real v_k_prev =
                        stamping::read_node_voltage(x_prev, e.to);
                    const Real v_d_prev = v_a_prev - v_k_prev;
                    const Real v_a_curr =
                        stamping::read_node_voltage(x, e.from);
                    const Real v_k_curr =
                        stamping::read_node_voltage(x, e.to);
                    const Real v_d_curr = v_a_curr - v_k_curr;

                    const Real v_on =
                        models::SwitchedDiode::turn_on_voltage(e.params());
                    const Real s_prev = v_d_prev - v_on;
                    const Real s_curr = v_d_curr - v_on;
                    if (s_prev * s_curr >= Real{0}) continue;

                    const Real t_est = interp_commutation_time(
                        t_prev, t, s_prev, s_curr);
                    result.commutation_events.push_back(
                        CommutationEvent{
                            .t_estimated = t_est,
                            .branch_id   = e.branch_id,
                            .new_state   = e.is_on,
                        });
                }
            }

        };
        auto st_record = [&](Size k) PULSIM_STEP_PHASE {
            const Real t = st_t;
            const Real t_prev = st_t_prev;
            const Size iters = st_iters;
            // The static path's first solve (k = 0) is the start state.
            if (hooks) {
                if (k == 0) {
                    hooks->start(x, stamped_mask, {&history, &hs, nullptr});
                } else {
                    hooks->accepted(t_prev, t, x, stamped_mask);
                }
            }
            if (take_sample(t)) {
                result.times.push_back(t);
                result.states.push_back(x);
                result.event_iteration_count.push_back(iters - 1);
                result.record_switch_state(stamped_mask);
            }
        };
        auto st_run_skeleton = [&]() PULSIM_STEP_PHASE {
            if (n_steps == 0) return;
            st_begin(0);
            st_take();
            st_after(0);
            st_record(0);
            auto sk_poll = []() PULSIM_STEP_PHASE { return true; };
            auto sk_begin = [&](const step::StepFrame& f) PULSIM_STEP_PHASE {
                st_begin(f.k);
            };
            auto sk_take = [&](const step::StepFrame&) PULSIM_STEP_PHASE {
                st_take();
                return true;   // a failed solve throws
            };
            auto sk_after = [&](step::StepFrame& f) PULSIM_STEP_PHASE {
                st_after(f.k);
                return true;
            };
            auto sk_commit = [](const step::StepFrame&) PULSIM_STEP_PHASE {};
            auto sk_record = [&](const step::StepFrame& f) PULSIM_STEP_PHASE {
                st_record(f.k);
            };
            step::FixedController clock{.clock = {fixed_grid.t0, fixed_grid.dt, k_off},
                                        .k = 1,
                                        .n_steps = n_steps};
            if (seg_ticks) {   // stepper 14.1 S4, as the dynamic path's run_twin_ticks
                auto sk_seg_begin = [&](const step::StepFrame& f) PULSIM_STEP_PHASE {
                    st_begin(f.k);
                    tick_armed = false;
                };
                auto seg_body = step::phase_body(sk_poll, sk_seg_begin, sk_take, sk_after,
                                                 sk_commit, sk_record);
                auto at_instant = [&]() PULSIM_STEP_PHASE {
                    return fixed_grid.at(k_off + clock.k)
                        >= tick_queue.next_of(events::Kind::ControlTick) - tick_tol;
                };
                auto arm = [&]() PULSIM_STEP_PHASE { tick_armed = true; };
                (void)step::run_segments<step::Trapezoidal>(clock, seg_body, at_instant, arm);
                tick_armed = true;
                return;
            }
            auto body = step::phase_body(sk_poll, sk_begin, sk_take, sk_after,
                                         sk_commit, sk_record);
            (void)step::run<step::Trapezoidal>(clock, body);
        };
        st_run_skeleton();
    }

    }  // try
    catch (const analysis::Cancelled&) {
        // A deliberate stop, not a failure. It already leaves the
        // partial trace in `result` by unwinding no further than the
        // caller, so let it through unchanged.
        throw;
    }
    catch (const SimulationAborted&) {
        throw;                       // already carries its payload
    }
    catch (const pwl::NewtonRoundoffBudgetExceeded& e) {
        if (lt) lt->write(result);
        throw SimulationAborted(e.what(), std::move(result), t_reached,
                                /*roundoff_budget=*/true);
    }
    catch (const std::runtime_error& e) {
        // Narrow on purpose — see the note at the dt-retry above.
        // Everything the solver throws is a runtime_error; a Python
        // callback's exception is not, and re-labelling one as
        // SimulationAborted would destroy its type and traceback for
        // the sake of attaching a partial trace it never asked for.
        if (lt) lt->write(result);
        throw SimulationAborted(e.what(), std::move(result),
                                 t_reached);
    }

    // v2.0 Phase 4 — the complete state at the end, so a follow-up
    // run can resume EXACTLY rather than re-deriving the companion
    // history from x (which is not the state and does not
    // reproduce the run).
    result.final_snapshot.t = t_reached;
    result.final_snapshot.x = x;
    result.final_snapshot.grid_origin = t_origin;
    result.final_snapshot.grid_step = k_off + k_reached;
    result.final_snapshot.grid_dt = opts.dt;
    hs.save(history, result.final_snapshot);
    if (has_cont) {
        cont_rt.serialize(result.final_snapshot.continuous_control_state);
        cont_chain->continuous_state() = cont_rt;
        cont_chain->sync_continuous_signals(t_reached, cont_rt.cont_vals, false);
    }
    result.final_snapshot.mask =
        has_diodes ? diodes.snapshot_mode_bits() : std::vector<bool>{};
    // The mask x was solved under (the record's last row when the
    // last step was stored), for a resume's row 0.
    result.final_snapshot.stamped_mask =
        stamped_known ? mask_bits(stamped_mask) : std::vector<bool>{};
    if (has_ticks) {   // the tick sources are ids 0..n-1
        if (ticks->slot.empty()) {
            for (std::uint32_t j = 0; j < ticks->rates.size(); ++j) {
                result.final_snapshot.tick_origin.push_back(tick_queue.grid_origin(j));
                result.final_snapshot.tick_next_k.push_back(tick_queue.next_k(j));
            }
        } else {   // design D11 5.: each source's entry by its slot (-1: none)
            [&]() PULSIM_STEP_DRIVER {
                std::size_t n = 0;
                for (const auto sl : ticks->slot) n += sl >= 0 ? 1 : 0;
                auto& so = result.final_snapshot.tick_origin;
                auto& sk = result.final_snapshot.tick_next_k;
                so.assign(n, std::numeric_limits<Real>::quiet_NaN());
                sk.assign(n, std::numeric_limits<std::uint64_t>::max());
                for (std::uint32_t j = 0; j < ticks->rates.size(); ++j) {
                    const auto sl = ticks->slot[j];
                    if (sl < 0) continue;
                    so.at(static_cast<std::size_t>(sl)) = tick_queue.grid_origin(j);
                    sk.at(static_cast<std::size_t>(sl)) = tick_queue.next_k(j);
                }
            }();
        }
    }
    result.final_snapshot.valid = true;
    if (lt) result.final_snapshot.loss_state = lt->save();
    if (lines) result.final_snapshot.line_state = lines->save();
    result.newton = newton_ws.take_counters();
    // add-variable-nominal-and-units 5.2: a declared nominal above 10x its kind's peak over the
    // run's converged solves was in effect replaced by the cap; say which (simulate() warns
    // with the note). Out of line: once.
    [&]() PULSIM_STEP_DRIVER {
        auto& w = newton_ws;
        if (w.dx_scale.size() == 0 || !w.dx_scale_evaluated) return;
        const auto cap_of = [&](Index k) {
            return Real{10} * std::max(Real{1}, w.dx_kind_peak[w.dx_kind[static_cast<std::size_t>(k)]]);
        };
        Index worst = kInvalidIndex;
        Size n_over = 0;
        for (Index k = 0; k < w.dx_scale.size(); ++k) {
            if (w.dx_scale[k] <= cap_of(k)) continue;
            ++n_over;
            if (worst == kInvalidIndex || w.dx_scale[k] / cap_of(k) > w.dx_scale[worst] / cap_of(worst)) {
                worst = k;
            }
        }
        if (worst == kInvalidIndex) return;
        const auto info = pwl::describe_row(graph, pool, worst);
        std::string who = info.kind == pwl::RowKind::NodeVoltage
            ? std::format("v({})", graph.node(worst).name)
            : info.kind == pwl::RowKind::SourceCurrent || info.kind == pwl::RowKind::InductorCurrent
                ? std::format("i({})", std::string{graph.branch_name(info.index)})
                : info.label;
        if (info.kind == pwl::RowKind::OutOfRange) {   // a branch-form switch's current
            for (Index b = 0; b < graph.num_branches(); ++b) {
                if (pool.branch_var_id_for_switch(b, graph) != worst) continue;
                who = std::format("i({})", std::string{graph.branch_name(b)});
                break;
            }
        }
        const auto uw = static_cast<std::size_t>(worst);
        const std::string u = opts.nominal.unit.size() == state_size && !opts.nominal.unit[uw].empty()
            ? std::format(" {}", opts.nominal.unit[uw]) : std::string{};
        const Real peak = w.dx_kind_peak[w.dx_kind[uw]];
        result.newton.nominal_cap_note = std::format(
            "simulate(engine='pwl'): nominal {:.6g}{} declared for {}, but no unknown of its kind "
            "exceeded {:.6g}{} in this run's converged Newton solves: its step test is capped at "
            "10x its kind's magnitude in the iterate, so the declared value was not used; declare "
            "about {:.0e}{}.{}",
            w.dx_scale[worst], u, who, peak, u, std::max(Real{1}, peak), u,
            n_over > 1 ? std::format(" {} more declared nominal(s) were likewise unused.", n_over - 1)
                       : std::string{});
    }();
    if (sens.on()) result.sensitivity = sens.take_trace();
    if (lt) lt->write(result);
    result.gate_mask_fn = nullptr;   // it reads this frame's diode state

    return result;
}

}  // namespace pulsim::solver
