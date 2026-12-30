#pragma once

// =============================================================================
// Pulsim — PED engine: outer scheduler loop.
// =============================================================================
//
// Path-Based Event-Driven simulator main loop. Direct port of the
// Gate 1+3 Python prototype (`prototype/dsed/scheduler.py`);
// Gate 2 validated to 0.0057 % RMSE + 0.46× wall-clock vs fixed-step
// trapezoidal on buck CCM; Gate 3 extends with body-diode commutation
// (DCM) — validated to 0.0043 % V_out error vs the Erickson/Maksimovic
// analytical DCM regulator equation (`prototype/dsed/run_buck_dcm_validation.py`).
//
// Pseudocode (one iteration):
//
//   1. compute next *gate* edge t_gate (analytical, from switch_fn)
//   2. propose dt from PI controller, capped by (t_gate - t)
//   3. step integrator (DOPRI5)
//   4. if step rejected: shrink dt, retry (FSAL invalidated)
//   5. POST-STEP predicate scan over (t, t+dt) for diode/ZCD events
//      (cubic Hermite from FSAL's pre-/post-step derivatives; Illinois
//      on the resulting g(τ))
//   6. if a predicate fired strictly inside the step: backtrack to
//      t_event, project state (e.g. clamp i_L = 0 for ZCD),
//      fire event, reset FSAL+PI
//   7. elif step landed on t_gate: fire gate event, reset FSAL+PI
//   8. record state
//
// The `System` template parameter must expose:
//
//   - ``Vector rhs(Real t, const Vector& x) const`` — RHS for current mask
//   - ``void set_mask(MaskT mask)`` — swap to new mask
//   - ``MaskT current_mask() const`` — read current mask
//
// The `SwitchFn` callable must satisfy ``MaskT(Real t)``. Optionally:
//
//   - ``Real next_edge_after(Real t) const`` — analytical gate-edge time
//     (enables the fast path; required for Gate 1 gate-only operation).
//   - ``void register_zcd_transition(Real t)`` — receives notification
//     when a non-gate predicate (ZCD, diode commutation) fires, so the
//     switch_fn can latch the post-event mode for the remainder of the
//     switching cycle. Used by `BuckDCMSwitchFn` in Gate 3.
//
// The `StateProjection` callable (optional, defaults to identity) has
// signature ``Vector(Real t, const Vector& x, PredicateType ptype)`` and
// is invoked at event firings to clamp algebraic constraints — e.g.
// for ZCD, project ``i_L = 0`` so the inductor sub-system is consistently
// rank-reduced in the ZERO_CURRENT mode. This is the seed of the Gate 4
// linear-solve hook for partial_refactor projection.

#include <array>
#include <algorithm>
#include <chrono>
#include <concepts>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "pulsim/errors/convergence.hpp"
#include "pulsim/solver/state_trajectory.hpp"
#include "pulsim/dsed/event_predictor.hpp"
#include "pulsim/events/event_queue.hpp"
#include "pulsim/events/mode_refusal.hpp"
#include "pulsim/events/islands.hpp"
#include "pulsim/events/mode_selector.hpp"
#include "pulsim/events/step_hooks.hpp"
#include "pulsim/models/switched_diode.hpp"
#include "pulsim/dsed/event_projection.hpp"
#include "pulsim/dsed/exact_lti.hpp"
#include "pulsim/dsed/rk45_dormand_prince.hpp"
#include "pulsim/dsed/step_controller.hpp"
#include "pulsim/dsed/time_eps.hpp"
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"

namespace pulsim::dsed {

/// One row in the simulation's event log.
template <class MaskT>
struct EventRecord {
    Real t;
    std::string name;
    PredicateType type;
    MaskT old_mask;
    MaskT new_mask;
};

/// add-complementarity-mode-selection D12 stage 1 — one event where the
/// shadow LCP and today's settle chose different diode modes (diode
/// census order; 1 = conducting).
struct ModeShadowRecord {
    Real t;
    std::vector<char> settle_mode;
    std::vector<char> lcp_mode;
    std::vector<char> previous_mode;
    int settle_rounds;
    int pivots;
    int ties;
    events::LcpStatus status;
    std::vector<Real> lcp_current;   // port currents of the LCP answer (A)
    std::vector<Real> lcp_gap;       // port gaps w (V)
    // Judge (independent of both deciders): the mode's own exact
    // trajectory from the held state over δ = 100·h_e and 1e4·h_e;
    // consistent iff every ON diode keeps i >= -tol and every OFF diode
    // v <= max(V_th, V_f) + tol. -1: no exact step for that mask.
    int settle_consistent = -1;
    int lcp_consistent = -1;
    Real settle_violation = Real{0};   // worst violation, scaled (V)
    Real lcp_violation = Real{0};
};

/// Shadow counters (task 8.1 names) and the disagreements.
struct ModeShadowReport {
    bool enabled = false;
    Real h_e = Real{0};
    std::size_t lcp_events = 0;      // events the shadow posed an LCP at
    std::size_t lcps = 0;            // LCPs solved (with widenings)
    std::size_t pivots_total = 0;
    int max_pivots_per_event = 0;
    std::size_t ties = 0;
    std::size_t widenings = 0;
    std::size_t leak_pins = 0;       // D5: leak-scale currents kept ON (island pins)
    std::size_t pin_judgements = 0;  // D5: pin candidates sent to the exact-trajectory judge
    std::size_t unfixed = 0;         // D5: decided ports freed again in a widened pass
    std::size_t capped = 0;          // widenings shortened to the mode's next event (DECISIONS #24)
    std::size_t enumerations = 0;    // D3: non-passive ray, modes enumerated
    std::size_t nonunique_modes = 0; // D3: enumerations with several modes
    std::size_t released = 0;        // hysteresis ports released (D8)
    std::size_t gauge_released = 0;  // ON ports that only pinned a gauge island (F9)
    std::size_t gauge_settled = 0;   // 'auto': decisions whose port problem had a gauge island, settled
    std::size_t crossings_kept = 0;  // located crossings kept over the selection (F5 (b): keep_located_crossing_)
    std::size_t settle_rounds_total = 0;
    std::size_t errors = 0;          // port model or LCP failures (recorded)
    std::string last_error;
    std::vector<ModeShadowRecord> disagreements;
    bool decides = false;            // mode_selection='lcp': the LCP decided every event
    std::size_t rounding_ties = 0;   // gaps inside the posed network's rounding kept tied (F-Z-9)
};

/// The default-mode guard (slice 2, task 4): after each settle, the
/// settled mode is checked on its own exact trajectory (the shadow's
/// judge); a mode that violates its own law is replaced by the LCP's.
struct ModeGuardReport {
    bool enabled = false;
    std::size_t settle_caps = 0;     // settles that hit the round cap, decided by the LCP
    std::size_t checks = 0;          // settles judged
    std::size_t unchecked = 0;       // no exact step for the settled mask
    std::size_t repairs = 0;         // settled mode inconsistent, LCP mode applied
    std::size_t confirmed = 0;       // inconsistent, but the LCP returned the same mode
    std::size_t deferred = 0;        // the LCP's extra ON diodes turn on at their own crossings
    std::vector<Real> repair_times;
    std::vector<std::string> repair_diodes;   // the diode whose law the settle violated
    std::vector<Real> repair_violations;      // its violation, scaled (V)
    ModeShadowReport lcp;            // the repairs' LCP counters
};

/// PED simulation output.
template <class MaskT>
struct PEDResult {
    std::vector<Real> times;
    // add-exact-propagator-strategy 3.3: one contiguous row-major buffer (no heap
    // block per sample); `states[k]` is a read-only Map of row k
    solver::StateTrajectory states;
    // v2.0 Phase 3 item 5 — the mask each sample was recorded
    // under. What lets a post-pass reconstruct the FULL MNA vector
    // (node voltages, source and inductor currents) from the
    // reduced states through the per-mask recovery map — including
    // solver-owned diode bits no timeline replay could recover.
    std::vector<MaskT> sample_masks;
    // The STAMPED-MASK record (the convention every kernel engine's
    // SimulationResult::switch_state_bits uses): step_masks[k] is the
    // mask in force over the integration step that ENDED at sample
    // k, i.e. over (t[k-1], t[k]]. It differs from sample_masks[k]
    // only at a sample where an event fired, because sample_masks
    // holds the POST-event mask integration continues in. Row 0 is
    // the start mask. Weighting step_masks right-hold books every
    // step to the mode that was actually integrated over it.
    std::vector<MaskT> step_masks;
    // The continuous control graph's mode signature beside each mask
    // (sample_cont_sigs / step_cont_sigs: post-event and stamped), 0
    // without one.
    std::vector<Size> sample_cont_sigs;
    std::vector<Size> step_cont_sigs;
    // Sparse companion: at a sample where an event fired, the state
    // at the end of the step BEFORE fire_event_ projected it
    // (pre_event_states[j] belongs to sample pre_event_index[j]).
    // That is the left limit, the state step_masks[k] produced.
    std::vector<std::size_t> pre_event_index;
    solver::StateTrajectory pre_event_states;
    std::vector<EventRecord<MaskT>> event_log;
    std::size_t n_accept = 0;
    std::size_t n_reject = 0;
    std::size_t n_events = 0;
    std::size_t n_exact_steps = 0;   // closed-form LTI propagator
    std::size_t n_output_samples = 0;   // the output rule's samples (no step)
    std::size_t n_predicate_evals = 0;  // exact path (D10)
    // the scan's dip-exit probe at a start past the threshold: runs, and runs that read
    // the predicate back on its admissible side (where the scan then starts)
    std::size_t n_start_probes = 0;
    std::size_t n_start_probe_hits = 0;
    // 3.3 / D10: heap blocks the sample stores (times, states, both masks, the
    // left limits and their index) allocated after the run's reservation
    std::size_t n_alloc_steady = 0;
    Real cpu_time_seconds = Real{0};
    ModeShadowReport mode_shadow;      // mode_selection='shadow' / 'lcp'
    ModeGuardReport mode_guard;        // default mode with the guard on
};

/// Append one sample to a PED result, with both mask conventions.
/// `step_mask` is the mask the step that produced the sample was
/// integrated under; `x_pre` (nullable) is that step's end state when
/// an event at this instant has since modified x.
template <class ResultT, class MaskT>
inline void ped_push_sample(ResultT& result, Real t, const Vector& x,
                            const MaskT& post_mask,
                            const MaskT& step_mask,
                            const Vector* x_pre,
                            Size post_csig = 0,
                            Size step_csig = 0) {
    // 3.3: a full store reallocates at this push (n_alloc_steady counts it)
    result.n_alloc_steady += (result.times.size() == result.times.capacity())
                             + (result.states.rows() == result.states.capacity())
                             + (result.sample_masks.size() == result.sample_masks.capacity())
                             + (result.step_masks.size() == result.step_masks.capacity());
    result.times.push_back(t);
    result.states.push_back(x);
    result.sample_masks.push_back(post_mask);
    result.step_masks.push_back(step_mask);
    if constexpr (requires { result.sample_cont_sigs; result.step_cont_sigs; }) {
        result.sample_cont_sigs.push_back(post_csig);
        result.step_cont_sigs.push_back(step_csig);
    }
    if (x_pre != nullptr) {
        result.n_alloc_steady +=
            (result.pre_event_index.size() == result.pre_event_index.capacity())
            + (result.pre_event_states.rows() == result.pre_event_states.capacity());
        result.pre_event_index.push_back(result.times.size() - 1);
        result.pre_event_states.push_back(*x_pre);
    }
}

/// Reserve a PED result's per-sample stores for `rows` samples of `n` states
/// (3.3): an estimate from the output grid, so the stores grow geometrically
/// past it and never per row (a mask wider than its inline words still copies
/// its own heap words). Capped at 2^20 rows; the state rows are capped again by
/// StateTrajectory::kEagerReserveByteCap.
/// `edge_rows`: the rows the gate's edges add (each splits a step), from
/// ped_edge_rows. The left-limit stores reserve twice those edge rows plus 64
/// (at most `rows`): every gate edge is an event row (a sync buck at dt_max = T
/// stores a left limit on every row) and may bring a diode commutation of its
/// own; other diode events are not estimated and grow geometrically — a
/// reservation is committed memory on Windows, so a circuit with few events
/// must not reserve a left limit per row.
template <class ResultT>
inline void ped_reserve(ResultT& result, Index n, Real span, Real dt_row,
                        Real edge_rows = Real{0}) {
    constexpr Real kCap = Real{1 << 20};
    const Real est = (dt_row > Real{0} ? span / dt_row + Real{2} : Real{2}) + edge_rows;
    // a negative or NaN span (t_end before t: the runners do not refuse it) reserves nothing
    const auto rows = est > Real{0} ? static_cast<std::size_t>(est < kCap ? est : kCap)
                                    : std::size_t{0};
    result.states.set_state_size(n);
    result.pre_event_states.set_state_size(n);
    result.states.reserve(rows);
    result.times.reserve(rows);
    result.sample_masks.reserve(rows);
    result.step_masks.reserve(rows);
    if constexpr (requires { result.sample_cont_sigs; result.step_cont_sigs; }) {
        result.sample_cont_sigs.reserve(rows);
        result.step_cont_sigs.reserve(rows);
    }
    const Real pre = Real{2} * edge_rows + Real{64};
    const auto pre_rows = std::min(rows, static_cast<std::size_t>(pre < kCap ? pre : kCap));
    result.pre_event_states.reserve(pre_rows);
    result.pre_event_index.reserve(pre_rows);
}

/// v2.0 Phase 3 — diode commutation support.
///
/// A System that can reconstruct a node-pair voltage from the
/// reduced state (via the algebraic recovery map) enables the
/// scheduler to own PWL diode bits: predicates locate the crossing,
/// `fire_event_` flips the bit directly, and a zero-time cascade
/// settles diodes that the mask change instantaneously
/// forward-biases (a buck's freewheel diode at gate-off). Systems
/// without it — the hand-rolled demo models — compile exactly as
/// before; every diode path below is `if constexpr`-guarded.
/// Whether the System can step the current mode exactly. The
/// adapter encapsulates HOW (plain e^{At} for DC drive, an
/// augmented oscillator system for sine drive — v2.0 Phase 3
/// item 3), so the scheduler only ever asks for "the state h
/// later".
template <class S>
concept HasExactStep = requires(const S& sys, Real t,
                                  const Vector& x, Real h) {
    { sys.has_exact_step() } -> std::convertible_to<bool>;
    { sys.exact_advance_state(t, x, h) }
        -> std::convertible_to<Vector>;
};

/// Whether the System exposes the dense LTI pair (A, b) — the
/// builder adapters do; the hand-rolled demo models need not.
template <class S>
concept HasABInterface = requires(const S& sys, Real t) {
    { sys.A_matrix() } -> std::convertible_to<const DenseMatrix&>;
    { sys.b_vector(t) } -> std::convertible_to<Vector>;
};

template <class S>
concept HasNodePairVoltage = requires(const S& sys, Real t,
                                        const Vector& x) {
    { sys.node_pair_voltage(Index{0}, Index{0}, t, x) }
        -> std::convertible_to<Real>;
};

/// One PWL diode under scheduler ownership. Mirrors the pwl
/// engine's DiodeEntry census so the two engines cannot drift.
struct SchedulerDiode {
    Size switch_idx;
    Index from;               // anode
    Index to;                 // cathode
    Real g_on;
    Real g_off;
    Real V_th;
    Real V_f;                 // forward drop while ON
    std::string label;        // named, Phase-1 style
    Index var = -1;           // branch form: the solved current's MNA row
    Real R_on = Real{0};      // branch form: its own ON resistance (0: ideal)
    /// An ON branch-form diode is read on its solved current (the complementarity
    /// pair on its own variables: ON the current, OFF v_D). With R_on > 0 the settle
    /// decides it on the conductance twin's band (tol_w / R_on): a located turn-on
    /// leaves v_D's residue / R_on in the current. Read as v_D across its nodes, a
    /// 5 mOhm clamp's turn-off (19 uV) was missed: ON at -3.75 mA for 5867 samples.
    [[nodiscard]] bool reads_current() const noexcept { return var >= 0; }

    [[nodiscard]] models::SwitchedDiode::Params params() const noexcept {
        return {.g_on = g_on, .g_off = g_off, .V_th = V_th, .V_f = V_f};
    }
};

/// A stored sample breaks the PWL diode law: an ON diode carries reverse
/// current, or an OFF one is forward-biased past its threshold, by more
/// than `rel` of that diode's peak over the run (PEDSimulator::check_diode_law,
/// run at the end of every simulate() unless set_diode_law_check(0); Python maps it to DiodeModeInconsistentError).
class DiodeLawViolation : public std::runtime_error {
public:
    DiodeLawViolation(std::string diode, Real t, const std::string& what)
        : std::runtime_error(what), diode_(std::move(diode)), t_(t) {}
    [[nodiscard]] const std::string& diode() const noexcept { return diode_; }
    [[nodiscard]] Real time() const noexcept { return t_; }
private:
    std::string diode_;
    Real t_;
};

/// Whether ``SwitchFn`` has a ``next_edge_after`` fast path.
template <class SwitchFn>
concept HasNextEdge = requires(const SwitchFn& fn, Real t) {
    { fn.next_edge_after(t) } -> std::convertible_to<Real>;
};

/// Whether an infinite `next_edge_after` from `fn` means "no edge" (an oracle
/// the engine built: a constant schedule, a C++ schedule past its last edge,
/// never a control graph's gate, SwitchSchedule::inf_means_no_edge)
/// rather than "unknown" (the schedulers poll every dt_max/10). A user's
/// Python `next_edge_after` is never trusted on +inf (has_edge_oracle() is
/// not read here). Read only when the run asked for it (set_trust_no_edge:
/// simulate() without dt): polling a constant mask placed a hidden 1 us step
/// and sample grid on every run without dt.
template <class SwitchFn>
[[nodiscard]] bool edge_oracle_knows(const SwitchFn& fn) {
    if constexpr (requires { fn.inf_means_no_edge(); }) return fn.inf_means_no_edge();
    else return false;
}

/// The rows an engine-built gate schedule's edges add over `span` from `t`:
/// its first 64 edges, scaled to the span (0 for a gate the engine did not
/// build: a user's Python oracle is never called for an estimate).
template <class SwitchFn>
[[nodiscard]] Real ped_edge_rows(const SwitchFn& fn, Real t, Real span) {
    if constexpr (HasNextEdge<SwitchFn>) {
        if (!(span > Real{0}) || !edge_oracle_knows(fn)) return Real{0};
        Real e = t;
        int k = 0;
        for (; k < 64; ++k) {
            const Real nx = fn.next_edge_after(e);
            if (!std::isfinite(nx) || !(nx > e) || nx >= t + span) break;
            e = nx;
        }
        if (k == 0) return Real{0};
        return k < 64 ? Real(k) : Real(k) * span / (e - t);
    } else {
        (void)fn; (void)t; (void)span;
        return Real{0};
    }
}

/// Whether ``SwitchFn`` has a ``register_zcd_transition`` callback
/// (for Gate 3 body-diode commutation bookkeeping).
template <class SwitchFn>
concept HasZcdRegister = requires(SwitchFn& fn, Real t) {
    { fn.register_zcd_transition(t) } -> std::same_as<void>;
};

/// Cubic Hermite interpolation over ``(t, t+h)`` using FSAL's
/// pre-/post-step derivatives. DOPRI5's FSAL gives ``k1 = f(t, x)``
/// before the step and ``k7 = f(t+h, x_new)`` after at no extra cost.
/// The Hermite cubic through ``(t, x0, k1)`` and ``(t+h, x1, k7)``
/// is order-4 accurate inside [t, t+h], well within DOPRI5's dense-output
/// budget for predicate root-location.
[[nodiscard]] inline Vector hermite_interp(const Vector& x0,
                                              const Vector& x1,
                                              const Vector& k1,
                                              const Vector& k7,
                                              Real h, Real theta) {
    if (theta <= Real{0}) return x0;
    if (theta >= Real{1}) return x1;
    const Real theta_sq = theta * theta;
    const Real theta_cu = theta_sq * theta;
    const Real h00 = Real{2} * theta_cu - Real{3} * theta_sq + Real{1};
    const Real h10 = theta_cu - Real{2} * theta_sq + theta;
    const Real h01 = Real{-2} * theta_cu + Real{3} * theta_sq;
    const Real h11 = theta_cu - theta_sq;
    return h00 * x0 + (h10 * h) * k1 + h01 * x1 + (h11 * h) * k7;
}

/// The exact engine's state at a committed instant (snapshot / resume,
/// add-exact-propagator-strategy session 24). The trajectory between two
/// instants is a pure function of (t, x, mask) and the schedule, so this is
/// everything a resumed run needs to take the same steps (except the output
/// rule's cuts, `output_rtol`: its state ranges are per run and restart at
/// the snapshot instant, so a resumed run with it samples a different grid of
/// the same trajectory; the events and states agree): the gate edges and
/// source corners are asked of their oracles at every step (no cursor), the
/// control ticks carry their integer index in the snapshot's tick fields, and
/// the rest is below. `mask` (the integrated mask, SolverSnapshot::
/// stamped_mask) and `diode_bits` (SolverSnapshot::mask) travel in the
/// snapshot's own fields; `flatten` is the payload of the snapshot's
/// controller block with kind Exact (pickle field 14).
template <class MaskT>
struct ExactResumeState {
    static constexpr Real kVersion = Real{1};
    Real t = Real{0};
    Vector x;                      // the reduced state
    MaskT mask{};                  // integrated at t (a pending gate edge not yet applied)
    MaskT diode_bits{};            // the scheduler's diode latch
    /// A snapshot of another engine: the modes are decided at t as at a start.
    bool decide = false;
    Real last_time_event_t = std::numeric_limits<Real>::quiet_NaN();
    std::int64_t last_fired_index = -1;
    Real last_fired_t = std::numeric_limits<Real>::quiet_NaN();
    Real h = Real{0};              // the numeric path's next step (0: dt_init)
    Real err_prev = Real{1};       // its PI controller's memory
    std::uint64_t step_phase = 0;  // accepted steps mod store_every
    std::vector<Real> fast_t;      // fast samples still ahead (plan_fast_samples_)
    std::vector<std::uint64_t> burst_count;
    std::vector<Real> burst_t0;

    [[nodiscard]] std::vector<Real> flatten() const {
        std::vector<Real> o{kVersion, t, static_cast<Real>(x.size())};
        o.insert(o.end(), x.data(), x.data() + x.size());
        o.insert(o.end(), {last_time_event_t, static_cast<Real>(last_fired_index), last_fired_t,
                           h, err_prev, static_cast<Real>(step_phase),
                           static_cast<Real>(fast_t.size())});
        o.insert(o.end(), fast_t.begin(), fast_t.end());
        o.push_back(static_cast<Real>(burst_count.size()));
        for (std::size_t i = 0; i < burst_count.size(); ++i) {
            o.push_back(static_cast<Real>(burst_count[i]));
            o.push_back(burst_t0[i]);
        }
        return o;
    }

    /// Reads `flatten`'s layout; a truncated, padded or foreign payload is
    /// refused by name (never a silent partial resume).
    static ExactResumeState unflatten(const std::vector<Real>& v) {
        std::size_t k = 0;
        const auto next = [&]() {
            if (k >= v.size()) {
                throw std::invalid_argument(
                    "dsed(resume_from=...): the snapshot's exact-engine payload is truncated");
            }
            return v[k++];
        };
        // a count or index read from the payload: an integer the payload can hold
        // (a NaN or out-of-range value is refused, never cast)
        const auto count = [&]() {
            const Real c = next();
            if (!(c >= Real{0}) || c != std::floor(c) || c > static_cast<Real>(v.size())) {
                throw std::invalid_argument(
                    "dsed(resume_from=...): the snapshot's exact-engine payload is corrupt");
            }
            return static_cast<std::size_t>(c);
        };
        const auto integer = [&]() {   // a non-negative counter (< 2^53)
            const Real c = next();
            if (!(c >= Real{0}) || c != std::floor(c) || c > Real{9007199254740992.0}) {
                throw std::invalid_argument(
                    "dsed(resume_from=...): the snapshot's exact-engine payload is corrupt");
            }
            return c;
        };
        ExactResumeState s;
        if (next() != kVersion) {
            throw std::invalid_argument(
                "dsed(resume_from=...): the snapshot's exact-engine payload has a version "
                "this Pulsim does not read");
        }
        s.t = next();
        s.x.resize(static_cast<Index>(count()));
        for (Index i = 0; i < s.x.size(); ++i) s.x[i] = next();
        s.last_time_event_t = next();
        {
            const Real f = next();
            if (!(f >= Real{-1}) || f != std::floor(f) || f > Real{2147483647}) {
                throw std::invalid_argument(
                    "dsed(resume_from=...): the snapshot's exact-engine payload is corrupt");
            }
            s.last_fired_index = static_cast<std::int64_t>(f);
        }
        s.last_fired_t = next();
        s.h = next();
        s.err_prev = next();
        s.step_phase = static_cast<std::uint64_t>(integer());
        s.fast_t.resize(count());
        for (auto& f : s.fast_t) f = next();
        const std::size_t nb = count();
        for (std::size_t i = 0; i < nb; ++i) {
            s.burst_count.push_back(static_cast<std::uint64_t>(integer()));
            s.burst_t0.push_back(next());
        }
        if (k != v.size()) {
            throw std::invalid_argument(
                "dsed(resume_from=...): the snapshot's exact-engine payload has trailing values");
        }
        return s;
    }
};

/// Path-Based Event-Driven scheduler (Gate 3 port).
///
/// Templated on `System` (the ODE source — provides rhs + set_mask)
/// and `SwitchFn` (mask schedule — provides operator()(t) and
/// optionally next_edge_after(t), register_zcd_transition(t)).
/// MaskT is deduced from `decltype(switch_fn(0.0))`.
template <class System, class SwitchFn>
class PEDSimulator {
public:
    using MaskT = std::invoke_result_t<SwitchFn, Real>;

    PEDSimulator(System& system,
                  SwitchFn switch_fn,
                  PIController controller = PIController{},
                  EventPredictor predictor = EventPredictor{},
                  Real dt_init = Real{1e-9},
                  Real dt_max = Real{1e-5},
                  std::size_t store_every = 1,
                  StateProjectionFn state_projection = nullptr)
        : system_{system},
          switch_fn_{std::move(switch_fn)},
          controller_{std::move(controller)},
          predictor_{std::move(predictor)},
          dt_init_{dt_init},
          dt_max_{dt_max},
          store_every_{store_every},
          state_projection_{std::move(state_projection)} {}

    /// Run the simulation from ``t = 0`` to ``t = t_end``, or from the
    /// committed instant `resume` describes (its t, state, mode and schedule
    /// position: `x0` is then ignored). The run's end state is `final_state()`.
    [[nodiscard]] PEDResult<MaskT> simulate(const Vector& x0, Real t_end,
                                            const ExactResumeState<MaskT>* resume = nullptr) {
        if constexpr (requires { system_.begin_run(); }) system_.begin_run();
        probe_t_end_ = t_end;
        last_time_event_t_ = Real{0};   // the start samples the gates like a landed edge
        many_fires_ = false;
        // the old window starts at the run's start (a resume or a re-run: laxer, never stricter)
        std::fill(fires_win_n_.begin(), fires_win_n_.end(), Size{0});
        std::fill(fires_win_t0_.begin(), fires_win_t0_.end(),
                  resume != nullptr ? resume->t : Real{0});
        using clock = std::chrono::high_resolution_clock;
        const auto t0_wall = clock::now();

        Vector x = resume != nullptr ? resume->x : x0;
        Real t = resume != nullptr ? resume->t : Real{0};
        Real h = dt_init_;
        std::size_t step_idx = 0;
        if (resume != nullptr) {
            last_time_event_t_ = resume->decide ? t : resume->last_time_event_t;
            last_fired_index_ = static_cast<int>(resume->last_fired_index);
            last_fired_t_ = resume->last_fired_t;
            if (resume->h > Real{0}) h = resume->h;
            controller_.set_err_prev(resume->err_prev);
            step_idx = static_cast<std::size_t>(resume->step_phase);
            fast_t_ = resume->fast_t;
            fast_k_ = 0;
            if (resume->burst_count.size() == diode_burst_count_.size()) {
                for (std::size_t i = 0; i < diode_burst_count_.size(); ++i) {
                    diode_burst_count_[i] = static_cast<Size>(resume->burst_count[i]);
                    diode_burst_t0_[i] = resume->burst_t0[i];
                }
            } else {
                std::fill(diode_burst_t0_.begin(), diode_burst_t0_.end(), t);
            }
            if (has_diodes_) diode_bits_ = resume->diode_bits;
        }
        if constexpr (requires { system_.set_max_step(dt_max_); }) {
            system_.set_max_step(dt_max_);
        }
        if constexpr (requires { system_.gauge_capable(); }) {
            gauge_capable_ = system_.gauge_capable();
            gauge_q_t0_.clear();   // a rebuilt mode reuses its address: no rows from an earlier run
        }
        if constexpr (requires { system_.set_horizon(t_end); }) {
            system_.set_horizon(t_end);
        }
        start_time_events_(t, t_end);
        if constexpr (requires { system_.has_continuous(); }) {
            if (system_.has_continuous() && resume == nullptr) {
                system_.set_mask(effective_mask_(switch_fn_(t)));
                system_.settle_continuous_at(t, x, /*settle_cmp=*/true);
            }
        }
        MaskT mask = resume != nullptr ? resume->mask : effective_mask_(switch_fn_(t));
        system_.set_mask(mask);
        // A diode may be forward-biased already at t = 0 (a
        // rectifier powered on mid-cycle). Settle before the first
        // step rather than integrating an inconsistent mode.
        RK45State rk_state;
        PEDResult<MaskT> result;
        ped_reserve(result, static_cast<Index>(x.size()), t_end - t,
                    dt_out_ > Real{0} ? dt_out_ : dt_max_ * static_cast<Real>(store_every_),
                    ped_edge_rows(switch_fn_, t, t_end - t));
        law_settled_.clear();
        law_exit_.clear();
        drift_seen_ = false;
        drift_exit_.assign(predictor_.size(),
                           {std::numeric_limits<Real>::quiet_NaN(), Real{0}});
        // a run that threw inside fire_event_ must not leak its event context
        settle_decisions_ = false;
        start_decision_ = false;
        has_event_sample_ = false;
        loc_dx_on_ = false;
        // the output rule's state is per run: a resumed run rebuilds it (its
        // state range restarts at the snapshot instant), nothing is carried
        output_lo_.resize(0);
        output_ylo_.resize(0);
        output_count_ = output_events_ = n_output_capped_ = n_output_unbounded_ = n_output_floored_ = 0;
        output_work_.n_g_pass = output_work_.n_g_skip = 0;
        n_output_inconsistent_ = 0;
        output_work_.reset_flow();
        output_floor_row_.resize(0);
        output_pend_ = output_jump_ = false;
        n_projections_ = 0;
        projection_max_.resize(0);
        projections_.clear();
        proj_pending_ = false;
        proj_t_ = std::numeric_limits<Real>::quiet_NaN();
        output_total_ = 0;
        output_budget_t_ = std::numeric_limits<Real>::quiet_NaN();
        if (resume == nullptr) {
            MaskT m0 = system_.current_mask();
            const MaskT prev0 = diode_bits_;
            const MaskT old0 = m0;
            start_decision_ = true;
            const std::size_t start_mark = reinit_log_size_();
            const Vector x_given = x;
            decide_modes_(t, x, m0, old0, prev0, old0, result);
            start_decision_ = false;
            // a projection that moved the given state is a reported jump, never silent
            if constexpr (requires { system_.record_start_projection(t, x_given, x, start_mark, Real{0}); })
                system_.record_start_projection(t, x_given, x, start_mark,
                                                split_off_ ? Real{0} : projection_threshold_(t));
            else if constexpr (requires { system_.record_start_projection(t, x_given, x, start_mark); })
                system_.record_start_projection(t, x_given, x, start_mark);
            // The ticks at t = 0 run before the first sample; the gate is
            // sampled again with what they wrote.
            if (run_due_ticks_(t, x)) {
                if constexpr (requires { system_.has_continuous(); }) {
                    if (system_.has_continuous()) {
                        system_.invalidate_continuous_constants();
                        system_.settle_continuous_at(t, x, /*settle_cmp=*/true);
                    }
                }
                fire_event_(t, "control_tick", PredicateType::GateEdge, x, rk_state, result);
            }
        }
        // A resume's row 0 is the landing's row of the uninterrupted run: the
        // left limit and the mask it was integrated under, then the event.
        Vector x_left;
        MaskT m_left = system_.current_mask();
        bool landed = false;
        if (resume != nullptr) {
            // the hooks see the committed instant first: an edge the first run
            // left at its t_end is an event of THIS run (its switching energy)
            if constexpr (std::is_same_v<MaskT, topology::SwitchStateMask>) {
                if (hooks_ != nullptr) hooks_->start(x, system_.current_mask());
            }
            x_left = x;
            landed = resume_landing_(t, x, rk_state, result, resume->decide);
        }
        run_due_monitors_(t, x);
        if constexpr (std::is_same_v<MaskT, topology::SwitchStateMask>) {
            if (hooks_ != nullptr && resume == nullptr) hooks_->start(x, system_.current_mask());
        }
        if constexpr (requires { system_.has_continuous(); }) {
            if (system_.has_continuous()) {
                system_.sync_continuous_signals(t, x, /*record=*/true);
                arm_continuous_predicates_();
            }
        }
        const Size csig0 = current_csig_();
        ped_push_sample(result, t, x, system_.current_mask(),
                        landed ? m_left : system_.current_mask(),
                        landed ? &x_left : nullptr,
                        csig0, csig0);
        out_t0_ = t;   // 17.1: row 0 is the grid's first instant
        out_k_ = 1;
        // Stamped-mask bookkeeping for the step being taken (see
        // PEDResult::step_masks). Captured after the zero-length
        // gate-edge branch, which fires without storing a sample.
        MaskT step_mask = system_.current_mask();
        Size step_csig = csig0;
        bool step_fired = false;
        Vector x_pre_event;

        auto f = [this](Real tau, const Vector& xx) -> Vector {
            return system_.rhs(tau, xx);
        };

        while (t < t_end) {
            if (result.n_accept + result.n_reject > max_steps_) {
                throw ConvergenceFailure(ConvergenceKind::MaxSteps, t, "",
                    "PEDSimulator: exceeded max-step cap" + ring_note_(t, result.n_events));
            }
            if (result.times.size() > kRingRows_ && many_fires_) [[unlikely]]
                ring_rows_check_(t, result.n_events);

            // 0. A control tick not taken at a landing (a run that sits
            // on its instant): run it and sample the gate again.
            if (output_pend_ && tick_due_(t)) output_flush_(t, x, result);
            if (run_due_ticks_(t, x)) {
                const MaskT before = system_.current_mask();
                if constexpr (requires { system_.has_continuous(); }) {
                    if (system_.has_continuous()) {
                        system_.invalidate_continuous_constants();
                        system_.settle_continuous_at(t, x, /*settle_cmp=*/false);
                    }
                }
                rk_state.invalidate();
                fire_event_(t, "control_tick", PredicateType::GateEdge, x, rk_state, result);
                if constexpr (requires { system_.has_continuous(); }) {
                    if (system_.has_continuous()) {
                        arm_continuous_predicates_();
                    }
                }
                plan_fast_samples_(t, !(system_.current_mask() == before));
            }
            run_due_monitors_(t, x);

            // 1. Next time event from the queue: gate edge, source corner, tick
            Real t_sw = t_end;
            Real t_gate = next_gate_edge_(t, t_end, t_sw);
            // an edge a few ulps before t_end is t_end (scheduler_auto.hpp); ulps
            // only: the 1e-12 s floor swallowed a 1 ps pulse ending a period run
            if (t_gate < t_end && near_time(t_gate, t_end, Real{0})) t_gate = t_end;
            const Real t_target = std::min({t_gate, t_end, queue_.next_of(events::Kind::ControlTick)});
            // a source corner is landed on exactly: a single-shot pulse
            // read one ulp early would keep its old piece for a step
            const bool at_corner = t_gate < t_sw;

            // 2. Propose step capped at next gate
            Real h_use = std::min({h, dt_max_, t_target - t});
            if (h_use <= Real{0}) {
                // Sitting exactly on a gate edge — fire it.
                if (output_pend_) output_flush_(t, x, result);
                if (t_gate < t_end) {
                    const MaskT before = system_.current_mask();
                    corner_event_ = at_corner ? 2 : 0;
                    fire_event_(t_gate, "gate_edge", PredicateType::GateEdge,
                                  x, rk_state, result);
                    t = t_gate;
                    plan_fast_samples_(t, at_corner || !(system_.current_mask() == before));
                }
                continue;
            }
            step_mask = system_.current_mask();
            step_csig = current_csig_();
            step_fired = false;
            const Real t_step0 = t;

            // 2b. v2.0 Phase 3 item 2 — EXACT segment stepping.
            //
            // Between events a PWL circuit with DC sources is
            // autonomous LTI, and its trajectory has a closed form
            // valid for ANY h. This is what removes the stability
            // limit that ground the DCM buck to h ≈ 2e-10 even with
            // the state sitting exactly at the idle mode's
            // equilibrium — no error controller fixes a stability
            // bound. Steps are still capped at dt_max so the
            // recorded waveform keeps its resolution, and predicates
            // are located on the ANALYTIC trajectory (sharper than
            // the RK45 path's Hermite interpolant). nullptr —
            // time-varying sources, or a defective eigenbasis for
            // this mask — falls through to the numeric path below,
            // which remains correct everywhere.
            if constexpr (HasExactStep<System>) {
                if (!system_.has_exact_step()) {
                    // 13.2: engine='exact' refuses a numeric segment unless allowed
                    if constexpr (requires { system_.refuse_implicit_step(t); }) {
                        system_.refuse_implicit_step(t);
                    }
                }
                if (system_.has_exact_step()) {
                    Real h_ex = std::min(dt_max_, t_target - t);
                    // 10.1 / 10.2 (D8): the fixed-step form steps the grid k·dt_max; a step
                    // cut by an event or an edge reaches the next grid point exactly (modal)
                    if (fixed_step_) [[unlikely]] {
                        fixed_g_next_ = grid_after_(t);
                        h_ex = std::min(fixed_g_next_, t_target) - t;
                    }
                    while (fast_k_ < fast_t_.size()
                           && (fast_t_[fast_k_] <= t || near_time(t, fast_t_[fast_k_]))) {
                        ++fast_k_;
                    }
                    if (fast_k_ < fast_t_.size()) {
                        h_ex = std::min(h_ex, fast_t_[fast_k_] - t);
                    }
                    // the junction loop's heat lands at each step's end (state_kick_), so a
                    // sample read inside a step would miss it: there the rule's samples are
                    // steps (0.04 K of a 7.5 K rise missed otherwise)
                    const bool out_steps = output_rtol_ > Real{0} && static_cast<bool>(state_kick_);
                    if (out_steps) h_ex = output_step_(t, x, h_ex, result.n_events, t_target);
                    // no sliver step short of the edge (scheduler_auto.hpp)
                    if (h_ex < t_target - t && near_time(t + h_ex, t_target)) {
                        // a rule-cut step is not stretched past its bound: halve the rest
                        h_ex = out_steps && output_certified_
                                   ? std::min(h_ex, Real{0.5} * (t_target - t)) : t_target - t;
                    }
                    const MaskT mask_before = system_.current_mask();
                    // a whole grid cell from a grid point: x <- Phi x + Gamma of (mask, dt_max)
                    // (its length g_next - t is dt_max to an ulp of t)
                    if (!(fixed_step_ && fixed_pair_step_(t, x, h_ex))) advance_(t, x, h_ex, x_new_);

                    std::optional<PredicateEvent> evt;
                    if (predictor_.size() > 0) {
                        evt = locate_event_exact_(t, x, h_ex, x_new_,
                                                  result);
                    }
                    if (dt_out_ > Real{0}) [[unlikely]]
                        output_grid_inside_(t, x, evt ? evt->t_event : t + h_ex, mask_before, result);
                    // the output rule's samples inside the step, read from its start
                    // (the step itself is the rule-free one: F-6-7). F-X-4: the step's
                    // start may be a deferred end (output_pend_): when the chord from the
                    // last stored sample covers this step too nothing is stored; else that
                    // start is stored first. out_defer: the step's end is covered (certified).
                    bool out_defer = false;
                    // F-X-7: the sample stored at an event is its LEFT limit, so a recovered
                    // row that jumps there (a bridge's bus, 132.6 -> 173.1 V) was drawn as a
                    // ramp to the next stored sample, 4 us away. Under the rule the flow just
                    // past the event is a sample too, placed by the rule's own chord from the
                    // right limit and at most 2 ps out (the shortest step near_time tells
                    // apart: a later one draws the jump as a ramp again; a fixed 2 ps left a
                    // 1 ns mode 59x off the chord); a step too short to hold 2 ps keeps its end.
                    bool out_keep_end = false;
                    Real out_from = std::numeric_limits<Real>::quiet_NaN();   // the rule's chords start past it
                    if (output_rtol_ > Real{0} && output_jump_) {
                        output_jump_ = false;
                        const Real h_sep = Real{2} * std::max(Real{1e-12},
                            Real{8} * std::numeric_limits<Real>::epsilon() * std::abs(t));
                        const Real t1 = evt ? evt->t_event : t + h_ex;
                        out_keep_end = !(t + h_sep < t1) || near_time(t + h_sep, t1);
                        if (!out_keep_end) {
                            // counted in the interval's cap and the run's budget; floored at
                            // output_step_'s 128 eps |t|
                            const Real te = t + output_step_(t, x, h_sep, result.n_events, t_target);
                            advance_(t, x, te - t, output_x_);
                            const MaskT m = system_.current_mask();
                            const Size csig = current_csig_();
                            ped_push_sample(result, te, output_x_, m, m, nullptr, csig, csig);
                            ++result.n_output_samples;
                            out_from = te;
                        }
                    }
                    if (output_rtol_ > Real{0} && !out_steps) {
                        const Real t1 = evt ? evt->t_event : t + h_ex;
                        if (output_pend_) {
                            if (!evt) {
                                const Real ts = result.times.back();
                                output_from_ = result.states.back();   // a reused buffer
                                const Real d = output_step_(ts, output_from_, t1 - ts,
                                                            result.n_events, t_target, false);
                                out_defer = output_certified_ && !(d < t1 - ts);
                                // the chord ends at the run's chained state, not at the flow
                                // from ts the bound saw: their gap must stay at rounding level
                                if (out_defer) {
                                    advance_(ts, output_from_, t1 - ts, output_end_);
                                    out_defer = ((x_new_ - output_end_).cwiseAbs().array()
                                                 <= Real{1e-3} * output_tol_.array()).all();
                                    // and on the recovered rows (a high-impedance node reads
                                    // the gap times its impedance)
                                    if constexpr (requires { system_.recover_from_state(); })
                                        if (out_defer && output_work_.ty.size()
                                                             == system_.recover_from_state().rows())
                                            out_defer = ((system_.recover_from_state() * (x_new_ - output_end_))
                                                             .cwiseAbs().array()
                                                         <= (Real{1e-3} * output_work_.ty)
                                                                .cwiseMax(output_work_.tyf).array()).all();
                                }
                            }
                            if (!out_defer) output_flush_(t, x, result);
                        }
                        if (!out_defer)
                            out_defer = push_output_samples_(t, x, t1, result.n_events, t_target, result,
                                                             out_from)
                                        && !evt;
                        if (out_keep_end) out_defer = false;
                    }
                    bool out_transparent = !evt;   // the end's fire (if any) moved nothing
                    // An event at the very end of the step fires too:
                    // the next step starts past the crossing and could
                    // never see it again.
                    if (evt.has_value()) {
                        t = evt->t_event;
                        last_fired_index_ = evt->pred_index;
                        last_fired_t_ = t;
                        x = x_evt_;
                        x_pre_event = x;
                        step_fired = true;
                        // a located diode root's law-check allowance (one flag test per
                        // event on a run without one)
                        if (drift_seen_)
                            note_fired_exit_(t, evt->pred_index, evt->aux_index, mask_before);
                        fire_event_(t, *evt->name, evt->type, x,
                                     rk_state, result,
                                     evt->aux_index);
                        plan_fast_samples_(t, !(system_.current_mask() == mask_before));
                    } else {
                        t += h_ex;
                        if (fixed_step_ && near_time(t, fixed_g_next_)) [[unlikely]] t = fixed_g_next_;   // on the grid
                        x.swap(x_new_);
                        const bool on_edge = t_gate < t_end && near_time(t, t_gate);
                        if (on_edge || tick_due_(t)) {
                            if (on_edge && at_corner) t = t_gate;
                            x_pre_event = x;
                            step_fired = true;
                            const bool ticked = run_due_ticks_(t, x);   // a tick at the edge's instant first (D2)
                            if constexpr (requires { system_.has_continuous(); }) {
                                if (ticked && system_.has_continuous()) {
                                    system_.invalidate_continuous_constants();
                                    system_.settle_continuous_at(t, x, /*settle_cmp=*/false);
                                }
                            }
                            corner_event_ = on_edge && at_corner ? 2 : (ticked ? 1 : 0);
                            fire_event_(on_edge ? t_gate : t, on_edge ? "gate_edge" : "control_tick",
                                          PredicateType::GateEdge,
                                          x, rk_state, result);
                            if constexpr (requires { system_.has_continuous(); }) {
                                if (ticked && system_.has_continuous()) {
                                    arm_continuous_predicates_();
                                }
                            }
                            // a poll landing of a gate that names no edge, which changed
                            // nothing: the chord across it stays one LTI piece (F-X-4)
                            out_transparent = on_edge && !at_corner && !ticked
                                              && system_.current_mask() == mask_before
                                              && (x.array() == x_pre_event.array()).all()
                                              && !(out_defer && corner_at_(t));
                            plan_fast_samples_(
                                t, (on_edge && at_corner)
                                       || !(system_.current_mask() == mask_before));
                        }
                    }
                    rk_state.invalidate();
                    ++result.n_accept;
                    ++result.n_exact_steps;
                    hook_accepted_(t_step0, t, step_fired ? x_pre_event : x, step_mask);
                    // a kick (heat on the thermal states) is a jump the LTI chord does not see
                    const bool kicked = state_kick_ && state_kick_(x, step_fired ? &x_pre_event : nullptr);
                    if (kicked) output_work_.reset_flow();   // a jump the flow's z̈ does not see
                    ++step_idx;
                    // F-X-4: under the output rule an end the chord from the last stored
                    // sample covers is not stored (stored later only if a chord needs it)
                    if (out_defer && out_transparent && !kicked && t < t_end && !near_time(t, t_end)) {
                        output_pend_ = true;
                    } else if (dt_out_ > Real{0} ? output_grid_row_(t) || step_fired   // events stay rows
                                                 : step_idx % store_every_ == 0) {
                        output_pend_ = false;
                        if constexpr (requires { system_.has_continuous(); }) {
                            if (system_.has_continuous()) system_.sync_continuous_signals(t, x, !step_fired);
                        }
                        ped_push_sample(result, t, x,
                                        system_.current_mask(), step_mask,
                                        step_fired ? &x_pre_event
                                                   : nullptr,
                                        current_csig_(), step_csig);
                        if (step_fired && has_event_sample_)
                            law_settled_.emplace_back(result.times.size() - 1, event_sample_);
                    }
                    has_event_sample_ = false;
                    continue;
                }
            }

            if (dt_out_ > Real{0}) [[unlikely]]
                output_grid_refuse_(t, "this segment is integrated numerically (no exact step), "
                                       "and the output grid reads the exact flow only");
            if (output_pend_) output_flush_(t, x, result);   // a numeric step stores its own ends
            output_jump_ = false;
            // 3. Snapshot k1 BEFORE step (needed for Hermite backtrack
            // when a predicate fires inside the step).
            const bool need_pred_scan = (predictor_.size() > 0);
            Vector k1_pre;
            if (need_pred_scan) {
                if (rk_state.fsal_valid()) {
                    k1_pre = *rk_state.k1;
                } else {
                    k1_pre = system_.rhs(t, x);
                }
            }

            // 4. DOPRI5 step (FSAL)
            auto [x_new, err] = step(f, t, x, h_use, rk_state);

            // 4b. Finite-value guard (GUI integration findings T1.3).
            // If `f(t, x)` or any RK stage produced NaN/Inf — possibly
            // because the LTI A matrix for the current mask is so
            // ill-conditioned that A·x overflows, or because a Python
            // b_extra_fn divided by zero — `x_new`/`err` propagates
            // it. Pre-fix the controller would treat e=NaN as "reject"
            // (NaN comparisons always false), shrink h, retry, and
            // after `max_rejects` fire an unhelpful generic
            // `5 consecutive rejections (err=nan, h=...)` error.
            //
            // We now detect the NaN/Inf at the RK45 level, log a
            // dedicated nan_streak_ counter, and after `kNanMaxStreak`
            // throw an actionable error pointing the caller at the
            // common root causes. On non-streak NaN we still shrink
            // dt and retry — same as a regular step rejection.
            if (!is_all_finite_(x_new) || !is_all_finite_(err)) {
                rk_state.invalidate();
                ++nan_streak_;
                ++result.n_reject;
                if (nan_streak_ >= kNanMaxStreak) {
                    throw ConvergenceFailure(ConvergenceKind::NaN, t, "",
                        nan_error_message_(t, h_use, "RK45"));
                }
                // Aggressive shrink — a NaN step usually means
                // the current dt is way too coarse for the dynamics
                // at this mask, or the dynamics are uncomputable
                // (singular A). Halve h_use and retry; if the
                // shrink hits dt_min, kNanMaxStreak will bail us out.
                h = std::max(h_use * Real{0.1}, Real{1e-18});
                continue;
            }
            nan_streak_ = 0;

            // 5. PI accept/reject
            auto [accepted, h_next] = controller_.accept(err, x, x_new, h_use);
            if (!accepted) {
                rk_state.invalidate();
                h = h_next;
                ++result.n_reject;
                continue;
            }

// v2.0 Phase 3 — progress guard. An explicit RK45 whose
            // average step has collapsed a thousandfold below dt_max
            // is resolving a time constant it will never finish —
            // the canonical case is a PWL diode turning off into
            // discontinuous conduction, where the idle mode's
            // L·g_off time constant is ~1e-13 s. Burning the
            // 10M-step cap in silence tells the user nothing, so
            // check the CLOCK, not the step size: every 100k steps,
            // simulated time must have advanced by at least
            // 100·dt_max (or a tenth of the run, whichever is
            // smaller).
            if (result.n_accept + result.n_reject
                >= progress_next_check_) {
                const Real need = std::min(dt_max_ * Real{100},
                                            t_end / Real{10});
                if (t - progress_t_mark_ < need) {
                    std::string hint;
                    if constexpr (HasNodePairVoltage<System>) {
                        if (has_diodes_) {
                            hint =
                                " The usual cause with PWL diodes "
                                "is DISCONTINUOUS CONDUCTION: at "
                                "turn-off the circuit enters an "
                                "idle mode whose time constant is "
                                "L*g_off (~1e-13 s), which an "
                                "explicit integrator must resolve "
                                "step by step. The event "
                                "projection (Phase-3 item 2) "
                                "normally removes that mode at the "
                                "commutation; seeing this error "
                                "means it is disabled or declined "
                                "(defective eigenbasis). Use the "
                                "default engine (engine='pwl'), "
                                "whose implicit solver holds DCM "
                                "regardless.";
                        }
                    }
                    throw ConvergenceFailure(ConvergenceKind::NoProgress, t, "",
                        "PEDSimulator: no meaningful progress — "
                        "100000 steps advanced simulated time by "
                        "only " + std::to_string(t
                            - progress_t_mark_)
                        + " s (t = " + std::to_string(t)
                        + "). The integrator is grinding on a "
                        "time constant far below dt_max and will "
                        "not recover." + ring_note_(t, result.n_events) + hint);
                }
                progress_t_mark_ = t;
                progress_next_check_ =
                    result.n_accept + result.n_reject + Size{100000};
            }

            // 6. Post-step predicate scan for diode/ZCD events.
            // rk_state.k1 now holds k7 of the just-taken step (FSAL).
            std::optional<Real> t_pred;
            const std::string* p_name = nullptr;
            PredicateType p_type = PredicateType::Custom;
            Vector x_pred;
            int p_aux = -1;
            int p_index = -1;
            if (need_pred_scan) {
                const Vector& k7 = *rk_state.k1;
                auto evt = locate_event_in_step_(t, x, t + h_use, x_new,
                                                    k1_pre, k7, h_use);
                if (evt.has_value()) {
                    t_pred = evt->t_event;
                    p_name = evt->name;
                    p_type = evt->type;
                    x_pred = std::move(evt->x_at_event);
                    p_aux = evt->aux_index;
                    p_index = evt->pred_index;
                }
            }

            if (t_pred.has_value()
                && *t_pred < t + h_use - Real{1e-15}) {
                // ^ absolute on purpose: a RELATIVE margin here
                // WIDENS the window in which a root at the step
                // end is discarded (event silently lost until
                // recross — adversarial-review finding P0-R4).
                // The proper fix (fire terminal-band roots) is
                // part of the Phase-3 event-queue overhaul.
                // Predicate fired strictly inside the step — backtrack.
                t = *t_pred;
                last_fired_index_ = p_index;
                last_fired_t_ = t;
                x = std::move(x_pred);
                x_pre_event = x;
                step_fired = true;
                fire_event_(t, *p_name, p_type, x, rk_state, result,
                             p_aux);
                // After event: PI is reset, FSAL invalid. Pick a small h
                // to restart the new mask's dynamics safely.
                h = std::max(dt_init_, std::min(h_next, h_use));
                ++result.n_accept;
            } else {
                // Commit full step
                t += h_use;
                x = std::move(x_new);
                h = h_next;
                ++result.n_accept;

                // 7. Did we land on a gate edge or a control tick?
                const bool on_edge = t_gate < t_end && near_time(t, t_gate);
                if (on_edge || tick_due_(t)) {
                    if (on_edge && at_corner) t = t_gate;
                    x_pre_event = x;
                    step_fired = true;
                    const bool ticked = run_due_ticks_(t, x);   // D2: tick first
                    if (ticked) {
                        rk_state.invalidate();
                        if constexpr (requires { system_.has_continuous(); }) {
                            if (system_.has_continuous()) {
                                system_.invalidate_continuous_constants();
                                system_.settle_continuous_at(t, x, /*settle_cmp=*/false);
                            }
                        }
                    }
                    corner_event_ = on_edge && at_corner ? 2 : (ticked ? 1 : 0);
                    fire_event_(on_edge ? t_gate : t, on_edge ? "gate_edge" : "control_tick",
                                  PredicateType::GateEdge,
                                  x, rk_state, result);
                    if constexpr (requires { system_.has_continuous(); }) {
                        if (ticked && system_.has_continuous()) {
                            arm_continuous_predicates_();
                        }
                    }
                }
            }

            // 8. Record
            hook_accepted_(t_step0, t, step_fired ? x_pre_event : x, step_mask);
            if (state_kick_ && state_kick_(x, step_fired ? &x_pre_event : nullptr)) {
                rk_state.invalidate();   // FSAL's k1 was f(t, x) before the correction
            }
            ++step_idx;
            if (step_idx % store_every_ == 0) {
                if constexpr (requires { system_.has_continuous(); }) {
                    if (system_.has_continuous()) system_.sync_continuous_signals(t, x, !step_fired);
                }
                ped_push_sample(result, t, x, system_.current_mask(),
                                step_mask,
                                step_fired ? &x_pre_event : nullptr,
                                current_csig_(), step_csig);
            }
        }

        run_due_monitors_(t, x);   // instants inside the last step
        // Final state
        if constexpr (requires { system_.has_continuous(); }) {
            if (system_.has_continuous()) system_.sync_continuous_signals(t, x, false);
        }
        if (result.times.back() != t) {
            ped_push_sample(result, t, x, system_.current_mask(),
                            step_mask,
                            step_fired ? &x_pre_event : nullptr,
                            current_csig_(), step_csig);
        }
        {   // the committed end instant (snapshot / resume)
            auto& f = final_;
            f = ExactResumeState<MaskT>{};
            f.t = t;
            f.x = x;
            f.mask = system_.current_mask();
            f.diode_bits = diode_bits_;
            f.last_time_event_t = last_time_event_t_;
            f.last_fired_index = last_fired_index_;
            f.last_fired_t = last_fired_t_;
            f.h = h;
            f.err_prev = controller_.err_prev();
            f.step_phase = step_idx % store_every_;
            if (fast_k_ < fast_t_.size()) {
                f.fast_t.assign(fast_t_.begin() + static_cast<std::ptrdiff_t>(fast_k_), fast_t_.end());
            }
            f.burst_count.assign(diode_burst_count_.begin(), diode_burst_count_.end());
            f.burst_t0 = diode_burst_t0_;
        }
        // Every run is checked (review of slice 5: gating it on the event
        // projection, off by default, skipped every plain C++ caller). A period
        // map run (periodic_steady_state, the orbit kernel) starts from Newton
        // trial states and is judged by its own residual: those callers set
        // set_diode_law_check(0).
        if constexpr (HasNodePairVoltage<System>) check_diode_law(result);

        const auto t1_wall = clock::now();
        result.cpu_time_seconds =
            std::chrono::duration<Real>(t1_wall - t0_wall).count();
        return result;
    }

// ----- v2.0 Phase 3: diode commutation (builder path) ----------
    //
    // Hands the scheduler ownership of the PWL diode bits. Only
    // meaningful when System satisfies HasNodePairVoltage (the
    // native builder adapter with the recovery map); the demo
    // systems never call this and compile unchanged.
    void enable_diode_commutation(MaskT diode_owned,
                                    MaskT initial_bits,
                                    std::vector<SchedulerDiode> ds)
        requires HasNodePairVoltage<System> {
        diode_owned_ = std::move(diode_owned);
        diode_bits_ = std::move(initial_bits);
        diodes_ = std::move(ds);
        has_diodes_ = !diodes_.empty();
        diode_burst_count_.assign(diodes_.size(), Size{0});
        diode_burst_t0_.assign(diodes_.size(), Real{0});
        diode_ring_.assign(diodes_.size(), {std::numeric_limits<Real>::quiet_NaN(),
                                            std::numeric_limits<Real>::quiet_NaN()});
        fires_win_n_.assign(diodes_.size(), Size{0});
        fires_win_t0_.assign(diodes_.size(), Real{0});
    }

    /// add-complementarity-mode-selection D12 stage 1: after every
    /// settle, pose the LCP (step h_e) on the same held state and record
    /// the disagreements. Today's settle still decides: the run's
    /// numbers do not change.
    void enable_mode_shadow(Real h_e)
        requires HasNodePairVoltage<System> {
        shadow_.enabled = true;
        shadow_.h_e = h_e;
    }

    /// D12 stage 2, mode_selection='lcp': the LCP decides the diode mode
    /// at t = 0 and at every event, replacing the settle. `cls` is the
    /// circuit's structural passivity (D3), `engine` the name refusals
    /// carry.
    void enable_mode_lcp(Real h_e, events::PassivityClass cls)
        requires HasNodePairVoltage<System> {
        lcp_decides_ = true;
        shadow_.h_e = h_e;
        passivity_ = std::move(cls);
    }

    /// mode_selection='auto' on 'lcp': a decision whose port problem has a gauge
    /// island falls back to the settle (counted in mode_shadow.gauge_settled).
    void set_lcp_gauge_settle(bool on) noexcept { lcp_gauge_settle_ = on; }

    /// Slice 2, task 4: the settle still decides; a settled mode that
    /// violates its own law on its exact trajectory is replaced by the
    /// LCP's (counted in `PEDResult::mode_guard`).
    /// `refuse`: the settle alone, judged (DECISIONS #26): a mode the
    /// guard would repair raises UnsupportedError('dsed',
    /// 'consistent_mode', <diode>, 'Diode') instead of being continued.
    void enable_mode_guard(Real h_e, events::PassivityClass cls, bool refuse = false)
        requires HasNodePairVoltage<System> {
        guard_ = true;
        guard_refuses_ = refuse;
        shadow_.h_e = h_e;
        passivity_ = std::move(cls);
    }

    /// v2.0 Phase 3 item 2 — see event_projection.hpp. Safe to leave
    /// on: with no fast stable mode in the new mode's A, the
    /// projection is exactly the identity.
    void set_event_projection(bool on) noexcept {
        enable_event_projection_ = on;
    }

    /// The output-grid rule (update-number-changing-release; off = rtol 0):
    /// each exact step is cut so that linear interpolation between samples
    /// is within max(rtol·range_j, atol) of every state (range_j: its range
    /// so far, at least 1e-3 of its peak; atol: the run's one absolute
    /// tolerance, an absolute floor, not scaled by rtol)
    /// (exact_chord_step), at most `cap` cut steps between two events
    /// (n_output_capped counts the intervals where the cap bit), at most
    /// `budget` cut steps in the run (past it the rule stops cutting:
    /// output_budget_t is the time it ran out, NaN when it did not). The
    /// samples are read from the step's start (push_output_samples_): the
    /// steps are the rule-free ones. The event projection removes the
    /// parasitic cluster only (project_).
    void set_output_rule(Real rtol, Real atol, std::size_t cap,
                         std::size_t budget = std::size_t{2000000}) noexcept {
        output_rtol_ = rtol;
        output_atol_ = atol;
        output_cap_ = cap;
        output_budget_ = budget;
    }
    [[nodiscard]] Real output_budget_t() const noexcept { return output_budget_t_; }
    [[nodiscard]] std::size_t n_output_capped() const noexcept { return n_output_capped_; }
    [[nodiscard]] std::size_t n_output_unbounded() const noexcept { return n_output_unbounded_; }
    /// The rule calls whose chord was certified only through a row's rounding floor
    /// (that row is constant up to rounding at the floor), and per bounded row (the
    /// augmented state, then the recovered vector) the largest floor so used (0: none).
    [[nodiscard]] std::size_t n_output_floored() const noexcept { return n_output_floored_; }
    [[nodiscard]] const Vector& output_floor_row() const noexcept { return output_floor_row_; }
    /// The rule calls certified only through the basis-inconsistency floor (F-X-8: a fast
    /// mode's content that did not decay as its own closed form says between two instants of
    /// one flow; its chord is added to that row's tolerance, and to output_floor_row).
    [[nodiscard]] std::size_t n_output_inconsistent() const noexcept { return n_output_inconsistent_; }
    /// The rule calls whose F-X-8 second solve ran whole, and those that skipped it exactly
    /// (g failed every probe the measured solve failed: exact_chord_step).
    [[nodiscard]] std::size_t n_output_g_pass() const noexcept { return output_work_.n_g_pass; }
    [[nodiscard]] std::size_t n_output_g_skipped() const noexcept { return output_work_.n_g_skip; }

    // Test hooks: the step cap (default 10M) and the settle's round cap
    // (default 64). A small cap reaches the give-up deterministically on
    // any build and any rounding; production code leaves the defaults.
    void set_max_steps(std::size_t n) noexcept { max_steps_ = n; }
    /// Test hook: the advance at or below which a diode's re-fire counts as no advance (the
    /// chatter guard); negative (default) is two locator resolutions, 2·t_tol.
    void set_chatter_advance_floor(Real a) noexcept { chatter_floor_ = a; }
    /// add-exact-propagator-strategy 10 (D8): the fixed-step form of the
    /// exact engine. Exact steps go from grid point to grid point (k·dt_max);
    /// a full cell is x <- Phi x + Gamma from the adapter's (mask, dt_max)
    /// cache; an event between grid points is located as before and the
    /// rest of the cell is an exact (modal) sub-step to the next grid point.
    void set_fixed_step(bool on) noexcept { fixed_step_ = on; }
    /// add-exact-propagator-strategy 17.1 (D15): an output grid separate from the
    /// step. The stored rows are the run's start, every t0 + k·dt_out (each read
    /// from its exact step's start: the flow, not a step), every event instant
    /// (its left limit with the right limit beside it, as without the grid: the
    /// event rows, res.events and the end-of-run diode-law check keep every
    /// event) and the run's end; a step end within rounding of a grid instant is
    /// that row. Output only: no step, event, tick or state changes. 0 = off
    /// (every step end is a row, as before). The exact steps only: a numeric
    /// segment and the junction temperature loop are refused by name.
    void set_output_grid(Real dt_out) noexcept { dt_out_ = dt_out; }
    /// An oracle's infinite next edge is "no edge": no dt_max/10 poll (edge_oracle_knows).
    void set_trust_no_edge(bool on) noexcept { trust_no_edge_ = on; }
    void set_settle_round_cap(int n) noexcept { settle_round_cap_ = n < 1 ? 1 : n; }

private:
    struct PredicateEvent {
        Real t_event;
        const std::string* name;   // the predicate's own (fixed for the run): no copy per root
        PredicateType type;
        Vector x_at_event;
        int aux_index = -1;   // fired diode's switch index, or -1
        int pred_index = -1;  // index in predictor_.predicates()
    };

    /// The sign of a diode predicate's signal on its admissible side
    /// (DiodeOn: v − V_on < 0 while OFF; DiodeOff: v − V_f > 0 while ON);
    /// 0 for a predicate with no side.
    [[nodiscard]] static int admissible_sign_(PredicateType t) noexcept {
        return t == PredicateType::DiodeOn ? -1
             : (t == PredicateType::DiodeOff || t == PredicateType::ControlThreshold) ? 1 : 0;
    }

    [[nodiscard]] Size current_csig_() const noexcept {
        if constexpr (requires { system_.continuous_mode_signature(); }) {
            return system_.continuous_mode_signature();
        }
        return 0;
    }

    void arm_continuous_predicates_() {
        if constexpr (requires { system_.has_continuous(); }) {
            if (!system_.has_continuous()) return;
            predictor_.remove_predicates(PredicateType::ControlThreshold);
            const auto names = system_.continuous_guard_names();
            for (int j = 0; j < static_cast<int>(names.size()); ++j) {
                predictor_.add_predicate(EventPredicate{
                    .name = names[static_cast<std::size_t>(j)],
                    .fn = [this, j](Real tg, const Vector& xg) {
                        return system_.eval_continuous_guard(j, tg, xg);
                    },
                    .type = PredicateType::ControlThreshold,
                    .priority = default_priority(PredicateType::VoltageThreshold),
                    .aux_index = j,
                    .required_bit = -1,
                });
            }
            if (drift_exit_.size() < predictor_.size()) {
                drift_exit_.resize(predictor_.size(),
                                   {std::numeric_limits<Real>::quiet_NaN(), Real{0}});
            }
        }
    }

    /// Whether a bracket that starts at `ga` can hold an event: a diode
    /// predicate fires only when its signal LEAVES the admissible side, so
    /// a bracket that starts past the threshold (by any amount) and comes
    /// back is never an event. Past it significantly, the mode was
    /// inconsistent: the mode decision's case (as a zero start leaving on
    /// its event side, zero_start_admissible_). Past it insignificantly,
    /// the value is rounding: after a commutation the projection leaves
    /// ~1e-14 A in an inductor in series with an OFF diode, which g_off
    /// turns into 1e-5 V relaxing in L·g_off (1e-13 s), and the start-up
    /// state reads 1e-21 V on the wrong side of a tie; firing on those
    /// returns re-decided the same mode (the chatter guard threw, or a
    /// burst of no-op events at 1e-17..5e-12 s). A signal that starts
    /// inside its significance bound on the event side and drifts further
    /// out is the scan's drift case, not a crossing. (This replaces the
    /// zero band that bounded the skip: no threshold is needed.)
    [[nodiscard]] static bool starts_admissible_(PredicateType t, Real ga) {
        return !(ga * static_cast<Real>(admissible_sign_(t)) < Real{0});
    }

    /// The probe step for a predicate that starts a step exactly on
    /// zero: the judge's shortest propagation (100·h_e), or 1e-6 of the
    /// step when no h_e is set (guard and LCP off).
    [[nodiscard]] Real zero_probe_dt_(Real h) const noexcept {
        return shadow_.h_e > Real{0} ? Real{100} * shadow_.h_e
                                     : Real{1e-6} * h;
    }

    /// A predicate that starts a step at exactly g = 0 is located only
    /// when it is a diode predicate (whose admissible side is known: a
    /// DiodeOn signal v − V_on is negative while OFF, a DiodeOff signal
    /// v − V_f positive while ON), is not the one that fired at this
    /// very instant, and moves INTO its admissible side just after t0
    /// (`g_plus = g(t0 + d)`, returned in `g_out`). A predicate that
    /// stays at zero (a diode at rest) or leaves on its event side (an
    /// inconsistent mode — the mode decision's case, never a
    /// zero-length event) is skipped, so nothing re-fires at t0: no
    /// Zeno loop by construction.
    template <class G>
    [[nodiscard]] bool zero_start_admissible_(const EventPredicate& p, int ip,
                                              Real t0, Real d, G&& g_at,
                                              Real& g_out) const {
        const int s = admissible_sign_(p.type);
        if (s == 0 || (ip == last_fired_index_ && t0 == last_fired_t_)) {
            return false;
        }
        const Real gp = g_at(t0 + d);
        if (!(gp * static_cast<Real>(s) > Real{0})) return false;
        g_out = gp;
        return true;
    }

    /// The next time event: a gate edge, or a corner of a PWM / pulse
    /// source (add-exact-propagator-strategy D14: no step straddles a
    /// change of a source's piece; the corner is fired like a gate edge,
    /// so the diode modes are decided again after a source jump).
    /// add-unified-event-queue group 3: both come from the run's queue
    /// (`start_time_events_`). `t_sw` is the switch function's part (the
    /// gate edge, its poll, or `t_end`), which tells a corner apart.
    [[nodiscard]] Real next_gate_edge_(Real t_now, Real t_end, Real& t_sw) {
        // Both sources are asked again at every step, as before the queue:
        // an SPWM oracle's answer moves by an ulp with the query point
        // (DECISIONS 9), so a cached edge would move the trajectory.
        t_sw = t_end;
        poll_skipped_ = false;
        if constexpr (HasNextEdge<SwitchFn>) {
            queue_.invalidate(gate_src_);
            const Real raw = queue_.next_after(gate_src_, t_now);
            if (std::isfinite(raw)) {
                t_sw = std::min(raw, t_end);
            } else if (trust_no_edge_ && edge_oracle_knows(switch_fn_)) {
                poll_skipped_ = true;   // output_step_ keeps the poll's cap window
            } else {
                // A gate that names no edge is sampled every dt_max/10 and
                // re-read at each landing; without it a plain Python gate
                // ran with its t = 0 mask frozen.
                // The fixed-step form polls on its grid (a dt/10 poll would cut every cell)
                t_sw = std::min(fixed_step_ ? grid_after_(t_now) : t_now + dt_max_ * Real{0.1}, t_end);
                poll_t_ = t_sw;
            }
        }
        if constexpr (requires { system_.next_source_corner_after(t_now); }) {
            queue_.invalidate(corner_src_);
            return std::min(t_sw, queue_.next_after(corner_src_, t_now));
        }
        return t_sw;
    }

    // ---- control ticks on the queue (add-unified-event-queue group 3) ----
    /// Resume at a committed instant: what the uninterrupted run did at its
    /// landing on `t` that the first run, stopping there, did not do — the
    /// control ticks due at t, then a gate edge or source corner at t (an edge
    /// at a run's t_end belongs to the run after it), fired from the left
    /// limit exactly as the landing fires it (same event time, same order).
    /// A snapshot of another engine has its modes decided at t as at a start.
    bool resume_landing_(Real& t, Vector& x, RK45State& rk_state, PEDResult<MaskT>& result,
                         bool decide) {
        // the edge the first run's last step aimed at: asked of the oracles
        // from just before t, as the landing step asked them from its start
        Real t_gate = std::numeric_limits<Real>::infinity();
        bool at_corner = false;
        {
            const Real tq = t - time_margin(t);
            Real t_sw = std::numeric_limits<Real>::infinity();
            const Real te = next_gate_edge_(tq, std::numeric_limits<Real>::infinity(), t_sw);
            if (std::isfinite(te) && near_time(t, te)) {
                t_gate = te;
                at_corner = te < t_sw;
            }
        }
        const bool on_edge = std::isfinite(t_gate);
        if (on_edge && at_corner) t = t_gate;   // the landing lands on a corner exactly
        const MaskT before = system_.current_mask();
        const bool ticked = run_due_ticks_(t, x);
        if constexpr (requires { system_.has_continuous(); }) {
            if (ticked && system_.has_continuous()) {
                system_.invalidate_continuous_constants();
                system_.settle_continuous_at(t, x, /*settle_cmp=*/false);
            }
        }
        bool fired = false;
        if (on_edge || ticked) {
            corner_event_ = on_edge && at_corner ? 2 : (ticked ? 1 : 0);
            fire_event_(on_edge ? t_gate : t, on_edge ? "gate_edge" : "control_tick",
                        PredicateType::GateEdge, x, rk_state, result);
            if constexpr (requires { system_.has_continuous(); }) {
                if (ticked && system_.has_continuous()) {
                    arm_continuous_predicates_();
                }
            }
            fired = !(system_.current_mask() == before);
            plan_fast_samples_(t, (on_edge && at_corner) || fired);
        }
        if (decide && !fired) {
            MaskT m0 = system_.current_mask();
            const MaskT prev0 = diode_bits_;
            const MaskT old0 = m0;
            decide_modes_(t, x, m0, old0, prev0, old0, result);
        }
        return on_edge || ticked;
    }

    void start_time_events_(Real t0, Real t_end) {
        queue_ = events::EventQueue{};
        n_tick_src_ = static_cast<std::uint32_t>(ticks_.rates.size());
        for (std::size_t j = 0; j < ticks_.rates.size(); ++j) {   // ids 0..n-1 = j
            const bool mon = j < ticks_.monitor.size() && ticks_.monitor[j];
            queue_.add_periodic(mon ? events::Kind::Monitor : events::Kind::ControlTick,
                                ticks_.rates[j], /*lands=*/!mon);
        }
        if constexpr (HasNextEdge<SwitchFn>) {
            gate_src_ = queue_.add_function(events::Kind::GateEdge,
                [this](Real s) { return switch_fn_.next_edge_after(s); });
        }
        if constexpr (requires { system_.next_source_corner_after(Real{0}); }) {
            corner_src_ = queue_.add_function(events::Kind::SourceBreakpoint,
                [this](Real s) { return system_.next_source_corner_after(s); });
        }
        queue_.start(t0, t_end, t0 > Real{0} ? tick_tol_(t0) : Real{0});
    }

    [[nodiscard]] static Real tick_tol_(Real t) noexcept {
        return std::max(Real{1e-12}, Real{8} * std::numeric_limits<Real>::epsilon() * std::abs(t));
    }

    [[nodiscard]] bool tick_due_(Real t) const noexcept {
        return n_tick_src_ > 0 && t >= queue_.next_of(events::Kind::ControlTick) - tick_tol_(t);
    }

    /// Runs every tick due at `t` (Kind order, then registration) with the
    /// step time and state; a tick may move the gate's edges, so the gate
    /// source asks its oracle again. True when any ran.
    bool run_due_ticks_(Real t, const Vector& x) {
        if (!tick_due_(t)) return false;
        if constexpr (requires { system_.has_continuous(); }) {
            if (system_.has_continuous()) {
                system_.sync_continuous_signals(t, x, /*record=*/false);
            }
        }
        const auto due = queue_.take_due(t, tick_tol_(t), events::kind_bit(events::Kind::ControlTick));
        for (const auto& ev : due) {
            ticks_.fn(ev.source, events::TickInfo{ev.t, ev.ordinal}, t, x);
        }
        if constexpr (HasNextEdge<SwitchFn>) queue_.invalidate(gate_src_);
        return !due.empty();
    }

    /// Monitors due at `t` (Kind::Monitor): called with the accepted state,
    /// nothing else happens (no landing, no gate sample, no FSAL reset).
    void run_due_monitors_(Real t, const Vector& x) {
        // a step may span several instants (monitors never cap it): take
        // them all; take_due gives one per source per call
        while (n_tick_src_ > 0 && t >= queue_.next_of(events::Kind::Monitor) - tick_tol_(t)) {
            for (const auto& ev : queue_.take_due(t, tick_tol_(t),
                                                  events::kind_bit(events::Kind::Monitor))) {
                ticks_.fn(ev.source, events::TickInfo{ev.t, ev.ordinal}, t, x);
            }
        }
    }

    /// An accepted step [t0, t] integrated under `mask`, ending in x (the
    /// left limit when an event ended it): the step hooks' commutation
    /// is the pre-event state, as on pwl and trbdf2.
    void hook_accepted_(Real t0, Real t, const Vector& x, const MaskT& mask) {
        if constexpr (std::is_same_v<MaskT, topology::SwitchStateMask>) {
            if (hooks_ != nullptr) hooks_->accepted(t0, t, x, mask);
        }
    }

public:
    /// Step hooks (events/step_hooks.hpp): on_accept per accepted step,
    /// on_commutation at every change of the integrated mask. Not owned.
    void set_hooks(events::StepHooks* hooks) noexcept { hooks_ = hooks; }

    /// A correction of the state at each accepted step's end, after its
    /// hooks: `fn(x, x_left)` (x_left: the pre-event record when an event
    /// ended the step, else null) returns whether it changed anything. The
    /// exact loss port's junction heat (dsed/loss_port.hpp): the thermal
    /// states respond to the step's heat; no electrical state moves.
    void set_state_kick(std::function<bool(Vector&, Vector*)> fn) { state_kick_ = std::move(fn); }

    /// Control ticks scheduled by the run's event queue: `fn(j, info, t, x)`
    /// with the reduced state x at each instant of `rates[j]` before t_end;
    /// the gate is sampled again after the ticks of an instant.
    void set_ticks(events::TickPlan plan) { ticks_ = std::move(plan); }

    /// Ticks taken per source in the last run.
    [[nodiscard]] std::vector<std::uint64_t> tick_counts() const {
        std::vector<std::uint64_t> n;
        for (std::uint32_t j = 0; j < n_tick_src_; ++j) n.push_back(queue_.taken(j));
        return n;
    }

    /// The last run's committed end instant (snapshot / resume).
    [[nodiscard]] const ExactResumeState<MaskT>& final_state() const noexcept { return final_; }
    /// Per tick source: its grid's origin and the index of its next instant
    /// (the snapshot's tick fields; a resume passes them back in the plan's
    /// Rate::origin / Rate::k0).
    [[nodiscard]] std::vector<Real> tick_origins() const {
        std::vector<Real> o;
        for (std::uint32_t j = 0; j < n_tick_src_; ++j) o.push_back(queue_.grid_origin(j));
        return o;
    }
    [[nodiscard]] std::vector<std::uint64_t> tick_next_k() const {
        std::vector<std::uint64_t> o;
        for (std::uint32_t j = 0; j < n_tick_src_; ++j) o.push_back(queue_.next_k(j));
        return o;
    }

private:

    /// The selector probes' horizon (DECISIONS #28): the next gate edge
    /// the switch function announces or the next source corner, else the
    /// run's end. A switch function that says it has no edge oracle
    /// (`has_edge_oracle()` false: its next_edge_after is a dt_max/10 poll
    /// boundary, not an edge, and it caches its search) adds no cap.
    [[nodiscard]] Real next_time_event_(Real t_now) const {
        // an edge a few ulps after t_now is skipped only when it is the one
        // just fired; a predicate located just before an edge that has not
        // fired yet keeps that edge as its horizon (#31)
        const auto past = [&](auto&& next) {
            Real r = next(t_now);
            if (std::isfinite(r) && near_time(r, t_now) && std::isfinite(last_time_event_t_)
                && near_time(r, last_time_event_t_))
                r = next(r);
            return r;
        };
        Real e = probe_t_end_;
        if constexpr (HasNextEdge<SwitchFn>) {
            bool oracle = true;
            if constexpr (requires { switch_fn_.has_edge_oracle(); })
                oracle = switch_fn_.has_edge_oracle();
            const Real raw = oracle ? past([&](Real s) { return switch_fn_.next_edge_after(s); })
                                    : std::numeric_limits<Real>::infinity();
            if (std::isfinite(raw)) e = std::min(e, raw);
        }
        if constexpr (requires { system_.next_source_corner_after(t_now); }) {
            e = std::min(e, past([&](Real s) { return system_.next_source_corner_after(s); }));
        }
        // a control tick may move the gate's edges: no probe looks past it
        return std::min(e, queue_.next_of(events::Kind::ControlTick));
    }

    /// The exact-branch twin of `locate_event_in_step_`: the same
    /// arming and priority rules, with g evaluated on the ANALYTIC
    /// trajectory. D3: the step is scanned at the mode's scan step (an
    /// eighth of the fastest under-damped period) so a double crossing
    /// is not skipped, and the root is located on the time bracket
    /// (locate_root_bracket). The event state is left in `x_evt_`.
    /// D10 (DECISIONS F17): a mode with a gauge island scans in its own out-of-line
    /// instantiation (Gauge: per-pair certificates); every other step runs the
    /// instantiation without that code, so it pays one test per step.
    [[nodiscard]] std::optional<PredicateEvent> locate_event_exact_(
        Real t0, const Vector& x0, Real h, const Vector& x1,
        PEDResult<MaskT>& result)
        requires HasExactStep<System> {
        if constexpr (requires { system_.current_gauges(); })
            if (gauge_capable_ && !system_.current_gauges().empty()) [[unlikely]]
                return locate_event_gauge_(t0, x0, h, x1, result);
        return locate_event_exact_impl_<false>(t0, x0, h, x1, result);
    }
    PULSIM_HOOKS_NOINLINE std::optional<PredicateEvent> locate_event_gauge_(
        Real t0, const Vector& x0, Real h, const Vector& x1,
        PEDResult<MaskT>& result)
        requires HasExactStep<System> {
        return locate_event_exact_impl_<true>(t0, x0, h, x1, result);
    }
    template <bool Gauge>
    [[nodiscard]] std::optional<PredicateEvent> locate_event_exact_impl_(
        Real t0, const Vector& x0, Real h, const Vector& x1,
        PEDResult<MaskT>& result)
        requires HasExactStep<System> {
        std::optional<PredicateEvent> best;
        int best_priority = std::numeric_limits<int>::max();
        const Real t1 = t0 + h;

        Size n_scan = 1;
        // halvings per scan interval: 256, and 16 more per scan step (an eighth of the
        // fastest period) the interval spans past the 1024 cap: a grazing approach under a
        // 0.2 ns ring on a 10 us step needs ~800 to read its dip (slow_fast: 6.5 ns late)
        int halve_budget = 256;
        if constexpr (requires { system_.exact_scan_step(); }) {
            const Real hs = system_.exact_scan_step();
            if (std::isfinite(hs) && hs < h) {
                halve_budget += static_cast<int>(std::min(
                    Real{16} * (std::ceil(h / (hs * Real{1024})) - Real{1}), Real{1 << 16}));
                n_scan = std::min<Size>(
                    static_cast<Size>(std::ceil(h / hs)), Size{1024});
            }
        }
        if constexpr (requires { system_.has_continuous(); }) {
            if (system_.has_continuous() && n_scan < Size{16}) {
                n_scan = Size{16};
            }
        }
        if (scan_x_.size() < n_scan + 1) {
            scan_x_.resize(n_scan + 1);
        }
        for (Size k = 1; k < n_scan; ++k) {
            advance_(t0, x0, h * static_cast<Real>(k)
                             / static_cast<Real>(n_scan), scan_x_[k]);
        }
        const auto t_at = [&](Size k) -> Real {
            return k == n_scan ? t1
                : t0 + h * static_cast<Real>(k) / static_cast<Real>(n_scan);
        };
        const auto x_at = [&](Size k) -> const Vector& {
            return k == 0 ? x0 : (k == n_scan ? x1 : scan_x_[k]);
        };
        // the root's time: 4 ulp of t (what a time can resolve), floored at 1e-12 of
        // the step (the 40-bit bisection depth past which g moves inside B only)
        const Real t_tol = std::max(
            Real{4} * std::numeric_limits<Real>::epsilon() * std::abs(t1),
            Real{1e-12} * h);
        loc_t_tol_ = t_tol;
        chat_t_tol_ = t_tol;

        const auto& preds = predictor_.predicates();
        Real step_xinf = Real{-1}, step_binf = Real{0};   // above_ceiling: read once per step
        // F-X-5: a no-crossing certificate per scan interval. Between events a
        // diode's predicate is affine in the state, g = Re Σ_k q_k z_k(τ) + d(τ),
        // q_k = c·V_k, with d affine over the step (piecewise-linear sources) and
        // z̈_k(τ) = z̈_k(0) e^{λ_k τ}; so |g − chord| on [a, a + δ] is at most
        // E = Σ_k |q_k z̈_k(a)| min(δ²/8 · e^{max(0, Re λ_k) δ}, 2/|λ_k|²) (the output
        // rule's per-mode bound, exact_chord_step: curvature, or the decaying
        // term's amplitude). Ends of one sign with min(|g_a|, |g_b|) > E hold no
        // root; otherwise the interval is halved (a double crossing, two sign
        // changes, leaves the ends' signs equal: the D3 scan alone missed one in
        // active_clamp_forward). Tier-1 modes; with sine sources the modes are the
        // augmented system's and q carries the predicate's direct source term (a
        // diode's: node_pair_osc), so g's sinusoids are bounded like any mode.
        const ExactLTI* cert = nullptr;
        bool cert_tried = false;
        for (std::size_t ip = 0; ip < preds.size(); ++ip) {
            const auto& p = preds[ip];
            if (p.required_bit >= 0 &&
                diode_bit_(p.aux_index) != (p.required_bit != 0)) {
                continue;
            }
            Real ga = p.value(t0, x0);
            ++result.n_predicate_evals;
            const Real ga0 = ga;
            const bool is_diode_pred = (p.type == PredicateType::DiodeOn || p.type == PredicateType::DiodeOff);
            const SchedulerDiode* dio = is_diode_pred ? diode_of_(p.aux_index) : nullptr;
            bool aq_ready = false, aq_none = false;
            const auto aq_of = [&]() -> bool {
                if (aq_ready) return true;
                if (aq_none) return false;
                aq_none = true;
                if (!cert_tried) {
                    cert_tried = true;
                    if constexpr (requires { system_.exact_scan_modes(t0, x0, scan_z_, scan_zdd_); })
                        cert = system_.exact_scan_modes(t0, x0, scan_z_, scan_zdd_);
                    if (cert != nullptr) {   // |z̈_k(0)| once per step, shared by the predicates
                        scan_azdd_.resize(scan_zdd_.size());
                        for (Eigen::Index k = 0; k < scan_zdd_.size(); ++k) scan_azdd_[k] = std::abs(scan_zdd_[k]);
                    }
                }
                if (cert == nullptr) return false;
                const auto N = cert->V_re.cols();
                // built once per mode and predicate: only the first read calls out
                const auto nq = N > x0.size() ? 2 * N + 1 : N + 1;
                if ((cert->scan_q.size() <= ip || cert->scan_q[ip].size() != nq)
                    && !scan_q_build_(*cert, ip, t0, x0.size(), result)) return false;
                const Vector& qa = cert->scan_qa[ip];
                scan_aq_.resize(N);
                for (Eigen::Index k = 0; k < N; ++k) scan_aq_[k] = qa[k] * scan_azdd_[k];
                aq_ready = true;
                aq_none = false;
                return true;
            };
            // the row is the predicate's only if g is affine in x at the step start:
            // an ideal branch diode's DiodeOn reads -1 inside its band, so a probe at
            // x = 0 can be off by its V_th. Read only where a halving would start (a
            // certified interval is no event either way); not affine: the D3 scan alone
            int affine_ = -1;
            const auto affine = [&]() -> bool {
                if (affine_ < 0) {
                    const Eigen::VectorXcd& q = cert->scan_q[ip];
                    const auto N = cert->V_re.cols();
                    const bool osc = q.size() > N + 1;
                    scan_probe_.setZero(x0.size());   // g(0) carries the sources: read at t0
                    Real lin = p.value(t0, scan_probe_), mag = std::abs(lin);
                    ++result.n_predicate_evals;
                    for (Eigen::Index k = 0; k < N; ++k) {
                        // the source term is in g(0) already: the state's share only
                        const std::complex<Real> qz = (osc ? q[k] - q[N + 1 + k] : q[k]) * scan_z_[k];
                        lin += qz.real();
                        mag += std::abs(qz);
                    }
                    affine_ = std::abs(ga0 - lin) <= Real{1e-6} * (mag + std::abs(ga0)) ? 1 : 0;
                }
                return affine_ == 1;
            };
            const auto certified = [&](Real a, Real g_a, Real b, Real g_b) {
                const Real tau = a - t0, d = b - a;
                Real e = Real{0};
                for (Eigen::Index k = 0; k < scan_aq_.size(); ++k) {
                    const std::complex<Real> lam = cert->lambda[k];
                    const Real re = lam.real();
                    Real c = d * d / Real{8};
                    if (re > Real{0}) c *= std::exp(re * d);
                    const Real r2 = std::norm(lam);
                    if (re <= Real{0} && r2 > Real{0}) c = std::min(c, Real{2} / r2);
                    e += (tau > Real{0} ? scan_aq_[k] * std::exp(re * tau) : scan_aq_[k]) * c;
                }
                return std::min(std::abs(g_a), std::abs(g_b)) > e;
            };
            Real ta0 = t0;
            Size scan_from = 0;
            // A diode predicate's value is information only beyond its own
            // significance bound B (signal_bound_). An exact zero is decided by
            // the ladder (ladder_sign_): leaving on its event side it is the mode
            // decision's case (never a zero-length event); a significant
            // admissible rung starts the scan there. Otherwise the scan reads the
            // predicate as it is, and inside B: a sign change between two
            // insignificant values is an event only if the first significant
            // value after it lies past the threshold (ladder from the bracket's
            // end); a value going from insignificant to significantly past the
            // threshold with no sign change (a drift out of zero) is an event
            // where it leaves the band, g = -s*B.
            const int s = admissible_sign_(p.type);
            Real s0 = Real{-1}, v0 = Real{0};
            // D10 (DECISIONS F17): a gauge island's boundary diode reads the centred
            // potential, a min / max over the island's bounds, not affine in the state:
            // its certificate is per bounding pair (gauge_pairs_clear_). A step of a
            // mode without islands runs the instantiation without it (locate_event_exact_).
            const int gside = Gauge && dio ? gauge_side_(*dio) : -1;
            const auto clear = [&](Real a, Real g_a, Real b, Real g_b) {
                return gside >= 0
                    ? gauge_pairs_clear_(*cert, ip, gside, t0, x0, a, g_a, b, g_b, s, result)
                    : certified(a, g_a, b, g_b);
            };
            // Read at every step start for every diode predicate (band_start): t0's reads
            // first, then t1's (each time's source vector is built once, not once per read),
            // and an end point's bound from s0 / v0, which already hold its reads. Re-reading
            // rebuilt the sine sources' vector ~5 times per predicate and step: a light-load
            // diode bridge ran 1.45x the engine CPU of the head before band_start.
            // A ceiling of bound_at(t0, x0) from the step's |x|∞ and |b|∞ and the mode's row
            // sums (node_pair_scale_ceiling): a predicate far above it (twice: the ceiling's
            // own rounding) is significant, so band_start is false without the bound's four
            // reads per predicate and step (17.5 % of a light-load diode bridge's samples).
            // The same decision bit for bit: |g| > 2·ceiling >= B.
            const auto above_ceiling = [&](const SchedulerDiode& d, Real g) {
                if constexpr (requires { system_.node_pair_scale_ceiling(d.from, d.to, Real{0}, Real{0});
                                         system_.source_abs_max(t0);
                                         system_.node_pair_voltage_terms();
                                         system_.exact_step_error(); }) {
                    if (scale_floor_x_ != nullptr) return false;
                    if (step_xinf < Real{0}) {
                        step_xinf = std::max(x0.size() ? x0.cwiseAbs().maxCoeff() : Real{0},
                                             x1.size() ? x1.cwiseAbs().maxCoeff() : Real{0});
                        step_binf = std::max(system_.source_abs_max(t0), system_.source_abs_max(t1));
                    }
                    const auto [a, c] = law_pair_(d);
                    const Real e = system_.exact_step_error();   // first: it may build the propagator (F)
                    const auto [S, F] = system_.node_pair_scale_ceiling(a, c, step_xinf, step_binf);
                    const Real u = std::numeric_limits<Real>::epsilon() / Real{2};
                    const Real V = std::max(std::abs(d.V_f), std::abs(d.V_th));
                    const Real hi = static_cast<Real>(system_.node_pair_voltage_terms()) * u * (S + V)
                                    + e * (std::max(S, F) + V);
                    return std::abs(g) > Real{2} * hi;   // false for a NaN or infinite ceiling
                } else {
                    (void)d; (void)g;
                    return false;
                }
            };
            const auto bound_at = [&](Real tau, const Vector& xx) {
                if (s0 < Real{0}) {
                    const Real sa = signal_scale_(*dio, t0, x0), va = signal_abs_(*dio, t0, x0);
                    s0 = std::max(sa, signal_scale_(*dio, t1, x1));
                    v0 = std::max(va, signal_abs_(*dio, t1, x1));
                }
                const bool end = (tau == t0 && &xx == &x0) || (tau == t1 && &xx == &x1);
                return signal_bound_(*dio, tau, xx, s0, v0, Real{0}, !end);
            };
            // The certificate above bounds a ring by twice its amplitude (2/|λ|²·|q z̈|), so a
            // ring whose peak stays just short of the threshold is never certified at any size
            // and the halving below spent its whole budget in every piece (100 pH / 1 pF ring
            // 1 µV under a clamp: 8.5× the run's cost, no event). Here a ring's own share
            // m_k(τ) = Re(q_k z̈_k(0) e^{λ_k τ} / λ_k²) is taken out of the ends exactly (the
            // rest of z_k is affine in τ) and bounded once by its envelope |m_k| ≤ |q z̈|/|λ|²:
            // s·g ≥ min(s·h_a, s·h_b) − E_rest − Σ envelope, h = g − Σ m_k. Read only in capped
            // scan intervals (the uncapped path is unchanged); not with the pair margin
            // (scan_defect: z̈ scaled) or an unsigned predicate.
            const auto ring_clear = [&](Real a, Real g_a, Real b, Real g_b) {
                if (halve_budget == 256 || s == 0 || cert->scan_defect > Real{0}) return false;
                const Eigen::VectorXcd& q = cert->scan_q[ip];
                const Real tau = a - t0, d = b - a;
                Real e = Real{0}, ha = g_a, hb = g_b, mag = std::abs(g_a) + std::abs(g_b);
                for (Eigen::Index k = 0; k < scan_aq_.size(); ++k) {
                    const std::complex<Real> lam = cert->lambda[k];
                    const Real re = lam.real(), r2 = std::norm(lam);
                    const Real grow = std::exp(re * tau) * (re > Real{0} ? std::exp(re * d) : Real{1});
                    const Real curv = scan_aq_[k] * grow * d * d / Real{8};
                    const Real env = r2 > Real{0} ? scan_aq_[k] * grow / r2 : curv;
                    if (!(env < curv)) { e += curv; continue; }
                    const std::complex<Real> c = q[k] * scan_zdd_[k] / (lam * lam);
                    ha -= (c * std::exp(lam * tau)).real();
                    hb -= (c * std::exp(lam * (tau + d))).real();
                    e += env;
                    mag += Real{2} * env;
                }
                // 64 ulp of the values in play: a margin at round-off is no certificate
                const Real sg = static_cast<Real>(s);
                return std::min(sg * ha, sg * hb)
                    > e + Real{64} * std::numeric_limits<Real>::epsilon() * mag;
            };
            std::optional<Real> root;
            // An exact zero that just fired here (the decision kept the mode) or that
            // leaves on its event side is no zero-length event, but its drift out of
            // the band later in the step still is one, at g = -s*B: what a step that
            // starts a moment later reads (the drift branch below). Skipping the whole
            // step lost it whenever it fell inside that step (test_mode_passivity: D1
            // leaves the band 5.84 us after the 5.981 ms tie; lost on >= 10 us steps).
            bool drift_only = false;
            const bool just_fired = static_cast<int>(ip) == last_fired_index_ && t0 == last_fired_t_;
            // A value inside B (not zero) that just fired here: the last-fired rule below skips
            // its drift branch (the zero-length re-fire). When the ladder reads it going to the
            // admissible side first, a crossing back later in the step is a new event: scan from
            // the deciding rung, as for a zero start (a one-interval step from an ideal diode's
            // turn-off read +8.9e-16 V, B = 3.8e-14 V, then +5.1 V at its end: the turn-on between
            // was lost; 1 of 17 one-ulp values of C refused). Read event-side (a re-fire's drift),
            // or undecided, the step runs as before.
            const bool jf_band = dio && ga != Real{0} && just_fired
                && std::abs(ga) <= bound_at(t0, x0);
            // Any other start inside B (a turn-off leaves the turn-on predicate at v_D - V_th
            // ~ 7e-13 V, B ~ 1.3e-11 V): the dip search below reads only intervals whose ends
            // are both significant, so a capped first interval (7.3 ns on a 7.5 us step) was
            // never searched and a turn-on one 6.28 ns ring period later, inside it, was lost
            // (DCM flyback, k = 0.9999: every other 24 ps conduction, 1276 turn-ons where
            // dt=1e-9 takes 1361). The ladder reads where g leaves B; on the admissible side
            // the scan starts at that rung, as a zero start does (g is inside B before it, so
            // no crossing is skipped). On the event side, or undecided, as before.
            const bool band_start = dio && ga != Real{0} && !just_fired
                && !above_ceiling(*dio, ga) && std::abs(ga) <= bound_at(t0, x0);
            // the scan starts at a rung the ladder read significant to ITS bound (over the
            // decision cap); the step's bound_at (over [t0, t1]) can read it as insignificant
            // by a hair (4.969e-12 vs 4.973e-12), and the dip search below needs a significant
            // start: in a capped step the first interval (4.1 ns, a 4 ns ring) held a whole
            // 10 ps conduction that was lost, and every one after it until the next gate edge
            // (flyback Lp = 200 uH, k = 0.99999: 6982 turn-ons where dt=1e-9 takes 9437)
            bool rung_start = false;
            if (dio && (ga == Real{0} || jf_band || band_start)) {
                Real dj = Real{0};
                const int sg = ga == Real{0} && just_fired
                    ? -s
                    : ladder_sign_(t0, x0, *dio, decision_cap_(t0),
                        [&](Real tau, const Vector& xx) {
                            ++result.n_predicate_evals;
                            return p.value(tau, xx);
                        }, dj);
                if (sg == -s) drift_only = ga == Real{0};
                else if (ga == Real{0} || sg == s) {
                    // the deciding rung, or the cap when undecided (nothing
                    // distinguishable from zero before it)
                    const Real tstart = t0 + dj;
                    if (tstart < t_at(n_scan)) {
                        // the first scan point past the deciding rung
                        Size k0 = 0;
                        while (k0 + 1 < n_scan && !(t_at(k0 + 1) > tstart)) ++k0;
                        advance_(t0, x0, tstart - t0, x_tmp_);
                        ++result.n_predicate_evals;
                        ga = p.value(tstart, x_tmp_);
                        ta0 = tstart;
                        scan_from = k0;
                        rung_start = sg == s && halve_budget != 256;
                    } else if (ga == Real{0}) {
                        continue;
                    }
                    // (a just-fired value inside B whose rung lies past the step: the step
                    // runs as before; the ladder's scale is over the decision cap, not the
                    // step, so a crossing inside the step may still be significant to it)
                }
            } else if (ga == Real{0}) {
                const Real d = std::min(zero_probe_dt_(h),
                                        Real{0.5} * h / static_cast<Real>(n_scan));
                if (!zero_start_admissible_(p, static_cast<int>(ip), t0, d,
                        [&](Real tau) {
                            advance_(t0, x0, tau - t0, x_tmp_);
                            ++result.n_predicate_evals;
                            return p.value(tau, x_tmp_);
                        }, ga)) {
                    continue;
                }
                ta0 = t0 + d;
            }
            // (also a start inside B that the ladder reads on the event side: under a few-ulp
            // change of the part values the graze's root lands there instead, 35 of 61 seeds)
            // (and a start significantly past the threshold that did not fire: a mode decided
            // by look-ahead, as at the run's start. Forward converter, k = 0.99999, snubbed: D1
            // starts ON at -2.1e-12 V (B = 1.1e-13 V, the OFF diodes' leakage) and conducts a
            // 1.28 ns ring half-wave inside the first 3.9 ns interval; its turn-off was lost
            // and D1 stayed ON at -0.10 A until the law check refused the run)
            // (significant: !band_start, the same read |g(t0)| > B(t0) made above)
            if (dio && halve_budget != 256 && ga != Real{0}
                && static_cast<Real>(s) * ga < Real{0} && ta0 == t0
                && (just_fired || !band_start)) {
                ++result.n_start_probes;
                // A re-start past the threshold where this predicate just fired and the decision
                // kept the mode (a graze: g dips ~1e-8 V under it for ~0.5 ps; the root is the
                // dip's entry, g = -9.9e-13 here): g comes back to the admissible side within the
                // dip, and a crossing out again inside the same capped interval is a new event.
                // Both ends read past the threshold, so no branch below searched it (boost, 5 nH
                // / 20 pF snubbed: 351 turn-ons of a 2 ns ring lost after one graze). Read the
                // dip's exit on rungs L*2^-j (L: the first interval) and scan from there; an
                // uncapped interval spans an eighth of the fastest period and cannot hold both.
                const Real L = t_at(1) - t0;
                for (int j = 48; j >= 1; --j) {
                    const Real tj = t0 + std::ldexp(L, -j);
                    if (!(tj > t0)) continue;
                    advance_(t0, x0, tj - t0, x_tmp_);
                    ++result.n_predicate_evals;
                    const Real gj = p.value(tj, x_tmp_);
                    if (static_cast<Real>(s) * gj > bound_at(tj, x_tmp_)) {
                        ++result.n_start_probe_hits;
                        ga = gj;
                        ta0 = tj;
                        break;
                    }
                }
            }
            for (Size k = scan_from; k < n_scan && !root; ++k) {
                const Real ta = k == scan_from ? ta0 : t_at(k);
                const Real tb = t_at(k + 1);
                const Real gb = p.value(tb, x_at(k + 1));
                ++result.n_predicate_evals;
                auto g_at = [&](Real tau) -> Real {
                    advance_(t0, x0, tau - t0, x_tmp_);
                    ++result.n_predicate_evals;
                    return p.value(tau, x_tmp_);
                };
                const auto xa = [&]() -> const Vector& {
                    return ta == t_at(k) ? x_at(k) : x_tmp_;
                };
                // a bracketed root: the locator returns the end past the crossing, so the
                // event's left limit reads g there, up to |g'|·t_tol past the threshold
                // (1e-18 s × 3e5 V/s = 3e-13 V on a 1 us step, ~6× the law check's band);
                // logged like a band exit for the law check's event row
                // (`off`: the drift branch's shift of g to its band exit, -s·B; the
                // row then reads up to B plus that overshoot past the threshold)
                // Only a read inside the interval counts (tl != b): the scan's own end may sit
                // on a source corner, where g jumps (its value there is no overshoot).
                const auto bracketed = [&](Real a, Real b, Real g_a, Real g_b, Real off) {
                    Real tl = b, gl = Real{0};
                    const Real r = locate_root_bracket([&](Real tau) {
                        const Real g = g_at(tau) + off;
                        if (g != Real{0} && (g > Real{0}) == (g_b > Real{0})) { tl = tau; gl = g; }
                        return g;
                    }, a, b, g_a, g_b, t_tol, output_rtol_ == Real{0} && !rule_off_exact_());
                    const bool inside = r == tl && tl != b;
                    if (dio && drift_exit_.size() > ip && (inside || off != Real{0})) {
                        drift_exit_[ip] = {r, std::abs(off) + (inside ? std::abs(gl) : Real{0})};
                        drift_seen_ = true;
                    }
                    return r;
                };
                // a crossing (or an exact zero) between two values inside B is
                // confirmed by the first significant value after it
                const auto confirmed = [&] {
                    if (!dio || !(std::abs(ga) <= bound_at(ta, xa()))
                        || !(std::abs(gb) <= bound_at(tb, x_at(k + 1))))
                        return true;
                    Real dj = Real{0};
                    return ladder_sign_(tb, x_at(k + 1), *dio, decision_cap_(tb),
                        [&](Real tau, const Vector& xx) {
                            ++result.n_predicate_evals;
                            return p.value(tau, xx);
                        }, dj) == -s;
                };
                // a value going from insignificant to significantly past the threshold
                // leaves the band at g = -s*B: the event is there
                // `strict` (a zero start): only a real exit, g + s*B changing sign with
                // B > 0, never the zero-length re-fire the last-fired rule excludes
                const auto drift_out = [&](bool strict) {
                    const Real ba = bound_at(ta, xa());
                    if (std::abs(ga) <= ba && std::abs(gb) > bound_at(tb, x_at(k + 1))) {
                        const Real off = static_cast<Real>(s) * ba;
                        const Real ga_s = ga + off;
                        if (strict && !(ba > Real{0} && ga_s * (gb + off) < Real{0})) return;
                        // the law check's event-row bound, kept off the step's path: read
                        // only when this root fires (same predicate, same instant)
                        if (ga_s == Real{0}) {
                            root = ta;
                            if (drift_exit_.size() > ip) { drift_exit_[ip] = {ta, ba}; drift_seen_ = true; }
                        } else {
                            root = bracketed(ta, tb, ga_s, gb + off, off);
                        }
                    }
                };
                // A sign change brackets the FIRST root only if g has one root in it. The
                // scan interval is capped (1024 per step), so it can hold several periods of a
                // fast ring: up, down and up again, and the locator found a later crossing
                // (RCD flyback, L = 1 mH: a 10-ns clamp turn-on 8.9 ns late, one ring period).
                // g is monotone on [a, b] if |g_b - g_a| > G2·d² (G2 bounds |g''| over the
                // piece, from the certificate's |q_k z̈_k|): the bracket stands. Otherwise
                // halve, earliest piece first (a same-sign piece is skipped only when
                // certified, a sign change is recursed into) down to a monotone piece; the
                // bracket's own root stands when it lies in that piece (bit-identical).
                const auto first_crossing = [&](Real a, Real g_a, Real b, Real g_b) -> Real {
                    const std::pair<Real, Real> dx0 = drift_exit_.size() > ip ? drift_exit_[ip] : std::pair<Real, Real>{};
                    const bool ds0 = drift_seen_;
                    const Real r0 = bracketed(a, b, g_a, g_b, Real{0});
                    // an uncapped interval spans one scan step (an eighth of the fastest period)
                    if (Gauge || !dio || halve_budget == 256 || !aq_of() || !affine()) return r0;
                    const auto monotone = [&](Real pa, Real pga, Real pb, Real pgb) {
                        const Real tau = pa - t0, d = pb - pa;
                        Real g2 = Real{0};
                        for (Eigen::Index k = 0; k < scan_aq_.size(); ++k) {
                            const Real re = cert->lambda[k].real();
                            g2 += scan_aq_[k] * std::exp(re * tau) * (re > Real{0} ? std::exp(re * d) : Real{1});
                        }
                        return std::abs(pgb - pga) > g2 * d * d;
                    };
                    if (monotone(a, g_a, b, g_b)) return r0;
                    struct Piece { Real a, ga, b, gb; int depth; };
                    std::array<Piece, 48> st{};
                    int sp = 0, budget = halve_budget;
                    st[static_cast<std::size_t>(sp++)] = Piece{a, g_a, b, g_b, 0};
                    while (sp > 0 && budget-- > 0) {
                        const Piece v = st[static_cast<std::size_t>(--sp)];
                        const bool change = v.ga * v.gb < Real{0};
                        if (change ? (v.depth >= 40 || !(v.b - v.a > t_tol) || monotone(v.a, v.ga, v.b, v.gb))
                                   : (certified(v.a, v.ga, v.b, v.gb) || ring_clear(v.a, v.ga, v.b, v.gb) || v.depth >= 40 || !(v.b - v.a > t_tol))) {
                            if (!change) continue;
                            if (r0 >= v.a && r0 <= v.b) return r0;
                            if (drift_exit_.size() > ip) drift_exit_[ip] = dx0;
                            drift_seen_ = ds0;
                            return bracketed(v.a, v.b, v.ga, v.gb, Real{0});
                        }
                        const Real m = Real{0.5} * (v.a + v.b);
                        Real gm = g_at(m);
                        // inside the band a past-threshold read is no crossing (as the halving below)
                        if (static_cast<Real>(s) * gm < Real{0} && !(std::abs(gm) > bound_at(m, x_tmp_)))
                            gm = static_cast<Real>(s) * std::abs(gm);
                        if (gm == Real{0}) gm = static_cast<Real>(s) * std::numeric_limits<Real>::min();
                        st[static_cast<std::size_t>(sp++)] = Piece{m, gm, v.b, v.gb, v.depth + 1};
                        st[static_cast<std::size_t>(sp++)] = Piece{v.a, v.ga, m, gm, v.depth + 1};
                    }
                    return r0;   // budget spent: as before
                };
                if (drift_only && k == scan_from) {
                    // the zero start's interval: only its drift out of the band
                    if (static_cast<Real>(s) * gb < Real{0}) drift_out(true);
                } else if (ga * gb < Real{0}) {
                    // coming back from past the threshold is no event
                    if (starts_admissible_(p.type, ga) && confirmed())
                        root = first_crossing(ta, ga, tb, gb);
                } else if (gb == Real{0}) {
                    // zero to zero is no crossing (a diode at rest)
                    if (ga != Real{0} && starts_admissible_(p.type, ga) && confirmed())
                        root = tb;
                } else if (dio && static_cast<Real>(s) * gb < Real{0}
                           && !(static_cast<int>(ip) == last_fired_index_ && ta == last_fired_t_)) {
                    drift_out(false);
                } else if (dio && ga * gb > Real{0} && static_cast<Real>(s) * ga > Real{0}
                           && aq_of()
                           && (Gauge ? !clear(ta, ga, tb, gb) && (gside >= 0 || affine())
                                          : !certified(ta, ga, tb, gb) && affine()
                                             && !ring_clear(ta, ga, tb, gb))
                           && ((rung_start && k == scan_from) || std::abs(ga) > bound_at(ta, xa()))
                           && std::abs(gb) > bound_at(tb, x_at(k + 1))) {
                    // F-X-5: halve until each piece is certified or holds a significant
                    // sign change (the first in time); a piece at the depth cap or
                    // touching zero inside the band is left (no event, as before)
                    struct Piece { Real a, ga, b, gb; int depth; };
                    std::array<Piece, 48> st{};
                    int sp = 0, budget = halve_budget;
                    st[static_cast<std::size_t>(sp++)] = Piece{ta, ga, tb, gb, 0};
                    while (sp > 0 && !root && budget-- > 0) {
                        const Piece v = st[static_cast<std::size_t>(--sp)];
                        if (v.depth > 0 && (Gauge ? clear(v.a, v.ga, v.b, v.gb)
                                                       : certified(v.a, v.ga, v.b, v.gb) || ring_clear(v.a, v.ga, v.b, v.gb))) continue;
                        if (v.depth >= 40 || !(v.b - v.a > t_tol)) continue;
                        const Real m = Real{0.5} * (v.a + v.b);
                        const Real gm = g_at(m);
                        // a crossing out of the admissible side only (a piece that starts
                        // past the threshold is a way back: no event, as in the scan)
                        if (gm * v.ga < Real{0} && static_cast<Real>(s) * v.ga > Real{0}
                            && std::abs(gm) > bound_at(m, x_tmp_)) {
                            root = first_crossing(v.a, v.ga, m, gm);
                            break;
                        }
                        st[static_cast<std::size_t>(sp++)] = Piece{m, gm, v.b, v.gb, v.depth + 1};
                        st[static_cast<std::size_t>(sp++)] = Piece{v.a, v.ga, m, gm, v.depth + 1};
                    }
                } else if (dio && ga * gb > Real{0} && static_cast<Real>(s) * ga > Real{0}
                           && aq_none && std::abs(ga) > bound_at(ta, xa())
                           && std::abs(gb) > bound_at(tb, x_at(k + 1))) [[unlikely]] {
                    // no certificate (a mode without a tier-1 eigenbasis; aq_none: the branch
                    // above, same prefix, already asked aq_of()): the ends alone
                    // hid a dip through the threshold and back inside one scan interval
                    root = uncertified_dip_(p, *dio, s, t0, x0, t1, x1, ta, xa(), ga, tb,
                                            x_at(k + 1), gb, t_tol, result.n_predicate_evals);
                }
                ga = gb;
            }
            if (!root) continue;
            // 1e-15 s: one instant for two predicates' roots (≥ 1e3·t_tol at t ≤ 1 s,
            // far below any resolved time scale): the priority decides between them
            if (!best.has_value()
                || *root < best->t_event - Real{1e-15}
                || (std::abs(*root - best->t_event) <= Real{1e-15}
                    && p.priority < best_priority)) {
                best = PredicateEvent{
                    .t_event = *root,
                    .name = &p.name,
                    .type = p.type,
                    .x_at_event = {},
                    .aux_index = p.aux_index,
                    .pred_index = static_cast<int>(ip),
                };
                best_priority = p.priority;
            }
        }
        if (best.has_value()) {
            advance_(t0, x0, best->t_event - t0, x_evt_);
        }
        return best;
    }

    /// A predicate with both ends of [ta, tb] on its admissible side, in a mode the
    /// F-X-5 certificate cannot cover: a dip through the threshold and back between
    /// the ends (the PSFB's rectifier D1 after a grazing turn-on: +0.047 A, -0.136 A
    /// 4.2 ns later, +2.39 A at the 20 ns end, under a Pade-tier mode). Where a
    /// slope points to the threshold (s·g' < 0 at ta, or > 0 at tb) and the Hermite
    /// cubic through (g, g') at the ends has an interior minimum past the threshold,
    /// g is read there; a read on the admissible side below both ends splits the
    /// piece and both halves are read the same way (depth 6); a read past the
    /// threshold brackets a root (not necessarily the first) with the piece's start.
    /// g' = the state's share c·ẋ plus the sources' share ∂g/∂t, a difference at fixed
    /// state between 1e-3 and 2e-3 of the way into the piece (neither end is read: a
    /// source edge on a step end is not straddled; a DC source's share is exactly zero).
    /// shortcut: a heuristic, not a certificate (a dip the cubics never point at
    /// stays missed); upgrade with a bound on g'' if one is ever cheap.
    template <class P>
    PULSIM_HOOKS_NOINLINE std::optional<Real> uncertified_dip_(
        const P& p, const SchedulerDiode& dio, int s, Real t0, const Vector& x0, Real t1,
        const Vector& x1, Real ta, const Vector& xa, Real ga, Real tb, const Vector& xb, Real gb,
        Real t_tol, std::size_t& n_evals)
        requires HasExactStep<System> {
        if constexpr (requires { system_.rhs(ta, xa); }) {
            const Real sr = static_cast<Real>(s);
            // the scan's own reads (locate_event_exact_impl_'s g_at / bound_at), by value:
            // no closure of the hot loop escapes into this cold path
            const Real s0 = std::max(signal_scale_(dio, t0, x0), signal_scale_(dio, t1, x1));
            const Real v0 = std::max(signal_abs_(dio, t0, x0), signal_abs_(dio, t1, x1));
            const auto g_at = [&](Real tau) {
                advance_(t0, x0, tau - t0, x_tmp_);
                ++n_evals;
                return p.value(tau, x_tmp_);
            };
            // te: a point of the piece on the side the source difference is taken toward
            const auto slope = [&](Real t, const Vector& x, Real te) {
                if constexpr (requires { system_.rhs_into(t, x, dip_rhs_); }) {
                    system_.rhs_into(t, x, dip_rhs_);   // sized once: no heap call per read
                    dip_x_ = x + dip_rhs_;
                } else {
                    dip_x_ = x + system_.rhs(t, x);
                }
                const Real d = Real{1e-3} * (te - t), t1 = t + d, t2 = t + Real{2} * d, dt = t2 - t1;
                n_evals += dt != Real{0} ? 4 : 2;
                const Real src = dt != Real{0} ? (p.value(t2, x) - p.value(t1, x)) / dt : Real{0};
                return p.value(t, dip_x_) - p.value(t, x) + src;
            };
            struct Piece { Real a, ga, da, b, gb, db; int depth; bool ga_sig; };
            std::array<Piece, 16> st{};
            int sp = 0;
            st[static_cast<std::size_t>(sp++)] = Piece{ta, ga, slope(ta, xa, tb), tb, gb, slope(tb, xb, ta), 0, true};
            while (sp > 0) {
                const Piece v = st[static_cast<std::size_t>(--sp)];
                if (!(sr * v.da < Real{0} || sr * v.db > Real{0}) || !(v.b - v.a > t_tol)) continue;
                // the cubic on u in [0, 1]: c0 + c1·u + c2·u² + c3·u³
                const Real H = v.b - v.a, m0 = v.da * H, m1 = v.db * H;
                const Real c1 = m0, c2 = Real{3} * (v.gb - v.ga) - Real{2} * m0 - m1,
                           c3 = Real{2} * (v.ga - v.gb) + m0 + m1;
                // only a valley the cubic shows (an interior minimum below both ends) is
                // read: a monotone approach to the threshold costs no evaluation
                const Real lo = std::min(sr * v.ga, sr * v.gb);
                Real u = Real{-1}, best = lo;
                const Real qa = Real{3} * c3, qb = Real{2} * c2, disc = qb * qb - Real{4} * qa * c1;
                for (const Real r : {qa != Real{0} && disc >= Real{0} ? (-qb + std::sqrt(disc)) / (Real{2} * qa) : -Real{1},
                                     qa != Real{0} && disc >= Real{0} ? (-qb - std::sqrt(disc)) / (Real{2} * qa) : -Real{1},
                                     qa == Real{0} && qb != Real{0} ? -c1 / qb : -Real{1}}) {
                    if (!(r > Real{0} && r < Real{1})) continue;
                    const Real hv = sr * (v.ga + r * (c1 + r * (c2 + r * c3)));
                    if (hv < best) { best = hv; u = r; }
                }
                if (u < Real{0} || !(best < Real{0})) continue;
                const Real tm = v.a + u * H;
                const Real gm = g_at(tm);   // x_tmp_ holds the state at tm
                const bool gm_sig = std::abs(gm) > signal_bound_(dio, tm, x_tmp_, s0, v0);
                // [a, tm] brackets a sign change; like the scan's confirmed(), one significant
                // end suffices (an in-band gm past the threshold after a significant ga)
                if (sr * gm < Real{0}) {
                    if (gm_sig || v.ga_sig)
                        return locate_root_bracket(g_at, v.a, tm, v.ga, gm, t_tol,
                                                   output_rtol_ == Real{0} && !rule_off_exact_());
                    continue;
                }
                // refine only while the reads descend into the valley
                if (!(sr * gm < lo) || v.depth >= 6 || sp + 2 > static_cast<int>(st.size())) continue;
                const Real dm = slope(tm, x_tmp_, v.b);
                // the later piece first on the stack: the earlier one is read first
                st[static_cast<std::size_t>(sp++)] = Piece{tm, gm, dm, v.b, v.gb, v.db, v.depth + 1, gm_sig};
                st[static_cast<std::size_t>(sp++)] = Piece{v.a, v.ga, v.da, tm, gm, dm, v.depth + 1, v.ga_sig};
            }
        } else {
            (void)p; (void)dio; (void)s; (void)t0; (void)x0; (void)t1; (void)x1; (void)ta;
            (void)xa; (void)ga; (void)tb; (void)xb; (void)gb; (void)t_tol; (void)n_evals;
        }
        return std::nullopt;
    }
    Vector dip_x_, dip_rhs_;   // uncertified_dip_'s work state

    /// Exact advance into a caller buffer (no allocation when the
    /// System offers `exact_advance_state_into`).
    void advance_(Real t, const Vector& x, Real h, Vector& out) const
        requires HasExactStep<System> {
        if constexpr (requires {
                          system_.exact_advance_state_into(t, x, h, out);
                      }) {
            system_.exact_advance_state_into(t, x, h, out);
        } else {
            out = system_.exact_advance_state(t, x, h);
        }
    }

    /// After an event that changed the mode or a source's piece, the
    /// exact path also stops at the instants that resolve the new mode's
    /// fast transient (exact_fast_samples): a mode decaying in 14 ns read
    /// through a 200 ns output step was drawn as one ramp, and the
    /// harness's interpolated measure read it 3 % of the span off while
    /// every sample was exact. Extra samples only; no state is touched.
    void plan_fast_samples_(Real t_e, bool changed) {
        if (changed && output_rtol_ > Real{0}) output_jump_ = true;
        if constexpr (requires { system_.exact_fast_samples(t_e, Real{}, fast_t_); }) {
            if (!changed) return;   // a dropped same-mask edge keeps the plan
            fast_k_ = 0;
            fast_t_.clear();
            if (system_.has_exact_step()) {
                // floor 1/dt_max where every step end is a row (no output rule, no dt_out)
                if (output_rtol_ > Real{0} || dt_out_ > Real{0}) system_.exact_fast_samples(t_e, dt_max_, fast_t_);
                else if (rule_off_exact_())   // the projected cluster is no sample; no 1e-5·h floor
                    system_.exact_fast_samples(t_e, dt_max_, fast_t_, Real{1}, projection_threshold_(t_e));
                else system_.exact_fast_samples(t_e, dt_max_, fast_t_, Real{1});
            }
        }
    }

    /// Consistent reinitialisation (event_projection.hpp), through the
    /// System's cached eigenbasis when it has one.
    /// The dependent-state records of the settle's projections, which a
    /// reset to shadow_x_ undoes (the arbiter's mode projects again).
    [[nodiscard]] std::size_t reinit_log_size_() const {
        if constexpr (requires { system_.reinit_log_size(); }) return system_.reinit_log_size();
        return 0;
    }
    [[nodiscard]] bool reinit_tracked_() const {
        return requires { system_.truncate_reinit_log(std::size_t{0}); };
    }
    void truncate_reinit_log_(std::size_t n) {
        if constexpr (requires { system_.truncate_reinit_log(n); }) system_.truncate_reinit_log(n);
    }
    void undo_reinit_records_() {
        if constexpr (requires { system_.truncate_reinit_log(reinit_mark_); })
            system_.truncate_reinit_log(reinit_mark_);
    }

    /// A run without the output rule and without dt_out (dt, output_rtol=0)
    /// whose every step end is a row resolves every mode of an exact step, as
    /// the rule does: only the parasitic cluster (exact_settle_length's cut) is
    /// projected, and a root's exact zero stays on the near side (the rule's
    /// locator). 100/dt_max there collapsed the forward converter's rectifier
    /// turn-off transient (ns) and booked it whole to the switch: the rectifier
    /// read 0.113 W for 0.841 W; the zero-is-root locator then left a
    /// phase-shifted bridge's freewheel diode OFF at +0.8 V (refused).
    /// A Pade (tier-2) mode takes the rule as a tier-1 one does, as without a
    /// grid: at critical damping dt makes the step exact (tier 2) where the
    /// no-grid h refuses it, and 100/dt_max read the rectifier -99.6 %.
    /// shortcut: branch-form circuits, and a mode without an exact step while
    /// the run is in it, keep 100/dt_max and the zero-is-root locator (the
    /// phase-shifted bridge's settle refused there: branch form also without a
    /// grid); dt_out keeps them (its rows draw a resolved spike as one chord);
    /// upgrade when those settles hold
    [[nodiscard]] bool rule_off_exact_() {
        if (output_rtol_ > Real{0}) return false;
        if constexpr (requires { system_.has_tier1_step(); system_.any_branch_form(); }) {
            if (branch_form_ < 0) branch_form_ = system_.any_branch_form() ? 1 : 0;
            // per mode, no latch (a resumed run starts where the first one stopped): a mode
            // without an exact step keeps the release rule while the run is in it
            return branch_form_ == 0 && system_.has_exact_step();
        }
        return false;
    }

    /// project_'s fast threshold [1/s] at t.
    [[nodiscard]] Real projection_threshold_(Real t) {
        Real thr = Real{100} / dt_max_;
        if constexpr (HasExactStep<System>) {
            if ((output_rtol_ > Real{0} && system_.has_exact_step()) || rule_off_exact_()) {
                thr = Real{1} / (kParasiticFraction * resolved_scale_(t));
            }
        }
        return thr;
    }

    void project_(Real t, Vector& x) {
        proj_xin_ = x;   // note_projection_: a chain or a restart
        // dependent states first, whatever the event projection says: an
        // inconsistent state is not a state of the mode (DECISIONS,
        // dependent states)
        if constexpr (requires { system_.reinit_to_constraint(t, x); }) {
            system_.reinit_to_constraint(t, x);
        }
        if constexpr (HasABInterface<System>) {
            if (!enable_event_projection_) {
                return;
            }
            const Real thr = projection_threshold_(t);
            if constexpr (requires { system_.project_slow(t, x, thr); }) {
                if constexpr (requires(Vector& y) { system_.recover_full_into(t, x, y);
                                                     system_.recover_from_state();
                                                     system_.fast_cluster_tau(thr); }) {
                    // every projection is recorded, rule on or off (F-SB-3 / F-R-3: the
                    // collapsed transient is a reported jump, never silent). Rule off only
                    // one that moved x, and from x alone: no recovery (it evaluates the
                    // sources and a user's b_extra_fn), no allocation (the default path)
                    proj_xpre_ = x;
                    system_.project_slow(t, x, thr);
                    // a collapsed transient that carried a real state (an interrupted
                    // inductor current) is an impulse record with its energy (F-5-10)
                    if constexpr (requires { system_.record_event_projection(t, x, x, proj_from_, thr); })
                        if (!start_decision_) {
                            system_.record_event_projection(t, proj_xpre_, x, proj_from_, split_off_ ? Real{0} : thr);
                            if constexpr (requires { system_.has_open_split(); system_.mark_event_split_inexact(); }) {
                                // this event's checked cut read the laws on the trajectory; its
                                // re-settle's projections start from the cut's drift-free state,
                                // where the opened diode can read forward at the first sample
                                const bool checked = cut_checked_t_ == t;
                                if (std::exchange(split_broken_, false)
                                    || (!split_off_ && !checked && system_.has_open_split()
                                        && split_breaks_law_(t, proj_xpre_, thr, std::numeric_limits<Real>::infinity())))
                                    system_.mark_event_split_inexact();
                            }
                        }
                    proj_thr_ = thr;   // cut_collapse_at_reversal_'s split
                    if (output_rtol_ > Real{0}) {
                        proj_y0_.resize(system_.recover_from_state().rows());
                        system_.recover_full_into(t, proj_xpre_, proj_y0_);
                        proj_y1_.resize(proj_y0_.size());
                        system_.recover_full_into(t, x, proj_y1_);
                        note_projection_(t, x, thr);
                    } else if (x != proj_xpre_ || (proj_pending_ && t == proj_t_)) {
                        // (a still round at the pending instant: a restart clears the record)
                        note_projection_state_(t, x, thr);
                    }
                    return;
                }
                system_.project_slow(t, x, thr);
            } else {
                x = project_onto_slow_manifold(
                    system_.A_matrix(), system_.b_vector(t), x, thr);
            }
        }
    }

    /// Settle the diodes, project onto the settled mode's slow
    /// manifold, and settle again on the projected state (repeat while
    /// the mask changes, at most four passes). The projection relaxes
    /// the g_off modes, which can leave a diode forward-biased whose
    /// predicate would then start past its crossing and never fire:
    /// a series diode feeding an LC from rest stayed OFF for the whole
    /// run (v_C = 3.3e-6 V of a 10 V step) before this.
    /// The mask with the event's gates and the given diode bits.
    [[nodiscard]] MaskT effective_gates_(const MaskT& m, const MaskT& bits) const {
        if constexpr (HasNodePairVoltage<System>) {
            if (has_diodes_) return m.overlay(bits, diode_owned_);
        }
        (void)bits;
        return m;
    }

    /// One event's diode decision (t = 0 and fire_event_): today's settle,
    /// or the LCP (mode_selection='lcp'); the shadow comparison and the
    /// default-mode guard after the settle. `gates_prev`: the event's
    /// gates with the diode bits from before it; `prev_bits` those bits;
    /// `rec` the mask x was integrated in.
    void decide_modes_(Real t, Vector& x, MaskT& mask, const MaskT& gates_prev,
                       const MaskT& prev_bits, const MaskT& rec,
                       PEDResult<MaskT>& result) {
        // a decision that rejected a candidate as an ideal loop and then found no
        // admissible mode is refused by the loop's name: that loop is the cause
        rejected_loop_.reset();
        last_select_ray_ = false;
        proj_from_ = rec;       // record_event_projection: the devices that switched
        if constexpr (requires { system_.close_event_projection(); }) system_.close_event_projection();
        commit_projection_();   // the previous event's projection record
        try {
            decide_modes_impl_(t, x, mask, gates_prev, prev_bits, rec, result);
        } catch (const UnsupportedError& e) {
            // only a selection that ended on a secondary ray (pwl's rule), not a
            // consistent_mode thrown after a successful one (stale q_he_)
            if (e.feature() == "consistent_mode" && !rejected_loop_ && last_select_ray_)
                classify_refusal_(gates_prev, prev_bits, rec);
            if (e.feature() == "consistent_mode" && rejected_loop_) {
                const UnsupportedError loop = *rejected_loop_;
                rejected_loop_.reset();
                // the loop's own advice, not consistent_mode's ("add the missing
                // path" is wrong for a loop: F-4-1)
                throw UnsupportedError("dsed", loop.feature(), loop.device(), loop.kind(),
                                       std::string{loop.what()}
                                       + " No other mode of the diodes is admissible.");
            }
            throw;
        }
        rejected_loop_.reset();
    }
    std::optional<UnsupportedError> rejected_loop_;
    bool last_select_ray_ = false;   // the last run_selector_ ended on a secondary ray
    /// F-4-1: a failed selection is classified on the selector's closure candidate
    /// (every ideal diode the posed network does not reverse-bias closed), the rule
    /// pwl uses: a loop of sources there names the refusal, not `consistent_mode`.
    void classify_refusal_(const MaskT& gates_prev, const MaskT& prev_bits, const MaskT& rec) {
        if constexpr (HasNodePairVoltage<System> && HasExactStep<System>) {
            if (shadow_ports_.size() != diodes_.size()) return;
            std::vector<char> base(diodes_.size());
            for (std::size_t j = 0; j < diodes_.size(); ++j)
                base[j] = prev_bits.get(diodes_[j].switch_idx) ? 1 : 0;
            const auto cand = selector_.closure_candidate(shadow_ports_, base,
                                                          selector_.tol * last_scale_.vscale);
            MaskT m = gates_prev;
            for (std::size_t j = 0; j < diodes_.size(); ++j)
                m.set(diodes_[j].switch_idx, cand[j] != 0);
            system_.set_mask(m);
            try {
                (void)system_.has_exact_step();
            } catch (const UnsupportedError& e) {
                if (candidate_refusal_(e)) rejected_loop_ = e;
            } catch (const std::exception&) {
                // another refusal of that mode: not a structure, consistent_mode stands
            }
            system_.set_mask(rec);
        } else {
            (void)gates_prev; (void)prev_bits; (void)rec;
        }
    }
    /// A candidate mode the extraction cannot pose: an ON ideal diode closing a
    /// loop of sources and closed ideal elements, or a capacitor loop through a
    /// time-varying source. The candidate is rejected and the search goes on; the
    /// run is refused (by that name) only when no admissible mode remains.
    [[nodiscard]] static bool candidate_refusal_(const UnsupportedError& e) {
        return e.feature() == "ideal_voltage_loop" || e.feature() == "source_capacitor_loop";
    }
    void decide_modes_impl_(Real t, Vector& x, MaskT& mask, const MaskT& gates_prev,
                            const MaskT& prev_bits, const MaskT& rec,
                            PEDResult<MaskT>& result) {
        if constexpr (HasNodePairVoltage<System>) {
            // a gauge fallback's settle is today's default one, guarded: the guard is lent
            // for that decision only
            struct GuardLend_ {
                bool& g;
                bool lent = false;
                ~GuardLend_() { if (lent) g = false; }
            } lend{guard_};
            if (has_diodes_ && lcp_decides_) {
                auto& rep = result.mode_shadow;
                rep.enabled = rep.decides = true;
                rep.h_e = shadow_.h_e;
                const MaskT bits_in = diode_bits_;
                diode_bits_ = prev_bits;
                bool decided = true;
                try {
                    mask = lcp_apply_(t, x, gates_prev, prev_bits, rec, rep);
                } catch (const UnsupportedError& e) {
                    // mode_selection='auto' (owner, 2026-12-01): a decision whose port
                    // problem has a gauge island (not built: DECISIONS F14) is the
                    // settle's, counted; an explicit 'lcp' keeps the refusal by name
                    if (!lcp_gauge_settle_ || e.feature() != "floating_node" || e.kind() != "Diode"
                        || !e.device().empty())
                        throw;
                    decided = false;
                    diode_bits_ = bits_in;   // the settle's entry: the event's bits and mask
                    system_.set_mask(mask);
                    rejected_loop_.reset();
                    ++rep.gauge_settled;
                    if (!guard_) { guard_ = true; lend.lent = true; }
                }
                if (decided) {
                    ++rep.lcp_events;
                    if (settle_decisions_ && loc_fired_ >= 0)
                        keep_located_crossing_(t, x, gates_prev, prev_bits, mask, rep);
                    const std::size_t mk = reinit_log_size_();
                    held_x_ = x;
                    split_off_ = false;
                    cut_opened_(t, x, mask, prev_bits);
                    project_(t, x);
                    resettle_projected_(t, x, mask, held_x_, mk);
                    return;
                }
            }
            if (shadow_.enabled || guard_) shadow_x_ = x;
            reinit_mark_ = reinit_log_size_();
            settle_rounds_ = 0;
            // the settle found no mode; the guard's arbiter decides from the
            // held state (an LCP refusal there names the diode)
            const auto arbitrate = [&] {
                result.mode_guard.enabled = true;
                ++result.mode_guard.settle_caps;
                x = shadow_x_;
                undo_reinit_records_();
                diode_bits_ = prev_bits;
                mask = lcp_apply_(t, x, gates_prev, prev_bits, rec, result.mode_guard.lcp);
                const std::size_t mk = reinit_log_size_();
                split_off_ = false;
                cut_opened_(t, x, mask, prev_bits);
                project_(t, x);
                resettle_projected_(t, x, mask, shadow_x_, mk);
            };
            try {
                settle_and_project_(t, x, mask);
            } catch (const ConvergenceFailure& e) {
                // the settle's round cap: with the guard on, the LCP decides (#25)
                if (!guard_ || guard_refuses_ || e.kind() != ConvergenceKind::Settle) throw;
                arbitrate();
                return;
            } catch (const std::runtime_error& e) {
                // A settle round reached a mode the extraction cannot pose (a node
                // left with no conductance at all): counted as a settle cap. A
                // g_off = 0 freewheel behind a g_off = 0 series diode: the cut-set
                // took the current to 0, the series diode then turned OFF and its
                // node floated (G_aa singular); the LCP hands the current to D.
                if (!guard_ || guard_refuses_
                    || std::string_view{e.what()}.find("G_aa is singular")
                           == std::string_view::npos)
                    throw;
                arbitrate();
                return;
            } catch (const UnsupportedError& e) {
                // a settle round turned an ideal diode ON into a loop of sources:
                // that mode is not a candidate; the LCP decides among the others
                if (!guard_ || guard_refuses_ || !candidate_refusal_(e)) throw;
                rejected_loop_ = e;
                arbitrate();
                return;
            }
            shadow_compare_(t, shadow_x_, gates_prev, prev_bits, result, &rec);
            guard_check_(t, x, mask, gates_prev, prev_bits, rec, result);
        } else {
            (void)gates_prev; (void)prev_bits; (void)rec; (void)result;
            settle_and_project_(t, x, mask);
        }
    }

    /// Selector at (t, x_held), previous mode `prev_bits` over
    /// `gates_prev`, the state read under `rec`; counters into `rep`.
    /// The judge arbitrates leak pins. Leaves the mask at `rec`.
    events::ModeSelection run_selector_(Real t, const Vector& x_held,
                                        const MaskT& gates_prev,
                                        const MaskT& prev_bits, const MaskT& rec,
                                        ModeShadowReport& rep)
        requires HasNodePairVoltage<System> {
        if (shadow_ports_.empty()) {
            for (const auto& d : diodes_) {
                // a branch-form diode is a port with its own R_on; an ideal one
                // (R_on = 0) is posed OFF (pwl::select_site)
                shadow_ports_.push_back(events::DiodePort{
                    d.var >= 0 ? d.R_on : Real{1} / d.g_on, d.g_off, d.V_f, d.V_th});
                shadow_nodes_.emplace_back(d.from, d.to);
                shadow_labels_.push_back(d.label);
                // the user's name (.device of a refusal, F-3-2): the label without its branch
                const auto cut = d.label.rfind(" (branch #");
                shadow_names_.push_back(cut == std::string::npos ? d.label : d.label.substr(0, cut));
            }
        }
        auto& prev = sel_prev_;   // reused (run_selector_ is not re-entrant): no heap block per event
        prev.resize(diodes_.size());
        for (std::size_t j = 0; j < diodes_.size(); ++j)
            prev[j] = prev_bits.get(diodes_[j].switch_idx) ? 1 : 0;
        system_.set_mask(rec);
        // the start's `rec` is a guess, never integrated: its recovery map can turn a
        // given inductor current into g_off volts (F-S-4); the state's own scale there
        events::CircuitScale sc;
        if constexpr (requires { system_.port_scale_state(x_held); }) {
            sc = start_decision_ ? system_.port_scale_state(x_held) : system_.port_scale(t, x_held);
        } else {
            sc = system_.port_scale(t, x_held);
        }
        selector_.passive = passivity_.passive();
        // test hook: the pre-F-Z-9 decision (a test shows the PSFB defect comes back without the floor)
        static const bool no_floor = std::getenv("PULSIM_TEST_LCP_NO_ROUNDING_FLOOR") != nullptr;
        if (no_floor) selector_.rounding_floor = false;
        selector_.gauge_release = lcp_decides_;   // F9 on dsed ('lcp' only, task 7.1)
        const auto sel = selector_.select(
            shadow_ports_, prev,
            [&](Real h, const std::vector<char>& anchor, DenseMatrix& Z, Vector& u) {
                auto m = gates_prev;   // posed in the anchor mode (DECISIONS #30)
                for (std::size_t j = 0; j < diodes_.size(); ++j)
                    m.set(diodes_[j].switch_idx, anchor[j] != 0
                                               && !(diodes_[j].var >= 0 && diodes_[j].R_on == Real{0}));
                system_.diode_port_problem(m, t, x_held, h, shadow_nodes_, Z, u);
            },
            shadow_.h_e, sc,
            // a candidate whose ON ideal diode closes a loop of sources cannot be
            // posed: it is REJECTED as a candidate (judge 0, departs at once); the
            // run is refused only when no candidate can be posed
            [&](const std::vector<char>& m) {
                Real worst = Real{0};
                int c = 0;
                try {
                    // F-5-3: the horizons skip the parasitic transient, where an
                    // OFF pin dumps its inductor current into g_off (a 1 ps gate
                    // pulse lost): a pin OFF and forward-biased at t+ is not consistent
                    // (the LCP's decisions only: the default guard's repair keeps its judge)
                    c = lcp_decides_ && off_forward_at_(gates_prev, m, t, x_held, sc)
                            ? 0 : judge_(gates_prev, m, t, x_held, sc, worst);
                } catch (const UnsupportedError& e) {
                    if (!candidate_refusal_(e)) throw;
                    rejected_loop_ = e;
                }
                system_.set_mask(rec);
                return c;
            },
            [&](const std::vector<char>& m, const std::vector<char>& decided) {
                Real d = Real{0};
                try {
                    d = first_departure_(gates_prev, m, decided, t, x_held, sc);
                } catch (const UnsupportedError& e) {
                    if (!candidate_refusal_(e)) throw;
                    rejected_loop_ = e;
                }
                system_.set_mask(rec);
                return d;
            },
            // F9: ON port j only pins a leak-bounded island (pwl::PwlModePorts::
            // pins_island's rule) and the mode without it passes the judge
            [&](const std::vector<char>& on, std::size_t j) -> bool {
              if constexpr (!requires { system_.graph(); system_.pool(); }) {
                return false;   // a system without a netlist: no island test
              } else {
                if (diodes_[j].var >= 0 && diodes_[j].R_on == Real{0}) return false;   // ideal
                Real g_leak = Real{0};
                for (const auto& pp : shadow_ports_) g_leak = std::max(g_leak, pp.g_off);
                auto on_island = [&](const std::vector<char>& b) {
                    auto m = gates_prev;
                    for (std::size_t i = 0; i < diodes_.size(); ++i)
                        m.set(diodes_[i].switch_idx, b[i] != 0);
                    for (const auto& isl :
                         events::find_islands(system_.graph(), system_.pool(), m, g_leak))
                        for (const Index n : {shadow_nodes_[j].first, shadow_nodes_[j].second})
                            if (n >= 0 && n < static_cast<Index>(isl.in.size()) && isl.in[n])
                                return true;
                    return false;
                };
                if (on_island(on)) return false;
                std::vector<char> off = on;
                off[j] = 0;
                if (!on_island(off)) return false;
                Real worst = Real{0};
                int c = 0;
                try {
                    c = judge_(gates_prev, off, t, x_held, sc, worst);
                } catch (const UnsupportedError& e) {
                    if (!candidate_refusal_(e)) throw;
                } catch (const std::runtime_error&) {
                    c = 0;   // a released mode that cannot be solved is not released
                }
                system_.set_mask(rec);
                return c == 1;
              }
            });
        rep.gauge_released += static_cast<std::size_t>(sel.gauge_released);
        rep.lcps += static_cast<std::size_t>(sel.lcps);
        rep.pivots_total += static_cast<std::size_t>(sel.pivots_total);
        rep.max_pivots_per_event = std::max(rep.max_pivots_per_event, sel.pivots);
        rep.ties += static_cast<std::size_t>(sel.ties);
        rep.widenings += static_cast<std::size_t>(sel.widenings);
        rep.leak_pins += static_cast<std::size_t>(sel.leak_pins);
        rep.pin_judgements += static_cast<std::size_t>(sel.pin_judgements);
        rep.unfixed += static_cast<std::size_t>(sel.unfixed);
        rep.capped += static_cast<std::size_t>(sel.capped);
        rep.released += static_cast<std::size_t>(sel.released);
        rep.enumerations += static_cast<std::size_t>(sel.enumerations);
        rep.nonunique_modes += static_cast<std::size_t>(sel.nonunique_modes);
        rep.rounding_ties += static_cast<std::size_t>(sel.rounding_ties);
        last_select_ray_ = sel.status == events::LcpStatus::SecondaryRay;
        last_scale_ = sc;
        return sel;
    }

    /// The LCP decides: diode bits and the system mask from the selected
    /// mode; a failed selection raises the named refusal (D3, task 5).
    MaskT lcp_apply_(Real t, const Vector& x_held, const MaskT& gates_prev,
                     const MaskT& prev_bits, const MaskT& rec, ModeShadowReport& rep)
        requires HasNodePairVoltage<System> {
        const auto sel = run_selector_(t, x_held, gates_prev, prev_bits, rec, rep);
        events::raise_if_refused(sel, "dsed", t, shadow_labels_, passivity_, &shadow_names_);
        rejected_loop_.reset();   // a mode was selected: a later refusal is not that loop's
        for (std::size_t j = 0; j < diodes_.size(); ++j)
            diode_bits_.set(diodes_[j].switch_idx, sel.on[j] != 0);
        MaskT m = gates_prev.overlay(diode_bits_, diode_owned_);
        system_.set_mask(m);
        pose_or_open_loops_(t, x_held, gates_prev, m);
        release_band_ties_(t, x_held, m, sel.tied);
        pose_or_open_loops_(t, x_held, gates_prev, m);
        return m;
    }

    /// F5 (b) on the LCP. A located root is known only to its signal's band B: the
    /// fired diode still carries the residual of that time error, and the LCP, which
    /// reads the port at the located instant, routes it (keeps the fired diode, or
    /// turns its leg partner ON to carry it). The settle reads the same instant with
    /// the root's state and time error (zero_band_on_). When that test confirms the
    /// crossing's mode (the pre-event bits with the fired diode flipped) at every
    /// diode where the selection departs from it (the fired diode, or one the selection
    /// turns ON), the crossing's mode stands; the
    /// projection then takes the residual. bridge3_overlap (conductance): Dta's
    /// turn-off was located 2.5 ns early with +1.99e-4 A left (B = 8.9e-6 V on v_D,
    /// 8.9 mA); kept ON, its next event was the drift out of the band at -B, and the
    /// bridge chattered into -0.28 A (DiodeModeInconsistentError).
    PULSIM_HOOKS_NOINLINE void keep_located_crossing_(Real t, const Vector& x, const MaskT& gates_prev,
                                                      const MaskT& prev_bits, MaskT& mask,
                                                      ModeShadowReport& rep)
        requires HasNodePairVoltage<System> {
        const SchedulerDiode* f = diode_of_(loc_fired_);
        if (f == nullptr || !loc_dx_on_ || loc_dx_.size() != x.size()) return;
        const MaskT sel_bits = diode_bits_;
        diode_bits_ = prev_bits;
        diode_bits_.set(f->switch_idx, !loc_root_mask_.get(f->switch_idx));
        const MaskT cross = gates_prev.overlay(diode_bits_, diode_owned_);
        bool departs = false, confirmed = true;
        for (const auto& d : diodes_) {
            const bool c = cross.get(d.switch_idx);
            if (mask.get(d.switch_idx) == c) continue;
            departs = true;
            // only a selection that routes the residual: the fired diode kept, or another
            // turned ON to carry it. One that turns further diodes OFF (a boost PFC's
            // bridge pair at its inductor's DCM zero, a tie at zero current) is the LCP's.
            if ((c && &d != f) || zero_band_on_(t, x, d, cross, tie_band_(t, x), !c) != c) {
                confirmed = false;
                break;
            }
        }
        if (!departs || !confirmed) {
            diode_bits_ = sel_bits;
            system_.set_mask(mask);
            return;
        }
        mask = cross;
        system_.set_mask(mask);
        pose_or_open_loops_(t, x, gates_prev, mask);
        ++rep.crossings_kept;
    }

    /// A selected mode whose ON ideal diode closes a loop of sources and closed
    /// ideal elements (two ideal diodes in parallel: the LCP's zero-impedance ports
    /// leave the split undefined) cannot be posed. That diode is turned OFF, as the
    /// implicit engines do, when the mode left is consistent on its own trajectory
    /// (the judge); otherwise the loop is refused by its name.
    void pose_or_open_loops_(Real t, const Vector& x_held, const MaskT& gates_prev, MaskT& m)
        requires HasNodePairVoltage<System> {
        if constexpr (HasExactStep<System>) {
            for (std::size_t k = 0;; ++k) {
                try {
                    (void)system_.has_exact_step();
                    return;
                } catch (const UnsupportedError& e) {
                    if (!candidate_refusal_(e) || k >= diodes_.size()) throw;
                    rejected_loop_ = e;
                    // the named diode first, then every other ON ideal one: the
                    // first whose opening leaves a mode its own trajectory keeps
                    std::vector<const SchedulerDiode*> cands;
                    for (const auto& d : diodes_)
                        if (diode_bits_.get(d.switch_idx) && d.reads_current() && d.R_on == Real{0}) {
                            if (d.label == e.device() || d.label.starts_with(e.device() + " ("))
                                cands.insert(cands.begin(), &d);
                            else
                                cands.push_back(&d);
                        }
                    const SchedulerDiode* hit = nullptr;
                    for (const auto* cd : cands) {
                        std::vector<char> mode(diodes_.size());
                        for (std::size_t j = 0; j < diodes_.size(); ++j)
                            mode[j] = diodes_[j].switch_idx != cd->switch_idx
                                      && diode_bits_.get(diodes_[j].switch_idx);
                        Real worst = Real{0};
                        int c = 0;
                        try {
                            c = judge_(gates_prev, mode, t, x_held, last_scale_, worst);
                        } catch (const UnsupportedError& e2) {
                            if (!candidate_refusal_(e2)) throw;
                            // another loop: the next round opens it, or refuses it; the
                            // same loop (named by the same diode): this opening is not in
                            // it (the PSFB opened its freewheeling D_LS_A for the
                            // rectifier's four-diode loop at 34.97 µs)
                            c = e2.device() != e.device() ? 1 : 0;
                        }
                        if (c != 0) { hit = cd; break; }
                    }
                    if (!hit) throw;
                    diode_bits_.set(hit->switch_idx, false);
                    m = gates_prev.overlay(diode_bits_, diode_owned_);
                    system_.set_mask(m);
                }
            }
        } else {
            (void)t; (void)x_held; (void)gates_prev; (void)m;
        }
    }

    /// A diode the LCP leaves OFF inside the zero band is a tie its
    /// trajectory decides (D4, as the settle's zero_band_on_): ON when its
    /// OFF-mode signal leaves the band upwards first. Gauss–Seidel, at most
    /// one pass per diode. A gated bridge from rest (sine through D1, D4)
    /// kept D1 OFF, its signal rising 3e4 V/s from exactly 0, while a pin
    /// held D4 ON: the predicate starts on its event side and never fires.
    /// Only the selector's remaining ties (`tied`): a port a pass DECIDED OFF
    /// (its gap clear of tol_w) is not reopened by a signal that sits in the
    /// band at t (F-4-3: the ideal PSFB's D1 decided OFF with a 3.4e-4 V gap,
    /// its C_j state at 1.3e-13 V, the ladder read that residue as forward and
    /// D1 went ON into a reverse current). Empty `tied`: every OFF diode (the
    /// default guard's repair, unchanged).
    void release_band_ties_(Real t, const Vector& x, MaskT& mask, const std::vector<char>& tied)
        requires HasNodePairVoltage<System> {
        // The band on the circuit's scale (sources included): from rest every node
        // is 0 V and zero_band_tol_ is 0, so a rounding-level look-ahead (1e-20 V)
        // turned a bridge diode ON (rounding fuzz: D2 of a tied bridge, 11 of 21).
        const Real tol = tie_band_(t, x);
        for (std::size_t pass = 0; pass < diodes_.size(); ++pass) {
            bool flipped = false;
            for (std::size_t jd = 0; jd < diodes_.size(); ++jd) {
                const auto& d = diodes_[jd];
                if (diode_bits_.get(d.switch_idx) || (!tied.empty() && !tied[jd])) continue;
                const Real sig = models::SwitchedDiode::crossing_signal(
                    false, system_.node_pair_voltage(d.from, d.to, t, x), d.params());
                const MaskT before = mask;
                try {
                    if (!(std::abs(sig) <= tol) || !zero_band_on_(t, x, d, mask, tol, false))
                        continue;
                    diode_bits_.set(d.switch_idx, true);
                    mask = mask.overlay(diode_bits_, diode_owned_);
                    system_.set_mask(mask);
                    if constexpr (HasExactStep<System>) (void)system_.has_exact_step();
                } catch (const UnsupportedError& e) {
                    // a tie released ON into a loop of closed ideal elements (a body
                    // diode across its closed switch) is not a mode: it stays OFF
                    if (!candidate_refusal_(e)) throw;
                    diode_bits_.set(d.switch_idx, false);
                    mask = before;
                    system_.set_mask(mask);
                    continue;
                }
                flipped = true;
            }
            if (!flipped) break;
        }
    }

    /// The default-mode guard: the settled mode, judged on its own exact
    /// trajectory from the state the run continues with. A violation is
    /// not continued silently: the event is decided again by the LCP from
    /// the held state; an LCP refusal there names the diode.
    void guard_check_(Real t, Vector& x, MaskT& mask, const MaskT& gates_prev,
                      const MaskT& prev_bits, const MaskT& rec,
                      PEDResult<MaskT>& result)
        requires HasNodePairVoltage<System> {
        if (!guard_ || !has_diodes_) return;
        auto& g = result.mode_guard;
        g.enabled = true;
        std::vector<char> settled(diodes_.size());
        for (std::size_t j = 0; j < diodes_.size(); ++j)
            settled[j] = diode_bits_.get(diodes_[j].switch_idx) ? 1 : 0;
        const MaskT cur = system_.current_mask();
        const events::CircuitScale sc = system_.port_scale(t, x);
        Real worst = Real{0};
        int worst_j = -1;
        int c = judge_(cur, settled, t, x, sc, worst, &worst_j, &prev_bits);
        system_.set_mask(cur);
        const bool from_x = c == 0;   // broken on the trajectory the run integrates
        if (c == 1) {
            // The projection jumps over the mode's fast transient, so a law broken
            // only inside it is invisible from x: judge again from the held state
            // (constraint re-initialised, no slow projection). The forward converter
            // kept its rectifier ON at gate-off: consistent at t+ and after the
            // projection, which drained L_o (2.7 A) through 2 MΩ of g_off in 23 ps.
            held_x_ = shadow_x_;
            const std::size_t mk = reinit_log_size_();
            if constexpr (requires { system_.reinit_to_constraint(t, held_x_); })
                system_.reinit_to_constraint(t, held_x_);
            truncate_reinit_log_(mk);
            Real w2 = Real{0};
            int j2 = -1;
            const int c2 = judge_(cur, settled, t, held_x_, sc, w2, &j2, &prev_bits);
            system_.set_mask(cur);
            if (c2 == 0) { c = 0; worst = w2; worst_j = j2; }
            // An impulsive re-initialisation (a cut-set or capacitor loop entered
            // from an inconsistent state) is where the value law cannot see a
            // diode's bias: the constrained recovery assumes the constraint. The
            // LCP's companion model sees the impulse; it confirms or repairs.
            // (A freewheel diode with g_off = 0 stayed OFF and the inductor's
            // current was cut, ΔW = ½·L·i², at every gate-off.)
            // At a located diode event (settle_decisions_) the constraint's jump is
            // the root's error, not an impulse (bridge3_overlap: a cut-set record of
            // 1.5e-18 J sent the LCP to the held state, which kept Dbb ON).
            else if (!settle_decisions_ && reinit_log_size_() > reinit_mark_) {
                c = 0;
                worst_j = -1;
            }
            // The projection's collapse is the same blind spot without a constraint:
            // the flyback's D1 read −24 V at t+ and its forward bias lived only inside the
            // 2.6e-13 s transient that cut the 2.06 A magnetising current (v_out 0 V).
            else if (!settle_decisions_ && proj_pending_ && proj_t_ == t
                     && off_forward_in_collapse_(t, x, cur, settled, sc, worst, worst_j)) {
                c = 0;
            }
        }
        if (c < 0) { ++g.unchecked; return; }
        ++g.checks;
        if (c != 0) return;
        const std::string who = worst_j >= 0
            ? diodes_[static_cast<std::size_t>(worst_j)].label : std::string{};
        const std::string what = who.empty()
            ? std::string{"the settled diode mode is entered through an impulsive "
                          "re-initialisation"}
            : "the settled diode mode violates the law of " + who
                  + " on its own trajectory (by " + sci_(worst) + " V)";
        // A gauge mode (D10, DECISIONS F14): the repair's port problem, posed with every
        // ideal ON diode open, is not built where that leaves a gauge island (it refused
        // by name before): the settle's mode stands, the centred predicates locate its end.
        if constexpr (requires(const MaskT& mm) { system_.mask_has_gauge(mm); }) {
            MaskT posed = gates_prev;
            for (const auto& d : diodes_)
                if (d.var >= 0 && d.R_on == Real{0}) posed.set(d.switch_idx, false);
            if (system_.mask_has_gauge(cur) || system_.mask_has_gauge(posed)) return;
        }
        const MaskT bits_settled = diode_bits_;
        diode_bits_ = prev_bits;
        events::ModeSelection sel;
        try {
            sel = run_selector_(t, shadow_x_, gates_prev, prev_bits, rec, g.lcp);
            events::raise_if_refused(sel, "dsed", t, shadow_labels_, passivity_, &shadow_names_);
            rejected_loop_.reset();   // a mode was selected: a later refusal is not that loop's
        } catch (const UnsupportedError& e) {
            throw UnsupportedError(
                "dsed", e.feature(),
                e.feature() == "consistent_mode" && !who.empty() ? who : e.device(),
                e.feature() == "consistent_mode" ? "Diode" : e.kind(),
                "dsed at t = " + sci_(t) + " s: " + what + ", and the "
                "complementarity selection refuses there: " + e.what());
        }
        if (sel.on == settled) {
            // the LCP agrees with the settle: nothing to repair here
            diode_bits_ = bits_settled;
            system_.set_mask(cur);
            ++g.confirmed;
            return;
        }
        // A repair that only turns ON diodes whose own crossing is still ahead is premature.
        // LLC with 1 nF across each rectifier: at D2's turn-on D3 reads 0.27 mV under its
        // threshold and crosses 1.064 ps (1.3 h_e) later; the judge reads an OFF diode at
        // 1e2·h_e, the LCP turned both ON at once, D3 entered with −0.268 A and the run's
        // diode-law check refused it. A forward converter's D3, 0.155 V under V_th at the
        // clamp diode's turn-on and crossing 4.7 ps later, was turned ON with it in runs
        // shorter than 9 µs only (h_e follows the run length): an event that depended on
        // t_end. The settled mode is what the run integrates from x, so an OFF diode
        // clearly inside its law at t and one resolution later turns on at its own
        // located crossing. Only for a violation read on that trajectory (from_x): the
        // held-state and impulse readings above see what x does not.
        if (from_x && premature_repair_(t, x, cur, settled, sel.on)) {
            diode_bits_ = bits_settled;
            system_.set_mask(cur);
            ++g.deferred;
            return;
        }
        if (guard_refuses_) {
            throw UnsupportedError(
                "dsed", "consistent_mode", who, "Diode",
                "dsed at t = " + sci_(t) + " s: " + what + " and the "
                "complementarity selection decides otherwise; with the mode guard off "
                "the settle's mode would be continued silently wrong. Leave the guard on "
                "(the default) or pass mode_selection='lcp'.");
        }
        ++g.repairs;
        g.repair_times.push_back(t);
        g.repair_diodes.push_back(who);
        g.repair_violations.push_back(worst);
        for (std::size_t j = 0; j < diodes_.size(); ++j)
            diode_bits_.set(diodes_[j].switch_idx, sel.on[j] != 0);
        mask = gates_prev.overlay(diode_bits_, diode_owned_);
        system_.set_mask(mask);
        pose_or_open_loops_(t, shadow_x_, gates_prev, mask);
        // the default guard (no LCP decisions) keeps releasing every band tie
        release_band_ties_(t, shadow_x_, mask, lcp_decides_ ? sel.tied : std::vector<char>{});
        pose_or_open_loops_(t, shadow_x_, gates_prev, mask);
        x = shadow_x_;
        undo_reinit_records_();
        const std::size_t mk = reinit_log_size_();
        project_(t, x);
        resettle_projected_(t, x, mask, shadow_x_, mk);
    }

    /// guard_check_'s premature repair: `on` (the LCP's mode) only adds diodes to
    /// `settled`, each of them clearly inside its OFF law (beyond its bound B) at t and at
    /// t + h_e on the settled mode's trajectory from x: none of their predicates has
    /// crossed, and the settled mode stays lawful past the locator's resolution. Leaves
    /// the mask at `cur`.
    PULSIM_HOOKS_NOINLINE bool premature_repair_(Real t, const Vector& x, const MaskT& cur,
                                                 const std::vector<char>& settled,
                                                 const std::vector<char>& on)
        requires HasNodePairVoltage<System> {
        if constexpr (HasExactStep<System>) {
            const Real d0 = std::min(shadow_.h_e, next_time_event_(t) - t);
            bool added = false;
            for (std::size_t j = 0; j < diodes_.size(); ++j) {
                if (settled[j] && !on[j]) return false;
                added = added || (on[j] && !settled[j]);
            }
            if (!added || !(d0 > Real{0})) return false;
            system_.set_mask(cur);
            if (!system_.has_exact_step()) return false;
            advance_(t, x, d0, x_tmp_);
            for (std::size_t j = 0; j < diodes_.size(); ++j) {
                if (!on[j] || settled[j]) continue;
                const auto& dd = diodes_[j];
                if (!(-law_signal_(dd, false, t, x) > signal_bound_(dd, t, x, Real{0}, Real{0}))
                    || !(-law_signal_(dd, false, t + d0, x_tmp_)
                         > signal_bound_(dd, t + d0, x_tmp_, Real{0}, Real{0})))
                    return false;
            }
            return true;
        } else {
            (void)t; (void)x; (void)cur; (void)settled; (void)on;
            return false;
        }
    }

    /// The guard's look inside the fast transient this event's projection collapsed
    /// (time constant proj_tau_), from the held state held_x_ along the settled mode
    /// `cur`: true when a diode OFF in `mode` breaks its law there (the judge's test, at
    /// τ, τ/10, τ/100, τ/1000). Only where the projection (held shadow_x_ → settled `xs`)
    /// removed a significant part of a state (|Δx_i| > ½|x_i| with |x_i| > 1e-6·max|x|:
    /// an interrupted current, not a leakage-level relaxation). Leaves the mask at `cur`.
    PULSIM_HOOKS_NOINLINE bool off_forward_in_collapse_(Real t, const Vector& xs, const MaskT& cur,
                                                        const std::vector<char>& mode,
                                                        const events::CircuitScale& sc,
                                                        Real& worst, int& worst_j)
        requires HasNodePairVoltage<System> {
        if constexpr (HasExactStep<System>) {
            if (!(proj_tau_ > Real{0}) || xs.size() != shadow_x_.size()
                || held_x_.size() != shadow_x_.size())
                return false;
            const Real floor = Real{1e-6} * shadow_x_.cwiseAbs().maxCoeff();
            bool cut = false;
            for (Eigen::Index i = 0; i < shadow_x_.size() && !cut; ++i)
                cut = std::abs(shadow_x_[i]) > floor
                      && std::abs(xs[i] - shadow_x_[i]) > Real{0.5} * std::abs(shadow_x_[i]);
            if (!cut) return false;
            Real d = proj_tau_;
            for (int k = 0; k < 4; ++k, d *= Real{0.1}) {
                system_.set_mask(cur);
                if (!system_.has_exact_step()) return false;   // no eigenbasis to advance with
                advance_(t, held_x_, d, x_tmp_);
                for (std::size_t j = 0; j < diodes_.size(); ++j) {
                    if (mode[j]) continue;
                    system_.set_mask(cur);
                    if (breaks_law_(diodes_[j], false, t + d, x_tmp_)
                        && !held_across_ideal_path_(diodes_[j], cur, t + d, x_tmp_, sc)) {
                        system_.set_mask(cur);
                        worst = law_signal_(diodes_[j], false, t + d, x_tmp_);
                        worst_j = static_cast<int>(j);
                        return true;
                    }
                }
            }
            system_.set_mask(cur);
        } else {
            (void)t; (void)xs; (void)cur; (void)mode; (void)sc; (void)worst; (void)worst_j;
        }
        return false;
    }

    /// After the LCP's mode is projected: the projection jumps over the mode's
    /// fast transient, and a diode whose bias the jump reverses beyond the band
    /// is flipped by its value law, then projected again (at most four rounds;
    /// a fifth flip refuses). Inside the LCP's band the LCP decides: the settle's
    /// cascade here cycled 64 rounds on a bridge at rest (t = 0, a 1e-15
    /// perturbation). The forward converter's repair (rectifier OFF at gate-off)
    /// collapsed the open transformer's current, leaving the rectifier
    /// forward-biased by the freewheel drop (0.0137 V) for the whole interval.
    /// Records: those of the final mode alone, re-initialised once from
    /// `x_held` (as settle_and_project_ does for a trial mode).
    /// A diode the re-settle flips because the event's projection reversed it, when its
    /// law breaks INSIDE the collapsed fast transient (from the held state `x_held` along
    /// the pre-flip mode `mask`, within 64 time constants of the cluster): it switches at
    /// that instant, not after the collapse. `x` becomes the state there, the event's
    /// record ends there (the exact span, split per device in the pre-flip mode), and the
    /// caller projects the rest in the flipped mode. A flyback rectifier opens 19.3 ps into
    /// its 9.75 ps leakage collapse: projecting the whole collapse in the rectifier-ON mode
    /// read its loss 2.4 % low. Flipped diodes whose law still holds at that instant keep
    /// their bit (the next pass decides them from the new state). A flip that only the
    /// slow part brings (none within 64 τ) keeps the projected state. With `check_laws` an ON
    /// diode that reverses in the rest of the collapse is cut again (up to 8 stages).
    PULSIM_HOOKS_NOINLINE bool cut_collapse_at_reversal_(
            Real t, Vector& x, const MaskT& mask, const Vector& x_held,
            const std::vector<std::pair<const SchedulerDiode*, bool>>& flips, bool check_laws = false)
        requires HasNodePairVoltage<System> {
        if constexpr (HasExactStep<System>
                      && requires(Vector& v) { system_.record_event_projection(t, v, v, proj_from_, Real{0}, Real{0});
                                               system_.fast_cluster_tau(Real{0});
                                               system_.project_slow(t, v, Real{0}); }) {
            if (!(proj_thr_ > Real{0}) || x_held.size() != x.size()) return false;
            // a branch-form diode (an ideal one, R_on = 0) gets no share of the split: its
            // collapse is projected whole, as before the split (its pre-flip mode may not be
            // posable: an ideal diode ON closing a loop with the source)
            for (const auto& f : flips)
                if (f.first->reads_current()) return false;
            system_.set_mask(mask);
            if (!system_.has_exact_step()) return false;
            Vector y(x.size()), dr(x.size());
            // one stage: the first reversal of `fl` along mode `m` from `xs` within 64 tau of
            // its cluster; `hi` its instant, `y` the state there, `dr` the span's slow drift,
            // `bits` the decision there. false: none. `brk`: the first scan sample (<= 8 tau)
            // where any diode breaks its law in `m` (split_breaks_law_'s samples, read here
            // from the same advances: the check redid them, 0.15 % of the flyback's run)
            Real brk = std::numeric_limits<Real>::infinity();
            const auto stage = [&](const MaskT& m, const Vector& xs,
                                   const std::vector<std::pair<const SchedulerDiode*, bool>>& fl,
                                   Real& hi, MaskT& bits) {
                brk = std::numeric_limits<Real>::infinity();
                system_.set_mask(m);
                // the mode's own cluster (proj_tau_ is the instant's largest, maybe another mode's)
                const Real tau = system_.fast_cluster_tau(proj_thr_);
                if (!(tau > Real{0}) || !system_.has_exact_step()) return false;
                // the flips' largest law signal along the mode (> 0: one reversed)
                const auto signal = [&](Real d) {
                    advance_(t, xs, d, y);
                    Real s = -std::numeric_limits<Real>::infinity();
                    for (const auto& [p, on] : fl) s = std::max(s, law_signal_(*p, on, t, y));
                    return s;
                };
                Real s_lo = signal(Real{0}), s_hi = 0;
                if (!(s_lo <= Real{0})) return false;   // broken before the collapse: not this case
                Real lo = Real{0};
                hi = Real{-1};
                for (Real d = tau / Real{1024}; d <= Real{64} * tau; d *= Real{2}) {
                    const Real s = signal(d);
                    if (check_laws && d <= Real{8} * tau && !std::isfinite(brk))   // only the checked cut reads it
                        for (const auto& dd : diodes_)
                            if (breaks_law_(dd, m.get(dd.switch_idx), t, y)) { brk = d; break; }
                    if (!(s <= Real{0})) { hi = d; s_hi = s; break; }
                    lo = d;
                    s_lo = s;
                }
                if (!(hi > Real{0})) return false;
                // Illinois on the bracket (the signal is a smooth sum of exponentials; bisection
                // to 1e-12 took ~40 exact advances per event: the flyback ran +7 %)
                int side = 0;
                for (int k = 0; k < 60 && hi - lo > Real{1e-12} * hi; ++k) {
                    Real mid = std::isfinite(s_hi) && s_hi > s_lo ? (lo * s_hi - hi * s_lo) / (s_hi - s_lo)
                                                                   : Real{0.5} * (lo + hi);
                    if (!(mid > lo && mid < hi)) mid = Real{0.5} * (lo + hi);
                    const Real s = signal(mid);
                    if (!(s <= Real{0})) {
                        hi = mid; s_hi = s;
                        if (side == 1) s_lo *= Real{0.5};
                        side = 1;
                    } else {
                        lo = mid; s_lo = s;
                        if (side == -1) s_hi *= Real{0.5};
                        side = -1;
                    }
                }
                advance_(t, xs, hi, y);
                // decided on the trajectory itself (the drift taken out below can move a current
                // that just crossed zero back over it)
                for (const auto& [p, on] : fl) bits.set(p->switch_idx, law_signal_(*p, on, t, y) > Real{0} ? !on : on);
                // the clock stays at t: the span's slow drift (the slow manifold's move) is taken
                // out, so only the collapse has advanced (L_o of the forward converter moved by
                // 1.2e-6 of its current, its di/dt over the 30 ps span, before)
                system_.set_mask(m);
                Vector p0 = xs, p1 = y;
                system_.project_slow(t, p0, proj_thr_);
                system_.project_slow(t, p1, proj_thr_);
                dr = p1 - p0;
                return true;
            };
            // x0 / x1: the span on the trajectory (the laws are read there: the drift taken
            // out can move a current that just crossed zero back over it, and the next mode
            // then read a law broken at its first sample); r0 / r1 the record's, drift out
            struct Cut { MaskT m; Vector x0, x1, r0, r1; Real hi, brk; };
            std::vector<Cut> cuts;
            MaskT bits = diode_bits_;
            Real hi = 0;
            if (!stage(mask, x_held, flips, hi, bits)) return false;
            cuts.push_back({mask, x_held, y, x_held, y - dr, hi, brk});
            // check_laws: the cut is the trajectory only if every diode keeps its law along
            // each span and along the rest of the collapse in the final mode. An ON diode that
            // reverses in the rest is cut again at its reversal (a two-secondary flyback at
            // g_off = 1e-6 S: D2 opens 26.6 ps, D1 38.1 ps into the collapse); any other break
            // cuts nothing (the event is booked as before, true returned)
            if (check_laws) {
                for (int k = 0; k < 8; ++k) {
                    const MaskT m = mask.overlay(bits, diode_owned_);
                    std::vector<std::pair<const SchedulerDiode*, bool>> on;
                    for (const auto& d : diodes_)
                        if (bits.get(d.switch_idx) && !d.reads_current()) on.emplace_back(&d, true);
                    if (on.empty() || !stage(m, cuts.back().x1, on, hi, bits)) break;
                    const Vector r0 = cuts.back().r1;
                    cuts.push_back({m, cuts.back().x1, y, r0, r0 + (y - cuts.back().x1) - dr, hi, brk});
                }
                // split_breaks_law_(t, c.x0, proj_thr_, c.hi) in c.m: its samples below c.hi
                for (const auto& c : cuts)
                    if (c.brk < c.hi) { system_.set_mask(mask); return true; }
                system_.set_mask(mask.overlay(bits, diode_owned_));
                const bool rest_breaks = split_breaks_law_(t, cuts.back().x1, proj_thr_, std::numeric_limits<Real>::infinity());
                system_.set_mask(mask);
                if (rest_breaks) return true;
            }
            diode_bits_ = bits;
            if (check_laws) cut_checked_t_ = t;
            // replaces the round x_held -> projected (a restart of the record from x_held);
            // each later stage chains, split in its own mode
            for (const auto& c : cuts) {
                system_.set_mask(c.m);
                system_.record_event_projection(t, c.r0, c.r1, proj_from_, proj_thr_, c.hi);
            }
            system_.set_mask(mask);
            x = cuts.back().r1;
            proj_xout_ = x;   // the next round chains the cut (diagnostics['event_projections'])
        } else {
            (void)t; (void)x; (void)mask; (void)x_held; (void)flips; (void)check_laws;
        }
        return false;
    }

    /// Whether a diode's law breaks along the collapsed transient a split was computed on
    /// (from x0 in the current mode, sampled from tau/1024 up to 8 tau of its cluster or
    /// `horizon`, exclusive): then the projected mode is not the trajectory and the
    /// per-device split is not exact (the run books the collapse whole to its cause, as
    /// before the split, and the impulse_energy warning names its devices). A two-secondary
    /// flyback at g_off = 1e-9 S read its rectifiers 14x the exact value there.
    [[nodiscard]] bool split_breaks_law_(Real t, const Vector& x0, Real thr, Real horizon)
        requires HasNodePairVoltage<System> {
        if constexpr (requires { system_.fast_cluster_tau(Real{0}); system_.current_mask(); }) {
            // no exact step (tier 3: a defective or near-defective mode): nothing to sample
            // the laws with (advance_ read the missing eigenbasis: SIGSEGV)
            if (!system_.has_exact_step()) return false;
            const Real tau = system_.fast_cluster_tau(thr);
            if (!(tau > Real{0})) return false;
            const auto& m = system_.current_mask();
            Vector y(x0.size());
            // up to 8 tau, where the collapse has given up all but e^-16 of its energy: a later
            // reversal is an event of its own (a two-secondary flyback's D1, 34 ns on)
            for (Real d = tau / Real{1024}; d <= Real{8} * tau && d < horizon; d *= Real{2}) {
                advance_(t, x0, d, y);
                for (const auto& dd : diodes_)
                    if (breaks_law_(dd, m.get(dd.switch_idx), t, y)) return true;
            }
        }
        return false;
    }

    /// The LCP's companion over h_e turns OFF a diode that was ON and whose current still
    /// flows at the event: it reverses inside the collapsed transient, under h_e (the
    /// flyback rectifier at g_off <= 3e-8 S reverses 0.58 ps in; h_e = 2 ps). Until that
    /// reversal the trajectory runs with the diode ON: the collapse is cut there
    /// (cut_collapse_at_reversal_) and the caller projects the rest in the LCP's mode.
    /// Projected whole in the OFF mode, the switch's leakage collapse was split between
    /// the switch and the rectifier by their g_off: the rectifier read 10x its loss. A
    /// reversal slower than the cluster's 64 tau keeps the LCP's projection.
    void cut_opened_(Real t, Vector& x, MaskT& mask, const MaskT& prev_bits)
        requires HasNodePairVoltage<System> {
        split_broken_ = false;
        cut_checked_t_ = std::numeric_limits<Real>::quiet_NaN();   // a new event's decision
        if (start_decision_) return;
        std::vector<std::pair<const SchedulerDiode*, bool>> flips;
        MaskT on_bits = diode_bits_;
        for (const auto& d : diodes_) {
            const bool was = prev_bits.get(d.switch_idx), now = diode_bits_.get(d.switch_idx);
            // shortcut: a decision that also turns a diode ON (a push-pull's other rectifier)
            // keeps the whole projection: cut there, the push-pull lost 0.44 W of its
            // collapse records; upgrade by chaining the cut through the turn-on
            if (!was && now) { split_off_ = true; return; }
            if (was && !now) {
                on_bits.set(d.switch_idx, true);
                flips.emplace_back(&d, true);
            }
        }
        if (flips.empty() || !enable_event_projection_) return;
        proj_thr_ = projection_threshold_(t);
        const Vector x_held = x;
        const bool broken = cut_collapse_at_reversal_(t, x, mask.overlay(on_bits, diode_owned_), x_held, flips, true);
        if (!(x == x_held)) mask = mask.overlay(diode_bits_, diode_owned_);
        else split_off_ = true;   // not cut: the collapse is booked whole to its cause
        split_broken_ = broken;
        if (broken) cut_refused_t_ = t;
        system_.set_mask(mask);
    }

    void resettle_projected_(Real t, Vector& x, MaskT& mask, const Vector& x_held,
                             std::size_t mark)
        requires HasNodePairVoltage<System> {
        bool changed = false;
        // An ON diode flips only on a violation on the circuit's scale (1e-6 of its sources and drops; a
        // held node can sit at MV behind g_off): at a zero crossing the LCP's
        // companion over h_e decides, not the value at the instant. A voltage
        // doubler's D2, ON at −1.05e-8 V and −2.9e-8 V where the LCP put it (its tol_w
        // 1.2e-8 V), was flipped and chattered 32 times. The forward converter's
        // rectifier is off by 0.0137 V.
        // (A reverse-current bound in its place failed both ways, DECISIONS #35.)
        Real scale = Real{1}, iscale = Real{1};
        if constexpr (requires { system_.port_scale_full(Vector{}); }) {
            const auto sc = system_.port_scale_full(Vector{});
            scale = sc.vscale;
            iscale = sc.iscale;
        }
        const Real tol_w = Real{1e-6} * scale;
        const Real tol_i = Real{1e-6} * iscale;   // an ON branch diode's law is its current
        // cut_opened_ refused to cut at this instant (a law breaks inside): its collapse
        // stays projected whole, as before the split (an unchecked cut here moved the state)
        const bool refused = cut_refused_t_ == t;
        scale_floor_x_ = &x_held;   // signal_bound_ on a projection residue (settle_and_project_)
        const FloorReset_ reset_floor{scale_floor_x_};
        int reopened = 0;
        for (int pass = 0; pass <= 4; ++pass) {
            const Real band = tie_band_(t, x);
            std::string flipped;
            std::vector<std::pair<const SchedulerDiode*, bool>> flips;   // pass 0: (diode, bit before)
            for (const auto& d : diodes_) {
                const bool on = diode_bits_.get(d.switch_idx);
                // An OFF diode past its threshold sits on its predicate's event side:
                // no event will ever turn it ON, so only the rounding band protects it.
                // A tied bridge (V_f = 0.7) left D1 OFF 3e-7 V above V_f, rising,
                // and it stayed OFF while forward-biased by 1.1 V.
                // an ON branch diode with R_on > 0 is read on its current but decided on
                // the conductance twin's band (tol_w of v_D = V_f + R_on·i, in amperes):
                // a located turn-on leaves v_D's residue / R_on in the current (the
                // voltage doubler's D2, -1e-8 V / 5 mOhm = -2.1 uA against tol_i 1.2e-8 A
                // chattered)
                const Real tol = !on ? band
                    : !d.reads_current() ? std::max(band, tol_w)
                    : std::max({signal_bound_(d, t, x, Real{-1}, Real{0}, band), tol_i,
                                d.R_on > Real{0} ? tol_w / d.R_on : Real{0}});
                const Real v_d = law_v_(d, t, x);
                const auto prm = d.params();
                const bool by_value = models::SwitchedDiode::decide(on, v_d, prm);
                if (by_value == on
                    || std::abs(models::SwitchedDiode::crossing_signal(on, v_d, prm)) <= tol)
                    continue;
                // confirmed on the OFF-mode trajectory, as the settle confirms a flip. At
                // t = 0 from the GIVEN state: no event precedes it, and the projection's
                // slow-manifold asymptote lags the trajectory by the parasitic time
                // constant (F-S-4: 200 pF across 1 mOhm under a 40 A/us ramp sits at
                // -8e-9 V, while v_b(t) = R i' (t - tau (1 - e^(-t/tau))) >= 0 from the given
                // state: the body diode was turned ON and carried -4 mA). After an event
                // the projected state is the jump's physics (the forward converter below);
                // reading the held state there broke 8 scoreboard cells.
                if (zero_band_on_(t, start_decision_ ? x_held : x, d, mask, tol, by_value) == on)
                    continue;
                if (pass == 4) { flipped = d.label; break; }
                diode_bits_.set(d.switch_idx, !on);
                flipped = d.label;
                if (pass == 0) flips.emplace_back(&d, on);
            }
            if (!flips.empty() && !start_decision_ && !refused && reinit_log_size_() == mark)
                cut_collapse_at_reversal_(t, x, mask, x_held, flips);
            if (flipped.empty()) break;
            if (pass == 4)
                throw UnsupportedError(
                    "dsed", "consistent_mode", flipped, "Diode",
                    "dsed at t = " + sci_(t) + " s: the selected diode mode, projected, "
                    "still breaks the law of " + flipped + " after four re-settles");
            changed = true;
            mask = mask.overlay(diode_bits_, diode_owned_);
            system_.set_mask(mask);
            try {
                project_(t, x);
            } catch (const UnsupportedError& e) {
                // a flip into a mode the extraction cannot pose (a loop of closed
                // ideal elements, a capacitor loop through a time-varying source)
                // reopens the decision from the held state, as the settle restarts
                // from settle_x0_: a loop diode is opened where the mode left keeps
                // its own trajectory (pose_or_open_loops_). Once; past it, refused.
                if (!candidate_refusal_(e)) throw;
                if (reopened >= 1)
                    throw UnsupportedError(
                        "dsed", e.feature(), e.device(), e.kind(),
                        "dsed at t = " + sci_(t) + " s: the re-settle flipped " + flipped
                        + " into a mode that cannot be posed, after reopening the decision "
                        "once: " + e.what());
                ++reopened;
                rejected_loop_ = e;
                x = x_held;
                try {
                    pose_or_open_loops_(t, x_held, mask, mask);
                    project_(t, x);
                } catch (const UnsupportedError& e2) {
                    if (!candidate_refusal_(e2)) throw;
                    throw UnsupportedError(
                        "dsed", e2.feature(), e2.device(), e2.kind(),
                        "dsed at t = " + sci_(t) + " s: the re-settle flipped " + flipped
                        + " into a mode that cannot be posed, and reopening the decision "
                        "found none: " + e2.what());
                }
            }
        }
        if (changed && reinit_tracked_() && reinit_log_size_() > mark) {
            // an abandoned mode's impulsive jump is not physics (settle_and_project_)
            truncate_reinit_log_(mark);
            x = x_held;
            project_(t, x);
        }
    }

public:
    /// Relative threshold of the end-of-run diode-law check (0: off).
    void set_diode_law_check(Real rel) noexcept { law_rel_ = rel; }

    /// Every stored sample, and every stored left limit at an event under
    /// the mask that produced it (step_masks), against the PWL diode law: ON
    /// with i = g_on·(v − V_f) < −max(rel·i_pk, band·g_on), or OFF with
    /// v > V_on + max(rel·v_pk, band), band = zero_band_tol_ of the sample
    /// (the rule python's check_diode_modes applied, moved here so a C++
    /// caller is covered too). Throws DiodeLawViolation naming the first.
    void check_diode_law(const PEDResult<MaskT>& result)
        requires HasNodePairVoltage<System> {
        if (!has_diodes_ || !(law_rel_ > Real{0}) || diodes_.empty()) return;
        // (sample index, state, mask): the samples, then the left limits
        // a left limit reads its sources' left limit too (a PWM corner at t),
        // value_at(t − left_by) with left_by half the step that ended there,
        // as the stored outputs do; the last sample is the left limit of t_end
        struct Row { std::size_t k; const Real* x; const MaskT* m; Real left_by; };   // x: a stored row
        const std::size_t ns = result.times.size();
        const auto half_step = [&](std::size_t k) {
            return k > 0 ? Real{0.5} * (result.times[k] - result.times[k - 1]) : Real{0};
        };
        // an event on the last step stores the post-event state there: its
        // sources are the right limit, its left limit is the pre-event row
        const bool last_has_left = ns > 0 && !result.pre_event_index.empty()
                                   && result.pre_event_index.back() + 1 == ns;
        std::vector<Row> rows;
        rows.reserve(result.times.size() + result.pre_event_states.size());
        std::vector<const Real*> xk(ns, nullptr);
        for (std::size_t k = 0; k < ns; ++k) xk[k] = result.states[k].data();
        for (const auto& [k, xs] : law_settled_)   // D1: the state the decision read
            if (k < ns) xk[k] = xs.data();
        for (std::size_t k = 0; k < result.times.size(); ++k)
            rows.push_back({k, xk[k], &result.sample_masks[k],
                            k + 1 == ns && !last_has_left ? half_step(k) : Real{0}});
        for (std::size_t j = 0; j < result.pre_event_states.size()
                                && j < result.pre_event_index.size(); ++j) {
            const std::size_t k = result.pre_event_index[j];
            if (k < result.step_masks.size())
                rows.push_back({k, result.pre_event_states[j].data(), &result.step_masks[k], half_step(k)});
        }
        const std::size_t n = rows.size(), nd = diodes_.size();
        std::vector<Real> v(n * nd), band(n * nd);
        // floors (1e-12 A / V) only keep law_rel_·peak positive on an idle diode;
        // there the significance band band[k·nd + j] is the larger term and decides
        std::vector<Real> ipk(nd, Real{1e-12}), vpk(nd, Real{0});
        const MaskT m_end = system_.current_mask();
        Vector x(result.states.cols());   // one buffer, refilled per row
        for (std::size_t k = 0; k < n; ++k) {
            const MaskT& m = *rows[k].m;
            if (!(system_.current_mask() == m)) system_.set_mask(m);
            const Real t = result.times[rows[k].k];
            x = Eigen::Map<const Vector>(rows[k].x, x.size());
            for (std::size_t j = 0; j < nd; ++j) {
                const auto& d = diodes_[j];
                Real vd;
                vd = law_v_(d, t, x, rows[k].left_by);
                v[k * nd + j] = vd;
                // the decision's own significance bound B (review s16 #2): a law
                // broken inside it is one no decision of this engine can resolve
                band[k * nd + j] = std::max(signal_bound_(d, t, x, Real{-1}, Real{0}),
                                            signal_bound_(d, t, x, Real{0}, Real{0}));
                const bool on = m.get(d.switch_idx);
                const Real i = on ? d.g_on * (vd - d.V_f) : d.g_off * vd;
                ipk[j] = std::max(ipk[j], std::abs(i));
                if (!on) vpk[j] = std::max(vpk[j], std::abs(vd));
            }
        }
        if (!(system_.current_mask() == m_end)) system_.set_mask(m_end);
        // The left limit of a located event (a bracketed root, the locator's end
        // past the crossing; or a band exit g = -B_loc, the drift branch, B_loc from
        // the step's scale, not this sample's), read by the fired diode and by every
        // diode the event switches the same way (same law unit, same pre- and post-
        // event bits: D4, in series with D1, reads the same current). The noted
        // allowance is B_loc (0 for a sign change) plus the root's own last read
        // past it when that read is inside the scan interval, next to the crossing
        // (a root at the interval's end, e.g. a source corner, adds nothing), about
        // |g'|·t_tol (4.6e-13 A against B = 1.86e-11 A on the bridge
        // of DECISIONS F17; 3e-13 V against a band of 3.6e-14 V for a sine current
        // into 10 nF on 1 us steps); the stored read of that instant differs from the
        // located one by at most the two reads' bounds. Any other row or diode keeps
        // its band. (A pass of its own: inside the row loop it cost +0.37 % per step
        // on bridge3, LTO.)
        if (!law_exit_.empty())
            for (std::size_t k = ns; k < n; ++k) {
                const Real t = result.times[rows[k].k];
                const MaskT& m = *rows[k].m;
                const MaskT& post = result.sample_masks[rows[k].k];
                // notes in event (time) order: only those at t are read
                for (auto it = std::lower_bound(law_exit_.begin(), law_exit_.end(), t,
                         [](const LawExit_& a, Real v) { return a.t < v; });
                     it != law_exit_.end() && it->t == t; ++it) {
                    const auto f = static_cast<Size>(it->sw);
                    const SchedulerDiode* fd = diode_of_(it->sw);
                    if (fd == nullptr || m.get(f) != it->on || post.get(f) == it->on) continue;
                    for (std::size_t j = 0; j < nd; ++j) {
                        const auto& d = diodes_[j];
                        if ((d.var >= 0) == (fd->var >= 0) && m.get(d.switch_idx) == it->on
                            && post.get(d.switch_idx) != it->on)
                            band[k * nd + j] += Real{2} * it->band;
                    }
                }
            }
        for (std::size_t j = 0; j < nd; ++j) {
            const auto& d = diodes_[j];
            const Real thr = std::max(d.V_th, d.V_f);
            const Real vp = std::max({vpk[j], thr, Real{1e-12}});
            std::size_t bad = 0, first = n;
            for (std::size_t k = 0; k < n; ++k) {
                const bool on = rows[k].m->get(d.switch_idx);
                const Real vd = v[k * nd + j];
                const bool b = on
                    ? d.g_on * (vd - d.V_f) < -std::max(law_rel_ * ipk[j], band[k * nd + j] * d.g_on)
                    : vd > thr + std::max(law_rel_ * vp, band[k * nd + j]);
                if (b) {   // the earliest row (samples precede left limits in rows)
                    ++bad;
                    if (first == n || result.times[rows[k].k] < result.times[rows[first].k]) first = k;
                }
            }
            if (bad == 0) continue;
            const bool on = rows[first].m->get(d.switch_idx);
            const Real vd = v[first * nd + j];
            const std::string what = on
                ? "ON while carrying " + sci_(d.g_on * (vd - d.V_f)) + " A"
                : "OFF while forward-biased by " + sci_(vd) + " V";
            throw DiodeLawViolation(
                d.label, result.times[rows[first].k],
                "simulate(engine='dsed'): diode '" + d.label + "' is " + what + " at t = "
                + sci_(result.times[rows[first].k]) + " s (" + std::to_string(bad) + " samples break "
                "the diode law): the event settle chose a wrong mode, and the run would be "
                "silently wrong. Give the diode a small threshold band (V_th = 1e-2 V), or use "
                "engine='pwl' or 'trbdf2'.");
        }
    }

    /// The locator placed switch `sw`'s event at t, its left limit reading up to
    /// `band` past the threshold (a band exit's B plus the root's overshoot), `on`
    /// its bit before the event: check_diode_law's event-row bound (cleared per run).
    void note_band_exit(Real t, int sw, Real band, bool on) { law_exit_.push_back({t, sw, band, on}); }
    /// The fired event's predicate has a located root at exactly t: log it.
    PULSIM_HOOKS_NOINLINE void note_fired_exit_(Real t, int pred, int sw, const MaskT& before) {
        const auto ip = static_cast<std::size_t>(pred);
        if (pred >= 0 && ip < drift_exit_.size() && drift_exit_[ip].first == t)
            note_band_exit(t, sw, drift_exit_[ip].second, before.get(static_cast<Size>(sw)));
    }

private:
    Real law_rel_ = Real{1e-3};

    /// The zero band with a floor on the circuit's voltage scale (sources
    /// included): from rest every node is 0 V and zero_band_tol_ is 0, so a
    /// rounding-level signal (1e-20 V) counted as a decided one.
    [[nodiscard]] Real tie_band_(Real t, const Vector& x) const
        requires HasNodePairVoltage<System> {
        return std::max(zero_band_tol_(t, x), Real{1e-12} * system_.port_scale(t, x).vscale);
    }

    void settle_and_project_(Real t, Vector& x, MaskT& mask) {
        if constexpr (HasNodePairVoltage<System>) {
            if (has_diodes_) {
                const std::size_t mark = reinit_log_size_();
                const bool track = reinit_tracked_();
                settle_x0_ = x;
                split_off_ = false;
                mask = settle_diode_cascade_(t, x);
                const MaskT bits0 = diode_bits_;   // the trial mode the trajectory starts in
                project_(t, x);
                bool changed = false;
                const FloorReset_ reset_floor{scale_floor_x_};
                for (int pass = 0; pass < 4; ++pass) {
                    scale_floor_x_ = &settle_x0_;
                    const MaskT m2 = settle_diode_cascade_(t, x);
                    scale_floor_x_ = nullptr;
                    if (m2 == mask) {
                        break;
                    }
                    mask = m2;
                    changed = true;
                    project_(t, x);
                }
                if (changed) {
                    // a trial mode's projection is not physics: the settled mode
                    // starts again from the pre-event state (its own records and
                    // its own projection alone). Keeping the iterated state carried
                    // a cut-set trial's i_L = 0 into the freewheel mode it settled
                    // in, with no record (MSVC, R = 10·(1−u)), and a trial's
                    // PARTIAL slow-manifold projection (no record at all) into the
                    // forward converter's freewheel mode: I(L_o) +0.585 A in 0.2 ps
                    // under the output rule's cut (F-X-6). The restart is not
                    // re-checked by the cascade: on the forward converter the
                    // restarted state reads D_fw off again at every switch-off
                    // (a current at its threshold), and the restart is the state
                    // the mpmath truth confirms (5.6208 A)
                    if (track) truncate_reinit_log_(mark);
                    x = settle_x0_;
                    cut_opened_(t, x, mask, bits0);
                    project_(t, x);
                }
                return;
            }
        }
        project_(t, x);
    }

    [[nodiscard]] static std::string sci_(Real v) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.9e", v);
        return buf;
    }

    /// Scan all armed predicates over (t0, t1). Return the earliest
    /// sign-change root via Illinois on the Hermite cubic, or nullopt
    /// if no predicate changed sign. Ties broken by predicate priority.
    [[nodiscard]] std::optional<PredicateEvent> locate_event_in_step_(
        Real t0, const Vector& x0,
        Real t1, const Vector& x1,
        const Vector& k1, const Vector& k7,
        Real h) {
        // the chatter guard's no-advance floor is two root resolutions: here illinois /
        // bisect_fallback's absolute time tolerance (it was the exact path's last value, or 0)
        chat_t_tol_ = Real{1e-10};

        std::optional<PredicateEvent> best;
        int best_priority = std::numeric_limits<int>::max();

        const auto& preds = predictor_.predicates();
        for (std::size_t ip = 0; ip < preds.size(); ++ip) {
            const auto& p = preds[ip];
            // v2.0 Phase 3 — state-dependent arming. A diode's
            // DiodeOn predicate is only meaningful while its bit is
            // OFF (and vice versa); evaluating the other one would
            // fire spurious events off a signal that has no physical
            // reading in the current mode. This bit-match IS the
            // hysteresis: firing flips the bit, which disarms the
            // predicate that just fired and arms its counterpart.
            if (p.required_bit >= 0 &&
                diode_bit_(p.aux_index) !=
                    (p.required_bit != 0)) {
                continue;
            }
            Real g0 = p.value(t0, x0);
            const Real g1 = p.value(t1, x1);
            const auto hermite_g = [&p, &x0, &x1, &k1, &k7, h, t0](Real tau) -> Real {
                const Real theta = (tau - t0) / h;
                return p.value(tau, hermite_interp(x0, x1, k1, k7, h, theta));
            };

            // A predicate at exactly zero is located only when it leaves
            // into its admissible side (zero_start_admissible_).
            Real ta = t0;
            if (g0 == Real{0}) {
                const Real d = std::min(zero_probe_dt_(h), Real{0.5} * h);
                if (!zero_start_admissible_(p, static_cast<int>(ip), t0, d,
                                            hermite_g, g0)) {
                    continue;
                }
                ta = t0 + d;
            }
            if (g0 * g1 >= Real{0} || !starts_admissible_(p.type, g0)) continue;

            // Locate root via Illinois on the Hermite interpolant.
            auto g_at = [&hermite_g, ta, t1, g0, g1](Real tau) -> Real {
                if (tau <= ta) return g0;
                if (tau >= t1) return g1;
                return hermite_g(tau);
            };

            Real t_root;
            try {
                t_root = illinois(g_at, ta, t1, g0, g1);
            } catch (const std::runtime_error&) {
                predictor_.note_illinois_failure();
                t_root = bisect_fallback(g_at, ta, t1);
            }

            const auto make_event = [&]() -> PredicateEvent {
                const Real theta = (t_root - t0) / h;
                Vector x_root = hermite_interp(x0, x1, k1, k7, h, theta);
                return PredicateEvent{
                    .t_event = t_root,
                    .name = &p.name,
                    .type = p.type,
                    .x_at_event = std::move(x_root),
                    .aux_index = p.aux_index,
                    .pred_index = static_cast<int>(ip),
                };
            };

            // 1e-15 s: the same instant as in locate_event_exact_ (priority decides)
            if (!best.has_value()
                || t_root < best->t_event - Real{1e-15}) {
                best = make_event();
                best_priority = p.priority;
            } else if (std::abs(t_root - best->t_event) <= Real{1e-15}
                       && p.priority < best_priority) {
                best = make_event();
                best_priority = p.priority;
            }
        }

        return best;
    }

    void fire_event_(Real t_event,
                       const std::string& name,
                       PredicateType ptype,
                       Vector& x,
                       RK45State& rk_state,
                       PEDResult<MaskT>& result,
                       int aux_index = -1) {
        const MaskT old_mask = system_.current_mask();
        const MaskT prev_bits = diode_bits_;
        const Real prev_time_event_t = last_time_event_t_;
        const int inputs = corner_event_;   // set by the caller for this call only
        corner_event_ = 0;
        if (ptype == PredicateType::GateEdge) last_time_event_t_ = t_event;   // next_time_event_
        // the event's left limit for a step hook listening to events (the loss port)
        const bool hook_event = hooks_ != nullptr && hooks_->has_event();
        if (hook_event) hook_x_left_ = x;

        // Notify switch_fn of non-gate (diode/ZCD) events so it can
        // latch the post-event mode for the remainder of this cycle.
        if constexpr (HasZcdRegister<SwitchFn>) {
            if (ptype == PredicateType::CurrentZC
                || ptype == PredicateType::DiodeOff
                || ptype == PredicateType::DiodeOn) {
                switch_fn_.register_zcd_transition(t_event);
            }
        }

        // The root's error as a state error (x along the pre-event mode over
        // the locator's tolerance): the decisions' significance includes it.
        loc_dx_on_ = false;
        if constexpr (HasExactStep<System>) {
            if ((ptype == PredicateType::DiodeOn || ptype == PredicateType::DiodeOff)
                && loc_t_tol_ > Real{0} && system_.has_exact_step()) {
                advance_(t_event, x, loc_t_tol_, loc_dx_);
                loc_dx_ -= x;
                loc_dx_on_ = true;
                // the root, kept for root_time_error_ (computed only if a decision
                // would revert this crossing: zero_band_on_)
                loc_root_x_ = x;
                loc_root_mask_ = old_mask;
                loc_fired_ = aux_index;
            }
        }

        // State projection — clamp algebraic constraints at the event.
        if (state_projection_) {
            x = state_projection_(t_event, x, ptype);
        }

        // v2.0 Phase 3 — a diode predicate's firing flips the bit
        // DIRECTLY. Until now the new mask was re-sampled from
        // switch_fn(t), a pure function of time that knows nothing
        // about diodes — which is exactly why the dsed engine had no
        // diode, only a resistor whose state the user pinned.
        if constexpr (HasNodePairVoltage<System>) {
            if (has_diodes_ && aux_index >= 0 &&
                (ptype == PredicateType::DiodeOn ||
                 ptype == PredicateType::DiodeOff)) {
                diode_bits_.set(static_cast<Size>(aux_index),
                                 ptype == PredicateType::DiodeOn);
                note_diode_fire_(aux_index, t_event);
            }
        }

        if constexpr (requires { system_.has_continuous(); }) {
            if (system_.has_continuous() && ptype == PredicateType::ControlThreshold) {
                system_.fire_continuous_guard(aux_index, t_event, x);
                arm_continuous_predicates_();
            }
        }

        const MaskT new_mask =
            effective_mask_(switch_fn_(advance_past(t_event)));

        // Drop spurious same-mask gate edges silently — unless a diode is undecided
        // there (a source corner on its zero: F5 (a)).
        if (ptype == PredicateType::GateEdge && new_mask == old_mask
            && !undecided_at_time_event_(t_event, x, inputs)) {
            // F-X-1: a poll landing of a gate that names no edge, which changed
            // nothing, is not a time event: as one it made resolved_scale_ the time
            // left to t_end, so the parasitic cluster shrank as the run neared its
            // end (ten bridges: a 2e-10 s mode left the cluster 31 us before t_end).
            // A gate whose next_edge_after is itself a poll boundary (a Python gate's
            // EdgeSearch: has_edge_oracle() false) lands there the same way.
            bool polled = t_event == poll_t_;
            if constexpr (requires { switch_fn_.has_edge_oracle(); })
                polled = polled || !switch_fn_.has_edge_oracle();
            if (polled) last_time_event_t_ = prev_time_event_t;
            return;
        }

        if (new_mask != old_mask) {
            system_.set_mask(new_mask);
        }

        // Zero-time cascade. The mask change reconfigures the
        // algebraic sub-circuit INSTANTLY, so another diode can be
        // past its threshold at this very instant — a buck's
        // freewheel diode at gate-off is the canonical case: with
        // the switch open and the diode still off, the inductor
        // current forced through g_off puts the switch node at
        // ±i/g_off volts, and integrating even one step of that
        // mode would be nonsense. Settle to a consistent diode
        // configuration before integration resumes — the same
        // fixed-point iteration run_transient does per step, done
        // here only at events.
        MaskT final_mask = new_mask;
        settle_decisions_ = ptype == PredicateType::DiodeOn
                            || ptype == PredicateType::DiodeOff;
        decide_modes_(t_event, x, final_mask,
                      effective_gates_(new_mask, prev_bits), prev_bits,
                      old_mask, result);
        // D1: the law check reads, at a located diode event's right-limit sample,
        // the state the decision read: the settled mode after its parasitic
        // transient (~L·g_off, far below anything the run resolves; read
        // un-relaxed, the check depends on rounding). The stored sample stays
        // the exact map's state at t (sensitivities and period integrals
        // propagate from it and attach the event to its own sample).
        has_event_sample_ = false;
        if (settle_decisions_) {
            Real ts = t_event;
            const Vector& xs = settled_(t_event, x, event_sample_, ts);
            // only where the stored sample breaks a law at all (D1's case: a sample
            // that holds, keeps being read as stored), and only where the break is
            // not one that existed BEFORE the event (review s16 #1): a real current
            // forced into g_off drains inside the settle too, so a diode that already
            // broke the new mode's law under the old mode, beyond the old mode's bound
            // plus the located root's own error, is checked on the stored sample.
            if (&xs == &event_sample_ && ts > t_event) {
                bool breaks = false, real = false;
                if constexpr (HasNodePairVoltage<System>) {
                    const MaskT post = system_.current_mask();
                    for (const auto& d : diodes_) {
                        const bool on = post.get(d.switch_idx);
                        if (!breaks_law_(d, on, t_event, x)) continue;
                        breaks = true;
                        system_.set_mask(old_mask);
                        const bool was_on = old_mask.get(d.switch_idx);
                        // the new mode's law read on the old mode (an ON diode's
                        // drop is V_f in both: its current in volts of v_D)
                        const Real pre = law_signal_(d, on, t_event, x, was_on);
                        Real err = signal_bound_(d, t_event, x, Real{0}, Real{0});
                        if (loc_dx_on_ && loc_dx_.size() == x.size()) {
                            x_tmp_ = x + loc_dx_;
                            err += std::abs(law_signal_(d, on, t_event, x_tmp_, was_on) - pre);
                        }
                        system_.set_mask(post);
                        if (pre > err) { real = true; break; }
                    }
                }
                has_event_sample_ = breaks && !real;
            }
        }
        settle_decisions_ = false;
        loc_dx_on_ = false;
        loc_fired_ = -1;
        loc_dt_ = std::numeric_limits<Real>::quiet_NaN();

        // Consistent reinitialization (Phase-3 item 2). The event
        // deposits x off the new mode's slow manifold — a µA of
        // root-location residual in a DCM inductor, volts of
        // difference across caps a switch just paralleled — and the
        // excited decay modes sit ~1e6 below any step the
        // integrator will take. Project them to quasi-static; slow
        // components (the conserved charges/fluxes) pass through
        // exactly. Identity whenever no fast stable mode exists.
        rk_state.invalidate();      // f discontinues at event
        controller_.reset();        // avoid PI wind-up across mode change

        result.event_log.push_back(EventRecord<MaskT>{
            .t = t_event,
            .name = name,
            .type = ptype,
            .old_mask = old_mask,
            .new_mask = final_mask,
        });
        ++result.n_events;
        if constexpr (std::is_same_v<MaskT, topology::SwitchStateMask>) {
            // the two limits once the event is final (settled, projected, its
            // trial records truncated): left under old_mask, right under final_mask
            if (hook_event) hooks_->event(t_event, hook_x_left_, old_mask, x, final_mask);
        }
    }

    /// The located root's TIME error (F5 (b)): the locator stops where the crossing
    /// signal g is zero only to its significance bound B (signal_bound_ at the
    /// root), so the root is known to t_tol + B / |ġ| (ġ the signal's slope there
    /// along the pre-event mode, read as the secant to the first significant rung
    /// of the ladder). A decision in another mode reads its own signal over that
    /// window as noise (ladder_sign_'s dt0): the OFF mode of a conductance diode
    /// amplifies the ON signal's B by 1 + R·g_on (1e5: +1.35e-10 V at a located
    /// turn-off on a falling ramp, which kept the diode ON while v_D fell at
    /// −2.77e5 V/s). t_tol alone when the signal never becomes significant.
    /// Read at (t, x) under the pre-event mask, `on` the diode's pre-event state.
    [[nodiscard]] Real root_time_error_(Real t, const Vector& x, const SchedulerDiode* d, bool on)
        requires HasExactStep<System> {
        if (d == nullptr) return loc_t_tol_;
        const auto prm = d->params();
        const auto g_of = [&](Real tau, const Vector& xx) {
            return models::SwitchedDiode::crossing_signal(on, law_v_(*d, tau, xx), prm);
        };
        const Real g0 = g_of(t, x);
        Real dk = Real{0}, gk = Real{0};
        if (ladder_sign_(t, x, *d, decision_cap_(t), g_of, dk, nullptr, Real{0}, &gk) == 0)
            return loc_t_tol_;
        const Real slope = std::abs(gk - g0) / dk;
        const Real b = signal_bound_(*d, t, x, signal_scale_(*d, t, x), signal_abs_(*d, t, x));
        return slope > Real{0} ? loc_t_tol_ + b / slope : loc_t_tol_;
    }

    /// A source corner that keeps the mask still changes every predicate's RATE (the
    /// source's new slope enters ġ), so a diode whose signal sits in its zero band
    /// there is decided as the settle cascade would (its first round: by the sign
    /// of the first non-vanishing derivative after t, zero_band_on_); at a tick
    /// (a new level) so is a diode past its threshold beyond the band. A poll
    /// changes no input and decides nothing (`inputs`: 2 corner, 1 tick, 0 poll). The scan after the event cannot: it leaves a
    /// start on, or past, the event side to the mode decision (locate_event_exact_),
    /// which a dropped event never ran — a pulse rising from 0 V kept its diode OFF
    /// under 10 V (F5 (a)). True when a diode would flip: the event then runs the
    /// full decision.
    [[nodiscard]] bool undecided_at_time_event_(Real t, const Vector& x, int inputs) {
        if constexpr (HasNodePairVoltage<System>) {
            // a poll changes no input: the scan located every crossing up to it
            if (!has_diodes_ || inputs == 0) return false;
            const bool corner = inputs == 2;
            const MaskT mask = system_.current_mask();
            const Real tol = zero_band_tol_(t, x);
            for (const auto& d : diodes_) {
                const bool on = diode_bits_.get(d.switch_idx);
                const Real v_d = law_v_(d, t, x);
                const auto prm = d.params();
                const bool by_value = models::SwitchedDiode::decide(on, v_d, prm);
                const bool in_band =
                    std::abs(models::SwitchedDiode::crossing_signal(on, v_d, prm))
                    <= (d.reads_current() ? signal_bound_(d, t, x, Real{-1}, Real{0}) : tol);
                // in its band: a decision only where the rates change (a corner);
                // elsewhere nothing moved it and continuity keeps the mode (a poll
                // re-deciding a leakage-level ON diode in a bridge cut 264 us off
                // its conduction against the mpmath truth)
                if (in_band && !corner) continue;
                if ((in_band || by_value != on)
                    && zero_band_on_(t, x, d, mask, tol, in_band ? false : by_value) != on)
                    return true;
            }
        } else {
            (void)t; (void)x; (void)inputs;
        }
        return false;
    }

    // ----- v2.0 Phase 3: diode-commutation machinery -----------------

    /// Overlay the solver-owned diode bits onto a switch_fn mask.
    /// The pwl engine's combine_masks, done at the same seam.
    [[nodiscard]] MaskT effective_mask_(MaskT gate_mask) const {
        if constexpr (HasNodePairVoltage<System>) {
            if (has_diodes_) {
                return gate_mask.overlay(diode_bits_, diode_owned_);
            }
        }
        return gate_mask;
    }

    /// Chatter detection — see the member comment. Chattering is a mode loop: the diode
    /// re-fires with no time advance the locator can resolve, Δt ≤ 2·t_tol (two of its
    /// resolutions; t_tol ≥ 4 ulp of t), 33 times in a row. A ring is not that, however many
    /// events it takes: each fire advances t by part of its period (a 5 nH / 50 pF ring's
    /// 3.14 ns, 2 fires per period, was refused as 32 fires in 100 ns); a ring too long to
    /// run is the step cap's (ring_note_ names its period there).
    void note_diode_fire_(int aux_index, Real t) {
        Size di = Size{0};
        for (Size i = 0; i < diodes_.size(); ++i) {
            if (static_cast<int>(diodes_[i].switch_idx)
                == aux_index) {
                di = i;
                break;
            }
        }
        // The chatter test before 845298e63 (33 fires of one diode inside dt_max/100): a run that
        // never meets it was completed by that build, so the ring row guard may not stop it.
        if (t - fires_win_t0_[di] > dt_max_ / Real{100}) {
            fires_win_t0_[di] = t;
            fires_win_n_[di] = Size{0};
        }
        if (++fires_win_n_[di] > Size{32}) many_fires_ = true;
        if (diode_bit_(aux_index)) {   // a turn-on: on-to-on spacing
            auto& [t_on, period] = diode_ring_[di];
            period = t - t_on;
            t_on = t;
        }
        const Real adv = t - diode_burst_t0_[di];   // since this diode's previous fire
        diode_burst_t0_[di] = t;
        const Real adv_floor = chatter_floor_ >= Real{0} ? chatter_floor_ : Real{2} * chat_t_tol_;
        if (!(adv <= adv_floor)) {
            diode_burst_count_[di] = Size{0};
            return;
        }
        if (++diode_burst_count_[di] > Size{32}) {
            throw ConvergenceFailure(ConvergenceKind::Chatter, t, diodes_[di].label,
                "PEDSimulator: " + diodes_[di].label
                + " is chattering at t = " + sci_(t)
                + " s — it commutated 32 times in a row with no time advance (each within "
                + sci_(adv_floor) + " s), which is a mode loop at a "
                "zero crossing, not switching. Use engine='pwl' or "
                "engine='trbdf2' for this circuit, or give the diode "
                "a hysteresis band (V_th = V_f + 1e-3).");
        }
    }

    /// The output rule samples a ring every period (~440 rows per period at output_rtol 1e-5:
    /// its promise), so a run that follows a fast diode ring event by event for microseconds
    /// stores millions of rows (boost, 20 nH / 20 pF snubbed, 65 us: 1.86 M rows, 735 MB in
    /// simulate and 2.4 GB in one res.avg; dt=1e-9: 66 k). Past kRingRows_ rows with a diode
    /// ringing at a period <= 1e-3 dt_max (10 ns by default; a converter's diode turns on once
    /// per switching period, far slower) the run stops, typed, naming the ring, but only once
    /// the run has met the pre-845298e63 chatter test (many_fires_): what that build completed
    /// still completes, however many rows it stores (boost 20 nH / 50 pF, 130 us: 1.60 M rows).
    static constexpr std::size_t kRingRows_ = 1500000;
    PULSIM_HOOKS_NOINLINE void ring_rows_check_(Real t, std::size_t n_events) const {
        for (Size i = 0; i < diode_ring_.size(); ++i) {
            const auto [t_on, period] = diode_ring_[i];
            if (period > Real{0} && period <= Real{1e-3} * dt_max_ && t - t_on <= Real{2} * period)
                throw ConvergenceFailure(ConvergenceKind::MaxSteps, t, diodes_[i].label,
                    "PEDSimulator: the run stored " + std::to_string(kRingRows_)
                    + " rows by t = " + sci_(t) + " s, sampling a ring at the output rule's"
                    " tolerance;" + ring_note_(t, n_events));
        }
    }

    /// For the step-cap / no-progress messages: the diode turning on most often (shortest
    /// on-to-on spacing still recurring at t) — a ring the engine follows event by event.
    [[nodiscard]] std::string ring_note_(Real t, std::size_t n_events) const {
        Size best = diodes_.size();
        for (Size i = 0; i < diode_ring_.size(); ++i) {
            const auto [t_on, period] = diode_ring_[i];
            if (period > Real{0} && t - t_on <= Real{2} * period
                && (best == diodes_.size() || period < diode_ring_[best].second)) best = i;
        }
        if (best == diodes_.size()) return {};
        return " " + diodes_[best].label + " turns on once per " + sci_(diode_ring_[best].second)
            + " s (a ring the exact engine follows event by event; " + std::to_string(n_events)
            + " events so far): give the run a dt (or a dt_out, which keeps the events and"
            " thins the rows), or use engine='pwl' or engine='trbdf2'.";
    }

    [[nodiscard]] bool diode_bit_(int switch_idx) const {
        if constexpr (HasNodePairVoltage<System>) {
            return diode_bits_.get(static_cast<Size>(switch_idx));
        } else {
            (void)switch_idx;
            return false;
        }
    }

    /// Decisions at an event are taken on the candidate mode's slow
    /// manifold: x carried exactly through the current mode's parasitic
    /// transient (exact_settle_length over resolved_scale_), inside
    /// which no predicate is read. A diode left OFF at its located current
    /// zero keeps the root's residual ε in its inductor, which g_off reads
    /// as ε/g_off volts (kV at µA) for ~L·g_off: its sign is rounding. The
    /// settle is zero-duration for the run (the carried state is not
    /// moved; the event projection removes the same modes): the returned
    /// time t + δ is the one the settled state is read at. Returns x and t
    /// when the mode has no parasitic cluster.
    /// Only at an event located as a diode predicate's zero
    /// (settle_decisions_): there the transient's amplitude is the root's
    /// error. At a time event (gate edge, t = 0) it is the physics: a
    /// buck's inductor current forced into g_off at gate-off is what turns
    /// the freewheel diode ON.
    const Vector& settled_(Real t, const Vector& x, Vector& out, Real& ts) {
        ts = t;
        if (!settle_decisions_) return x;
        if constexpr (HasExactStep<System>) {
            if constexpr (requires { system_.exact_settle_length(Real{}); }) {
                if (system_.has_exact_step()) {
                    Real d = system_.exact_settle_length(resolved_scale_(t));
                    // never read past the next scheduled event: the gate edge is
                    // the physics that comes next (a cap shorter than the decay
                    // decides on the state at the cap)
                    const Real te = next_time_event_(t);
                    // half-way, as decision_cap_: the ladder read from t + d must still
                    // see the edge ahead of it (from t + d = te it would skip it)
                    if (std::isfinite(te) && te > t) d = std::min(d, Real{0.5} * (te - t));
                    if (d > Real{0}) {
                        advance_(t, x, d, out);
                        ts = t + d;
                        return out;
                    }
                }
            }
        }
        return x;
    }

    /// Iterate the diode configuration to a fixed point at one
    /// instant, Gauss–Seidel (the mask follows each flip). Returns the
    /// settled mask (already set on the system). Budget-bounded; on
    /// exhaustion, throws NAMING the devices still flipping.
    ///
    /// D4 (add-exact-propagator-strategy): a diode whose crossing
    /// signal is zero to rounding cannot be decided by its value —
    /// `V_th = 0` at rest, where v_D = 0 turns it ON and i_D = 0 turns
    /// it OFF on alternate rounds. It is decided by where the OFF mode
    /// takes the signal (zero_band_on_); away from zero the shared
    /// `SwitchedDiode::decide` law is untouched.
    MaskT settle_diode_cascade_(Real t, const Vector& x)
        requires HasNodePairVoltage<System> {
        MaskT mask = system_.current_mask();
        Real ts = t;
        const Vector* xs = &settled_(t, x, x_set_, ts);
        MaskT xs_mask = mask;
        const Real tol = zero_band_tol_(ts, *xs);
        const int kMaxRounds = settle_round_cap_;
        for (int round = 0; round < kMaxRounds; ++round) {
            ++settle_rounds_;
            bool flipped = false;
            for (const auto& d : diodes_) {
                const bool on =
                    diode_bits_.get(d.switch_idx);
                if (mask != xs_mask) {
                    xs = &settled_(t, x, x_set_, ts);
                    xs_mask = mask;
                }
                const Real v_d = law_v_(d, ts, *xs);
                const auto prm = d.params();
                const bool by_value =
                    models::SwitchedDiode::decide(on, v_d, prm);
                // the zero band in the signal's unit (amperes for an ON branch diode);
                // a volt-read diode keeps the band of the state the cascade began on
                const bool in_band =
                    std::abs(models::SwitchedDiode::crossing_signal(on, v_d, prm))
                    <= (d.reads_current() ? signal_bound_(d, ts, *xs, Real{-1}, Real{0}) : tol);
                // A flip is confirmed on the OFF-mode trajectory: in
                // the OFF mode g_off turns a rounding-level current
                // into volts of v_D (1e-18 A → 1e-9 V at 1 nS), so the
                // value law alone can flip a diode the ON mode then
                // flips back.
                const bool next = (in_band || by_value != on)
                    ? zero_band_on_(t, x, d, mask, tol,
                                    in_band ? false : by_value)
                    : on;
                if (next != on) {
                    diode_bits_.set(d.switch_idx, next);
                    flipped = true;
                    const MaskT candidate =
                        mask.overlay(diode_bits_, diode_owned_);
                    if (candidate != mask) {
                        mask = candidate;
                        system_.set_mask(mask);
                    }
                }
            }
            if (!flipped) {
                break;
            }
            if (round == kMaxRounds - 1) {
                std::string culprits;
                for (const auto& d : diodes_) {
                    if (!culprits.empty()) culprits += ", ";
                    culprits += d.label;
                }
                throw ConvergenceFailure(ConvergenceKind::Settle, t, "",
                    "PEDSimulator: diode configuration did not "
                    "settle after " + std::to_string(kMaxRounds) + " rounds at t = "
                    + sci_(t) + " s (diodes: " + culprits
                    + ") — a pair is fighting over the same node; "
                    "add a small hysteresis band (e.g. V_th = V_f + "
                    "1e-3 on add_diode) or an RC snubber");
            }
        }
        return mask;
    }

    /// The zero band: rounding level of the circuit's voltages.
    [[nodiscard]] Real zero_band_tol_(Real t, const Vector& x) const {
        Real vs = Real{0};
        if constexpr (requires { system_.max_node_voltage(t, x); }) {
            vs = system_.max_node_voltage(t, x);
        }
        for (const auto& d : diodes_) {
            vs = std::max({vs, std::abs(d.V_th), std::abs(d.V_f)});
        }
        // 1e-12 ≈ 4500 u: a recovery's rounding over ~10³ terms; the fallback of
        // signal_bound_ when the system states no bound of its own
        return Real{1e-12} * vs;
    }

    /// The significance ladder: a DEGENERATE diode decision (its signal zero
    /// to rounding at the instant: a state at rest, a current starting as t²)
    /// is decided by the sign of the signal's first non-vanishing derivative
    /// along the mode's own solution (the lexicographic condition of linear
    /// complementarity systems), read by exact propagation, not powers of A:
    /// g along the CURRENT mode from (t0, x0) at d = cap·10^(k−12), k = 0…12,
    /// and the sign of the first rung where |g(d)| exceeds its own rounding
    /// bound (signal_bound_). 0 when no rung does: g is zero on [t0, t0 + cap]
    /// as far as double precision can tell. `d_out`: the deciding rung (cap
    /// when none). One test for the locator's zero start, the start-up
    /// decision, the settle cascade, the LCP re-settle and the guard's repair.
    template <class G>
    int ladder_sign_(Real t0, const Vector& x0, const SchedulerDiode& d, Real cap,
                     G&& g_of, Real& d_out, const Vector* dx0 = nullptr,
                     Real dt0 = Real{0}, Real* g_out = nullptr)
        requires HasExactStep<System> {
        // dx0: the start's own error (a located root's): the signal moved by it
        // along the mode, |g(x0 + dx0) − g(x0)|, is not significant either.
        // dt0: the same root's TIME error (root_time_error_): the signal moved
        // along this mode over dt0, sources included, is not significant either
        if (dx0) x_offp_ = x0 + *dx0;
        // the trajectory's scale over the horizon: the propagated inputs'
        // rounding is relative to it, not to a state at rest
        advance_(t0, x0, cap, x_lad_);
        const Real s0 = std::max(signal_scale_(d, t0, x0), signal_scale_(d, t0 + cap, x_lad_));
        const Real v0 = std::max(signal_abs_(d, t0, x0), signal_abs_(d, t0 + cap, x_lad_));
        for (int k = 0; k <= 12; ++k) {
            const Real delta = cap * std::pow(Real{10}, Real(k - 12));
            advance_(t0, x0, delta, x_lad_);
            const Real g = g_of(t0 + delta, x_lad_);
            Real b_loc = Real{0};
            if (dx0) {
                advance_(t0, x_offp_, delta, x_lad2_);
                b_loc = std::abs(g_of(t0 + delta, x_lad2_) - g);
            }
            if (dt0 > Real{0}) {
                advance_(t0, x0, delta + dt0, x_lad2_);
                b_loc = std::max(b_loc, std::abs(g_of(t0 + delta + dt0, x_lad2_) - g));
            }
            if (std::abs(g) > signal_bound_(d, t0 + delta, x_lad_, s0, v0) + b_loc) {
                d_out = delta;
                if (g_out) *g_out = g;
                return g > Real{0} ? 1 : -1;
            }
        }
        d_out = cap;
        return 0;
    }

    /// F-X-5's chord bound of mode k over [a, a + d], tau = a - t0: |q_k z̈_k| = aq.
    [[nodiscard]] static Real scan_chord_(const ExactLTI& cert, Eigen::Index k, Real aq,
                                          Real tau, Real d) {
        const std::complex<Real> lam = cert.lambda[k];
        const Real re = lam.real();
        Real c = d * d / Real{8};
        if (re > Real{0}) c *= std::exp(re * d);
        const Real r2 = std::norm(lam);
        if (re <= Real{0} && r2 > Real{0}) c = std::min(c, Real{2} / r2);
        return (tau > Real{0} ? aq * std::exp(re * tau) : aq) * c;
    }

    /// D10: the side of a gauge island diode `d` bounds in the current mode:
    /// 2·island + 1 an upper bound (anode on the island), 2·island a lower one,
    /// -1 none.
    [[nodiscard]] int gauge_side_(const SchedulerDiode& d) const {
        if constexpr (requires { system_.current_gauges(); }) {
            const auto& gs = system_.current_gauges();
            for (std::size_t i = 0; i < gs.size(); ++i)
                for (const auto& b : gs[i].bounds)
                    if (b.s > 0 ? b.node_in == d.from && b.node_out == d.to
                                : b.node_in == d.to && b.node_out == d.from)
                        return 2 * static_cast<int>(i) + (b.s > 0 ? 1 : 0);
        }
        return -1;
    }

    /// D10 (DECISIONS F17): predicate `ip` of a boundary diode on island side `side`
    /// has no root on [a, b] when, for every opposite bound j of its island, the pair
    /// sum P = g_ip + g_j (the common mode cancels: affine in the state, rows
    /// q_ip + q_j) keeps the admissible sign at both ends with min |P| above P's chord
    /// bound. Then U_ip > L (resp. L_ip < U) throughout and the centred
    /// g_ip = (U_ip - U)/2 + (U_ip - L)/2 > 0: an interval where every pair of every
    /// boundary predicate is clear holds no crossing, a double one included.
    ///
    /// A boundary predicate's own rows are probes of the centred value, which depend on
    /// the sources at the probe's t0 wherever a probe changes the binding bound (a bound
    /// whose outer terminal is a state node): q_ip + q_j are P's rows only when both
    /// were probed at the same t0, so both are re-probed once per step (review F17).
    PULSIM_HOOKS_NOINLINE bool gauge_pairs_clear_(const ExactLTI& cert, std::size_t ip, int side,
                                                  Real t0, const Vector& x0, Real a, Real pa,
                                                  Real b, Real pb, int s,
                                                  PEDResult<MaskT>& result) {
        const auto& preds = predictor_.predicates();
        const auto& p = preds[ip];
        const auto N = cert.V_re.cols();
        if (gauge_q_t0_.size() != preds.size()) {
            gauge_q_t0_.assign(preds.size(), std::numeric_limits<Real>::quiet_NaN());
            gauge_q_cert_.assign(preds.size(), nullptr);
        }
        const auto fresh = [&](std::size_t i) {
            if (gauge_q_t0_[i] == t0 && gauge_q_cert_[i] == &cert) return true;
            if (cert.scan_q.size() > i) cert.scan_q[i].resize(0);
            if (!scan_q_build_(cert, i, t0, x0.size(), result)) return false;
            gauge_q_t0_[i] = t0;
            gauge_q_cert_[i] = &cert;
            return true;
        };
        if (!fresh(ip)) return false;
        advance_(t0, x0, a - t0, gauge_xa_);
        advance_(t0, x0, b - t0, gauge_xb_);
        bool any = false;
        for (std::size_t jp = 0; jp < preds.size(); ++jp) {
            const auto& pj = preds[jp];
            if (jp == ip || pj.type != p.type) continue;
            if (pj.required_bit >= 0 && diode_bit_(pj.aux_index) != (pj.required_bit != 0)) continue;
            const SchedulerDiode* dj = diode_of_(pj.aux_index);
            if (dj == nullptr || gauge_side_(*dj) != (side ^ 1)) continue;
            if (!fresh(jp)) return false;
            const Real Pa = pa + pj.value(a, gauge_xa_), Pb = pb + pj.value(b, gauge_xb_);
            result.n_predicate_evals += 2;
            if (!(static_cast<Real>(s) * Pa > Real{0} && static_cast<Real>(s) * Pb > Real{0})) return false;
            const auto& qi = cert.scan_q[ip];   // after every build (scan_q may resize)
            const auto& qj = cert.scan_q[jp];
            Real e = Real{0};
            for (Eigen::Index k = 0; k < N; ++k)
                e += scan_chord_(cert, k, std::abs(qi[k] + qj[k]) * scan_azdd_[k], a - t0, b - a);
            if (!(std::min(std::abs(Pa), std::abs(Pb)) > e)) return false;
            any = true;
        }
        return any;
    }

    /// F-X-5: predicate `ip`'s mode rows q (cert.scan_q[ip], |q| in scan_qa), probed once
    /// per mode and predicate: g's value on each eigenvector at t0 minus g(0). False: none.
    bool scan_q_build_(const ExactLTI& cert, std::size_t ip, Real t0, Eigen::Index n,
                       PEDResult<MaskT>& result) {
        const auto& preds = predictor_.predicates();
        const auto& p = preds[ip];
        const SchedulerDiode* dio = admissible_sign_(p.type) != 0 ? diode_of_(p.aux_index) : nullptr;
        const auto N = cert.V_re.cols();   // n, or n + 2k with sine sources
        // q: N mode rows, g(0) at the probe's t, and with sine sources the
        // rows' share read on the oscillator part of V (the source term the
        // probe at fixed t cannot see: g = v_law - const, slope 1 in v)
        const auto nq = N > n ? 2 * N + 1 : N + 1;
        if (N > n && !dio) return false;
        if (cert.scan_q.size() < preds.size()) {
            cert.scan_q.resize(preds.size());
            cert.scan_qa.resize(preds.size());
        }
        Eigen::VectorXcd& q = cert.scan_q[ip];
        Vector& qa = cert.scan_qa[ip];
        if (q.size() != nq) {   // once per mode and predicate
            q.resize(nq);
            scan_probe_.setZero(n);
            const Real g0 = p.value(t0, scan_probe_);
            for (Eigen::Index k = 0; k < N; ++k) {
                scan_probe_ = cert.V_re.col(k).head(n);
                const Real re = p.value(t0, scan_probe_) - g0;
                scan_probe_ = cert.V_im.col(k).head(n);
                q[k] = {re, p.value(t0, scan_probe_) - g0};
            }
            q[N] = g0;
            result.n_predicate_evals += static_cast<Size>(2 * N + 1);
            if (N > n) {
                if constexpr (requires { system_.node_pair_osc(Index{}, Index{}); }) {
                    const auto [a, c] = law_pair_(*dio);
                    const Vector o = system_.node_pair_osc(a, c);
                    if (o.size() != N - n) {
                        q.resize(0);
                        return false;
                    }
                    for (Eigen::Index k = 0; k < N; ++k) {
                        const std::complex<Real> qo{
                            o.dot(cert.V_re.col(k).tail(N - n)),
                            o.dot(cert.V_im.col(k).tail(N - n))};
                        q[N + 1 + k] = qo;
                        q[k] += qo;
                    }
                } else {
                    q.resize(0);
                    return false;
                }
            }
            qa.resize(N);
            for (Eigen::Index k = 0; k < N; ++k) qa[k] = std::abs(q[k]);
        }
        return true;
    }

    /// The node pair a diode's law reads in the system's CURRENT mode: an ideal
    /// (branch-form) diode reads its complementarity variable, the solved current
    /// (its MNA row, against ground) while ON and v_D while OFF; a conductance
    /// diode always v_D.
    [[nodiscard]] std::pair<Index, Index> law_pair_(const SchedulerDiode& d) const {
        if constexpr (requires { system_.current_mask().get(d.switch_idx); }) {
            if (d.reads_current() && system_.current_mask().get(d.switch_idx)) return {d.var, Index{-1}};
        }
        return {d.from, d.to};
    }
    /// The law voltage (pwl::DiodeEventState::law_voltage): V_f + i for an ON
    /// ideal diode (g_on = 1 in its params), v_D otherwise. `left_by`: a source
    /// jumping at t read at its left limit.
    [[nodiscard]] Real law_v_(const SchedulerDiode& d, Real t, const Vector& x,
                              Real left_by = Real{0}) const
        requires HasNodePairVoltage<System> {
        const auto [a, c] = law_pair_(d);
        Real v;
        if constexpr (requires { system_.node_pair_voltage(a, c, t, x, Real{0}); })
            v = system_.node_pair_voltage(a, c, t, x, left_by);
        else
            v = system_.node_pair_voltage(a, c, t, x);
        return d.var >= 0 && a == d.var ? d.V_f + v : v;
    }

    /// |v_D| at (t, x), 0 when the system cannot state it.
    [[nodiscard]] Real signal_abs_(const SchedulerDiode& d, Real t, const Vector& x) const {
        if constexpr (HasNodePairVoltage<System>)
            return std::abs(law_v_(d, t, x) - (d.var >= 0 && law_pair_(d).first == d.var ? d.V_f : Real{0}));
        else
            return Real{0};
    }

    /// |c|ᵀ(|R||x| + |r| + |R_b||b|) of a diode's voltage (rounding scale), or
    /// −1 when the system cannot state it.
    [[nodiscard]] Real signal_scale_(const SchedulerDiode& d, Real t, const Vector& x) const {
        if constexpr (requires { system_.node_pair_voltage_scale(d.from, d.to, t, x); }) {
            const auto [a, c] = law_pair_(d);
            return system_.node_pair_voltage_scale(a, c, t, x);
        }
        else
            return Real{-1};
    }

    /// The significance bound of a diode signal read at (t, x) on a trajectory
    /// whose recovery scale is s0 and whose signal scale is v0:
    ///   γ_n·(max(S(x), s0) + |V|) + e·(max(|v(x)|, v0, F) + |V|),
    /// γ_n = n·u the inner-product rounding of the recovery over its n terms
    /// (S = node_pair_voltage_scale), e the propagator's own stated relative
    /// error (exact_step_error) applied to the signal's magnitude along the
    /// trajectory and to its forced amplitude F (node_pair_voltage_forced: the
    /// sine particular solution the free response cancels at rest), V the
    /// diode's threshold. The zero band when the system cannot state it, or
    /// when s0 < 0: max(zero band, band_v), a voltage band, in THE SIGNAL'S
    /// unit — × iscale/vscale for a diode read on its current (an ON branch
    /// diode: its signal is amperes; a volt band compared with it was off by
    /// vscale/iscale, session 21 debt a).
    /// `read` = false: (t, x)'s own |v| and S are already in v0 and s0 (an end point of
    /// the trajectory they were read on), the same bound without reading them again.
    [[nodiscard]] Real signal_bound_(const SchedulerDiode& d, Real t, const Vector& x,
                                     Real s0, Real v0, Real band_v = Real{0},
                                     bool read = true) const {
        if constexpr (requires { system_.node_pair_voltage_terms();
                                 system_.exact_step_error();
                                 system_.node_pair_voltage_forced(d.from, d.to); }) {
            if (s0 >= Real{0}) {
                const Real u = std::numeric_limits<Real>::epsilon() / Real{2};
                const Real gn = static_cast<Real>(system_.node_pair_voltage_terms()) * u;
                const Real e = system_.exact_step_error();
                const Real V = std::max(std::abs(d.V_f), std::abs(d.V_th));
                const Real v = read ? signal_abs_(d, t, x) : v0;
                // a projection residue (1e-18 A of a cut inductor) collapses S with
                // it: the floor is the same sum on the state before the projection
                Real S = read ? std::max(signal_scale_(d, t, x), s0) : s0;
                if (scale_floor_x_) S = std::max(S, signal_scale_(d, t, *scale_floor_x_));
                return gn * (S + V)
                       + e * (std::max({v, v0, system_.node_pair_voltage_forced(law_pair_(d).first,
                                                                              law_pair_(d).second)}) + V);
            }
        }
        const Real band = std::max(zero_band_tol_(t, x), band_v);
        if constexpr (requires { system_.port_scale(t, x); }) {
            if (d.var >= 0 && law_pair_(d).first == d.var) {
                const auto sc = system_.port_scale(t, x);
                if (sc.vscale > Real{0} && sc.iscale > Real{0}) return band * (sc.iscale / sc.vscale);
            }
        }
        return band;
    }

    /// A diode's law signal in volts, positive = the law is broken: ON (`on`)
    /// −(v_D − V_f) (its reverse current over g_on), OFF v_D − V_on. `ref_on`:
    /// the mode whose drop the OFF threshold reads (an ON diode read for the
    /// OFF law crosses at V_f, review s16 #1); defaults to `on`.
    [[nodiscard]] Real law_signal_(const SchedulerDiode& d, bool on, Real t, const Vector& x,
                                   std::optional<bool> ref_on = std::nullopt) const
        requires HasNodePairVoltage<System> {
        const Real v = law_v_(d, t, x);
        if (on) return -(v - d.V_f);
        return v - (ref_on.value_or(on) ? d.V_f : std::max(d.V_th, d.V_f));
    }

    /// THE significance test of a diode's law (review s16 #2): broken iff its
    /// signal exceeds the decision's bound B (signal_bound_) or is not finite.
    /// One rule for the judge, the selector's horizon and the event sample.
    [[nodiscard]] bool breaks_law_(const SchedulerDiode& d, bool on, Real t, const Vector& x) const
        requires HasNodePairVoltage<System> {
        const Real g = law_signal_(d, on, t, x);
        return !(g <= signal_bound_(d, t, x, Real{0}, Real{0}));
    }

    /// The resolved time scale of a decision at t: the schedule's interval that
    /// holds t (the last gate edge / corner fired, or the run's start, to the next
    /// scheduled event or the run's end). Not the step ceiling dt_max: the same
    /// state at the same instant gets the same decision whatever the ceiling. At
    /// dt_max = T/50 the boost-DCM all-OFF mode's g_off rate (~5e12 /s) fell
    /// under the cut 1e6/dt_max, the turn-off was read on the unsettled state and
    /// D1 stayed ON in 18 of 25 runs (exact engine session 18).
    [[nodiscard]] Real resolved_scale_(Real t) const {
        const Real lo = std::isfinite(last_time_event_t_) ? last_time_event_t_ : Real{0};
        return next_time_event_(t) - std::min(lo, t);
    }

    /// The ladder's cap at a mode decision: half the time to the next scheduled
    /// event (the run's end at the latest), not the step ceiling (resolved_scale_).
    /// dt_max only at a decision on the run's last instant, where nothing is ahead.
    [[nodiscard]] Real decision_cap_(Real t) const {
        const Real te = next_time_event_(t);
        if (std::isfinite(te) && te > t) return Real{0.5} * (te - t);
        return dt_max_;
    }

    /// The scheduler diode of a predicate's switch index, or nullptr.
    [[nodiscard]] const SchedulerDiode* diode_of_(int switch_idx) const {
        for (const auto& d : diodes_)
            if (static_cast<int>(d.switch_idx) == switch_idx) return &d;
        return nullptr;
    }

    /// D4 for one diode in the zero band, or whose value law wants to
    /// flip it: ON iff the OFF mode drives
    /// its signal v_D − V_on above its significance bound. The signal is
    /// read on the exact OFF-mode trajectory by the ladder (ladder_sign_,
    /// rungs up to decision_cap_), from the settled state at a located
    /// diode event; the first significant rung decides, which is the sign
    /// of its first non-zero derivative. A signal that never becomes
    /// significant carries no current either way: OFF.
    [[nodiscard]] bool zero_band_on_(Real t, const Vector& x,
                                     const SchedulerDiode& d,
                                     const MaskT& mask, Real tol,
                                     bool fallback)
        requires HasNodePairVoltage<System> {
        const bool was = diode_bits_.get(d.switch_idx);
        diode_bits_.set(d.switch_idx, false);
        system_.set_mask(mask.overlay(diode_bits_, diode_owned_));
        diode_bits_.set(d.switch_idx, was);
        // Without an exact OFF-mode step: the value law outside the
        // band, OFF inside it.
        bool on = fallback;
        if constexpr (HasExactStep<System>) {
            if (system_.has_exact_step()) {
                (void)tol;
                const auto prm = d.params();
                Real t0 = t;
                const Vector& x0 = settled_(t, x, x_off_, t0);
                // at a located event the root's error, carried to the settled start
                const Vector* dx0 = nullptr;
                Vector& dxs = zb_dxs_;   // reused: no heap block per event
                if (settle_decisions_ && loc_dx_on_ && loc_dx_.size() == x.size()) {
                    if (t0 > t) {
                        zb_xin_ = x + loc_dx_;
                        advance_(t, zb_xin_, t0 - t, dxs);
                        dxs -= x0;
                    } else {
                        dxs = loc_dx_;
                    }
                    dx0 = &dxs;
                }
                Real dj = Real{0};
                const auto g_off_mode = [&](Real tau, const Vector& xx) {
                    return models::SwitchedDiode::crossing_signal(
                        false, system_.node_pair_voltage(d.from, d.to, tau, xx), prm);
                };
                int sg = ladder_sign_(t0, x0, d, decision_cap_(t0), g_off_mode, dj, dx0);
                // F5 (b): a decision that reverts the located crossing (the fired
                // diode back to its pre-event state) must be significant beyond the
                // root's TIME error too (root_time_error_); computed once per event,
                // and only here: an agreeing decision needs no more noise
                if (dx0 && loc_fired_ == static_cast<int>(d.switch_idx)
                    && (sg > 0) == loc_root_mask_.get(d.switch_idx)) {
                    if (std::isnan(loc_dt_)) {
                        system_.set_mask(loc_root_mask_);
                        loc_dt_ = root_time_error_(t, loc_root_x_, &d,
                                                   loc_root_mask_.get(d.switch_idx));
                        diode_bits_.set(d.switch_idx, false);   // back to the candidate OFF mode
                        system_.set_mask(mask.overlay(diode_bits_, diode_owned_));
                        diode_bits_.set(d.switch_idx, was);
                    }
                    sg = ladder_sign_(t0, x0, d, decision_cap_(t0), g_off_mode, dj, dx0, loc_dt_);
                }
                // no significant rung: zero to double precision up to the cap,
                // the diode keeps its mode (rest and exact ties stay quiet)
                on = sg > 0;
            }
        }
        system_.set_mask(mask);
        return on;
    }

    /// The shadow LCP at one settle: `gates_prev` is the mask with the
    /// event's gates and the diode bits from BEFORE the event, the
    /// previous mode the LCP is posed in; `x_held` the state the settle
    /// started from; `rec_mask` the mask the state's recovery map is
    /// read under (the one x was integrated in; default: gates_prev).
    /// Touches no state the run reads: the system's mask is restored.
    void shadow_compare_(Real t, const Vector& x_held,
                         const MaskT& gates_prev, const MaskT& prev_bits,
                         PEDResult<MaskT>& result,
                         const MaskT* rec_mask = nullptr) {
        if constexpr (requires(const System& s, const Vector& xx,
                               DenseMatrix& Z, Vector& u) {
                          s.diode_port_problem(gates_prev, t, xx, Real{1},
                              std::vector<std::pair<Index, Index>>{}, Z, u);
                          s.port_scale(t, xx);
                      }) {
            if (!shadow_.enabled || !has_diodes_) return;
            auto& rep = result.mode_shadow;
            rep.enabled = true;
            rep.h_e = shadow_.h_e;
            std::vector<char> prev(diodes_.size()), settled(diodes_.size());
            for (std::size_t j = 0; j < diodes_.size(); ++j) {
                prev[j] = prev_bits.get(diodes_[j].switch_idx) ? 1 : 0;
                settled[j] = diode_bits_.get(diodes_[j].switch_idx) ? 1 : 0;
            }
            const MaskT cur = system_.current_mask();
            const MaskT& rec = rec_mask ? *rec_mask : gates_prev;
            ++rep.lcp_events;
            rep.settle_rounds_total += static_cast<std::size_t>(settle_rounds_);
            try {
                const auto sel = run_selector_(t, x_held, gates_prev, prev_bits, rec, rep);
                const events::CircuitScale sc = last_scale_;
                const bool solved = sel.status == events::LcpStatus::Solution
                                    || sel.status == events::LcpStatus::Trivial;
                if (!solved || sel.on != settled) {
                    const Vector& ci = selector_.last_current();
                    const Vector& cw = selector_.last_gap();
                    ModeShadowRecord r{
                        t, settled, sel.on, prev, settle_rounds_, sel.pivots,
                        sel.ties, sel.status,
                        std::vector<Real>(ci.data(), ci.data() + ci.size()),
                        std::vector<Real>(cw.data(), cw.data() + cw.size())};
                    r.settle_consistent = judge_(gates_prev, settled, t, x_held, sc,
                                                 r.settle_violation);
                    if (solved) {
                        r.lcp_consistent = judge_(gates_prev, sel.on, t, x_held, sc,
                                                  r.lcp_violation);
                    }
                    rep.disagreements.push_back(std::move(r));
                }
            } catch (const std::exception& ex) {
                // recorded, not swallowed: the count and the text are in
                // the report; the settle's answer stands (shadow only)
                ++rep.errors;
                rep.last_error = ex.what();
            }
            system_.set_mask(cur);
        } else {
            (void)t; (void)x_held; (void)gates_prev; (void)prev_bits;
            (void)result; (void)rec_mask;
        }
    }

    /// The shadow's judge: is `mode` (diode bits over `gates`) consistent
    /// on its own exact trajectory from x at t? 1 yes, 0 no, -1 unknown.
    /// Leaves the system's mask to the caller to restore.
    int judge_(const MaskT& gates, const std::vector<char>& mode, Real t,
               const Vector& x, const events::CircuitScale& sc, Real& worst,
               int* worst_j = nullptr, const MaskT* entered_from = nullptr)
        requires HasNodePairVoltage<System> {
        worst = Real{0};
        if constexpr (HasExactStep<System>) {
            MaskT m = gates;
            for (std::size_t j = 0; j < diodes_.size(); ++j)
                m.set(diodes_[j].switch_idx, mode[j] != 0);
            system_.set_mask(m);
            if (!system_.has_exact_step()) return -1;
            // ONE JUDGE'S BOUND: the decision's signal (v_D − V_on, volts) against
            // the decision's significance bound B (signal_bound_), not a fraction of
            // the circuit's voltage scale: a repair inside B would second-guess the
            // decision with a different rule. The horizons stay past the parasitic
            // transient (a held state's law broken inside it is the guard's case).
            const Real zs = sc.vscale / sc.iscale;
            const Real cap = next_time_event_(t) - t;   // DECISIONS #28
            if (!(cap > Real{0})) return -1;            // nothing to judge before the event
            bool violated = false;
            Real worst_all = Real{0};
            // A diode whose law holds clearly (beyond its bound B) at the first
            // horizon and breaks by the second crossed inside the mode: that is the
            // mode's own next event, which the locator finds, not an inconsistency.
            // Judged at 1e4·h_e, a boost's 54.5 ns diode conduction after a gate
            // turn-off (1e4·h_e = t_end/1000 with no declared period) read as a
            // violation, the mode was repaired to OFF and the cut set zeroed the
            // inductor's 8.29 mA at the edge.
            judge_clear_.assign(diodes_.size(), 0);
            // An ON diode whose law holds clearly one step past t (h_e) is commutating by
            // itself if it breaks before the first horizon: a 100 ps boost conduction ended
            // inside 1e2·h_e = 200 ps, read as a violation, and the guard cut its 1.5e-5 A.
            // Skipped at both horizons, as one clear at the first is at the second (OFF
            // pins keep the horizons: F-5-3, the parasitic transient).
            // A diode this event turns ON (OFF in `entered_from`) that carries reverse current
            // at the right limit itself was entered wrongly: ten paralleled bridges settled
            // Db4a..Db7a ON from 3 V reverse, n jumped 5 V and their inductors 1.05e-6 A (the
            // run's law check refused that sample); their law held again by h_e. One that
            // stays ON and reverses is commutating off (the forward's D_rect at gate-off).
            if (std::find(mode.begin(), mode.end(), char{1}) != mode.end()) {
                const Real d0 = std::min(shadow_.h_e, cap);
                if (d0 > Real{0}) {
                    advance_(t, x, d0, x_tmp_);
                    for (std::size_t j = 0; j < diodes_.size(); ++j) {
                        if (!mode[j]) continue;
                        const auto& dd = diodes_[j];
                        const Real sig = law_signal_(dd, true, t + d0, x_tmp_);
                        judge_clear_[j] = -sig > signal_bound_(dd, t + d0, x_tmp_, Real{0}, Real{0});
                        if (entered_from == nullptr || entered_from->get(dd.switch_idx)
                            || !breaks_law_(dd, true, t, x))
                            continue;
                        // a reverse current its own OFF conductance explains (g_off at the
                        // circuit's voltage scale) is its leakage, carried through the edge
                        // by the inductors, not a wrong entry: the forward's D_fw at gate-off
                        // (1e-6 S x 18.11 V = 1.81e-5 A) was repaired 94 times and its cut
                        // booked 7.3e-5 J per period to SW; the bridges' -1.08e-6 A is several times
                        // their g_off x vscale and stays repaired. vscale (the largest node
                        // voltage, port_scale) stands in for the diode's own reverse voltage, of
                        // which it is an upper bound up to 2x (a difference of two nodes): the
                        // skip admits at most the leakage the circuit's voltages can drive
                        // through g_off, and a wrong entry carries a current set by the
                        // inductors, not by g_off (review 2026-12-17h, item D)
                        if (dd.g_on * law_signal_(dd, true, t, x) <= dd.g_off * sc.vscale)
                            continue;
                        const Real viol = dd.g_on * law_signal_(dd, true, t, x) * zs;
                        const Real v_eff = std::isfinite(viol) ? viol
                                                               : std::numeric_limits<Real>::infinity();
                        worst_all = std::max(worst_all, v_eff);
                        if (!violated || v_eff > worst) {
                            violated = true;
                            worst = v_eff;
                            if (worst_j) *worst_j = static_cast<int>(j);
                        }
                    }
                }
            }
            for (const Real f : {Real{1e2}, Real{1e4}}) {
                const Real d = std::min(f * shadow_.h_e, cap);
                if (!(d > Real{0})) break;
                advance_(t, x, d, x_tmp_);
                const bool first = f == Real{1e2};
                for (std::size_t j = 0; j < diodes_.size(); ++j) {
                    const auto& dd = diodes_[j];
                    const Real sig = law_signal_(dd, mode[j] != 0, t + d, x_tmp_);
                    if (judge_clear_[j])
                        continue;
                    if (first)
                        judge_clear_[j] = -sig > signal_bound_(dd, t + d, x_tmp_, Real{0}, Real{0});
                    // a non-finite state (an unstable mode over 1e4·h_e) is a violation
                    const bool bad = breaks_law_(dd, mode[j] != 0, t + d, x_tmp_)
                                     && !held_across_ideal_path_(dd, m, t + d, x_tmp_, sc);
                    // reported in volts: ON -> −i·zs, OFF -> v − V_on
                    const Real viol = mode[j] ? dd.g_on * sig * zs : sig;
                    const Real v_eff = std::isfinite(viol) ? viol
                                                           : std::numeric_limits<Real>::infinity();
                    worst_all = std::max(worst_all, v_eff);
                    if (bad && (!violated || v_eff > worst)) {
                        violated = true;
                        worst = v_eff;
                        if (worst_j) *worst_j = static_cast<int>(j);
                    }
                }
            }
            if (!violated) worst = worst_all;   // the largest (insignificant) one
            return violated ? 0 : 1;
        } else {
            (void)gates; (void)mode; (void)t; (void)x; (void)sc; (void)worst_j;
            return -1;
        }
    }

    /// Some diode OFF in `mode` breaks its law at t itself on `x` (the right limit
    /// of the event in that mode, before any parasitic transient). Leaves the
    /// system's mask at the mode's.
    bool off_forward_at_(const MaskT& gates, const std::vector<char>& mode, Real t,
                         const Vector& x, const events::CircuitScale& sc)
        requires HasNodePairVoltage<System> {
        MaskT m = gates;
        for (std::size_t j = 0; j < diodes_.size(); ++j)
            m.set(diodes_[j].switch_idx, mode[j] != 0);
        for (std::size_t j = 0; j < diodes_.size(); ++j) {
            if (mode[j]) continue;
            system_.set_mask(m);
            if (breaks_law_(diodes_[j], false, t, x) && !held_across_ideal_path_(diodes_[j], m, t, x, sc))
                return true;
        }
        return false;
    }

    /// An OFF ideal diode whose ON mode would close a loop of closed ideal
    /// elements sits across a closed path: v_D = 0 structurally, and its
    /// rounding (the recovery's, not bounded by the node pair's own scale) is
    /// not a forward bias. The predicate's hold (dsed_bindings: the bit adds a
    /// loop and |v_D| ≤ 1e-9·vscale), applied by the judge: the PSFB's
    /// overlap representative D1, D2, D3 ON with D4 OFF read v_D4 = 1.7e-15 V
    /// and was rejected at 34.97 µs. Leaves the system's mask at `m`.
    bool held_across_ideal_path_(const SchedulerDiode& d, const MaskT& m, Real t,
                                 const Vector& x, const events::CircuitScale& sc)
        requires HasNodePairVoltage<System> {
        if (!(d.reads_current() && d.R_on == Real{0}) || m.get(d.switch_idx)) return false;
        if (!(std::abs(system_.node_pair_voltage(d.from, d.to, t, x)) <= Real{1e-9} * sc.vscale))
            return false;
        bool loop = false;
        if constexpr (HasExactStep<System>) {
            MaskT on = m;
            on.set(d.switch_idx, true);
            system_.set_mask(on);
            try {
                (void)system_.has_exact_step();
            } catch (const UnsupportedError& e) {
                loop = e.feature() == "ideal_voltage_loop";
            } catch (const std::exception&) {
                // another refusal of the ON mode: not this structure, the law decides
            }
            system_.set_mask(m);
        }
        return loop;
    }

    /// The selector's horizon (DECISIONS #24): the first d of
    /// 100·h_e·2^k, k = 0..7, at which a `decided` diode of `mode` breaks
    /// its own law on the exact trajectory (the judge's measure), +∞ if
    /// none up to 12 800·h_e or no exact step. The event lies in (d/2, d].
    /// The probe stops at the next time event (#28), and that event is
    /// returned when the mode holds up to it: the widening never looks
    /// past a gate edge or source corner.
    /// Leaves the system's mask to the caller to restore.
    Real first_departure_(const MaskT& gates, const std::vector<char>& mode,
                          const std::vector<char>& decided, Real t, const Vector& x,
                          const events::CircuitScale& sc)
        requires HasNodePairVoltage<System> {
        constexpr Real inf = std::numeric_limits<Real>::infinity();
        if constexpr (HasExactStep<System>) {
            MaskT m = gates;
            for (std::size_t j = 0; j < diodes_.size(); ++j)
                m.set(diodes_[j].switch_idx, mode[j] != 0);
            system_.set_mask(m);
            if (!system_.has_exact_step()) return inf;
            // the probe stops at the next time event: past it the gates or a
            // source's piece differ, so the trajectory does not happen (#28)
            const Real cap = next_time_event_(t) - t;
            Real d = Real{100} * shadow_.h_e;
            for (int k = 0; k < 8; ++k, d *= Real{2}) {
                if (d > cap) d = cap;
                if (!(d > Real{0})) return inf;
                advance_(t, x, d, x_tmp_);
                for (std::size_t j = 0; j < diodes_.size(); ++j) {
                    if (!decided[j]) continue;
                    // the judge's own test (breaks_law_; NaN counts as a departure)
                    if (breaks_law_(diodes_[j], mode[j] != 0, t + d, x_tmp_)
                        && !held_across_ideal_path_(diodes_[j], m, t + d, x_tmp_, sc))
                        return d;
                }
                if (d == cap) return cap;   // the mode's trajectory ends at the time event
            }
            return inf;
        } else {
            (void)gates; (void)mode; (void)decided; (void)t; (void)x; (void)sc;
            return inf;
        }
    }

    /// Whether every entry of `v` is finite (not NaN, not Inf).
    [[nodiscard]] static bool is_all_finite_(const Vector& v) noexcept {
        for (Eigen::Index i = 0; i < v.size(); ++i) {
            if (!std::isfinite(v(i))) return false;
        }
        return true;
    }

    /// Compose the actionable error message thrown when the RK45 step
    /// path produces NaN/Inf for `kNanMaxStreak` consecutive iterations.
    [[nodiscard]] std::string nan_error_message_(Real t, Real h,
                                                    const char* sched) const {
        std::string msg{"PEDSimulator ("};
        msg += sched;
        msg += "): step produced NaN/Inf for ";
        msg += std::to_string(kNanMaxStreak);
        msg += " consecutive iterations at t=";
        msg += std::to_string(t);
        msg += ", h=";
        msg += std::to_string(h);
        msg += ". Common root causes:\n";
        msg += "  (1) the LTI A matrix for the current switch mask "
                "is numerically singular or so ill-conditioned that "
                "A·x overflows IEEE-754 double precision;\n";
        msg += "  (2) a Python b_extra_fn (e.g. a motor / control "
                "observer) returned NaN because it divided by zero "
                "or read uninitialized state;\n";
        msg += "  (3) a switch_fn returned a mask whose extracted "
                "state-space dynamics blow up.\n";
        msg += "Workarounds while you investigate: pass "
                "`engine='pwl'` (more robust on multi-stage switched "
                "topologies — T1.2 auto-LM handles rank-deficient "
                "Jacobians transparently), or tighten `dt_max` to "
                "force more event samples, or audit your "
                "b_extra_fn / switch_fn for NaN-producing branches.";
        return msg;
    }

    static constexpr std::size_t kNanMaxStreak = 3;

    System& system_;
    SwitchFn switch_fn_;
    PIController controller_;
    EventPredictor predictor_;
    // v2.0 Phase 3 — diode commutation state. Empty unless
    // enable_diode_commutation() was called (builder path only).
    // `diode_bits_` is the solver-owned latch, overlaid onto every
    // mask the switch_fn produces — the same combine the pwl
    // engine's run_transient does with DiodeEventState.
    MaskT diode_owned_{};
    MaskT diode_bits_{};
    MaskT proj_from_{};   // decide_modes_: the mask the event's state was integrated in
    std::vector<SchedulerDiode> diodes_;
    bool has_diodes_ = false;
    // Chatter guard: per-diode burst counter. A diode that fires
    // repeatedly with essentially no time progress is oscillating at
    // a zero crossing — DCM's i ≈ 0 idle, where the root-location
    // residual (~µA) through g_off (~nS) reconstructs as kilovolts
    // of v_D and re-arms the diode instantly. Detect and NAME it
    // rather than burn the 10M-step cap in silence.
    std::vector<Size> diode_burst_count_;
    std::vector<Real> diode_burst_t0_;   // the diode's last fire (the chatter guard's advance)
    std::vector<std::pair<Real, Real>> diode_ring_;   // (last turn-on, on-to-on spacing)
    std::vector<Size> fires_win_n_;    // the pre-845298e63 chatter window: fires in it,
    std::vector<Real> fires_win_t0_;   // and its start
    bool many_fires_ = false;          // that test was met in this run (the row guard's precondition)
    Real chatter_floor_ = Real{-1};
    Real progress_t_mark_ = Real{0};
    Size progress_next_check_ = Size{100000};
    // v2.0 Phase 3 item 2 — consistent reinitialization. When on,
    // every event projects the carried-over state onto the NEW
    // mode's slow manifold (see event_projection.hpp). Off by
    // default so the demo systems and raw-LTI paths are untouched;
    // the builder runners enable it.
    bool enable_event_projection_ = false;
    // the output-grid rule (set_output_rule, output_step_)
    Real output_rtol_ = Real{0};
    Real output_atol_ = Real{0};
    std::size_t output_cap_ = 0, output_count_ = 0, output_events_ = 0;
    Real output_target_ = Real{0};   // the interval's next time event
    Real output_win_ = Real{0};      // the skipped poll's dt_max/10 window (output_step_)
    bool poll_skipped_ = false;      // next_gate_edge_ trusted a +inf (set_trust_no_edge)
    std::size_t n_output_capped_ = 0, n_output_unbounded_ = 0, n_output_floored_ = 0;
    std::size_t n_output_inconsistent_ = 0;
    Vector output_floor_row_;   // per bounded row (state, then recovered): the largest floor used
    std::size_t output_budget_ = 0, output_total_ = 0;   // cut steps allowed / taken in the run
    Real output_budget_t_ = std::numeric_limits<Real>::quiet_NaN();
    Vector output_lo_, output_hi_, output_tol_, output_end_;   // range of each state so far
    Vector output_from_;   // the last stored row, as output_step_ / advance_ read it
    Vector output_y_, output_ylo_, output_yhi_;   // the stored (recovered) vector: its range so far
    ChordWork output_work_;

    /// The exact step from (t, x) cut by the output rule (exact_chord_step).
    Real output_step_(Real t, const Vector& x, Real h, std::size_t n_events, Real t_target,
                      bool count = true) {
        output_certified_ = false;   // true only when the bound decided the returned step
        if constexpr (requires(bool& b, ChordWork& w) {
                          system_.exact_output_step(t, x, x, Real{}, h, b, w); }) {
            // a new interval: an event fired, or a time event (tick, edge, corner) passed
            // a skipped poll (set_trust_no_edge) restarted the cap at each dt_max/10 landing:
            // the cap keeps that window, so the rule's promise holds where it held (F-X-4)
            const Real win = poll_skipped_ ? std::floor(t / (dt_max_ * Real{0.1})) : Real{0};
            if (n_events != output_events_ || t_target != output_target_ || win != output_win_) {
                output_events_ = n_events;
                output_target_ = t_target;
                output_win_ = win;
                output_count_ = 0;
                output_work_.reset_flow();   // the inconsistency floor compares within one flow
            }
            if (output_count_ >= output_cap_) return h;
            if (output_total_ >= output_budget_) {   // the run's budget is spent: the dt_max grid
                if (std::isnan(output_budget_t_)) output_budget_t_ = t;
                return h;
            }
            if (output_lo_.size() != x.size()) {
                output_lo_ = x;
                output_hi_ = x;
            }
            output_lo_ = output_lo_.cwiseMin(x);
            output_hi_ = output_hi_.cwiseMax(x);
            // the stored samples are the RECOVERED vector (node voltages, branch currents:
            // y = R·x + R_b·b(t)), so the promise is on each of its rows too; a node behind a
            // high impedance reads a state's error times that impedance (F4: V(sw) of a buck
            // whose switch and diode are both off, 1/(2e-4 S) × I(L)'s error = 596 × its tolerance)
            constexpr bool kRows = requires(Vector& y) {
                system_.recover_full_into(t, x, y);
                system_.recover_from_state();
            };
            auto widen_y = [&](Real ty, const Vector& xy) {
                if constexpr (kRows) {
                    output_y_.resize(system_.recover_from_state().rows());
                    system_.recover_full_into(ty, xy, output_y_);
                    if (output_ylo_.size() != output_y_.size()) {
                        output_ylo_ = output_y_;
                        output_yhi_ = output_y_;
                    }
                    output_ylo_ = output_ylo_.cwiseMin(output_y_);
                    output_yhi_ = output_yhi_.cwiseMax(output_y_);
                } else {
                    (void)ty; (void)xy;
                }
            };
            widen_y(t, x);
            // relative to each state's range so far (a ripple on a large DC level
            // is what a plot reads; at least 1e-3 of its peak), with the run's atol
            // as an ABSOLUTE floor (F-X-3): a state sitting at ~0 V is held to atol,
            // not to rtol·atol = rounding (a 500-section ladder's far nodes cut
            // every chord to 1e-14 V against a bound that cannot see their cancellation)
            auto set_tol = [&] {
                output_tol_ = ((output_hi_ - output_lo_)
                                   .cwiseMax(Real{1e-3} * output_hi_.cwiseAbs().cwiseMax(output_lo_.cwiseAbs()))
                               * output_rtol_)
                                  .cwiseMax(Vector::Constant(x.size(), output_atol_));
                if constexpr (kRows)
                    output_work_.ty = ((output_yhi_ - output_ylo_)
                                           .cwiseMax(Real{1e-3} * output_yhi_.cwiseAbs().cwiseMax(output_ylo_.cwiseAbs()))
                                       * output_rtol_)
                                          .cwiseMax(Vector::Constant(output_ylo_.size(), output_atol_));
            };
            set_tol();
            bool bounded = true;
            output_work_.track = count;   // the deferral's re-check is not on the flow's clock
            Real d = system_.exact_output_step(t, x, output_tol_, output_rtol_, h, bounded, output_work_);
            if (d < h) {
                // the scale of the interval ahead too (a state starting from rest
                // would otherwise be cut to its atol floor); only a step the bound cuts needs it
                advance_(t, x, h, output_end_);
                output_lo_ = output_lo_.cwiseMin(output_end_);
                output_hi_ = output_hi_.cwiseMax(output_end_);
                widen_y(t + h, output_end_);
                set_tol();
                d = system_.exact_output_step(t, x, output_tol_, output_rtol_, h, bounded, output_work_);
            }
            if (!bounded) {
                if (count) ++n_output_unbounded_;
                return h;
            }
            output_certified_ = true;
            if (count && output_work_.inconsistent) ++n_output_inconsistent_;
            // rows certified only through their rounding floor (never silent: counted)
            if (const Vector& fu = output_work_.fu; (fu.array() > Real{0}).any()) {
                if (output_floor_row_.size() != fu.size()) output_floor_row_.setZero(fu.size());
                output_floor_row_ = output_floor_row_.cwiseMax(fu);
                ++n_output_floored_;
            }
            if (!(d < h)) return h;
            if (!count) return d;
            ++output_total_;
            if (++output_count_ == output_cap_) ++n_output_capped_;
            // never below the time's own resolution (a zero tolerance is floored by atol):
            // 128 ulps of t, a step t + d always tells apart and above the 64-ulp pair a
            // reader takes for a jump's two limits. Not max(1, |t|): that absolute 1.4e-14 s
            // clamped llc_half_bridge_zvs's 0.4 ps mode after a commutation (78 lines at the
            // floor, the first ~15 x the bound: chord ~ dx (L / tau) / 8). An interval that
            // would need more cuts than the cap is counted (n_output_capped), never silent.
            return std::min(h, std::max({d, Real{128} * std::numeric_limits<Real>::epsilon() * std::abs(t),
                                         std::numeric_limits<Real>::min()}));
        }
        (void)t; (void)x; (void)n_events; (void)t_target;
        return h;
    }
public:
    /// One projected event (rule on or off): the instant, the largest projected
    /// amplitude, the row it is on, and the projected cluster's slowest time constant.
    /// Under the rule the amplitude is over the recovered vector (|y before − y after| in
    /// the settled mode); rule off it is max |x before − x after| over the state and the
    /// row is kNoProjectionRow (no recovery on the default path).
    static constexpr std::size_t kNoProjectionRow = std::numeric_limits<std::size_t>::max();
    struct ProjectionRecord {
        Real t = 0, amplitude = 0, tau = 0;
        std::size_t row = 0;
    };
    static constexpr std::size_t kProjectionRecordCap = 1000;
    /// Projected events (the pending one at the last instant included).
    [[nodiscard]] std::size_t n_projections() const noexcept {
        return n_projections_ + (proj_pending_ ? 1 : 0);
    }
    /// Per recovered row, the largest amplitude any projection moved it by.
    [[nodiscard]] Vector projection_max() const {
        Vector m = projection_max_;
        if (proj_pending_) m = m.size() == proj_amp_.size() ? Vector(m.cwiseMax(proj_amp_)) : proj_amp_;
        return m;
    }
    /// The records, the first kProjectionRecordCap of them.
    [[nodiscard]] std::vector<ProjectionRecord> projection_records() const {
        std::vector<ProjectionRecord> r = projections_;
        if (proj_pending_ && r.size() < kProjectionRecordCap) r.push_back(pending_record_());
        return r;
    }

private:
    std::size_t n_projections_ = 0;
    Vector projection_max_, proj_amp_, proj_y0_, proj_y1_, proj_xin_, proj_xout_, proj_xpre_;
    std::vector<ProjectionRecord> projections_;
    bool proj_pending_ = false;
    Real proj_t_ = std::numeric_limits<Real>::quiet_NaN(), proj_tau_ = 0;
    Real proj_thr_ = 0;   // project_'s last fast threshold
    bool split_off_ = false;   // cut_opened_: an opened diode's collapse was not cut, no split
    bool split_broken_ = false;   // cut_opened_: not cut because a diode law breaks inside (record inexact)
    Real cut_refused_t_ = std::numeric_limits<Real>::quiet_NaN();   // the same, for the instant's re-settles
    Real cut_checked_t_ = std::numeric_limits<Real>::quiet_NaN();   // this event's checked cut (cut_opened_)

    Real proj_a_ = 0;   // rule off: the pending record's moved amplitude, max |Δx| over the state

    [[nodiscard]] ProjectionRecord pending_record_() const {
        if (output_rtol_ <= Real{0}) return {proj_t_, proj_a_, proj_tau_, kNoProjectionRow};
        Eigen::Index row = 0;
        const Real a = proj_amp_.size() ? proj_amp_.maxCoeff(&row) : Real{0};
        return {proj_t_, a, proj_tau_, static_cast<std::size_t>(row)};
    }
    void commit_projection_() {
        if (!proj_pending_) return;
        proj_pending_ = false;
        ++n_projections_;
        if (output_rtol_ > Real{0})
            projection_max_ = projection_max_.size() == proj_amp_.size()
                                  ? Vector(projection_max_.cwiseMax(proj_amp_)) : proj_amp_;
        if (projections_.capacity() < kProjectionRecordCap) projections_.reserve(kProjectionRecordCap);
        if (projections_.size() < kProjectionRecordCap) projections_.push_back(pending_record_());
    }
    /// A new round at the pending record's instant chains when it projects the previous
    /// round's result; any other round commits the pending record first.
    bool begin_projection_round_(Real t, const Vector& x) {
        const bool same = proj_pending_ && t == proj_t_;
        const bool chain = same && proj_xin_.size() == proj_xout_.size() && proj_xin_ == proj_xout_;
        if (!same) commit_projection_();
        proj_xout_ = x;
        return chain;
    }
    /// note_projection_ with the rule off: the amplitude from the state project_ already
    /// holds (proj_xpre_ → x), no recovered vector, no per-row maximum, no allocation.
    void note_projection_state_(Real t, const Vector& x, Real thr) {
        const Real a = (x - proj_xpre_).cwiseAbs().maxCoeff();
        if (begin_projection_round_(t, x)) {
            proj_a_ += a;
        } else {
            proj_a_ = a;
            proj_tau_ = 0;
        }
        proj_tau_ = std::max(proj_tau_, system_.fast_cluster_tau(thr));
        proj_t_ = t;
        proj_pending_ = proj_a_ > Real{0};
    }
    /// project_, after project_slow (proj_y0_ → proj_y1_). Every settle
    /// round of one event projects: a round that projects the previous round's result
    /// adds its amplitude (an upper bound over the chain); a round restarted from the held
    /// state replaces the event's record (its earlier rounds are not physics). Each event's
    /// decision starts a new record (decide_modes_ commits the last), so two events at one
    /// instant keep two.
    void note_projection_(Real t, const Vector& x, Real thr) {
        const Vector d = (proj_y1_ - proj_y0_).cwiseAbs();
        const bool chain = begin_projection_round_(t, x);
        if (chain && proj_amp_.size() == d.size()) {
            proj_amp_ += d;
        } else {
            proj_amp_ = d;
            proj_tau_ = 0;
        }
        proj_tau_ = std::max(proj_tau_, system_.fast_cluster_tau(thr));
        proj_t_ = t;
        proj_pending_ = d.size() > 0 && proj_amp_.maxCoeff() > Real{0};
    }

    Vector output_x_;   // push_output_samples_: the sample being read
    // 17.1: the output grid (dt_out_ = 0: off); the next instant is out_t0_ + out_k_·dt_out_
    Real dt_out_ = Real{0};
    int branch_form_ = -1;   // rule_off_exact_: 0 no branch form, 1 branch form, -1 not asked
    Real out_t0_ = Real{0};
    std::uint64_t out_k_ = 0;
    [[nodiscard]] Real out_next_() const noexcept {
        return out_t0_ + static_cast<Real>(out_k_) * dt_out_;
    }
    /// The grid instants strictly inside the exact step (t, t1) (one within
    /// rounding of t1 is that end's row), each the flow from the step's start.
    PULSIM_HOOKS_NOINLINE void output_grid_inside_(Real t, const Vector& x, Real t1,
                                                   const MaskT& m, PEDResult<MaskT>& result)
        requires HasExactStep<System> {
        // the junction loop's heat lands at each step's end: a row inside a step would miss it
        if (state_kick_) output_grid_refuse_(t, "the junction temperature loop adds its heat at "
                                                "each step's end, which a row inside a step misses");
        for (Real g = out_next_(); g < t1 && !near_time(g, t1); g = out_next_()) {
            if (g > t && !near_time(g, t)) {
                advance_(t, x, g - t, output_x_);
                const Size csig = current_csig_();
                ped_push_sample(result, g, output_x_, m, m, nullptr, csig, csig);
            }
            ++out_k_;
        }
    }
    /// A step end at t is a row when a grid instant is within rounding of it.
    [[nodiscard]] bool output_grid_row_(Real t) noexcept {
        bool row = false;
        for (Real g = out_next_(); g <= t || near_time(g, t); g = out_next_()) {
            row = true;
            ++out_k_;
        }
        return row;
    }
    [[noreturn]] PULSIM_HOOKS_NOINLINE void output_grid_refuse_(Real t, const char* why) const {
        char tb[32];
        std::snprintf(tb, sizeof tb, "%.9e", t);
        throw UnsupportedError(
            "dsed", "dt_out", "", "",
            std::string{"engine='exact', dt_out=...: at t = "} + tb + " s " + why +
            ". Drop dt_out (the rows are then the steps).");
    }
    bool output_certified_ = false;   // output_step_: the bound decided its step
    bool output_pend_ = false;   // the current step start is an end not stored (F-X-4)
    bool output_jump_ = false;   // the last stored sample is an event's left limit (F-X-7)
    /// A source corner at the landing `t` (the corner the step aimed at, pending in the
    /// queue): a kink of the output, so the rule never defers it. A gate poll a few
    /// ulps short of the corner lands it with at_corner false (diode clamp, 2.52 ms:
    /// poll 2.5199999999999966e-3, corner 2.52e-3; the chord ran across it 9.64x).
    [[nodiscard]] bool corner_at_(Real t) const {
        if constexpr (requires { system_.next_source_corner_after(Real{0}); }) {
            const Real c = queue_.pending(corner_src_);
            return std::isfinite(c) && near_time(t, c);   // near_time(t, inf) is true
        }
        (void)t;
        return false;
    }
    void output_flush_(Real t, const Vector& x, PEDResult<MaskT>& result) {
        const MaskT m = system_.current_mask();
        const Size csig = current_csig_();
        ped_push_sample(result, t, x, m, m, nullptr, csig, csig);
        output_pend_ = false;
    }

    /// The output rule's samples strictly inside the exact step [t0, t1) taken
    /// from (t0, x0). Each is EVALUATED from the step's start, x(τ) = Φ(τ − t0)·x0,
    /// never propagated from the sample before it: the run's state, its steps
    /// and every event located on them are the rule-free run's, whatever is
    /// sampled (F-6-7: a chained Φ(δ) per sample accumulated a rounding of the
    /// mode's basis each, 6.6e-8 A on ten bridges at 1e-5, 2.1e-6 A at 1e-8).
    /// True when the last chord (to t1) was certified by the bound (not the
    /// cap / budget / an unbounded mode): only then may t1 go unstored (F-X-4).
    /// t_from: a sample already stored inside the step (F-X-7's, 2 ps past an event):
    /// the chords start there, so no sample lands before it (stored times stay ordered).
    bool push_output_samples_(Real t0, const Vector& x0, Real t1, std::size_t n_events,
                              Real t_target, PEDResult<MaskT>& result,
                              Real t_from = std::numeric_limits<Real>::quiet_NaN()) {
        const MaskT mask = system_.current_mask();
        Real tau = t0;
        output_x_ = x0;
        if (t_from > t0) {
            tau = t_from;
            advance_(t0, x0, tau - t0, output_x_);
        }
        for (;;) {
            const Real h = t1 - tau;
            const Real d = output_step_(tau, output_x_, h, n_events, t_target);
            // no sample a sliver short of the step's end (the end is a sample)
            if (!(d < h)) return output_certified_;
            // ... nor a chord stretched past the bound to reach it (near_time's 1e-12 s
            // floor is 0.7 % of a 1.5e-10 s chord: ll06's ring read 1.007 × the
            // tolerance): halve the rest instead, each half within d
            tau += near_time(tau + d, t1) ? std::min(d, Real{0.5} * h) : d;
            advance_(t0, x0, tau - t0, output_x_);
            const Size csig = current_csig_();
            ped_push_sample(result, tau, output_x_, mask, mask, nullptr, csig, csig);
            ++result.n_output_samples;
        }
    }
    Real probe_t_end_ = std::numeric_limits<Real>::infinity();   // next_time_event_
    std::size_t reinit_mark_ = 0;   // reinit_log_size_() before the settle
    Vector settle_x0_;   // settle_and_project_: the pre-event state (its records)
    Real last_time_event_t_ = std::numeric_limits<Real>::quiet_NaN();   // last gate edge / corner fired
    Real poll_t_ = std::numeric_limits<Real>::quiet_NaN();   // next_gate_edge_: the last poll boundary
    // add-unified-event-queue group 3: the run's time events (start_time_events_)
    events::EventQueue queue_;
    events::TickPlan ticks_;
    std::uint32_t n_tick_src_ = 0;
    std::uint32_t gate_src_ = 0;
    std::uint32_t corner_src_ = 0;
    events::StepHooks* hooks_ = nullptr;
    std::function<bool(Vector&, Vector*)> state_kick_;
    Vector hook_x_left_;
    std::vector<Real> fast_t_;     // plan_fast_samples_
    std::size_t fast_k_ = 0;
    ExactResumeState<MaskT> final_;   // simulate(): the committed end instant
    Real dt_init_;
    Real dt_max_;
    std::size_t store_every_;
    StateProjectionFn state_projection_;
    std::size_t nan_streak_ = 0;
    // add-complementarity-mode-selection — the shadow LCP (stage 1).
    struct { bool enabled = false; Real h_e = Real{0}; } shadow_;
    std::vector<char> judge_clear_;   // judge_: law held clearly at the first horizon
    bool lcp_decides_ = false;   // mode_selection='lcp'
    bool lcp_gauge_settle_ = false;   // 'auto': a gauge-island port problem is the settle's
    bool guard_ = false;         // default-mode guard
    bool guard_refuses_ = false; // guard off: refuse what it would repair
    events::PassivityClass passivity_;
    events::CircuitScale last_scale_;
    std::vector<std::string> shadow_labels_, shadow_names_;
    events::ModeSelector selector_;
    std::vector<events::DiodePort> shadow_ports_;
    std::vector<std::pair<Index, Index>> shadow_nodes_;
    Vector shadow_x_;
    Vector held_x_;            // guard: the held state, constraint re-initialised
    int settle_rounds_ = 0;
    int settle_round_cap_ = 64;
    std::size_t max_steps_ = 10'000'000;
    bool fixed_step_ = false;
    bool trust_no_edge_ = false;   // set_trust_no_edge
    Real fixed_g_next_ = std::numeric_limits<Real>::infinity();   // the current cell's grid end
    /// The pair step of a whole cell into x_new_ (false: the caller takes the modal step).
    /// A start or end a few ulps off the grid (an edge or tick time computed another way)
    /// still takes the pair: the time error is ~ulps x |dx/dt|. Out of line: the default
    /// event-driven loop only tests fixed_step_.
    [[gnu::noinline]] bool fixed_pair_step_(Real t, const Vector& x, Real h) {
        if constexpr (requires { system_.exact_fixed_step_into(t, x, h, x_new_); }) {
            if (on_grid_(t) && ulp_close_(t + h, fixed_g_next_))
                return system_.exact_fixed_step_into(t, x, dt_max_, x_new_);
        }
        return false;
    }
    /// The first grid point k·dt_max past t (not within near_time of it).
    [[nodiscard]] Real grid_after_(Real t) const {
        Real j = std::floor(t / dt_max_) + Real{1};
        Real g = j * dt_max_;
        while (!(g > t) || near_time(g, t)) g = (j += Real{1}) * dt_max_;
        return g;
    }
    /// t within a few ulps of a grid point k·dt_max (exactly 0 at the origin).
    [[nodiscard]] bool on_grid_(Real t) const {
        return ulp_close_(t, std::round(t / dt_max_) * dt_max_);
    }
    [[nodiscard]] static bool ulp_close_(Real a, Real b) noexcept {
        return std::abs(a - b) <= Real{4} * std::numeric_limits<Real>::epsilon() * std::abs(b);
    }
    // The predicate that fired the last predicate event, and when: only
    // it is skipped as "just fired" at a step starting at that instant.
    int last_fired_index_ = -1;
    Real last_fired_t_ = std::numeric_limits<Real>::quiet_NaN();
    // Exact-path workspaces: a step reuses them (no allocation).
    mutable Vector x_new_, x_evt_, x_tmp_;
    Vector x_lad_;             // ladder_sign_'s rung state
    const Vector* scale_floor_x_ = nullptr;   // signal_bound_'s pre-projection state
    struct FloorReset_ {   // a throw inside a settle leaves no dangling floor
        const Vector*& p;
        ~FloorReset_() { p = nullptr; }
    };
    Vector x_set_, x_off_;     // settled_: the cascade's and the OFF probe's
    bool settle_decisions_ = false;   // fire_event_: a located diode event
    bool start_decision_ = false;     // the t = 0 decision: its mask is a guess (F-S-4)
    Vector event_sample_;             // D1: the settled state stored at a located diode event
    bool has_event_sample_ = false;
    std::vector<std::pair<std::size_t, Vector>> law_settled_;   // D1: (sample, settled state)
    // (t_event, switch, B) of every event the locator placed at a band exit (check_diode_law)
    struct LawExit_ { Real t; int sw; Real band; bool on; };
    std::vector<LawExit_> law_exit_;
    // per predicate, its last drift root (t, B): a later root of the same predicate is
    // at a later t, so a stale entry never matches a fired event
    std::vector<std::pair<Real, Real>> drift_exit_;
    bool drift_seen_ = false;   // a root with a law-check allowance was located in this run
    // The located root's time tolerance (locator) and the state error it
    // carries, x(t + t_tol) − x(t) in the pre-event mode (fire_event_).
    Real loc_t_tol_ = Real{0};
    Real chat_t_tol_ = Real{0};   // the last locator's time resolution, either path (chatter guard)
    Real loc_dt_ = std::numeric_limits<Real>::quiet_NaN();   // root_time_error_, NaN until read
    int loc_fired_ = -1;          // the located event's diode (switch index), -1 outside one
    MaskT loc_root_mask_{};       // its pre-event mask
    Vector loc_root_x_;           // its root state
    int corner_event_ = 0;   // the next fire_event_'s inputs: 2 a source corner, 1 a tick, 0 neither
    Vector loc_dx_, x_lad2_, x_offp_;
    Vector zb_dxs_, zb_xin_;   // zero_band_on_'s root error carried to the settled start
    bool loc_dx_on_ = false;        // loc_dx_ holds this event's root error (its storage is kept)
    std::vector<char> sel_prev_;    // run_selector_'s previous diode mode
    std::vector<Vector> scan_x_;
    Eigen::VectorXcd scan_zdd_;   // locate_event_exact_'s certificate: z̈ at the step start
    Eigen::VectorXcd scan_z_;     // and z = V⁻¹x there
    Vector scan_probe_;           // the predicate row's probe state
    Vector scan_aq_;              // |q_k z̈_k(0)| of one predicate
    Vector gauge_xa_, gauge_xb_;  // gauge_pairs_clear_'s states at the interval's ends
    bool gauge_capable_ = false;  // the system can have a gauge island (D10)
    std::vector<Real> gauge_q_t0_;                 // t0 of each predicate's rows (gauge path)
    std::vector<const ExactLTI*> gauge_q_cert_;    // and their mode
    Vector scan_azdd_;            // |z̈_k(0)| of the step
};

}  // namespace pulsim::dsed

