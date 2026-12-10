#pragma once

// =============================================================================
// Pulsim — PED engine: auto-dispatch scheduler (Gate 4.D).
// =============================================================================
//
// Unified PED scheduler that picks DOPRI5 (explicit) or BDF2 (implicit)
// per mode-segment based on `StiffnessDetector::select()`. This is the
// algorithmic capstone of Gate 4: the scheduler INHERITS the BEST
// integrator for each operating regime, instead of forcing the user
// to commit at construction time.
//
// Outer loop (one iteration):
//
//   1. Compute t_gate = next gate edge.
//   2. Query stiffness detector for the CURRENT mode + tentative h.
//   3. Set integrator_choice for this mode-segment.
//   4. Take steps until t_gate or t_end:
//        choice == DOPRI5  →  rk45::step + PI adapt + Hermite/predicate scan
//        choice == BDF2    →  bdf2_step (fixed h_bdf2; cap at t_gate - t)
//   5. At t_gate: fire event, swap mask, INVALIDATE BOTH integrator
//      states, re-query stiffness for the new mode.
//
// On-disk vs runtime:
//
//   * The `System` template parameter must satisfy BOTH the RK45
//     contract (``rhs(t, x)``) AND the BDF2 contract (``A_matrix()``
//     + ``b_vector(t)``). This is `HasLTIPerMode` (from scheduler_bdf2.hpp)
//     plus the implicit `rhs()` requirement of PEDSimulator. For pure
//     LTI-per-mode systems, ``rhs(t, x) = A_matrix() * x + b_vector(t)``
//     is the canonical implementation.
//   * Event predicate scan + Hermite backtrack is RK45-only in this
//     iteration (BDF2 uses fixed h + gate-edge fast path). Diode/ZCD
//     events fire only when the active integrator is RK45 — the
//     auto-dispatcher therefore prefers RK45 on modes where event
//     resolution matters (typically non-stiff transition zones).
//
// Captured behaviour (from `test_scheduler_auto.cpp`):
//
//   2-mode system: mode A is stiff (R=0.1, |λ_max|≈1e7),
//                   mode B is non-stiff (R=10, |λ_max|≈1e5).
//   At dt_max = 5 µs:
//     mode A → |λ_max|·h = 50 → BDF2
//     mode B → |λ_max|·h = 0.5 → DOPRI5
//   Auto-dispatcher correctly switches integrator at each gate edge.

#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "pulsim/errors/convergence.hpp"
#include "pulsim/dsed/bdf2_integrator.hpp"
#include "pulsim/dsed/event_predictor.hpp"
#include "pulsim/dsed/rk45_dormand_prince.hpp"
#include "pulsim/dsed/scheduler.hpp"
#include "pulsim/dsed/scheduler_bdf2.hpp"   // HasLTIPerMode concept
#include "pulsim/dsed/step_controller.hpp"
#include "pulsim/dsed/stiffness_detector.hpp"
#include "pulsim/dsed/time_eps.hpp"
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"

namespace pulsim::dsed {

/// One row in the auto-dispatcher's event log — extends the base
/// EventRecord with the integrator that was active for the mode-segment
/// LEADING UP TO this event.
template <class MaskT>
struct AutoDispatchEventRecord {
    Real t;
    std::string name;
    PredicateType type;
    MaskT old_mask;
    MaskT new_mask;
    IntegratorChoice integrator_used;       // for the segment ending here
};

/// Auto-dispatch PED simulator output. Adds per-mode-segment integrator
/// log; otherwise identical to `PEDResult`.
template <class MaskT>
struct PEDResultAuto {
    std::vector<Real> times;
    solver::StateTrajectory states;   // see PEDResult::states
    // v2.0 Phase 3 item 5 — see PEDResult::sample_masks.
    std::vector<MaskT> sample_masks;
    // See PEDResult::step_masks / pre_event_states. A gate event
    // never modifies x on this scheduler; an exact step that fired one
    // records x as its pre-event state (the sources' left limit).
    std::vector<MaskT> step_masks;
    std::vector<std::size_t> pre_event_index;
    solver::StateTrajectory pre_event_states;
    std::vector<AutoDispatchEventRecord<MaskT>> event_log;
    std::size_t n_accept = 0;
    std::size_t n_reject = 0;
    std::size_t n_alloc_steady = 0;   // see PEDResult::n_alloc_steady
    std::size_t n_events = 0;
    std::size_t n_rk45_steps = 0;
    std::size_t n_bdf2_steps = 0;
    std::size_t n_exact_steps = 0;   // closed-form LTI propagator
    Real cpu_time_seconds = Real{0};
};

/// Mode-id extractor — concept's default uses static_cast<int> for
/// integral/enum MaskT. For user-defined MaskT, specialise
/// `mode_id_of<MaskT>(MaskT)` in the caller's namespace.
template <class MaskT>
[[nodiscard]] inline int mode_id_of(MaskT m) noexcept
    requires std::is_integral_v<MaskT> || std::is_enum_v<MaskT>
{
    return static_cast<int>(m);
}

/// Phase-0 fix #5 — mode-id resolution that prefers a System-owned
/// injective id over the free-function fallback.
///
/// The old contract keyed StiffnessDetector's per-mode eigenvalue
/// cache on `mode_id_of(mask)`, and the SwitchStateMask/PyMask ADL
/// shims implemented that by TRUNCATING a 64-bit hash to int32. Two
/// distinct masks colliding in 32 bits (~50% probability once ~77k
/// masks are visited — realistic for rich multilevel mode sets)
/// silently reused the WRONG cached λ_max and picked the wrong
/// integrator with no diagnostic. Systems that can dedupe masks
/// exactly (the native builder adapter, the PySystem bridge) now
/// expose `mode_id(mask)` returning dense sequential ids; the
/// integral fallback below keeps demo/bench systems working.
template <class System, class MaskT>
[[nodiscard]] inline int resolve_mode_id(const System& sys,
                                          const MaskT& m) {
    if constexpr (requires { sys.mode_id(m); }) {
        return static_cast<int>(sys.mode_id(m));
    } else {
        return mode_id_of(m);
    }
}

/// Auto-dispatch PED simulator: picks DOPRI5 or BDF2 per mode-segment.
///
/// Templated on `System` (must satisfy `HasLTIPerMode` + provide
/// ``rhs(t, x)``) and `SwitchFn` (must satisfy `HasNextEdge`).
///
/// Snapshot / resume (add-exact-propagator-strategy task 20.2, session 26):
/// `final_state()` is the committed end instant as an `AutoResumeState`, and
/// `simulate(x0, t_end, &state)` continues it on the absolute clock, landing
/// first what the uninterrupted run did at that instant (a gate edge or
/// source corner the first run left at its t_end), as PEDSimulator does.
template <class MaskT>
struct AutoResumeState {
    /// The payload's first value: tells it from ExactResumeState's (version 1),
    /// which travels under the same controller kind (Exact = 3, pickle field 14).
    static constexpr Real kTag = Real{101};
    Real t = Real{0};
    Vector x;                      // the reduced state
    MaskT mask{};                  // integrated at t (an edge at t not yet applied)
    Real h_rk45 = Real{0};         // the numeric path's next step (0: dt_init)
    Real err_prev = Real{1};       // its PI controller's memory
    std::uint64_t step_phase = 0;  // accepted steps mod store_every
    std::vector<Real> fast_t;      // fast samples still ahead (plan_fast_samples_)
    bool last_exact = true;        // the last step took the exact path (its landing rule)
    bool bdf2_history = false;     // BDF2's y_{n-1}
    Real bdf2_prev_t = Real{0};
    Vector bdf2_prev;

    [[nodiscard]] std::vector<Real> flatten() const {
        std::vector<Real> o{kTag, t, static_cast<Real>(x.size())};
        o.insert(o.end(), x.data(), x.data() + x.size());
        o.insert(o.end(), {h_rk45, err_prev, static_cast<Real>(step_phase),
                           static_cast<Real>(fast_t.size())});
        o.insert(o.end(), fast_t.begin(), fast_t.end());
        o.insert(o.end(), {Real(last_exact), Real(bdf2_history), bdf2_prev_t,
                           static_cast<Real>(bdf2_prev.size())});
        o.insert(o.end(), bdf2_prev.data(), bdf2_prev.data() + bdf2_prev.size());
        return o;
    }

    /// Reads `flatten`'s layout; a truncated, padded or foreign payload is
    /// refused by name (never a silent partial resume).
    static AutoResumeState unflatten(const std::vector<Real>& v) {
        std::size_t k = 0;
        const auto bad = [](const char* why) {
            return std::invalid_argument(
                std::string("dsed(integrator='auto', resume_from=...): the snapshot's "
                            "payload ") + why);
        };
        const auto next = [&]() {
            if (k >= v.size()) throw bad("is truncated");
            return v[k++];
        };
        const auto count = [&]() {   // an integer the payload can hold; NaN refused
            const Real c = next();
            if (!(c >= Real{0}) || c != std::floor(c) || c > static_cast<Real>(v.size())) {
                throw bad("is corrupt");
            }
            return static_cast<std::size_t>(c);
        };
        const auto flag = [&]() {
            const Real c = next();
            if (c != Real{0} && c != Real{1}) throw bad("is corrupt");
            return c == Real{1};
        };
        AutoResumeState s;
        if (next() != kTag) {
            throw bad("was not written by integrator='auto' (PEDSimulatorAuto)");
        }
        s.t = next();
        s.x.resize(static_cast<Index>(count()));
        for (Index i = 0; i < s.x.size(); ++i) s.x[i] = next();
        s.h_rk45 = next();
        s.err_prev = next();
        {
            const Real c = next();
            if (!(c >= Real{0}) || c != std::floor(c) || c > Real{9007199254740992.0}) {
                throw bad("is corrupt");
            }
            s.step_phase = static_cast<std::uint64_t>(c);
        }
        s.fast_t.resize(count());
        for (auto& f : s.fast_t) f = next();
        s.last_exact = flag();
        s.bdf2_history = flag();
        s.bdf2_prev_t = next();
        s.bdf2_prev.resize(static_cast<Index>(count()));
        for (Index i = 0; i < s.bdf2_prev.size(); ++i) s.bdf2_prev[i] = next();
        if (k != v.size()) throw bad("has trailing values");
        // values the run would silently misread: a NaN clock runs nothing, a
        // PI memory outside its clamp [0.1, 1] rescales h, a BDF2 history of
        // another size reads past the state
        const auto finite = [](const auto& r) {
            for (const Real e : r) if (!std::isfinite(e)) return false;
            return true;
        };
        if (!std::isfinite(s.t) || !finite(s.x) || !std::isfinite(s.h_rk45)
            || s.h_rk45 < Real{0} || !(s.err_prev >= Real{0.1} && s.err_prev <= Real{1})
            || !finite(s.fast_t) || !std::isfinite(s.bdf2_prev_t) || !finite(s.bdf2_prev)
            || (s.bdf2_history && s.bdf2_prev.size() != s.x.size())) {
            throw bad("is corrupt");
        }
        return s;
    }
};

template <class System, class SwitchFn>
    requires HasLTIPerMode<System> && HasNextEdge<SwitchFn>
class PEDSimulatorAuto {
public:
    using MaskT = std::invoke_result_t<SwitchFn, Real>;

    PEDSimulatorAuto(System& system,
                       SwitchFn switch_fn,
                       PIController rk45_controller = PIController{},
                       StiffnessDetector detector = StiffnessDetector{},
                       Real dt_init = Real{1e-9},
                       Real dt_max = Real{1e-5},
                       Real h_bdf2 = Real{1e-6},
                       std::size_t store_every = 1)
        : system_{system},
          switch_fn_{std::move(switch_fn)},
          rk45_controller_{std::move(rk45_controller)},
          detector_{std::move(detector)},
          dt_init_{dt_init},
          dt_max_{dt_max},
          h_bdf2_{h_bdf2},
          store_every_{store_every} {}

    [[nodiscard]] PEDResultAuto<MaskT> simulate(const Vector& x0, Real t_end,
                                                const AutoResumeState<MaskT>* resume = nullptr) {
        if constexpr (requires { system_.begin_run(); }) system_.begin_run();
        using clock = std::chrono::high_resolution_clock;
        const auto t0_wall = clock::now();

        Vector x = resume != nullptr ? resume->x : x0;
        Real t = resume != nullptr ? resume->t : Real{0};
        if constexpr (requires { system_.set_max_step(dt_max_); }) {
            system_.set_max_step(dt_max_);
        }
        if constexpr (requires { system_.set_horizon(t_end); }) {
            system_.set_horizon(t_end);
        }
        Real h_rk45 = resume != nullptr && resume->h_rk45 > Real{0} ? resume->h_rk45 : dt_init_;

        MaskT mask = resume != nullptr ? resume->mask : switch_fn_(t);
        system_.set_mask(mask);
        if (resume == nullptr) reinit_(t, x);   // a snapshot's state is its mode's already

        // Pick integrator for the initial mode-segment.
        IntegratorChoice choice = detector_.select(
            resolve_mode_id(system_, mask), system_.A_matrix(), dt_max_);

        RK45State rk_state;
        BDF2State bdf2_state;
        PEDResultAuto<MaskT> result;
        ped_reserve(result, static_cast<Index>(x.size()), t_end - t,
                    dt_max_ * static_cast<Real>(store_every_));
        std::size_t step_idx = 0;
        bool last_exact = true;
        // a resume's row 0 is the landing's row of the uninterrupted run
        MaskT row0_mask = system_.current_mask();
        bool landed = false;
        if (resume != nullptr) {
            rk45_controller_.set_err_prev(resume->err_prev);
            step_idx = static_cast<std::size_t>(resume->step_phase);
            fast_t_ = resume->fast_t;
            fast_k_ = 0;
            last_exact = resume->last_exact;
            if (resume->bdf2_history) {
                bdf2_state.y_prev = resume->bdf2_prev;
                bdf2_state.y_prev_t = resume->bdf2_prev_t;
            }
            hook_start_(x);   // the committed instant first, as on PEDSimulator
            landed = resume_landing_(t, x, h_rk45, choice, last_exact, rk_state, bdf2_state,
                                     result);
        } else {
            hook_start_(x);
        }
        ped_push_sample(result, t, x, system_.current_mask(),
                        landed ? row0_mask : system_.current_mask(),
                        landed && (last_exact || x_pre_ != x) ? &x_pre_ : nullptr);
        MaskT step_mask = system_.current_mask();

        constexpr std::size_t kMaxSteps = 10'000'000;

        auto f = [this](Real tau, const Vector& xx) -> Vector {
            return system_.rhs(tau, xx);
        };
        auto b_fn = [this](Real tau) -> Vector {
            return system_.b_vector(tau);
        };

        while (t < t_end) {
            if (result.n_accept + result.n_reject > kMaxSteps) {
                throw ConvergenceFailure(ConvergenceKind::MaxSteps, t, "",
                    "PEDSimulatorAuto: exceeded max-step cap");
            }

            // 1. Next gate-edge time. The fast path is
            //    `switch_fn.next_edge_after(t)` which returns the
            //    analytically-predicted next mask transition (used by
            //    `NativePwm2Switch` etc.). When the switch_fn doesn't
            //    expose `next_edge_after` — typical of plain Python
            //    callables — the pybind11 adapter returns ∞, so we'd
            //    cap at t_end and never re-query the user's callback
            //    between accepted steps. That silently produced the
            //    wrong trajectory for PWM circuits (every mask edge
            //    missed). Defensive fallback: when the predictor
            //    returned ∞, cap `t_gate` at `t + dt_max/10` so the
            //    scheduler is forced to land at that boundary and
            //    re-sample the switch_fn via `fire_gate_event_`
            //    (which catches any discovered mask change).
            const Real t_gate_raw =
                events::require_after(t, switch_fn_.next_edge_after(t), events::Kind::GateEdge);
            constexpr Real kPollFractionOfDtMax = Real{0.1};
            Real t_gate = (std::isfinite(t_gate_raw) || (trust_no_edge_ && edge_oracle_knows(switch_fn_)))
                ? std::min(t_gate_raw, t_end)
                : std::min(t + dt_max_ * kPollFractionOfDtMax, t_end);
            // A PWM / pulse source's corner is a time event too: no step
            // straddles a change of the source's piece (D14).
            bool at_corner = false;   // landed on exactly (see scheduler.hpp)
            if constexpr (requires { system_.next_source_corner_after(t); }) {
                const Real t_c = system_.next_source_corner_after(t);
                at_corner = t_c < t_gate;
                t_gate = std::min(t_gate, t_c);
            }
            // an edge a few ulps before t_end (its own rounding) is t_end:
            // the run ends there, so it never fires and the last sample
            // stays the left limit (no sliver step that reads the new piece).
            // Ulps only: a 1e-12 s floor swallowed a 1 ps pulse ending a run.
            if (t_gate < t_end && near_time(t_gate, t_end, Real{0})) t_gate = t_end;

            // 2a. Exact stepper first. A mode with a closed-form
            //     propagator (LTI, supported sources, non-defective
            //     eigenbasis) is advanced exactly for any h; the
            //     stiffness detector only chooses between the two
            //     NUMERIC integrators for modes without one. Before,
            //     a stiff mode went to BDF2 at h_bdf2 = 1 µs and a
            //     tau = 10 ns node read 196 V for a 100 V source.
            //     Steps are capped at dt_max and the next gate edge,
            //     as on the RK45 scheduler.
            if constexpr (HasExactStep<System>) {
                const Real h_ex = std::min(dt_max_, t_gate - t);
                if (h_ex > Real{0} && !system_.has_exact_step()) {
                    // 13.2: engine='exact' refuses a numeric segment unless allowed
                    if constexpr (requires { system_.refuse_implicit_step(t); }) {
                        system_.refuse_implicit_step(t);
                    }
                }
                if (h_ex > Real{0} && system_.has_exact_step()) {
                    while (fast_k_ < fast_t_.size()
                           && (fast_t_[fast_k_] <= t || near_time(t, fast_t_[fast_k_]))) {
                        ++fast_k_;
                    }
                    Real h_ex_f = fast_k_ < fast_t_.size()
                        ? std::min(h_ex, fast_t_[fast_k_] - t) : h_ex;
                    // a grid step that would stop a few ulps short of the
                    // edge (summed rounding) lands on it: no sliver step
                    // whose sample reads the source's snapped new piece
                    if (h_ex_f < t_gate - t && near_time(t + h_ex_f, t_gate)) {
                        h_ex_f = t_gate - t;
                    }
                    step_mask = system_.current_mask();
                    const Real t_step0 = t;
                    if constexpr (requires {
                                      system_.exact_advance_state_into(
                                          t, x, h_ex, x_ex_);
                                  }) {
                        system_.exact_advance_state_into(t, x, h_ex_f, x_ex_);
                        x.swap(x_ex_);
                    } else {
                        x = system_.exact_advance_state(t, x, h_ex_f);
                    }
                    t += h_ex_f;
                    rk_state.invalidate();
                    bdf2_state.invalidate();
                    ++result.n_accept;
                    ++result.n_exact_steps;
                    last_exact = true;
                    bool fired = false;
                    if (t_gate < t_end && near_time(t, t_gate)) {
                        if (at_corner) t = t_gate;
                        const IntegratorChoice prev_choice = choice;
                        fired = true;
                        x_pre_ = x;
                        fire_gate_event_(t_gate, x, rk_state, bdf2_state,
                                            prev_choice, result);
                        choice = detector_.select(
                            resolve_mode_id(system_, system_.current_mask()),
                            system_.A_matrix(), dt_max_);
                        h_rk45 = dt_init_;
                        plan_fast_samples_(
                            t, at_corner || !(system_.current_mask() == step_mask));
                    }
                    hook_accepted_(t_step0, t, fired ? x_pre_ : x, step_mask);
                    ++step_idx;
                    if (step_idx % store_every_ == 0) {
                        // the pre-event state (x unless a dependent state
                        // was projected): the sample reads its sources' left
                        // limit and the right limit is recorded (scheduler.hpp)
                        ped_push_sample(result, t, x, system_.current_mask(),
                                        step_mask, fired ? &x_pre_ : nullptr);
                    }
                    continue;
                }
            }

            // 2b. Otherwise one step of the detector's integrator
            Real h_use;
            Vector x_new;
            bool accepted = true;
            Real h_next_rk45 = h_rk45;

            if (choice == IntegratorChoice::BDF2) {
                // BDF2: fixed h_bdf2 capped at gate edge
                h_use = std::min(h_bdf2_, t_gate - t);
                if (h_use <= Real{0}) {
                    if (t_gate < t_end) {
                        const IntegratorChoice prev_choice = choice;
                        fire_gate_event_(t_gate, x, rk_state, bdf2_state,
                                            prev_choice, result);
                        t = t_gate;
                        choice = detector_.select(
                            resolve_mode_id(system_, system_.current_mask()),
                            system_.A_matrix(), dt_max_);
                        // Only reset h_rk45 when SWITCHING from BDF2 to RK45
                        // (no good prior value); otherwise PI adapts h
                        // naturally as in the RK45-only PEDSimulator.
                        if (prev_choice == IntegratorChoice::BDF2
                            && choice == IntegratorChoice::DOPRI5) {
                            h_rk45 = dt_init_;
                        }
                    }
                    continue;
                }
                const DenseMatrix A_cur = system_.A_matrix();
                auto [x_new_bdf2, _err] = bdf2_step(
                    A_cur, b_fn, t, x, h_use, bdf2_state);
                x_new = std::move(x_new_bdf2);
                ++result.n_bdf2_steps;
            } else {
                // DOPRI5: adaptive PI capped at gate edge
                h_use = std::min({h_rk45, dt_max_, t_gate - t});
                if (h_use <= Real{0}) {
                    if (t_gate < t_end) {
                        const IntegratorChoice prev_choice = choice;
                        fire_gate_event_(t_gate, x, rk_state, bdf2_state,
                                            prev_choice, result);
                        t = t_gate;
                        choice = detector_.select(
                            resolve_mode_id(system_, system_.current_mask()),
                            system_.A_matrix(), dt_max_);
                        if (prev_choice == IntegratorChoice::BDF2
                            && choice == IntegratorChoice::DOPRI5) {
                            h_rk45 = dt_init_;
                        }
                    }
                    continue;
                }
                auto [x_new_rk, err] = step(f, t, x, h_use, rk_state);
                // Finite-value guard (T1.3). See scheduler.hpp for
                // the full root-cause / workaround documentation.
                bool finite_rk = true;
                for (Eigen::Index i = 0; i < x_new_rk.size(); ++i) {
                    if (!std::isfinite(x_new_rk(i))) { finite_rk = false; break; }
                }
                for (Eigen::Index i = 0; finite_rk && i < err.size(); ++i) {
                    if (!std::isfinite(err(i))) { finite_rk = false; break; }
                }
                if (!finite_rk) {
                    rk_state.invalidate();
                    ++nan_streak_;
                    ++result.n_reject;
                    if (nan_streak_ >= kNanMaxStreakAuto) {
                        throw ConvergenceFailure(ConvergenceKind::NaN, t, "",
                            std::string{"PEDSimulator (auto/RK45): step "}
                            + "produced NaN/Inf for "
                            + std::to_string(kNanMaxStreakAuto)
                            + " consecutive iterations at t="
                            + std::to_string(t)
                            + ", h=" + std::to_string(h_use)
                            + ". Try engine='pwl' (T1.2 auto-LM "
                              "handles multi-stage switched topologies), "
                              "shrink dt_max, or audit your "
                              "switch_fn / b_extra_fn for NaN-producing "
                              "branches.");
                    }
                    h_rk45 = std::max(h_use * Real{0.1}, Real{1e-18});
                    continue;
                }
                nan_streak_ = 0;
                auto [accepted_rk, h_next] =
                    rk45_controller_.accept(err, x, x_new_rk, h_use);
                accepted = accepted_rk;
                h_next_rk45 = h_next;
                if (!accepted) {
                    rk_state.invalidate();
                    h_rk45 = h_next;
                    ++result.n_reject;
                    continue;
                }
                x_new = std::move(x_new_rk);
                ++result.n_rk45_steps;
            }

            // Finite-value guard for the BDF2 branch (T1.3). BDF2 is
            // fixed-step → no retry, throw with same message as
            // scheduler_bdf2.hpp.
            if (choice == IntegratorChoice::BDF2) {
                bool finite_b = true;
                for (Eigen::Index i = 0; i < x_new.size(); ++i) {
                    if (!std::isfinite(x_new(i))) { finite_b = false; break; }
                }
                if (!finite_b) {
                    throw ConvergenceFailure(ConvergenceKind::NaN, t, "",
                        std::string{"PEDSimulator (auto/BDF2): step "}
                        + "produced NaN/Inf at t="
                        + std::to_string(t)
                        + ", h_fixed=" + std::to_string(h_use)
                        + ". Try engine='pwl', integrator='rk45', "
                        + "shrink h_bdf2, or audit b_extra_fn / "
                        + "switch_fn for NaN-producing branches.");
                }
            }

            // 3. Commit accepted step. Every branch that fires without
            // stepping `continue`s above, so the mask in force now is
            // the one this step was integrated under.
            step_mask = system_.current_mask();
            const Real t_step0 = t;
            t += h_use;
            x = std::move(x_new);
            if (choice == IntegratorChoice::DOPRI5) {
                h_rk45 = h_next_rk45;
            }
            ++result.n_accept;
            last_exact = false;

            // 4. Did we land on a gate edge?
            bool fired = false;
            if (t_gate < t_end && near_time(t, t_gate)) {
                if (at_corner) t = t_gate;
                const IntegratorChoice prev_choice = choice;
                fired = true;
                x_pre_ = x;   // the left limit, recorded only if the edge projects a dependent state
                fire_gate_event_(t_gate, x, rk_state, bdf2_state,
                                    prev_choice, result);
                // Re-query stiffness for the new mode
                choice = detector_.select(
                    resolve_mode_id(system_, system_.current_mask()),
                    system_.A_matrix(), dt_max_);
                // Only reset h_rk45 when SWITCHING from BDF2 to RK45
                // (no good prior value); otherwise let PI adapt h
                // naturally as in the RK45-only PEDSimulator.
                if (prev_choice == IntegratorChoice::BDF2
                    && choice == IntegratorChoice::DOPRI5) {
                    h_rk45 = dt_init_;
                }
            }

            hook_accepted_(t_step0, t, fired ? x_pre_ : x, step_mask);

            // 5. Record
            ++step_idx;
            if (step_idx % store_every_ == 0) {
                ped_push_sample(result, t, x, system_.current_mask(),
                                step_mask, fired && x_pre_ != x ? &x_pre_ : nullptr);
            }
        }

        if (result.times.back() != t) {
            ped_push_sample(result, t, x, system_.current_mask(),
                            step_mask, nullptr);
        }
        {   // the committed end instant (final_state)
            final_ = AutoResumeState<MaskT>{};
            final_.t = t;
            final_.x = x;
            final_.mask = system_.current_mask();
            final_.h_rk45 = h_rk45;
            final_.err_prev = rk45_controller_.err_prev();
            final_.step_phase = static_cast<std::uint64_t>(step_idx % store_every_);
            final_.fast_t.assign(fast_t_.begin() + static_cast<std::ptrdiff_t>(
                                     std::min(fast_k_, fast_t_.size())),
                                 fast_t_.end());
            final_.last_exact = last_exact;
            final_.bdf2_history = bdf2_state.y_prev.has_value();
            if (final_.bdf2_history) {
                final_.bdf2_prev = *bdf2_state.y_prev;
                final_.bdf2_prev_t = bdf2_state.y_prev_t;
            }
        }

        const auto t1_wall = clock::now();
        result.cpu_time_seconds =
            std::chrono::duration<Real>(t1_wall - t0_wall).count();
        return result;
    }

    /// Convenience accessor: which integrator did the dispatcher pick
    /// for ``mode_id`` (assumes the detector has been queried at least
    /// once for that mode).
    [[nodiscard]] IntegratorChoice current_integrator_for(
        int mode_id, const DenseMatrix& A) {
        return detector_.select(mode_id, A, dt_max_);
    }

    [[nodiscard]] const StiffnessDetector& detector() const noexcept {
        return detector_;
    }

    /// The last run's committed end instant (snapshot / resume).
    [[nodiscard]] const AutoResumeState<MaskT>& final_state() const noexcept { return final_; }

    /// Step hooks, with PEDSimulator's conventions (scheduler.hpp): `start`,
    /// `event` from inside the step it ends, then that step's `accepted` with
    /// the pre-event state. Pure observers: nothing stepped or stored changes.
    void set_hooks(events::StepHooks* hooks) noexcept { hooks_ = hooks; }
    /// See PEDSimulator::set_trust_no_edge.
    void set_trust_no_edge(bool on) noexcept { trust_no_edge_ = on; }

private:
    void hook_start_(const Vector& x) {
        if constexpr (std::is_same_v<MaskT, topology::SwitchStateMask>) {
            if (hooks_ != nullptr) hooks_->start(x, system_.current_mask());
        }
    }
    void hook_accepted_(Real t0, Real t, const Vector& x, const MaskT& mask) {
        if constexpr (std::is_same_v<MaskT, topology::SwitchStateMask>) {
            if (hooks_ != nullptr) hooks_->accepted(t0, t, x, mask);
        }
    }

    /// What the uninterrupted run did at its landing on t and the first run,
    /// stopping there, did not: a gate edge / source corner at t (asked of the
    /// oracles from t − time_margin(t), as the landing step asked from its
    /// start), fired from the left limit; then the landing step's rules (the
    /// exact path resets h_rk45, a numeric one only from BDF2 to DOPRI5).
    bool resume_landing_(Real& t, Vector& x, Real& h_rk45, IntegratorChoice& choice,
                         bool last_exact, RK45State& rk_state, BDF2State& bdf2_state,
                         PEDResultAuto<MaskT>& result) {
        const Real tq = t - time_margin(t);
        const Real te = switch_fn_.next_edge_after(tq);
        Real t_gate = std::isfinite(te) ? te : std::numeric_limits<Real>::infinity();
        bool at_corner = false;
        if constexpr (requires { system_.next_source_corner_after(t); }) {
            const Real t_c = system_.next_source_corner_after(tq);
            at_corner = t_c < t_gate;
            t_gate = std::min(t_gate, t_c);
        }
        if (!(std::isfinite(t_gate) && near_time(t, t_gate))) return false;
        if (at_corner) t = t_gate;
        const MaskT before = system_.current_mask();
        const IntegratorChoice prev_choice = choice;
        x_pre_ = x;
        fire_gate_event_(t_gate, x, rk_state, bdf2_state, prev_choice, result);
        choice = detector_.select(resolve_mode_id(system_, system_.current_mask()),
                                  system_.A_matrix(), dt_max_);
        if (last_exact || (prev_choice == IntegratorChoice::BDF2
                           && choice == IntegratorChoice::DOPRI5)) {
            h_rk45 = dt_init_;
        }
        if (last_exact) {   // only the exact path plans them at a landing
            plan_fast_samples_(t, at_corner || !(system_.current_mask() == before));
        }
        return true;
    }

    /// After a gate edge that changed the mode or a source corner, the
    /// exact path also stops at the instants resolving the new mode's
    /// fast transient (scheduler.hpp, plan_fast_samples_).
    void plan_fast_samples_(Real t_e, bool changed) {
        if constexpr (requires { system_.exact_fast_samples(t_e, Real{}, fast_t_); }) {
            if (!changed) return;
            fast_k_ = 0;
            fast_t_.clear();
            if (system_.has_exact_step()) {
                system_.exact_fast_samples(t_e, dt_max_, fast_t_);
            }
        }
    }

    /// Dependent states: project onto the mode's constraint (DECISIONS,
    /// dependent states).
    void reinit_(Real t, Vector& x) {
        if constexpr (requires { system_.reinit_to_constraint(t, x); }) {
            system_.reinit_to_constraint(t, x);
        } else {
            (void)t; (void)x;
        }
    }

    void fire_gate_event_(Real t_event,
                            Vector& x,
                            RK45State& rk_state,
                            BDF2State& bdf2_state,
                            IntegratorChoice segment_integrator,
                            PEDResultAuto<MaskT>& result) {
        const MaskT old_mask = system_.current_mask();
        const MaskT new_mask = switch_fn_(advance_past(t_event));
        if (new_mask == old_mask) return;   // spurious

        if constexpr (std::is_same_v<MaskT, topology::SwitchStateMask>) {
            if (hooks_ != nullptr && hooks_->has_event()) hook_xl_ = x;
        }
        system_.set_mask(new_mask);
        reinit_(t_event, x);
        if constexpr (std::is_same_v<MaskT, topology::SwitchStateMask>) {
            if (hooks_ != nullptr && hooks_->has_event())
                hooks_->event(t_event, hook_xl_, old_mask, x, new_mask);
        }
        // Discontinuous f → invalidate BOTH integrators' caches.
        rk_state.invalidate();
        bdf2_state.invalidate();
        rk45_controller_.reset();

        result.event_log.push_back(AutoDispatchEventRecord<MaskT>{
            .t = t_event,
            .name = "gate_edge",
            .type = PredicateType::GateEdge,
            .old_mask = old_mask,
            .new_mask = new_mask,
            .integrator_used = segment_integrator,
        });
        ++result.n_events;
    }

    System& system_;
    SwitchFn switch_fn_;
    PIController rk45_controller_;
    StiffnessDetector detector_;
    Real dt_init_;
    Real dt_max_;
    bool trust_no_edge_ = false;
    Vector x_ex_;   // exact-step workspace
    std::vector<Real> fast_t_;   // plan_fast_samples_
    std::size_t fast_k_ = 0;
    Vector x_pre_;                 // the state before a gate event
    Vector hook_xl_;               // an event hook's left limit
    events::StepHooks* hooks_ = nullptr;   // not owned
    AutoResumeState<MaskT> final_; // final_state()
    Real h_bdf2_;
    std::size_t store_every_;
    // T1.3 — consecutive RK45 NaN/Inf streak counter (BDF2 throws on
    // first NaN, so it has no streak; reset on every clean accepted
    // step).
    std::size_t nan_streak_ = 0;
    static constexpr std::size_t kNanMaxStreakAuto = 3;
};

}  // namespace pulsim::dsed
